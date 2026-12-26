"""Fine-tune OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic on render-verified
web design examples (plus optional general reasoning replay) using 4-bit QLoRA
targeting ONLY the 250 dense projections in qwen4-cuda's SWIFTW8 overlay.

Merge output adapter directly onto `/data/development/model-cache/fable-lora/fable-heretic-2k.w8`
using `qwen4/experiments/fable-lora/merge_lora_w8.py` for zero-repack 3090 serving.
"""

import unsloth  # noqa: E402, F401 — must be imported before transformers/peft
import json
import os
import random
import re
import shutil
import subprocess
import time

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments

MODEL_ID = os.environ.get("MODEL_ID", "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
DESIGN_JSONL = os.environ.get("DESIGN_JSONL", "/content/design_sft_clean.jsonl")
REPLAY_DATASET = os.environ.get("REPLAY_DATASET", "MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x")
REPLAY_RATIO = float(os.environ.get("REPLAY_RATIO", "0.25"))

MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "14336"))
VAL_RATIO = float(os.environ.get("VAL_RATIO", "0.10"))
SEED = int(os.environ.get("SEED", "42"))

LORA_R = int(os.environ.get("LORA_R", "16"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "16"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "3e-5"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "0.01"))
MAX_GRAD_NORM = float(os.environ.get("MAX_GRAD_NORM", "0.3"))
NUM_EPOCHS = float(os.environ.get("NUM_EPOCHS", "2"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "4"))
EVAL_STEPS = int(os.environ.get("EVAL_STEPS", "15"))
SAVE_STEPS = int(os.environ.get("SAVE_STEPS", "15"))
LOGGING_STEPS = int(os.environ.get("LOGGING_STEPS", "5"))

OUT_DIR = os.environ.get("OUT_DIR", "/content/design-lora-out")
RUN_NAME = os.environ.get("RUN_NAME", "qwen4-heretic-design-r16")

THOUGHT_RE = re.compile(r"^\s*<thought>(.*?)</thought>\s*(.*)$", re.DOTALL)
SWIFTW8_RE = re.compile(
    r".*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
    r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$"
)


class MaskedSFTDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        ids = s["input_ids"]
        mask = s["assistant_mask"]
        labels = [tid if m else -100 for tid, m in zip(ids, mask)]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_single(batch):
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def build_assistant_mask(ids, im_start_id, im_end_id, asst_prefix_ids):
    n = len(ids)
    plen = len(asst_prefix_ids)
    mask = [0] * n
    i = 0
    while i < n:
        if ids[i] == im_start_id and ids[i + 1 : i + 1 + plen] == asst_prefix_ids:
            j = i + 1 + plen
            while j < n:
                mask[j] = 1
                if ids[j] == im_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return mask


def slice_to_complete_assistant_turn(ids, mask, im_end_id, max_len):
    if len(ids) <= max_len:
        return ids, mask
    for k in range(max_len - 1, -1, -1):
        if mask[k] == 1 and ids[k] == im_end_id:
            return ids[: k + 1], mask[: k + 1]
    return [], []


def encode_messages(tokenizer, msgs, im_start_id, im_end_id, asst_prefix_ids, max_len):
    enc = tokenizer.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        preserve_thinking=True,
    )
    raw_ids = enc["input_ids"]
    ids = raw_ids[0] if raw_ids and isinstance(raw_ids[0], list) else list(raw_ids)
    mask = build_assistant_mask(ids, im_start_id, im_end_id, asst_prefix_ids)
    return slice_to_complete_assistant_turn(ids, mask, im_end_id, max_len)


def load_design_samples(path, tokenizer, im_start_id, im_end_id, asst_prefix_ids):
    samples = []
    skipped = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = []
            for m in row["messages"]:
                msg = {"role": m["role"], "content": m.get("content") or ""}
                if m["role"] == "assistant" and m.get("reasoning_content"):
                    msg["reasoning_content"] = m["reasoning_content"]
                msgs.append(msg)
            ids, mask = encode_messages(tokenizer, msgs, im_start_id, im_end_id, asst_prefix_ids, MAX_SEQ_LEN)
            if len(ids) < 256 or sum(mask) < 128:
                skipped += 1
                continue
            samples.append({"input_ids": ids, "assistant_mask": mask, "src": "design"})
    return samples, skipped


def load_replay_samples(n_target, tokenizer, im_start_id, im_end_id, asst_prefix_ids):
    if n_target <= 0 or not REPLAY_DATASET:
        return []
    raw_ds = load_dataset(REPLAY_DATASET, split="train").shuffle(seed=SEED)
    samples = []
    for row in raw_ds:
        if len(samples) >= n_target:
            break
        try:
            msgs = []
            for m in row["messages"]:
                msg = {"role": m["role"], "content": m.get("content") or ""}
                if m["role"] == "assistant":
                    match = THOUGHT_RE.match(msg["content"])
                    if match:
                        msg["reasoning_content"] = match.group(1).strip()
                        msg["content"] = match.group(2).strip()
                msgs.append(msg)
            ids, mask = encode_messages(tokenizer, msgs, im_start_id, im_end_id, asst_prefix_ids, min(MAX_SEQ_LEN, 8192))
            if len(ids) >= 256 and sum(mask) >= 64:
                samples.append({"input_ids": ids, "assistant_mask": mask, "src": "replay"})
        except Exception:
            continue
    return samples


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"]
        ).decode(),
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if not getattr(tokenizer, "chat_template", None):
        tpl_path = hf_hub_download(MODEL_ID, "tokenizer-compat/chat_template.jinja")
        tokenizer.chat_template = open(tpl_path, "r", encoding="utf-8").read()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_prefix_ids = tokenizer.encode("assistant\n", add_special_tokens=False)

    design_samples, skipped = load_design_samples(DESIGN_JSONL, tokenizer, im_start_id, im_end_id, asst_prefix_ids)
    print(f"Loaded {len(design_samples)} design samples (skipped={skipped}) from {DESIGN_JSONL}", flush=True)
    assert len(design_samples) >= 20, f"Too few design samples: {len(design_samples)}"

    rng = random.Random(SEED)
    rng.shuffle(design_samples)
    val_n = max(8, int(len(design_samples) * VAL_RATIO))
    eval_data = design_samples[:val_n]
    train_design = design_samples[val_n:]

    n_replay = int(len(train_design) * REPLAY_RATIO)
    replay_samples = load_replay_samples(n_replay, tokenizer, im_start_id, im_end_id, asst_prefix_ids)
    train_data = train_design + replay_samples
    rng.shuffle(train_data)

    lens = [len(x["input_ids"]) for x in train_data]
    print(
        f"Train={len(train_data)} ({len(train_design)} design + {len(replay_samples)} replay) | "
        f"Val={len(eval_data)} (design only) | "
        f"Seq len min={min(lens)}, median={int(np.median(lens))}, max={max(lens)}",
        flush=True,
    )

    from unsloth import FastModel

    model, _ = FastModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=True,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    target_modules = [
        name
        for name, mod in model.named_modules()
        if SWIFTW8_RE.match(name) and hasattr(mod, "weight")
    ]
    print(f"Matched {len(target_modules)} SWIFTW8 dense modules", flush=True)
    assert len(target_modules) > 0

    model = FastModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0,
        target_modules=target_modules,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=OUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        gradient_checkpointing=True,
        report_to="none",
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=MaskedSFTDataset(train_data),
        eval_dataset=MaskedSFTDataset(eval_data),
        data_collator=collate_single,
    )
    trainer.train()

    final_dir = os.path.join(OUT_DIR, "final-lora")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    zip_path = shutil.make_archive(f"/content/{RUN_NAME}", "zip", final_dir)
    print(
        f"DONE in {(time.time() - t0) / 60:.1f} min! "
        f"Adapter: {final_dir} | Zip: {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
