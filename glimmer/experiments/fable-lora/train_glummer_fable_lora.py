"""Fine-tune base meta-models/Muse-Glimmer-1.5-30B on clean verified Claude Fable 5 traces
(DSFFGFG456/fable-5-coding-and-debugging-traces, 0 redacted placeholders) using 4-bit QLoRA
targeting ONLY text language_model linear layers (vision frozen).
"""

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from torch.utils.data import Dataset

MODEL_ID = os.environ.get("MODEL_ID", "meta-models/Muse-Glimmer-1.5-30B")
DATASET_ID = os.environ.get("DATASET_ID", "DSFFGFG456/fable-5-coding-and-debugging-traces")
DATASET_SPLIT = os.environ.get("DATASET_SPLIT", "train")

MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "8192"))
MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "0"))  # 0 = all clean trajectories
SEED = int(os.environ.get("SEED", "42"))
INCLUDE_SEED_AUTHORING = os.environ.get("INCLUDE_SEED_AUTHORING", "0") == "1"

LORA_R = int(os.environ.get("LORA_R", "16"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "16"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "5e-5"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "0.01"))
MAX_GRAD_NORM = float(os.environ.get("MAX_GRAD_NORM", "0.3"))
NUM_EPOCHS = float(os.environ.get("NUM_EPOCHS", "1"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "8"))
EVAL_STEPS = int(os.environ.get("EVAL_STEPS", "40"))
SAVE_STEPS = int(os.environ.get("SAVE_STEPS", "40"))
LOGGING_STEPS = int(os.environ.get("LOGGING_STEPS", "5"))

OUT_DIR = os.environ.get("OUT_DIR", "/content/muse-base-fable5-clean-out")
RUN_NAME = os.environ.get("RUN_NAME", "muse-glimmer-base-fable5-clean-r16")

TEXT_LINEAR_RE = re.compile(
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj))$"
)

REDACTED_PLACEHOLDER_RE = re.compile(
    r"^<(file_path|bash_command|search_query|file_content|directory_path|old_string|new_string|url|redacted)>$"
)


def infer_json_type(v) -> str:
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return "string"


def build_global_tool_schemas(rows) -> dict[str, dict]:
    """Infer clean OpenAI function schemas from all real tool calls in the dataset."""
    prop_types: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    call_counts: Counter = Counter()
    prop_presence: dict[str, Counter] = defaultdict(Counter)

    for row in rows:
        for m in row.get("messages") or []:
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = (fn.get("name") or "").strip()
                if not name:
                    continue
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        continue
                if not isinstance(args, dict):
                    continue
                call_counts[name] += 1
                for k, v in args.items():
                    prop_presence[name][k] += 1
                    prop_types[name][k][infer_json_type(v)] += 1

    schemas: dict[str, dict] = {}
    for name, props in prop_types.items():
        n_calls = call_counts[name]
        properties = {k: {"type": tc.most_common(1)[0][0]} for k, tc in sorted(props.items())}
        required = sorted(k for k, cnt in prop_presence[name].items() if cnt == n_calls)
        schemas[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Invoke {name}.",
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    **({"required": required} if required else {}),
                },
            },
        }
    return schemas


def is_redacted_row(msgs) -> bool:
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = (fn.get("name") or "").strip()
            if not name or name == "unknown_tool":
                return True
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    return True
            if not isinstance(args, dict):
                return True
            for v in args.values():
                if isinstance(v, str) and REDACTED_PLACEHOLDER_RE.match(v.strip()):
                    return True
    return False


def convert_row(row, global_schemas: dict[str, dict]):
    raw_msgs = row["messages"]
    if is_redacted_row(raw_msgs):
        return None, None, "redacted"

    msgs = []
    used_tools = []
    seen_tools = set()
    id_to_name: dict[str, str] = {}

    for m in raw_msgs:
        role = m["role"]
        msg = {"role": role}
        content = m.get("content") or ""
        if role == "assistant":
            rc = (m.get("reasoning_content") or "").strip()
            if rc:
                msg["reasoning_content"] = rc
            msg["content"] = content
            raw_tcs = m.get("tool_calls") or []
            if raw_tcs:
                tcs = []
                for tc in raw_tcs:
                    fn = tc.get("function") or {}
                    name = (fn.get("name") or "").strip()
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args)
                    if not isinstance(args, dict):
                        return None, None, "bad_args"
                    tc_id = tc.get("id") or f"call_{len(id_to_name)}"
                    id_to_name[tc_id] = name
                    if name not in seen_tools:
                        seen_tools.add(name)
                        used_tools.append(name)
                    tcs.append(
                        {
                            "id": tc_id,
                            "type": tc.get("type", "function"),
                            "function": {"name": name, "arguments": args},
                        }
                    )
                msg["tool_calls"] = tcs
        elif role == "tool":
            msg["content"] = content
            tcid = m.get("tool_call_id")
            if tcid is not None:
                msg["tool_call_id"] = tcid
            tname = m.get("name") or (id_to_name.get(tcid) if tcid else None)
            if not tname:
                return None, None, "missing_tool_name"
            msg["name"] = tname
        else:
            msg["content"] = content
        msgs.append(msg)

    tools = [global_schemas[n] for n in used_tools if n in global_schemas] or None
    return msgs, tools, "ok"


def build_assistant_mask(ids, start_id, eot_id, eom_id, asst_prefix_ids):
    """Fallback assistant mask: 1 from `<|start|>assistant...` through `<|eot|>` or `<|eom|>`."""
    n = len(ids)
    plen = len(asst_prefix_ids)
    mask = [0] * n
    i = 0
    while i < n:
        if ids[i] == start_id and ids[i + 1 : i + 1 + plen] == asst_prefix_ids:
            j = i
            while j < n:
                mask[j] = 1
                if ids[j] == eot_id or ids[j] == eom_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return mask


def slice_to_complete_assistant_turn(ids, mask, end_ids, max_len):
    """Slice cleanly at the last complete assistant `<|eot|>` / `<|eom|>` within max_len."""
    if len(ids) <= max_len:
        return ids, mask
    for k in range(max_len - 1, -1, -1):
        if mask[k] == 1 and ids[k] in end_ids:
            return ids[: k + 1], mask[: k + 1]
    return [], []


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


def prepare_samples(tokenizer, dry_run_limit: int = 0):
    start_id = tokenizer.convert_tokens_to_ids("<|start|>")
    eot_id = tokenizer.convert_tokens_to_ids("<|eot|>")
    eom_id = tokenizer.convert_tokens_to_ids("<|eom|>")
    asst_prefix_ids = tokenizer.encode("assistant", add_special_tokens=False)
    end_ids = {x for x in (eot_id, eom_id) if x is not None and x >= 0}
    print(
        f"Anchors: <|start|>={start_id}, <|eot|>={eot_id}, <|eom|>={eom_id}, "
        f"assistant={asst_prefix_ids}",
        flush=True,
    )

    raw_ds = load_dataset(DATASET_ID, split=DATASET_SPLIT)
    finals = [
        r
        for r in raw_ds
        if r.get("assistant_step") == r.get("assistant_steps")
        and (INCLUDE_SEED_AUTHORING or r.get("category") != "seed-authoring")
    ]
    print(f"Loaded {len(raw_ds)} cumulative rows -> {len(finals)} unique complete trajectories", flush=True)
    global_schemas = build_global_tool_schemas(finals)
    print(f"Synthesized {len(global_schemas)} OpenAI tool schemas", flush=True)

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(finals))
    if dry_run_limit > 0:
        order = order[:dry_run_limit]

    train_data, eval_data = [], []
    stats = Counter()

    for idx in order:
        if MAX_SAMPLES > 0 and (len(train_data) + len(eval_data)) >= MAX_SAMPLES:
            break
        row = finals[int(idx)]
        try:
            msgs, tools, status = convert_row(row, global_schemas)
            if status != "ok":
                stats[f"skip_{status}"] += 1
                continue
            enc = tokenizer.apply_chat_template(
                msgs,
                tools=tools,
                tokenize=True,
                add_generation_prompt=False,
                return_assistant_tokens_mask=True,
                return_dict=True,
            )
            raw_ids = enc["input_ids"]
            ids = raw_ids[0] if raw_ids and isinstance(raw_ids[0], list) else list(raw_ids)
            raw_mask = enc.get("assistant_masks")
            if raw_mask is not None:
                mask = raw_mask[0] if raw_mask and isinstance(raw_mask[0], list) else list(raw_mask)
            else:
                mask = build_assistant_mask(ids, start_id, eot_id, eom_id, asst_prefix_ids)
            if sum(mask) == 0:
                mask = build_assistant_mask(ids, start_id, eot_id, eom_id, asst_prefix_ids)
            ids, mask = slice_to_complete_assistant_turn(ids, mask, end_ids, MAX_SEQ_LEN)
            if len(ids) < 128 or sum(mask) < 16:
                stats["skip_short"] += 1
                continue
            sample = {"input_ids": ids, "assistant_mask": mask, "category": row.get("category", "")}
            if row.get("split") == "val":
                eval_data.append(sample)
            else:
                train_data.append(sample)
        except Exception as e:
            if stats["skip_err"] < 5:
                print(f"Row error: {type(e).__name__}: {e}", flush=True)
            stats["skip_err"] += 1

    if len(eval_data) < 4 and len(train_data) >= 10:
        val_n = max(4, int(len(train_data) * 0.1))
        eval_data = train_data[:val_n]
        train_data = train_data[val_n:]

    all_samples = train_data + eval_data
    lens = [len(x["input_ids"]) for x in all_samples]
    asst_lens = [sum(x["assistant_mask"]) for x in all_samples]
    print(
        f"Prepared {len(train_data)} train / {len(eval_data)} val samples | skips={dict(stats)}",
        flush=True,
    )
    print(
        f"Seq len: min={min(lens)}, median={int(np.median(lens))}, max={max(lens)}, "
        f"total_tokens={sum(lens):,}, assistant_tokens={sum(asst_lens):,} "
        f"({100 * sum(asst_lens) / sum(lens):.1f}%)",
        flush=True,
    )
    assert stats["skip_redacted"] == 0, f"Unexpected redacted rows: {stats['skip_redacted']}"
    return train_data, eval_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", type=int, default=0, help="Tokenize N samples and exit without loading model")
    cli_args = ap.parse_args()

    t0 = time.time()
    from transformers import AutoTokenizer

    print(f"Loading tokenizer from {MODEL_ID}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if not getattr(tokenizer, "chat_template", None):
        tpl_path = hf_hub_download(MODEL_ID, "chat_template.jinja")
        tokenizer.chat_template = open(tpl_path, "r", encoding="utf-8").read()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_data, eval_data = prepare_samples(tokenizer, dry_run_limit=cli_args.dry_run)

    if cli_args.dry_run > 0:
        sample = train_data[0]
        ids, mask = sample["input_ids"], sample["assistant_mask"]
        masked_toks = [tid for tid, m in zip(ids, mask) if m == 1]
        print("\n=== DRY-RUN SAMPLE DECODED ASSISTANT SPANS (first 800 chars) ===")
        print(tokenizer.decode(masked_toks)[:800])
        print("=== DRY-RUN PASS ===")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    print(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"]
        ).decode(),
        flush=True,
    )

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig, Trainer, TrainingArguments

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
        llm_int8_skip_modules=["vision_tower", "vision_adapter", "vision_projection", "lm_head"],
    )

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    device_map = {
        "model.vision_tower": "cpu",
        "model.vision_adapter": "cpu",
        "model.vision_projection": "cpu",
        "model.language_model": 0,
        "lm_head": 0,
    }
    if vram_gb < 30.0:
        # Free ~2.5 GiB VRAM on 24 GiB GPUs (e.g. L4) by keeping frozen embeddings on CPU.
        device_map["model.language_model.embed_tokens"] = "cpu"
        print(f"Detected {vram_gb:.1f} GiB VRAM (<30 GiB): offloading embed_tokens + vision to CPU", flush=True)
    else:
        print(f"Detected {vram_gb:.1f} GiB VRAM: keeping text model on GPU, vision on CPU", flush=True)

    print(f"Loading {MODEL_ID} in 4-bit NF4...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        device_map=device_map,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    torch.cuda.empty_cache()
    # Keep embed_tokens & lm_head in BF16 (avoid FP32 cast on 202K x 6656 vocab tables).
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.enable_input_require_grads()
    print(f"GPU allocated after 4-bit load (BF16 embeds): {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    target_modules = [
        name
        for name, mod in model.named_modules()
        if TEXT_LINEAR_RE.match(name) and hasattr(mod, "weight")
    ]
    print(
        f"Matched {len(target_modules)} text linear modules (expected 416 for 52-layer Glimmer)",
        flush=True,
    )
    assert len(target_modules) == 416, f"Expected 416 text linear modules, got {len(target_modules)}"

    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=0.0,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    softcap = getattr(getattr(model.config, "text_config", model.config), "final_logit_softcapping", None)
    base_lm = model.get_base_model().model.language_model
    print(
        f"Using ChunkedMaskedTrainer (chunk=256, final_logit_softcapping={softcap}, "
        f"lm_grad_ckpt={getattr(base_lm, 'is_gradient_checkpointing', None)}, "
        f"save_on_cpu={vram_gb < 30.0})",
        flush=True,
    )

    class ChunkedMaskedTrainer(Trainer):
        """Exact cross-entropy only on valid shifted assistant tokens in 256-token checkpointed chunks.
        Avoids materializing [1, T, 202048] FP32 logits (~6.6 GiB at 8K) and skips ~70% masked tokens."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs["labels"]
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            lang_model = base.model.language_model
            lm_head = base.lm_head
            save_ctx = (
                torch.autograd.graph.save_on_cpu(pin_memory=True)
                if (vram_gb < 30.0 and torch.is_grad_enabled())
                else contextlib.nullcontext()
            )
            with save_ctx:
                outputs = lang_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    use_cache=False,
                )
            hidden = outputs.last_hidden_state[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous().to(hidden.device)
            flat_h = hidden.view(-1, hidden.size(-1))
            flat_y = shift_labels.view(-1)
            valid = flat_y != -100
            flat_h = flat_h[valid]
            flat_y = flat_y[valid]
            n_valid = flat_y.numel()
            if n_valid == 0:
                loss = flat_h.sum() * 0.0
                return (loss, outputs) if return_outputs else loss

            def _chunk_ce(h_c, y_c):
                logits_c = lm_head(h_c).float()
                if softcap is not None and softcap > 0:
                    logits_c = torch.tanh(logits_c / softcap) * softcap
                return torch.nn.functional.cross_entropy(logits_c, y_c, reduction="sum")

            chunk_size = 256
            total_loss = flat_h.new_zeros((), dtype=torch.float32)
            use_ckpt = torch.is_grad_enabled() and flat_h.requires_grad
            for i in range(0, n_valid, chunk_size):
                h_c = flat_h[i : i + chunk_size]
                y_c = flat_y[i : i + chunk_size]
                if use_ckpt:
                    c_loss = torch.utils.checkpoint.checkpoint(_chunk_ce, h_c, y_c, use_reentrant=False)
                else:
                    c_loss = _chunk_ce(h_c, y_c)
                total_loss = total_loss + c_loss
            loss = total_loss / n_valid
            return (loss, outputs) if return_outputs else loss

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
        warmup_steps=10,
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        load_best_model_at_end=False,
        prediction_loss_only=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=SEED,
    )

    trainer = ChunkedMaskedTrainer(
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
