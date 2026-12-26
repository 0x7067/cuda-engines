"""Stage-2 chunked-CE DPO on Colab A100 starting from the saved Stage-1 SFT LoRA adapter.

Uses 512-token chunked cross-entropy over Qwen4's 248K vocabulary so log-prob computation
uses <0.5 GB VRAM instead of 10 GB, and computes reference log-probs via disable_adapter().
"""

import unsloth  # noqa: E402, F401
import gc
import json
import os
import random
import shutil
import time

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
SFT_ADAPTER_DIR = os.environ.get("SFT_ADAPTER_DIR", "/content/design-v2-out/sft-only-lora")
DPO_JSONL = os.environ.get("DPO_JSONL", "/content/design_dpo_v2.jsonl")
OUT_DIR = os.environ.get("OUT_DIR", "/content/design-v2-out/sft-dpo-lora")
RUN_NAME = os.environ.get("RUN_NAME", "qwen4-heretic-design-v2-fable-r32-sft-dpo")

MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "14336"))
DPO_LR = float(os.environ.get("DPO_LR", "5e-6"))
DPO_BETA = float(os.environ.get("DPO_BETA", "0.1"))
DPO_EPOCHS = int(os.environ.get("DPO_EPOCHS", "1"))
DPO_GRAD_ACCUM = int(os.environ.get("DPO_GRAD_ACCUM", "4"))
SEED = int(os.environ.get("SEED", "42"))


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
    if len(ids) > max_len:
        return [], []
    return ids, mask


def chunked_avg_logprob(model, input_ids: torch.Tensor, labels: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Compute length-normalized assistant log-prob using lm_head on 512-token hidden chunks."""
    # Run backbone only (avoid materializing full [1, T, 248320] logits tensor)
    base_lm = model.base_model.model
    backbone = base_lm.model
    lm_head = base_lm.lm_head

    out = backbone(input_ids=input_ids, use_cache=False)
    hidden = out.last_hidden_state[:, :-1, :]  # [1, T-1, H]
    target = labels[:, 1:]  # [1, T-1]
    T = hidden.shape[1]

    total_nll = hidden.new_zeros((), dtype=torch.float32)
    total_tok = 0
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        t_chunk = target[0, s:e]
        valid = t_chunk != -100
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            continue
        h_chunk = hidden[0, s:e, :][valid]  # [n_valid, H]
        t_valid = t_chunk[valid]
        logits = lm_head(h_chunk).float()  # [n_valid, V] — at most 512x248K = 0.5 GB
        nll = F.cross_entropy(logits, t_valid, reduction="sum")
        total_nll = total_nll + nll
        total_tok += n_valid

    return -total_nll / max(total_tok, 1)


def main():
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if not getattr(tokenizer, "chat_template", None):
        tpl_path = hf_hub_download(MODEL_ID, "tokenizer-compat/chat_template.jinja")
        tokenizer.chat_template = open(tpl_path, "r", encoding="utf-8").read()
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_prefix_ids = tokenizer.encode("assistant\n", add_special_tokens=False)

    pairs = []
    with open(DPO_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            c_ids, c_mask = encode_messages(
                tokenizer, row["prompt"] + [{"role": "assistant", "content": row["chosen"]}],
                im_start_id, im_end_id, asst_prefix_ids, MAX_SEQ_LEN,
            )
            r_ids, r_mask = encode_messages(
                tokenizer, row["prompt"] + [{"role": "assistant", "content": row["rejected"]}],
                im_start_id, im_end_id, asst_prefix_ids, MAX_SEQ_LEN,
            )
            if len(c_ids) < 256 or len(r_ids) < 256 or sum(c_mask) < 128 or sum(r_mask) < 128:
                continue
            pairs.append((c_ids, c_mask, r_ids, r_mask))
    print(f"Loaded {len(pairs)} DPO pairs (max_len={MAX_SEQ_LEN})", flush=True)

    from unsloth import FastModel

    model, _ = FastModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=True,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, SFT_ADAPTER_DIR, is_trainable=True)
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    device = next(model.parameters()).device
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=DPO_LR, weight_decay=0.01)
    rng = random.Random(SEED)
    model.train()

    # Precompute reference logprobs once with adapter disabled (halves forward passes!)
    print("Precomputing reference log-probs (adapter disabled)...", flush=True)
    ref_scores = []
    with torch.no_grad(), model.disable_adapter():
        for i, (c_ids, c_mask, r_ids, r_mask) in enumerate(pairs, 1):
            c_in = torch.tensor([c_ids], dtype=torch.long, device=device)
            c_lb = torch.tensor([[t if m else -100 for t, m in zip(c_ids, c_mask)]], dtype=torch.long, device=device)
            r_in = torch.tensor([r_ids], dtype=torch.long, device=device)
            r_lb = torch.tensor([[t if m else -100 for t, m in zip(r_ids, r_mask)]], dtype=torch.long, device=device)
            rc = float(chunked_avg_logprob(model, c_in, c_lb).item())
            rr = float(chunked_avg_logprob(model, r_in, r_lb).item())
            ref_scores.append((rc, rr))
            del c_in, c_lb, r_in, r_lb
            if i % 15 == 0 or i == len(pairs):
                print(f"  ref [{i}/{len(pairs)}] rc={rc:.4f} rr={rr:.4f}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Running {DPO_EPOCHS} epoch(s) of chunked DPO...", flush=True)
    order = list(range(len(pairs)))
    step = 0
    for ep in range(DPO_EPOCHS):
        rng.shuffle(order)
        opt.zero_grad()
        acc_loss = 0.0
        acc_margin = 0.0
        acc_n = 0
        for idx, pid in enumerate(order, 1):
            c_ids, c_mask, r_ids, r_mask = pairs[pid]
            rc, rr = ref_scores[pid]
            c_in = torch.tensor([c_ids], dtype=torch.long, device=device)
            c_lb = torch.tensor([[t if m else -100 for t, m in zip(c_ids, c_mask)]], dtype=torch.long, device=device)
            r_in = torch.tensor([r_ids], dtype=torch.long, device=device)
            r_lb = torch.tensor([[t if m else -100 for t, m in zip(r_ids, r_mask)]], dtype=torch.long, device=device)

            # Decoupled DPO backward: compute exact scalar weight under no_grad, then backward
            # chosen and rejected separately so only ONE autograd graph lives in VRAM at a time.
            scale = DPO_BETA * 20.0
            with torch.no_grad():
                pc_val = float(chunked_avg_logprob(model, c_in, c_lb).item())
                pr_val = float(chunked_avg_logprob(model, r_in, r_lb).item())
            diff_val = (pc_val - rc) - (pr_val - rr)
            loss_val = float(-F.logsigmoid(torch.tensor(scale * diff_val)).item())
            w = float(-scale * torch.sigmoid(torch.tensor(-scale * diff_val)).item()) / DPO_GRAD_ACCUM

            pol_c = chunked_avg_logprob(model, c_in, c_lb)
            (w * pol_c).backward()
            del pol_c
            torch.cuda.empty_cache()

            pol_r = chunked_avg_logprob(model, r_in, r_lb)
            (-w * pol_r).backward()
            del pol_r
            torch.cuda.empty_cache()

            acc_loss += loss_val
            acc_margin += diff_val
            acc_n += 1
            del c_in, c_lb, r_in, r_lb

            if idx % DPO_GRAD_ACCUM == 0 or idx == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 0.3)
                opt.step()
                opt.zero_grad()
                step += 1
                print(
                    f"[DPO ep={ep+1} step={step}] loss={acc_loss/acc_n:.4f} margin={acc_margin/acc_n:+.4f}",
                    flush=True,
                )
                acc_loss = 0.0
                acc_margin = 0.0
                acc_n = 0
                torch.cuda.empty_cache()

    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    zip_path = shutil.make_archive(f"/content/{RUN_NAME}", "zip", OUT_DIR)
    print(f"DPO DONE in {(time.time()-t0)/60:.1f} min -> {zip_path} ({os.path.getsize(zip_path)/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
