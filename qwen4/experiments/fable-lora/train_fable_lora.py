"""Fine-tune base ukisai/Swift-Qwen4-35B-A3B on clean verified Claude Fable 5 traces
(DSFFGFG456/fable-5-coding-and-debugging-traces, 0 redacted placeholders) using 4-bit QLoRA
targeting ONLY the 250 dense projections in qwen4-cuda's SWIFTW8 overlay.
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

MODEL_ID = os.environ.get("MODEL_ID", "ukisai/Swift-Qwen4-35B-A3B")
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

_DEFAULT_OUT = (
    "/content/drive/MyDrive/cuda-engines/swift-qwen4-fable5-clean-out"
    if os.path.isdir("/content/drive/MyDrive")
    else "/content/swift-qwen4-fable5-clean-out"
)
OUT_DIR = os.environ.get("OUT_DIR", _DEFAULT_OUT)
RUN_NAME = os.environ.get("RUN_NAME", "swift-qwen4-base-fable5-clean-r16")

SWIFTW8_RE = re.compile(
    r".*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
    r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$"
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
            if tname:
                msg["name"] = tname
        else:
            msg["content"] = content
        msgs.append(msg)

    tools = [global_schemas[n] for n in used_tools if n in global_schemas] or None
    return msgs, tools, "ok"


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


def build_assistant_mask(ids, im_start_id, im_end_id, asst_prefix_ids, empty_think_ids=None):
    """Mask 1 only on assistant turn tokens (after `<|im_start|>assistant\\n` through `<|im_end|>`),
    excluding empty `<think></think>` prefixes so non-reasoning turns never suppress thinking."""
    n = len(ids)
    plen = len(asst_prefix_ids)
    elen = len(empty_think_ids) if empty_think_ids else 0
    mask = [0] * n
    i = 0
    while i < n:
        if ids[i] == im_start_id and ids[i + 1 : i + 1 + plen] == asst_prefix_ids:
            j = i + 1 + plen
            if elen > 0 and ids[j : j + elen] == empty_think_ids:
                j += elen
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
    """Slice cleanly at the last complete assistant `<|im_end|>` within max_len."""
    if len(ids) <= max_len:
        return ids, mask
    for k in range(max_len - 1, -1, -1):
        if mask[k] == 1 and ids[k] == im_end_id:
            return ids[: k + 1], mask[: k + 1]
    return [], []


def prepare_samples(tokenizer, dry_run_limit: int = 0):
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_prefix_ids = tokenizer.encode("assistant\n", add_special_tokens=False)
    empty_think_ids = tokenizer.encode("<think></think>", add_special_tokens=False)
    print(
        f"Assistant mask anchors: <|im_start|>={im_start_id}, <|im_end|>={im_end_id}, "
        f"assistant\\n={asst_prefix_ids}, empty_think={empty_think_ids}",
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
                return_dict=True,
                preserve_thinking=True,
            )
            raw_ids = enc["input_ids"]
            ids = raw_ids[0] if raw_ids and isinstance(raw_ids[0], list) else list(raw_ids)
            mask = build_assistant_mask(ids, im_start_id, im_end_id, asst_prefix_ids, empty_think_ids)
            ids, mask = slice_to_complete_assistant_turn(ids, mask, im_end_id, MAX_SEQ_LEN)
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

    # Fallback split if val is tiny (e.g. dry-run)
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
        tpl_path = hf_hub_download(MODEL_ID, "tokenizer-compat/chat_template.jinja")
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

    from accelerate import init_empty_weights
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration, Trainer, TrainingArguments

    def _quant_int4_group(w_bf16: torch.Tensor, group_size: int = 128):
        """Symmetric group-wise INT4 quantization along last dim of [E, Out, In]."""
        E, O, I = w_bf16.shape
        assert I % group_size == 0
        w_g = w_bf16.float().view(E, O, I // group_size, group_size)
        scale = (w_g.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
        q = (torch.round(w_g / scale).clamp(-8, 7).to(torch.int8) + 8).view(E, O, I).to(torch.uint8)
        packed = (q[..., 0::2] & 0x0F) | ((q[..., 1::2] & 0x0F) << 4)
        return packed.contiguous(), scale.squeeze(-1).to(torch.bfloat16).contiguous()

    def _dequant_int4_batch(packed_3d: torch.Tensor, scale_3d: torch.Tensor, group_size: int = 128):
        """Dequantize [E, Out, In // 2] + [E, Out, In // group_size] -> [E, Out, In] BF16."""
        E, O, half_I = packed_3d.shape
        I = half_I * 2
        lo = (packed_3d & 0x0F).to(torch.bfloat16).sub_(8.0)
        hi = ((packed_3d >> 4) & 0x0F).to(torch.bfloat16).sub_(8.0)
        w = torch.stack((lo, hi), dim=-1).view(E, O, I // group_size, group_size)
        del lo, hi
        w.mul_(scale_3d.unsqueeze(-1))
        return w.view(E, O, I)

    class _GroupedInt4Linear(torch.autograd.Function):
        """Bit-exact grouped GEMM via torch._grouped_mm with on-the-fly INT4 dequantization.
        Frees the dequantized BF16 expert weights immediately after forward/backward (~0 GB saved weights)."""

        @staticmethod
        def forward(ctx, x, packed_all, scale_all, active_idx, offs):
            ctx.save_for_backward(packed_all, scale_all, active_idx, offs)
            w = _dequant_int4_batch(packed_all[active_idx], scale_all[active_idx])
            return torch._grouped_mm(x, w.transpose(1, 2), offs=offs)

        @staticmethod
        def backward(ctx, grad_out):
            packed_all, scale_all, active_idx, offs = ctx.saved_tensors
            w = _dequant_int4_batch(packed_all[active_idx], scale_all[active_idx])
            grad_x = torch._grouped_mm(grad_out.contiguous(), w, offs=offs)
            return grad_x, None, None, None, None

    class Int4GroupedExperts(torch.nn.Module):
        """Frozen group-128 INT4 routed MoE experts (~16.5 GiB total across 40 layers vs 64.4 GiB BF16)
        executed with a single zero-sync torch._grouped_mm CUTLASS kernel per projection."""

        def __init__(self, orig_experts):
            super().__init__()
            self.num_experts = orig_experts.num_experts
            self.hidden_dim = orig_experts.hidden_dim
            self.intermediate_dim = orig_experts.intermediate_dim
            self.act_fn = orig_experts.act_fn
            self.register_buffer("gu_q", None, persistent=False)
            self.register_buffer("gu_s", None, persistent=False)
            self.register_buffer("dn_q", None, persistent=False)
            self.register_buffer("dn_s", None, persistent=False)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            T, K = top_k_index.shape
            flat_experts = top_k_index.reshape(-1)
            flat_weights = top_k_weights.reshape(-1)
            with torch.no_grad():
                order = torch.argsort(flat_experts)
                sorted_experts = flat_experts[order]
                sorted_tokens = torch.div(order, K, rounding_mode="floor")
                counts = torch.bincount(sorted_experts, minlength=self.num_experts)
                active_idx = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
                offs = torch.cumsum(counts[active_idx], dim=0, dtype=torch.int32)

            sorted_x = hidden_states[sorted_tokens].to(torch.bfloat16).contiguous()
            sorted_w = flat_weights[order].unsqueeze(-1)
            gu = _GroupedInt4Linear.apply(sorted_x, self.gu_q, self.gu_s, active_idx, offs)
            gate, up = gu.chunk(2, dim=-1)
            mid = (self.act_fn(gate) * up).contiguous()
            y = _GroupedInt4Linear.apply(mid, self.dn_q, self.dn_s, active_idx, offs)
            y = (y * sorted_w).to(hidden_states.dtype)

            final_hidden_states = torch.zeros_like(hidden_states)
            final_hidden_states.index_add_(0, sorted_tokens, y)
            return final_hidden_states

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"Detected {vram_gb:.1f} GiB VRAM: streaming load (BF16 dense + INT4-g128 routed experts on GPU, PLE ngram on CPU)", flush=True)

    snap_dir = snapshot_download(MODEL_ID)
    cfg = AutoConfig.from_pretrained(snap_dir, trust_remote_code=True)
    with init_empty_weights():
        model = Qwen4MoeForConditionalGeneration(cfg)

    # Replace 3D BF16 experts with INT4-g128 experts before loading
    for layer in model.model.language_model.layers:
        layer.mlp.experts = Int4GroupedExperts(layer.mlp.experts)

    # Materialize tiny non-persistent RoPE + PLE index buffers on GPU
    lm = model.model.language_model
    lm.rotary_emb = type(lm.rotary_emb)(cfg.text_config).to("cuda:0")
    ple_emb = lm.layers[1].ple.ple_embedding
    ple_emb.register_buffer(
        "ngram_heads_vocab_sizes",
        torch.tensor(ple_emb.head_vocab_sizes, dtype=torch.long, device="cuda:0"),
        persistent=False,
    )
    ple_emb.register_buffer(
        "ngram_heads_offsets",
        torch.tensor(ple_emb.head_offsets, dtype=torch.long, device="cuda:0"),
        persistent=False,
    )

    # Pre-allocate single contiguous BF16 PLE ngram table on CPU (38.15 GiB, zero concat copy spike)
    ngram_shape = tuple(ple_emb.ngram_embedding.weight.shape)
    print(f"Allocating CPU PLE ngram_embedding table {ngram_shape} BF16...", flush=True)
    ngram_cpu = torch.empty(ngram_shape, dtype=torch.bfloat16, device="cpu")
    ple_emb.ngram_embedding.weight = torch.nn.Parameter(ngram_cpu, requires_grad=False)

    # Stream through safetensors shards one file at a time
    index = json.load(open(os.path.join(snap_dir, "model.safetensors.index.json"), "r", encoding="utf-8"))
    weight_map = index["weight_map"]
    by_file = defaultdict(list)
    for k, fname in weight_map.items():
        if k.startswith("mtp.") or k.startswith("model.visual."):
            continue
        by_file[fname].append(k)

    def _set_param_or_buf(root, dotted_name, tensor):
        parts = dotted_name.split(".")
        mod = root
        for p in parts[:-1]:
            mod = getattr(mod, p)
        leaf = parts[-1]
        if leaf in mod._buffers:
            mod._buffers[leaf] = tensor
        else:
            setattr(mod, leaf, torch.nn.Parameter(tensor, requires_grad=False))

    shard_re = re.compile(r".*ngram_embedding\.shard_(\d+)\.weight$")
    exp_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
    ngram_shards_loaded = 0
    experts_quantized = 0
    other_loaded = 0
    shard_rows = None

    for fi, (fname, keys) in enumerate(sorted(by_file.items()), 1):
        fpath = os.path.join(snap_dir, fname)
        with safe_open(fpath, framework="pt", device="cpu") as f:
            for k in keys:
                m_sh = shard_re.match(k)
                if m_sh:
                    s_idx = int(m_sh.group(1))
                    t = f.get_tensor(k).to(torch.bfloat16)
                    if shard_rows is None:
                        shard_rows = t.shape[0]
                    ngram_cpu[s_idx * shard_rows : (s_idx + 1) * shard_rows].copy_(t)
                    del t
                    ngram_shards_loaded += 1
                    continue
                m_ex = exp_re.match(k)
                if m_ex:
                    l_idx = int(m_ex.group(1))
                    which = m_ex.group(2)
                    t_gpu = f.get_tensor(k).to(device="cuda:0", dtype=torch.bfloat16)
                    q, s = _quant_int4_group(t_gpu, group_size=128)
                    del t_gpu
                    ex_mod = lm.layers[l_idx].mlp.experts
                    if which == "gate_up_proj":
                        ex_mod.gu_q = q
                        ex_mod.gu_s = s
                    else:
                        ex_mod.dn_q = q
                        ex_mod.dn_s = s
                    experts_quantized += 1
                    continue
                t = f.get_tensor(k).to(device="cuda:0")
                _set_param_or_buf(model, k, t)
                other_loaded += 1
        if fi % 8 == 0 or fi == len(by_file):
            print(
                f"Loaded shard {fi}/{len(by_file)} | ngram_shards={ngram_shards_loaded}/128 "
                f"experts_int4={experts_quantized}/80 other={other_loaded} | "
                f"GPU={torch.cuda.memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )

    assert ngram_shards_loaded == 128, f"Expected 128 ngram shards, got {ngram_shards_loaded}"
    assert experts_quantized == 80, f"Expected 80 expert tensors, got {experts_quantized}"
    meta_text_params = [n for n, p in model.named_parameters() if p.is_meta and not n.startswith("model.visual.")]
    meta_text_bufs = [n for n, b in model.named_buffers() if b.is_meta and not n.startswith("model.visual.")]
    assert not meta_text_params and not meta_text_bufs, f"Unloaded meta tensors: {meta_text_params} {meta_text_bufs}"

    # Drop unused meta visual tower and mark explicit device placement so Accelerate never calls model.to(cuda)
    model.model.visual = torch.nn.Identity()
    dmap = {
        "model.language_model": 0,
        "lm_head": 0,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": "cpu",
    }
    model.hf_device_map = dmap

    torch.cuda.empty_cache()
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    print(f"GPU allocated after streaming load (BF16 dense + INT4 experts): {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    target_modules = [
        name
        for name, mod in model.named_modules()
        if SWIFTW8_RE.match(name) and hasattr(mod, "weight")
    ]
    print(f"Matched {len(target_modules)} SWIFTW8 dense modules (expected 250)", flush=True)
    assert len(target_modules) == 250, f"Expected 250 SWIFTW8 modules, got {len(target_modules)}"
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
    model.hf_device_map = dmap

    model.print_trainable_parameters()

    base_lm = model.get_base_model().model.language_model
    print(
        f"Using ChunkedMaskedTrainer (chunk=256, lm_grad_ckpt={getattr(base_lm, 'is_gradient_checkpointing', None)}, "
        f"save_on_cpu={vram_gb < 30.0})",
        flush=True,
    )

    class ChunkedMaskedTrainer(Trainer):
        """Exact cross-entropy only on valid shifted assistant tokens in 256-token checkpointed chunks.
        Avoids materializing [1, T, 248320] FP32 logits (~8.1 GiB at 8K) and skips ~70% masked tokens."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.model_accepts_loss_kwargs = False

        def _move_model_to_device(self, model, device):
            # Preserve our manual GPU/CPU placement (CPU PLE ngram table + GPU dense/INT4 experts)
            return model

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
