# Design LoRA & Frontier Design Benchmark (FDB) Harness

Reusable evaluation, judge calibration, dataset generation, and QLoRA/DPO scripts for improving local web-design quality on `cuda-engines`, anchored to [`contralabs/Frontier-Design-Benchmark`](https://huggingface.co/datasets/contralabs/Frontier-Design-Benchmark) (`CC-BY-4.0`, 12 held-out public briefs).

## Scripts

| File | Purpose |
|---|---|
| `render_site.py` | Serves static sites locally and renders desktop (`1440×900`) + mobile (`390×844`) screenshots in headless Chrome with deterministic hygiene checks (JS errors, broken images, horizontal overflow). |
| `calibrate_judge.py` | Validates a candidate VLM judge against FDB's 360 human designer pairwise votes (both AB/BA orders) and 191 rubric scores. `claude-fable-5-2` achieved **100% position consistency (20/20)** and **80.0% human agreement (16/20)**, with `0.630` Spearman / `0.777` structure Pearson. |
| `eval_local.py` | Runs an OpenAI-compatible local endpoint across FDB's 12 held-out public briefs (with real `./inputs/` brand assets) and renders every output. |
| `score_eval.py` | Computes calibrated VLM rubric scores, blind AB/BA head-to-head win rates against another local run or FDB anchor (e.g. `qwen3.8-max-prime`), and generates a blind `review_ab.html` gallery. |
| `gen_design_dataset.py` | Generates render-verified, static-first synthetic web design SFT examples (strictly disjoint from FDB's 12 briefs). |
| `gen_dpo_pairs.py` | Generates on-policy `(chosen=teacher, rejected=local base)` preference pairs. |
| `train_qwen4_design_lora.py` | Colab A100 4-bit QLoRA targeting the 250 `SWIFTW8` dense modules in `qwen4-cuda` (merge via `qwen4/experiments/fable-lora/merge_lora_w8.py`). |
| `run_dpo_stage2.py` | Memory-efficient decoupled-backward chunked-`lm_head` Stage-2 DPO for A100-40GB (<0.5 GB logits VRAM). |

## Verified RTX 3090 Results (`qwen4-cuda`, W4 routed + W8 dense + K8V5 + DFlash-2)

| Model | Hygiene | Rubric (all 12) | Rubric (non-clipped) | vs. Base | vs. FDB `qwen3.8-max-prime` |
|---|---:|---:|---:|---:|---:|
| `swift-qwen4-35b-a3b-heretic` (Fable-2K Base) | 11 / 12 | **60.17** | 61.33 (9) | — | 2W – 1T – 9L |
| **`v1` (`r=16`, 82 static-first SFT, staged live)** | **12 / 12** | 53.08 | **62.44** (9) | **7W – 0T – 5L** (**7–2** non-clipped) | **4W – 0T – 8L** |
| `v2-sft-dpo-s05` (`r=32`, 90 SFT + 59 DPO) | 10 / 12 | 58.00 | 61.18 (11) | 4W – 3T – 5L | 3W – 1T – 8L |
| `v3-r16-sft` (`r=16`, 228 golfed-JS SFT) | 8 / 12 | 37.42 | — | 2W – 1T – 9L | 1W – 0T – 11L |

## Key Lesson for Future Iterations
Teachers that emit **minified/golfed single-line JS** with JS-hydrated DOM and `opacity:0` scroll-reveal observers cause catastrophic blank-page regressions when imitated by a 35B MoE (a single syntax/hoisting slip breaks the entire page). Keep future training data **static-first semantic HTML** with readable multi-line progressive-enhancement JS.
