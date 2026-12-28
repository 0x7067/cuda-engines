# AGENTS.md

Guidelines for coding agents working in `cuda-engines` — custom SM86 (RTX 3090) C++20 / CUDA inference engines.

## Repository Layout

| Path | Purpose | Binary |
|---|---|---|
| `common/wht4.cuh` | Shared Rademacher Walsh-Hadamard 4-bit Lloyd-Max KV codec (128-dim & 256-dim). Single source of truth for all engines. | header-only |
| `qwen/` | Qwen3.8-27B hybrid GDN/GQA + W4A16/W8A16 Marlin + MTP-5/suffix spec + BF16 vision + bootable appliance (`qwen/appliance/`). | `qwen/build/qwen-cuda` |
| `qwen4/` | Qwen4-35B-A3B hybrid GDN/QSA + 256-expert MoE + Hyper-Connections + PLE + native DFlash 2/MTP + BF16 vision + LRU prefix cache. | `qwen4/build/qwen4-cuda` |
| `qwen4/strata/` | Separate IQ3_XXS Strata + DFlash 2 experiment, SM86 patch, container ABI checker, and live deployment evidence. | external |
| `inkling/` | Inkling-2-Mini-Unbound v3 looped 128-expert NVFP4/MXFP8 MoE + WHT-KV4 512K + BF16 SWA + DSpark spec + LoRA merge + BF16 vision. | `inkling/build/inkling-cuda` |

## Toolchain & Build Commands

All three sub-Makefiles target **SM86 (`-arch=sm_86`)**, **C++20 (`-std=c++20`)**, **static CUDA runtime (`-cudart static`)**, and **CUDA 13.2** (configured via `CUDA_ROOT` in each engine's `Makefile`).

```bash
make all           # build qwen-cuda, qwen4-cuda, inkling-cuda
make qwen          # build qwen/build/qwen-cuda
make qwen4         # build qwen4/build/qwen4-cuda
make inkling       # build inkling/build/inkling-cuda
make tests         # build test binaries across all engines
make check-static  # verify no direct __constant__ WHT4 LUT indexing
make check         # run check-static + all core CPU/GPU unit tests + qwen4 --self-test
make clean         # remove build/ in all three engines
```

Compile and run `make check` on AX's RTX 3080 instead of this host's 3090. For a cold build use `bb ax run --timeout 900 --hand gpu-box 'make CUDA_ROOT=$CUDA_ROOT all && make CUDA_ROOT=$CUDA_ROOT check'` directly. Add `--include PATH` before the quoted command for each required untracked file. The full build can exceed the 240-second `sandbox_run` limit. Use `sandbox_run` with `hand='gpu-box'` for shorter checks. The sandbox has CUDA 13.2 but no model packs, and only 10 GB of GPU memory. Run full-model commands and anything you will report as a 3090 number on `denguinho-server`.

Additional engine-specific test targets not in `make check`:
- `qwen/`: `./qwen/build/test_tokenizer`, `./qwen/build/test_loader`, `./qwen/build/test_gemm`, `./qwen/build/test_vision`, `./qwen/build/qwen-cuda --self-test`
- `inkling/`: `make -C inkling cpu-tests` (`test_tokenizer`, `test_parsers`, `test_loader`), `./inkling/build/inkling-cuda --self-test`
- `qwen4/`: `bash qwen4/tests/compare_mtp.sh <model.qbin> <tokenizer.json>`, `python3 qwen4/tests/check_live_prefix.py <port>`

## Mandatory Invariants & Guardrails

### 1. Never directly index `__constant__` WHT4 LUTs
Divergent 4-bit nibbles across a 32-lane warp serialize `__constant__` memory broadcasts up to 16×.
- Always include `../../common/wht4.cuh`.
- Call `wht4_load_lut_reg(lane)` once before the KV loop and `wht4_dequant_nibble(lut_reg, nibble)` inside the loop (single-cycle `__shfl_sync`).
- Never duplicate `WHT4_LUT` or `WHT4_CODEBOOK` in engine sources. `make check-static` enforces this.

### 2. Preserve GLIBC / Container ABI Compatibility
The build host (`denguinho-server`) may have a newer glibc than the Ubuntu 24.04 serving container (`GLIBC <= 2.38/2.39`).
- Keep `-fno-math-errno` in both `CXXFLAGS` and `NVCCFLAGS` (`-Xcompiler`) in all Makefiles so math intrinsics do not bind to newer `libm` symbols.
- Keep `-cudart static` and zero external runtime library dependencies beyond `libc`/`libstdc++`/`libcuda`/`libdl`/`libpthread`/`librt`.
- For Strata builds, always run `qwen4/strata/check_container_abi.sh /path/to/strata` before rollout.

### 3. Determinism, Parity, and CUDA Graph Contracts
- Speculative decoding (MTP, DFlash 2, DSpark, suffix) must remain bit-exact against non-speculative greedy decoding (`--self-test` and `--bench-suite` parity checks must report `EXACT`).
- Parallel reductions and argmax kernels must preserve deterministic tie-breaking (lowest index wins) and handle NaN/Inf cleanly (`qwen4/tests/test_decode_reductions.cu`).
- Sampled CUDA graphs must read sampling parameters from device-resident structs so changing `top_k` / penalties does not trigger graph re-capture.
- When optimizing hot kernels, check register counts and spill stats (`--ptxas-options=-v`); avoid introducing local-memory spills.

### 4. Single-GPU Exclusivity & Fast-Fail Verification
This host has one RTX 3090 (24 GiB).
- **Never run two full-model engines simultaneously** — they will OOM.
- **Always run `make check` first** (synthetic weights, seconds to run) to catch numerical/regression bugs before loading a 15–28 GiB `.qbin`/`.ibin` pack.
- Run full-model commands (`--bench`, `--bench-suite`, `--verify-golden`) through `scripts/with-gpu <command>`. It suspends llama's Flux Kustomization, stops `apps/llama`, waits for the GPU and restores both afterward. Scaling `apps/llama` by hand fails mid-run because Flux scales it back up.

### 5. Storage Hygiene
- Never write `.qbin`, `.ibin`, or model weights onto the root NVMe OS SSD.
- Keep model packs and caches under `/data/development/llama-serving/` or `/data/development/model-cache/`.

## Staging & Deployment

Live serving runs via Kubernetes (`apps/llama` / `llama-swap`) managed in the separate `docker-services` repository (`k8s/workloads/apps/llama/`).
- Staged binary directories on this host:
  - `/data/development/llama-serving/qwen-cuda/qwen-cuda` (use `qwen/scripts/stage.sh` for atomic staging + sha256)
  - `/data/development/llama-serving/qwen4-cuda/qwen4-cuda`
  - `/data/development/llama-serving/inkling-cuda/inkling-cuda`
- Always stage binaries atomically (`cp` to `.tmp` + `chmod 0755` + `mv -f`) so running processes do not hit `ETXTBSY`.

## Documentation & Benchmark Hygiene

For small kernel gains, start the full-model comparison with balanced
rounds on one resident model. Alternate ABBA and BAAB (A = baseline,
B = candidate) on matched inputs and cache lengths. This checks both
run orders in one GPU reservation. See the [Pi repeat](qwen/README.md#gdn-preparation-during-verification)
and [four-slot Glimmer test](glimmer/turbo/README.md#q4_0-tile-unpack).

When landing performance changes:
1. Run `make all && make check` and verify all unit/self-tests pass.
2. Record exact hardware/config (`RTX 3090`, KV cache mode, `--ctx`, greedy vs sampled, parity status) when reporting numbers.
3. Keep `README.md` (and engine-specific docs like `qwen4/PERFORMANCE-3090.md`, `qwen/README.md`, `inkling/README.md`) in sync with verified results. Do not mix lower-precision experiments (e.g., Strata IQ3_XXS) into equal-quality comparisons with W4A16 engines without calling out the precision difference.
