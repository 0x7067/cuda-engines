# Qwen4 single-user greedy decode

2026-12-10T08:34:36.442861-03:00 — preflight only. Keep deployed W4/W8 pack, WHT4 cache, 262144 context, single sequence and exact greedy tokens. Control is the observed serving argv, not repository README numbers. No candidate qualified.

Single GPU occupied by apps/llama (22210 MiB model). CPU governor powersave. Do not change the profile or interrupt service without a maintenance window. Preserve existing unrelated appliance edits.

Next: drain and reserve GPU; arm memory and power guards; run make check, bandwidth/GEMM calibration, then isolated live-control baseline. Compare one change between two controls on the same six or more greedy prompts; inspect token IDs and both long-context retrieval gates before promotion. Restore service and profile.

## Maintenance run — 2026-12-10

Drained apps/llama, reserved GPU, passed `make check`, calibrated copy and GEMM, then ran the staged binary serially at the production context with reasoning off, temperature zero, unique prefill documents and upstream bench.py fixed six-prompt panel (512-token cap). Harness revision fda968e7fc1996aa23c67139c755fe541c9d4be0. Control, one-slot, control, no-suffix, control. See ledger.jsonl for individual timings, telemetry.jsonl for output hashes and sampled residency. GPU limit 24,320 MiB, minimum host MemAvailable 2 GiB, governor/power limit/exclusivity guarded. GPU memory is total device used, host anon separate. Startup includes filesystem-cache effects, not controlled cold disk load.

- Control medians: 196.77, 193.74, 193.55 tok/s. Six output hashes stable across controls.
- Remove `--parallel-text`: 196.52 tok/s, within control spread. Same six decoded text hashes; saves 1,826 MiB of device memory. Reject for speed; sacrifices second slot.
- Remove `--spec-suffix`: 204.19 tok/s vs 193.74/193.55, but 0/6 returned text hashes match controls. Reject for lossless requirement. Cause of divergence not diagnosed.
- No new best. Half/full context retrieval and soak not run; configuration alone does not prove capacity. Not a measured kernel plateau. Next investigate first differing greedy token between suffix and non-suffix and profile the staged binary. Do not repeat the same switches without new evidence.
- Restored original Kubernetes deployment, routing and reconciliation. Pod 2/2, service /health OK, original staged executable resident on GPU. No candidate deployed. Re-pulling the pinned image delayed service restoration; preflight image retention before another maintenance window.
