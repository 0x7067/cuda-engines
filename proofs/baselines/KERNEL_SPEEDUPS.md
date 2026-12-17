# RTX 3090 kernel timings

**41 of 47 final workloads were faster on every comparison.** The other six had overlapping timings. The largest median ratio was 3.343× for Inkling routing at 512 rows. At one row, the Inkling router took 2.079 µs instead of 5.887 µs. The full 119-launch AttnRes schedule went from 1,343.024 to 450.048 µs.

The final Qwen3.8 W4 graph at five rows and five Qwen4 MoE workloads had favorable medians but also slower observations. The table retains all of them. The three W4 pilot rows are separate from the final workload count.

## Reading the table

These are synthetic tests on one RTX 3090 with CUDA 13.2 targeting SM86. They use the same shapes, precision and work on both sides. They load no checkpoints and have no decoding policy, KV cache or sampling parameters. [Full-model timings](SPEEDUPS.md) measure the effect on generation.

For each workload, the median ratio divides the baseline median time by the candidate median time. The interval encloses **every** baseline time divided by **every** candidate time for that workload, including readings from different pairs. A row marked **Faster** has a strict lower bound of at least 1. **Overlap** means the bounds include 1.

- The timing column shows microseconds per call, except for AttnRes and W4 Marlin, which time the whole graph. The calls column gives repetitions per implementation × calls per repetition. A logical call may launch several kernels.
- T and M count input rows. C is the ending context length. Qwen3.8 GDN identifies the previous warp or thread-block (CTA) implementation. Compact verification writes decay, key and delta arrays. State mode updates the recurrent state.
- Qwen4 GDN sweeps 30 separate 2 MiB states or reuses one state. Qwen4 MoE uses W4 routed experts with either W4 or W8 shared weights. Both routers time top eight.
- W4 Marlin runs 64 layers of four projections with synthetic input and reused weight matrices. W8 uses K=5120. Large output-head shapes are reduced to fit the test budget. W4 pilot and final use the same dispatch and flags. The final harness adds checks on raw fragments and graph output.

| Kernel | Shape | Pairs × calls | Median µs before and after | Median ratio | Strict interval | Result |
|---|---|---:|---:|---:|---:|---|
| Inkling router | T=1 | 6 × 256 | 5.887 → 2.079 | 2.832× | (2.816, 2.844) | Faster |
| Inkling router | T=8 | 6 × 256 | 5.901 → 2.083 | 2.833× | (2.817, 2.843) | Faster |
| Inkling router | T=512 | 6 × 256 | 8.726 → 2.611 | 3.343× | (3.333, 3.748) | Faster |
| Inkling AttnRes | T=1 | 6 × 119 | 1343.024 → 450.048 | 2.984× | (2.978, 2.999) | Faster |
| Inkling AttnRes | T=8 | 6 × 119 | 1354.240 → 456.016 | 2.970× | (2.948, 2.987) | Faster |
| Inkling AttnRes | T=512 | 6 × 119 | 6095.808 → 2642.272 | 2.307× | (2.123, 2.420) | Faster |
| Qwen3.8 GDN | T=1, CTA, state | 10 × 48 | 11.925 → 7.435 | 1.604× | (1.586, 1.628) | Faster |
| Qwen3.8 GDN | T=2, warp, compact | 10 × 48 | 13.760 → 9.067 | 1.518× | (1.509, 1.535) | Faster |
| Qwen3.8 GDN | T=5, warp, compact | 10 × 48 | 26.759 → 13.714 | 1.951× | (1.944, 1.958) | Faster |
| Qwen3.8 GDN | T=8, warp, compact | 10 × 48 | 39.700 → 18.379 | 2.160× | (2.153, 2.164) | Faster |
| Qwen3.8 GDN | T=4, CTA, compact | 10 × 48 | 26.405 → 12.128 | 2.177× | (2.159, 2.187) | Faster |
| Qwen3.8 GDN | T=5, CTA, compact | 10 × 48 | 31.840 → 13.717 | 2.321× | (2.305, 2.336) | Faster |
| Qwen3.8 GDN | T=6, CTA, compact | 10 × 48 | 37.319 → 15.232 | 2.450× | (2.436, 2.463) | Faster |
| Qwen3.8 GDN | T=2, CTA, state | 10 × 48 | 16.939 → 10.485 | 1.615× | (1.602, 1.636) | Faster |
| Qwen3.8 GDN | T=8, CTA, state | 10 × 48 | 48.661 → 19.115 | 2.546× | (2.526, 2.558) | Faster |
| Qwen3.8 W4 pilot | M=1 | 10 × 256 | 17382.304 → 16657.920 | 1.043× | (1.026, 1.054) | Faster |
| Qwen3.8 W4 pilot | M=5 | 10 × 256 | 18516.785 → 17188.704 | 1.077× | (1.065, 1.095) | Faster |
| Qwen3.8 W4 pilot | M=8 | 10 × 256 | 19107.841 → 17623.441 | 1.084× | (1.015, 1.199) | Faster |
| Qwen3.8 W4 final | M=1 | 10 × 256 | 17061.296 → 16738.256 | 1.019× | (1.005, 1.033) | Faster |
| Qwen3.8 W4 final | M=5 | 10 × 256 | 17807.872 → 17413.024 | 1.023× | (0.875, 1.382) | Overlap |
| Qwen3.8 W4 final | M=8 | 10 × 256 | 18819.968 → 17413.632 | 1.081× | (1.063, 1.092) | Faster |
| Qwen3.8 W8 | M=1, N=81920 | 10 × 4 | 465.992 → 454.744 | 1.025× | (1.011, 1.037) | Faster |
| Qwen3.8 W8 | M=1, N=34816 | 10 × 4 | 200.552 → 193.664 | 1.036× | (1.014, 1.048) | Faster |
| Qwen3.8 W8 | M=5, N=81920 | 10 × 4 | 488.064 → 464.348 | 1.051× | (1.022, 1.063) | Faster |
| Qwen3.8 W8 | M=5, N=34816 | 10 × 4 | 211.584 → 195.160 | 1.084× | (1.077, 1.096) | Faster |
| Qwen3.8 W8 | M=8, N=81920 | 10 × 4 | 489.724 → 469.728 | 1.043× | (1.007, 1.067) | Faster |
| Qwen3.8 W8 | M=8, N=34816 | 10 × 4 | 214.252 → 198.252 | 1.081× | (1.060, 1.092) | Faster |
| Qwen3.8 W8 | M=1, N=40960 | 10 × 4 | 232.576 → 226.816 | 1.025× | (1.016, 1.034) | Faster |
| Qwen4 router | T=1 | 10 × 128 | 3.896 → 2.403 | 1.621× | (1.616, 1.636) | Faster |
| Qwen4 router | T=8 | 10 × 128 | 3.912 → 2.416 | 1.619× | (1.607, 1.635) | Faster |
| Qwen4 GDN | sweep | 10 × 1200 | 8.170 → 6.139 | 1.331× | (1.295, 1.357) | Faster |
| Qwen4 GDN | reuse | 10 × 1200 | 5.670 → 4.244 | 1.336× | (1.334, 1.339) | Faster |
| Qwen4 MoE | T=1, shared W4 | 16 × 16 | 22.528 → 21.056 | 1.070× | (1.051, 1.080) | Faster |
| Qwen4 MoE | T=1, shared W8 | 16 × 16 | 23.488 → 22.040 | 1.066× | (1.060, 1.079) | Faster |
| Qwen4 MoE | T=2, shared W4 | 16 × 16 | 38.720 → 37.952 | 1.020× | (0.965, 1.124) | Overlap |
| Qwen4 MoE | T=2, shared W8 | 16 × 16 | 41.536 → 38.080 | 1.091× | (1.064, 1.117) | Faster |
| Qwen4 MoE | T=4, shared W4 | 16 × 16 | 71.191 → 70.099 | 1.016× | (0.896, 1.148) | Overlap |
| Qwen4 MoE | T=4, shared W8 | 16 × 16 | 77.973 → 71.102 | 1.097× | (0.951, 1.309) | Overlap |
| Qwen4 MoE | T=8, shared W4 | 16 × 16 | 156.029 → 150.528 | 1.037× | (0.906, 1.167) | Overlap |
| Qwen4 MoE | T=8, shared W8 | 16 × 16 | 177.945 → 155.322 | 1.146× | (0.982, 1.292) | Overlap |
| Qwen4 radix | T=1, C=2563 | 5 × 50 | 8.356 → 5.325 | 1.569× | (1.555, 1.584) | Faster |
| Qwen4 radix | T=1, C=4096 | 5 × 50 | 8.499 → 5.755 | 1.477× | (1.468, 1.483) | Faster |
| Qwen4 radix | T=1, C=16384 | 5 × 50 | 11.325 → 7.762 | 1.459× | (1.449, 1.462) | Faster |
| Qwen4 radix | T=1, C=65536 | 5 × 50 | 18.616 → 15.319 | 1.215× | (1.205, 1.222) | Faster |
| Qwen4 radix | T=1, C=262144 | 5 × 50 | 56.197 → 48.804 | 1.151× | (1.147, 1.158) | Faster |
| Qwen4 radix | T=512, C=2563 | 5 × 5 | 19.251 → 12.288 | 1.567× | (1.511, 1.598) | Faster |
| Qwen4 radix | T=512, C=4096 | 5 × 5 | 21.504 → 15.770 | 1.364× | (1.328, 1.380) | Faster |
| Qwen4 radix | T=512, C=16384 | 5 × 5 | 60.621 → 51.814 | 1.170× | (1.136, 1.188) | Faster |
| Qwen4 radix | T=512, C=65536 | 5 × 5 | 149.094 → 126.554 | 1.178× | (1.130, 1.191) | Faster |
| Qwen4 radix | T=512, C=262144 | 5 × 5 | 866.509 → 739.533 | 1.172× | (1.154, 1.185) | Faster |

## What Lean certifies

[CheckKernelSpeedups.lean](CheckKernelSpeedups.lean) checks the [eleven raw logs](speedups/kernels/) against each harness's shapes, correctness markers, order, call counts and six-place microsecond format. For in-process trials, mode 0 is the baseline and mode 1 is the replacement. The order alternates each pair.

QSA uses two separate binaries. Only `radix=1` from each build enters the comparison. The checker verifies the `radix=0` binary-search controls and both reported medians. The builds ran separately, so clock or temperature differences between runs may affect the comparison.

Including the pilot, there are 474 observations on each side and 5,114 within-workload ratios. The checker represents the printed times as integers and widens each by half a unit in its last place. It rounds the interval endpoints outward to strict thousandths. For each workload, `Timing.bound` emits a lower bound in each direction, with the reverse comparison proving the upper bound. The Lean kernel rechecks all 100 statements against the captured vectors. Python independently computes the displayed medians and intervals.

These are arithmetic bounds on the recorded readings under equal work and the stated rounding allowance. CUDA event measurement, floating-point conversion before printing, hardware timing variability and the correctness of the compiled test programs remain outside the proof. The intervals describe this sample and carry no statistical confidence guarantee.

## Reproduce

From the repository root, replay the checks with Lean 4.19.0 and Python 3.11 or newer. No GPU is needed.

```sh
python3 -B proofs/baselines/kernel_speedups.py --check
python3 -B -m unittest discover -s proofs/baselines -p test_kernel_speedups.py
make check-proofs
```

To collect fresh readings on SM86, use the final driver sources at `0e42715` and an idle GPU. The earlier W4 pilot predates the final driver. For the QSA baseline run the last two commands separately at `e6c575f`. Keep each process's standard output separate.

```sh
make all && make check
inkling/build/test_route --bench
inkling/build/test_attn_res --bench
qwen/build/test_decode_exact --bench-gdn
qwen/build/test_marlin_w4 --bench
qwen/build/test_marlin_w8 --bench
qwen4/build/test_router --bench
qwen4/build/test_gdn_m1 --bench
qwen4/build/test_moe_decode --bench
make -C qwen4 build/bench_qsa_select
qwen4/build/bench_qsa_select
```
