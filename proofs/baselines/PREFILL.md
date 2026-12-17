# Swift prefill in a single executable

The control runs recurrent GDN and scalar expert routes. The candidate
column names which of the two optimizations are enabled. The model
is the Swift W4 and PLE W8 pack without the additional dense overlay.
One RTX 3090 at 300 W, CUDA 13.2, radix QSA, context 512, chunk 128.
Each length uses the first N tokens of the [fixed trace](trace.i32.txt).
A length of 31 is below both dispatch thresholds.

Times in milliseconds include the final head and greedy pick. Reset,
weight load, logit capture and file writes are outside the timer. All
four cases share one model and the same state allocations. After a
warm-up with full score capture, eight rounds rotate the order, reversing
it halfway through. Each policy runs twice in each slot. All eight
choices must match the saved row. The ratios compare median times. The
open bounds cover all 64 pairings, including a half nanosecond of rounding
per reading. Below one is slower. An interval spanning one does not
establish a direction. No statistical confidence level is implied.

The byte column compares all 248,320 scores for the **last** token.
See [historical comparisons](SWIFT-HISTORY.md) for subsequent forced
decode. The full check requires identical hashes to the corresponding
four historical builds on all 16 trace and panel files. The portable
check verifies the 40 prefix rows and [all 320 times](prefill.txt).

| Cache | N | Candidate | Control ID | Test ID | Same bytes | Control ms | Test ms | Ratio and bounds |
|---|---:|---|---:|---:|---|---:|---:|---:|
| bf16 | 31 | MMA experts | 1287 | 1287 | yes | 41.066 | 41.010 | 1.001 (0.964, 1.039) |
| bf16 | 31 | chunkwise GDN | 1287 | 1287 | yes | 41.066 | 41.065 | 1.000 (0.964, 1.035) |
| bf16 | 31 | both | 1287 | 1287 | yes | 41.066 | 40.836 | 1.006 (0.982, 1.039) |
| bf16 | 32 | MMA experts | 314 | 314 | no | 40.772 | 43.657 | 0.934 (0.925, 0.983) |
| bf16 | 32 | chunkwise GDN | 314 | 1510 | no | 40.772 | 39.545 | 1.031 (1.004, 1.065) |
| bf16 | 32 | both | 314 | 314 | no | 40.772 | 42.406 | 0.961 (0.948, 1.009) |
| bf16 | 44 | MMA experts | 248044 | 248044 | no | 47.951 | 50.115 | 0.957 (0.948, 1.014) |
| bf16 | 44 | chunkwise GDN | 248044 | 248044 | no | 47.951 | 46.049 | 1.041 (1.008, 1.073) |
| bf16 | 44 | both | 248044 | 248044 | no | 47.951 | 48.343 | 0.992 (0.981, 1.044) |
| bf16 | 64 | MMA experts | 11 | 11 | no | 61.806 | 61.879 | 0.999 (0.987, 1.055) |
| bf16 | 64 | chunkwise GDN | 11 | 11 | no | 61.806 | 59.029 | 1.047 (1.013, 1.078) |
| bf16 | 64 | both | 11 | 11 | no | 61.806 | 59.315 | 1.042 (1.030, 1.107) |
| bf16 | 128 | MMA experts | 262 | 262 | no | 106.368 | 92.399 | 1.151 (1.142, 1.202) |
| bf16 | 128 | chunkwise GDN | 262 | 262 | no | 106.368 | 100.695 | 1.056 (1.029, 1.074) |
| bf16 | 128 | both | 262 | 262 | no | 106.368 | 87.317 | 1.218 (1.198, 1.263) |
| k8v5 | 31 | MMA experts | 1287 | 1287 | yes | 41.117 | 41.039 | 1.002 (0.963, 1.039) |
| k8v5 | 31 | chunkwise GDN | 1287 | 1287 | yes | 41.117 | 41.071 | 1.001 (0.970, 1.039) |
| k8v5 | 31 | both | 1287 | 1287 | yes | 41.117 | 40.905 | 1.005 (0.972, 1.039) |
| k8v5 | 32 | MMA experts | 314 | 314 | no | 40.893 | 43.880 | 0.932 (0.926, 0.987) |
| k8v5 | 32 | chunkwise GDN | 314 | 314 | no | 40.893 | 39.682 | 1.031 (1.010, 1.068) |
| k8v5 | 32 | both | 314 | 314 | no | 40.893 | 42.417 | 0.964 (0.950, 1.009) |
| k8v5 | 44 | MMA experts | 248044 | 248044 | no | 48.085 | 50.188 | 0.958 (0.943, 1.012) |
| k8v5 | 44 | chunkwise GDN | 248044 | 248044 | no | 48.085 | 46.171 | 1.041 (1.001, 1.075) |
| k8v5 | 44 | both | 248044 | 248044 | no | 48.085 | 48.159 | 0.998 (0.983, 1.053) |
| k8v5 | 64 | MMA experts | 11 | 11 | no | 62.004 | 62.054 | 0.999 (0.984, 1.057) |
| k8v5 | 64 | chunkwise GDN | 11 | 11 | no | 62.004 | 59.042 | 1.050 (1.014, 1.078) |
| k8v5 | 64 | both | 11 | 11 | no | 62.004 | 59.378 | 1.044 (1.026, 1.104) |
| k8v5 | 128 | MMA experts | 262 | 262 | no | 106.157 | 92.334 | 1.150 (1.131, 1.206) |
| k8v5 | 128 | chunkwise GDN | 262 | 262 | no | 106.157 | 100.680 | 1.054 (1.028, 1.076) |
| k8v5 | 128 | both | 262 | 262 | no | 106.157 | 87.773 | 1.209 (1.197, 1.272) |
