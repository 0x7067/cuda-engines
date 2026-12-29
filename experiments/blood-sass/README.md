# Direct SM86 SASS from Blood

[Mockapapella proposed skipping PTX for DeepSeek](https://www.threads.com/@mockapapella/post/Dhfs6_8nkdz).
This experiment tests the code generation idea on one Qwen3.8 operation.
[QwenEngine::read_logits_row](../../qwen/src/model.cu) widens 248,320 BF16
logits to FP32 before copying them to the CPU for log probabilities.
The CPU copy and the rest of inference are outside the measurement.

[main.blood](main.blood) is a purpose-built emitter for that one kernel.
Blood builds a host program that writes both the 128-bit SASS instructions
and a CUDA ELF image. It needs no template binary, PTX or assembler.
The instruction encodings and ABI fields were derived from inspecting
SM86 cubins. CUDA still loads and launches the kernel. This experiment
doesn't add a general GPU backend to the Blood compiler.

## Reproduce

From the repository root with Blood 0.0.21 and BB AX available, run

```sh
experiments/blood-sass/run.sh
```

The script builds the emitter locally and sends the resulting cubin to
the RTX 3080 worker. It prints the disassembly, builds both CUDA controls,
checks parity, times the kernels and runs Compute Sanitizer on the parity
test. Generated files stay in the ignored build directory or on the worker.

## Controls

- **qwen** calls [launch_bf16_to_f32](../../qwen/src/kernels.cu) directly,
  with a bounds check and one element per thread.
- **cuda4** uses CUDA C++ with a 64-bit load and a 128-bit store per thread.
- **sass4** uses Blood to emit the same four-element operation with explicit
  register assignments, load dependencies and instruction spacing.

Both packed kernels require aligned pointers and exactly 485 blocks of
128 threads for this row. Neither checks the tail. The test covers every
BF16 bit pattern in each vector position. It compares all 3,973,120 results
per kernel with the input bits shifted left by 16, preserving even NaN
payloads and signed zero.

The benchmark replays 64 sequential kernel calls per CUDA graph, 32 times
per timing sample. It tests one reused row and a rotation through 16 rows
(22.7 MiB for inputs and outputs together). After warmup, each of 24 rounds
runs one permutation of the three kernels and its reverse. All six
permutations occur four times. Each round averages the two event timings
for each kernel before calculating the paired CUDA-to-SASS time ratio.

## RTX 3080 results

Five fresh processes on AX, SM86, 320 W limit, driver 620.85.02,
CUDA 13.2.78. Each time below is the median of the five process medians
in microseconds per row. The paired ratio is aggregated separately.
Values above 1 would favor SASS.

| Working set | qwen | cuda4 | sass4 | Paired cuda4 / sass4 | Rounds won by SASS |
|---|---:|---:|---:|---:|---:|
| One row | 1.7568 | 1.4623 | 1.4804 | 0.9880 | 0 / 120 |
| 16 rotating rows | 3.3049 | 3.0936 | 3.0960 | 0.9989 | 9 / 120 |

All three outputs matched exactly. Compute Sanitizer memcheck reported
zero errors. The direct kernel used 12 registers and zero local memory.
The packed CUDA kernel used 14 registers with zero spills.

Packing four elements per thread and removing the tail check saved about
0.29 µs per reused row and 0.21 µs per rotating row in CUDA. The hand
schedule gave no further speedup. Keep this as a standalone feasibility
test. A throughput claim would require measuring a decode bottleneck and
then the full model with matched token outputs.
