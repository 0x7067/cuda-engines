# Repeating the historical speedups

We repeated the 14 [historical comparisons](HISTORY-RESULTS.md) that
kept the same captured decode scores and were faster in all 25 original
timing comparisons. We ran each pair in both orders on the same 300 W
RTX 3090. **4 of 14** still ran faster across all 100 timing
comparisons. **2** cleared a strict 1% improvement.

The [new recordings](candidate/) reproduced the historical IDs and
decode score digests for the selected cache modes. Every captured prefill score digest also matched.
Each pair had distinct executable hashes. A commit can change more than one path, and matching CPU
or GPU instructions in a particular kernel can still accompany different
end-to-end timings.

The checkpoint column counts matching top choices against the
[original weights](README.md#what-matched-the-source) on the same
forced decode histories. It applies to both builds. Qwen3.8 uses
Terminal, Qwen4 uses the base pack and Inkling uses Unbound v3.
The comparison excludes prefill. The 128 extra Qwen4 panel rows were
captured separately from the 127 timed trace predictions.

| Series | From | To | Checkpoint | Median ratio | Strict lower bound | All >1× | All >1.01× |
|---|---|---|---:|---:|---:|---|---|
| Qwen4 BF16 | `9b4d3db` | `5350d83` | 202/255 | 1.020× | 1.004× | yes | no |
| Qwen4 BF16 | `f0f2b11` | `8fedab5` | 202/255 | 0.996× | 0.984× | no | no |
| Qwen4 WHT4 | `ee2f6fc` | `d56b1da` | 206/255 | 1.000× | 0.992× | no | no |
| Qwen4 WHT4 | `9b4d3db` | `5350d83` | 206/255 | 1.020× | 1.012× | yes | yes |
| Qwen4 WHT4 | `f0f2b11` | `8fedab5` | 202/255 | 0.997× | 0.988× | no | no |
| Qwen4 WHT4 | `66dde35` | `6f8c44a` | 202/255 | 0.997× | 0.989× | no | no |
| Qwen4 WHT4 | `ce87479` | `1a90a20` | 202/255 | 1.001× | 0.989× | no | no |
| Qwen3.8 | `cee3323` | `721acc5` | 122/128 | 1.000× | 0.988× | no | no |
| Qwen3.8 | `b6d9b64` | `8b8aa1e` | 122/128 | 0.999× | 0.989× | no | no |
| Qwen3.8 | `98b3631` | `140ea96` | 122/128 | 0.995× | 0.985× | no | no |
| Qwen3.8 | `ffc24ed` | `3f00280` | 122/128 | 1.066× | 1.050× | yes | yes |
| Inkling | `86796fa` | `ddca28b` | 127/128 | 1.006× | 1.003× | yes | no |
| Inkling | `3383599` | `d57efb0` | 126/128 | 0.998× | 0.994× | no | no |
| Inkling | `a074dcf` | `425d9eb` | 124/128 | 1.001× | 0.992× | no | no |

The ratio divides the old median decode duration by the new one, using
ten observations per build. The bound includes half a nanosecond of
rounding per timer reading. A value of 1.000 in that column still means
a strict improvement in all recorded comparisons. The 100 ratios reuse
the same 20 measurements. They give no guarantee on future inputs or
hardware, and the selected comparisons favor earlier positive results.

The [Lean checker](CheckChange.lean) recomputes the table from the timed
IDs and durations. The [manifest checker](repeats.py) compares the
recorded hashes, IDs, input files and build metadata. To inspect the
raw matrices and the actual binaries follow the
[two-order procedure](README.md#checking-a-new-change) per pair.
These are fixed target inputs with no drafting. See the
[generation measurements](PERFORMANCE.md) for speculative decoding.
