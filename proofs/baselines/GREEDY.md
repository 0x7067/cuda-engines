# Greedy generation against the checkpoint

The serial CUDA run feeds each selected ID back into the one-token graph.
It exports all 248,320 scores at each step. Across the five alternating
pairs on the same pack, every timed serial and MTP-4 sequence must equal
the independent serial run, one token at a time. See [timings](PERFORMANCE.md).

For each prompt, the CPU control sees that same prompt and the CUDA
continuation. It runs a full causal forward pass. The common prefix is
the number of consecutive matching choices from the start. On the first
difference the two implementations have still seen identical inputs.
After that, the scores compare forced histories. They do not predict
how the CPU sequence would continue on its own. This interpretation
assumes causal execution and consistent arithmetic between evaluations
of a prefix. Ties go to the lowest index. Positions start at zero.

Pi's BF16 control uses a reconstructed adapter merge. The additional
CPU paths use the AutoRound tensors for Pi and Terminal and decoded
Marlin tensors for Cyber v3. These comparisons measure agreement.
Task quality needs a separate evaluation. None of the CPU controls uses a draft or a KV codec.

The portable kit contains the CPU and serial CUDA scores for every first
disagreement. Each [entry](first.tsv) names the pack, control, zero-based
prompt number and position. The Lean checker compares the nominated IDs
with all 248,320 scores in each row using the lowest-ID tie rule. Some
differences may involve tied scores. See also the independently checked
[strict disagreements](DISAGREEMENTS.md).

| Pack | CPU control | Prompt | Common prefix | CPU / CUDA at first difference | Top-1 on CUDA history | Identical score rows |
|---|---|---|---:|---|---:|---:|
| pi | bf16 | Python | 1/64 | 71093 / 2 | 59/64 | 0/64 |
| pi | bf16 | JSON | 0/64 | 198 / 271 | 62/64 | 0/64 |
| pi | bf16 | Portuguese | 46/64 | 95441 / 311 | 62/64 | 0/64 |
| pi | bf16 | arithmetic | 21/64 | 8559 / 314 | 61/64 | 0/64 |
| pi | autoround | Python | 64/64 | — | 64/64 | 0/64 |
| pi | autoround | JSON | 0/64 | 198 / 271 | 62/64 | 0/64 |
| pi | autoround | Portuguese | 2/64 | 12078 / 2972 | 63/64 | 0/64 |
| pi | autoround | arithmetic | 64/64 | — | 64/64 | 0/64 |
| terminal | bf16 | Python | 0/64 | 248069 / 271 | 59/64 | 0/64 |
| terminal | bf16 | JSON | 33/64 | 328 / 313 | 61/64 | 0/64 |
| terminal | bf16 | Portuguese | 13/64 | 44 / 277 | 60/64 | 0/64 |
| terminal | bf16 | arithmetic | 1/64 | 1206 / 760 | 62/64 | 0/64 |
| terminal | autoround | Python | 44/64 | 1445 / 727 | 63/64 | 0/64 |
| terminal | autoround | JSON | 64/64 | — | 64/64 | 0/64 |
| terminal | autoround | Portuguese | 64/64 | — | 64/64 | 0/64 |
| terminal | autoround | arithmetic | 64/64 | — | 64/64 | 0/64 |
| cyber | bf16 | Python | 7/64 | 17145 / 7080 | 62/64 | 0/64 |
| cyber | bf16 | JSON | 0/64 | 198 / 271 | 61/64 | 0/64 |
| cyber | bf16 | Portuguese | 0/64 | 198 / 271 | 61/64 | 0/64 |
| cyber | bf16 | arithmetic | 38/64 | 9764 / 760 | 63/64 | 0/64 |
| cyber | reconstructed | Python | 64/64 | — | 64/64 | 0/64 |
| cyber | reconstructed | JSON | 64/64 | — | 64/64 | 0/64 |
| cyber | reconstructed | Portuguese | 64/64 | — | 64/64 | 0/64 |
| cyber | reconstructed | arithmetic | 64/64 | — | 64/64 | 0/64 |

## Same pack, different prefill boundary

The [panel](COMPARISONS.md) processes the last prompt token with a
separate decode call. Generation includes that token in the prompt pass.
The first predictions matched on 11/12 prompts with the same BF16 KV
format and identical prompt IDs. This isolates the choice of execution
path before any draft or generated token. Files with `prefill` in the
first-difference index compare split with full prefill.

- pi JSON split chose 198 (24.75 vs 24.625 for 271). Full prefill chose 271 (24.25 vs 24.125 for 198).
