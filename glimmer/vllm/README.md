# Muse Glimmer 1.5 on vLLM

This text-only RTX 3090 release pairs the INT4 Marlin target with the matched
seven-token DFlash assistant. The launch flags follow the
[Muse 3090 recipe](https://github.com/bgeneto/muse-glimmer-3090/tree/f5a684243e0855d3a1fb245ac469b869a85fe4ba).
The installer verifies and applies the
[per-group offset correction](https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere/tree/35a21d21068d78f30a558e729ac46283c4f59247/vllm-patch)
required by the checkpoint. Strict schema requests constrain generation
during reasoning as well. Global KV uses FP8 and sliding layers use BF16.

On denguinho-server run `python3 glimmer/vllm/fetch.py` and then
`glimmer/vllm/stage.sh`. Keep both weight directories immutable because
the serving mount shares their inodes. The installer extracts Python and
the packages from a pinned image. Only Muse uses this interpreter.

After stopping llama and running `make all && make check`, launch one
profile at a time in the serving environment. Invoke the printed script
with the model ID and `auto` for profiling. For the ID ending in
`-uncensored`, set `GLIMMER_EDIT=/opt/glimmer-cuda/edit-3dad515a57dd.f32`.
The edit projects 104 branch outputs in FP32 before normalization.
Marlin has already rounded those outputs to BF16, so expect numeric
differences from Strata. Each profile has its own compilation cache.

Run these commands on the worker's loopback interface with MODEL set to
the active alias. The second test fills the advertised window with
synthetic token IDs and verifies usage. It measures capacity only.

```sh
python3 check.py http://127.0.0.1:5902 "$MODEL" --require-cache
python3 capacity.py "$MODEL"
```

Pin verified limits in both the launch command and llama-swap metadata.
Concurrent requests share one pool. Restore llama and Flux reconciliation
after testing.

## RTX 3090 verification on 2026-12-20

Release `vllm-40c460a7d0c04018` uses vLLM 0.36.0rc1.dev265+g07131eeac,
93% GPU utilization target, expandable PyTorch segments, three sequences
and 2,048-token prefill chunks. The 96% stock trial ran out of VRAM
at its estimated 790,016 tokens. The table shows completed requests
with zero cached input, greedy decoding and one generated token.

| Profile | Prompt tokens | Total tokens | Elapsed |
| --- | ---: | ---: | ---: |
| Stock | 734,207 | 734,208 | 1,094.45 s |
| OpenUncensored | 733,695 | 733,696 | 1,096.22 s |

Both workers passed sampled streaming at temperature 1, top-p 0.95,
top-k 64, strict JSON schema, automatic tool selection and changed-prefix
follow-up checks. Both reused 1,536 of 1,712 prompt tokens. The compiled
graphs contained 104 distinct projection reads for OpenUncensored and
none for stock. These checks do not measure retrieval quality at maximum
length or establish speculative token parity.
