# Resident Glimmer on an RTX 3090

Use `local/muse-glimmer-1.5-30b` or `local/muse-glimmer-1.5-30b-uncensored`
through CLIProxy. Both support streaming and eight active requests on a
single loaded profile. Only the second profile applies the 104 verified
OpenUncensored projections. Switching profiles reloads the model.

## Automatic routing

* Ordinary OpenAI chat and text completions with zero or omitted temperature
  use packed INT4 Strata with DFlash-2. Omitted reasoning effort defaults
  to low. A request fits when prompt tokens + output allowance + 16 ≤ 65,536.
  The default output allowance is 32,768.
* Longer requests, explicit sampling, tools, stops, structured output and
  other unsupported native options go to the existing GGUF server. Its
  eight slots share 1,048,576 positions with Q4_0 keys and values. It uses
  target-only decode. Support for advanced options follows llama.cpp.
* A switch waits for active leases to drain before unloading the current
  worker. New requests queue in order. Cold loads can take tens of seconds.
  Alternating between backends or profiles pays that cost repeatedly.
  The adapter accepts up to 64 in-flight requests and returns HTTP 429 above
  that limit. The adapter listens only on loopback. Its `/health` reports
  the backend and `/slots` reports lease occupancy. The adapter serves
  `glimmer_slots_busy` on `/metrics` without leasing a slot or switching
  workers. Use that endpoint for monitoring. The llama.cpp-specific
  `/props` endpoint loads GGUF to report its actual settings.
* The [two targets](../STRATA.md#what-the-token-differences-mean) can make
  different greedy choices. Request options and output budgets can change
  which target runs. The native parity reference is serial Strata.

Each native lane owns a CUDA stream, KV, draft ring, output state and
16-row decode workspace. Global KV uses packed 4-bit groups and sliding
KV uses BF16. The scheduler launches all ready decodes, interleaves one
128-row or smaller prefill block, then synchronizes before reusing the
shared prefill workspace. The [Lean bounds](../../proofs/glimmer/StrataBounds.lean)
check attention scratch, KV indexing and verifier headroom under these
launch limits. Stream ordering and output equality are tested on hardware.

## Build and stage

Run from the repository root on the serving host. Use CUDA 13.2, CMake,
rsync, OpenSSL development files, Git and a C++20 compiler. The adapter
uses Python 3.11 or later, aiohttp, Jinja2 and tokenizers from the serving
image. The [build](build.sh) fetches Strata commit
`163bf75776e12d299bf431912d9e7c6986203733`, applies the two patches,
runs the upstream CPU checks and rejects incompatible ELF dependencies.

```bash
bash glimmer/strata/build.sh
sh qwen4/strata/check_container_abi.sh glimmer/build/strata-serving/bin/glimmer-resident
make all && make check && make check-glimmer && make check-glimmer-four
bash glimmer/strata/stage.sh
```

The [manifest](weights.sha256) pins the target, assistant and tokenizer
from [revision 1e3cad12](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata/tree/1e3cad120af5eb8b54b021ffd9ad09233bb64f55).
Put those files under `/data/development/model-cache/glimmer/strata-1e3cad12`.
The [stage script](stage.sh) hardlinks immutable shards on the same
filesystem and copies the smaller files. Replace cached shards atomically
to avoid mutating the live inodes. It verifies the initial import, checks
the release checksums and publishes versioned directories by rename.
Keep the existing `glimmer-cuda-b16ba4329bc6`, `target-ded20b3bb3e9.gguf`
and `edit-3dad515a57dd.f32` beside those directories.

Point both llama-swap entries at the printed release directory under
`/opt/glimmer-cuda` in the serving container. Use the canonical model
name without the CLIProxy prefix. Set `GLIMMER_EDIT` only for the
uncensored entry. To roll back, revert the llama-swap configuration
through GitOps and retain the staged files until the old pod exits.

## Verification

With other models unloaded and the GPU free, start one adapter at a
time in the serving container and run the check from the same network
namespace. Replace the release path if a new build prints a new hash.

```bash
release=/opt/glimmer-cuda/strata-046b33a9273e1c28
/opt/sglang/bin/python3 -IBu "$release/serve.py" --port 5902 --model muse-glimmer-1.5-30b
# In a second shell
python3 -B glimmer/strata/check_serving.py http://127.0.0.1:5902 muse-glimmer-1.5-30b --long
```

The [serving check](check_serving.py) compares eight concurrent chat streams
against isolated answers, checks UTF-8 and raw token accounting, cancels an
active stream and checks lane reuse. It then requests sampling, a UTF-8 stop,
a 65,567-token ledger and a short replay to verify both switch directions.
It also checks that scraping metrics leaves each idle backend in place.
The [earlier million-token retrieval](../README.md#openuncensored-on-one-sm86-gpu)
used the same GGUF backend directly through CLIProxy.

On 2026-12-19 the [original release](../results/strata/serving.json) passed
the inference checks in the llama-swap container for each alias. That run
predates the passive metrics check. On the 24 GiB
RTX 3090 at 300 W, two warm, isolated 256-token raw `merge_sorted` runs
measured 446 and 430 decode tok/s for stock and 330 and 339 for the edit.
Those server timings exclude the first token and proxy overhead. The
prompt has only 18 tokens and is unusually predictable. Initial loads
took 20.74 and 17.42 seconds respectively.

A separate eight-stream replay used the seven [fixed prompts](inputs.py)
alongside the [40,960-token ledger](../STRATA.md#context-and-replay-checks)
on each profile. All 3,584 greedy IDs matched the saved serial Strata
outputs. The ledger matched the earlier wide graph runs for all 93 stock
and 104 edited tokens. The ledger reference was itself speculative.
