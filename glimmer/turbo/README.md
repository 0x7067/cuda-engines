# Glimmer turbo for SM86

The three upstream patches are vendored unchanged from
[NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo/tree/37769c21b5dd7a5bb2115a127153a37ac525bb2d/patches)
at `37769c21b5dd7a5bb2115a127153a37ac525bb2d` for
[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/e922afc6eaafefa3aafe1ef5a806643171b46841)
at `e922afc6eaafefa3aafe1ef5a806643171b46841`.

Run `make glimmer-turbo` from the repository root. The build applies
`glimmer-turbo.patch`, `glimmer-w8-attn.patch`, `glimmer-mask-free-attn.patch`,
then the local `glimmer-turbo-plus.patch`, `../prefix.patch` and `../writer.patch`.
It publishes `glimmer/build/llama-server-turbo` separately from the default build.
Diagnostic kernels are incompatible with turbo. Use
`GLIMMER_TURBO=1 bash glimmer/stage.sh` to stage the verified binary.

* Set `GLIMMER_EDIT` to the OpenUncensored edit file at runtime.
* DFlash-2 trees can use a unified cache when only one slot is processing.
  Verification stays in one microbatch. Set `LLAMA_TREE_CHECK=1` to check
  the committed sequence for duplicate or missing positions.
* Set `GLIMMER_HYBRID_KV=1` at startup to use Q4_0 for global keys and
  values in the split SWA cache. Sliding-window layers retain the requested
  types, for example `-ctk q8_0 -ctv q8_0`. The cache logs both choices.
  Leave the variable unset for upstream precision.
