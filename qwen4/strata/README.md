# RTX 3090 Strata deployment

Source: https://github.com/saatvik-viniak/Strata, commit
`781d7d55abe30e99eb9394a8601f68536cf99f6c`.
Recipe: https://github.com/ezra-ch/qwen4-35b-strata-rtx3090 at
`9e6df5f313087adbb4f4c4102e2fd30ed31488d8`.
`sm86.patch` is its patch with only a rejected no-op cstdio hunk removed.

Build: CUDA 13.2, CMake Release, CUDA arch 86, `STRATA_GEOMETRY=q4_lite`,
`STRATA_ENABLE_CUDA=ON`, `STRATA_NATIVE_EXPERTS=ON`,
`STRATA_BUILD_TESTS=OFF`; build target `strata`.
`runtime-sha256-manifest.json` identifies the staged binary and Python tree.

Runtime staged at `/data/development/shared/qwen4-strata/releases/bc5fda2b3c4b`.
The production binary relinks the original CUDA objects against the pinned
production image libm (glibc 2.39), not the build host glibc 2.43. Copy
`/lib/x86_64-linux-gnu/libm.so.6` from that image into a temporary link directory,
symlink `libm.so` to it, and insert `-L<directory>` first in CMake
`CMakeFiles/strata.dir/link.txt` before running that link command. This resolves
`sqrtf@GLIBC_2.2.5` instead of requiring `GLIBC_2.43`; no math library is bundled.
Verify `ldd` in the target container, not only on the build host.
The docker-services repository owns the live deployment, mounts, model
catalog, and configuration under `k8s/workloads/apps/llama/qwen4-strata/`.

See [the performance report](../PERFORMANCE-3090.md) for tests and limitations.
The two Python scripts target an unauthenticated loopback-only standalone
server on port 9017, not the authenticated production endpoint. Plain HTTP
is intentional for that local-only benchmark. Never expose that server.
