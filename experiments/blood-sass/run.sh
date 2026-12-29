#!/usr/bin/env bash
# Blood is installed on the host. Only the generated cubin and benchmark
# need to be on the CUDA worker.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
blood test
blood build --release sm86.main -o build/emit
build/emit > build/widen.cubin
image=$(base64 -w0 build/widen.cubin)
cd ../..
command=$(cat <<'GPU'
cuobjdump --dump-resource-usage /tmp/widen.cubin
cuobjdump --dump-sass /tmp/widen.cubin
make -s -C qwen CUDA_ROOT="$CUDA_ROOT" build/kernels.o
nvcc -std=c++20 -arch=sm_86 -O3 -cudart static -Xcompiler=-fno-math-errno,-Wall,-Wextra \
    -Xptxas=-v experiments/blood-sass/bench.cu qwen/build/kernels.o \
    -L"$CUDA_ROOT/lib64/stubs" -lcuda -o /tmp/bench
compute-sanitizer --tool memcheck --error-exitcode=3 /tmp/bench /tmp/widen.cubin --verify-only
for trial in 1 2 3 4 5; do
    echo "Trial $trial"
    /tmp/bench /tmp/widen.cubin
done
GPU
)
bb ax run --hand gpu-box --include experiments/blood-sass/bench.cu \
    "echo $image | base64 -d > /tmp/widen.cubin
$command"
