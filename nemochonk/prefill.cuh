#pragma once
#include <cuda_runtime.h>

// Keep the original MMQ grid and reduction order. In each pass only the
// tiles belonging to the current slab are active. A tile with no columns
// is the backend's normal representation of skipped work.
constexpr int nemo_slab = 128;

template<class Tile>
static __global__ void nemo_select_tiles(const Tile * input, Tile * output, int count,
                                         int first, int * used) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Tile tile = input[i];
    if (tile.col_high > tile.col_low && unsigned(tile.expert - first) < nemo_slab) {
        tile.expert -= first;
        atomicExch(used + tile.expert, 1);
        output[i] = tile;
    } else {
        output[i] = {};
    }
}

// Multiple prompt tokens can share an expert. Transfer it only once.
static __global__ void nemo_stage_slab(const uint4 * banks, uint4 * buffer,
                                      const int * used, int vectors) {
    const int expert = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (used[expert] && i < vectors) {
        const int offset = expert * vectors + i;
        buffer[offset] = banks[offset];
    }
}
