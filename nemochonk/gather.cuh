#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// For one decode row, turn the router's ten IDs into ten contiguous expert
// matrices. Each warp reads adjacent host addresses once, even for IQ formats
// whose dot product would revisit the same PCIe cache line many times.
static __global__ void nemo_gather(const uint4 * __restrict__ banks, int vectors,
                                   const int32_t * __restrict__ ids,
                                   uint4 * __restrict__ weights, int32_t * __restrict__ slots) {
    const int slot = blockIdx.y;
    const int id = ids[slot];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = unsigned(id) < 512;
    if (i == 0) {
        slots[slot] = valid ? slot : -1;
    }
    if (valid && i < vectors) {
        weights[slot * vectors + i] = banks[id * vectors + i];
    }
}
