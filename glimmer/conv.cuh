#pragma once

// Two F32 taps. Preserve every rounding boundary of the unfused graph,
// including the multiply by an explicit zero at a sequence boundary.
static __global__ void glimmer_df2_conv(
        const float * hidden, const float * dynamic, const float * base, float * dst,
        int width, int side) {
    constexpr int n = 6656;
    constexpr int groups = n / 16;
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = r * n + i;
    const int c = (r * 4 + side * 2) * groups + i / 16;
    const int b = side * 2 * n + i;
    const float w0 = __fadd_rn(dynamic[c], base[b]);
    const float w1 = __fadd_rn(dynamic[c + groups], base[b + n]);
    const float prior = r % width ? hidden[h - n] : 0.0f;
    dst[h] = __fadd_rn(__fmul_rn(w0, hidden[h]), __fmul_rn(w1, prior));
}
