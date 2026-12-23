#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include <math_constants.h>

namespace sampling {

// Keep this object at a stable device address across graph replays.
struct Params {
    float temperature;
    float top_p;
    float min_p;
    int top_k;
    uint64_t seed;
};

// Random123 Philox4x32-10, counter (absolute token position, 0, 0, 0).
__host__ __device__ inline uint32_t philox(uint64_t seed, int pos) {
    uint32_t x = pos, y = 0, z = 0, w = 0;
    uint32_t a = seed, b = seed >> 32;
    for (int round = 0; round < 10; ++round) {
        uint64_t p = 0xd2511f53ULL * x, q = 0xcd9e8d57ULL * z;
        x = uint32_t(q >> 32) ^ y ^ a;
        y = uint32_t(q);
        z = uint32_t(p >> 32) ^ w ^ b;
        w = uint32_t(p);
        a += 0x9e3779b9u;
        b += 0xbb67ae85u;
    }
    return x;
}

namespace detail {
using Key = unsigned long long;

// Larger keys win. Canonicalize signed zero and exclude NaN and -infinity.
__device__ inline Key key(float x, int id) {
    if (!(x > -CUDART_INF_F)) return 0;
    unsigned bits = x == 0 ? 0 : __float_as_uint(x);
    unsigned ordered = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
    return (Key(ordered) << 32) | ~unsigned(id);
}

// Fixed reduction tree, no floating-point atomics. Launch with whole warps.
template<class T>
__device__ inline T reduce(T x) {
    __shared__ T partial[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int pass = 0; pass < 2; ++pass) {
        for (int d = 16; d; d >>= 1) {
            T y = __shfl_down_sync(~0u, x, d);
            if constexpr (std::is_same_v<T, Key>) x = x > y ? x : y;
            else x += y;
        }
        if (pass == 0) {
            if (!lane) partial[warp] = x;
            __syncthreads();
            x = lane < blockDim.x / 32 ? partial[lane] : T(0);
            __syncthreads();
        }
    }
    return __shfl_sync(~0u, x, 0);
}

template<class T>
struct Row {
    const T* data;
    int vocab;
    double peak, temperature, min_p;

    __device__ double weight(float x) const {
        if (x == peak) return 1;
        double z = (double(x) - peak) / temperature;
        if (z < -746 || (z < -40 && min_p > 4.25e-18)) return 0;
        double w = exp(z);
        return w >= min_p ? w : 0;
    }
};

constexpr int bins = 512, capacity = 8192;
struct Scratch {
    Key hist[bins], cached[bins];
    int top[1024];
    int ids[capacity], size;
    int chosen;
    double before, after;
};

// The coarse bucket is monotone, including the saturated tail. Within
// it, consume nine bits at a time from the descending (float,id) key.
__device__ inline int bucket(float x, double peak, double temp) {
    return x == peak ? 0 : int(fmin(511., (peak - x) * 32 / temp));
}

template<bool count, class T>
__device__ Key select(const Row<T>& row, Scratch& s, Key floor, double& total,
                      double fraction, bool strict, int kept = 0, Key nucleus = 0) {
    bool reuse = nucleus != 0;
    int t = threadIdx.x;
    Key prefix = 0, mask = 0;
    int coarse = -1, n = kept ? kept : row.vocab;
    bool compact = false;
    double target = count ? fraction : total * fraction;
    // Use the available integer bits for deterministic shared atomics.
    // Each rounded term contributes at most half a unit of error.
    // Recheck close calls in FP64, including error in the nucleus mass.
    double scale = double(1ULL << (63 - (32 - __clz(row.vocab))));
    double tolerance = 2. * row.vocab / scale + 1e-12 * total;
    double before = 0, after = 0;
    for (int shift = 64; ; shift = max(0, shift - 9)) {
        for (int j = t; j < bins; j += blockDim.x)
            s.hist[j] = reuse && shift == 64 ? s.cached[j] : 0;
        __syncthreads();
        double sum = 0;
        for (int j = t; j < (reuse && shift == 64 ? 0 : n); j += blockDim.x) {
            int i = compact ? s.ids[j] : kept ? s.top[j] : j;
            float x = float(row.data[i]);
            Key k = key(x, i);
            if (k < floor || (k & mask) != prefix) continue;
            int b;
            if (shift == 64) b = bucket(x, row.peak, row.temperature);
            else {
                if (!compact && bucket(x, row.peak, row.temperature) != coarse) continue;
                b = (~k >> shift) & 511;
            }
            double w = count ? 1. : row.weight(x);
            sum += w;
            atomicAdd(s.hist + b, count ? 1ULL : __double2ull_rn(w * scale));
        }
        __syncthreads();
        if (shift == 64 && !reuse) {
            if (!count && !strict)
                for (int j = t; j < bins; j += blockDim.x) s.cached[j] = s.hist[j];
            total = reduce(sum);
            tolerance += 1e-12 * total;
            target = count ? fraction : total * fraction;
        }
        // One warp scans 32 adjacent bins at a time. Retain the last
        // nonempty bin if k exceeds the number of valid logits.
        if (t < 32) {
            Key acc = 0;
            int last = 0;
            for (int base = 0; base < bins; base += 32) {
                Key value = s.hist[base + t], scan = value;
                for (int d = 1; d < 32; d *= 2) {
                    Key prev = __shfl_up_sync(~0u, scan, d);
                    if (t >= d) scan += prev;
                }
                double end = before + double(acc + scan) / (count ? 1. : scale);
                unsigned hits = __ballot_sync(~0u, value && (strict ? end > target : end >= target));
                unsigned occupied = __ballot_sync(~0u, value != 0);
                if (occupied) {
                    int lane = hits ? __ffs(hits) - 1 : 31 - __clz(occupied);
                    last = base + lane;
                    if (t == lane) {
                        s.before = before + double(acc + scan - value) / (count ? 1. : scale);
                        s.after = end;
                    }
                }
                __syncwarp(); // Different lanes may publish successive nonempty bins.
                if (hits) break;
                acc += __shfl_sync(~0u, scan, 31);
            }
            if (!t) {
                s.chosen = last;
                s.size = 0;
            }
        }
        __syncthreads();
        int b = s.chosen;
        before = s.before;
        after = s.after;
        if (shift == 64) coarse = b;
        else {
            mask |= Key(511) << shift;
            prefix |= Key(511 - b) << shift;
            if (!shift) break;
        }
        __syncthreads();
        if (!compact) {
            for (int j = t; j < (kept ? kept : row.vocab); j += blockDim.x) {
                int i = kept ? s.top[j] : j;
                float x = float(row.data[i]);
                Key k = key(x, i);
                if (k >= floor && (k & mask) == prefix &&
                    bucket(x, row.peak, row.temperature) == coarse) {
                    int slot = atomicAdd(&s.size, 1);
                    if (slot < capacity) s.ids[slot] = i;
                }
            }
            __syncthreads();
            if (s.size <= capacity) {
                compact = true;
                n = s.size;
            }
            __syncthreads();
        }
    }
    if constexpr (!count) {
        if (target - before > tolerance && after - target > tolerance) {
            total = after;
            return prefix;
        }
        if (reuse || kept) {
            Key cutoff = reuse ? nucleus : floor;
            double sum = 0;
            for (int i = t; i < row.vocab; i += blockDim.x) {
                float x = float(row.data[i]);
                if (key(x, i) >= cutoff) sum += row.weight(x);
            }
            target = reduce(sum) * fraction;
        }
        // Check both sides of the boundary. If histogram rounding moved
        // it, walk to the adjacent key and check again.
        for (;;) {
            double mass = 0;
            Key higher = ~Key(0), lower = 0;
            for (int i = t; i < row.vocab; i += blockDim.x) {
                float x = float(row.data[i]);
                Key k = key(x, i);
                if (k < floor) continue;
                if (k > prefix) {
                    mass += row.weight(x);
                    higher = min(higher, k);
                } else if (k < prefix) lower = max(lower, k);
            }
            mass = reduce(mass);
            double inclusive = mass + row.weight(float(row.data[int(~unsigned(prefix))]));
            if (strict ? mass > target : mass >= target && mass > 0)
                prefix = ~reduce(~higher);
            else if ((strict ? inclusive <= target : inclusive < target) && reduce(lower))
                prefix = reduce(lower);
            else {
                total = inclusive;
                break;
            }
        }
    }
    return prefix;
}
} // namespace detail

template<class T>
__global__ void sample_rows(const T* logits, int vocab, int rows, const int* positions,
                            const Params* params, int* out_tokens) {
    using namespace detail;
    __shared__ Scratch scratch;
    int r = blockIdx.x;
    if (r >= rows) return;
    const T* data = logits + size_t(r) * vocab;
    Params p = *params;
    Key best = 0;
    int start = 0;
    if constexpr (std::is_same_v<T, float>) {
        if (!(uintptr_t(data) & 15)) {
            for (int i = threadIdx.x; i < vocab / 4; i += blockDim.x) {
                float4 v = reinterpret_cast<const float4*>(data)[i];
                best = max(best, max(max(key(v.x, 4*i), key(v.y, 4*i+1)),
                                     max(key(v.z, 4*i+2), key(v.w, 4*i+3))));
            }
            start = vocab / 4 * 4;
        }
    }
    for (int i = start + threadIdx.x; i < vocab; i += blockDim.x)
        best = max(best, key(float(data[i]), i));
    best = reduce(best);
    int token = best ? int(~unsigned(best)) : 0;
    if (best && p.temperature > 0 && p.top_k != 1) {
        Row<T> row{data, vocab, double(data[token]), p.temperature, p.min_p};
        Key floor = 1;
        double total = 0;
        if (p.top_k > 0 && p.top_k < vocab)
            floor = select<true>(row, scratch, floor, total, p.top_k, false);
        int kept = 0;
        if (floor > 1 && p.top_k <= 1024) {
            __syncthreads();
            if (!threadIdx.x) scratch.size = 0;
            __syncthreads();
            for (int i = threadIdx.x; i < vocab; i += blockDim.x)
                if (key(float(data[i]), i) >= floor)
                    scratch.top[atomicAdd(&scratch.size, 1)] = i;
            __syncthreads();
            kept = scratch.size;
            __syncthreads();
        }
        // The draw lies inside the nucleus, so the original histogram
        // remains valid. Only its target changes to u * nucleus mass.
        Key nucleus = 0;
        if (p.top_p < 1)
            nucleus = select<false>(row, scratch, floor, total, p.top_p, false, kept);
        double u = philox(p.seed, positions[r]) * 0x1p-32;
        token = int(~unsigned(select<false>(row, scratch, floor, total, u, true, kept, nucleus)));
    }
    if (!threadIdx.x) out_tokens[r] = token;
}
} // namespace sampling
