#include "vision.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mma.h>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <unistd.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#include "../../qwen/third_party/stb_image.h"
#pragma GCC diagnostic pop

namespace qwen4 {

namespace {

// ============================================================================
// Base64 decode & image preprocessing
// ============================================================================

bool base64_decode(const char* src, size_t len, std::vector<uint8_t>& out) {
    static const int8_t T[256] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 62, -1, -1, -1, 63, 52, 53, 54, 55,
        56, 57, 58, 59, 60, 61, -1, -1, -1, -2, -1, -1, -1, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
        13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, -1, -1, -1, -1, -1, -1, 26, 27, 28, 29, 30, 31, 32,
        33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    };
    out.clear();
    out.reserve((len * 3) / 4 + 4);
    uint32_t val = 0;
    int valb = -8;
    size_t digits = 0, padding = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(src[i]);
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        int8_t d = T[c];
        if (d == -2) {
            if (++padding > 2) return false;
            continue;
        }
        if (d < 0 || padding) return false;
        ++digits;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return !out.empty() && digits % 4 != 1 && (!padding || (digits + padding) % 4 == 0);
}

__global__ void vision_layernorm_kernel(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ w,
                                        const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ out,
                                        int seq_len, int D, float eps) {
    int row = blockIdx.x;
    if (row >= seq_len) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    __nv_bfloat16* yr = out + static_cast<size_t>(row) * D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += __bfloat162float(xr[i]);
    }
    // Block reduce sum
    __shared__ float sm[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
        if (lane == 0) sm[0] = sum / static_cast<float>(D);
    }
    __syncthreads();
    float mean = sm[0];
    __syncthreads();

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float diff = __bfloat162float(xr[i]) - mean;
        vsum += diff * diff;
    }
    for (int off = 16; off > 0; off >>= 1)
        vsum += __shfl_down_sync(0xFFFFFFFFu, vsum, off);
    if (lane == 0) sm[warp] = vsum;
    __syncthreads();
    if (warp == 0) {
        vsum = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            vsum += __shfl_down_sync(0xFFFFFFFFu, vsum, off);
        if (lane == 0) sm[0] = rsqrtf(vsum / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv_std = sm[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float norm = (__bfloat162float(xr[i]) - mean) * inv_std;
        float val = norm * __bfloat162float(w[i]) + __bfloat162float(b[i]);
        yr[i] = __float2bfloat16_rn(val);
    }
}

using BF = __nv_bfloat16;
using V = VisionConfig;

// One warp computes a 16x16 output tile. All vision K/N dimensions are
// multiples of 16 (including 4304). Pad the final M tile in the workspace.
__global__ void vision_linear(const BF* x, const BF* weight, const BF* bias, BF* out, int rows, int cols,
                              int inner) {
    namespace wm = nvcuda::wmma;
    int row = blockIdx.y * 16, col = blockIdx.x * 16;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.f);
    for (int k = 0; k < inner; k += 16) {
        wm::fragment<wm::matrix_a, 16, 16, 16, BF, wm::row_major> a;
        wm::fragment<wm::matrix_b, 16, 16, 16, BF, wm::col_major> b;
        wm::load_matrix_sync(a, x + row * inner + k, inner);
        wm::load_matrix_sync(b, weight + col * inner + k, inner);
        wm::mma_sync(acc, a, b, acc);
    }
    __shared__ __align__(32) float tile[256];
    wm::store_matrix_sync(tile, acc, 16, wm::mem_row_major);
    __syncwarp();
    for (int i = threadIdx.x; i < 256; i += 32) {
        int r = row + i / 16, c = col + i % 16;
        if (r < rows) out[r * cols + c] = __float2bfloat16(tile[i] + float(bias[c]));
    }
}

__device__ void patch_coords(int patch, int cols, int& r, int& c) {
    r = patch / (4 * cols) * 2 + patch % 4 / 2;
    c = patch / 4 % cols * 2 + patch % 2;
}

__global__ void add_position(BF* x, const BF* table, int rows, int cols) {
    int p = blockIdx.x, r, c;
    patch_coords(p, cols, r, c);
    float y = r * 47.f / (rows * 2 - 1), u = c * 47.f / (cols * 2 - 1);
    int y0 = int(y), x0 = int(u), y1 = min(47, y0 + 1), x1 = min(47, x0 + 1);
    y -= y0;
    u -= x0;
    for (int d = threadIdx.x; d < V::HIDDEN; d += blockDim.x) {
        const BF* t = table + d;
        float pos = (1 - y) * (1 - u) * float(t[(48 * y0 + x0) * V::HIDDEN]) +
                    (1 - y) * u * float(t[(48 * y0 + x1) * V::HIDDEN]) +
                    y * (1 - u) * float(t[(48 * y1 + x0) * V::HIDDEN]) +
                    y * u * float(t[(48 * y1 + x1) * V::HIDDEN]);
        x[p * V::HIDDEN + d] += __float2bfloat16(pos);
    }
}

__global__ void vision_rope(BF* qkv, int cols) {
    int patch = blockIdx.x, r, c;
    patch_coords(patch, cols, r, c);
    int pair = threadIdx.x;
    if (pair >= 36) return;
    float angle = (pair < 18 ? r : c) * powf(10000.f, -(pair % 18) / 18.f);
    float sn, cs;
    sincosf(angle, &sn, &cs);
    BF* x = qkv + patch * 3 * V::HIDDEN + blockIdx.y * 72;
    float a = x[pair], b = x[pair + 36];
    x[pair] = __float2bfloat16(a * cs - b * sn);
    x[pair + 36] = __float2bfloat16(b * cs + a * sn);
}

// Zero-pad head dimension 72 to 80 for 16x16x16 tensor-core tiles.
constexpr int HEAD_STRIDE = 80;
constexpr int QUERY_CHUNK = 128;
namespace wm = nvcuda::wmma;
using AFragment = wm::fragment<wm::matrix_a, 16, 16, 16, BF, wm::row_major>;
using Accumulator = wm::fragment<wm::accumulator, 16, 16, 16, float>;

__global__ void pack_heads(const BF* qkv, BF* heads, int rows, int pitch) {
    int r = blockIdx.x, h = blockIdx.y, part = blockIdx.z;
    int d = threadIdx.x;
    if (d >= HEAD_STRIDE) return;
    BF* dest = heads + ((part * V::NUM_HEADS + h) * size_t(pitch) + r) * HEAD_STRIDE;
    dest[d] = r < rows && d < 72 ? qkv[(3 * r + part) * V::HIDDEN + h * 72 + d] : __float2bfloat16(0.f);
}

// Scores are held only for the current chunk of queries. Reproduce eager
// attention's BF16 matmul and scale before the float softmax.
__global__ void attention_scores(const BF* heads, BF* scores, int start, int pitch) {
    int h = blockIdx.z, q = blockIdx.y * 16, k = blockIdx.x * 16;
    const BF* base = heads + size_t(h) * pitch * HEAD_STRIDE;
    const BF* keys = base + size_t(V::NUM_HEADS) * pitch * HEAD_STRIDE;
    Accumulator acc;
    wm::fill_fragment(acc, 0.f);
    for (int d = 0; d < HEAD_STRIDE; d += 16) {
        AFragment a;
        wm::fragment<wm::matrix_b, 16, 16, 16, BF, wm::col_major> b;
        wm::load_matrix_sync(a, base + (start + q) * HEAD_STRIDE + d, HEAD_STRIDE);
        wm::load_matrix_sync(b, keys + k * HEAD_STRIDE + d, HEAD_STRIDE);
        wm::mma_sync(acc, a, b, acc);
    }
    __shared__ __align__(32) float tile[256];
    wm::store_matrix_sync(tile, acc, 16, wm::mem_row_major);
    __syncwarp();
    for (int i = threadIdx.x; i < 256; i += 32) {
        float dot = float(__float2bfloat16(tile[i]));
        scores[(size_t(h) * QUERY_CHUNK + q + i / 16) * pitch + k + i % 16] =
            __float2bfloat16(dot * rsqrtf(72.f));
    }
}

__global__ void attention_softmax(BF* scores, int rows, int pitch) {
    BF* row = scores + (size_t(blockIdx.y) * QUERY_CHUNK + blockIdx.x) * pitch;
    __shared__ float scratch[128];
    int tid = threadIdx.x;
    float peak = -INFINITY;
    for (int k = tid; k < rows; k += 128)
        peak = fmaxf(peak, float(row[k]));
    scratch[tid] = peak;
    __syncthreads();
    for (int n = 64; n; n /= 2) {
        if (tid < n) scratch[tid] = fmaxf(scratch[tid], scratch[tid + n]);
        __syncthreads();
    }
    peak = scratch[0];
    __syncthreads();
    float sum = 0;
    for (int k = tid; k < rows; k += 128)
        sum += expf(float(row[k]) - peak);
    scratch[tid] = sum;
    __syncthreads();
    for (int n = 64; n; n /= 2) {
        if (tid < n) scratch[tid] += scratch[tid + n];
        __syncthreads();
    }
    for (int k = tid; k < pitch; k += 128)
        row[k] = __float2bfloat16(k < rows ? expf(float(row[k]) - peak) / scratch[0] : 0.f);
}

__global__ void attention_values(const BF* scores, const BF* values, BF* out, int start, int rows, int pitch) {
    int h = blockIdx.z, q = blockIdx.y * 16, d = blockIdx.x * 16;
    scores += (size_t(h) * QUERY_CHUNK + q) * pitch;
    values += size_t(h) * pitch * HEAD_STRIDE + d;
    Accumulator acc;
    wm::fill_fragment(acc, 0.f);
    for (int k = 0; k < pitch; k += 16) {
        AFragment a;
        wm::fragment<wm::matrix_b, 16, 16, 16, BF, wm::row_major> b;
        wm::load_matrix_sync(a, scores + k, pitch);
        wm::load_matrix_sync(b, values + k * HEAD_STRIDE, HEAD_STRIDE);
        wm::mma_sync(acc, a, b, acc);
    }
    __shared__ __align__(32) float tile[256];
    wm::store_matrix_sync(tile, acc, 16, wm::mem_row_major);
    __syncwarp();
    for (int i = threadIdx.x; i < 256; i += 32) {
        int feature = d + i % 16, row = start + q + i / 16;
        if (feature < 72 && row < rows) out[row * V::HIDDEN + h * 72 + feature] = __float2bfloat16(tile[i]);
    }
}

__global__ void residual(BF* x, const BF* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void gelu(BF* x, int n, bool exact) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float g = exact ? erff(v * 0.7071067812f) : tanhf(0.7978845608f * (v + 0.044715f * v * v * v));
    x[i] = __float2bfloat16(0.5f * v * (1.f + g));
}

struct TensorSpec {
    std::string name;
    std::vector<int64_t> shape;
    size_t bytes() const { return std::accumulate(shape.begin(), shape.end(), size_t(2), std::multiplies<>()); }
};

// Format Q38VIS01 is a fixed schema of tightly packed BF16 tensors.
constexpr char magic[] = "Q38VIS01";
std::vector<TensorSpec> schema() {
    std::vector<TensorSpec> s;
    auto layer = [&](std::string name, std::vector<int64_t> shape) {
        s.push_back({name + ".weight", shape});
        s.push_back({name + ".bias", {shape[0]}});
    };
    layer("patch_embed.proj", {1152, 3, 2, 16, 16});
    s.push_back({"pos_embed.weight", {2304, 1152}});
    for (int l = 0; l < V::NUM_LAYERS; ++l) {
        std::string p = "blocks." + std::to_string(l) + ".";
        layer(p + "norm1", {1152});
        layer(p + "attn.qkv", {3456, 1152});
        layer(p + "attn.proj", {1152, 1152});
        layer(p + "norm2", {1152});
        layer(p + "mlp.linear_fc1", {4304, 1152});
        layer(p + "mlp.linear_fc2", {1152, 4304});
    }
    layer("merger.norm", {1152});
    layer("merger.linear_fc1", {4608, 4608});
    layer("merger.linear_fc2", {2048, 4608});
    return s;
}
} // namespace

bool decode_and_preprocess_image_bytes(const uint8_t* data, size_t len, PreprocessedImage& out,
                                       std::string& err, int max_pixels) {
    int w, h, channels;
    if (!data || len > INT_MAX || !stbi_info_from_memory(data, len, &w, &h, &channels)) {
        err = "invalid or unsupported image";
        return false;
    }
    if (w <= 0 || h <= 0 || max_pixels < 65536 || std::max(w, h) > 200LL * std::min(w, h) ||
        int64_t(w) * h > 100000000) {
        err = "unsupported image dimensions or pixel budget";
        return false;
    }
    std::unique_ptr<uint8_t, decltype(&stbi_image_free)> rgb(
        stbi_load_from_memory(data, len, &w, &h, &channels, 3), stbi_image_free);
    if (!rgb) {
        err = "image decode failed";
        return false;
    }

    auto rounded = [](int d) { return int(std::nearbyint(d / 32.0)); };
    int rows = rounded(h), cols = rounded(w);
    if (int64_t(rows) * cols * 1024 > max_pixels) {
        double beta = std::sqrt((double(w) * h) / max_pixels);
        rows = std::max(1, int(std::floor(h / beta / 32)));
        cols = std::max(1, int(std::floor(w / beta / 32)));
        // A very thin axis may have rounded up to one tile.
        if (rows * cols > max_pixels / 1024) {
            if (rows > cols)
                rows = max_pixels / 1024 / cols;
            else
                cols = max_pixels / 1024 / rows;
        }
    } else if (rows * cols < 64) {
        double scale = std::sqrt(65536.0 / (double(w) * h));
        rows = int(std::ceil(h * scale / 32));
        cols = int(std::ceil(w * scale / 32));
    }
    // With a tight caller-supplied ceiling, rounding an axis to a whole tile
    // can cross the other area bound. Select the nearest feasible aspect ratio.
    int tile_budget = max_pixels / 1024;
    if (rows * cols < 64 || rows * cols > tile_budget) {
        double best_error = INFINITY;
        for (int r = 1; r <= tile_budget; ++r) {
            int lower = (64 + r - 1) / r, upper = tile_budget / r;
            if (lower > upper) continue;
            int c = std::clamp(int(std::round(double(w) * r / h)), lower, upper);
            double error = std::abs(std::log((double(c) * h) / (double(r) * w)));
            if (error < best_error) {
                rows = r;
                cols = c;
                best_error = error;
            }
        }
    }
    PreprocessedImage img;
    img.rows = rows;
    img.cols = cols;
    img.patches.resize(size_t(img.num_patches()) * V::PATCH_DIM);
    int height = rows * 32, width = cols * 32;
    for (int y = 0; y < height; ++y) {
        float sy = std::clamp(float((y + 0.5) * h / height - 0.5), 0.f, float(h - 1));
        int y0 = int(sy), y1 = std::min(y0 + 1, h - 1);
        for (int x = 0; x < width; ++x) {
            float sx = std::clamp(float((x + 0.5) * w / width - 0.5), 0.f, float(w - 1));
            int x0 = int(sx), x1 = std::min(x0 + 1, w - 1);
            int patch = (y / 32 * cols + x / 32) * 4 + (y / 16 % 2) * 2 + x / 16 % 2;
            for (int c = 0; c < 3; ++c) {
                auto sample = [&](int yy, int xx) { return rgb.get()[(size_t(yy) * w + xx) * 3 + c]; };
                float a = std::lerp(float(sample(y0, x0)), float(sample(y0, x1)), sx - x0);
                float b = std::lerp(float(sample(y1, x0)), float(sample(y1, x1)), sx - x0);
                float pixel = std::round(std::lerp(a, b, sy - y0));
                size_t i = size_t(patch) * V::PATCH_DIM + c * 512 + y % 16 * 16 + x % 16;
                img.patches[i] = img.patches[i + 256] = __float2bfloat16(pixel / 127.5f - 1);
            }
        }
    }
    uint64_t hash = 14695981039346656037ULL;
    auto mix = [&](const void* buffer, size_t size) {
        auto p = static_cast<const uint8_t*>(buffer);
        for (size_t i = 0; i < size; ++i)
            hash = (hash ^ p[i]) * 1099511628211ULL;
    };
    mix(&rows, sizeof(rows));
    mix(&cols, sizeof(cols));
    mix(img.patches.data(), img.patches.size() * 2);
    img.content_hash = hash;
    out = std::move(img);
    return true;
}

bool decode_and_preprocess_image_url(const std::string& url, PreprocessedImage& out, std::string& err,
                                     int max_pixels) {
    auto comma = url.find(',');
    if (!url.starts_with("data:image/") || comma == url.npos ||
        !std::string_view(url).substr(0, comma).ends_with(";base64")) {
        err = "expected a data:image/...;base64,... image_url";
        return false;
    }
    std::vector<uint8_t> bytes;
    if (!base64_decode(url.data() + comma + 1, url.size() - comma - 1, bytes)) {
        err = "invalid base64 image";
        return false;
    }
    return decode_and_preprocess_image_bytes(bytes.data(), bytes.size(), out, err, max_pixels);
}

void ImageTokenLayout::layout(const int32_t* tokens, int length, int first_position, int decode_capacity,
                              const std::vector<PreprocessedImage>* images,
                              std::unordered_map<uint64_t, int32_t>& cache_ids) {
    starts.clear();
    positions.clear();
    keys.assign(tokens, tokens + length);
    positions.reserve(size_t(length) + decode_capacity);
    int pos = first_position;
    for (int i = 0; i < length;) {
        if (tokens[i] != VisionConfig::PAD || !images) {
            positions.push_back(make_int3(pos, pos, pos));
            ++i;
            ++pos;
            continue;
        }
        if (starts.size() >= images->size() || !i || tokens[i - 1] != VisionConfig::START)
            throw std::runtime_error("Unmatched image placeholder");
        const auto& img = images->at(starts.size());
        int64_t n = int64_t(img.rows) * img.cols;
        if (img.rows <= 0 || img.cols <= 0 || n >= length - i || tokens[i + n] != VisionConfig::END ||
            !std::all_of(tokens + i, tokens + i + n, [](int id) { return id == VisionConfig::PAD; }))
            throw std::runtime_error("Image placeholder does not match merged image grid");
        starts.push_back(i);
        auto key =
            cache_ids.try_emplace(img.content_hash, -1 - static_cast<int>(cache_ids.size())).first->second;
        std::fill_n(keys.begin() + i, n, key);
        for (int r = 0; r < img.rows; ++r)
            for (int c = 0; c < img.cols; ++c)
                positions.push_back(make_int3(pos, pos + r, pos + c));
        pos += std::max(img.rows, img.cols);
        i += n;
    }
    if (images && starts.size() != images->size()) throw std::runtime_error("Missing image placeholder");
    next_position = pos;
    for (int i = 0; i < decode_capacity; ++i, ++pos)
        positions.push_back(make_int3(pos, pos, pos));
}

bool VisionEncoder::pack_from_hf(const std::string& dir, const std::string& path) {
    SafetensorsLoader loader;
    if (!loader.open_model_dir(dir, false)) return false;
    auto specs = schema();
    size_t count = loader.count_prefix("model.visual.");
    if (count != specs.size() || specs.size() != 333) {
        std::fprintf(stderr, "Expected 333 model.visual.* tensors, found %zu\n", count);
        return false;
    }
    for (const auto& spec : specs) {
        auto m = loader.find("model.visual." + spec.name);
        if (!m || m->dtype != DType::BF16 || m->shape != spec.shape || m->byte_size != spec.bytes()) {
            std::fprintf(stderr, "Invalid BF16 tensor model.visual.%s\n", spec.name.c_str());
            return false;
        }
    }
    std::string tmp = path + ".XXXXXX";
    int fd = mkstemp(tmp.data());
    if (fd < 0) return false;
    FILE* f = fdopen(fd, "wb");
    if (!f) {
        close(fd);
        unlink(tmp.c_str());
        return false;
    }
    bool ok = fwrite(magic, 1, 8, f) == 8;
    size_t total = 0;
    std::vector<uint8_t> buf;
    for (const auto& spec : specs) {
        buf.resize(spec.bytes());
        ok = ok && loader.read_tensor_bytes(*loader.find("model.visual." + spec.name), buf.data()) &&
             fwrite(buf.data(), 1, buf.size(), f) == buf.size();
        if (!ok) break;
        total += buf.size();
    }
    ok = fclose(f) == 0 && ok;
    if (!ok || rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        return false;
    }
    std::fprintf(stderr, "Packed %zu BF16 tensors (%.2f MiB)\n", specs.size(), total / 1048576.);
    return true;
}

VisionEncoder::~VisionEncoder() {
    if (pool_) host_ ? cudaFreeHost(pool_) : cudaFree(pool_);
}

bool VisionEncoder::load_vbin(const std::string& path, bool host) {
    auto specs = schema();
    size_t size = 0;
    for (const auto& spec : specs)
        size += spec.bytes();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != std::streamoff(size + 8)) return false;
    in.seekg(0);
    char header[8];
    if (!in.read(header, 8) || memcmp(header, magic, 8)) return false;
    BF* pool = nullptr;
    if (host) {
        if (cudaMallocHost(&pool, size) != cudaSuccess) return false;
        if (!in.read(reinterpret_cast<char*>(pool), size)) {
            cudaFreeHost(pool);
            return false;
        }
    } else {
        std::vector<char> chunk(8 << 20);
        if (cudaMalloc(&pool, size) != cudaSuccess) return false;
        for (size_t off = 0; off < size; off += chunk.size()) {
            size_t n = std::min(chunk.size(), size - off);
            if (!in.read(chunk.data(), n) ||
                cudaMemcpy(pool + off / 2, chunk.data(), n, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(pool);
                return false;
            }
        }
    }
    if (pool_) host_ ? cudaFreeHost(pool_) : cudaFree(pool_);
    host_ = host;
    pool_ = pool;
    size_t off = 0;
    for (const auto& spec : specs) {
        weights_[spec.name] = pool + off;
        off += spec.bytes() / 2;
    }
    return true;
}

bool VisionEncoder::encode_image(const PreprocessedImage& img, BF* out, cudaStream_t stream) const {
    if (!loaded() || !out || img.rows <= 0 || img.cols <= 0 ||
        int64_t(img.rows) * img.cols > INT_MAX / (4 * V::INTER) ||
        img.patches.size() != size_t(img.num_patches()) * V::PATCH_DIM)
        return false;
    int tokens = img.num_tokens(), s = tokens * 4, d = V::HIDDEN;
    // Merger inputs are read in tiles of 16 merged tokens.
    size_t padded = size_t((tokens + 15) / 16 * 16) * 4;
    BF* ws = nullptr;
    size_t count = padded * (V::PATCH_DIM + 6 * d + V::INTER);
    int pitch = (s + 15) / 16 * 16;
    size_t head_size = size_t(pitch) * V::NUM_HEADS * HEAD_STRIDE;
    count += 3 * head_size + size_t(V::NUM_HEADS) * QUERY_CHUNK * pitch;
    // schema() packs each bias directly after its weight. The merger has the
    // largest pair. Stream ordering protects reuse until the previous kernel finishes.
    constexpr size_t capacity = size_t(V::MERGER_IN) * (V::MERGER_IN + 1);
    if (cudaMalloc(&ws, (count + (host_ ? capacity : 0)) * sizeof(BF)) != cudaSuccess) return false;
    bool ok = true;
    auto stage = [&](const std::string& name, size_t elements) -> const BF* {
        const BF* src = weights_.at(name + ".weight");
        if (!host_) return src;
        if (elements > capacity ||
            cudaMemcpyAsync(ws + count, src, elements * sizeof(BF), cudaMemcpyHostToDevice, stream) != cudaSuccess)
            ok = false;
        return ws + count;
    };
    BF* x = ws + padded * V::PATCH_DIM;
    BF* norm = x + padded * d;
    BF* qkv = norm + padded * d;
    BF* attn = qkv + padded * 3 * d;
    BF* mlp = attn + padded * d;
    BF* heads = mlp + padded * V::INTER;
    BF* scores = heads + head_size * 3;
    auto linear = [&](const BF* input, BF* dest, const std::string& name, int m, int n, int k) {
        const BF* w = stage(name, size_t(n) * (k + 1));
        if (!ok) return;
        vision_linear<<<dim3(n / 16, (m + 15) / 16), 32, 0, stream>>>(
            input, w, w + n * k, dest, m, n, k);
    };
    auto normalize = [&](const std::string& name) {
        const BF* w = stage(name, 2 * d);
        if (ok) vision_layernorm_kernel<<<s, 256, 0, stream>>>(x, w, w + d, norm, s, d, 1e-6f);
    };
    if (cudaMemcpyAsync(ws, img.patches.data(), img.patches.size() * 2, cudaMemcpyHostToDevice, stream) !=
        cudaSuccess) {
        cudaFree(ws);
        return false;
    }
    linear(ws, x, "patch_embed.proj", s, d, V::PATCH_DIM);
    add_position<<<s, 256, 0, stream>>>(x, stage("pos_embed", 2304 * d), img.rows, img.cols);
    for (int l = 0; l < V::NUM_LAYERS; ++l) {
        std::string p = "blocks." + std::to_string(l) + ".";
        normalize(p + "norm1");
        linear(norm, qkv, p + "attn.qkv", s, 3 * d, d);
        vision_rope<<<dim3(s, 2 * V::NUM_HEADS), 64, 0, stream>>>(qkv, img.cols);
        pack_heads<<<dim3(pitch, V::NUM_HEADS, 3), HEAD_STRIDE, 0, stream>>>(qkv, heads, s, pitch);
        for (int start = 0; start < s; start += QUERY_CHUNK) {
            int queries = std::min(QUERY_CHUNK, pitch - start);
            attention_scores<<<dim3(pitch / 16, queries / 16, V::NUM_HEADS), 32, 0, stream>>>(heads, scores,
                                                                                              start, pitch);
            attention_softmax<<<dim3(queries, V::NUM_HEADS), 128, 0, stream>>>(scores, s, pitch);
            attention_values<<<dim3(HEAD_STRIDE / 16, queries / 16, V::NUM_HEADS), 32, 0, stream>>>(
                scores, heads + 2 * head_size, attn, start, s, pitch);
        }
        linear(attn, norm, p + "attn.proj", s, d, d);
        residual<<<(s * d + 255) / 256, 256, 0, stream>>>(x, norm, s * d);
        normalize(p + "norm2");
        linear(norm, mlp, p + "mlp.linear_fc1", s, V::INTER, d);
        gelu<<<(s * V::INTER + 255) / 256, 256, 0, stream>>>(mlp, s * V::INTER, false);
        linear(mlp, norm, p + "mlp.linear_fc2", s, d, V::INTER);
        residual<<<(s * d + 255) / 256, 256, 0, stream>>>(x, norm, s * d);
    }
    normalize("merger.norm");
    linear(norm, mlp, "merger.linear_fc1", tokens, V::MERGER_IN, V::MERGER_IN);
    gelu<<<(tokens * V::MERGER_IN + 255) / 256, 256, 0, stream>>>(mlp, tokens * V::MERGER_IN, true);
    linear(mlp, out, "merger.linear_fc2", tokens, V::TEXT_HIDDEN, V::MERGER_IN);
    auto status = cudaStreamSynchronize(stream);
    cudaFree(ws);
    return cudaGetLastError() == cudaSuccess && status == cudaSuccess && ok;
}
} // namespace qwen4
