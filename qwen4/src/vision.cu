#include "../../common/qwen_vision_attention.cuh"
#include "../../common/vision_linear.cuh"
#include "vision.hpp"
#include "../../common/vision_preprocess.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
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

namespace attention = cuda_engines::qwen_vision;
static_assert(V::HIDDEN == attention::HIDDEN && V::NUM_HEADS == attention::HEADS);
// Workspace::count also has to accommodate patch embedding, MLP and merger.
static_assert(V::PATCH_DIM <= 3 * attention::HEADS * attention::STRIDE);
static_assert(V::INTER <= V::HIDDEN + 3 * attention::HEADS * attention::STRIDE);
static_assert(V::MERGER_IN == 4 * V::HIDDEN);

__global__ void add_position(BF* x, const BF* table, int rows, int cols) {
    int p = blockIdx.x, r, c;
    attention::patch_coords(p, cols, r, c);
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

__global__ void residual(BF* x, const BF* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void merger_gelu(BF* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float g = erff(v * 0.7071067812f);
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
    static_assert(V::PATCH_SIZE == 16 && V::PATCH_DIM == 3 * 2 * 16 * 16);
    img.content_hash = cuda_engines::vision::pack_qwen(rgb.get(), w, h, rows, cols, img.patches.data());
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
    const attention::Workspace layout(s);
    const size_t count = layout.count;
    BF* ws = nullptr;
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
    BF* x = ws;
    BF* norm = x + layout.padded * d;
    BF* mlp = norm + layout.padded * d;
    BF* attn = ws + layout.attn_offset;
    BF* scores = ws + layout.scores_offset;
    auto linear = [&](const BF* input, BF* dest, const std::string& name, int m, int n, int k,
                      bool activate = false) {
        const BF* w = stage(name, size_t(n) * (k + 1));
        if (!ok) return;
        cuda_engines::vision::linear<true>(input, w, w + n * k, dest, m, n, k, stream, activate);
    };
    auto normalize = [&](const std::string& name) {
        const BF* w = stage(name, 2 * d);
        if (ok) vision_layernorm_kernel<<<s, 256, 0, stream>>>(x, w, w + d, norm, s, d, 1e-6f);
    };
    if (cudaMemcpyAsync(norm, img.patches.data(), img.patches.size() * 2, cudaMemcpyHostToDevice, stream) !=
        cudaSuccess) {
        cudaFree(ws);
        return false;
    }
    linear(norm, x, "patch_embed.proj", s, d, V::PATCH_DIM);
    add_position<<<s, 256, 0, stream>>>(x, stage("pos_embed", 2304 * d), img.rows, img.cols);
    for (int l = 0; l < V::NUM_LAYERS; ++l) {
        std::string p = "blocks." + std::to_string(l) + ".";
        normalize(p + "norm1");
        // Pack QKV before overwriting its projection with the attended values.
        linear(norm, attn, p + "attn.qkv", s, 3 * d, d);
        attention::launch(attn, norm, scores, attn, img.cols, s, layout.pitch, stream);
        linear(attn, norm, p + "attn.proj", s, d, d);
        residual<<<(s * d + 255) / 256, 256, 0, stream>>>(x, norm, s * d);
        normalize(p + "norm2");
        linear(norm, mlp, p + "mlp.linear_fc1", s, V::INTER, d, true);
        linear(mlp, norm, p + "mlp.linear_fc2", s, d, V::INTER);
        residual<<<(s * d + 255) / 256, 256, 0, stream>>>(x, norm, s * d);
    }
    normalize("merger.norm");
    linear(norm, mlp, "merger.linear_fc1", tokens, V::MERGER_IN, V::MERGER_IN);
    merger_gelu<<<(tokens * V::MERGER_IN + 255) / 256, 256, 0, stream>>>(mlp, tokens * V::MERGER_IN);
    linear(mlp, out, "merger.linear_fc2", tokens, V::TEXT_HIDDEN, V::MERGER_IN);
    auto status = cudaStreamSynchronize(stream);
    cudaFree(ws);
    return cudaGetLastError() == cudaSuccess && status == cudaSuccess && ok;
}
} // namespace qwen4
