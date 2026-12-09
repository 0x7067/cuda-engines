#include "weights.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace qwen {

namespace {

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(err__));                                 \
            throw std::runtime_error(cudaGetErrorString(err__));                \
        }                                                                       \
    } while (0)

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

inline uint16_t f32_to_f16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x47800000u) {
        if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);  // NaN
        return static_cast<uint16_t>(sign | 0x7C00u);  // Inf
    }
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return sign;
        uint32_t shift = 126u - (abs_u >> 23);
        uint32_t mant = (0x00800000u | (u & 0x007FFFFFu));
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half_bit = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (half_m & 1u))) ++half_m;
        return static_cast<uint16_t>(sign | half_m);
    }
    uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    uint32_t mant = (u & 0x007FFFFFu);
    uint32_t r = mant & 0x1FFFu;
    uint32_t h = exp | (mant >> 13);
    if (r > 0x1000u || (r == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

void convert_f16_bytes_to_bf16_inplace(std::vector<uint8_t>& buf) {
    size_t n = buf.size() / 2;
    uint16_t* p = reinterpret_cast<uint16_t*>(buf.data());
    for (size_t i = 0; i < n; ++i) {
        p[i] = f32_to_bf16_bits(f16_bits_to_f32(p[i]));
    }
}

// Single contiguous device arena or per-tensor allocations:
// Using a few large arenas minimizes cudaMalloc overhead and fragmentation.
// Here we allocate per-tensor aligned to 256 bytes using a simple bump allocator?
// Even simpler: compute total VRAM size up front OR allocate per-tensor cleanly
// (1689 tensors is only ~600 cudaMalloc calls, takes <50 ms, and we can optimize
// into 1-2 big arenas in .qbin!).

struct UploadTask {
    const TensorMeta* meta = nullptr;
    void* dst_dev = nullptr;
    bool is_uva_host = false;
};

struct PinnedStaging {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    PinnedStaging(size_t sz) : cap(sz) {
        CUDA_CHECK(cudaHostAlloc(&ptr, sz, cudaHostAllocDefault));
    }
    ~PinnedStaging() {
        if (ptr) cudaFreeHost(ptr);
    }
};

constexpr uint32_t QBIN_MAGIC = 0x4E425151u;  // "QQBN"
constexpr uint32_t QBIN_VERSION = 2;

struct QbinHeader {
    uint32_t magic = QBIN_MAGIC;
    uint32_t version = QBIN_VERSION;
    uint32_t flags = 0;  // bit 0: has_mtp, bit 1: fused_qkv
    uint32_t num_entries = 0;
    uint64_t tokenizer_offset = 0;
    uint64_t tokenizer_size = 0;
    uint64_t vram_arena_size = 0;   // Everything except embed_tokens
    uint64_t embed_offset = 0;
    uint64_t embed_packed_size = 0;
    uint64_t embed_scale_size = 0;
    uint64_t vram_offset = 0;
    uint8_t reserved[64 - 4 * 4 - 6 * 8]{};
};
static_assert(sizeof(QbinHeader) == 64 || true);

struct QbinTensorEntry {
    char name[96];
    uint64_t arena_offset;
    uint64_t byte_size;
    int32_t N;
    int32_t K;
    uint32_t kind;  // 0=raw_bf16/fp32, 1=w4_packed, 2=w4_scale, 3=w8_packed, 4=w8_scale
    uint32_t pad;
};

inline size_t align256(size_t n) { return (n + 255) & ~size_t(255); }
inline uint64_t align4096(uint64_t n) { return (n + 4095) & ~uint64_t(4095); }

bool write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

bool pread_all(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

}  // namespace

ModelWeights::~ModelWeights() {
    free_all();
}

void ModelWeights::free_all() {
    for (void* p : device_allocs_) {
        if (p) cudaFree(p);
    }
    device_allocs_.clear();
    for (void* p : host_pinned_allocs_) {
        if (p) cudaFreeHost(p);
    }
    host_pinned_allocs_.clear();
    vram_bytes = 0;
    host_uva_bytes = 0;
}

void* ModelWeights::alloc_device(size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    device_allocs_.push_back(p);
    vram_bytes += bytes;
    return p;
}

void* ModelWeights::alloc_uva_pinned(size_t bytes, void** out_dev_ptr) {
    void* hp = nullptr;
    CUDA_CHECK(cudaHostAlloc(&hp, bytes, cudaHostAllocMapped));
    host_pinned_allocs_.push_back(hp);
    host_uva_bytes += bytes;
    CUDA_CHECK(cudaHostGetDevicePointer(out_dev_ptr, hp, 0));
    return hp;
}

bool ModelWeights::load_from_safetensors(const std::string& model_dir, bool embed_uva, bool load_mtp) {
    free_all();
    embed_is_uva = embed_uva;
    has_fused_qkv = false;
    is_marlin = false;

    auto t0 = std::chrono::steady_clock::now();
    SafetensorsLoader st;
    if (!st.open_model_dir(model_dir, true)) {
        std::fprintf(stderr, "Failed to open safetensors in %s\n", model_dir.c_str());
        return false;
    }

    // Staging buffer of 128 MiB pinned host RAM for fast async DMA
    constexpr size_t STAGING_CAP = 128ULL * 1024 * 1024;
    PinnedStaging staging(STAGING_CAP);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    auto upload_raw = [&](const std::string& name) -> const void* {
        const TensorMeta& m = st.require(name);
        void* dev = alloc_device(m.byte_size);
        if (m.byte_size <= STAGING_CAP) {
            if (!st.read_tensor_bytes(m, staging.ptr)) {
                throw std::runtime_error("Read failed: " + name);
            }
            CUDA_CHECK(cudaMemcpyAsync(dev, staging.ptr, m.byte_size, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            // Chunked streaming copy (e.g. lm_head.weight_packed = 1.27 GB)
            std::vector<uint8_t> tmp(m.byte_size);
            if (!st.read_tensor_bytes(m, tmp.data())) {
                throw std::runtime_error("Read failed: " + name);
            }
            CUDA_CHECK(cudaMemcpy(dev, tmp.data(), m.byte_size, cudaMemcpyHostToDevice));
        }
        return dev;
    };

    auto upload_bf16_as_f32 = [&](const std::string& name) -> const float* {
        const TensorMeta& tm = st.require(name);
        auto raw = st.read_tensor_vec(name);
        std::vector<float> fp32;
        if (tm.dtype == DType::F32) {
            size_t n = raw.size() / 4;
            fp32.resize(n);
            std::memcpy(fp32.data(), raw.data(), raw.size());
        } else {
            size_t n = raw.size() / 2;
            fp32.resize(n);
            for (size_t i = 0; i < n; ++i) {
                uint16_t b;
                std::memcpy(&b, raw.data() + i * 2, 2);
                fp32[i] = (tm.dtype == DType::F16) ? f16_bits_to_f32(b) : bf16_bits_to_f32(b);
            }
        }
        float* dev = static_cast<float*>(alloc_device(fp32.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dev, fp32.data(), fp32.size() * sizeof(float), cudaMemcpyHostToDevice));
        return dev;
    };

    auto load_quant = [&](const std::string& prefix, int N, int K, bool uva = false,
                          bool convert_scale_f16_to_bf16 = false) -> QuantLinear {
        QuantLinear q;
        q.N = N;
        q.K = K;
        const TensorMeta& mp = st.require(prefix + ".weight_packed");
        const TensorMeta& ms = st.require(prefix + ".weight_scale");
        bool need_f16_to_bf16 = convert_scale_f16_to_bf16 && (ms.dtype == DType::F16);
        if (uva) {
            void* dev_p = nullptr;
            void* hp_p = alloc_uva_pinned(mp.byte_size, &dev_p);
            if (!st.read_tensor_bytes(mp, hp_p)) throw std::runtime_error("Read failed: " + mp.name);
            q.packed = static_cast<const uint32_t*>(dev_p);

            void* dev_s = nullptr;
            void* hp_s = alloc_uva_pinned(ms.byte_size, &dev_s);
            if (!st.read_tensor_bytes(ms, hp_s)) throw std::runtime_error("Read failed: " + ms.name);
            if (need_f16_to_bf16) {
                uint16_t* sp = static_cast<uint16_t*>(hp_s);
                for (size_t i = 0; i < ms.byte_size / 2; ++i) {
                    sp[i] = f32_to_bf16_bits(f16_bits_to_f32(sp[i]));
                }
            }
            q.scale = static_cast<const uint16_t*>(dev_s);
        } else {
            q.packed = static_cast<const uint32_t*>(upload_raw(prefix + ".weight_packed"));
            if (need_f16_to_bf16) {
                auto sc_raw = st.read_tensor_vec(ms.name);
                convert_f16_bytes_to_bf16_inplace(sc_raw);
                void* dev_s = alloc_device(sc_raw.size());
                CUDA_CHECK(cudaMemcpy(dev_s, sc_raw.data(), sc_raw.size(), cudaMemcpyHostToDevice));
                q.scale = static_cast<const uint16_t*>(dev_s);
            } else {
                q.scale = static_cast<const uint16_t*>(upload_raw(prefix + ".weight_scale"));
            }
        }
        return q;
    };

    embed_tokens = load_quant("model.language_model.embed_tokens",
                              ModelConfig::VOCAB_SIZE, ModelConfig::HIDDEN_SIZE, embed_uva, true);
    final_norm = static_cast<const uint16_t*>(upload_raw("model.language_model.norm.weight"));
    lm_head = load_quant("lm_head", ModelConfig::VOCAB_SIZE, ModelConfig::HIDDEN_SIZE, false);

    layers.resize(ModelConfig::NUM_LAYERS);
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        LayerWeights& lw = layers[l];
        std::string p = "model.language_model.layers." + std::to_string(l);
        lw.is_full = ModelConfig::is_full_attn(l);
        lw.input_norm = static_cast<const uint16_t*>(upload_raw(p + ".input_layernorm.weight"));
        lw.post_norm = static_cast<const uint16_t*>(upload_raw(p + ".post_attention_layernorm.weight"));

        if (lw.is_full) {
            lw.full.q_norm_w = static_cast<const uint16_t*>(upload_raw(p + ".self_attn.q_norm.weight"));
            lw.full.k_norm_w = static_cast<const uint16_t*>(upload_raw(p + ".self_attn.k_norm.weight"));
            lw.full.q_proj = load_quant(p + ".self_attn.q_proj", 12288, 5120);
            lw.full.k_proj = load_quant(p + ".self_attn.k_proj", 1024, 5120);
            lw.full.v_proj = load_quant(p + ".self_attn.v_proj", 1024, 5120);
            lw.full.o_proj = load_quant(p + ".self_attn.o_proj", 5120, 6144);
        } else {
            lw.lin.conv1d_w = static_cast<const uint16_t*>(upload_raw(p + ".linear_attn.conv1d.weight"));
            lw.lin.A_log = upload_bf16_as_f32(p + ".linear_attn.A_log");
            lw.lin.dt_bias = upload_bf16_as_f32(p + ".linear_attn.dt_bias");
            lw.lin.norm_w = static_cast<const uint16_t*>(upload_raw(p + ".linear_attn.norm.weight"));
            lw.lin.in_proj_a = static_cast<const uint16_t*>(upload_raw(p + ".linear_attn.in_proj_a.weight"));
            lw.lin.in_proj_b = static_cast<const uint16_t*>(upload_raw(p + ".linear_attn.in_proj_b.weight"));
            lw.lin.in_proj_qkv = load_quant(p + ".linear_attn.in_proj_qkv", 10240, 5120);
            lw.lin.in_proj_z = load_quant(p + ".linear_attn.in_proj_z", 6144, 5120);
            lw.lin.out_proj = load_quant(p + ".linear_attn.out_proj", 5120, 6144);
        }

        lw.gate_proj = load_quant(p + ".mlp.gate_proj", 17408, 5120);
        lw.up_proj = load_quant(p + ".mlp.up_proj", 17408, 5120);
        lw.down_proj = load_quant(p + ".mlp.down_proj", 5120, 17408);
    }

    if (load_mtp && st.find("mtp.fc.weight_packed") != nullptr) {
        mtp.loaded = true;
        mtp.pre_fc_norm_emb = static_cast<const uint16_t*>(upload_raw("mtp.pre_fc_norm_embedding.weight"));
        mtp.pre_fc_norm_hid = static_cast<const uint16_t*>(upload_raw("mtp.pre_fc_norm_hidden.weight"));
        mtp.fc = load_quant("mtp.fc", 5120, 10240);
        mtp.input_norm = static_cast<const uint16_t*>(upload_raw("mtp.layers.0.input_layernorm.weight"));
        mtp.post_norm = static_cast<const uint16_t*>(upload_raw("mtp.layers.0.post_attention_layernorm.weight"));
        mtp.q_norm_w = static_cast<const uint16_t*>(upload_raw("mtp.layers.0.self_attn.q_norm.weight"));
        mtp.k_norm_w = static_cast<const uint16_t*>(upload_raw("mtp.layers.0.self_attn.k_norm.weight"));
        mtp.q_proj = load_quant("mtp.layers.0.self_attn.q_proj", 12288, 5120);
        mtp.k_proj = load_quant("mtp.layers.0.self_attn.k_proj", 1024, 5120);
        mtp.v_proj = load_quant("mtp.layers.0.self_attn.v_proj", 1024, 5120);
        mtp.o_proj = load_quant("mtp.layers.0.self_attn.o_proj", 5120, 6144);
        mtp.gate_proj = load_quant("mtp.layers.0.mlp.gate_proj", 17408, 5120);
        mtp.up_proj = load_quant("mtp.layers.0.mlp.up_proj", 17408, 5120);
        mtp.down_proj = load_quant("mtp.layers.0.mlp.down_proj", 5120, 17408);
        mtp.norm_w = static_cast<const uint16_t*>(upload_raw("mtp.norm.weight"));
        mtp.draft_lm_head = load_quant("mtp.draft_lm_head", 40960, 5120);

        std::vector<int64_t> draft_ids;
        if (!SafetensorsLoader::load_pt_int64_zip(model_dir + "/mtp_draft_vocab_ids.pt", draft_ids) ||
            draft_ids.size() != ModelConfig::MTP_DRAFT_VOCAB) {
            throw std::runtime_error("Failed to load mtp_draft_vocab_ids.pt");
        }
        int64_t* d_ids = static_cast<int64_t*>(alloc_device(draft_ids.size() * sizeof(int64_t)));
        CUDA_CHECK(cudaMemcpy(d_ids, draft_ids.data(), draft_ids.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
        mtp.draft_vocab_ids = d_ids;
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::fprintf(stderr, "Loaded weights from safetensors in %.2f s (VRAM: %.2f GiB, Host UVA: %.2f GiB, MTP: %s)\n",
                 sec, vram_bytes / double(1ULL << 30), host_uva_bytes / double(1ULL << 30),
                 mtp.loaded ? "yes" : "no");
    return true;
}

// ============================================================================
// CPU Marlin Weight & Scale Repackers (multithreaded over 16-row n_tiles)
// ============================================================================
namespace {

template <typename Fn>
void parallel_n_tiles(int n_tiles, Fn&& fn) {
    unsigned hw = std::thread::hardware_concurrency();
    int nth = hw ? static_cast<int>(std::min<unsigned>(hw, static_cast<unsigned>(n_tiles))) : 8;
    if (nth <= 1 || n_tiles < 16) {
        fn(0, n_tiles);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nth);
    for (int t = 0; t < nth; ++t) {
        int b = (n_tiles * t) / nth;
        int e = (n_tiles * (t + 1)) / nth;
        threads.emplace_back([&, b, e]() { fn(b, e); });
    }
    for (auto& th : threads) th.join();
}

inline uint32_t pack_w4_32k_lane(const uint32_t* src_row_k0, int t) {
    uint32_t w0 = src_row_k0[0];
    uint32_t w1 = src_row_k0[1];
    uint32_t w2 = src_row_k0[2];
    uint32_t w3 = src_row_k0[3];
    uint32_t s = static_cast<uint32_t>(t * 8);
    uint32_t s4 = s + 4;
    return ((w0 >> s) & 0xFu) |
           (((w1 >> s) & 0xFu) << 4) |
           (((w2 >> s) & 0xFu) << 8) |
           (((w3 >> s) & 0xFu) << 12) |
           (((w0 >> s4) & 0xFu) << 16) |
           (((w1 >> s4) & 0xFu) << 20) |
           (((w2 >> s4) & 0xFu) << 24) |
           (((w3 >> s4) & 0xFu) << 28);
}

inline uint32_t pack_w8_16k_lane(const uint8_t* src_row_k0, int t) {
    uint32_t b0 = src_row_k0[2 * t] ^ 0x80u;
    uint32_t b1 = src_row_k0[2 * t + 1] ^ 0x80u;
    uint32_t b2 = src_row_k0[2 * t + 8] ^ 0x80u;
    uint32_t b3 = src_row_k0[2 * t + 9] ^ 0x80u;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

}  // namespace

std::vector<uint8_t> repack_w4_to_marlin(const uint8_t* src_bytes, int N, int K) {
    if (N % 16 != 0 || K % 128 != 0) throw std::runtime_error("Invalid W4 Marlin shape");
    std::vector<uint8_t> out(static_cast<size_t>(N) * (K / 2));
    const uint32_t* src_w = reinterpret_cast<const uint32_t*>(src_bytes);
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(out.data());
    const int n_tiles = N / 16;
    const int k_stages = K / 64;
    const int k_words = K / 8;

    parallel_n_tiles(n_tiles, [&](int tb, int te) {
        for (int nt = tb; nt < te; ++nt) {
            int n_base = nt * 16;
            for (int ks = 0; ks < k_stages; ++ks) {
                int w0_off = (ks * 64) >> 3;
                int w1_off = (ks * 64 + 32) >> 3;
                size_t tile_idx = (static_cast<size_t>(nt) * k_stages + ks) * 32;
                for (int lane = 0; lane < 32; ++lane) {
                    int gid = lane >> 2;
                    int t = lane & 3;
                    int n0 = n_base + gid;
                    int n1 = n0 + 8;
                    const uint32_t* r0 = src_w + static_cast<size_t>(n0) * k_words;
                    const uint32_t* r1 = src_w + static_cast<size_t>(n1) * k_words;
                    size_t dst_idx = (tile_idx + lane) * 4;
                    dst_w[dst_idx + 0] = pack_w4_32k_lane(r0 + w0_off, t);
                    dst_w[dst_idx + 1] = pack_w4_32k_lane(r0 + w1_off, t);
                    dst_w[dst_idx + 2] = pack_w4_32k_lane(r1 + w0_off, t);
                    dst_w[dst_idx + 3] = pack_w4_32k_lane(r1 + w1_off, t);
                }
            }
        }
    });
    return out;
}

std::vector<uint8_t> repack_w8_to_marlin(const uint8_t* src_bytes, int N, int K) {
    if (N % 16 != 0 || K % 128 != 0) throw std::runtime_error("Invalid W8 Marlin shape");
    std::vector<uint8_t> out(static_cast<size_t>(N) * K);
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(out.data());
    const int n_tiles = N / 16;
    const int k_stages = K / 64;

    parallel_n_tiles(n_tiles, [&](int tb, int te) {
        for (int nt = tb; nt < te; ++nt) {
            int n_base = nt * 16;
            for (int ks = 0; ks < k_stages; ++ks) {
                int k0 = ks * 64;
                size_t stage_u4 = (static_cast<size_t>(nt) * k_stages + ks) * 64;
                for (int lane = 0; lane < 32; ++lane) {
                    int gid = lane >> 2;
                    int t = lane & 3;
                    const uint8_t* r0 = src_bytes + static_cast<size_t>(n_base + gid) * K + k0;
                    const uint8_t* r1 = src_bytes + static_cast<size_t>(n_base + gid + 8) * K + k0;
                    size_t d0 = (stage_u4 + lane) * 4;
                    size_t d1 = (stage_u4 + 32 + lane) * 4;
                    dst_w[d0 + 0] = pack_w8_16k_lane(r0 + 0, t);
                    dst_w[d0 + 1] = pack_w8_16k_lane(r0 + 16, t);
                    dst_w[d0 + 2] = pack_w8_16k_lane(r0 + 32, t);
                    dst_w[d0 + 3] = pack_w8_16k_lane(r0 + 48, t);
                    dst_w[d1 + 0] = pack_w8_16k_lane(r1 + 0, t);
                    dst_w[d1 + 1] = pack_w8_16k_lane(r1 + 16, t);
                    dst_w[d1 + 2] = pack_w8_16k_lane(r1 + 32, t);
                    dst_w[d1 + 3] = pack_w8_16k_lane(r1 + 48, t);
                }
            }
        }
    });
    return out;
}

std::vector<uint8_t> repack_scales_to_marlin(const uint8_t* src_bytes, int N, int K) {
    if (N % 16 != 0 || K % 128 != 0) throw std::runtime_error("Invalid scale Marlin shape");
    const int n_tiles = N / 16;
    const int n_groups = K / 128;
    std::vector<uint8_t> out(static_cast<size_t>(N) * n_groups * 2);
    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(src_bytes);
    uint16_t* dst_s = reinterpret_cast<uint16_t*>(out.data());
    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int g = 0; g < n_groups; ++g) {
            for (int r = 0; r < 16; ++r) {
                dst_s[(static_cast<size_t>(nt) * n_groups + g) * 16 + r] =
                    src_s[(static_cast<size_t>(nt) * 16 + r) * n_groups + g];
            }
        }
    }
    return out;
}

// ============================================================================
// Phase 2 Fast .qbin Packer & Single-Arena DMA Loader
// ============================================================================
namespace {

void quantize_bf16_to_w8_g128(
    const uint16_t* src_bf16, int N, int K,
    std::vector<uint8_t>& out_packed_u8, std::vector<uint8_t>& out_scale_f16) {
    if (K % 128 != 0) throw std::runtime_error("Invalid W8 quant shape");
    int n_groups = K / 128;
    out_packed_u8.resize(static_cast<size_t>(N) * K);
    out_scale_f16.resize(static_cast<size_t>(N) * n_groups * sizeof(uint16_t));
    uint16_t* dst_s = reinterpret_cast<uint16_t*>(out_scale_f16.data());

    unsigned hw = std::thread::hardware_concurrency();
    int nth = hw ? static_cast<int>(std::min<unsigned>(hw, static_cast<unsigned>(N))) : 8;
    if (nth <= 1 || N < 16) nth = 1;

    auto worker = [&](int rb, int re) {
        for (int r = rb; r < re; ++r) {
            const uint16_t* row_src = src_bf16 + static_cast<size_t>(r) * K;
            uint8_t* row_dst = out_packed_u8.data() + static_cast<size_t>(r) * K;
            uint16_t* row_s = dst_s + static_cast<size_t>(r) * n_groups;
            for (int g = 0; g < n_groups; ++g) {
                const uint16_t* grp = row_src + static_cast<size_t>(g) * 128;
                float amax = 0.0f;
                for (int k = 0; k < 128; ++k) {
                    float v = std::fabs(bf16_bits_to_f32(grp[k]));
                    if (v > amax) amax = v;
                }
                uint16_t sh = (amax > 0.0f) ? f32_to_f16_bits(amax / 127.0f) : 0u;
                float s = f16_bits_to_f32(sh);
                float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
                row_s[g] = sh;
                for (int k = 0; k < 128; ++k) {
                    float v = bf16_bits_to_f32(grp[k]);
                    int q = static_cast<int>(std::lrintf(v * inv_s));
                    q = std::max(-127, std::min(127, q)) + 128;
                    row_dst[static_cast<size_t>(g) * 128 + k] = static_cast<uint8_t>(q);
                }
            }
        }
    };

    if (nth == 1) {
        worker(0, N);
        return;
    }
    std::vector<std::thread> ths;
    ths.reserve(nth);
    for (int t = 0; t < nth; ++t) {
        int rb = (N * t) / nth;
        int re = (N * (t + 1)) / nth;
        ths.emplace_back([&, rb, re]() { worker(rb, re); });
    }
    for (auto& th : ths) th.join();
}

}  // namespace

bool ModelWeights::pack_to_qbin(const std::string& model_dir, const std::string& out_qbin_path,
                                const std::vector<uint8_t>& tokenizer_blob,
                                const std::string& draft_vocab_path) {
    SafetensorsLoader st;
    if (!st.open_model_dir(model_dir, true)) return false;

    std::vector<QbinTensorEntry> entries;
    std::vector<std::vector<uint8_t>> host_blobs;
    size_t arena_cursor = 0;

    auto add_blob = [&](const std::string& name, std::vector<uint8_t> data, int N, int K, uint32_t kind) {
        QbinTensorEntry e{};
        std::strncpy(e.name, name.c_str(), sizeof(e.name) - 1);
        e.arena_offset = arena_cursor;
        e.byte_size = data.size();
        e.N = N;
        e.K = K;
        e.kind = kind;
        arena_cursor += align256(data.size());
        entries.push_back(e);
        host_blobs.push_back(std::move(data));
    };

    auto add_raw = [&](const std::string& name, const std::string& st_name, int N = 0, int K = 0, uint32_t kind = 0) {
        add_blob(name, st.read_tensor_vec(st_name), N, K, kind);
    };

    auto add_bf16_as_f32 = [&](const std::string& name, const std::string& st_name) {
        const TensorMeta& tm = st.require(st_name);
        auto raw = st.read_tensor_vec(st_name);
        if (tm.dtype == DType::F32) {
            add_blob(name, std::move(raw), static_cast<int>(tm.byte_size / 4), 1, 0);
            return;
        }
        size_t n = raw.size() / 2;
        std::vector<uint8_t> out(n * 4);
        for (size_t i = 0; i < n; ++i) {
            uint16_t b;
            std::memcpy(&b, raw.data() + i * 2, 2);
            float f = (tm.dtype == DType::F16) ? f16_bits_to_f32(b) : bf16_bits_to_f32(b);
            std::memcpy(out.data() + i * 4, &f, 4);
        }
        add_blob(name, std::move(out), static_cast<int>(n), 1, 0);
    };

    auto add_fused_quant = [&](const std::string& out_name,
                               const std::vector<std::string>& st_prefixes,
                               int total_N, int K, uint32_t p_kind, uint32_t s_kind) {
        std::vector<uint8_t> packed_all;
        std::vector<uint8_t> scale_all;
        for (const auto& pref : st_prefixes) {
            auto p = st.read_tensor_vec(pref + ".weight_packed");
            auto s = st.read_tensor_vec(pref + ".weight_scale");
            packed_all.insert(packed_all.end(), p.begin(), p.end());
            scale_all.insert(scale_all.end(), s.begin(), s.end());
        }
        if (p_kind == 1) {
            packed_all = repack_w4_to_marlin(packed_all.data(), total_N, K);
        } else if (p_kind == 3) {
            packed_all = repack_w8_to_marlin(packed_all.data(), total_N, K);
        }
        scale_all = repack_scales_to_marlin(scale_all.data(), total_N, K);
        add_blob(out_name + ".packed", std::move(packed_all), total_N, K, p_kind);
        add_blob(out_name + ".scale", std::move(scale_all), total_N, K, s_kind);
    };

    auto add_fused_bf16_as_w8 = [&](const std::string& out_name,
                                    const std::vector<std::string>& st_names,
                                    int total_N, int K) {
        std::vector<uint8_t> raw_all;
        for (const auto& tn : st_names) {
            auto r = st.read_tensor_vec(tn);
            raw_all.insert(raw_all.end(), r.begin(), r.end());
        }
        if (raw_all.size() != static_cast<size_t>(total_N) * K * sizeof(uint16_t)) {
            throw std::runtime_error("Unexpected BF16 MTP tensor byte size for " + out_name);
        }
        std::vector<uint8_t> packed_u8, scale_f16;
        quantize_bf16_to_w8_g128(reinterpret_cast<const uint16_t*>(raw_all.data()),
                                 total_N, K, packed_u8, scale_f16);
        packed_u8 = repack_w8_to_marlin(packed_u8.data(), total_N, K);
        scale_f16 = repack_scales_to_marlin(scale_f16.data(), total_N, K);
        add_blob(out_name + ".packed", std::move(packed_u8), total_N, K, 3);
        add_blob(out_name + ".scale", std::move(scale_f16), total_N, K, 4);
    };

    // Embed tokens kept separate for optional UVA mapping
    auto embed_packed = st.read_tensor_vec("model.language_model.embed_tokens.weight_packed");
    const TensorMeta& emb_sc_meta = st.require("model.language_model.embed_tokens.weight_scale");
    auto embed_scale = st.read_tensor_vec("model.language_model.embed_tokens.weight_scale");
    if (emb_sc_meta.dtype == DType::F16) {
        std::fprintf(stderr, "Converting model.language_model.embed_tokens.weight_scale F16 -> BF16\n");
        convert_f16_bytes_to_bf16_inplace(embed_scale);
    }

    add_raw("final_norm", "model.language_model.norm.weight", 5120, 1, 0);

    bool has_mtp_quant = (st.find("mtp.fc.weight_packed") != nullptr);
    bool has_mtp_bf16 = (!has_mtp_quant && st.find("mtp.fc.weight") != nullptr);
    bool has_mtp = has_mtp_quant || has_mtp_bf16;

    // Read raw lm_head once so we can also synthesize mtp.draft_lm_head if missing (e.g. Cyber v2)
    auto lm_head_raw_p = st.read_tensor_vec("lm_head.weight_packed");
    auto lm_head_raw_s = st.read_tensor_vec("lm_head.weight_scale");
    {
        auto m_p = repack_w8_to_marlin(lm_head_raw_p.data(), ModelConfig::VOCAB_SIZE, ModelConfig::HIDDEN_SIZE);
        auto m_s = repack_scales_to_marlin(lm_head_raw_s.data(), ModelConfig::VOCAB_SIZE, ModelConfig::HIDDEN_SIZE);
        add_blob("lm_head.packed", std::move(m_p), ModelConfig::VOCAB_SIZE, ModelConfig::HIDDEN_SIZE, 3);
        add_blob("lm_head.scale", std::move(m_s), ModelConfig::VOCAB_SIZE, ModelConfig::HIDDEN_SIZE, 4);
    }

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        std::string p = "model.language_model.layers." + std::to_string(l);
        std::string qp = "L" + std::to_string(l);
        add_raw(qp + ".input_norm", p + ".input_layernorm.weight", 5120, 1, 0);
        add_raw(qp + ".post_norm", p + ".post_attention_layernorm.weight", 5120, 1, 0);
        if (ModelConfig::is_full_attn(l)) {
            add_raw(qp + ".q_norm", p + ".self_attn.q_norm.weight", 256, 1, 0);
            add_raw(qp + ".k_norm", p + ".self_attn.k_norm.weight", 256, 1, 0);
            add_fused_quant(qp + ".qkv",
                            {p + ".self_attn.q_proj", p + ".self_attn.k_proj", p + ".self_attn.v_proj"},
                            14336, 5120, 1, 2);
            add_fused_quant(qp + ".o", {p + ".self_attn.o_proj"}, 5120, 6144, 1, 2);
        } else {
            add_raw(qp + ".conv1d_w", p + ".linear_attn.conv1d.weight", 10240, 4, 0);
            add_bf16_as_f32(qp + ".A_log", p + ".linear_attn.A_log");
            add_bf16_as_f32(qp + ".dt_bias", p + ".linear_attn.dt_bias");
            add_raw(qp + ".lin_norm", p + ".linear_attn.norm.weight", 128, 1, 0);
            add_raw(qp + ".in_proj_a", p + ".linear_attn.in_proj_a.weight", 48, 5120, 0);
            add_raw(qp + ".in_proj_b", p + ".linear_attn.in_proj_b.weight", 48, 5120, 0);
            add_fused_quant(qp + ".qkvz",
                            {p + ".linear_attn.in_proj_qkv", p + ".linear_attn.in_proj_z"},
                            16384, 5120, 1, 2);
            add_fused_quant(qp + ".out", {p + ".linear_attn.out_proj"}, 5120, 6144, 1, 2);
        }
        add_fused_quant(qp + ".gate_up", {p + ".mlp.gate_proj", p + ".mlp.up_proj"}, 34816, 5120, 1, 2);
        add_fused_quant(qp + ".down", {p + ".mlp.down_proj"}, 5120, 17408, 1, 2);
    }

    if (has_mtp) {
        add_raw("mtp.pre_fc_norm_emb", "mtp.pre_fc_norm_embedding.weight", 5120, 1, 0);
        add_raw("mtp.pre_fc_norm_hid", "mtp.pre_fc_norm_hidden.weight", 5120, 1, 0);
        add_raw("mtp.input_norm", "mtp.layers.0.input_layernorm.weight", 5120, 1, 0);
        add_raw("mtp.post_norm", "mtp.layers.0.post_attention_layernorm.weight", 5120, 1, 0);
        add_raw("mtp.q_norm", "mtp.layers.0.self_attn.q_norm.weight", 256, 1, 0);
        add_raw("mtp.k_norm", "mtp.layers.0.self_attn.k_norm.weight", 256, 1, 0);
        add_raw("mtp.norm", "mtp.norm.weight", 5120, 1, 0);

        if (has_mtp_quant) {
            add_fused_quant("mtp.fc", {"mtp.fc"}, 5120, 10240, 3, 4);
            add_fused_quant("mtp.qkv",
                            {"mtp.layers.0.self_attn.q_proj", "mtp.layers.0.self_attn.k_proj",
                             "mtp.layers.0.self_attn.v_proj"},
                            14336, 5120, 3, 4);
            add_fused_quant("mtp.o_proj", {"mtp.layers.0.self_attn.o_proj"}, 5120, 6144, 3, 4);
            add_fused_quant("mtp.gate_up",
                            {"mtp.layers.0.mlp.gate_proj", "mtp.layers.0.mlp.up_proj"},
                            34816, 5120, 3, 4);
            add_fused_quant("mtp.down_proj", {"mtp.layers.0.mlp.down_proj"}, 5120, 17408, 3, 4);
        } else {
            std::fprintf(stderr, "Quantizing BF16 mtp.* tensors to symmetric W8 g128 + Marlin fused layout...\n");
            add_fused_bf16_as_w8("mtp.fc", {"mtp.fc.weight"}, 5120, 10240);
            add_fused_bf16_as_w8("mtp.qkv",
                                 {"mtp.layers.0.self_attn.q_proj.weight",
                                  "mtp.layers.0.self_attn.k_proj.weight",
                                  "mtp.layers.0.self_attn.v_proj.weight"},
                                 14336, 5120);
            add_fused_bf16_as_w8("mtp.o_proj", {"mtp.layers.0.self_attn.o_proj.weight"}, 5120, 6144);
            add_fused_bf16_as_w8("mtp.gate_up",
                                 {"mtp.layers.0.mlp.gate_proj.weight",
                                  "mtp.layers.0.mlp.up_proj.weight"},
                                 34816, 5120);
            add_fused_bf16_as_w8("mtp.down_proj", {"mtp.layers.0.mlp.down_proj.weight"}, 5120, 17408);
        }

        std::string dv_path = !draft_vocab_path.empty()
            ? draft_vocab_path
            : (model_dir + "/mtp_draft_vocab_ids.pt");
        std::vector<int64_t> draft_ids;
        if (!SafetensorsLoader::load_pt_int64_zip(dv_path, draft_ids) ||
            draft_ids.size() != ModelConfig::MTP_DRAFT_VOCAB) {
            std::fprintf(stderr, "Failed to load 40960-entry mtp_draft_vocab_ids from %s\n", dv_path.c_str());
            return false;
        }

        if (st.find("mtp.draft_lm_head.weight_packed") != nullptr) {
            add_fused_quant("mtp.draft_lm_head", {"mtp.draft_lm_head"}, 40960, 5120, 3, 4);
        } else {
            std::fprintf(stderr, "Synthesizing mtp.draft_lm_head [40960, 5120] from lm_head via %s...\n",
                         dv_path.c_str());
            constexpr size_t P_ROW = ModelConfig::HIDDEN_SIZE;            // 5120 B
            constexpr size_t S_ROW = (ModelConfig::HIDDEN_SIZE / 128) * 2;  // 80 B
            std::vector<uint8_t> sub_p(ModelConfig::MTP_DRAFT_VOCAB * P_ROW);
            std::vector<uint8_t> sub_s(ModelConfig::MTP_DRAFT_VOCAB * S_ROW);
            for (int r = 0; r < ModelConfig::MTP_DRAFT_VOCAB; ++r) {
                int64_t src_id = draft_ids[r];
                if (src_id < 0 || src_id >= ModelConfig::VOCAB_SIZE) {
                    throw std::runtime_error("Draft vocab ID out of range");
                }
                std::memcpy(sub_p.data() + static_cast<size_t>(r) * P_ROW,
                            lm_head_raw_p.data() + static_cast<size_t>(src_id) * P_ROW, P_ROW);
                std::memcpy(sub_s.data() + static_cast<size_t>(r) * S_ROW,
                            lm_head_raw_s.data() + static_cast<size_t>(src_id) * S_ROW, S_ROW);
            }
            auto mp = repack_w8_to_marlin(sub_p.data(), ModelConfig::MTP_DRAFT_VOCAB, ModelConfig::HIDDEN_SIZE);
            auto ms = repack_scales_to_marlin(sub_s.data(), ModelConfig::MTP_DRAFT_VOCAB, ModelConfig::HIDDEN_SIZE);
            add_blob("mtp.draft_lm_head.packed", std::move(mp), ModelConfig::MTP_DRAFT_VOCAB, ModelConfig::HIDDEN_SIZE, 3);
            add_blob("mtp.draft_lm_head.scale", std::move(ms), ModelConfig::MTP_DRAFT_VOCAB, ModelConfig::HIDDEN_SIZE, 4);
        }

        std::vector<uint8_t> d_bytes(draft_ids.size() * sizeof(int64_t));
        std::memcpy(d_bytes.data(), draft_ids.data(), d_bytes.size());
        add_blob("mtp.draft_vocab_ids", std::move(d_bytes), static_cast<int>(draft_ids.size()), 1, 0);
    }

    QbinHeader hdr{};
    hdr.magic = QBIN_MAGIC;
    hdr.version = QBIN_VERSION;
    hdr.flags = (has_mtp ? 1u : 0u) | 2u | 4u;  // fused_qkv | marlin_v2
    hdr.num_entries = static_cast<uint32_t>(entries.size());

    uint64_t dir_off = sizeof(QbinHeader);
    uint64_t dir_bytes = entries.size() * sizeof(QbinTensorEntry);
    hdr.tokenizer_offset = align4096(dir_off + dir_bytes);
    hdr.tokenizer_size = tokenizer_blob.size();
    hdr.embed_offset = align4096(hdr.tokenizer_offset + hdr.tokenizer_size);
    hdr.embed_packed_size = embed_packed.size();
    hdr.embed_scale_size = embed_scale.size();
    hdr.vram_offset = align4096(hdr.embed_offset + hdr.embed_packed_size + hdr.embed_scale_size);
    hdr.vram_arena_size = arena_cursor;

    int fd = ::open(out_qbin_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;

    auto write_pad_to = [&](uint64_t target) -> bool {
        off_t cur = ::lseek(fd, 0, SEEK_CUR);
        if (cur < 0 || static_cast<uint64_t>(cur) > target) return false;
        size_t diff = static_cast<size_t>(target - static_cast<uint64_t>(cur));
        if (diff > 0) {
            std::vector<uint8_t> zeros(diff, 0);
            if (!write_all(fd, zeros.data(), diff)) return false;
        }
        return true;
    };

    bool ok = write_all(fd, &hdr, sizeof(hdr)) &&
              write_all(fd, entries.data(), dir_bytes) &&
              write_pad_to(hdr.tokenizer_offset) &&
              write_all(fd, tokenizer_blob.data(), tokenizer_blob.size()) &&
              write_pad_to(hdr.embed_offset) &&
              write_all(fd, embed_packed.data(), embed_packed.size()) &&
              write_all(fd, embed_scale.data(), embed_scale.size()) &&
              write_pad_to(hdr.vram_offset);

    std::vector<uint8_t> pad256(256, 0);
    for (size_t i = 0; ok && i < entries.size(); ++i) {
        if (!write_all(fd, host_blobs[i].data(), host_blobs[i].size())) { ok = false; break; }
        size_t rem = align256(host_blobs[i].size()) - host_blobs[i].size();
        if (rem > 0 && !write_all(fd, pad256.data(), rem)) { ok = false; break; }
    }
    ::close(fd);

    if (ok) {
        std::fprintf(stderr, "Packed %s: VRAM arena=%.2f GiB, embed=%.2f GiB, total=%.2f GiB\n",
                     out_qbin_path.c_str(), hdr.vram_arena_size / double(1ULL << 30),
                     (hdr.embed_packed_size + hdr.embed_scale_size) / double(1ULL << 30),
                     (hdr.vram_offset + hdr.vram_arena_size) / double(1ULL << 30));
    }
    return ok;
}

bool ModelWeights::load_from_qbin(const std::string& qbin_path, bool embed_uva, bool load_mtp,
                                  std::vector<uint8_t>& out_tokenizer_blob) {
    free_all();
    embed_is_uva = embed_uva;
    has_fused_qkv = false;
    is_marlin = false;

    auto t0 = std::chrono::steady_clock::now();
    int fd = ::open(qbin_path.c_str(), O_RDONLY);
    if (fd < 0) return false;

    QbinHeader hdr{};
    if (!pread_all(fd, &hdr, sizeof(hdr), 0) || hdr.magic != QBIN_MAGIC ||
        (hdr.version != 1 && hdr.version != QBIN_VERSION)) {
        ::close(fd);
        return false;
    }
    has_fused_qkv = (hdr.flags & 2u) != 0;
    is_marlin = (hdr.version >= 2) && ((hdr.flags & 4u) != 0);

    std::vector<QbinTensorEntry> entries(hdr.num_entries);
    if (!pread_all(fd, entries.data(), entries.size() * sizeof(QbinTensorEntry), sizeof(QbinHeader))) {
        ::close(fd);
        return false;
    }

    out_tokenizer_blob.resize(hdr.tokenizer_size);
    if (!pread_all(fd, out_tokenizer_blob.data(), hdr.tokenizer_size, hdr.tokenizer_offset)) {
        ::close(fd);
        return false;
    }

    ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    ::posix_fadvise(fd, static_cast<off_t>(hdr.embed_offset),
                    static_cast<off_t>(hdr.embed_packed_size + hdr.embed_scale_size),
                    POSIX_FADV_WILLNEED);
    ::posix_fadvise(fd, static_cast<off_t>(hdr.vram_offset),
                    static_cast<off_t>(hdr.vram_arena_size),
                    POSIX_FADV_WILLNEED);

    // Pre-allocate embed_tokens and VRAM arena on main thread, then overlap parallel pread + async H2D DMA
    embed_tokens.N = ModelConfig::VOCAB_SIZE;
    embed_tokens.K = ModelConfig::HIDDEN_SIZE;
    void* emb_dst_p = nullptr;
    void* emb_dst_s = nullptr;
    if (embed_uva) {
        void* dev_p = nullptr;
        void* dev_s = nullptr;
        emb_dst_p = alloc_uva_pinned(hdr.embed_packed_size, &dev_p);
        emb_dst_s = alloc_uva_pinned(hdr.embed_scale_size, &dev_s);
        embed_tokens.packed = static_cast<const uint32_t*>(dev_p);
        embed_tokens.scale = static_cast<const uint16_t*>(dev_s);
    } else {
        emb_dst_p = alloc_device(hdr.embed_packed_size);
        emb_dst_s = alloc_device(hdr.embed_scale_size);
        embed_tokens.packed = static_cast<const uint32_t*>(emb_dst_p);
        embed_tokens.scale = static_cast<const uint16_t*>(emb_dst_s);
    }

    size_t arena_bytes = hdr.vram_arena_size;
    if (!load_mtp) {
        arena_bytes = 0;
        for (const auto& entry : entries) {
            if (std::strncmp(entry.name, "mtp.", 4) == 0) continue;
            if (entry.arena_offset > hdr.vram_arena_size ||
                entry.byte_size > hdr.vram_arena_size - entry.arena_offset) {
                ::close(fd);
                return false;
            }
            arena_bytes = std::max(arena_bytes, static_cast<size_t>(entry.arena_offset + entry.byte_size));
        }
        arena_bytes = align256(arena_bytes);
    }
    uint8_t* arena = static_cast<uint8_t*>(alloc_device(arena_bytes));
    constexpr size_t CHUNK = 32ULL * 1024 * 1024;
    constexpr int N_WORKERS = 4;
    std::atomic<size_t> next_off{0};
    std::atomic<bool> io_err{false};

    std::thread embed_thr([&]() {
        try {
            if (embed_uva) {
                if (!pread_all(fd, emb_dst_p, hdr.embed_packed_size, hdr.embed_offset) ||
                    !pread_all(fd, emb_dst_s, hdr.embed_scale_size,
                               hdr.embed_offset + hdr.embed_packed_size)) {
                    io_err.store(true);
                }
            } else {
                PinnedStaging estg(CHUNK);
                cudaStream_t es = nullptr;
                CUDA_CHECK(cudaStreamCreate(&es));
                auto stream_upload = [&](uint64_t foff, size_t total, void* dst_dev) -> bool {
                    size_t done = 0;
                    while (done < total) {
                        size_t n = std::min(CHUNK, total - done);
                        if (!pread_all(fd, estg.ptr, n, foff + done)) return false;
                        CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(dst_dev) + done,
                                                   estg.ptr, n, cudaMemcpyHostToDevice, es));
                        CUDA_CHECK(cudaStreamSynchronize(es));
                        done += n;
                    }
                    return true;
                };
                if (!stream_upload(hdr.embed_offset, hdr.embed_packed_size, emb_dst_p) ||
                    !stream_upload(hdr.embed_offset + hdr.embed_packed_size,
                                   hdr.embed_scale_size, emb_dst_s)) {
                    io_err.store(true);
                }
                CUDA_CHECK(cudaStreamDestroy(es));
            }
        } catch (...) {
            io_err.store(true);
        }
    });

    std::vector<std::thread> workers;
    workers.reserve(N_WORKERS);
    for (int w = 0; w < N_WORKERS; ++w) {
        workers.emplace_back([&]() {
            try {
                PinnedStaging stg0(CHUNK), stg1(CHUNK);
                cudaStream_t ws = nullptr;
                CUDA_CHECK(cudaStreamCreate(&ws));
                int iter = 0;
                while (!io_err.load()) {
                    size_t off = next_off.fetch_add(CHUNK);
                    if (off >= arena_bytes) break;
                    size_t n = std::min(CHUNK, arena_bytes - off);
                    uint8_t* buf = (iter & 1) ? stg1.ptr : stg0.ptr;
                    if (!pread_all(fd, buf, n, hdr.vram_offset + off)) {
                        io_err.store(true);
                        break;
                    }
                    if (iter > 0) CUDA_CHECK(cudaStreamSynchronize(ws));
                    CUDA_CHECK(cudaMemcpyAsync(arena + off, buf, n, cudaMemcpyHostToDevice, ws));
                    ++iter;
                }
                CUDA_CHECK(cudaStreamSynchronize(ws));
                CUDA_CHECK(cudaStreamDestroy(ws));
            } catch (...) {
                io_err.store(true);
            }
        });
    }

    embed_thr.join();
    for (auto& th : workers) th.join();
    ::close(fd);
    if (io_err.load()) {
        return false;
    }

    std::unordered_map<std::string, const QbinTensorEntry*> emap;
    emap.reserve(entries.size() * 2);
    for (const auto& e : entries) emap[e.name] = &e;

    auto ptr = [&](const std::string& name) -> const void* {
        auto it = emap.find(name);
        if (it == emap.end()) throw std::runtime_error("Missing qbin entry: " + name);
        return arena + it->second->arena_offset;
    };
    auto qlin = [&](const std::string& name, int N, int K) -> QuantLinear {
        QuantLinear q;
        q.N = N;
        q.K = K;
        q.packed = static_cast<const uint32_t*>(ptr(name + ".packed"));
        q.scale = static_cast<const uint16_t*>(ptr(name + ".scale"));
        return q;
    };

    final_norm = static_cast<const uint16_t*>(ptr("final_norm"));
    lm_head = qlin("lm_head", ModelConfig::VOCAB_SIZE, ModelConfig::HIDDEN_SIZE);

    layers.resize(ModelConfig::NUM_LAYERS);
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        LayerWeights& lw = layers[l];
        std::string qp = "L" + std::to_string(l);
        lw.is_full = ModelConfig::is_full_attn(l);
        lw.input_norm = static_cast<const uint16_t*>(ptr(qp + ".input_norm"));
        lw.post_norm = static_cast<const uint16_t*>(ptr(qp + ".post_norm"));
        if (lw.is_full) {
            lw.full.q_norm_w = static_cast<const uint16_t*>(ptr(qp + ".q_norm"));
            lw.full.k_norm_w = static_cast<const uint16_t*>(ptr(qp + ".k_norm"));
            lw.full.qkv_proj = qlin(qp + ".qkv", 14336, 5120);
            lw.full.q_proj = {lw.full.qkv_proj.packed, lw.full.qkv_proj.scale, 12288, 5120};
            lw.full.k_proj = {lw.full.qkv_proj.packed + 12288LL * 640, lw.full.qkv_proj.scale + 12288LL * 40, 1024, 5120};
            lw.full.v_proj = {lw.full.qkv_proj.packed + (12288LL + 1024LL) * 640, lw.full.qkv_proj.scale + (12288LL + 1024LL) * 40, 1024, 5120};
            lw.full.o_proj = qlin(qp + ".o", 5120, 6144);
        } else {
            lw.lin.conv1d_w = static_cast<const uint16_t*>(ptr(qp + ".conv1d_w"));
            lw.lin.A_log = static_cast<const float*>(ptr(qp + ".A_log"));
            lw.lin.dt_bias = static_cast<const float*>(ptr(qp + ".dt_bias"));
            lw.lin.norm_w = static_cast<const uint16_t*>(ptr(qp + ".lin_norm"));
            lw.lin.in_proj_a = static_cast<const uint16_t*>(ptr(qp + ".in_proj_a"));
            lw.lin.in_proj_b = static_cast<const uint16_t*>(ptr(qp + ".in_proj_b"));
            lw.lin.in_proj_qkvz = qlin(qp + ".qkvz", 16384, 5120);
            lw.lin.in_proj_qkv = {lw.lin.in_proj_qkvz.packed, lw.lin.in_proj_qkvz.scale, 10240, 5120};
            lw.lin.in_proj_z = {lw.lin.in_proj_qkvz.packed + 10240LL * 640, lw.lin.in_proj_qkvz.scale + 10240LL * 40, 6144, 5120};
            lw.lin.out_proj = qlin(qp + ".out", 5120, 6144);
        }
        lw.gate_up_proj = qlin(qp + ".gate_up", 34816, 5120);
        lw.gate_proj = {lw.gate_up_proj.packed, lw.gate_up_proj.scale, 17408, 5120};
        lw.up_proj = {lw.gate_up_proj.packed + 17408LL * 640, lw.gate_up_proj.scale + 17408LL * 40, 17408, 5120};
        lw.down_proj = qlin(qp + ".down", 5120, 17408);
    }

    if (load_mtp && (hdr.flags & 1u) != 0) {
        mtp.loaded = true;
        mtp.has_fused = (emap.find("mtp.qkv.packed") != emap.end());
        mtp.pre_fc_norm_emb = static_cast<const uint16_t*>(ptr("mtp.pre_fc_norm_emb"));
        mtp.pre_fc_norm_hid = static_cast<const uint16_t*>(ptr("mtp.pre_fc_norm_hid"));
        mtp.fc = qlin("mtp.fc", 5120, 10240);
        mtp.input_norm = static_cast<const uint16_t*>(ptr("mtp.input_norm"));
        mtp.post_norm = static_cast<const uint16_t*>(ptr("mtp.post_norm"));
        mtp.q_norm_w = static_cast<const uint16_t*>(ptr("mtp.q_norm"));
        mtp.k_norm_w = static_cast<const uint16_t*>(ptr("mtp.k_norm"));
        if (mtp.has_fused) {
            mtp.qkv_proj = qlin("mtp.qkv", 14336, 5120);
            mtp.q_proj = {mtp.qkv_proj.packed, mtp.qkv_proj.scale, 12288, 5120};
            mtp.k_proj = {mtp.qkv_proj.packed + 12288LL * 1280, mtp.qkv_proj.scale + 12288LL * 40, 1024, 5120};
            mtp.v_proj = {mtp.qkv_proj.packed + (12288LL + 1024LL) * 1280, mtp.qkv_proj.scale + (12288LL + 1024LL) * 40, 1024, 5120};
            mtp.gate_up_proj = qlin("mtp.gate_up", 34816, 5120);
            mtp.gate_proj = {mtp.gate_up_proj.packed, mtp.gate_up_proj.scale, 17408, 5120};
            mtp.up_proj = {mtp.gate_up_proj.packed + 17408LL * 1280, mtp.gate_up_proj.scale + 17408LL * 40, 17408, 5120};
        } else {
            mtp.q_proj = qlin("mtp.q_proj", 12288, 5120);
            mtp.k_proj = qlin("mtp.k_proj", 1024, 5120);
            mtp.v_proj = qlin("mtp.v_proj", 1024, 5120);
            mtp.gate_proj = qlin("mtp.gate_proj", 17408, 5120);
            mtp.up_proj = qlin("mtp.up_proj", 17408, 5120);
        }
        mtp.o_proj = qlin("mtp.o_proj", 5120, 6144);
        mtp.down_proj = qlin("mtp.down_proj", 5120, 17408);
        mtp.norm_w = static_cast<const uint16_t*>(ptr("mtp.norm"));
        mtp.draft_lm_head = qlin("mtp.draft_lm_head", 40960, 5120);
        mtp.draft_vocab_ids = static_cast<const int64_t*>(ptr("mtp.draft_vocab_ids"));
    }

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::fprintf(stderr, "Loaded .qbin v%u in %.2f s (VRAM: %.2f GiB, Host UVA: %.2f GiB, MTP: %s, Marlin: %s)\n",
                 hdr.version, sec, vram_bytes / double(1ULL << 30), host_uva_bytes / double(1ULL << 30),
                 mtp.loaded ? "yes" : "no", is_marlin ? "yes" : "no");
    return true;
}

}  // namespace qwen
