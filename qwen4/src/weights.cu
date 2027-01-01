#include "weights.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/uio.h>
#include <random>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace qwen4 {

namespace {

constexpr uint32_t QBIN4_MAGIC = 0x344E4251u;  // "QBN4"
constexpr uint32_t QBIN4_VERSION = 1u;

struct QbinHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t vocab_size;
    uint32_t ple_layer_idx;
    uint32_t ple_is_w4;
    uint32_t has_mtp;
    uint64_t ple_total_rows;
    uint32_t num_entries;
    uint32_t reserved;
};

struct QbinEntry {
    char name[96];
    uint64_t offset;
    uint64_t size;
    uint32_t is_uva;     // 1 = host pinned UVA, 0 = GPU device
    uint32_t reserved;
};

inline float bf16_to_f32_cpu(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_cpu(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    // Round to nearest even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t f32_to_f16_cpu(float f) {
    return __half_as_ushort(__float2half(f));
}

// Quantize BF16 [N, K] -> W4 packed [N, K/8] + F16 scales [N, K/128] (multi-threaded)
void quantize_bf16_to_w4(
    const uint16_t* src, int N, int K,
    std::vector<uint32_t>& out_packed,
    std::vector<uint16_t>& out_scale) {
    out_packed.resize(static_cast<size_t>(N) * (K / 8));
    out_scale.resize(static_cast<size_t>(N) * (K / 128));
    int nthreads = std::max(1, std::min(16, static_cast<int>(std::thread::hardware_concurrency())));
    auto worker = [&](int tid) {
        int r0 = (N * tid) / nthreads;
        int r1 = (N * (tid + 1)) / nthreads;
        for (int n = r0; n < r1; ++n) {
            const uint16_t* row = src + static_cast<size_t>(n) * K;
            uint32_t* dst_p = out_packed.data() + static_cast<size_t>(n) * (K / 8);
            uint16_t* dst_s = out_scale.data() + static_cast<size_t>(n) * (K / 128);
            for (int g = 0; g < K / 128; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < 128; ++i) {
                    amax = std::max(amax, std::fabs(bf16_to_f32_cpu(row[g * 128 + i])));
                }
                float sc = std::max(amax / 7.0f, 1e-6f);
                uint16_t sc_h = f32_to_f16_cpu(sc);
                dst_s[g] = sc_h;
                float inv_sc = 1.0f / __half2float(__ushort_as_half(sc_h));
                for (int w = 0; w < 16; ++w) {
                    uint32_t pw = 0;
                    for (int b = 0; b < 8; ++b) {
                        float v = bf16_to_f32_cpu(row[g * 128 + w * 8 + b]);
                        int q = std::max(-8, std::min(7, static_cast<int>(std::lround(v * inv_sc))));
                        pw |= static_cast<uint32_t>(q + 8) << (b * 4);
                    }
                    dst_p[g * 16 + w] = pw;
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
}

// Quantize BF16 [N, K] -> W8 packed [N, K/4] + scale [N, K/128] (F16 or BF16)
void quantize_bf16_to_w8(
    const uint16_t* src, int N, int K, bool bf16_scales,
    std::vector<uint32_t>& out_packed,
    std::vector<uint16_t>& out_scale) {
    out_packed.resize(static_cast<size_t>(N) * (K / 4));
    out_scale.resize(static_cast<size_t>(N) * (K / 128));
    int nthreads = std::max(1, std::min(16, static_cast<int>(std::thread::hardware_concurrency())));
    auto worker = [&](int tid) {
        int r0 = (N * tid) / nthreads;
        int r1 = (N * (tid + 1)) / nthreads;
        for (int n = r0; n < r1; ++n) {
            const uint16_t* row = src + static_cast<size_t>(n) * K;
            uint32_t* dst_p = out_packed.data() + static_cast<size_t>(n) * (K / 4);
            uint16_t* dst_s = out_scale.data() + static_cast<size_t>(n) * (K / 128);
            for (int g = 0; g < K / 128; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < 128; ++i) {
                    amax = std::max(amax, std::fabs(bf16_to_f32_cpu(row[g * 128 + i])));
                }
                float sc = std::max(amax / 127.0f, 1e-7f);
                uint16_t sc_bits = bf16_scales ? f32_to_bf16_cpu(sc) : f32_to_f16_cpu(sc);
                dst_s[g] = sc_bits;
                float sc_f = bf16_scales ? bf16_to_f32_cpu(sc_bits) : __half2float(__ushort_as_half(sc_bits));
                float inv_sc = 1.0f / sc_f;
                for (int w = 0; w < 32; ++w) {
                    uint32_t pw = 0;
                    for (int b = 0; b < 4; ++b) {
                        float v = bf16_to_f32_cpu(row[g * 128 + w * 4 + b]);
                        int q = std::max(-127, std::min(127, static_cast<int>(std::lround(v * inv_sc))));
                        pw |= static_cast<uint32_t>(q + 128) << (b * 8);
                    }
                    dst_p[g * 32 + w] = pw;
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
}

bool write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(buf);
    while (n > 0) {
        ssize_t w = ::write(fd, p, n);
        if (w <= 0) return false;
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

bool pread_all(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = reinterpret_cast<uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
        if (r <= 0) return false;
        p += r;
        off += static_cast<uint64_t>(r);
        n -= static_cast<size_t>(r);
    }
    return true;
}

constexpr size_t PAGE = 4096;

// Reads what the page cache holds from there and the rest around it, so that loading a pack
// neither wastes cached pages nor evicts those of other models. This is a plain read without a
// direct descriptor or if dst and off have different offsets within a page.
bool read_span(int fd, int direct, uint8_t* dst, size_t n, uint64_t off) {
    if (direct < 0 || ((reinterpret_cast<uintptr_t>(dst) ^ off) & (PAGE - 1))) return pread_all(fd, dst, n, off);
    while (n > 0) {
        iovec v{dst, n};
        const ssize_t got = preadv2(fd, &v, 1, static_cast<off_t>(off), RWF_NOWAIT);
        if (got <= 0) break;
        dst += got; off += size_t(got); n -= size_t(got);
    }
    const uint64_t end = off + n;
    const uint64_t lo = std::min<uint64_t>(end, (off + PAGE - 1) & ~uint64_t(PAGE - 1));
    const uint64_t hi = std::max<uint64_t>(lo, end & ~uint64_t(PAGE - 1));
    if (!pread_all(direct, dst + (lo - off), hi - lo, lo)) return pread_all(fd, dst, n, off);
    return pread_all(fd, dst, lo - off, off) && pread_all(fd, dst + (hi - off), end - hi, hi);
}

}  // namespace

// The host-resident table of a pack in a memory-backed file that outlives the process. The first
// page says which file it was read from. It is written last, so an interrupted load leaves none.
struct HostTable {
    struct Id {
        char magic[8] = {'Q', '4', 'T', 'A', 'B', 'L', 'E', '1'};
        uint64_t dev = 0, ino = 0, size = 0, mtime_s = 0, mtime_ns = 0, bytes = 0;
    };
    std::string path;
    int fd = -1;
    bool used = false;  // the current load maps it
    bool ready = false; // and its contents are complete
    Id id;

    explicit HostTable(std::string p) : path(std::move(p)) {
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        // The lock lasts as long as the mapping needs it: the descriptor stays open on success.
        if (fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd);
            fd = -1;
        }
        if (fd < 0) fprintf(stderr, "Host table %s is not available\n", path.c_str());
    }

    void* map(int pack, size_t bytes) {
        struct stat st {}, own {};
        struct statvfs fs {};
        if (fd < 0 || fstat(pack, &st) != 0 || fstat(fd, &own) != 0) return nullptr;
        id.dev = st.st_dev; id.ino = st.st_ino; id.size = uint64_t(st.st_size);
        id.mtime_s = uint64_t(st.st_mtim.tv_sec); id.mtime_ns = uint64_t(st.st_mtim.tv_nsec);
        id.bytes = bytes;
        Id have;
        ready = size_t(own.st_size) == PAGE + bytes && pread_all(fd, &have, sizeof(have), 0) &&
                memcmp(&have, &id, sizeof(id)) == 0;
        if (!ready) {
            // Give back the old table first. Too little space would only show as a SIGBUS later.
            if (ftruncate(fd, 0) != 0 || fstatvfs(fd, &fs) != 0 || uint64_t(fs.f_bavail) * fs.f_frsize < PAGE + bytes ||
                ftruncate(fd, off_t(PAGE + bytes)) != 0) {
                fprintf(stderr, "Host table %s has no room for %zu bytes\n", path.c_str(), bytes);
                discard();
                return nullptr;
            }
        }
        void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, PAGE);
        used = m != MAP_FAILED;
        // Reserve the huge-page hint for persistent tables. On temporary mappings
        // synchronous compaction can stall the readers on every model switch.
        if (used) madvise(m, bytes, MADV_HUGEPAGE);
        return used ? m : nullptr;
    }

    bool commit() { return pwrite(fd, &id, sizeof(id), 0) == ssize_t(sizeof(id)); }

    void discard() {
        if (fd < 0) return;
        ::unlink(path.c_str());
        if (ftruncate(fd, 0) != 0) perror("ftruncate");
        ::close(fd);
        fd = -1;
    }
};

ModelWeights::~ModelWeights() { free_all(); }

void ModelWeights::free_all() {
    for (void* p : device_allocs_) cudaFree(p);
    for (void* p : host_pinned_allocs_) cudaFreeHost(p);
    for (void* p : host_registered_) cudaHostUnregister(p);
    for (auto& m : host_mmap_allocs_) munmap(m.first, m.second);
    host_registered_.clear();
    device_allocs_.clear();
    host_pinned_allocs_.clear();
    host_mmap_allocs_.clear();
    layers.clear();
    vram_bytes = 0;
    host_uva_bytes = 0;
}

void* ModelWeights::alloc_device(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        fprintf(stderr, "cudaMalloc(%zu) failed\n", bytes);
        return nullptr;
    }
    device_allocs_.push_back(p);
    vram_bytes += bytes;
    return p;
}

void* ModelWeights::alloc_uva_pinned(size_t bytes, void** out_dev_ptr) {
    void* h = nullptr;
    if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped) != cudaSuccess) {
        fprintf(stderr, "cudaHostAlloc(%zu) failed\n", bytes);
        return nullptr;
    }
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        cudaFreeHost(h);
        return nullptr;
    }
    host_pinned_allocs_.push_back(h);
    host_uva_bytes += bytes;
    if (out_dev_ptr) *out_dev_ptr = d;
    return h;
}

void* ModelWeights::upload_device(const void* src, size_t bytes) {
    void* d = alloc_device(bytes);
    if (!d) return nullptr;
    cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice);
    return d;
}

void* ModelWeights::upload_uva_pinned(const void* src, size_t bytes) {
    void* d = nullptr;
    void* h = alloc_uva_pinned(bytes, &d);
    if (!h) return nullptr;
    memcpy(h, src, bytes);
    return d;
}

bool ModelWeights::pack_to_qbin(
    const std::string& model_dir,
    const std::string& out_qbin_path,
    bool ple_w4) {
    SafetensorsLoader loader;
    if (!loader.open_model_dir(model_dir, /*skip_visual=*/true)) {
        fprintf(stderr, "Failed to open safetensors dir: %s\n", model_dir.c_str());
        return false;
    }

    int fd = ::open(out_qbin_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        fprintf(stderr, "Failed to open output qbin: %s\n", out_qbin_path.c_str());
        return false;
    }

    // Reserve 256 KiB at start for header + entry table
    constexpr uint64_t TABLE_RESERVE = 256 * 1024;
    std::vector<uint8_t> zeros(TABLE_RESERVE, 0);
    if (!write_all(fd, zeros.data(), zeros.size())) { ::close(fd); return false; }

    uint64_t cur_off = TABLE_RESERVE;
    std::vector<QbinEntry> entries;

    auto begin_blob = [&](const std::string& name, bool is_uva) -> bool {
        // 64-byte align
        uint64_t pad = (64 - (cur_off & 63)) & 63;
        if (pad) {
            uint8_t z[64] = {0};
            if (!write_all(fd, z, pad)) return false;
            cur_off += pad;
        }
        QbinEntry e{};
        snprintf(e.name, sizeof(e.name), "%s", name.c_str());
        e.offset = cur_off;
        e.is_uva = is_uva ? 1u : 0u;
        entries.push_back(e);
        return true;
    };
    auto append_blob = [&](const void* data, size_t bytes) -> bool {
        if (!write_all(fd, data, bytes)) return false;
        entries.back().size += bytes;
        cur_off += bytes;
        return true;
    };

    auto emit_blob = [&](const std::string& name, const void* data, size_t bytes, bool is_uva) -> bool {
        return begin_blob(name, is_uva) && append_blob(data, bytes);
    };

    auto emit_raw = [&](const std::string& qname, const std::string& st_name, bool is_uva = false) -> bool {
        auto v = loader.read_tensor_vec(st_name);
        return emit_blob(qname, v.data(), v.size(), is_uva);
    };

    auto emit_f32 = [&](const std::string& qname, const std::string& st_name) -> bool {
        const TensorMeta& m = loader.require(st_name);
        auto raw = loader.read_tensor_vec(st_name);
        if (m.dtype == DType::F32) {
            return emit_blob(qname, raw.data(), raw.size(), false);
        }
        if (m.dtype == DType::BF16) {
            size_t n = raw.size() / 2;
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
            std::vector<float> f32(n);
            for (size_t i = 0; i < n; ++i) f32[i] = bf16_to_f32_cpu(src[i]);
            return emit_blob(qname, f32.data(), f32.size() * sizeof(float), false);
        }
        fprintf(stderr, "Unsupported dtype %d for emit_f32(%s)\n", static_cast<int>(m.dtype), st_name.c_str());
        return false;
    };

    auto emit_w4 = [&](const std::string& qname, const std::string& st_name, int N, int K) -> bool {
        auto raw = loader.read_tensor_vec(st_name);
        std::vector<uint32_t> p;
        std::vector<uint16_t> s;
        quantize_bf16_to_w4(reinterpret_cast<const uint16_t*>(raw.data()), N, K, p, s);
        return emit_blob(qname + ".p", p.data(), p.size() * 4, false) &&
               emit_blob(qname + ".s", s.data(), s.size() * 2, false);
    };

    auto emit_w8 = [&](const std::string& qname, const std::string& st_name, int N, int K,
                       bool bf16_scales, bool is_uva) -> bool {
        auto raw = loader.read_tensor_vec(st_name);
        std::vector<uint32_t> p;
        std::vector<uint16_t> s;
        quantize_bf16_to_w8(reinterpret_cast<const uint16_t*>(raw.data()), N, K, bf16_scales, p, s);
        return emit_blob(qname + ".p", p.data(), p.size() * 4, is_uva) &&
               emit_blob(qname + ".s", s.data(), s.size() * 2, is_uva);
    };

    auto emit_hc = [&](const std::string& qp, const std::string& sp, bool has_inject) -> bool {
        if (!emit_raw(qp + ".norm", sp + ".hc_norm.weight")) return false;
        if (!emit_w8(qp + ".down", sp + ".input_mix_weight_down.weight",
                     ModelConfig::HC_LOWRANK, ModelConfig::HC_HIDDEN_SIZE, false, false)) return false;
        if (!emit_w8(qp + ".up", sp + ".input_mix_weight_up.weight",
                     ModelConfig::HC_HIDDEN_SIZE, ModelConfig::HC_LOWRANK, false, false)) return false;
        if (has_inject) {
            if (!emit_raw(qp + ".inj", sp + ".block_inject_weight.weight")) return false;
        }
        return true;
    };

    printf("Packing Qwen4-35B-A3B -> %s (PLE=%s)...\n", out_qbin_path.c_str(), ple_w4 ? "W4" : "W8");

    // 1. embed_tokens (W8 host UVA, BF16 scales) & lm_head (W8 GPU, F16 scales) & final hc_mixer
    if (!emit_w8("embed", "model.language_model.embed_tokens.weight",
                 ModelConfig::VOCAB_SIZE, ModelConfig::HIDDEN_SIZE, true, true)) return false;
    if (!emit_w8("lm_head", "lm_head.weight",
                 ModelConfig::VOCAB_SIZE, ModelConfig::HIDDEN_SIZE, false, false)) return false;
    if (!emit_hc("hc_mixer", "model.language_model.hyper_connection_mixer", false)) return false;

    uint64_t ple_total_rows = 0;

    // 2. Layers 0..39
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        std::string sp = "model.language_model.layers." + std::to_string(l);
        std::string qp = "L" + std::to_string(l);
        printf("  Layer %2d/%d (%s)...\n", l + 1, ModelConfig::NUM_LAYERS,
               ModelConfig::is_full_attn(l) ? "QSA" : "GDN");

        if (!emit_hc(qp + ".ahc", sp + ".attn_hyper_connection", true)) return false;
        if (!emit_hc(qp + ".mhc", sp + ".mlp_hyper_connection", true)) return false;

        if (l == ModelConfig::PLE_LAYER_IDX) {
            std::string psp = sp + ".ple";
            if (!emit_raw("ple.mult", psp + ".ple_embedding.layer_multipliers")) return false;
            if (loader.find(psp + ".ple_embedding.ngram_heads_vocab_sizes") != nullptr) {
                if (!emit_raw("ple.vs", psp + ".ple_embedding.ngram_heads_vocab_sizes")) return false;
                if (!emit_raw("ple.off", psp + ".ple_embedding.ngram_heads_offsets")) return false;
            } else {
                // Compute exact deterministic prime sizes >= ngram_vocab_size_base (10,000,000)
                // matching Qwen4MoeTextPLEEmbedding in modeling_qwen4_moe.py.
                auto is_prime = [](int64_t n) {
                    if (n < 2) return false;
                    if (n % 2 == 0) return n == 2;
                    for (int64_t d = 3; d * d <= n; d += 2) {
                        if (n % d == 0) return false;
                    }
                    return true;
                };
                std::vector<int64_t> vs(ModelConfig::NGRAM_HEADS);
                std::vector<int64_t> off(ModelConfig::NGRAM_HEADS);
                int64_t cand = 10000000;
                int64_t acc = 0;
                for (int h = 0; h < ModelConfig::NGRAM_HEADS; ++h) {
                    while (!is_prime(cand)) ++cand;
                    vs[h] = cand++;
                    off[h] = acc;
                    acc += vs[h];
                }
                if (!emit_blob("ple.vs", vs.data(), vs.size() * sizeof(int64_t), false)) return false;
                if (!emit_blob("ple.off", off.data(), off.size() * sizeof(int64_t), false)) return false;
            }
            if (!emit_w8("ple.kp", psp + ".key_proj.weight", ModelConfig::HC_HIDDEN_SIZE, ModelConfig::PLE_EMBED_DIM, false, false)) return false;
            if (!emit_w8("ple.vp", psp + ".value_proj.weight", ModelConfig::HIDDEN_SIZE, ModelConfig::PLE_EMBED_DIM, false, false)) return false;
            if (!emit_raw("ple.nk", psp + ".norm_key.weight")) return false;
            if (!emit_raw("ple.nq", psp + ".norm_query.weight")) return false;
            if (!emit_raw("ple.nc", psp + ".norm_conv.weight")) return false;
            if (!emit_raw("ple.cw", psp + ".conv1d.weight")) return false;

            // The packed table is up to 19 GiB. Append shards without padding
            // and retain only the scales until the second contiguous entry.
            if (!begin_blob("ple.tbl.p", true)) return false;
            std::vector<uint16_t> ple_s_all;
            ple_s_all.reserve(160003584ULL);
            for (int sh = 0; sh < 128; ++sh) {
                if ((sh % 16) == 0) { printf("    PLE shard %d/128...\n", sh); fflush(stdout); }
                std::string sname = psp + ".ple_embedding.ngram_embedding.shard_" + std::to_string(sh) + ".weight";
                const TensorMeta& m = loader.require(sname);
                int rows = static_cast<int>(m.shape[0]);
                int dim = static_cast<int>(m.shape[1]);
                auto raw = loader.read_tensor_vec(sname);
                std::vector<uint32_t> sp_v;
                std::vector<uint16_t> ss_v;
                if (ple_w4) quantize_bf16_to_w4(reinterpret_cast<const uint16_t*>(raw.data()), rows, dim, sp_v, ss_v);
                else quantize_bf16_to_w8(reinterpret_cast<const uint16_t*>(raw.data()), rows, dim, false, sp_v, ss_v);
                if (!append_blob(sp_v.data(), sp_v.size() * sizeof(uint32_t))) return false;
                ple_s_all.insert(ple_s_all.end(), ss_v.begin(), ss_v.end());
                ple_total_rows += static_cast<uint64_t>(rows);
            }
            if (!emit_blob("ple.tbl.s", ple_s_all.data(), ple_s_all.size() * 2, true)) return false;
        }

        if (!ModelConfig::is_full_attn(l)) {
            std::string lp = sp + ".linear_attn";
            if (!emit_raw(qp + ".cw", lp + ".conv1d.weight")) return false;
            if (!emit_f32(qp + ".alog", lp + ".A_log")) return false;
            if (!emit_f32(qp + ".dt", lp + ".dt_bias")) return false;
            if (!emit_raw(qp + ".gn", lp + ".norm.weight")) return false;
            if (!emit_raw(qp + ".ia", lp + ".in_proj_a.weight")) return false;
            if (!emit_raw(qp + ".ib", lp + ".in_proj_b.weight")) return false;
            if (!emit_w4(qp + ".iqkv", lp + ".in_proj_qkv.weight", ModelConfig::LIN_QKV_DIM, ModelConfig::HIDDEN_SIZE)) return false;
            if (!emit_w4(qp + ".iz", lp + ".in_proj_z.weight", ModelConfig::LIN_VAL_DIM, ModelConfig::HIDDEN_SIZE)) return false;
            if (!emit_w4(qp + ".op", lp + ".out_proj.weight", ModelConfig::HIDDEN_SIZE, ModelConfig::LIN_VAL_DIM)) return false;
        } else {
            std::string ap = sp + ".self_attn";
            if (!emit_raw(qp + ".qn", ap + ".q_norm.weight")) return false;
            if (!emit_raw(qp + ".kn", ap + ".k_norm.weight")) return false;
            if (!emit_w4(qp + ".qp", ap + ".q_proj.weight", ModelConfig::ATTN_Q_GATE_DIM, ModelConfig::HIDDEN_SIZE)) return false;
            if (!emit_w4(qp + ".kp", ap + ".k_proj.weight", ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE)) return false;
            if (!emit_w4(qp + ".vp", ap + ".v_proj.weight", ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE)) return false;
            if (!emit_w4(qp + ".op", ap + ".o_proj.weight", ModelConfig::HIDDEN_SIZE, ModelConfig::ATTN_Q_DIM)) return false;
            if (!emit_w8(qp + ".iqk", ap + ".indexer.index_qk_proj.weight", ModelConfig::IDX_QK_DIM, ModelConfig::HIDDEN_SIZE, false, false)) return false;
            if (!emit_raw(qp + ".iqn", ap + ".indexer.q_layernorm.weight")) return false;
            if (!emit_raw(qp + ".ikn", ap + ".indexer.k_layernorm.weight")) return false;
        }

        // MoE
        std::string mp = sp + ".mlp";
        if (!emit_raw(qp + ".mg", mp + ".gate.weight")) return false;
        if (!emit_w4(qp + ".mgu", mp + ".experts.gate_up_proj",
                     ModelConfig::NUM_EXPERTS * 2 * ModelConfig::MOE_INTERM_SIZE, ModelConfig::HIDDEN_SIZE)) return false;
        if (!emit_w4(qp + ".mdn", mp + ".experts.down_proj",
                     ModelConfig::NUM_EXPERTS * ModelConfig::HIDDEN_SIZE, ModelConfig::MOE_INTERM_SIZE)) return false;
        if (!emit_w4(qp + ".sg", mp + ".shared_expert.gate_proj.weight", ModelConfig::SHARED_INTERM_SIZE, ModelConfig::HIDDEN_SIZE)) return false;
        if (!emit_w4(qp + ".su", mp + ".shared_expert.up_proj.weight", ModelConfig::SHARED_INTERM_SIZE, ModelConfig::HIDDEN_SIZE)) return false;
        if (!emit_w4(qp + ".sd", mp + ".shared_expert.down_proj.weight", ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE)) return false;
        if (!emit_raw(qp + ".seg", mp + ".shared_expert_gate.weight")) return false;
    }

    // 3. Optional 1-layer MTP
    bool has_mtp = loader.find("mtp.fc_embedding.weight") != nullptr;
    if (has_mtp) {
        printf("  Packing MTP layer...\n");
        if (!emit_raw("mtp.pne", "mtp.pre_fc_norm_embedding.weight")) return false;
        if (!emit_raw("mtp.pnh", "mtp.pre_fc_norm_hidden.weight")) return false;
        if (!emit_raw("mtp.fce", "mtp.fc_embedding.weight")) return false;
        if (!emit_raw("mtp.fch", "mtp.fc_hidden.weight")) return false;
        if (!emit_hc("mtp.hc_mixer", "mtp.hyper_connection_mixer", false)) return false;
        std::string sp = "mtp.layers.0";
        if (!emit_hc("mtp.ahc", sp + ".attn_hyper_connection", true)) return false;
        if (!emit_hc("mtp.mhc", sp + ".mlp_hyper_connection", true)) return false;
        std::string ap = sp + ".self_attn";
        if (!emit_raw("mtp.qn", ap + ".q_norm.weight")) return false;
        if (!emit_raw("mtp.kn", ap + ".k_norm.weight")) return false;
        if (!emit_w4("mtp.qp", ap + ".q_proj.weight", ModelConfig::ATTN_Q_GATE_DIM, ModelConfig::HIDDEN_SIZE)) return false;
        if (!emit_w4("mtp.kp", ap + ".k_proj.weight", ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE)) return false;
        if (!emit_w4("mtp.vp", ap + ".v_proj.weight", ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE)) return false;
        if (!emit_w4("mtp.op", ap + ".o_proj.weight", ModelConfig::HIDDEN_SIZE, ModelConfig::ATTN_Q_DIM)) return false;
        if (!emit_w8("mtp.iqk", ap + ".indexer.index_qk_proj.weight", ModelConfig::IDX_QK_DIM, ModelConfig::HIDDEN_SIZE, false, false)) return false;
        if (!emit_raw("mtp.iqn", ap + ".indexer.q_layernorm.weight")) return false;
        if (!emit_raw("mtp.ikn", ap + ".indexer.k_layernorm.weight")) return false;
        std::string mp = sp + ".mlp";
        if (!emit_raw("mtp.mg", mp + ".gate.weight")) return false;
        if (!emit_w4("mtp.mgu", mp + ".experts.gate_up_proj",
                     ModelConfig::NUM_EXPERTS * 2 * ModelConfig::MOE_INTERM_SIZE, ModelConfig::HIDDEN_SIZE)) return false;
        if (!emit_w4("mtp.mdn", mp + ".experts.down_proj",
                     ModelConfig::NUM_EXPERTS * ModelConfig::HIDDEN_SIZE, ModelConfig::MOE_INTERM_SIZE)) return false;
        if (!emit_w4("mtp.sg", mp + ".shared_expert.gate_proj.weight", ModelConfig::SHARED_INTERM_SIZE, ModelConfig::HIDDEN_SIZE)) return false;
        if (!emit_w4("mtp.su", mp + ".shared_expert.up_proj.weight", ModelConfig::SHARED_INTERM_SIZE, ModelConfig::HIDDEN_SIZE)) return false;
        if (!emit_w4("mtp.sd", mp + ".shared_expert.down_proj.weight", ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE)) return false;
        if (!emit_raw("mtp.seg", mp + ".shared_expert_gate.weight")) return false;
    }

    QbinHeader hdr{};
    hdr.magic = QBIN4_MAGIC;
    hdr.version = QBIN4_VERSION;
    hdr.num_layers = ModelConfig::NUM_LAYERS;
    hdr.num_experts = ModelConfig::NUM_EXPERTS;
    hdr.vocab_size = ModelConfig::VOCAB_SIZE;
    hdr.ple_layer_idx = ModelConfig::PLE_LAYER_IDX;
    hdr.ple_is_w4 = ple_w4 ? 1u : 0u;
    hdr.has_mtp = has_mtp ? 1u : 0u;
    hdr.ple_total_rows = ple_total_rows;
    hdr.num_entries = static_cast<uint32_t>(entries.size());

    size_t table_bytes = sizeof(hdr) + entries.size() * sizeof(QbinEntry);
    if (table_bytes > TABLE_RESERVE) {
        fprintf(stderr, "Qbin entry table overflow: %zu > %llu\n", table_bytes, (unsigned long long)TABLE_RESERVE);
        ::close(fd);
        return false;
    }
    ::lseek(fd, 0, SEEK_SET);
    if (!write_all(fd, &hdr, sizeof(hdr)) || !write_all(fd, entries.data(), entries.size() * sizeof(QbinEntry))) {
        ::close(fd);
        return false;
    }
    ::close(fd);
    printf("Packed %u entries (%.2f GiB) to %s\n", hdr.num_entries,
           static_cast<double>(cur_off) / (1024.0 * 1024.0 * 1024.0), out_qbin_path.c_str());
    return true;
}

// Keep only the active format in VRAM. The Swift file stores each projection
// as a count, offset-binary bytes and group-128 FP16 scales. Map these spans
// into the normal QBN4 device plan so the same pinned buffers handle both.
static bool plan_swift_dense(int fd, std::unordered_map<std::string, QbinEntry>& spans) {
    using C = ModelConfig;
    char magic[8];
    if (!pread_all(fd, magic, sizeof(magic), 0) || memcmp(magic, "SWIFTW8\x01", 8)) return false;
    uint64_t offset = sizeof(magic);
    auto span = [&](const std::string& name, uint64_t bytes) {
        auto& e = spans[name];
        std::snprintf(e.name, sizeof(e.name), "%s", name.c_str());
        e.offset = offset;
        e.size = bytes;
        offset += bytes;
    };
    for (int i = 0; i < C::NUM_LAYERS; ++i) {
        auto prefix = "L" + std::to_string(i) + ".";
        auto projection = [&](const char* suffix, int n, int k) {
            uint32_t count;
            if (!pread_all(fd, &count, sizeof(count), offset) || count != uint32_t(n * k)) return false;
            offset += sizeof(count);
            span(prefix + suffix + ".p", count);
            span(prefix + suffix + ".s", count / C::GROUP_SIZE * sizeof(uint16_t));
            return true;
        };
        if (C::is_full_attn(i)) {
            if (!projection("qp", C::ATTN_Q_GATE_DIM, C::HIDDEN_SIZE) ||
                !projection("kp", C::ATTN_KV_DIM, C::HIDDEN_SIZE) ||
                !projection("vp", C::ATTN_KV_DIM, C::HIDDEN_SIZE) ||
                !projection("op", C::HIDDEN_SIZE, C::ATTN_Q_DIM)) return false;
        } else {
            if (!projection("iqkv", C::LIN_QKV_DIM, C::HIDDEN_SIZE) ||
                !projection("iz", C::LIN_VAL_DIM, C::HIDDEN_SIZE) ||
                !projection("op", C::HIDDEN_SIZE, C::LIN_VAL_DIM)) return false;
        }
        if (!projection("sg", 2 * C::SHARED_INTERM_SIZE, C::HIDDEN_SIZE) ||
            !projection("sd", C::HIDDEN_SIZE, C::SHARED_INTERM_SIZE)) return false;
        // Gate and up are contiguous in sg, so discard the original up entry.
        span(prefix + "su.p", 0);
        span(prefix + "su.s", 0);
    }
    return ::lseek(fd, 0, SEEK_END) == static_cast<off_t>(offset);
}

bool ModelWeights::load_swift_peer(const ModelWeights& base, const std::string& path) {
    if (this == &base || base.mtp.loaded || base.layers.size() != ModelConfig::NUM_LAYERS) return false;
    std::unique_ptr<FILE, decltype(&fclose)> file(std::fopen(path.c_str(), "rb"), fclose);
    std::unordered_map<std::string, QbinEntry> spans;
    if (!file || !plan_swift_dense(fileno(file.get()), spans)) return false;

    // Copy descriptors only. Do not copy the allocation or host registration lists.
    free_all();
    num_layers = base.num_layers;
    num_experts = base.num_experts;
    vocab_size = base.vocab_size;
    ple_layer_idx = base.ple_layer_idx;
    layers = base.layers;
    embed_tokens = base.embed_tokens;
    hc_mixer = base.hc_mixer;
    lm_head = base.lm_head;
    mtp = {};

    // Compare against the actual resident bytes. An overlay name alone cannot
    // establish which projections (including scales) need to be replaced.
    std::vector<uint8_t> resident, candidate;
    int changed = 0;
    for (int i = 0; i < num_layers; ++i) {
        auto& layer = layers[i];
        if (!layer.attention_w8 || !layer.shared_w8) return false;
        auto overlay = [&](const char* key, QuantLinear& q) {
            const std::string name = "L" + std::to_string(i) + "." + key;
            const auto& p = spans.at(name + ".p");
            const auto& s = spans.at(name + ".s");
            const size_t bytes = p.size + s.size;
            resident.resize(bytes);
            candidate.resize(bytes);
            if (size_t(q.N) * q.K != p.size || s.offset != p.offset + p.size ||
                !pread_all(fileno(file.get()), candidate.data(), bytes, p.offset) ||
                cudaMemcpy(resident.data(), q.packed, p.size, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(resident.data() + p.size, q.scale, s.size, cudaMemcpyDeviceToHost) != cudaSuccess)
                return false;
            if (candidate == resident) return true;
            auto* data = static_cast<uint8_t*>(alloc_device(bytes));
            if (!data || cudaMemcpy(data, candidate.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return false;
            q.packed = reinterpret_cast<const uint32_t*>(data);
            q.scale = reinterpret_cast<const uint16_t*>(data + p.size);
            ++changed;
            return true;
        };
        if (layer.is_full) {
            if (!overlay("qp", layer.full.q_proj) || !overlay("kp", layer.full.k_proj) ||
                !overlay("vp", layer.full.v_proj) || !overlay("op", layer.full.o_proj)) return false;
        } else {
            if (!overlay("iqkv", layer.lin.in_proj_qkv) || !overlay("iz", layer.lin.in_proj_z) ||
                !overlay("op", layer.lin.out_proj)) return false;
        }
        if (!overlay("sg", layer.moe.shared_gate_proj) || !overlay("sd", layer.moe.shared_down_proj))
            return false;
    }
    fprintf(stderr, "Swift peer: %d differing W8 projections, %zu additional device bytes\n",
            changed, vram_bytes);
    return changed > 0;
}

bool ModelWeights::load_from_qbin(const std::string& qbin_path, bool load_mtp,
                                  const std::string& swift_dense_path, const std::string& table_path) {
    if (table_path.empty()) return load_qbin(qbin_path, load_mtp, swift_dense_path, nullptr);
    HostTable table(table_path);
    if (load_qbin(qbin_path, load_mtp, swift_dense_path, &table)) return true;
    if (!table.used) return false;
    fprintf(stderr, "Retrying without the host table %s\n", table_path.c_str());
    table.discard();
    return load_qbin(qbin_path, load_mtp, swift_dense_path, nullptr);
}

bool ModelWeights::load_qbin(const std::string& qbin_path, bool load_mtp,
                             const std::string& swift_dense_path, HostTable* table) {
    free_all();
    auto t_start = std::chrono::steady_clock::now();
    int fd = ::open(qbin_path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "Failed to open qbin: %s\n", qbin_path.c_str());
        return false;
    }
    QbinHeader hdr{};
    if (!pread_all(fd, &hdr, sizeof(hdr), 0) || hdr.magic != QBIN4_MAGIC || hdr.version != QBIN4_VERSION) {
        fprintf(stderr, "Invalid QBN4 header in %s\n", qbin_path.c_str());
        ::close(fd);
        return false;
    }
    std::vector<QbinEntry> entries(hdr.num_entries);
    if (!pread_all(fd, entries.data(), entries.size() * sizeof(QbinEntry), sizeof(hdr))) {
        ::close(fd);
        return false;
    }

    std::unique_ptr<FILE, decltype(&std::fclose)> dense(nullptr, &std::fclose);
    std::unordered_map<std::string, QbinEntry> replacements;
    if (!swift_dense_path.empty()) {
        dense.reset(std::fopen(swift_dense_path.c_str(), "rb"));
        if (!dense || hdr.num_layers != ModelConfig::NUM_LAYERS ||
            !plan_swift_dense(fileno(dense.get()), replacements)) {
            fprintf(stderr, "Invalid or incompatible Swift W8 overlay: %s\n", swift_dense_path.c_str());
            ::close(fd);
            return false;
        }
    }
    auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
    struct PlannedEntry {
        int source;
        QbinEntry e;
        size_t pool_off = 0;
    };
    // Entries keep the offset within a page that they have in the file, see read_span(). Kernels
    // need 64-byte alignment, which the overlay does not have in the file.
    auto place = [](size_t pos, uint64_t off) { return off % 64 ? pos : pos + ((off - pos) & (PAGE - 1)); };
    std::vector<PlannedEntry> gpu_plan, uva_plan;
    size_t gpu_total = 0, uva_total = 0;
    for (const auto& e : entries) {
        bool is_mtp_entry = (std::strncmp(e.name, "mtp.", 4) == 0);
        if (is_mtp_entry && !(load_mtp && hdr.has_mtp)) continue;
        if (e.is_uva) {
            uva_total = place(uva_total, e.offset);
            uva_plan.push_back({fd, e, uva_total});
            uva_total = align64(uva_total + e.size);
        } else {
            if (dense) {
                auto it = replacements.find(e.name);
                if (it != replacements.end()) {
                    const auto& replacement = it->second;
                    if (replacement.size) {
                        gpu_total = place(gpu_total, replacement.offset);
                        gpu_plan.push_back({fileno(dense.get()), replacement, gpu_total});
                        gpu_total = align64(gpu_total + replacement.size);
                    }
                    replacements.erase(it);
                    continue;
                }
            }
            gpu_total = place(gpu_total, e.offset);
            gpu_plan.push_back({fd, e, gpu_total});
            gpu_total = align64(gpu_total + e.size);
        }
    }

    if (!replacements.empty()) {
        fprintf(stderr, "Swift base pack lacks projection %s\n", replacements.begin()->first.c_str());
        ::close(fd);
        return false;
    }

    uint8_t* gpu_pool = gpu_total ? reinterpret_cast<uint8_t*>(alloc_device(gpu_total)) : nullptr;
    if (gpu_total && !gpu_pool) {
        ::close(fd);
        free_all();
        return false;
    }

    // Readers populate the mapping before registering each completed segment with CUDA.
    uint8_t* uva_host = nullptr;
    uint8_t* uva_dev = nullptr;
    size_t uva_mmap_len = 0;
    bool uva_is_mmap = false;
    if (uva_total > 0) {
        uva_mmap_len = (uva_total + 4095ULL) & ~4095ULL;
        void* m = table ? table->map(fd, uva_mmap_len) : nullptr;
        if (!m) m = mmap(nullptr, uva_mmap_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m != MAP_FAILED) {
            uva_host = reinterpret_cast<uint8_t*>(m);
            uva_is_mmap = true;
        } else {
            void* dev_p = nullptr;
            uva_host = reinterpret_cast<uint8_t*>(alloc_uva_pinned(uva_total, &dev_p));
            uva_dev = reinterpret_cast<uint8_t*>(dev_p);
            if (!uva_host || !uva_dev) {
                ::close(fd);
                free_all();
                return false;
            }
        }
    }

    const bool table_ready = table && table->used && table->ready;
    const bool table_filled = table && table->used && !table->ready;
    const int direct = ::open(qbin_path.c_str(), O_RDONLY | O_DIRECT);
    const int dense_direct = dense ? ::open(swift_dense_path.c_str(), O_RDONLY | O_DIRECT) : -1;

    std::atomic<bool> io_ok{true};
    struct UvaChunk { uint64_t file_off; uint8_t* dst; size_t len; };
    std::vector<UvaChunk> uva_chunks;
    if (!uva_plan.empty() && !table_ready) {
        constexpr size_t CHUNK = 16ULL * 1024 * 1024;
        for (const auto& p : uva_plan) {
            for (size_t off = 0; off < p.e.size;) {
                // End on a page of the file, so that only the ends of an entry are partial pages.
                const size_t end = std::min<size_t>(p.e.size, ((p.e.offset + off + CHUNK) & ~(PAGE - 1)) - p.e.offset);
                uva_chunks.push_back({p.e.offset + off, uva_host + p.pool_off + off, end - off});
                off = end;
            }
        }
    }

    constexpr size_t STAGE_BYTES = 32ULL * 1024 * 1024;
    struct GpuPiece { int source; uint64_t file_off; size_t stg_off; size_t len; };
    struct GpuBatch { size_t pool_off; size_t total_len; std::vector<GpuPiece> pieces; };
    std::vector<GpuBatch> gpu_batches;
    if (!gpu_plan.empty()) {
        size_t idx = 0;
        while (idx < gpu_plan.size()) {
            if (gpu_plan[idx].e.size > STAGE_BYTES) {
                const auto& p = gpu_plan[idx];
                for (size_t off = 0; off < p.e.size;) {
                    const size_t end = std::min<size_t>(p.e.size, ((p.e.offset + off + STAGE_BYTES) & ~(PAGE - 1)) - p.e.offset);
                    GpuBatch b;
                    b.pool_off = p.pool_off + off;
                    b.total_len = end - off;
                    b.pieces.push_back({p.source, p.e.offset + off, b.pool_off % PAGE, b.total_len});
                    gpu_batches.push_back(std::move(b));
                    off = end;
                }
                ++idx;
                continue;
            }
            size_t batch_start = idx;
            size_t base_pool = gpu_plan[batch_start].pool_off;
            size_t batch_end_pool = base_pool;
            while (idx < gpu_plan.size()) {
                size_t end_p = gpu_plan[idx].pool_off + gpu_plan[idx].e.size;
                if (end_p - base_pool > STAGE_BYTES) break;
                batch_end_pool = end_p;
                ++idx;
            }
            GpuBatch b;
            b.pool_off = base_pool;
            b.total_len = batch_end_pool - base_pool;
            b.pieces.reserve(idx - batch_start);
            for (size_t j = batch_start; j < idx; ++j) {
                const auto& p = gpu_plan[j];
                b.pieces.push_back({p.source, p.e.offset, p.pool_off - base_pool + base_pool % PAGE, static_cast<size_t>(p.e.size)});
            }
            gpu_batches.push_back(std::move(b));
        }
    }

    std::atomic<size_t> next_uva{0};
    std::atomic<size_t> next_gpu{0};
    int n_uva_workers = uva_chunks.empty() ? 0 : std::min<int>(4, static_cast<int>(uva_chunks.size()));
    int n_gpu_workers = gpu_batches.empty() ? 0 : std::min<int>(4, static_cast<int>(gpu_batches.size()));

    struct GpuWorkerRes {
        uint8_t* stg[2] = {nullptr, nullptr};
        cudaStream_t stream = nullptr;
    };
    std::vector<GpuWorkerRes> gpu_res(n_gpu_workers);
    for (int w = 0; w < n_gpu_workers; ++w) {
        if (cudaHostAlloc(&gpu_res[w].stg[0], STAGE_BYTES + PAGE, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&gpu_res[w].stg[1], STAGE_BYTES + PAGE, cudaHostAllocDefault) != cudaSuccess ||
            cudaStreamCreateWithFlags(&gpu_res[w].stream, cudaStreamNonBlocking) != cudaSuccess) {
            io_ok.store(false);
            break;
        }
    }

    if (io_ok.load()) {
        std::vector<std::thread> threads;
        // A segment is registered when all chunks that touch it are in memory.
        constexpr size_t SEGMENT = 1ULL << 30;
        const size_t n_segments = uva_is_mmap ? (uva_mmap_len + SEGMENT - 1) / SEGMENT : 0;
        std::vector<int> missing(n_segments, 0);
        std::mutex mu;
        std::condition_variable cv;
        auto touch = [&](const UvaChunk& c, int delta) {
            const size_t first = size_t(c.dst - uva_host) / SEGMENT, last = size_t(c.dst - uva_host + c.len - 1) / SEGMENT;
            for (size_t i = first; i <= last && i < n_segments; ++i) missing[i] += delta;
        };
        for (const auto& c : uva_chunks) touch(c, 1);

        for (int t = 0; t < n_uva_workers; ++t) {
            threads.emplace_back([&]() {
                while (io_ok.load()) {
                    size_t i = next_uva.fetch_add(1);
                    if (i >= uva_chunks.size()) break;
                    const auto& c = uva_chunks[i];
                    const bool ok = read_span(fd, direct, c.dst, c.len, c.file_off);
                    {
                        std::lock_guard<std::mutex> lock(mu);
                        if (ok) touch(c, -1);
                        else io_ok.store(false);
                    }
                    cv.notify_all();
                }
            });
        }

        std::thread reg_thread;
        bool reg_ok = true;
        if (n_segments > 0) {
            reg_thread = std::thread([&]() {
                for (size_t i = 0; i < n_segments && reg_ok; ++i) {
                    {
                        std::unique_lock<std::mutex> lock(mu);
                        cv.wait(lock, [&] { return missing[i] == 0 || !io_ok.load(); });
                    }
                    if (!io_ok.load()) return;
                    uint8_t* p = uva_host + i * SEGMENT;
                    void* dev = nullptr;
                    if (cudaHostRegister(p, std::min(SEGMENT, uva_mmap_len - i * SEGMENT), cudaHostRegisterMapped) != cudaSuccess) {
                        reg_ok = false;
                        return;
                    }
                    host_registered_.push_back(p);
                    // The table spans segments, so the device has to see them back to back.
                    if (cudaHostGetDevicePointer(&dev, p, 0) != cudaSuccess) reg_ok = false;
                    else if (i == 0) uva_dev = static_cast<uint8_t*>(dev);
                    else if (dev != uva_dev + i * SEGMENT) reg_ok = false;
                }
            });
        }

        // Phase 2: Sequential 4-thread double-buffered async GPU upload
        for (int w = 0; w < n_gpu_workers; ++w) {
            threads.emplace_back([&, w]() {
                auto& res = gpu_res[w];
                int iter = 0;
                while (io_ok.load()) {
                    size_t bi = next_gpu.fetch_add(1);
                    if (bi >= gpu_batches.size()) break;
                    const auto& b = gpu_batches[bi];
                    uint8_t* buf = res.stg[iter & 1];
                    for (const auto& pc : b.pieces) {
                        if (!read_span(pc.source, pc.source == fd ? direct : dense_direct, buf + pc.stg_off, pc.len, pc.file_off)) {
                            io_ok.store(false);
                            break;
                        }
                    }
                    if (!io_ok.load()) {
                        cv.notify_all();
                        break;
                    }
                    if (iter > 0 && cudaStreamSynchronize(res.stream) != cudaSuccess) {
                        io_ok.store(false);
                        break;
                    }
                    if (cudaMemcpyAsync(gpu_pool + b.pool_off, buf + b.pool_off % PAGE, b.total_len,
                                        cudaMemcpyHostToDevice, res.stream) != cudaSuccess) {
                        io_ok.store(false);
                        break;
                    }
                    ++iter;
                }
                if (cudaStreamSynchronize(res.stream) != cudaSuccess) {
                    io_ok.store(false);
                }
            });
        }

        for (auto& th : threads) th.join();
        {
            std::lock_guard<std::mutex> lock(mu);  // the registrar is either waiting or yet to look at io_ok
        }
        cv.notify_all();
        if (reg_thread.joinable()) reg_thread.join();
        if (io_ok.load() && uva_is_mmap) {
            if (table && table->used && (!reg_ok || (table_filled && !table->commit()))) {
                io_ok.store(false);  // the caller retries with private memory
            } else if (reg_ok) {
                host_mmap_allocs_.push_back({uva_host, uva_mmap_len});
                host_uva_bytes += uva_total;
            } else {
                for (void* p : host_registered_) cudaHostUnregister(p);
                host_registered_.clear();
                void* fb_dev = nullptr;
                uint8_t* fb_host = reinterpret_cast<uint8_t*>(alloc_uva_pinned(uva_total, &fb_dev));
                if (!fb_host || !fb_dev) {
                    uva_dev = nullptr;
                    io_ok.store(false);
                } else {
                    memcpy(fb_host, uva_host, uva_total);
                    munmap(uva_host, uva_mmap_len);
                    uva_host = fb_host;
                    uva_dev = reinterpret_cast<uint8_t*>(fb_dev);
                }
            }
        }
    }

    if (direct >= 0) ::close(direct);
    if (dense_direct >= 0) ::close(dense_direct);
    for (auto& r : gpu_res) {
        if (r.stream) cudaStreamDestroy(r.stream);
        if (r.stg[0]) cudaFreeHost(r.stg[0]);
        if (r.stg[1]) cudaFreeHost(r.stg[1]);
    }

    if (!io_ok.load() && uva_is_mmap) {
        for (void* p : host_registered_) cudaHostUnregister(p);
        host_registered_.clear();
        munmap(uva_host, uva_mmap_len);
    }

    if (!io_ok.load()) {
        ::close(fd);
        fprintf(stderr, "Failed to load weights from %s\n", qbin_path.c_str());
        free_all();
        return false;
    }

    std::unordered_map<std::string, const void*> ptr_map;
    ptr_map.reserve(gpu_plan.size() + uva_plan.size());
    for (const auto& p : gpu_plan) ptr_map[p.e.name] = gpu_pool + p.pool_off;
    for (const auto& p : uva_plan) ptr_map[p.e.name] = uva_dev + p.pool_off;

    num_layers = static_cast<int>(hdr.num_layers);
    num_experts = static_cast<int>(hdr.num_experts);
    vocab_size = static_cast<int>(hdr.vocab_size);
    ple_layer_idx = static_cast<int>(hdr.ple_layer_idx);
    layers.resize(num_layers);

    auto load_entry = [&](const std::string& name) -> const void* {
        auto it = ptr_map.find(name);
        if (it == ptr_map.end()) {
            fprintf(stderr, "Missing qbin entry: %s\n", name.c_str());
            return nullptr;
        }
        return it->second;
    };

    auto load_ql = [&](const std::string& name, QuantLinear& ql, int N, int K) -> bool {
        ql.packed = reinterpret_cast<const uint32_t*>(load_entry(name + ".p"));
        ql.scale = reinterpret_cast<const uint16_t*>(load_entry(name + ".s"));
        ql.N = N; ql.K = K;
        return ql.packed && ql.scale;
    };

    auto load_hc = [&](const std::string& qp, HyperConnWeights& hc, bool has_inj) -> bool {
        hc.hc_norm = reinterpret_cast<const uint16_t*>(load_entry(qp + ".norm"));
        if (!load_ql(qp + ".down", hc.down, ModelConfig::HC_LOWRANK, ModelConfig::HC_HIDDEN_SIZE)) return false;
        if (!load_ql(qp + ".up", hc.up, ModelConfig::HC_HIDDEN_SIZE, ModelConfig::HC_LOWRANK)) return false;
        if (has_inj) {
            hc.block_inject = reinterpret_cast<const uint16_t*>(load_entry(qp + ".inj"));
            if (!hc.block_inject) return false;
        }
        return hc.hc_norm != nullptr;
    };

    if (!load_ql("embed", embed_tokens, vocab_size, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
    if (!load_ql("lm_head", lm_head, vocab_size, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
    if (!load_hc("hc_mixer", hc_mixer, false)) { ::close(fd); return false; }

    for (int l = 0; l < num_layers; ++l) {
        std::string qp = "L" + std::to_string(l);
        LayerWeights& lw = layers[l];
        lw.is_full = ModelConfig::is_full_attn(l);
        if (!load_hc(qp + ".ahc", lw.attn_hc, true)) { ::close(fd); return false; }
        if (!load_hc(qp + ".mhc", lw.mlp_hc, true)) { ::close(fd); return false; }

        if (l == ple_layer_idx) {
            lw.ple.present = true;
            lw.ple.table_is_w4 = (hdr.ple_is_w4 != 0);
            lw.ple.total_rows = static_cast<int64_t>(hdr.ple_total_rows);
            lw.ple.layer_multipliers = reinterpret_cast<const int64_t*>(load_entry("ple.mult"));
            lw.ple.head_vocab_sizes = reinterpret_cast<const int64_t*>(load_entry("ple.vs"));
            lw.ple.head_offsets = reinterpret_cast<const int64_t*>(load_entry("ple.off"));
            lw.ple.table_packed = reinterpret_cast<const uint32_t*>(load_entry("ple.tbl.p"));
            lw.ple.table_scale = reinterpret_cast<const uint16_t*>(load_entry("ple.tbl.s"));
            if (!load_ql("ple.kp", lw.ple.key_proj, ModelConfig::HC_HIDDEN_SIZE, ModelConfig::PLE_EMBED_DIM)) { ::close(fd); return false; }
            if (!load_ql("ple.vp", lw.ple.value_proj, ModelConfig::HIDDEN_SIZE, ModelConfig::PLE_EMBED_DIM)) { ::close(fd); return false; }
            lw.ple.norm_key = reinterpret_cast<const uint16_t*>(load_entry("ple.nk"));
            lw.ple.norm_query = reinterpret_cast<const uint16_t*>(load_entry("ple.nq"));
            lw.ple.norm_conv = reinterpret_cast<const uint16_t*>(load_entry("ple.nc"));
            lw.ple.conv1d_w = reinterpret_cast<const uint16_t*>(load_entry("ple.cw"));
        }

        if (!lw.is_full) {
            lw.lin.conv1d_w = reinterpret_cast<const uint16_t*>(load_entry(qp + ".cw"));
            lw.lin.A_log = reinterpret_cast<const float*>(load_entry(qp + ".alog"));
            lw.lin.dt_bias = reinterpret_cast<const float*>(load_entry(qp + ".dt"));
            lw.lin.norm_w = reinterpret_cast<const uint16_t*>(load_entry(qp + ".gn"));
            lw.lin.in_proj_a = reinterpret_cast<const uint16_t*>(load_entry(qp + ".ia"));
            lw.lin.in_proj_b = reinterpret_cast<const uint16_t*>(load_entry(qp + ".ib"));
            if (!load_ql(qp + ".iqkv", lw.lin.in_proj_qkv, ModelConfig::LIN_QKV_DIM, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
            if (!load_ql(qp + ".iz", lw.lin.in_proj_z, ModelConfig::LIN_VAL_DIM, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
            if (!load_ql(qp + ".op", lw.lin.out_proj, ModelConfig::HIDDEN_SIZE, ModelConfig::LIN_VAL_DIM)) { ::close(fd); return false; }
        } else {
            lw.full.q_norm_w = reinterpret_cast<const uint16_t*>(load_entry(qp + ".qn"));
            lw.full.k_norm_w = reinterpret_cast<const uint16_t*>(load_entry(qp + ".kn"));
            if (!load_ql(qp + ".qp", lw.full.q_proj, ModelConfig::ATTN_Q_GATE_DIM, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
            if (!load_ql(qp + ".kp", lw.full.k_proj, ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
            if (!load_ql(qp + ".vp", lw.full.v_proj, ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
            if (!load_ql(qp + ".op", lw.full.o_proj, ModelConfig::HIDDEN_SIZE, ModelConfig::ATTN_Q_DIM)) { ::close(fd); return false; }
            if (!load_ql(qp + ".iqk", lw.full.indexer.index_qk_proj, ModelConfig::IDX_QK_DIM, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
            lw.full.indexer.q_layernorm = reinterpret_cast<const uint16_t*>(load_entry(qp + ".iqn"));
            lw.full.indexer.k_layernorm = reinterpret_cast<const uint16_t*>(load_entry(qp + ".ikn"));
        }

        lw.moe.num_experts = num_experts;
        lw.moe.gate_w = reinterpret_cast<const uint16_t*>(load_entry(qp + ".mg"));
        lw.moe.experts_gate_up_packed = reinterpret_cast<const uint32_t*>(load_entry(qp + ".mgu.p"));
        lw.moe.experts_gate_up_scale = reinterpret_cast<const uint16_t*>(load_entry(qp + ".mgu.s"));
        lw.moe.experts_down_packed = reinterpret_cast<const uint32_t*>(load_entry(qp + ".mdn.p"));
        lw.moe.experts_down_scale = reinterpret_cast<const uint16_t*>(load_entry(qp + ".mdn.s"));
        lw.shared_w8 = lw.attention_w8 = bool(dense);
        const int gate_rows = (dense ? 2 : 1) * ModelConfig::SHARED_INTERM_SIZE;
        if (!load_ql(qp + ".sg", lw.moe.shared_gate_proj, gate_rows, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
        if (!dense && !load_ql(qp + ".su", lw.moe.shared_up_proj, ModelConfig::SHARED_INTERM_SIZE, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
        if (!load_ql(qp + ".sd", lw.moe.shared_down_proj, ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE)) { ::close(fd); return false; }
        lw.moe.shared_expert_gate = reinterpret_cast<const uint16_t*>(load_entry(qp + ".seg"));
    }

    if (load_mtp && hdr.has_mtp) {
        mtp.loaded = true;
        mtp.pre_fc_norm_emb = reinterpret_cast<const uint16_t*>(load_entry("mtp.pne"));
        mtp.pre_fc_norm_hid = reinterpret_cast<const uint16_t*>(load_entry("mtp.pnh"));
        mtp.fc_emb = reinterpret_cast<const uint16_t*>(load_entry("mtp.fce"));
        mtp.fc_hid = reinterpret_cast<const uint16_t*>(load_entry("mtp.fch"));
        if (!load_hc("mtp.hc_mixer", mtp.hc_mixer, false)) { ::close(fd); return false; }
        LayerWeights& ml = mtp.layer;
        ml.is_full = true;
        if (!load_hc("mtp.ahc", ml.attn_hc, true)) { ::close(fd); return false; }
        if (!load_hc("mtp.mhc", ml.mlp_hc, true)) { ::close(fd); return false; }
        ml.full.q_norm_w = reinterpret_cast<const uint16_t*>(load_entry("mtp.qn"));
        ml.full.k_norm_w = reinterpret_cast<const uint16_t*>(load_entry("mtp.kn"));
        if (!load_ql("mtp.qp", ml.full.q_proj, ModelConfig::ATTN_Q_GATE_DIM, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
        if (!load_ql("mtp.kp", ml.full.k_proj, ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
        if (!load_ql("mtp.vp", ml.full.v_proj, ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
        if (!load_ql("mtp.op", ml.full.o_proj, ModelConfig::HIDDEN_SIZE, ModelConfig::ATTN_Q_DIM)) { ::close(fd); return false; }
        if (!load_ql("mtp.iqk", ml.full.indexer.index_qk_proj, ModelConfig::IDX_QK_DIM, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
        ml.full.indexer.q_layernorm = reinterpret_cast<const uint16_t*>(load_entry("mtp.iqn"));
        ml.full.indexer.k_layernorm = reinterpret_cast<const uint16_t*>(load_entry("mtp.ikn"));
        ml.moe.num_experts = num_experts;
        ml.moe.gate_w = reinterpret_cast<const uint16_t*>(load_entry("mtp.mg"));
        ml.moe.experts_gate_up_packed = reinterpret_cast<const uint32_t*>(load_entry("mtp.mgu.p"));
        ml.moe.experts_gate_up_scale = reinterpret_cast<const uint16_t*>(load_entry("mtp.mgu.s"));
        ml.moe.experts_down_packed = reinterpret_cast<const uint32_t*>(load_entry("mtp.mdn.p"));
        ml.moe.experts_down_scale = reinterpret_cast<const uint16_t*>(load_entry("mtp.mdn.s"));
        if (!load_ql("mtp.sg", ml.moe.shared_gate_proj, ModelConfig::SHARED_INTERM_SIZE, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
        if (!load_ql("mtp.su", ml.moe.shared_up_proj, ModelConfig::SHARED_INTERM_SIZE, ModelConfig::HIDDEN_SIZE)) { ::close(fd); return false; }
        if (!load_ql("mtp.sd", ml.moe.shared_down_proj, ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE)) { ::close(fd); return false; }
        ml.moe.shared_expert_gate = reinterpret_cast<const uint16_t*>(load_entry("mtp.seg"));
    }

    ::close(fd);
    auto t_end = std::chrono::steady_clock::now();
    double load_s = std::chrono::duration<double>(t_end - t_start).count();
    printf("Loaded Qwen4 qbin in %.2fs: VRAM=%.2f GiB, Host UVA=%.2f GiB%s\n",
           load_s,
           static_cast<double>(vram_bytes) / (1024.0 * 1024.0 * 1024.0),
           static_cast<double>(host_uva_bytes) / (1024.0 * 1024.0 * 1024.0),
           table_ready ? " (kept)" : "");
    return true;
}

bool ModelWeights::init_synthetic(
    int n_layers, int n_experts, int v_size, int ple_rows_per_head, bool load_mtp) {
    free_all();
    num_layers = n_layers;
    num_experts = n_experts;
    vocab_size = v_size;
    ple_layer_idx = (n_layers >= 2) ? 1 : -1;
    layers.resize(num_layers);

    std::mt19937 rng(20261204);
    auto rand_bf16 = [&](size_t n, float std_dev) -> std::vector<uint16_t> {
        std::normal_distribution<float> d(0.0f, std_dev);
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_cpu(d(rng));
        return v;
    };
    auto make_bf16_dev = [&](size_t n, float std_dev) -> const uint16_t* {
        auto v = rand_bf16(n, std_dev);
        return reinterpret_cast<const uint16_t*>(upload_device(v.data(), v.size() * 2));
    };
    auto make_w4 = [&](QuantLinear& ql, int N, int K, float std_dev) {
        auto raw = rand_bf16(static_cast<size_t>(N) * K, std_dev);
        std::vector<uint32_t> p;
        std::vector<uint16_t> s;
        quantize_bf16_to_w4(raw.data(), N, K, p, s);
        ql.packed = reinterpret_cast<const uint32_t*>(upload_device(p.data(), p.size() * 4));
        ql.scale = reinterpret_cast<const uint16_t*>(upload_device(s.data(), s.size() * 2));
        ql.N = N; ql.K = K;
    };
    auto make_w8 = [&](QuantLinear& ql, int N, int K, float std_dev, bool bf16_sc, bool uva) {
        auto raw = rand_bf16(static_cast<size_t>(N) * K, std_dev);
        std::vector<uint32_t> p;
        std::vector<uint16_t> s;
        quantize_bf16_to_w8(raw.data(), N, K, bf16_sc, p, s);
        ql.packed = reinterpret_cast<const uint32_t*>(uva ? upload_uva_pinned(p.data(), p.size() * 4) : upload_device(p.data(), p.size() * 4));
        ql.scale = reinterpret_cast<const uint16_t*>(uva ? upload_uva_pinned(s.data(), s.size() * 2) : upload_device(s.data(), s.size() * 2));
        ql.N = N; ql.K = K;
    };
    auto make_hc = [&](HyperConnWeights& hc, bool has_inj) {
        hc.hc_norm = make_bf16_dev(ModelConfig::HC_HIDDEN_SIZE, 0.05f);
        make_w8(hc.down, ModelConfig::HC_LOWRANK, ModelConfig::HC_HIDDEN_SIZE, 0.02f, false, false);
        make_w8(hc.up, ModelConfig::HC_HIDDEN_SIZE, ModelConfig::HC_LOWRANK, 0.02f, false, false);
        if (has_inj) hc.block_inject = make_bf16_dev(ModelConfig::HC_COUNT * ModelConfig::HC_HIDDEN_SIZE, 0.02f);
    };
    auto make_moe = [&](MoeWeights& moe) {
        moe.num_experts = num_experts;
        moe.gate_w = make_bf16_dev(static_cast<size_t>(num_experts) * ModelConfig::HIDDEN_SIZE, 0.05f);
        QuantLinear gu, dn;
        make_w4(gu, num_experts * 2 * ModelConfig::MOE_INTERM_SIZE, ModelConfig::HIDDEN_SIZE, 0.02f);
        make_w4(dn, num_experts * ModelConfig::HIDDEN_SIZE, ModelConfig::MOE_INTERM_SIZE, 0.02f);
        moe.experts_gate_up_packed = gu.packed;
        moe.experts_gate_up_scale = gu.scale;
        moe.experts_down_packed = dn.packed;
        moe.experts_down_scale = dn.scale;
        make_w4(moe.shared_gate_proj, ModelConfig::SHARED_INTERM_SIZE, ModelConfig::HIDDEN_SIZE, 0.02f);
        make_w4(moe.shared_up_proj, ModelConfig::SHARED_INTERM_SIZE, ModelConfig::HIDDEN_SIZE, 0.02f);
        make_w4(moe.shared_down_proj, ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE, 0.02f);
        moe.shared_expert_gate = make_bf16_dev(ModelConfig::HIDDEN_SIZE, 0.02f);
    };

    make_w8(embed_tokens, vocab_size, ModelConfig::HIDDEN_SIZE, 0.1f, true, true);
    make_w8(lm_head, vocab_size, ModelConfig::HIDDEN_SIZE, 0.02f, false, false);
    make_hc(hc_mixer, false);

    for (int l = 0; l < num_layers; ++l) {
        LayerWeights& lw = layers[l];
        lw.is_full = ModelConfig::is_full_attn(l);
        make_hc(lw.attn_hc, true);
        make_hc(lw.mlp_hc, true);
        if (l == ple_layer_idx) {
            lw.ple.present = true;
            lw.ple.table_is_w4 = true;
            std::vector<int64_t> mult = {1000003LL, 2000003LL, 3000017LL};
            std::vector<int64_t> vs(ModelConfig::NGRAM_HEADS), off(ModelConfig::NGRAM_HEADS);
            int64_t tot = 0;
            for (int h = 0; h < ModelConfig::NGRAM_HEADS; ++h) {
                vs[h] = ple_rows_per_head + h * 2;
                off[h] = tot;
                tot += vs[h];
            }
            lw.ple.total_rows = tot;
            lw.ple.layer_multipliers = reinterpret_cast<const int64_t*>(upload_device(mult.data(), mult.size() * 8));
            lw.ple.head_vocab_sizes = reinterpret_cast<const int64_t*>(upload_device(vs.data(), vs.size() * 8));
            lw.ple.head_offsets = reinterpret_cast<const int64_t*>(upload_device(off.data(), off.size() * 8));
            auto raw_tbl = rand_bf16(static_cast<size_t>(tot) * ModelConfig::NGRAM_HEAD_DIM, 0.1f);
            std::vector<uint32_t> tp;
            std::vector<uint16_t> ts;
            quantize_bf16_to_w4(raw_tbl.data(), static_cast<int>(tot), ModelConfig::NGRAM_HEAD_DIM, tp, ts);
            lw.ple.table_packed = reinterpret_cast<const uint32_t*>(upload_uva_pinned(tp.data(), tp.size() * 4));
            lw.ple.table_scale = reinterpret_cast<const uint16_t*>(upload_uva_pinned(ts.data(), ts.size() * 2));
            make_w8(lw.ple.key_proj, ModelConfig::HC_HIDDEN_SIZE, ModelConfig::PLE_EMBED_DIM, 0.02f, false, false);
            make_w8(lw.ple.value_proj, ModelConfig::HIDDEN_SIZE, ModelConfig::PLE_EMBED_DIM, 0.02f, false, false);
            lw.ple.norm_key = make_bf16_dev(ModelConfig::HC_HIDDEN_SIZE, 0.05f);
            lw.ple.norm_query = make_bf16_dev(ModelConfig::HC_HIDDEN_SIZE, 0.05f);
            lw.ple.norm_conv = make_bf16_dev(ModelConfig::HC_HIDDEN_SIZE, 0.05f);
            lw.ple.conv1d_w = make_bf16_dev(ModelConfig::HC_HIDDEN_SIZE * 4, 0.1f);
        }
        if (!lw.is_full) {
            lw.lin.conv1d_w = make_bf16_dev(ModelConfig::LIN_QKV_DIM * 4, 0.1f);
            std::vector<float> alog(ModelConfig::LIN_V_HEADS, -1.0f), dt(ModelConfig::LIN_V_HEADS, 0.1f);
            lw.lin.A_log = reinterpret_cast<const float*>(upload_device(alog.data(), alog.size() * 4));
            lw.lin.dt_bias = reinterpret_cast<const float*>(upload_device(dt.data(), dt.size() * 4));
            lw.lin.norm_w = make_bf16_dev(ModelConfig::LIN_HEAD_DIM, 0.5f);
            lw.lin.in_proj_a = make_bf16_dev(ModelConfig::LIN_V_HEADS * ModelConfig::HIDDEN_SIZE, 0.02f);
            lw.lin.in_proj_b = make_bf16_dev(ModelConfig::LIN_V_HEADS * ModelConfig::HIDDEN_SIZE, 0.02f);
            make_w4(lw.lin.in_proj_qkv, ModelConfig::LIN_QKV_DIM, ModelConfig::HIDDEN_SIZE, 0.02f);
            make_w4(lw.lin.in_proj_z, ModelConfig::LIN_VAL_DIM, ModelConfig::HIDDEN_SIZE, 0.02f);
            make_w4(lw.lin.out_proj, ModelConfig::HIDDEN_SIZE, ModelConfig::LIN_VAL_DIM, 0.02f);
        } else {
            lw.full.q_norm_w = make_bf16_dev(ModelConfig::ATTN_HEAD_DIM, 0.05f);
            lw.full.k_norm_w = make_bf16_dev(ModelConfig::ATTN_HEAD_DIM, 0.05f);
            make_w4(lw.full.q_proj, ModelConfig::ATTN_Q_GATE_DIM, ModelConfig::HIDDEN_SIZE, 0.02f);
            make_w4(lw.full.k_proj, ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE, 0.02f);
            make_w4(lw.full.v_proj, ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE, 0.02f);
            make_w4(lw.full.o_proj, ModelConfig::HIDDEN_SIZE, ModelConfig::ATTN_Q_DIM, 0.02f);
            make_w8(lw.full.indexer.index_qk_proj, ModelConfig::IDX_QK_DIM, ModelConfig::HIDDEN_SIZE, 0.02f, false, false);
            lw.full.indexer.q_layernorm = make_bf16_dev(ModelConfig::IDX_HEAD_DIM, 0.05f);
            lw.full.indexer.k_layernorm = make_bf16_dev(ModelConfig::IDX_HEAD_DIM, 0.05f);
        }
        make_moe(lw.moe);
    }

    if (load_mtp) {
        mtp.loaded = true;
        mtp.pre_fc_norm_emb = make_bf16_dev(ModelConfig::HIDDEN_SIZE, 0.05f);
        mtp.pre_fc_norm_hid = make_bf16_dev(ModelConfig::HC_HIDDEN_SIZE, 0.05f);
        mtp.fc_emb = make_bf16_dev(ModelConfig::HIDDEN_SIZE * ModelConfig::HIDDEN_SIZE, 0.02f);
        mtp.fc_hid = make_bf16_dev(ModelConfig::HIDDEN_SIZE * ModelConfig::HIDDEN_SIZE, 0.02f);
        make_hc(mtp.hc_mixer, false);
        LayerWeights& ml = mtp.layer;
        ml.is_full = true;
        make_hc(ml.attn_hc, true);
        make_hc(ml.mlp_hc, true);
        ml.full.q_norm_w = make_bf16_dev(ModelConfig::ATTN_HEAD_DIM, 0.05f);
        ml.full.k_norm_w = make_bf16_dev(ModelConfig::ATTN_HEAD_DIM, 0.05f);
        make_w4(ml.full.q_proj, ModelConfig::ATTN_Q_GATE_DIM, ModelConfig::HIDDEN_SIZE, 0.02f);
        make_w4(ml.full.k_proj, ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE, 0.02f);
        make_w4(ml.full.v_proj, ModelConfig::ATTN_KV_DIM, ModelConfig::HIDDEN_SIZE, 0.02f);
        make_w4(ml.full.o_proj, ModelConfig::HIDDEN_SIZE, ModelConfig::ATTN_Q_DIM, 0.02f);
        make_w8(ml.full.indexer.index_qk_proj, ModelConfig::IDX_QK_DIM, ModelConfig::HIDDEN_SIZE, 0.02f, false, false);
        ml.full.indexer.q_layernorm = make_bf16_dev(ModelConfig::IDX_HEAD_DIM, 0.05f);
        ml.full.indexer.k_layernorm = make_bf16_dev(ModelConfig::IDX_HEAD_DIM, 0.05f);
        make_moe(ml.moe);
    }
    return true;
}

}  // namespace qwen4
