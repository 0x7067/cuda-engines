#include "weights.hpp"
#include "../../common/arena_upload.hpp"
#include "kernels.cuh"
#include "json.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace inkling {

namespace {

constexpr char IBIN_MAGIC[8] = {'I', 'N', 'K', 'L', 'B', 'I', 'N', '1'};
constexpr uint32_t IBIN_VERSION = 1;
constexpr size_t ALIGN_BYTES = 256;

inline size_t align_up(size_t x, size_t a = ALIGN_BYTES) {
    return (x + a - 1) & ~(a - 1);
}

inline float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool write_all(int fd, const void* src, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, p + done, std::min<size_t>(n - done, 1u << 28));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

// Quantize BF16 [rows, cols] to per-row symmetric INT8 [rows, cols] + F32 scale [rows]
void quantize_bf16_per_row_int8(const uint16_t* src, int rows, int cols,
                                int8_t* dst_q, float* dst_scale) {
    int n_threads = std::max(1, std::min(16, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        int r0 = (rows * t) / n_threads;
        int r1 = (rows * (t + 1)) / n_threads;
        workers.emplace_back([=]() {
            for (int r = r0; r < r1; ++r) {
                const uint16_t* row = src + static_cast<size_t>(r) * cols;
                float amax = 0.0f;
                for (int c = 0; c < cols; ++c) {
                    float v = std::fabs(bf16_to_f32(row[c]));
                    if (v > amax) amax = v;
                }
                float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                dst_scale[r] = scale;
                int8_t* out = dst_q + static_cast<size_t>(r) * cols;
                for (int c = 0; c < cols; ++c) {
                    float q = std::nearbyintf(bf16_to_f32(row[c]) * inv_scale);
                    if (q > 127.0f) q = 127.0f;
                    if (q < -127.0f) q = -127.0f;
                    out[c] = static_cast<int8_t>(q);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
}

void quantize_f64_per_row_int8(const double* src, int rows, int cols,
                               int8_t* dst_q, float* dst_scale) {
    for (int r = 0; r < rows; ++r) {
        const double* row = src + static_cast<size_t>(r) * cols;
        double amax = 0.0;
        for (int c = 0; c < cols; ++c) {
            double v = std::fabs(row[c]);
            if (v > amax) amax = v;
        }
        double scale = (amax > 0.0) ? (amax / 127.0) : 1.0;
        double inv_scale = (amax > 0.0) ? (127.0 / amax) : 0.0;
        dst_scale[r] = static_cast<float>(scale);
        int8_t* out = dst_q + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            double q = std::nearbyint(row[c] * inv_scale);
            if (q > 127.0) q = 127.0;
            if (q < -127.0) q = -127.0;
            out[c] = static_cast<int8_t>(q);
        }
    }
}

struct IbinEntry {
    char name[96];
    uint8_t arena;      // 0 = GPU, 1 = HOST_UVA
    uint8_t reserved[7];
    uint64_t offset;    // byte offset within arena
    uint64_t byte_size;
};

struct IbinHeader {
    char magic[8];
    uint32_t version;
    uint32_t num_entries;
    uint64_t gpu_arena_bytes;
    uint64_t host_uva_bytes;
    uint64_t data_offset;
    uint32_t has_draft;
    uint32_t reserved;
};

// Even a target-only load must account for the original GPU arena before UVA.
bool valid_ibin_header(const IbinHeader& hdr, uint64_t file_size) {
    const uint64_t directory_end = sizeof(hdr) + uint64_t(hdr.num_entries) * sizeof(IbinEntry);
    return !std::memcmp(hdr.magic, IBIN_MAGIC, 8) && hdr.version == IBIN_VERSION &&
           hdr.data_offset >= directory_end && hdr.data_offset <= file_size &&
           hdr.gpu_arena_bytes <= file_size - hdr.data_offset &&
           hdr.host_uva_bytes <= file_size - hdr.data_offset - hdr.gpu_arena_bytes;
}

// Describe each pointer once, using element counts. Validate the directory
// before allocating either arena, then bind the same fields after loading.
template<class Visit>
void visit_ibin_weights(InklingWeights& w, bool draft, Visit visit) {
    using C = InklingConfig;
    constexpr int H = C::HIDDEN, V = C::VOCAB_SIZE, R = C::MARKOV_RANK;
    auto linear = [&](Int8Linear& m, const std::string& name, int rows, int cols) {
        visit(m.weight, name + ".q", size_t(rows) * cols);
        visit(m.scale, name + ".s", rows);
        m.rows = rows;
        m.cols = cols;
    };
    visit(w.embed_uva, "embed", size_t(V) * H, 1);
    visit(w.embed_norm, "embed_norm", H);
    visit(w.final_norm, "final_norm", H);
    linear(w.lm_head, "lm_head", V, H);
    visit(w.output_query, "out_q", H);
    visit(w.message_queries, "msg_q", C::NUM_CORE_LAYERS * 4 * H);
    for (int i = 0; i < C::NUM_LAYERS; ++i) {
        auto& l = w.layers[i];
        l.is_local = C::is_local_layer(i);
        l.is_mxfp8 = C::is_mxfp8_layer(i);
        l.is_core = C::is_core_layer(i);
        const int streams = l.is_local ? 1 : 3;
        if (i) visit(w.attn_queries[i - 1], "attn_q." + std::to_string(i - 1), streams * H);
        visit(w.mlp_queries[i], "mlp_q." + std::to_string(i), H);
        const std::string p = "L" + std::to_string(i) + ".";
        visit(l.qkvr_weight, p + "qkvr", C::QKVR_DIM * H);
        visit(l.wo_ud, p + "wo", C::Q_DIM * H);
        visit(l.q_scale, p + "qs", C::Q_DIM);
        visit(l.r_scale, p + "rs", C::R_DIM);
        visit(l.rel_logits_proj, p + "rproj", C::REL_EXTENT * C::D_REL);
        visit(l.k_sconv_w, p + "ksconv", C::KV_DIM * C::SCONV_W);
        visit(l.v_sconv_w, p + "vsconv", C::KV_DIM * C::SCONV_W);
        if (!l.is_local) {
            visit(l.k_sconv_proj, p + "kproj", 32 * H);
            visit(l.v_sconv_proj, p + "vproj", 32 * H);
        }
        visit(l.attn_sconv_w, p + "asconv", H * C::SCONV_W);
        visit(l.mlp_sconv_w, p + "msconv", H * C::SCONV_W);
        visit(l.attn_norm, p + "anorm", streams * H);
        visit(l.mlp_norm, p + "mnorm", H);
        visit(l.gate_weight, p + "gw", C::NUM_EXPERTS * H);
        visit(l.gate_bias, p + "gb", C::NUM_EXPERTS);
        constexpr size_t up = size_t(C::NUM_EXPERTS) * C::GATE_UP_DIM * H;
        constexpr size_t down = size_t(C::NUM_EXPERTS) * H * C::INTER_SIZE;
        const int packing = l.is_mxfp8 ? 1 : 2;
        const int group = l.is_mxfp8 ? 32 : 16;
        visit(l.w13_weight, p + "w13", up / packing);
        visit(l.w13_scale, p + "w13s", up / group);
        visit(l.w2_weight, p + "w2", down / packing);
        visit(l.w2_scale, p + "w2s", down / group);
        if (!l.is_mxfp8) {
            visit(l.w13_global_scale, p + "w13g", C::NUM_EXPERTS);
            visit(l.w2_global_scale, p + "w2g", C::NUM_EXPERTS);
        }
        if (l.is_core) {
            visit(l.ctrl_down, p + "cdown", 4 * C::GATE_RANK * 2 * H);
            visit(l.ctrl_gain_forget, p + "cgf", 4 * 2 * H * C::GATE_RANK);
        }
    }
    w.draft.present = draft;
    if (!draft) return;
    auto& d = w.draft;
    visit(d.norm, "D.norm", H);
    visit(d.mask_embed, "D.mask", H);
    visit(d.fuse_alpha, "D.falpha", (C::DRAFT_LAYERS + 1) * C::NUM_DFLARE_TAPS);
    visit(d.markov_dflare_norm, "D.mdnorm", H);
    visit(d.rnn_proj_step_tiles, "D.rnns", 3 * R * 2 * R);
    visit(d.rnn_proj_ctx, "D.rnnc", 3 * R * 2 * H);
    visit(d.rnn_proj_bias, "D.rnnb", 3 * R);
    linear(d.fold_weight, "D.fold", V, R);
    visit(d.fold_bias, "D.fold.b", V);
    visit(d.markov_w1_uva, "D.mw1", size_t(V) * R, 1);
    for (int i = 0; i < C::DRAFT_LAYERS; ++i) {
        auto& l = d.layers[i];
        const std::string p = "D" + std::to_string(i) + ".";
        visit(l.input_layernorm, p + "inorm", H);
        visit(l.post_attention_layernorm, p + "pnorm", H);
        visit(l.dflare_norm, p + "dnorm", H);
        visit(l.q_norm, p + "qnorm", C::HEAD_DIM);
        visit(l.k_norm, p + "knorm", C::HEAD_DIM);
        visit(l.k_norm_ctx, p + "knormc", C::HEAD_DIM);
        linear(l.qkv_proj, p + "qkv", C::Q_DIM + 2 * C::KV_DIM, H);
        linear(l.kv_proj_ctx, p + "kvc", 2 * C::KV_DIM, H);
        linear(l.o_proj, p + "o", H, C::Q_DIM);
        linear(l.gate_up_proj, p + "gu", 2 * C::DRAFT_INTER, H);
        linear(l.down_proj, p + "dn", H, C::DRAFT_INTER);
    }
}

using IbinTable = std::unordered_map<std::string, IbinEntry>;

bool index_ibin(const IbinHeader& hdr, std::vector<IbinEntry>& entries, bool load_draft,
                IbinTable& table, uint64_t (&end)[2]) {
    // A tiled D.rnns is written back in place. No two tensors can own
    // overlapping bytes, even if the directory is reordered or interleaved.
    std::sort(entries.begin(), entries.end(), [](const IbinEntry& a, const IbinEntry& b) {
        return a.arena != b.arena ? a.arena < b.arena : a.offset < b.offset;
    });
    uint64_t previous[2] = {};
    table.reserve(entries.size());
    for (const auto& e : entries) {
        const uint64_t capacity = e.arena == 0 ? hdr.gpu_arena_bytes : hdr.host_uva_bytes;
        if (e.arena > 1 || e.offset % alignof(uint4) || e.offset < previous[e.arena] ||
            e.offset > capacity || !e.byte_size || e.byte_size > capacity - e.offset ||
            !std::memchr(e.name, '\0', sizeof(e.name)) || !table.emplace(e.name, e).second)
            return false;
        previous[e.arena] = e.offset + e.byte_size;
        if (load_draft || e.name[0] != 'D') end[e.arena] = previous[e.arena];
    }
    InklingWeights layout;
    bool valid = true;
    visit_ibin_weights(layout, hdr.has_draft != 0, [&](auto*& field, const std::string& name,
                                                       size_t count, int arena = 0) {
        if (!valid) return;
        auto it = table.find(name);
        if (it == table.end() || it->second.arena != arena ||
            it->second.byte_size != count * sizeof(*field)) {
            std::fprintf(stderr, "[weights] Missing or invalid tensor: %s\n", name.c_str());
            valid = false;
        }
    });
    return valid;
}

struct ArenaBuilder {
    uint8_t arena_id = 0;
    size_t cursor = 0;
    std::vector<IbinEntry> entries;
    std::vector<std::vector<uint8_t>> chunks;
    std::vector<size_t> chunk_offsets;

    size_t add(const std::string& name, std::vector<uint8_t> data) {
        size_t off = align_up(cursor);
        IbinEntry e{};
        std::strncpy(e.name, name.c_str(), sizeof(e.name) - 1);
        e.arena = arena_id;
        e.offset = off;
        e.byte_size = data.size();
        entries.push_back(e);
        chunk_offsets.push_back(off);
        cursor = off + data.size();
        chunks.push_back(std::move(data));
        return off;
    }

    size_t total_size() const { return align_up(cursor); }

    bool write_to_fd(int fd) const {
        static const std::vector<uint8_t> zeros(ALIGN_BYTES, 0);
        size_t pos = 0;
        for (size_t i = 0; i < chunks.size(); ++i) {
            size_t off = chunk_offsets[i];
            while (pos < off) {
                size_t pad = std::min(off - pos, zeros.size());
                if (!write_all(fd, zeros.data(), pad)) return false;
                pos += pad;
            }
            if (!chunks[i].empty()) {
                if (!write_all(fd, chunks[i].data(), chunks[i].size())) return false;
                pos += chunks[i].size();
            }
        }
        size_t end = total_size();
        while (pos < end) {
            size_t pad = std::min(end - pos, zeros.size());
            if (!write_all(fd, zeros.data(), pad)) return false;
            pos += pad;
        }
        return true;
    }
};

template <typename T>
std::vector<uint8_t> vec_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<uint8_t> concat_bytes(const std::vector<std::vector<uint8_t>>& parts) {
    size_t total = 0;
    for (const auto& p : parts) total += p.size();
    std::vector<uint8_t> out(total);
    size_t off = 0;
    for (const auto& p : parts) {
        if (!p.empty()) {
            std::memcpy(out.data() + off, p.data(), p.size());
            off += p.size();
        }
    }
    return out;
}

std::vector<uint8_t> scale_f32_bytes(std::vector<uint8_t> raw, float factor) {
    size_t n = raw.size() / sizeof(float);
    float* p = reinterpret_cast<float*>(raw.data());
    for (size_t i = 0; i < n; ++i) p[i] *= factor;
    return raw;
}

void add_int8_linear_from_bf16(ArenaBuilder& gpu, const std::string& prefix,
                               const uint16_t* bf16_data, int rows, int cols) {
    std::vector<uint8_t> q_bytes(static_cast<size_t>(rows) * cols);
    std::vector<uint8_t> s_bytes(static_cast<size_t>(rows) * sizeof(float));
    quantize_bf16_per_row_int8(bf16_data, rows, cols,
                               reinterpret_cast<int8_t*>(q_bytes.data()),
                               reinterpret_cast<float*>(s_bytes.data()));
    gpu.add(prefix + ".q", std::move(q_bytes));
    gpu.add(prefix + ".s", std::move(s_bytes));
}

}  // namespace

InklingWeights::~InklingWeights() {
    if (gpu_arena) {
        cudaFree(gpu_arena);
        gpu_arena = nullptr;
    }
    if (host_uva_arena) {
        cudaFreeHost(host_uva_arena);
        host_uva_arena = nullptr;
    }
}

bool InklingWeights::pack_from_hf(const std::string& hf_dir, const std::string& out_ibin_path) {
    std::fprintf(stderr, "[pack] Opening HuggingFace checkpoint: %s\n", hf_dir.c_str());
    SafetensorsLoader loader;
    if (!loader.open_model_dir(hf_dir, /*skip_visual=*/true)) {
        std::fprintf(stderr, "[pack] Failed to open model dir: %s\n", hf_dir.c_str());
        return false;
    }

    bool has_draft = false;
    std::string mtp_path = hf_dir + "/mtp.safetensors";
    struct stat mst{};
    if (::stat(mtp_path.c_str(), &mst) == 0) {
        if (!loader.open_single_file(mtp_path, "mtp.")) {
            std::fprintf(stderr, "[pack] Failed to open mtp.safetensors\n");
            return false;
        }
        has_draft = true;
        std::fprintf(stderr, "[pack] Loaded mtp.safetensors (DSpark draft enabled)\n");
    }

    ArenaBuilder gpu;
    gpu.arena_id = 0;
    ArenaBuilder uva;
    uva.arena_id = 1;

    constexpr int H = InklingConfig::HIDDEN;
    constexpr int V = InklingConfig::VOCAB_SIZE;
    const float q_scale_factor = 1.0f / std::sqrt(static_cast<float>(H));

    // 1. UVA embeddings
    std::fprintf(stderr, "[pack] Packing embed.weight (UVA host) and norms...\n");
    uva.add("embed", loader.read_tensor_vec("model.llm.embed.weight"));
    gpu.add("embed_norm", loader.read_tensor_vec("model.llm.embed_norm.weight"));
    gpu.add("final_norm", loader.read_tensor_vec("model.llm.norm.weight"));

    // 2. LM head (per-row symmetric INT8 on GPU, also keep BF16 copy briefly if folding Markov head)
    std::fprintf(stderr, "[pack] Quantizing lm_head [201024, 2304] to per-row INT8...\n");
    auto lm_head_bf16 = loader.read_tensor_vec("model.llm.unembed.weight");
    add_int8_linear_from_bf16(gpu, "lm_head",
                              reinterpret_cast<const uint16_t*>(lm_head_bf16.data()), V, H);

    // 3. AttnRes pseudo-queries (pre-scaled by 1/sqrt(2304))
    for (int i = 0; i < InklingConfig::NUM_LAYERS - 1; ++i) {
        auto q = loader.read_tensor_vec("model.llm.attn_res.attn_queries." + std::to_string(i));
        gpu.add("attn_q." + std::to_string(i), scale_f32_bytes(std::move(q), q_scale_factor));
    }
    for (int i = 0; i < InklingConfig::NUM_LAYERS; ++i) {
        auto q = loader.read_tensor_vec("model.llm.attn_res.mlp_queries." + std::to_string(i));
        gpu.add("mlp_q." + std::to_string(i), scale_f32_bytes(std::move(q), q_scale_factor));
    }
    gpu.add("out_q", scale_f32_bytes(loader.read_tensor_vec("model.llm.attn_res.output_query"),
                                     q_scale_factor));

    // 4. Loop cross-pass message queries: reordered to [12, 4, 2304] = (attn, k, v, mlp) * 1/sqrt(2304)
    {
        auto raw_q = loader.read_tensor_vec("model.llm.middle_cycle_cross_pass_queries");
        auto raw_kv = loader.read_tensor_vec("model.llm.middle_cycle_cross_pass_kv_queries");
        const float* fq = reinterpret_cast<const float*>(raw_q.data());
        const float* fkv = reinterpret_cast<const float*>(raw_kv.data());
        std::vector<float> msg_q(static_cast<size_t>(InklingConfig::NUM_CORE_LAYERS) * 4 * H);
        for (int c = 0; c < InklingConfig::NUM_CORE_LAYERS; ++c) {
            const float* src_attn = fq + static_cast<size_t>(2 * c + 0) * H;
            const float* src_mlp  = fq + static_cast<size_t>(2 * c + 1) * H;
            const float* src_k    = fkv + static_cast<size_t>(2 * c + 0) * H;
            const float* src_v    = fkv + static_cast<size_t>(2 * c + 1) * H;
            float* dst = msg_q.data() + static_cast<size_t>(c) * 4 * H;
            for (int d = 0; d < H; ++d) {
                dst[0 * H + d] = src_attn[d] * q_scale_factor;
                dst[1 * H + d] = src_k[d] * q_scale_factor;
                dst[2 * H + d] = src_v[d] * q_scale_factor;
                dst[3 * H + d] = src_mlp[d] * q_scale_factor;
            }
        }
        gpu.add("msg_q", vec_bytes(msg_q));
    }

    // 5. All 24 decoder layers
    for (int i = 0; i < InklingConfig::NUM_LAYERS; ++i) {
        std::string lp = "model.llm.layers." + std::to_string(i) + ".";
        std::string op = "L" + std::to_string(i) + ".";
        bool is_local = InklingConfig::is_local_layer(i);
        bool is_mxfp8 = InklingConfig::is_mxfp8_layer(i);
        bool is_core = InklingConfig::is_core_layer(i);

        // Stack qkvr = [wq(3072), wr(384), gate(3072), sink(24), wk(1024), wv(1024)]
        gpu.add(op + "qkvr", concat_bytes({
            loader.read_tensor_vec(lp + "attn.wq_du.weight"),
            loader.read_tensor_vec(lp + "attn.wr_du.weight"),
            loader.read_tensor_vec(lp + "attn.gate_attn.weight"),
            loader.read_tensor_vec(lp + "attn.attn_sink_proj.weight"),
            loader.read_tensor_vec(lp + "attn.wk_dv.weight"),
            loader.read_tensor_vec(lp + "attn.wv_dv.weight"),
        }));
        gpu.add(op + "wo", loader.read_tensor_vec(lp + "attn.wo_ud.weight"));
        gpu.add(op + "qs", loader.read_tensor_vec(lp + "attn.q_l2_clip.scale"));
        gpu.add(op + "rs", loader.read_tensor_vec(lp + "attn.rel_l2_clip.scale"));
        {
            // Transpose rel_logits_proj [16, 1024] -> [1024, 16] for X @ W^T GEMM
            auto rp_raw = loader.read_tensor_vec(lp + "attn.rel_logits_proj.proj");
            const uint16_t* src = reinterpret_cast<const uint16_t*>(rp_raw.data());
            std::vector<uint16_t> dst(1024 * 16);
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 1024; ++c) {
                    dst[c * 16 + r] = src[r * 1024 + c];
                }
            }
            gpu.add(op + "rproj", vec_bytes(dst));
        }

        if (is_local) {
            gpu.add(op + "ksconv", loader.read_tensor_vec(lp + "attn.k_sconv.weight"));
            gpu.add(op + "vsconv", loader.read_tensor_vec(lp + "attn.v_sconv.weight"));
            gpu.add(op + "anorm", loader.read_tensor_vec(lp + "attn_norm.weight"));
        } else {
            gpu.add(op + "ksconv", loader.read_tensor_vec(lp + "attn.k_sconv.static_w"));
            gpu.add(op + "vsconv", loader.read_tensor_vec(lp + "attn.v_sconv.static_w"));
            gpu.add(op + "kproj", loader.read_tensor_vec(lp + "attn.k_sconv.weight_proj"));
            gpu.add(op + "vproj", loader.read_tensor_vec(lp + "attn.v_sconv.weight_proj"));
            gpu.add(op + "anorm", concat_bytes({
                loader.read_tensor_vec(lp + "q_input_norm.weight"),
                loader.read_tensor_vec(lp + "k_input_norm.weight"),
                loader.read_tensor_vec(lp + "v_input_norm.weight"),
            }));
        }

        gpu.add(op + "asconv", loader.read_tensor_vec(lp + "attn_sconv.weight"));
        gpu.add(op + "msconv", loader.read_tensor_vec(lp + "mlp_sconv.weight"));
        gpu.add(op + "mnorm", loader.read_tensor_vec(lp + "mlp_norm.weight"));
        gpu.add(op + "gw", loader.read_tensor_vec(lp + "mlp.gate.weight"));
        gpu.add(op + "gb", loader.read_tensor_vec(lp + "mlp.gate.bias"));

        // Experts
        gpu.add(op + "w13", loader.read_tensor_vec(lp + "mlp.experts.w13_weight"));
        gpu.add(op + "w13s", loader.read_tensor_vec(lp + "mlp.experts.w13_weight_scale"));
        gpu.add(op + "w2", loader.read_tensor_vec(lp + "mlp.experts.w2_weight"));
        gpu.add(op + "w2s", loader.read_tensor_vec(lp + "mlp.experts.w2_weight_scale"));

        if (!is_mxfp8) {
            auto pre_scale = [&](const std::string& pfx) {
                auto amax_b = loader.read_tensor_vec(lp + "mlp.experts." + pfx + "_weight_amax");
                auto den_b  = loader.read_tensor_vec(lp + "mlp.experts." + pfx + "_weight_outer_scale_denominator");
                float den = *reinterpret_cast<const float*>(den_b.data());
                std::vector<float> gs(InklingConfig::NUM_EXPERTS);
                const float* am = reinterpret_cast<const float*>(amax_b.data());
                for (int e = 0; e < InklingConfig::NUM_EXPERTS; ++e) gs[e] = am[e] / den;
                return vec_bytes(gs);
            };
            gpu.add(op + "w13g", pre_scale("w13"));
            gpu.add(op + "w2g", pre_scale("w2"));
        }

        if (is_core) {
            const char* streams[4] = {"attn", "k", "v", "mlp"};
            std::vector<std::vector<uint8_t>> downs, gfs;
            for (int s = 0; s < 4; ++s) {
                std::string cp = lp + "controllers." + streams[s] + ".";
                downs.push_back(loader.read_tensor_vec(cp + "down_weight"));
                gfs.push_back(loader.read_tensor_vec(cp + "gain_weight"));
                gfs.push_back(loader.read_tensor_vec(cp + "forget_weight"));
            }
            gpu.add(op + "cdown", concat_bytes(downs));
            gpu.add(op + "cgf", concat_bytes(gfs));
        }

        if ((i + 1) % 6 == 0 || i == InklingConfig::NUM_LAYERS - 1) {
            std::fprintf(stderr, "[pack] Packed layer %d/%d (gpu=%.2f GiB)\n",
                         i + 1, InklingConfig::NUM_LAYERS,
                         gpu.total_size() / (1024.0 * 1024.0 * 1024.0));
        }
    }

    // 6. DSpark Draft + FP64-folded Markov head
    if (has_draft) {
        std::fprintf(stderr, "[pack] Packing DSpark draft + FP64-folding Markov head...\n");
        gpu.add("D.norm", loader.read_tensor_vec("mtp.norm.weight"));
        gpu.add("D.mask", loader.read_tensor_vec("mtp.mask_embed"));

        // Pre-softmax fuse_weight [4, 4] BF16 -> fuse_alpha [4, 4] FP32
        {
            auto fw_b = loader.read_tensor_vec("mtp.fuse_weight");
            const uint16_t* fw = reinterpret_cast<const uint16_t*>(fw_b.data());
            std::vector<float> alpha(16);
            for (int r = 0; r < 4; ++r) {
                float mx = -1e30f;
                for (int c = 0; c < 4; ++c) mx = std::max(mx, bf16_to_f32(fw[r * 4 + c]));
                float sum = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    alpha[r * 4 + c] = std::exp(bf16_to_f32(fw[r * 4 + c]) - mx);
                    sum += alpha[r * 4 + c];
                }
                for (int c = 0; c < 4; ++c) alpha[r * 4 + c] /= sum;
            }
            gpu.add("D.falpha", vec_bytes(alpha));
        }

        for (int i = 0; i < InklingConfig::DRAFT_LAYERS; ++i) {
            std::string dp = "mtp.layers." + std::to_string(i) + ".";
            std::string op = "D" + std::to_string(i) + ".";
            gpu.add(op + "inorm", loader.read_tensor_vec(dp + "input_layernorm.weight"));
            gpu.add(op + "pnorm", loader.read_tensor_vec(dp + "post_attention_layernorm.weight"));
            gpu.add(op + "dnorm", loader.read_tensor_vec(dp + "dflare_norm.weight"));
            gpu.add(op + "qnorm", loader.read_tensor_vec(dp + "self_attn.q_norm.weight"));
            gpu.add(op + "knorm", loader.read_tensor_vec(dp + "self_attn.k_norm.weight"));
            gpu.add(op + "knormc", loader.read_tensor_vec(dp + "self_attn.k_norm_ctx.weight"));

            auto qkv = concat_bytes({
                loader.read_tensor_vec(dp + "self_attn.q_proj.weight"),
                loader.read_tensor_vec(dp + "self_attn.k_proj.weight"),
                loader.read_tensor_vec(dp + "self_attn.v_proj.weight"),
            });
            add_int8_linear_from_bf16(gpu, op + "qkv",
                                      reinterpret_cast<const uint16_t*>(qkv.data()), 5120, H);

            auto kvc = concat_bytes({
                loader.read_tensor_vec(dp + "self_attn.k_proj_ctx.weight"),
                loader.read_tensor_vec(dp + "self_attn.v_proj_ctx.weight"),
            });
            add_int8_linear_from_bf16(gpu, op + "kvc",
                                      reinterpret_cast<const uint16_t*>(kvc.data()), 2048, H);

            auto oproj = loader.read_tensor_vec(dp + "self_attn.o_proj.weight");
            add_int8_linear_from_bf16(gpu, op + "o",
                                      reinterpret_cast<const uint16_t*>(oproj.data()), H, 3072);

            auto gu = concat_bytes({
                loader.read_tensor_vec(dp + "mlp.gate_proj.weight"),
                loader.read_tensor_vec(dp + "mlp.up_proj.weight"),
            });
            add_int8_linear_from_bf16(gpu, op + "gu",
                                      reinterpret_cast<const uint16_t*>(gu.data()),
                                      2 * InklingConfig::DRAFT_INTER, H);

            auto down = loader.read_tensor_vec(dp + "mlp.down_proj.weight");
            add_int8_linear_from_bf16(gpu, op + "dn",
                                      reinterpret_cast<const uint16_t*>(down.data()),
                                      H, InklingConfig::DRAFT_INTER);
        }

        // Markov head
        gpu.add("D.mdnorm", loader.read_tensor_vec("mtp.markov_head.dflare_norm.weight"));
        {
            // Split rnn_proj.weight [768, 5120] into step [768, 512] and ctx [768, 4608]
            auto rw = loader.read_tensor_vec("mtp.markov_head.rnn_proj.weight");
            const uint16_t* src = reinterpret_cast<const uint16_t*>(rw.data());
            constexpr int ROWS = 3 * InklingConfig::MARKOV_RANK;  // 768
            constexpr int S_COLS = 2 * InklingConfig::MARKOV_RANK; // 512
            constexpr int C_COLS = 2 * H;                          // 4608
            std::vector<uint16_t> w_step(ROWS * S_COLS);
            std::vector<uint16_t> w_ctx(ROWS * C_COLS);
            for (int r = 0; r < ROWS; ++r) {
                std::memcpy(w_step.data() + static_cast<size_t>(r) * S_COLS,
                            src + static_cast<size_t>(r) * (S_COLS + C_COLS),
                            S_COLS * sizeof(uint16_t));
                std::memcpy(w_ctx.data() + static_cast<size_t>(r) * C_COLS,
                            src + static_cast<size_t>(r) * (S_COLS + C_COLS) + S_COLS,
                            C_COLS * sizeof(uint16_t));
            }
            gpu.add("D.rnns", vec_bytes(w_step));
            gpu.add("D.rnnc", vec_bytes(w_ctx));
        }
        {
            auto rb_bf16 = loader.read_tensor_vec("mtp.markov_head.rnn_proj.bias");
            const uint16_t* p = reinterpret_cast<const uint16_t*>(rb_bf16.data());
            std::vector<float> rb_f32(3 * InklingConfig::MARKOV_RANK);
            for (size_t k = 0; k < rb_f32.size(); ++k) rb_f32[k] = bf16_to_f32(p[k]);
            gpu.add("D.rnnb", vec_bytes(rb_f32));
        }
        uva.add("D.mw1", loader.read_tensor_vec("mtp.markov_head.markov_w1.weight"));

        // Fold hidden_out ([2304, 256] + bias [2304]) into lm_head ([201024, 2304]) in FP64!
        auto ho_w_b = loader.read_tensor_vec("mtp.markov_head.hidden_out.weight");
        auto ho_b_b = loader.read_tensor_vec("mtp.markov_head.hidden_out.bias");
        constexpr int R = InklingConfig::MARKOV_RANK;
        std::vector<double> proj(static_cast<size_t>(H) * R);
        std::vector<double> bias(H);
        const uint16_t* ho_w = reinterpret_cast<const uint16_t*>(ho_w_b.data());
        const uint16_t* ho_b = reinterpret_cast<const uint16_t*>(ho_b_b.data());
        for (size_t k = 0; k < proj.size(); ++k) proj[k] = static_cast<double>(bf16_to_f32(ho_w[k]));
        for (int k = 0; k < H; ++k) bias[k] = static_cast<double>(bf16_to_f32(ho_b[k]));

        std::vector<uint8_t> fold_q(static_cast<size_t>(V) * R);
        std::vector<float> fold_s(V);
        std::vector<float> fold_b(V);

        const uint16_t* lm_p = reinterpret_cast<const uint16_t*>(lm_head_bf16.data());
        int n_threads = std::max(1, std::min(16, static_cast<int>(std::thread::hardware_concurrency())));
        std::vector<std::thread> workers;
        for (int t = 0; t < n_threads; ++t) {
            int r0 = (V * t) / n_threads;
            int r1 = (V * (t + 1)) / n_threads;
            workers.emplace_back([&, r0, r1]() {
                std::vector<double> row_out(R);
                for (int r = r0; r < r1; ++r) {
                    const uint16_t* hrow = lm_p + static_cast<size_t>(r) * H;
                    std::fill(row_out.begin(), row_out.end(), 0.0);
                    double b_acc = 0.0;
                    for (int k = 0; k < H; ++k) {
                        double hv = static_cast<double>(bf16_to_f32(hrow[k]));
                        b_acc += hv * bias[k];
                        const double* pk = proj.data() + static_cast<size_t>(k) * R;
                        for (int j = 0; j < R; ++j) row_out[j] += hv * pk[j];
                    }
                    fold_b[r] = static_cast<float>(b_acc);
                    quantize_f64_per_row_int8(row_out.data(), 1, R,
                                              reinterpret_cast<int8_t*>(fold_q.data()) + static_cast<size_t>(r) * R,
                                              fold_s.data() + r);
                }
            });
        }
        for (auto& w : workers) w.join();

        gpu.add("D.fold.q", std::move(fold_q));
        gpu.add("D.fold.s", vec_bytes(fold_s));
        gpu.add("D.fold.b", vec_bytes(fold_b));
    }

    // Write .ibin file atomically via .tmp
    std::vector<IbinEntry> all_entries;
    all_entries.reserve(gpu.entries.size() + uva.entries.size());
    all_entries.insert(all_entries.end(), gpu.entries.begin(), gpu.entries.end());
    all_entries.insert(all_entries.end(), uva.entries.begin(), uva.entries.end());

    uint64_t header_bytes = sizeof(IbinHeader) + all_entries.size() * sizeof(IbinEntry);
    uint64_t data_offset = align_up(header_bytes, 4096);

    IbinHeader hdr{};
    std::memcpy(hdr.magic, IBIN_MAGIC, 8);
    hdr.version = IBIN_VERSION;
    hdr.num_entries = static_cast<uint32_t>(all_entries.size());
    hdr.gpu_arena_bytes = gpu.total_size();
    hdr.host_uva_bytes = uva.total_size();
    hdr.data_offset = data_offset;
    hdr.has_draft = has_draft ? 1u : 0u;

    std::string tmp_path = out_ibin_path + ".tmp";
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        std::fprintf(stderr, "[pack] Failed to open output: %s\n", tmp_path.c_str());
        return false;
    }

    bool ok = write_all(fd, &hdr, sizeof(hdr)) &&
              write_all(fd, all_entries.data(), all_entries.size() * sizeof(IbinEntry));
    if (ok) {
        std::vector<uint8_t> pad(data_offset - header_bytes, 0);
        if (!pad.empty()) ok = write_all(fd, pad.data(), pad.size());
    }
    if (ok) ok = gpu.write_to_fd(fd);
    if (ok) ok = uva.write_to_fd(fd);
    ::close(fd);

    if (!ok) {
        ::unlink(tmp_path.c_str());
        std::fprintf(stderr, "[pack] Write failed for %s\n", out_ibin_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), out_ibin_path.c_str()) != 0) {
        std::fprintf(stderr, "[pack] Rename failed\n");
        return false;
    }

    std::fprintf(stderr, "[pack] SUCCESS: %s (gpu_arena=%.2f GiB, host_uva=%.2f MiB, entries=%u)\n",
                 out_ibin_path.c_str(),
                 hdr.gpu_arena_bytes / (1024.0 * 1024.0 * 1024.0),
                 hdr.host_uva_bytes / (1024.0 * 1024.0),
                 hdr.num_entries);
    return true;
}

bool InklingWeights::load_ibin(const std::string& ibin_path, bool load_draft) {
    int fd = ::open(ibin_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "[weights] Failed to open %s\n", ibin_path.c_str());
        return false;
    }

    IbinHeader hdr{};
    struct stat st{};
    if (!cuda_engines::read_at(fd, &hdr, sizeof(hdr), 0) || ::fstat(fd, &st) != 0 ||
        !valid_ibin_header(hdr, st.st_size)) {
        ::close(fd);
        std::fprintf(stderr, "[weights] Invalid ibin header: %s\n", ibin_path.c_str());
        return false;
    }

    std::vector<IbinEntry> entries(hdr.num_entries);
    if (!cuda_engines::read_at(fd, entries.data(), entries.size() * sizeof(IbinEntry), sizeof(hdr))) {
        ::close(fd);
        return false;
    }

    // Preserve the on-disk arena bases even if a v1 pack interleaves draft
    // and target tensors. Only trim unused tails after validating all lengths.
    IbinTable table;
    uint64_t end[2] = {};
    const bool with_draft = load_draft && hdr.has_draft != 0;
    if (!index_ibin(hdr, entries, with_draft, table, end)) {
        ::close(fd);
        std::fprintf(stderr, "[weights] Invalid ibin directory: %s\n", ibin_path.c_str());
        return false;
    }
    const size_t gpu_bytes = std::min<uint64_t>(hdr.gpu_arena_bytes, align_up(end[0]));
    const size_t host_bytes = std::min<uint64_t>(hdr.host_uva_bytes, align_up(end[1]));
    const uint64_t host_offset = hdr.data_offset + hdr.gpu_arena_bytes;

    void* gpu = nullptr;
    void* host = nullptr;
    if (cudaMalloc(&gpu, gpu_bytes) != cudaSuccess) {
        ::close(fd);
        std::fprintf(stderr, "[weights] cudaMalloc(%.2f GiB) failed\n",
                     gpu_bytes / (1024.0 * 1024.0 * 1024.0));
        return false;
    }
    std::unique_ptr<void, decltype(&cudaFree)> gpu_owner(gpu, &cudaFree);
    if (cudaHostAlloc(&host, host_bytes, cudaHostAllocMapped) != cudaSuccess) {
        ::close(fd);
        std::fprintf(stderr, "[weights] cudaHostAlloc(%.2f MiB) failed\n",
                     host_bytes / (1024.0 * 1024.0));
        return false;
    }
    std::unique_ptr<void, decltype(&cudaFreeHost)> host_owner(host, &cudaFreeHost);

    // The omitted GPU suffix can leave a gap before the host arena.
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    ::posix_fadvise(fd, hdr.data_offset, gpu_bytes, POSIX_FADV_WILLNEED);
    ::posix_fadvise(fd, host_offset, host_bytes, POSIX_FADV_WILLNEED);

    const bool loaded = cuda_engines::load_arenas(fd, {
        {gpu, gpu_bytes, hdr.data_offset, true},
        {host, host_bytes, host_offset, false},
    });
    ::close(fd);
    if (!loaded) return false;

    if (with_draft) {
        const auto& entry = table.at("D.rnns");
        auto* step = reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(gpu) + entry.offset);
        __nv_bfloat16* tiles = nullptr;
        if (cudaMalloc(&tiles, entry.byte_size) != cudaSuccess) return false;
        launch_tile_markov_step(step, tiles, 0);
        const bool ok = cudaGetLastError() == cudaSuccess &&
                        cudaMemcpy(step, tiles, entry.byte_size, cudaMemcpyDeviceToDevice) == cudaSuccess;
        if (cudaFree(tiles) != cudaSuccess || !ok) return false;
    }
    visit_ibin_weights(*this, with_draft, [&](auto*& field, const std::string& name,
                                             size_t, int arena = 0) {
        using Pointer = std::remove_reference_t<decltype(field)>;
        auto* base = static_cast<uint8_t*>(arena == 0 ? gpu : host);
        field = reinterpret_cast<Pointer>(base + table.at(name).offset);
    });
    gpu_arena = gpu_owner.release();
    gpu_arena_bytes = gpu_bytes;
    host_uva_arena = host_owner.release();
    host_uva_bytes = host_bytes;

    return true;
}

namespace {

__global__ void lora_merge_bf16_kernel(__nv_bfloat16* __restrict__ W,
                                       const float* __restrict__ B,
                                       const float* __restrict__ A,
                                       int M, int K, int R, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * K;
    if (idx >= total) return;
    int m = static_cast<int>(idx / K);
    int k = static_cast<int>(idx % K);
    float acc = 0.0f;
    const float* b_row = B + static_cast<size_t>(m) * R;
    for (int r = 0; r < R; ++r) {
        acc = fmaf(b_row[r], A[static_cast<size_t>(r) * K + k], acc);
    }
    float w = __bfloat162float(W[idx]) + scale * acc;
    W[idx] = __float2bfloat16_rn(w);
}

bool read_tensor_f32(const SafetensorsLoader& loader, const TensorMeta& meta, std::vector<float>& out) {
    size_t nelems = 1;
    for (int64_t d : meta.shape) nelems *= static_cast<size_t>(d);
    const size_t width = meta.dtype == DType::F32 ? 4 : 2;
    if (nelems == 0 || nelems > SIZE_MAX / width || meta.byte_size != nelems * width) {
        std::fprintf(stderr, "[lora] Invalid tensor size for %s\n", meta.name.c_str());
        return false;
    }
    out.resize(nelems);
    if (meta.dtype == DType::F32) {
        return loader.read_tensor_bytes(meta, out.data());
    }
    std::vector<uint8_t> raw(meta.byte_size);
    if (!loader.read_tensor_bytes(meta, raw.data())) return false;
    if (meta.dtype == DType::BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < nelems; ++i) out[i] = bf16_to_f32(src[i]);
        return true;
    }
    if (meta.dtype == DType::F16) {
        const __half* src = reinterpret_cast<const __half*>(raw.data());
        for (size_t i = 0; i < nelems; ++i) out[i] = __half2float(src[i]);
        return true;
    }
    std::fprintf(stderr, "[lora] Unsupported tensor dtype for %s\n", meta.name.c_str());
    return false;
}

}  // namespace

bool InklingWeights::apply_lora(const std::string& lora_path, float scale_override) {
    namespace fs = std::filesystem;
    auto t0 = std::chrono::steady_clock::now();

    fs::path p(lora_path);
    fs::path sf_path = fs::is_directory(p) ? (p / "adapter_model.safetensors") : p;
    fs::path cfg_path = sf_path.parent_path() / "adapter_config.json";

    if (!fs::exists(sf_path)) {
        std::fprintf(stderr, "[lora] Adapter safetensors not found: %s\n", sf_path.c_str());
        return false;
    }

    int cfg_r = 0;
    double cfg_alpha = 0.0;
    bool has_alpha = false;
    bool use_rslora = false;
    if (fs::exists(cfg_path)) {
        std::ifstream ifs(cfg_path);
        std::stringstream ss;
        ss << ifs.rdbuf();
        try {
            qwen::JsonValue j = qwen::parse_json(ss.str());
            if (const auto* vr = j.get("r")) cfg_r = static_cast<int>(vr->as_int(0));
            if (const auto* va = j.get("lora_alpha"); va && va->is_number()) {
                cfg_alpha = va->as_double();
                has_alpha = true;
            }
            for (auto key : {"use_dora", "fan_in_fan_out", "lora_bias", "use_qalora", "alpha_pattern"}) {
                if (const auto* opt = j.get(key); opt && (opt->as_bool(false) || !opt->obj_val.empty())) {
                    std::fprintf(stderr, "[lora] Unsupported adapter option %s\n", key);
                    return false;
                }
            }
            if (const auto* vrs = j.get("use_rslora")) use_rslora = vrs->as_bool(false);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[lora] Failed to parse %s: %s\n", cfg_path.c_str(), e.what());
            return false;
        }
    }

    SafetensorsLoader loader;
    try {
        if (!loader.open_single_file(sf_path.string())) {
            std::fprintf(stderr, "[lora] Failed to open %s\n", sf_path.c_str());
            return false;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[lora] Invalid %s: %s\n", sf_path.c_str(), e.what());
        return false;
    }

    struct ProjTarget {
        const char* name;
        int M;
        int K;
        size_t row_off;  // row offset into qkvr_weight, or 0 for wo_ud
        bool is_wo;
    };
    const ProjTarget targets[4] = {
        {"q_proj", InklingConfig::Q_DIM,  InklingConfig::HIDDEN, 0,                                                   false},
        {"k_proj", InklingConfig::KV_DIM, InklingConfig::HIDDEN, static_cast<size_t>(InklingConfig::Q_SIDE_DIM),       false},
        {"v_proj", InklingConfig::KV_DIM, InklingConfig::HIDDEN, static_cast<size_t>(InklingConfig::Q_SIDE_DIM + InklingConfig::KV_DIM), false},
        {"o_proj", InklingConfig::HIDDEN, InklingConfig::Q_DIM,  0,                                                   true},
    };

    struct Buffer {
        std::unique_ptr<float, decltype(&cudaFree)> data{nullptr, &cudaFree};
        size_t capacity = 0;
        bool upload(const std::vector<float>& values) {
            size_t bytes = values.size() * sizeof(float);
            if (bytes > capacity) {
                data.reset();
                float* ptr = nullptr;
                if (cudaMalloc(&ptr, bytes) != cudaSuccess) return false;
                data.reset(ptr);
                capacity = bytes;
            }
            return cudaMemcpy(data.get(), values.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        }
    };
    Buffer d_A, d_B;
    std::vector<float> h_A, h_B;
    int merged_count = 0;

    auto find_pair = [&](int layer_id, const char* proj,
                         const TensorMeta*& meta_A, const TensorMeta*& meta_B) -> bool {
        const std::string L = std::to_string(layer_id);
        const std::string P(proj);
        const std::string prefixes[4] = {
            "base_model.model.model.language_model.layers." + L + ".self_attn." + P + ".linear.",
            "base_model.model.model.language_model.layers." + L + ".self_attn." + P + ".",
            "model.language_model.layers." + L + ".self_attn." + P + ".linear.",
            "model.language_model.layers." + L + ".self_attn." + P + ".",
        };
        for (const auto& pfx : prefixes) {
            const TensorMeta* a = loader.find(pfx + "lora_A.weight");
            const TensorMeta* b = loader.find(pfx + "lora_B.weight");
            if (a && b) {
                meta_A = a;
                meta_B = b;
                return true;
            }
        }
        return false;
    };

    for (int i = 0; i < InklingConfig::NUM_LAYERS; ++i) {
        for (const auto& pt : targets) {
            const TensorMeta* mA = nullptr;
            const TensorMeta* mB = nullptr;
            if (!find_pair(i, pt.name, mA, mB)) continue;
            if (mA->shape.size() != 2 || mB->shape.size() != 2 ||
                mA->shape[0] <= 0 || mA->shape[0] > INT32_MAX ||
                mA->shape[1] != pt.K || mB->shape[0] != pt.M || mA->shape[0] != mB->shape[1]) {
                std::fprintf(stderr, "[lora] Shape mismatch for L%d.%s: A=[%lld,%lld] B=[%lld,%lld] expected M=%d K=%d\n",
                             i, pt.name,
                             mA->shape.size() > 0 ? (long long)mA->shape[0] : -1LL,
                             mA->shape.size() > 1 ? (long long)mA->shape[1] : -1LL,
                             mB->shape.size() > 0 ? (long long)mB->shape[0] : -1LL,
                             mB->shape.size() > 1 ? (long long)mB->shape[1] : -1LL,
                             pt.M, pt.K);
                return false;
            }
            int R = static_cast<int>(mA->shape[0]);
            if (!read_tensor_f32(loader, *mA, h_A) || !read_tensor_f32(loader, *mB, h_B)) {
                return false;
            }
            if (!d_A.upload(h_A) || !d_B.upload(h_B)) {
                std::fprintf(stderr, "[lora] Upload failed for L%d.%s\n", i, pt.name);
                return false;
            }
            // PEFT may use different ranks per projection.
            const double divisor = use_rslora ? std::sqrt(double(R)) : double(R);
            const float scale = scale_override > 0 ? scale_override :
                                has_alpha ? static_cast<float>(cfg_alpha / divisor) : 1.f;
            if (!std::isfinite(scale)) return false;

            __nv_bfloat16* W_dst = pt.is_wo
                ? layers[i].wo_ud
                : (layers[i].qkvr_weight + pt.row_off * static_cast<size_t>(pt.K));
            size_t total = static_cast<size_t>(pt.M) * pt.K;
            int blocks = static_cast<int>((total + 255) / 256);
            lora_merge_bf16_kernel<<<blocks, 256>>>(W_dst, d_B.data.get(), d_A.data.get(), pt.M, pt.K, R, scale);
            if (cudaGetLastError() != cudaSuccess) return false;
            ++merged_count;
        }
    }

    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    if (merged_count == 0 || 2 * size_t(merged_count) != loader.num_tensors()) {
        std::fprintf(stderr, "[lora] Matched %d complete attention pairs among %zu tensors in %s\n",
                     merged_count, loader.num_tensors(), sf_path.c_str());
        return false;
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[lora] Merged %d attention projections from %s (r=%d, alpha=%.1f, scale_override=%.4f) in %.1f ms\n",
                 merged_count, sf_path.c_str(), cfg_r, cfg_alpha, scale_override, ms);
    return true;
}

}  // namespace inkling
