#include "model.hpp"
#include "kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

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

// W4 projections and GQA finish on the same model stream before the
// next user of the workspace. Captured graphs retain the device pointer.
struct W4Dispatch {
    float* workspace;

    void operator()(const ModelWeights& w, const QuantLinear& ql,
                    const __nv_bfloat16* x, __nv_bfloat16* out, int M, cudaStream_t s) const {
        if (w.is_marlin) {
            launch_w4a16_marlin(x, ql.packed, ql.scale, out, M, ql.N, ql.K, s, workspace);
        } else {
            launch_w4a16_linear(x, ql.packed, ql.scale, out, M, ql.N, ql.K, s);
        }
    }
};

inline void dispatch_w8a16(const ModelWeights& w, const QuantLinear& ql,
                           const __nv_bfloat16* x, __nv_bfloat16* out,
                           int M, cudaStream_t s) {
    if (w.is_marlin) {
        launch_w8a16_marlin(x, ql.packed, ql.scale, out, M, ql.N, ql.K, s);
    } else {
        launch_w8a16_linear(x, ql.packed, ql.scale, out, M, ql.N, ql.K, s);
    }
}

size_t common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

}  // namespace

// Per-request layout. Cache keys only enter host-side prefix comparisons.
// Device position pointers are relative to this request, including any cached prefix.
struct QwenEngine::ImagePrefill : ImageTokenLayout {
    const std::vector<PreprocessedImage>* images = nullptr;
    int3* device_positions = nullptr;
    std::vector<__nv_bfloat16*> embeddings;

    ~ImagePrefill() {
        for (auto* p : embeddings)
            if (p) cudaFree(p);
        if (device_positions) cudaFree(device_positions);
    }

    void upload(const VisionEncoder& vision, const std::vector<PreprocessedImage>* inputs, int cached,
                cudaStream_t stream) {
        images = inputs;
        CUDA_CHECK(cudaMalloc(&device_positions, positions.size() * sizeof(int3)));
        CUDA_CHECK(cudaMemcpyAsync(device_positions, positions.data(), positions.size() * sizeof(int3),
                                   cudaMemcpyHostToDevice, stream));
        embeddings.resize(starts.size());
        for (size_t i = 0; i < starts.size(); ++i) {
            const auto& img = images->at(i);
            if (starts[i] + img.num_tokens() <= cached) continue;
            CUDA_CHECK(cudaMalloc(&embeddings[i], size_t(img.num_tokens()) * VisionConfig::TEXT_HIDDEN * 2));
            if (!vision.encode_image(img, embeddings[i], stream))
                throw std::runtime_error("Vision encoder failed");
        }
    }

    const int3* at(int offset) const { return device_positions ? device_positions + offset : nullptr; }

    void splice(__nv_bfloat16* dest, int offset, int count,
                cudaStream_t stream) const {
        for (size_t i = 0; i < starts.size(); ++i) {
            int begin = std::max(offset, starts[i]);
            int end = std::min(offset + count, starts[i] + (*images)[i].num_tokens());
            if (begin >= end) continue;
            constexpr size_t d = VisionConfig::TEXT_HIDDEN;
            CUDA_CHECK(cudaMemcpyAsync(dest + (begin - offset) * d, embeddings[i] + (begin - starts[i]) * d,
                                       (end - begin) * d * 2, cudaMemcpyDeviceToDevice, stream));
        }
    }
};

QwenEngine::~QwenEngine() {
    stop_scheduler();
    clear_prefix_cache();
    free_runtime_buffers();
    if (ckpt_done_ev_) cudaEventDestroy(ckpt_done_ev_);
    if (ckpt_ready_ev_) cudaEventDestroy(ckpt_ready_ev_);
    if (ckpt_stream_) cudaStreamDestroy(ckpt_stream_);
    if (stream_) cudaStreamDestroy(stream_);
}

void* QwenEngine::alloc_dev(size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    engine_allocs_.push_back(p);
    runtime_vram_bytes_ += bytes;
    return p;
}

void QwenEngine::free_runtime_buffers() {
    auto destroy_graph = [](cudaGraphExec_t& g) {
        if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    };
    destroy_graph(graph_t1_);
    destroy_graph(graph_mtp_t1_);
    for (int i = 0; i <= MAX_T_VER; ++i) {
        destroy_graph(graph_ver_greedy_[i]);
        destroy_graph(graph_ver_sample_[i]);
        destroy_graph(graph_ver_reject_mtp_[i]);
        destroy_graph(graph_ver_reject_suf_[i]);
        destroy_graph(graph_mtp_sync_greedy_[i]);
        destroy_graph(graph_mtp_sync_sample_[i]);
    }
    for (int i = 0; i <= MAX_SPEC_K; ++i) {
        destroy_graph(graph_mtp_draft_greedy_[i]);
        destroy_graph(graph_mtp_draft_sample_[i]);
    }
    for (int i = 0; i < (1 << MAX_BATCH_SLOTS); ++i) {
        destroy_graph(graph_batch_exec_[i]);
        for (int bkt = 0; bkt < 2; ++bkt) {
            destroy_graph(graph_batch_spec_exec_[bkt][i]);
            destroy_graph(graph_batch_spec_greedy_[bkt][i]);
        }
    }
    d_pos_batch_ = nullptr;
    d_mtp_batch_toks_ = nullptr;
    d_mtp_batch_pos_ = nullptr;
    d_mtp_batch_hids_ = nullptr;
    d_mtp_batch_probs_ = nullptr;
    d_mtp_batch_dprobs_ = nullptr;
    d_batch_accepted_ = nullptr;
    d_batch_bonus_tok_ = nullptr;
    d_batch_draft_u_ = nullptr;
    d_batch_spec_u_ = nullptr;
    mtp_sample_graph_key_.valid = false;
    ver_sample_graph_key_.valid = false;

    free_host_kv_pool();

    for (void* p : engine_allocs_) {
        if (p) cudaFree(p);
    }
    engine_allocs_.clear();
    k_cache_.clear();
    v_cache_.clear();
    k_cache_i8_.clear();
    v_cache_i8_.clear();
    k_scale_.clear();
    v_scale_.clear();
    conv_state_.clear();
    ssm_state_.clear();
    conv_state_buf_ = nullptr;
    ssm_state_buf_ = nullptr;
    batch_slots_.clear();
    num_batch_slots_ = 1;
    d_conv_raw_in_ = nullptr;
    d_gdn_decay_ = nullptr;
    d_gdn_knorm_ = nullptr;
    d_gdn_delta_ = nullptr;
    kv_blocks_.clear();
    active_blocks_.clear();
    active_tokens_.clear();
    d_block_table_ = nullptr;
    d_kv_layer_ptrs_ = nullptr;
    d_spill_page_ids_ = nullptr;
    mtp_k_cache_ = nullptr;
    mtp_v_cache_ = nullptr;
    mtp_k_cache_i8_ = nullptr;
    mtp_v_cache_i8_ = nullptr;
    mtp_k_scale_ = nullptr;
    mtp_v_scale_ = nullptr;
    d_cur_last_hid_ = nullptr;
    d_q_gate_ = nullptr;
    d_k_in_ = nullptr;
    d_v_in_ = nullptr;
    d_mlp_gate_ = nullptr;
    d_mlp_up_ = nullptr;
    d_mtp_emb_ = nullptr;
    d_mtp_cat_ = nullptr;
    d_mtp_hid_ = nullptr;
    d_mtp_out_ = nullptr;
    d_mtp_logits_ = nullptr;
    d_mtp_probs_f32_ = nullptr;
    d_mtp_tok_in_ = nullptr;
    d_mtp_sync_toks_ = nullptr;
    d_mtp_pos_in_ = nullptr;
    d_mtp_hid_in_ = nullptr;
    d_draft_u_ = nullptr;
    d_draft_probs_ = nullptr;
    d_one_f32_ = nullptr;
    d_spec_u_ = nullptr;
    d_spec_accepted_ = nullptr;
    d_ckpt_conv_stg_ = nullptr;
    d_ckpt_ssm_stg_ = nullptr;
    d_ckpt_hid_stg_ = nullptr;
    reset_suffix_index();
    runtime_vram_bytes_ = 0;
    m_kv_used_.store(0);
    m_kv_total_.store(0);
}

void QwenEngine::destroy_mtp_sample_graphs() {
    for (int i = 0; i <= MAX_SPEC_K; ++i) {
        if (graph_mtp_draft_sample_[i]) {
            cudaGraphExecDestroy(graph_mtp_draft_sample_[i]);
            graph_mtp_draft_sample_[i] = nullptr;
        }
    }
    for (int i = 0; i <= MAX_T_VER; ++i) {
        if (graph_mtp_sync_sample_[i]) {
            cudaGraphExecDestroy(graph_mtp_sync_sample_[i]);
            graph_mtp_sync_sample_[i] = nullptr;
        }
    }
    mtp_sample_graph_key_.valid = false;
}

void QwenEngine::destroy_ver_sample_graphs() {
    for (int i = 0; i <= MAX_T_VER; ++i) {
        if (graph_ver_reject_mtp_[i]) {
            cudaGraphExecDestroy(graph_ver_reject_mtp_[i]);
            graph_ver_reject_mtp_[i] = nullptr;
        }
        if (graph_ver_reject_suf_[i]) {
            cudaGraphExecDestroy(graph_ver_reject_suf_[i]);
            graph_ver_reject_suf_[i] = nullptr;
        }
    }
    ver_sample_graph_key_.valid = false;
}

void QwenEngine::wait_ckpt_inflight() {
    if (ckpt_inflight_ && ckpt_done_ev_) {
        CUDA_CHECK(cudaEventSynchronize(ckpt_done_ev_));
        ckpt_inflight_ = false;
    }
}

void QwenEngine::reset_suffix_index() {
    if (suffix_ht_.size() != SUFFIX_HT_SIZE) {
        suffix_ht_.assign(SUFFIX_HT_SIZE, -1);
    } else if (suffix_indexed_len_ > 0) {
        std::fill(suffix_ht_.begin(), suffix_ht_.end(), -1);
    }
    suffix_indexed_len_ = 0;
}

static inline uint32_t hash5_tokens(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e) {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0xD6E8FEB86659FD93ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(e)) * 0xA0761D6478BD642FULL;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return static_cast<uint32_t>(h);
}

void QwenEngine::update_suffix_index() {
    int len = static_cast<int>(active_tokens_.size());
    if (len < suffix_indexed_len_) {
        reset_suffix_index();
    }
    if (suffix_ht_.size() != SUFFIX_HT_SIZE) {
        suffix_ht_.assign(SUFFIX_HT_SIZE, -1);
        suffix_indexed_len_ = 0;
    }
    if (static_cast<int>(suffix_prev_.size()) < len) {
        suffix_prev_.resize(std::max<size_t>(static_cast<size_t>(len), suffix_prev_.size() * 2 + 1024), -1);
    }
    int start = std::max(4, suffix_indexed_len_);
    const int32_t* t = active_tokens_.data();
    for (int p = start; p < len; ++p) {
        uint32_t b = hash5_tokens(t[p - 4], t[p - 3], t[p - 2], t[p - 1], t[p]) & (SUFFIX_HT_SIZE - 1);
        suffix_prev_[p] = suffix_ht_[b];
        suffix_ht_[b] = p;
    }
    suffix_indexed_len_ = len;
}

void QwenEngine::update_live_kv_gauges() const {
    uint64_t used = 0;
    for (const auto& b : kv_blocks_) {
        if (b.is_active() || b.sealed) ++used;
    }
    m_kv_used_.store(used, std::memory_order_relaxed);
}

EngineMetricsSnapshot QwenEngine::metrics_snapshot() const {
    EngineMetricsSnapshot s;
    s.kv_blocks_used = m_kv_used_.load(std::memory_order_relaxed);
    s.kv_blocks_total = m_kv_total_.load(std::memory_order_relaxed);
    s.host_kv_blocks_used = m_host_kv_used_.load(std::memory_order_relaxed);
    s.host_kv_blocks_total = m_host_kv_total_.load(std::memory_order_relaxed);
    s.host_kv_spills_total = m_host_spills_.load(std::memory_order_relaxed);
    s.host_kv_restores_total = m_host_restores_.load(std::memory_order_relaxed);
    s.prefix_queries_total = m_prefix_queries_.load(std::memory_order_relaxed);
    s.prefix_hits_total = m_prefix_hits_.load(std::memory_order_relaxed);
    s.gen_tokens_live = m_gen_tokens_live_.load(std::memory_order_relaxed);
    s.draft_proposed_total = m_draft_proposed_.load(std::memory_order_relaxed);
    s.draft_accepted_total = m_draft_accepted_.load(std::memory_order_relaxed);
    for (int i = 0; i < 8; ++i) {
        s.draft_proposed_pos[i] = m_draft_prop_pos_[i].load(std::memory_order_relaxed);
        s.draft_accepted_pos[i] = m_draft_acc_pos_[i].load(std::memory_order_relaxed);
    }
    s.spec_suffix_steps_total = m_suffix_steps_.load(std::memory_order_relaxed);
    s.spec_suffix_accepted_total = m_suffix_accepted_.load(std::memory_order_relaxed);
    s.reasoning_budget_hits_total = m_reasoning_budget_hits_.load(std::memory_order_relaxed);
    return s;
}

void QwenEngine::clear_prefix_cache() {
    wait_ckpt_inflight();
    for (auto& ck : prefix_checkpoints_) {
        if (ck.conv_host) cudaFreeHost(ck.conv_host);
        if (ck.ssm_host) cudaFreeHost(ck.ssm_host);
        if (ck.last_hid_host) cudaFreeHost(ck.last_hid_host);
    }
    prefix_checkpoints_.clear();
    for (auto& blk : kv_blocks_) {
        blk.sealed = false;
        blk.epoch++;
        if (!blk.is_active()) blk.last_used_tick = 0;
    }
    for (auto& hs : host_slots_) {
        hs.occupied = false;
        hs.last_used_tick = 0;
        hs.epoch++;
    }
    m_host_kv_used_.store(0, std::memory_order_relaxed);
    update_live_kv_gauges();
}

void QwenEngine::init_host_kv_pool() {
    free_host_kv_pool();
    if (host_kv_gb_ <= 0.0 || kv_layers_count_ <= 0) return;
    size_t per_layer = (kv_type_ == KvCacheType::WHT4) ? 16640ULL
                     : (kv_type_ == KvCacheType::INT8) ? 33024ULL
                                                       : 65536ULL;
    host_kv_page_bytes_ = static_cast<size_t>(kv_layers_count_) * per_layer;
    size_t budget_bytes = static_cast<size_t>(host_kv_gb_ * double(1ULL << 30));
    host_kv_max_slots_ = budget_bytes / host_kv_page_bytes_;
    if (host_kv_max_slots_ == 0) return;
    CUDA_CHECK(cudaHostAlloc(&host_spill_stage_, MAX_SPILL_BATCH * host_kv_page_bytes_, cudaHostAllocDefault));
    m_host_kv_total_.store(host_kv_max_slots_, std::memory_order_relaxed);
    std::fprintf(stderr, "Host-RAM KV spill configured: %.2f GiB max (%zu pages x %.2f KiB/page, lazy slabs)\n",
                 host_kv_gb_, host_kv_max_slots_, host_kv_page_bytes_ / 1024.0);
}

void QwenEngine::free_host_kv_pool() {
    for (uint8_t* slab : host_kv_slabs_) {
        if (slab) cudaFreeHost(slab);
    }
    host_kv_slabs_.clear();
    host_slots_.clear();
    if (host_spill_stage_) {
        cudaFreeHost(host_spill_stage_);
        host_spill_stage_ = nullptr;
    }
    host_kv_max_slots_ = 0;
    host_kv_page_bytes_ = 0;
    m_host_kv_used_.store(0, std::memory_order_relaxed);
    m_host_kv_total_.store(0, std::memory_order_relaxed);
}

uint8_t* QwenEngine::host_slot_ptr(int32_t slot) {
    size_t slab_idx = static_cast<size_t>(slot) / host_kv_slab_pages_;
    size_t in_slab = static_cast<size_t>(slot) % host_kv_slab_pages_;
    return host_kv_slabs_[slab_idx] + in_slab * host_kv_page_bytes_;
}

int32_t QwenEngine::alloc_host_kv_slot() {
    for (size_t i = 0; i < host_slots_.size(); ++i) {
        if (!host_slots_[i].occupied) {
            host_slots_[i].occupied = true;
            host_slots_[i].epoch++;
            host_slots_[i].last_used_tick = ++lru_clock_;
            m_host_kv_used_.fetch_add(1, std::memory_order_relaxed);
            return static_cast<int32_t>(i);
        }
    }
    if (host_slots_.size() < host_kv_max_slots_) {
        size_t add_pages = std::min(host_kv_slab_pages_, host_kv_max_slots_ - host_slots_.size());
        uint8_t* slab = nullptr;
        cudaError_t err = cudaHostAlloc(&slab, add_pages * host_kv_page_bytes_, cudaHostAllocDefault);
        if (err == cudaSuccess && slab != nullptr) {
            host_kv_slabs_.push_back(slab);
            size_t base = host_slots_.size();
            host_slots_.resize(base + add_pages);
            host_slots_[base].occupied = true;
            host_slots_[base].epoch++;
            host_slots_[base].last_used_tick = ++lru_clock_;
            m_host_kv_used_.fetch_add(1, std::memory_order_relaxed);
            return static_cast<int32_t>(base);
        }
        if (slab) cudaFreeHost(slab);
        // Stop further slab expansion if host pinned RAM is full
        host_kv_max_slots_ = host_slots_.size();
    }
    // A nested spill must leave every page of an in-progress restore intact.
    int32_t vic = -1;
    int64_t best = std::numeric_limits<int64_t>::max();
    for (size_t i = 0; i < host_slots_.size(); ++i) {
        if (host_slots_[i].last_used_tick < best) {
            best = host_slots_[i].last_used_tick;
            vic = static_cast<int32_t>(i);
        }
    }
    if (vic < 0) return -1;
    host_slots_[vic].epoch++;
    host_slots_[vic].occupied = true;
    host_slots_[vic].last_used_tick = ++lru_clock_;
    return vic;
}

bool QwenEngine::alloc_runtime_buffers(bool need_mtp_buffers) {
    clear_prefix_cache();
    free_runtime_buffers();
    init_kernel_attributes();
    if (!stream_) CUDA_CHECK(cudaStreamCreate(&stream_));
    if (!ckpt_stream_) CUDA_CHECK(cudaStreamCreateWithFlags(&ckpt_stream_, cudaStreamNonBlocking));
    if (!ckpt_ready_ev_) CUDA_CHECK(cudaEventCreateWithFlags(&ckpt_ready_ev_, cudaEventDisableTiming));
    if (!ckpt_done_ev_) CUDA_CHECK(cudaEventCreateWithFlags(&ckpt_done_ev_, cudaEventDisableTiming));

    think_close_toks_ = tok_.encode("\n</think>\n\n", true);
    num_kv_blocks_ = (max_ctx_ + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
    int kv_slots = num_kv_blocks_ * KV_BLOCK_SIZE;
    kv_blocks_.resize(num_kv_blocks_);
    d_block_table_ = static_cast<int32_t*>(alloc_dev(num_kv_blocks_ * sizeof(int32_t)));
    m_kv_total_.store(static_cast<uint64_t>(num_kv_blocks_), std::memory_order_relaxed);

    bool has_mtp = (need_mtp_buffers && w_.mtp.loaded);
    kv_layers_count_ = ModelConfig::NUM_FULL + (has_mtp ? 1 : 0);
    std::vector<KvLayerDevPtrs> layer_ptrs(kv_layers_count_);

    // Full attention paged KV cache: 16 layers (+ 1 MTP if loaded)
    if (kv_type_ == KvCacheType::INT8 || kv_type_ == KvCacheType::WHT4) {
        size_t vec_bytes = (kv_type_ == KvCacheType::WHT4) ? 128ULL : 256ULL;
        size_t kv_i8_bytes = static_cast<size_t>(kv_slots) * 4 * vec_bytes;
        size_t kv_sc_bytes = static_cast<size_t>(kv_slots) * 4 * sizeof(uint16_t);
        k_cache_i8_.resize(ModelConfig::NUM_FULL);
        v_cache_i8_.resize(ModelConfig::NUM_FULL);
        k_scale_.resize(ModelConfig::NUM_FULL);
        v_scale_.resize(ModelConfig::NUM_FULL);
        for (int i = 0; i < ModelConfig::NUM_FULL; ++i) {
            k_cache_i8_[i] = static_cast<int8_t*>(alloc_dev(kv_i8_bytes));
            v_cache_i8_[i] = static_cast<int8_t*>(alloc_dev(kv_i8_bytes));
            k_scale_[i] = static_cast<uint16_t*>(alloc_dev(kv_sc_bytes));
            v_scale_[i] = static_cast<uint16_t*>(alloc_dev(kv_sc_bytes));
            layer_ptrs[i] = {k_cache_i8_[i], v_cache_i8_[i], k_scale_[i], v_scale_[i]};
        }
    } else {
        size_t kv_layer_bytes = static_cast<size_t>(kv_slots) * 4 * 256 * sizeof(__nv_bfloat16);
        k_cache_.resize(ModelConfig::NUM_FULL);
        v_cache_.resize(ModelConfig::NUM_FULL);
        for (int i = 0; i < ModelConfig::NUM_FULL; ++i) {
            k_cache_[i] = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
            v_cache_[i] = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
            layer_ptrs[i] = {k_cache_[i], v_cache_[i], nullptr, nullptr};
        }
    }

    // GDN States (48 layers): single contiguous arenas for conv and ssm
    constexpr size_t conv_elems = 10240ULL * 3;
    constexpr size_t ssm_elems = 48ULL * 128 * 128;
    conv_state_buf_ = static_cast<__nv_bfloat16*>(alloc_dev(ModelConfig::NUM_LINEAR * conv_elems * sizeof(__nv_bfloat16)));
    ssm_state_buf_ = static_cast<float*>(alloc_dev(ModelConfig::NUM_LINEAR * ssm_elems * sizeof(float)));
    conv_state_.resize(ModelConfig::NUM_LINEAR);
    ssm_state_.resize(ModelConfig::NUM_LINEAR);
    for (int i = 0; i < ModelConfig::NUM_LINEAR; ++i) {
        conv_state_[i] = conv_state_buf_ + static_cast<size_t>(i) * conv_elems;
        ssm_state_[i] = ssm_state_buf_ + static_cast<size_t>(i) * ssm_elems;
    }

    // Compact speculative buffers (~19.6 MiB total; replaces conv_hist_ + 576 MiB ssm_hist_)
    d_conv_raw_in_ = static_cast<__nv_bfloat16*>(alloc_dev(ModelConfig::NUM_LINEAR * 8ULL * 10240 * sizeof(__nv_bfloat16)));
    d_gdn_decay_ = static_cast<float*>(alloc_dev(ModelConfig::NUM_LINEAR * 8ULL * 48 * sizeof(float)));
    d_gdn_knorm_ = static_cast<float*>(alloc_dev(ModelConfig::NUM_LINEAR * 8ULL * 16 * 128 * sizeof(float)));
    d_gdn_delta_ = static_cast<float*>(alloc_dev(ModelConfig::NUM_LINEAR * 8ULL * 48 * 128 * sizeof(float)));

    // Scratch buffers
    bool need_unfused_attn_mlp = !w_.has_fused_qkv || (has_mtp && !w_.mtp.has_fused);
    d_tok_ids_ = static_cast<int32_t*>(alloc_dev(MAX_CHUNK * sizeof(int32_t)));
    d_pos_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
    d_rope_delta_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
    d_x_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
    d_norm_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
    d_last_hid_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
    d_cur_last_hid_ = static_cast<__nv_bfloat16*>(alloc_dev(5120ULL * sizeof(__nv_bfloat16)));

    d_lin_qkvz_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 16384ULL * sizeof(__nv_bfloat16)));
    if (!w_.has_fused_qkv) {
        d_lin_qkv_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 10240ULL * sizeof(__nv_bfloat16)));
        d_lin_z_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 6144ULL * sizeof(__nv_bfloat16)));
    }
    d_lin_a_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 48ULL * sizeof(__nv_bfloat16)));
    d_lin_b_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 48ULL * sizeof(__nv_bfloat16)));
    d_lin_core_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 6144ULL * sizeof(__nv_bfloat16)));
    d_attn_out_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 6144ULL * sizeof(__nv_bfloat16)));
    d_proj_out_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));

    d_full_qkv_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 14336ULL * sizeof(__nv_bfloat16)));
    if (need_unfused_attn_mlp) {
        d_q_gate_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 12288ULL * sizeof(__nv_bfloat16)));
        d_k_in_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 1024ULL * sizeof(__nv_bfloat16)));
        d_v_in_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 1024ULL * sizeof(__nv_bfloat16)));
    }
    d_q_rot_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 6144ULL * sizeof(__nv_bfloat16)));
    d_gate_rot_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 6144ULL * sizeof(__nv_bfloat16)));
    constexpr size_t gqa_floats = MAX_T_VER * 24 * 32 * 258;
    static_assert(gqa_floats >= MARLIN_W4_WORKSPACE_FLOATS);
    d_gqa_split_ = static_cast<float*>(alloc_dev(gqa_floats * sizeof(float)));

    // Short GDN batches prepare 4,192 floats per step before the MLP.
    static_assert(MAX_T_VER * 4192 * sizeof(float) <= MAX_CHUNK * 34816 * sizeof(__nv_bfloat16));
    d_mlp_gate_up_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 34816ULL * sizeof(__nv_bfloat16)));
    if (need_unfused_attn_mlp) {
        d_mlp_gate_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 17408ULL * sizeof(__nv_bfloat16)));
        d_mlp_up_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 17408ULL * sizeof(__nv_bfloat16)));
    }
    d_mlp_act_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 17408ULL * sizeof(__nv_bfloat16)));

    d_logits_ = static_cast<__nv_bfloat16*>(alloc_dev(static_cast<size_t>(MAX_BATCH_SPEC_ROWS) * ModelConfig::VOCAB_SIZE * sizeof(__nv_bfloat16)));
    d_logits_f32_ = static_cast<float*>(alloc_dev(ModelConfig::VOCAB_SIZE * sizeof(float)));
    d_argmax_out_ = static_cast<int32_t*>(alloc_dev(MAX_BATCH_SPEC_ROWS * sizeof(int32_t)));
    d_argmax_vals_ = static_cast<float*>(alloc_dev(MAX_BATCH_SPEC_ROWS * 256 * sizeof(float)));
    d_argmax_idxs_ = static_cast<int32_t*>(alloc_dev(MAX_BATCH_SPEC_ROWS * 256 * sizeof(int32_t)));
    d_probs_f32_ = static_cast<float*>(alloc_dev(static_cast<size_t>(MAX_T_VER) * ModelConfig::VOCAB_SIZE * sizeof(float)));
    d_residual_row_ = static_cast<float*>(alloc_dev(ModelConfig::VOCAB_SIZE * sizeof(float)));
    d_sample_scratch_ = static_cast<float*>(alloc_dev(static_cast<size_t>(MAX_T_VER) * 16384 * sizeof(float)));
    d_sample_tok_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
    d_sample_prob_ = static_cast<float*>(alloc_dev(sizeof(float)));
    d_ver_p_ = static_cast<float*>(alloc_dev(MAX_SPEC_K * sizeof(float)));
    d_spec_u_ = static_cast<float*>(alloc_dev((MAX_SPEC_K + 1) * sizeof(float)));
    d_spec_accepted_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
    d_seen_toks_ = static_cast<int32_t*>(alloc_dev(ModelConfig::VOCAB_SIZE * sizeof(int32_t)));
    if (prefix_cache_slots_ > 0) {
        d_ckpt_conv_stg_ = static_cast<__nv_bfloat16*>(alloc_dev(ModelConfig::NUM_LINEAR * 10240ULL * 3 * sizeof(__nv_bfloat16)));
        d_ckpt_ssm_stg_ = static_cast<float*>(alloc_dev(ModelConfig::NUM_LINEAR * 48ULL * 128 * 128 * sizeof(float)));
        d_ckpt_hid_stg_ = static_cast<__nv_bfloat16*>(alloc_dev(5120ULL * sizeof(__nv_bfloat16)));
    }
    seen_mask_.assign(ModelConfig::VOCAB_SIZE, 0);
    unique_seen_toks_.clear();

    if (has_mtp) {
        if (kv_type_ == KvCacheType::INT8 || kv_type_ == KvCacheType::WHT4) {
            size_t vec_bytes = (kv_type_ == KvCacheType::WHT4) ? 128ULL : 256ULL;
            size_t kv_i8_bytes = static_cast<size_t>(kv_slots) * 4 * vec_bytes;
            size_t kv_sc_bytes = static_cast<size_t>(kv_slots) * 4 * sizeof(uint16_t);
            mtp_k_cache_i8_ = static_cast<int8_t*>(alloc_dev(kv_i8_bytes));
            mtp_v_cache_i8_ = static_cast<int8_t*>(alloc_dev(kv_i8_bytes));
            mtp_k_scale_ = static_cast<uint16_t*>(alloc_dev(kv_sc_bytes));
            mtp_v_scale_ = static_cast<uint16_t*>(alloc_dev(kv_sc_bytes));
            layer_ptrs[ModelConfig::NUM_FULL] = {mtp_k_cache_i8_, mtp_v_cache_i8_, mtp_k_scale_, mtp_v_scale_};
        } else {
            size_t kv_layer_bytes = static_cast<size_t>(kv_slots) * 4 * 256 * sizeof(__nv_bfloat16);
            mtp_k_cache_ = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
            mtp_v_cache_ = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
            layer_ptrs[ModelConfig::NUM_FULL] = {mtp_k_cache_, mtp_v_cache_, nullptr, nullptr};
        }
        d_mtp_emb_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_cat_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 10240ULL * sizeof(__nv_bfloat16)));
        d_mtp_hid_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_out_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_logits_ = static_cast<__nv_bfloat16*>(alloc_dev(static_cast<size_t>(MAX_BATCH_SLOTS) * ModelConfig::MTP_DRAFT_VOCAB * sizeof(__nv_bfloat16)));
        d_mtp_probs_f32_ = static_cast<float*>(alloc_dev(static_cast<size_t>(MAX_SPEC_K) * ModelConfig::MTP_DRAFT_VOCAB * sizeof(float)));
        d_mtp_batch_toks_ = static_cast<int32_t*>(alloc_dev(MAX_BATCH_SLOTS * sizeof(int32_t)));
        d_mtp_batch_pos_ = static_cast<int32_t*>(alloc_dev(MAX_BATCH_SLOTS * sizeof(int32_t)));
        d_mtp_batch_hids_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_BATCH_SLOTS * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_batch_probs_ = static_cast<float*>(alloc_dev(static_cast<size_t>(MAX_BATCH_SLOTS) * MAX_BATCH_SPEC_K * ModelConfig::MTP_DRAFT_VOCAB * sizeof(float)));
        d_mtp_batch_dprobs_ = static_cast<float*>(alloc_dev(static_cast<size_t>(MAX_BATCH_SLOTS) * MAX_BATCH_SPEC_K * sizeof(float)));
        d_batch_accepted_ = static_cast<int32_t*>(alloc_dev(MAX_BATCH_SLOTS * sizeof(int32_t)));
        d_batch_bonus_tok_ = static_cast<int32_t*>(alloc_dev(MAX_BATCH_SLOTS * sizeof(int32_t)));
        d_batch_draft_u_ = static_cast<float*>(alloc_dev(static_cast<size_t>(MAX_BATCH_SLOTS) * MAX_BATCH_SPEC_K * sizeof(float)));
        d_batch_spec_u_ = static_cast<float*>(alloc_dev(static_cast<size_t>(MAX_BATCH_SLOTS) * (MAX_BATCH_SPEC_K + 1) * sizeof(float)));
        d_mtp_tok_in_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
        d_mtp_sync_toks_ = static_cast<int32_t*>(alloc_dev(MAX_T_VER * sizeof(int32_t)));
        d_mtp_pos_in_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
        d_mtp_hid_in_ = static_cast<__nv_bfloat16*>(alloc_dev(5120ULL * sizeof(__nv_bfloat16)));
        d_draft_u_ = static_cast<float*>(alloc_dev(MAX_T_VER * sizeof(float)));
        d_draft_probs_ = static_cast<float*>(alloc_dev(MAX_SPEC_K * sizeof(float)));
        d_one_f32_ = static_cast<float*>(alloc_dev(sizeof(float)));
        float one = 1.0f;
        CUDA_CHECK(cudaMemcpy(d_one_f32_, &one, sizeof(float), cudaMemcpyHostToDevice));
    }

    d_kv_layer_ptrs_ = static_cast<KvLayerDevPtrs*>(alloc_dev(kv_layers_count_ * sizeof(KvLayerDevPtrs)));
    CUDA_CHECK(cudaMemcpy(d_kv_layer_ptrs_, layer_ptrs.data(),
                          kv_layers_count_ * sizeof(KvLayerDevPtrs), cudaMemcpyHostToDevice));
    d_spill_page_ids_ = static_cast<int32_t*>(alloc_dev(MAX_SPILL_BATCH * sizeof(int32_t)));
    init_host_kv_pool();

    // Allocate extra continuous-batching GDN/block-table/spec-rollback slots (slot 0 aliases existing arenas)
    batch_slots_.clear();
    {
        BatchSlotArena s0;
        s0.conv_buf = conv_state_buf_;
        s0.ssm_buf = ssm_state_buf_;
        s0.d_block_table = d_block_table_;
        s0.d_last_hid = d_cur_last_hid_;
        s0.d_conv_raw_in = d_conv_raw_in_;
        s0.d_gdn_decay = d_gdn_decay_;
        s0.d_gdn_knorm = d_gdn_knorm_;
        s0.d_gdn_delta = d_gdn_delta_;
        s0.conv_state = conv_state_;
        s0.ssm_state = ssm_state_;
        batch_slots_.push_back(std::move(s0));
    }
    {
        constexpr size_t conv_bytes = ModelConfig::NUM_LINEAR * 10240ULL * 3 * sizeof(__nv_bfloat16);
        constexpr size_t ssm_bytes = ModelConfig::NUM_LINEAR * 48ULL * 128 * 128 * sizeof(float);
        constexpr size_t hid_bytes = 5120ULL * sizeof(__nv_bfloat16);
        constexpr size_t raw_bytes = ModelConfig::NUM_LINEAR * 8ULL * 10240 * sizeof(__nv_bfloat16);
        constexpr size_t dec_bytes = ModelConfig::NUM_LINEAR * 8ULL * 48 * sizeof(float);
        constexpr size_t kn_bytes = ModelConfig::NUM_LINEAR * 8ULL * 16 * 128 * sizeof(float);
        constexpr size_t dt_bytes = ModelConfig::NUM_LINEAR * 8ULL * 48 * 128 * sizeof(float);
        size_t tbl_bytes = static_cast<size_t>(num_kv_blocks_) * sizeof(int32_t);
        size_t slot_bytes = conv_bytes + ssm_bytes + tbl_bytes + hid_bytes +
                            raw_bytes + dec_bytes + kn_bytes + dt_bytes;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        constexpr size_t headroom = 512ULL * 1024 * 1024;
        for (int s = 1; s < MAX_BATCH_SLOTS; ++s) {
            if (free_b < slot_bytes + headroom) break;
            BatchSlotArena sa;
            sa.conv_buf = static_cast<__nv_bfloat16*>(alloc_dev(conv_bytes));
            sa.ssm_buf = static_cast<float*>(alloc_dev(ssm_bytes));
            sa.d_block_table = static_cast<int32_t*>(alloc_dev(tbl_bytes));
            sa.d_last_hid = static_cast<__nv_bfloat16*>(alloc_dev(hid_bytes));
            sa.d_conv_raw_in = static_cast<__nv_bfloat16*>(alloc_dev(raw_bytes));
            sa.d_gdn_decay = static_cast<float*>(alloc_dev(dec_bytes));
            sa.d_gdn_knorm = static_cast<float*>(alloc_dev(kn_bytes));
            sa.d_gdn_delta = static_cast<float*>(alloc_dev(dt_bytes));
            sa.conv_state.resize(ModelConfig::NUM_LINEAR);
            sa.ssm_state.resize(ModelConfig::NUM_LINEAR);
            for (int i = 0; i < ModelConfig::NUM_LINEAR; ++i) {
                sa.conv_state[i] = sa.conv_buf + static_cast<size_t>(i) * (10240ULL * 3);
                sa.ssm_state[i] = sa.ssm_buf + static_cast<size_t>(i) * (48ULL * 128 * 128);
            }
            CUDA_CHECK(cudaMemset(sa.conv_buf, 0, conv_bytes));
            CUDA_CHECK(cudaMemset(sa.ssm_buf, 0, ssm_bytes));
            batch_slots_.push_back(std::move(sa));
            free_b -= slot_bytes;
        }
        num_batch_slots_ = static_cast<int>(batch_slots_.size());
        d_pos_batch_ = static_cast<int32_t*>(alloc_dev(MAX_BATCH_SLOTS * sizeof(int32_t)));
    }

    reset_state();
    std::fprintf(stderr, "Allocated runtime buffers (ctx=%d, blocks=%d, kv=%s, prefix_slots=%d, batch_slots=%d, runtime VRAM=%.2f GiB)\n",
                 max_ctx_, num_kv_blocks_, kv_cache_type_name(kv_type_),
                 prefix_cache_slots_, num_batch_slots_, runtime_vram_bytes_ / double(1ULL << 30));
    return true;
}

bool QwenEngine::init_from_safetensors(const std::string& model_dir, int max_ctx,
                                       bool embed_uva, bool load_mtp,
                                       KvCacheType kv_type, int prefix_cache_slots,
                                       double host_kv_gb) {
    max_ctx_ = max_ctx;
    kv_type_ = kv_type;
    prefix_cache_slots_ = std::max(0, prefix_cache_slots);
    host_kv_gb_ = std::max(0.0, host_kv_gb);
    if (!tok_.load_from_json_file(model_dir + "/tokenizer.json")) {
        std::fprintf(stderr, "Failed to load tokenizer.json from %s\n", model_dir.c_str());
        return false;
    }
    if (!w_.load_from_safetensors(model_dir, embed_uva, load_mtp)) {
        return false;
    }
    return alloc_runtime_buffers(load_mtp);
}

bool QwenEngine::init_from_qbin(const std::string& qbin_path, int max_ctx,
                                bool embed_uva, bool load_mtp,
                                KvCacheType kv_type, int prefix_cache_slots,
                                double host_kv_gb) {
    max_ctx_ = max_ctx;
    kv_type_ = kv_type;
    prefix_cache_slots_ = std::max(0, prefix_cache_slots);
    host_kv_gb_ = std::max(0.0, host_kv_gb);
    std::vector<uint8_t> tok_blob;
    if (!w_.load_from_qbin(qbin_path, embed_uva, load_mtp, tok_blob)) {
        return false;
    }
    if (!tok_.load_from_binary(tok_blob.data(), tok_blob.size())) {
        std::fprintf(stderr, "Failed to deserialize tokenizer from .qbin\n");
        return false;
    }
    return alloc_runtime_buffers(load_mtp);
}

void QwenEngine::clear_active_block_flags() {
    for (int32_t b : active_blocks_) {
        if (b >= 0 && b < num_kv_blocks_ && kv_blocks_[b].ref_count > 0) {
            kv_blocks_[b].ref_count--;
        }
    }
    active_blocks_.clear();
}

bool QwenEngine::spill_coldest_vram_blocks_to_host(int max_pages) {
    if (host_kv_max_slots_ == 0 || host_spill_stage_ == nullptr || kv_layers_count_ <= 0) return false;
    std::vector<std::pair<int64_t, int32_t>> cands;
    for (int i = 0; i < num_kv_blocks_; ++i) {
        if (!kv_blocks_[i].is_active() && kv_blocks_[i].sealed) {
            cands.emplace_back(kv_blocks_[i].last_used_tick, i);
        }
    }
    if (cands.empty()) return false;
    std::sort(cands.begin(), cands.end());

    // Only spill blocks actually referenced by at least one live checkpoint; unreferenced sealed blocks can be freed directly
    std::vector<int32_t> to_spill;
    to_spill.reserve(std::min<int>(max_pages, MAX_SPILL_BATCH));
    for (const auto& [tick, bid] : cands) {
        (void)tick;
        uint64_t ep = kv_blocks_[bid].epoch;
        bool referenced = false;
        for (const auto& ck : prefix_checkpoints_) {
            for (size_t j = 0; j < ck.block_ids.size(); ++j) {
                if (ck.block_ids[j] == bid && ck.block_epochs[j] == ep) {
                    referenced = true;
                    break;
                }
            }
            if (referenced) break;
        }
        if (!referenced) {
            kv_blocks_[bid].sealed = false;
            kv_blocks_[bid].epoch++;
            kv_blocks_[bid].last_used_tick = 0;
            continue;
        }
        to_spill.push_back(bid);
        if (static_cast<int>(to_spill.size()) >= std::min(max_pages, MAX_SPILL_BATCH)) break;
    }

    if (to_spill.empty()) return true;  // Freed unreferenced sealed blocks!

    int n = static_cast<int>(to_spill.size());
    CUDA_CHECK(cudaMemcpyAsync(d_spill_page_ids_, to_spill.data(),
                               static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    uint8_t* d_stg = reinterpret_cast<uint8_t*>(d_mlp_gate_up_);
    if (kv_type_ == KvCacheType::WHT4) {
        launch_transfer_kv_pages_wht4(d_kv_layer_ptrs_, kv_layers_count_, d_spill_page_ids_, n, d_stg, true, stream_);
    } else if (kv_type_ == KvCacheType::INT8) {
        launch_transfer_kv_pages_kv8(d_kv_layer_ptrs_, kv_layers_count_, d_spill_page_ids_, n, d_stg, true, stream_);
    } else {
        launch_transfer_kv_pages_bf16(d_kv_layer_ptrs_, kv_layers_count_, d_spill_page_ids_, n, d_stg, true, stream_);
    }
    CUDA_CHECK(cudaMemcpyAsync(host_spill_stage_, d_stg,
                               static_cast<size_t>(n) * host_kv_page_bytes_, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    for (int idx = 0; idx < n; ++idx) {
        int32_t vram_bid = to_spill[idx];
        uint64_t old_ep = kv_blocks_[vram_bid].epoch;
        int32_t hslot = alloc_host_kv_slot();
        if (hslot >= 0) {
            std::memcpy(host_slot_ptr(hslot),
                        host_spill_stage_ + static_cast<size_t>(idx) * host_kv_page_bytes_,
                        host_kv_page_bytes_);
            uint64_t h_ep = host_slots_[hslot].epoch;
            for (auto& ck : prefix_checkpoints_) {
                for (size_t j = 0; j < ck.block_ids.size(); ++j) {
                    if (ck.block_ids[j] == vram_bid && ck.block_epochs[j] == old_ep) {
                        ck.block_ids[j] = -1 - hslot;
                        ck.block_epochs[j] = h_ep;
                    }
                }
            }
            m_host_spills_.fetch_add(1, std::memory_order_relaxed);
        }
        kv_blocks_[vram_bid].sealed = false;
        kv_blocks_[vram_bid].epoch++;
        kv_blocks_[vram_bid].last_used_tick = 0;
    }
    prune_invalid_checkpoints();
    update_live_kv_gauges();
    return true;
}

QwenEngine::PrefixCheckpoint* QwenEngine::find_prefix_ckpt(uint64_t id) {
    if (id == 0) return nullptr;
    for (auto& ck : prefix_checkpoints_) {
        if (ck.id == id) return &ck;
    }
    return nullptr;
}

QwenEngine::PrefixCheckpoint* QwenEngine::acquire_prefix_blocks(
    uint64_t ckpt_id, std::vector<int32_t>& blocks) {
    PrefixCheckpoint* cp = find_prefix_ckpt(ckpt_id);
    if (!cp) return nullptr;
    struct Pending { size_t pos_idx; int32_t hslot; uint64_t h_ep; int64_t tick; };
    std::vector<Pending> missing;
    auto acquired = cp->block_ids;
    for (size_t j = 0; j < acquired.size(); ++j) {
        int32_t b = acquired[j];
        if (b >= 0) {
            if (b >= num_kv_blocks_ || kv_blocks_[b].epoch != cp->block_epochs[j]) return nullptr;
        } else {
            int32_t hslot = -1 - b;
            if (static_cast<size_t>(hslot) >= host_slots_.size()) return nullptr;
            const auto& hs = host_slots_[hslot];
            if (!hs.occupied || hs.epoch != cp->block_epochs[j]) return nullptr;
            missing.push_back({j, hslot, hs.epoch, hs.last_used_tick});
        }
    }

    if (!blocks.empty()) release_slot_blocks(blocks);
    cp->lru_tick = ++lru_clock_;
    // The resident pins and alloc_kv_block's initial references become the
    // caller's ownership. A failed allocation must release both kinds.
    for (int32_t b : acquired) {
        if (b < 0) continue;
        kv_blocks_[b].ref_count++;
        kv_blocks_[b].sealed = true;
        kv_blocks_[b].last_used_tick = cp->lru_tick;
    }
    if (missing.empty()) {
        blocks.swap(acquired);
        return cp;
    }
    struct Rollback {
        QwenEngine& engine;
        std::vector<int32_t>& pages;
        const std::vector<Pending>& pending;
        ~Rollback() {
            if (pages.empty()) return;
            engine.release_slot_blocks(pages);
            for (const auto& p : pending) {
                auto& hs = engine.host_slots_[p.hslot];
                if (hs.occupied && hs.epoch == p.h_ep) hs.last_used_tick = p.tick;
            }
        }
    } rollback{*this, acquired, missing};
    for (const auto& m : missing) {
        host_slots_[m.hslot].last_used_tick = std::numeric_limits<int64_t>::max();
    }

    size_t off = 0;
    while (off < missing.size()) {
        int n = static_cast<int>(std::min<size_t>(MAX_SPILL_BATCH, missing.size() - off));
        std::vector<int32_t> dst_vram(n);
        // Phase 1: allocate all VRAM destinations BEFORE touching host_spill_stage_,
        // since alloc_kv_block() may spill cold blocks through host_spill_stage_.
        for (int i = 0; i < n; ++i) {
            dst_vram[i] = alloc_kv_block();
            acquired[missing[off + i].pos_idx] = dst_vram[i];
        }
        // Phase 2: copy host pages into the staging buffer after nested spills complete.
        for (int i = 0; i < n; ++i) {
            std::memcpy(host_spill_stage_ + static_cast<size_t>(i) * host_kv_page_bytes_,
                        host_slot_ptr(missing[off + i].hslot),
                        host_kv_page_bytes_);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_spill_page_ids_, dst_vram.data(),
                                   static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        uint8_t* d_stg = reinterpret_cast<uint8_t*>(d_mlp_gate_up_);
        CUDA_CHECK(cudaMemcpyAsync(d_stg, host_spill_stage_,
                                   static_cast<size_t>(n) * host_kv_page_bytes_, cudaMemcpyHostToDevice, stream_));
        if (kv_type_ == KvCacheType::WHT4) {
            launch_transfer_kv_pages_wht4(d_kv_layer_ptrs_, kv_layers_count_, d_spill_page_ids_, n, d_stg, false, stream_);
        } else if (kv_type_ == KvCacheType::INT8) {
            launch_transfer_kv_pages_kv8(d_kv_layer_ptrs_, kv_layers_count_, d_spill_page_ids_, n, d_stg, false, stream_);
        } else {
            launch_transfer_kv_pages_bf16(d_kv_layer_ptrs_, kv_layers_count_, d_spill_page_ids_, n, d_stg, false, stream_);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        for (int i = 0; i < n; ++i) {
            int32_t hs = missing[off + i].hslot;
            uint64_t old_hep = missing[off + i].h_ep;
            int32_t vbid = dst_vram[i];
            kv_blocks_[vbid].sealed = true;
            uint64_t vep = kv_blocks_[vbid].epoch;
            for (auto& ck : prefix_checkpoints_) {
                for (size_t j = 0; j < ck.block_ids.size(); ++j) {
                    if (ck.block_ids[j] == -1 - hs && ck.block_epochs[j] == old_hep) {
                        ck.block_ids[j] = vbid;
                        ck.block_epochs[j] = vep;
                    }
                }
            }
            if (hs >= 0 && static_cast<size_t>(hs) < host_slots_.size() &&
                host_slots_[hs].occupied && host_slots_[hs].epoch == old_hep) {
                host_slots_[hs].occupied = false;
                host_slots_[hs].epoch++;
                host_slots_[hs].last_used_tick = 0;
                m_host_kv_used_.fetch_sub(1, std::memory_order_relaxed);
            }
            m_host_restores_.fetch_add(1, std::memory_order_relaxed);
        }
        off += n;
    }
    // Nested spills can prune checkpoints and move the vector's elements.
    cp = find_prefix_ckpt(ckpt_id);
    if (!cp) return nullptr;
    blocks.swap(acquired);
    return cp;
}

int32_t QwenEngine::alloc_kv_block(int32_t replacing) {
    auto find_unsealed_or_free = [&]() -> int32_t {
        int32_t victim = -1;
        int64_t best_tick = std::numeric_limits<int64_t>::max();
        for (int i = 0; i < num_kv_blocks_; ++i) {
            if (kv_blocks_[i].is_active()) continue;
            if (kv_blocks_[i].last_used_tick == 0) return i;
            if (!kv_blocks_[i].sealed && kv_blocks_[i].last_used_tick < best_tick) {
                best_tick = kv_blocks_[i].last_used_tick;
                victim = i;
            }
        }
        return victim;
    };

    int32_t victim = find_unsealed_or_free();
    if (victim < 0 && host_kv_max_slots_ > 0) {
        if (spill_coldest_vram_blocks_to_host(MAX_SPILL_BATCH)) {
            victim = find_unsealed_or_free();
        }
    }
    if (victim < 0) {
        int64_t best_tick = std::numeric_limits<int64_t>::max();
        for (int i = 0; i < num_kv_blocks_; ++i) {
            if (kv_blocks_[i].is_active()) continue;
            if (kv_blocks_[i].last_used_tick < best_tick) {
                best_tick = kv_blocks_[i].last_used_tick;
                victim = i;
            }
        }
    }
    // At exact capacity there is no free page for a temporary copy.
    // A sole owner can keep its bytes and invalidate detached snapshots
    // by changing the epoch. Never overwrite another live owner's page.
    if (victim < 0 && replacing >= 0 && kv_blocks_[replacing].ref_count == 1)
        victim = replacing;
    if (victim < 0) {
        throw std::runtime_error("KV block pool exhausted");
    }
    kv_blocks_[victim].epoch++;
    kv_blocks_[victim].sealed = false;
    kv_blocks_[victim].ref_count = 1;
    kv_blocks_[victim].last_used_tick = ++lru_clock_;
    update_live_kv_gauges();
    return victim;
}

void QwenEngine::copy_kv_page_dev(int32_t src_blk, int32_t dst_blk) {
    if (kv_type_ == KvCacheType::INT8 || kv_type_ == KvCacheType::WHT4) {
        size_t vec_bytes = (kv_type_ == KvCacheType::WHT4) ? 128ULL : 256ULL;
        size_t page_bytes = KV_BLOCK_SIZE * 4ULL * vec_bytes;
        constexpr size_t sc_bytes = KV_BLOCK_SIZE * 4ULL * sizeof(uint16_t);
        size_t p_off_s = static_cast<size_t>(src_blk) * page_bytes;
        size_t p_off_d = static_cast<size_t>(dst_blk) * page_bytes;
        size_t s_off_s = static_cast<size_t>(src_blk) * sc_bytes;
        size_t s_off_d = static_cast<size_t>(dst_blk) * sc_bytes;
        for (int i = 0; i < ModelConfig::NUM_FULL; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(k_cache_i8_[i] + p_off_d, k_cache_i8_[i] + p_off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(v_cache_i8_[i] + p_off_d, v_cache_i8_[i] + p_off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(k_scale_[i] + s_off_d / 2, k_scale_[i] + s_off_s / 2, sc_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(v_scale_[i] + s_off_d / 2, v_scale_[i] + s_off_s / 2, sc_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
        if (mtp_k_cache_i8_) {
            CUDA_CHECK(cudaMemcpyAsync(mtp_k_cache_i8_ + p_off_d, mtp_k_cache_i8_ + p_off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(mtp_v_cache_i8_ + p_off_d, mtp_v_cache_i8_ + p_off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(mtp_k_scale_ + s_off_d / 2, mtp_k_scale_ + s_off_s / 2, sc_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(mtp_v_scale_ + s_off_d / 2, mtp_v_scale_ + s_off_s / 2, sc_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    } else {
        constexpr size_t page_elems = KV_BLOCK_SIZE * 4ULL * 256ULL;
        constexpr size_t page_bytes = page_elems * sizeof(__nv_bfloat16);
        size_t off_s = static_cast<size_t>(src_blk) * page_elems;
        size_t off_d = static_cast<size_t>(dst_blk) * page_elems;
        for (int i = 0; i < ModelConfig::NUM_FULL; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(k_cache_[i] + off_d, k_cache_[i] + off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(v_cache_[i] + off_d, v_cache_[i] + off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
        if (mtp_k_cache_) {
            CUDA_CHECK(cudaMemcpyAsync(mtp_k_cache_ + off_d, mtp_k_cache_ + off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(mtp_v_cache_ + off_d, mtp_v_cache_ + off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    }
}

void QwenEngine::sync_block_table_range(int first_lb, int end_lb) {
    if (first_lb >= end_lb) return;
    CUDA_CHECK(cudaMemcpyAsync(d_block_table_ + first_lb,
                               active_blocks_.data() + first_lb,
                               static_cast<size_t>(end_lb - first_lb) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
}

void QwenEngine::ensure_blocks_writable(int pos_start, int count, bool include_mtp_prev) {
    if (count <= 0) return;
    int min_pos = (include_mtp_prev && pos_start > 0) ? (pos_start - 1) : pos_start;
    int first_lb = min_pos >> 4;
    int last_lb = (pos_start + count - 1) >> 4;
    if (last_lb >= num_kv_blocks_) {
        throw std::runtime_error("Context length exceeded KV block pool");
    }

    int dirty_begin = -1;
    int dirty_end = -1;
    auto mark_dirty = [&](int lb) {
        if (dirty_begin < 0 || lb < dirty_begin) dirty_begin = lb;
        if (lb + 1 > dirty_end) dirty_end = lb + 1;
    };

    while (static_cast<int>(active_blocks_.size()) <= last_lb) {
        int lb = static_cast<int>(active_blocks_.size());
        int32_t nb = alloc_kv_block();
        active_blocks_.push_back(nb);
        mark_dirty(lb);
    }

    for (int lb = first_lb; lb <= last_lb; ++lb) {
        int32_t cur_b = active_blocks_[lb];
        if (kv_blocks_[cur_b].sealed || kv_blocks_[cur_b].ref_count > 1) {
            int32_t new_b = alloc_kv_block(cur_b);
            if (new_b != cur_b) {
                copy_kv_page_dev(cur_b, new_b);
                kv_blocks_[cur_b].ref_count--;
            }
            active_blocks_[lb] = new_b;
            mark_dirty(lb);
        }
    }

    if (dirty_begin >= 0) {
        sync_block_table_range(dirty_begin, dirty_end);
        prune_invalid_checkpoints();
    }
}

bool QwenEngine::load_dflash2(const std::string& path) {
    if (!dflash2_.load(path, MAX_CHUNK)) return false;
    d_df_taps_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5ULL * 5120 * 2));
    num_batch_slots_ = 1;
    return true;
}

void QwenEngine::reset_state() {
    if (dflash2_.loaded()) dflash2_.reset(stream_);
    live_rope_delta_ = 0;
    CUDA_CHECK(cudaMemsetAsync(d_rope_delta_, 0, sizeof(int32_t), stream_));
    cur_pos_ = 0;
    mtp_pos_ = 0;
    mtp_kv_valid_len_ = 0;
    mtp_last_synced_tok_ = -1;
    active_tokens_.clear();
    reset_suffix_index();
    clear_active_block_flags();
    for (int32_t id : unique_seen_toks_) {
        if (id >= 0 && id < ModelConfig::VOCAB_SIZE) seen_mask_[id] = 0;
    }
    unique_seen_toks_.clear();
    CUDA_CHECK(cudaMemsetAsync(conv_state_buf_, 0,
                               ModelConfig::NUM_LINEAR * 10240ULL * 3 * sizeof(__nv_bfloat16), stream_));
    CUDA_CHECK(cudaMemsetAsync(ssm_state_buf_, 0,
                               ModelConfig::NUM_LINEAR * 48ULL * 128 * 128 * sizeof(float), stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    update_live_kv_gauges();
}

void QwenEngine::mark_seen_token(int32_t tok) {
    if (tok < 0 || tok >= ModelConfig::VOCAB_SIZE) return;
    if (!seen_mask_[tok]) {
        seen_mask_[tok] = 1;
        // Every set bit must be listed so that the next reset clears it.
        unique_seen_toks_.push_back(tok);
    }
}

void QwenEngine::sync_seen_tokens_from_prefix(const std::vector<int32_t>& prefix) {
    for (int32_t id : unique_seen_toks_) {
        if (id >= 0 && id < ModelConfig::VOCAB_SIZE) seen_mask_[id] = 0;
    }
    unique_seen_toks_.clear();
    for (int32_t id : prefix) mark_seen_token(id < 0 ? VisionConfig::PAD : id);
}

void QwenEngine::upload_new_seen_tokens(int& uploaded_count) {
    int total = static_cast<int>(unique_seen_toks_.size());
    if (total <= uploaded_count) return;
    CUDA_CHECK(cudaMemcpyAsync(d_seen_toks_ + uploaded_count,
                               unique_seen_toks_.data() + uploaded_count,
                               (total - uploaded_count) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    uploaded_count = total;
}

void QwenEngine::prune_invalid_checkpoints() {
    wait_ckpt_inflight();
    for (size_t i = 0; i < prefix_checkpoints_.size();) {
        const auto& ck = prefix_checkpoints_[i];
        bool ok = !ck.block_ids.empty() && (ck.block_ids.size() == ck.block_epochs.size());
        for (size_t j = 0; ok && j < ck.block_ids.size(); ++j) {
            int32_t bid = ck.block_ids[j];
            if (bid >= 0) {
                if (bid >= num_kv_blocks_ || kv_blocks_[bid].epoch != ck.block_epochs[j]) {
                    ok = false;
                }
            } else {
                size_t hs = static_cast<size_t>(-1 - bid);
                if (hs >= host_slots_.size() || !host_slots_[hs].occupied ||
                    host_slots_[hs].epoch != ck.block_epochs[j]) {
                    ok = false;
                }
            }
        }
        if (!ok) {
            if (prefix_checkpoints_[i].conv_host) cudaFreeHost(prefix_checkpoints_[i].conv_host);
            if (prefix_checkpoints_[i].ssm_host) cudaFreeHost(prefix_checkpoints_[i].ssm_host);
            if (prefix_checkpoints_[i].last_hid_host) cudaFreeHost(prefix_checkpoints_[i].last_hid_host);
            prefix_checkpoints_[i] = std::move(prefix_checkpoints_.back());
            prefix_checkpoints_.pop_back();
        } else {
            ++i;
        }
    }
}

void QwenEngine::save_prefix_checkpoint(const std::vector<int32_t>& tokens_prefix, bool has_mtp_kv,
                                        bool pinned_keep) {
    if (prefix_cache_slots_ <= 0 || tokens_prefix.empty()) return;
    int need_blocks = static_cast<int>((tokens_prefix.size() + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE);
    if (need_blocks > static_cast<int>(active_blocks_.size())) return;

    int64_t tick = ++lru_clock_;
    std::vector<int32_t> bids(active_blocks_.begin(), active_blocks_.begin() + need_blocks);
    std::vector<uint64_t> bepochs(need_blocks);
    for (int i = 0; i < need_blocks; ++i) {
        kv_blocks_[bids[i]].sealed = true;
        kv_blocks_[bids[i]].last_used_tick = tick;
        bepochs[i] = kv_blocks_[bids[i]].epoch;
    }
    update_live_kv_gauges();

    // An equal token key can come from a different prefill. Reuse the
    // activation snapshot only if it still describes these exact KV pages.
    int reuse_idx = -1;
    for (size_t i = 0; i < prefix_checkpoints_.size(); ++i) {
        auto& ck = prefix_checkpoints_[i];
        if (ck.tokens != tokens_prefix) continue;
        pinned_keep = pinned_keep || ck.pinned_keep;
        if (ck.block_ids == bids && ck.block_epochs == bepochs &&
            ck.rope_delta == live_rope_delta_ &&
            (!dflash2_.loaded() || ck.dflash_rings.size() == dflash2_.ring_bytes())) {
            ck.lru_tick = tick;
            ck.has_mtp_kv = has_mtp_kv;
            ck.pinned_keep = pinned_keep;
            return;
        }
        reuse_idx = static_cast<int>(i);
        break;
    }

    // Reuse an existing non-pinned session-tip checkpoint if this extends it cleanly
    if (reuse_idx < 0 && !pinned_keep) {
        for (size_t i = 0; i < prefix_checkpoints_.size(); ++i) {
            const auto& ck = prefix_checkpoints_[i];
            if (!ck.pinned_keep &&
                ck.tokens.size() < tokens_prefix.size() &&
                tokens_prefix.size() - ck.tokens.size() < 4096 &&
                std::equal(ck.tokens.begin(), ck.tokens.end(), tokens_prefix.begin())) {
                if (reuse_idx < 0 || ck.tokens.size() > prefix_checkpoints_[reuse_idx].tokens.size()) {
                    reuse_idx = static_cast<int>(i);
                }
            }
        }
    }

    constexpr size_t conv_bytes = ModelConfig::NUM_LINEAR * 10240ULL * 3 * sizeof(__nv_bfloat16);
    constexpr size_t ssm_bytes = ModelConfig::NUM_LINEAR * 48ULL * 128 * 128 * sizeof(float);
    PrefixCheckpoint ck;
    ck.id = next_ckpt_id_++;
    if (reuse_idx >= 0) {
        ck.conv_host = prefix_checkpoints_[reuse_idx].conv_host;
        ck.ssm_host = prefix_checkpoints_[reuse_idx].ssm_host;
        ck.last_hid_host = prefix_checkpoints_[reuse_idx].last_hid_host;
        prefix_checkpoints_.erase(prefix_checkpoints_.begin() + reuse_idx);
    } else if (static_cast<int>(prefix_checkpoints_.size()) >= prefix_cache_slots_) {
        // Respect pinned_keep: evict oldest non-pinned checkpoint first; only evict pinned if all are pinned
        int vic = -1;
        for (size_t i = 0; i < prefix_checkpoints_.size(); ++i) {
            if (!prefix_checkpoints_[i].pinned_keep) {
                if (vic < 0 || prefix_checkpoints_[i].lru_tick < prefix_checkpoints_[vic].lru_tick) {
                    vic = static_cast<int>(i);
                }
            }
        }
        if (vic < 0) {
            vic = 0;
            for (size_t i = 1; i < prefix_checkpoints_.size(); ++i) {
                if (prefix_checkpoints_[i].lru_tick < prefix_checkpoints_[vic].lru_tick) {
                    vic = static_cast<int>(i);
                }
            }
        }
        wait_ckpt_inflight();
        ck.conv_host = prefix_checkpoints_[vic].conv_host;
        ck.ssm_host = prefix_checkpoints_[vic].ssm_host;
        ck.last_hid_host = prefix_checkpoints_[vic].last_hid_host;
        prefix_checkpoints_.erase(prefix_checkpoints_.begin() + vic);
    } else {
        CUDA_CHECK(cudaHostAlloc(&ck.conv_host, conv_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&ck.ssm_host, ssm_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&ck.last_hid_host, 5120ULL * sizeof(__nv_bfloat16), cudaHostAllocDefault));
    }

    if (dflash2_.loaded()) {
        ck.dflash_rings.resize(dflash2_.ring_bytes());
        dflash2_.snapshot_rings(ck.dflash_rings.data(), cudaMemcpyDeviceToHost, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    ck.tokens = tokens_prefix;
    ck.block_ids = std::move(bids);
    ck.block_epochs = std::move(bepochs);
    ck.lru_tick = tick;
    ck.rope_delta = live_rope_delta_;
    ck.has_mtp_kv = has_mtp_kv;
    ck.pinned_keep = pinned_keep;
    if (d_ckpt_conv_stg_ && d_ckpt_ssm_stg_ && d_ckpt_hid_stg_ && ckpt_stream_) {
        // Overlap 147 MiB PCIe D2H with next prefill chunk via fast D2D snapshot + async ckpt_stream_
        wait_ckpt_inflight();
        CUDA_CHECK(cudaMemcpyAsync(d_ckpt_conv_stg_, conv_state_buf_, conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_ckpt_ssm_stg_, ssm_state_buf_, ssm_bytes, cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_ckpt_hid_stg_, d_cur_last_hid_, 5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaEventRecord(ckpt_ready_ev_, stream_));
        CUDA_CHECK(cudaStreamWaitEvent(ckpt_stream_, ckpt_ready_ev_, 0));
        CUDA_CHECK(cudaMemcpyAsync(ck.conv_host, d_ckpt_conv_stg_, conv_bytes, cudaMemcpyDeviceToHost, ckpt_stream_));
        CUDA_CHECK(cudaMemcpyAsync(ck.ssm_host, d_ckpt_ssm_stg_, ssm_bytes, cudaMemcpyDeviceToHost, ckpt_stream_));
        CUDA_CHECK(cudaMemcpyAsync(ck.last_hid_host, d_ckpt_hid_stg_, 5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, ckpt_stream_));
        CUDA_CHECK(cudaEventRecord(ckpt_done_ev_, ckpt_stream_));
        ckpt_inflight_ = true;
    } else {
        CUDA_CHECK(cudaMemcpyAsync(ck.conv_host, conv_state_buf_, conv_bytes, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(ck.ssm_host, ssm_state_buf_, ssm_bytes, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(ck.last_hid_host, d_cur_last_hid_, 5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    prefix_checkpoints_.push_back(std::move(ck));
}

void QwenEngine::restore_prefix_checkpoint(uint64_t ckpt_id) try {
    wait_ckpt_inflight();
    PrefixCheckpoint* cp = acquire_prefix_blocks(ckpt_id, active_blocks_);
    if (!cp) {
        reset_state();
        return;
    }
    if (dflash2_.loaded()) {
        if (cp->dflash_rings.size() != dflash2_.ring_bytes()) {
            reset_state();
            return;
        }
        dflash2_.restore_rings(cp->dflash_rings.data(), cudaMemcpyHostToDevice, stream_);
    }

    constexpr size_t conv_bytes = ModelConfig::NUM_LINEAR * 10240ULL * 3 * sizeof(__nv_bfloat16);
    constexpr size_t ssm_bytes = ModelConfig::NUM_LINEAR * 48ULL * 128 * 128 * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(conv_state_buf_, cp->conv_host, conv_bytes, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(ssm_state_buf_, cp->ssm_host, ssm_bytes, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_, cp->last_hid_host, 5120ULL * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream_));

    sync_block_table_range(0, static_cast<int>(active_blocks_.size()));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    update_live_kv_gauges();

    cur_pos_ = static_cast<int>(cp->tokens.size());
    live_rope_delta_ = cp->rope_delta;
    active_tokens_ = cp->tokens;
    reset_suffix_index();
    mtp_kv_valid_len_ = cp->has_mtp_kv ? std::max(0, cur_pos_ - 1) : 0;
    mtp_last_synced_tok_ = -1;
} catch (...) {
    // Acquisition can release the previous pages before exhausting the
    // pool. The next request must not see their old key as a live hit.
    reset_state();
    throw;
}

void QwenEngine::run_target_layers(int T, int pos_start, bool use_d_pos, bool save_compact, const int3* positions) {
    const W4Dispatch dispatch_w4a16{d_gqa_split_};
    const int32_t* d_pos_arg = use_d_pos ? d_pos_ : nullptr;
    int kv_hint = use_d_pos ? max_ctx_ : (pos_start + T);

    int lin_idx = 0;
    int full_idx = 0;

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        const LayerWeights& lw = w_.layers[l];
        if (l == 0) {
            launch_gemma_rmsnorm(d_x_, lw.input_norm, d_norm_, T, 5120, ModelConfig::RMS_EPS, stream_);
        } else {
            launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, lw.input_norm, d_norm_, T, 5120, ModelConfig::RMS_EPS, stream_);
        }

        if (dflash2_.loaded()) {
            int tap = dflash2_.tap_slot_for_layer(l);
            if (tap >= 0) {
                CUDA_CHECK(cudaMemcpy2DAsync(d_df_taps_ + tap * 5120ULL, 5 * 5120 * 2,
                    d_x_, 5120 * 2, 5120 * 2, T, cudaMemcpyDeviceToDevice, stream_));
            }
        }
        if (!lw.is_full) {
            const auto& lin = lw.lin;
            __nv_bfloat16* c_raw = save_compact ? (d_conv_raw_in_ + lin_idx * 8ULL * 10240) : nullptr;
            float* c_dec = save_compact ? (d_gdn_decay_ + lin_idx * 8ULL * 48) : nullptr;
            float* c_kn = save_compact ? (d_gdn_knorm_ + lin_idx * 8ULL * 16 * 128) : nullptr;
            float* c_dt = save_compact ? (d_gdn_delta_ + lin_idx * 8ULL * 48 * 128) : nullptr;

            __nv_bfloat16* qkv_ptr = nullptr;
            const __nv_bfloat16* z_ptr = nullptr;
            int qkv_stride = 10240;
            int z_stride = 6144;
            if (w_.has_fused_qkv) {
                dispatch_w4a16(w_, lin.in_proj_qkvz, d_norm_, d_lin_qkvz_, T, stream_);
                qkv_ptr = d_lin_qkvz_;
                z_ptr = d_lin_qkvz_ + 10240;
                qkv_stride = 16384;
                z_stride = 16384;
            } else {
                dispatch_w4a16(w_, lin.in_proj_qkv, d_norm_, d_lin_qkv_, T, stream_);
                dispatch_w4a16(w_, lin.in_proj_z, d_norm_, d_lin_z_, T, stream_);
                qkv_ptr = d_lin_qkv_;
                z_ptr = d_lin_z_;
            }
            launch_gdn_projections(d_norm_, lin.in_proj_a, lin.in_proj_b, d_lin_a_, d_lin_b_, T, stream_);

            launch_causal_conv1d_silu(qkv_ptr, conv_state_[lin_idx], lin.conv1d_w,
                                      T, c_raw, stream_, qkv_stride);
            if (T >= 32 && !save_compact) {
                launch_gated_deltanet_chunkwise(
                    qkv_ptr, d_lin_a_, d_lin_b_, lin.A_log, lin.dt_bias,
                    ssm_state_[lin_idx], d_lin_core_, T, qkv_stride,
                    d_mlp_gate_up_, stream_);
            } else {
                launch_gated_deltanet_recurrent(
                    qkv_ptr, d_lin_a_, d_lin_b_, lin.A_log, lin.dt_bias,
                    ssm_state_[lin_idx], d_lin_core_, T, c_dec, c_kn, c_dt,
                    stream_, qkv_stride, reinterpret_cast<float*>(d_mlp_gate_up_));
            }
            launch_rmsnorm_gated_silu(d_lin_core_, z_ptr, lin.norm_w, d_attn_out_,
                                      T, 48, 128, ModelConfig::RMS_EPS, stream_, z_stride);
            dispatch_w4a16(w_, lin.out_proj, d_attn_out_, d_proj_out_, T, stream_);
            ++lin_idx;
        } else {
            const auto& fa = lw.full;
            const __nv_bfloat16* qg_ptr = nullptr;
            const __nv_bfloat16* k_ptr = nullptr;
            const __nv_bfloat16* v_ptr = nullptr;
            int qg_stride = 12288;
            int kv_stride = 1024;
            if (w_.has_fused_qkv) {
                dispatch_w4a16(w_, fa.qkv_proj, d_norm_, d_full_qkv_, T, stream_);
                qg_ptr = d_full_qkv_;
                k_ptr = d_full_qkv_ + 12288;
                v_ptr = d_full_qkv_ + 13312;
                qg_stride = 14336;
                kv_stride = 14336;
            } else {
                dispatch_w4a16(w_, fa.q_proj, d_norm_, d_q_gate_, T, stream_);
                dispatch_w4a16(w_, fa.k_proj, d_norm_, d_k_in_, T, stream_);
                dispatch_w4a16(w_, fa.v_proj, d_norm_, d_v_in_, T, stream_);
                qg_ptr = d_q_gate_;
                k_ptr = d_k_in_;
                v_ptr = d_v_in_;
            }

            if (kv_type_ == KvCacheType::WHT4) {
                launch_qk_norm_rope_split_gate_wht4(
                    qg_ptr, k_ptr, v_ptr, fa.q_norm_w, fa.k_norm_w, d_pos_arg, pos_start, T,
                    d_q_rot_, d_gate_rot_,
                    reinterpret_cast<uint8_t*>(k_cache_i8_[full_idx]),
                    reinterpret_cast<uint8_t*>(v_cache_i8_[full_idx]),
                    k_scale_[full_idx], v_scale_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                    qg_stride, kv_stride, d_block_table_, positions, d_rope_delta_);
                launch_gqa_attention_gated_wht4(
                    d_q_rot_, d_gate_rot_,
                    reinterpret_cast<const uint8_t*>(k_cache_i8_[full_idx]),
                    reinterpret_cast<const uint8_t*>(v_cache_i8_[full_idx]),
                    k_scale_[full_idx], v_scale_[full_idx],
                    d_pos_arg, pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_,
                    d_block_table_);
            } else if (kv_type_ == KvCacheType::INT8) {
                launch_qk_norm_rope_split_gate_kv8(
                    qg_ptr, k_ptr, v_ptr, fa.q_norm_w, fa.k_norm_w, d_pos_arg, pos_start, T,
                    d_q_rot_, d_gate_rot_, k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                    k_scale_[full_idx], v_scale_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                    qg_stride, kv_stride, d_block_table_, positions, d_rope_delta_);
                launch_gqa_attention_gated_kv8(
                    d_q_rot_, d_gate_rot_, k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                    k_scale_[full_idx], v_scale_[full_idx],
                    d_pos_arg, pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_,
                    d_block_table_);
            } else {
                launch_qk_norm_rope_split_gate(
                    qg_ptr, k_ptr, v_ptr, fa.q_norm_w, fa.k_norm_w, d_pos_arg, pos_start, T,
                    d_q_rot_, d_gate_rot_, k_cache_[full_idx], v_cache_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                    qg_stride, kv_stride, d_block_table_, positions, d_rope_delta_);
                launch_gqa_attention_gated(
                    d_q_rot_, d_gate_rot_, k_cache_[full_idx], v_cache_[full_idx],
                    d_pos_arg, pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_,
                    d_block_table_);
            }
            dispatch_w4a16(w_, fa.o_proj, d_attn_out_, d_proj_out_, T, stream_);
            ++full_idx;
        }

        launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, lw.post_norm, d_norm_,
                                       T, 5120, ModelConfig::RMS_EPS, stream_);

        if (w_.has_fused_qkv) {
            dispatch_w4a16(w_, lw.gate_up_proj, d_norm_, d_mlp_gate_up_, T, stream_);
            launch_swiglu_split(d_mlp_gate_up_, d_mlp_act_, T, 17408, stream_);
        } else {
            dispatch_w4a16(w_, lw.gate_proj, d_norm_, d_mlp_gate_, T, stream_);
            dispatch_w4a16(w_, lw.up_proj, d_norm_, d_mlp_up_, T, stream_);
            launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, T * 17408, stream_);
        }
        dispatch_w4a16(w_, lw.down_proj, d_mlp_act_, d_proj_out_, T, stream_);
    }

    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, w_.final_norm, d_last_hid_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);
}

void QwenEngine::run_target_t1_graph() {
    if (!graph_t1_) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        launch_embed_lookup_w8(d_tok_ids_, 1, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers(1, 0, true, false);
        dispatch_w8a16(w_, w_.lm_head, d_last_hid_, d_logits_, 1, stream_);
        launch_argmax_bf16(d_logits_, 1, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                           d_argmax_vals_, d_argmax_idxs_, stream_);
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_t1_, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
    }
    CUDA_CHECK(cudaGraphLaunch(graph_t1_, stream_));
    if (dflash2_.loaded()) dflash2_.commit_taps(d_df_taps_, 1, cur_pos_, stream_);
}

void QwenEngine::run_target_ver_graph(int T_ver, bool greedy) {
    cudaGraphExec_t& ge = greedy ? graph_ver_greedy_[T_ver] : graph_ver_sample_[T_ver];
    if (!ge) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        launch_embed_lookup_w8(d_tok_ids_, T_ver, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers(T_ver, 0, /*use_d_pos=*/true, /*save_compact=*/true);
        dispatch_w8a16(w_, w_.lm_head, d_last_hid_, d_logits_, T_ver, stream_);
        if (greedy) {
            launch_argmax_bf16(d_logits_, T_ver, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                               d_argmax_vals_, d_argmax_idxs_, stream_);
        }
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&ge, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
    }
    CUDA_CHECK(cudaGraphLaunch(ge, stream_));
}

void QwenEngine::run_ver_reject_sample_graph(int T_ver, bool is_suffix, const GenParams& params) {
    SampleGraphKey key{true, 1.0f / params.temperature, params.top_k, params.top_p, params.min_p};
    if (!(ver_sample_graph_key_ == key)) {
        destroy_ver_sample_graphs();
        ver_sample_graph_key_ = key;
    }
    cudaGraphExec_t& ge = is_suffix ? graph_ver_reject_suf_[T_ver] : graph_ver_reject_mtp_[T_ver];
    if (!ge) {
        int K_eff = T_ver - 1;
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        launch_softmax_probs_bf16(d_logits_, d_probs_f32_, T_ver, ModelConfig::VOCAB_SIZE,
                                  key.inv_temp, key.min_p, d_sample_scratch_, stream_);
        if (key.top_p < 0.9999f || (key.top_k > 0 && key.top_k < ModelConfig::VOCAB_SIZE)) {
            launch_topk_topp_filter_probs(d_probs_f32_, T_ver, ModelConfig::VOCAB_SIZE,
                                          key.top_k, key.top_p, d_sample_scratch_, stream_);
        }
        launch_spec_accept_decide(d_probs_f32_, d_tok_ids_ + 1,
                                  is_suffix ? nullptr : d_draft_probs_,
                                  d_spec_u_, K_eff, ModelConfig::VOCAB_SIZE,
                                  is_suffix, d_spec_accepted_, stream_);
        launch_spec_build_bonus_row(d_probs_f32_, d_mtp_probs_f32_,
                                    w_.mtp.loaded ? w_.mtp.draft_vocab_ids : nullptr,
                                    d_tok_ids_ + 1, d_spec_accepted_,
                                    K_eff, ModelConfig::VOCAB_SIZE, ModelConfig::MTP_DRAFT_VOCAB,
                                    is_suffix, d_residual_row_, stream_);
        launch_sample_from_probs(d_residual_row_, d_probs_f32_, ModelConfig::VOCAB_SIZE, 0.0f,
                                 d_spec_u_ + K_eff, d_sample_tok_, d_sample_prob_,
                                 d_sample_scratch_, stream_, d_spec_accepted_);
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&ge, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
    }
    CUDA_CHECK(cudaGraphLaunch(ge, stream_));
}

void QwenEngine::emit_mtp_forward_ops(
    int T, const int32_t* d_toks, const __nv_bfloat16* d_prev_hids,
    const int32_t* d_pos_arr, int host_pos_start, const ImagePrefill* vision_input) {
    const auto& m = w_.mtp;
    int kv_hint = (d_pos_arr != nullptr) ? max_ctx_ : (host_pos_start + T);

    launch_embed_lookup_w8(d_toks, T, w_.embed_tokens.packed, w_.embed_tokens.scale,
                           d_mtp_emb_, stream_);
    // Each MTP row pairs the hidden state at p with the embedding at p + 1.
    if (vision_input) vision_input->splice(d_mtp_emb_, host_pos_start + 1, T, stream_);
    const int3* positions = vision_input ? vision_input->at(host_pos_start) : nullptr;
    launch_concat_normed_mtp(d_mtp_emb_, m.pre_fc_norm_emb, d_prev_hids, m.pre_fc_norm_hid,
                             d_mtp_cat_, T, 5120, ModelConfig::RMS_EPS, stream_);
    dispatch_w8a16(w_, m.fc, d_mtp_cat_, d_mtp_hid_, T, stream_);

    launch_gemma_rmsnorm(d_mtp_hid_, m.input_norm, d_norm_, T, 5120, ModelConfig::RMS_EPS, stream_);
    const __nv_bfloat16* qg_ptr = nullptr;
    const __nv_bfloat16* k_ptr = nullptr;
    const __nv_bfloat16* v_ptr = nullptr;
    int qg_stride = 12288;
    int kv_stride = 1024;
    if (m.has_fused) {
        dispatch_w8a16(w_, m.qkv_proj, d_norm_, d_full_qkv_, T, stream_);
        qg_ptr = d_full_qkv_;
        k_ptr = d_full_qkv_ + 12288;
        v_ptr = d_full_qkv_ + 13312;
        qg_stride = 14336;
        kv_stride = 14336;
    } else {
        dispatch_w8a16(w_, m.q_proj, d_norm_, d_q_gate_, T, stream_);
        dispatch_w8a16(w_, m.k_proj, d_norm_, d_k_in_, T, stream_);
        dispatch_w8a16(w_, m.v_proj, d_norm_, d_v_in_, T, stream_);
        qg_ptr = d_q_gate_;
        k_ptr = d_k_in_;
        v_ptr = d_v_in_;
    }

    if (kv_type_ == KvCacheType::WHT4) {
        launch_qk_norm_rope_split_gate_wht4(
            qg_ptr, k_ptr, v_ptr, m.q_norm_w, m.k_norm_w, d_pos_arr, host_pos_start, T,
            d_q_rot_, d_gate_rot_,
            reinterpret_cast<uint8_t*>(mtp_k_cache_i8_),
            reinterpret_cast<uint8_t*>(mtp_v_cache_i8_),
            mtp_k_scale_, mtp_v_scale_, ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
            qg_stride, kv_stride, d_block_table_, positions, d_rope_delta_);
        launch_gqa_attention_gated_wht4(
            d_q_rot_, d_gate_rot_,
            reinterpret_cast<const uint8_t*>(mtp_k_cache_i8_),
            reinterpret_cast<const uint8_t*>(mtp_v_cache_i8_),
            mtp_k_scale_, mtp_v_scale_, d_pos_arr, host_pos_start, T, kv_hint,
            d_gqa_split_, d_attn_out_, stream_, d_block_table_);
    } else if (kv_type_ == KvCacheType::INT8) {
        launch_qk_norm_rope_split_gate_kv8(
            qg_ptr, k_ptr, v_ptr, m.q_norm_w, m.k_norm_w, d_pos_arr, host_pos_start, T,
            d_q_rot_, d_gate_rot_, mtp_k_cache_i8_, mtp_v_cache_i8_,
            mtp_k_scale_, mtp_v_scale_, ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
            qg_stride, kv_stride, d_block_table_, positions, d_rope_delta_);
        launch_gqa_attention_gated_kv8(
            d_q_rot_, d_gate_rot_, mtp_k_cache_i8_, mtp_v_cache_i8_,
            mtp_k_scale_, mtp_v_scale_, d_pos_arr, host_pos_start, T, kv_hint,
            d_gqa_split_, d_attn_out_, stream_, d_block_table_);
    } else {
        launch_qk_norm_rope_split_gate(
            qg_ptr, k_ptr, v_ptr, m.q_norm_w, m.k_norm_w, d_pos_arr, host_pos_start, T,
            d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
            ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
            qg_stride, kv_stride, d_block_table_, positions, d_rope_delta_);
        launch_gqa_attention_gated(
            d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
            d_pos_arr, host_pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_, d_block_table_);
    }
    dispatch_w8a16(w_, m.o_proj, d_attn_out_, d_proj_out_, T, stream_);
    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.post_norm, d_norm_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);

    if (m.has_fused) {
        dispatch_w8a16(w_, m.gate_up_proj, d_norm_, d_mlp_gate_up_, T, stream_);
        launch_swiglu_split(d_mlp_gate_up_, d_mlp_act_, T, 17408, stream_);
    } else {
        dispatch_w8a16(w_, m.gate_proj, d_norm_, d_mlp_gate_, T, stream_);
        dispatch_w8a16(w_, m.up_proj, d_norm_, d_mlp_up_, T, stream_);
        launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, T * 17408, stream_);
    }
    dispatch_w8a16(w_, m.down_proj, d_mlp_act_, d_proj_out_, T, stream_);
    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.norm_w, d_mtp_out_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);
}

void QwenEngine::emit_mtp_t1_ops() {
    emit_mtp_forward_ops(1, d_mtp_tok_in_, d_mtp_hid_in_, d_mtp_pos_in_, 0);
    dispatch_w8a16(w_, w_.mtp.draft_lm_head, d_mtp_out_, d_mtp_logits_, 1, stream_);
}

void QwenEngine::run_mtp_draft_greedy_graph(int K) {
    if (K < 2) return;
    cudaGraphExec_t& ge = graph_mtp_draft_greedy_[K];
    if (!ge) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        for (int d = 1; d < K; ++d) {
            emit_mtp_t1_ops();
            launch_argmax_bf16(d_mtp_logits_, 1, ModelConfig::MTP_DRAFT_VOCAB, d_argmax_out_,
                               d_argmax_vals_, d_argmax_idxs_, stream_);
            launch_map_draft_id(d_argmax_out_, w_.mtp.draft_vocab_ids, d_tok_ids_ + (d + 1), stream_);
            if (d + 1 < K) {
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_tok_in_, d_tok_ids_ + (d + 1), sizeof(int32_t),
                                           cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_hid_in_, d_mtp_out_, 5120ULL * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream_));
                launch_inc_int32(d_mtp_pos_in_, 1, stream_);
            }
        }
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&ge, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
    }
    CUDA_CHECK(cudaGraphLaunch(ge, stream_));
}

void QwenEngine::run_mtp_draft_sample_graph(int K, const GenParams& params) {
    if (K < 2) return;
    SampleGraphKey want{true, 1.0f / params.temperature, params.top_k, params.top_p, params.min_p};
    if (mtp_sample_graph_key_.valid && !(mtp_sample_graph_key_ == want)) {
        destroy_mtp_sample_graphs();
    }
    mtp_sample_graph_key_ = want;

    cudaGraphExec_t& ge = graph_mtp_draft_sample_[K];
    if (!ge) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        for (int d = 1; d < K; ++d) {
            emit_mtp_t1_ops();
            float* q_row = d_mtp_probs_f32_ + static_cast<int64_t>(d) * ModelConfig::MTP_DRAFT_VOCAB;
            launch_softmax_probs_bf16(d_mtp_logits_, q_row, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                      want.inv_temp, want.min_p, d_sample_scratch_, stream_);
            if (want.top_p < 0.9999f || (want.top_k > 0 && want.top_k < ModelConfig::MTP_DRAFT_VOCAB)) {
                launch_topk_topp_filter_probs(q_row, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                              want.top_k, want.top_p, d_sample_scratch_, stream_);
            }
            launch_sample_from_probs(q_row, nullptr, ModelConfig::MTP_DRAFT_VOCAB, 0.0f,
                                     d_draft_u_ + d, d_sample_tok_, d_draft_probs_ + d,
                                     d_sample_scratch_, stream_);
            launch_map_draft_id(d_sample_tok_, w_.mtp.draft_vocab_ids, d_tok_ids_ + (d + 1), stream_);
            if (d + 1 < K) {
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_tok_in_, d_tok_ids_ + (d + 1), sizeof(int32_t),
                                           cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_hid_in_, d_mtp_out_, 5120ULL * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream_));
                launch_inc_int32(d_mtp_pos_in_, 1, stream_);
            }
        }
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&ge, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
    }
    CUDA_CHECK(cudaGraphLaunch(ge, stream_));
}

void QwenEngine::run_mtp_sync_graph(int keep_steps, const GenParams* samp) {
    bool sampled = (samp != nullptr && samp->temperature > 0.0f);
    if (sampled) {
        SampleGraphKey want{true, 1.0f / samp->temperature, samp->top_k, samp->top_p, samp->min_p};
        if (mtp_sample_graph_key_.valid && !(mtp_sample_graph_key_ == want)) {
            destroy_mtp_sample_graphs();
        }
        mtp_sample_graph_key_ = want;
    }

    cudaGraphExec_t& ge = sampled ? graph_mtp_sync_sample_[keep_steps]
                                  : graph_mtp_sync_greedy_[keep_steps];
    if (!ge) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        emit_mtp_forward_ops(keep_steps, d_mtp_sync_toks_, d_last_hid_, d_mtp_pos_in_, 0);
        const __nv_bfloat16* last_out = d_mtp_out_ + static_cast<int64_t>(keep_steps - 1) * 5120;
        CUDA_CHECK(cudaMemcpyAsync(d_mtp_hid_in_, last_out, 5120ULL * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream_));
        dispatch_w8a16(w_, w_.mtp.draft_lm_head, d_mtp_hid_in_, d_mtp_logits_, 1, stream_);
        if (sampled) {
            float* q_row = d_mtp_probs_f32_;
            launch_softmax_probs_bf16(d_mtp_logits_, q_row, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                      1.0f / samp->temperature, samp->min_p, d_sample_scratch_, stream_);
            if (samp->top_p < 0.9999f || (samp->top_k > 0 && samp->top_k < ModelConfig::MTP_DRAFT_VOCAB)) {
                launch_topk_topp_filter_probs(q_row, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                              samp->top_k, samp->top_p, d_sample_scratch_, stream_);
            }
            launch_sample_from_probs(q_row, nullptr, ModelConfig::MTP_DRAFT_VOCAB, 0.0f,
                                     d_draft_u_, d_sample_tok_, d_draft_probs_,
                                     d_sample_scratch_, stream_);
            launch_map_draft_id(d_sample_tok_, w_.mtp.draft_vocab_ids, d_tok_ids_ + 1, stream_);
        } else {
            launch_argmax_bf16(d_mtp_logits_, 1, ModelConfig::MTP_DRAFT_VOCAB, d_argmax_out_,
                               d_argmax_vals_, d_argmax_idxs_, stream_);
            launch_map_draft_id(d_argmax_out_, w_.mtp.draft_vocab_ids, d_tok_ids_ + 1, stream_);
            CUDA_CHECK(cudaMemcpyAsync(d_draft_probs_, d_one_f32_, sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_mtp_tok_in_, d_tok_ids_ + 1, sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, stream_));
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&ge, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
    }
    CUDA_CHECK(cudaGraphLaunch(ge, stream_));
}

void QwenEngine::run_mtp_forward_and_draft(
    const int32_t* h_toks, const __nv_bfloat16* d_prev_hids,
    int T, int pos_start, const GenParams* samp, uint64_t* rng_state,
    int draft_slot, int32_t& out_draft_tok, float& out_draft_prob) {
    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, h_toks, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    emit_mtp_forward_ops(T, d_tok_ids_, d_prev_hids, nullptr, pos_start);

    if (draft_slot < 0) {
        out_draft_tok = 0;
        out_draft_prob = 1.0f;
        return;
    }

    const __nv_bfloat16* last_out = d_mtp_out_ + static_cast<int64_t>(T - 1) * 5120;
    dispatch_w8a16(w_, w_.mtp.draft_lm_head, last_out, d_mtp_logits_, 1, stream_);

    if (samp != nullptr && samp->temperature > 0.0f && rng_state != nullptr) {
        float* q_row = d_mtp_probs_f32_ + static_cast<int64_t>(draft_slot) * ModelConfig::MTP_DRAFT_VOCAB;
        launch_softmax_probs_bf16(d_mtp_logits_, q_row, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                  1.0f / samp->temperature, samp->min_p, d_sample_scratch_, stream_);
        if (samp->top_p < 0.9999f || (samp->top_k > 0 && samp->top_k < ModelConfig::MTP_DRAFT_VOCAB)) {
            launch_topk_topp_filter_probs(q_row, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                          samp->top_k, samp->top_p, d_sample_scratch_, stream_);
        }
        float u = rand_uniform01(*rng_state);
        launch_sample_from_probs(q_row, nullptr, ModelConfig::MTP_DRAFT_VOCAB, u, nullptr,
                                 d_sample_tok_, d_sample_prob_, d_sample_scratch_, stream_);
        launch_map_draft_id(d_sample_tok_, w_.mtp.draft_vocab_ids, d_argmax_out_, stream_);
        CUDA_CHECK(cudaMemcpyAsync(&out_draft_tok, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(&out_draft_prob, d_sample_prob_, sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else {
        launch_argmax_bf16(d_mtp_logits_, 1, ModelConfig::MTP_DRAFT_VOCAB, d_argmax_out_,
                           d_argmax_vals_, d_argmax_idxs_, stream_);
        launch_map_draft_id(d_argmax_out_, w_.mtp.draft_vocab_ids, d_sample_tok_, stream_);
        CUDA_CHECK(cudaMemcpyAsync(&out_draft_tok, d_sample_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        out_draft_prob = 1.0f;
    }
}

std::vector<float> QwenEngine::read_logits_row(int row_idx) const {
    const __nv_bfloat16* row = d_logits_ + static_cast<int64_t>(row_idx) * ModelConfig::VOCAB_SIZE;
    launch_bf16_to_f32(row, d_logits_f32_, ModelConfig::VOCAB_SIZE, stream_);
    std::vector<float> logits(ModelConfig::VOCAB_SIZE);
    CUDA_CHECK(cudaMemcpyAsync(logits.data(), d_logits_f32_,
                               ModelConfig::VOCAB_SIZE * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return logits;
}

TokenLogprob QwenEngine::compute_row_token_logprob(int row_idx, int32_t chosen_tok, int top_k) {
    const auto logits = read_logits_row(row_idx);
    float mx = *std::max_element(logits.begin(), logits.end());
    double sum_exp = 0.0;
    for (float v : logits) sum_exp += std::exp(static_cast<double>(v - mx));
    double log_z = mx + std::log(sum_exp);

    TokenLogprob tl;
    tl.token = chosen_tok;
    tl.logprob = (chosen_tok >= 0 && chosen_tok < ModelConfig::VOCAB_SIZE)
        ? static_cast<float>(logits[chosen_tok] - log_z) : -100.0f;
    if (top_k > 0) {
        int kk = std::min(top_k, 20);
        std::vector<int32_t> idx(ModelConfig::VOCAB_SIZE);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        tl.top.reserve(kk);
        for (int i = 0; i < kk; ++i) {
            int32_t id = idx[i];
            tl.top.emplace_back(id, static_cast<float>(logits[id] - log_z));
        }
    }
    return tl;
}

void QwenEngine::forward_tokens(const int32_t* h_tokens, int T, bool compute_last_logits,
                                bool all_logits, const std::vector<PreprocessedImage>* images) {
    if (T <= 0) return;
    if (cur_pos_ + T > max_ctx_) {
        throw std::runtime_error("Context length exceeded max_ctx");
    }

    ImagePrefill vision_input;
    if (images && images->empty()) images = nullptr;
    if (images || live_rope_delta_) {
        if (images && !has_vision()) throw std::runtime_error("Images require --vision");
        vision_input.layout(h_tokens,T,cur_pos_+live_rope_delta_,0,images,image_cache_ids_);
        vision_input.upload(vision_,images,0,stream_);
    }
    active_tokens_.resize(cur_pos_);
    ensure_blocks_writable(cur_pos_, T, w_.mtp.loaded);

    int offset = 0;
    while (offset < T) {
        int c = std::min(T - offset, MAX_CHUNK);
        bool is_last_chunk = (offset + c == T);
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, h_tokens + offset,
                                   c * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        launch_embed_lookup_w8(d_tok_ids_, c, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        if (images) vision_input.splice(d_x_,offset,c,stream_);
        run_target_layers(c, cur_pos_, false, false, vision_input.at(offset));
        if (dflash2_.loaded()) dflash2_.commit_taps(d_df_taps_, c, cur_pos_, stream_);
        cur_pos_ += c;
        for (int i = 0; i < c; ++i) {
            active_tokens_.push_back(images ? vision_input.keys[offset+i] : h_tokens[offset+i]);
            mark_seen_token(h_tokens[offset + i]);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_,
                                   d_last_hid_ + static_cast<int64_t>(c - 1) * 5120,
                                   5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));

        if (is_last_chunk && compute_last_logits) {
            if (all_logits && c <= MAX_T_VER) {
                dispatch_w8a16(w_, w_.lm_head, d_last_hid_, d_logits_, c, stream_);
            } else {
                const auto* last_row = d_last_hid_ + static_cast<int64_t>(c - 1) * 5120;
                dispatch_w8a16(w_, w_.lm_head, last_row, d_logits_, 1, stream_);
            }
        }
        offset += c;
    }
    if (vision_input.device_positions) {
        live_rope_delta_ = vision_input.next_position - cur_pos_;
        CUDA_CHECK(cudaMemcpyAsync(d_rope_delta_, &live_rope_delta_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

std::vector<std::pair<int32_t, float>> QwenEngine::top_logprobs(int k, int row_idx) {
    TokenLogprob tl = compute_row_token_logprob(row_idx, 0, k);
    return tl.top;
}

void QwenEngine::sample_target_probs_row(
    int row_idx, const GenParams& params, uint64_t& rng_state,
    const float* override_probs, const float* fallback_probs,
    int32_t& out_tok, float& out_prob) {
    float* prob_row = override_probs
        ? const_cast<float*>(override_probs)
        : (d_probs_f32_ + static_cast<int64_t>(row_idx) * ModelConfig::VOCAB_SIZE);

    if (!override_probs) {
        __nv_bfloat16* lrow = d_logits_ + static_cast<int64_t>(row_idx) * ModelConfig::VOCAB_SIZE;
        if (params.repetition_penalty != 1.0f || params.presence_penalty != 0.0f) {
            launch_apply_penalties_bf16(lrow, 1, ModelConfig::VOCAB_SIZE,
                                        d_seen_toks_, static_cast<int>(unique_seen_toks_.size()),
                                        params.repetition_penalty, params.presence_penalty, stream_);
        }
        launch_softmax_probs_bf16(lrow, prob_row, 1, ModelConfig::VOCAB_SIZE,
                                  1.0f / params.temperature, params.min_p,
                                  d_sample_scratch_, stream_);
        if (params.top_p < 0.9999f || (params.top_k > 0 && params.top_k < ModelConfig::VOCAB_SIZE)) {
            launch_topk_topp_filter_probs(prob_row, 1, ModelConfig::VOCAB_SIZE,
                                          params.top_k, params.top_p, d_sample_scratch_, stream_);
        }
    }

    float u = rand_uniform01(rng_state);
    launch_sample_from_probs(prob_row, fallback_probs, ModelConfig::VOCAB_SIZE, u, nullptr,
                             d_sample_tok_, d_sample_prob_, d_sample_scratch_, stream_);
    CUDA_CHECK(cudaMemcpyAsync(&out_tok, d_sample_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&out_prob, d_sample_prob_, sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

GenStats QwenEngine::generate(
    const std::vector<int32_t>& prompt_tokens,
    const GenParams& params,
    std::vector<int32_t>& out_tokens,
    const std::function<bool(int32_t tok, const std::string& text_chunk)>& on_piece) {
    return generate_internal(prompt_tokens, params, out_tokens, on_piece, nullptr);
}

GenStats QwenEngine::generate_internal(
    const std::vector<int32_t>& prompt_tokens,
    const GenParams& params,
    std::vector<int32_t>& out_tokens,
    const std::function<bool(int32_t tok, const std::string& text_chunk)>& on_piece,
    SoloHandoff* handoff) {
    GenStats stats;
    stats.prompt_tokens = static_cast<int>(prompt_tokens.size());
    out_tokens.clear();
    if (prompt_tokens.empty() || params.max_tokens <= 0) return stats;

    auto t_start = std::chrono::steady_clock::now();
    int N = static_cast<int>(prompt_tokens.size());
    if (N >= max_ctx_) {
        throw std::runtime_error("Prompt length exceeded max_ctx");
    }

    const auto* images = params.images && !params.images->empty() ? params.images : nullptr;
    ImagePrefill vision_input;
    if (images) {
        if (!has_vision()) throw std::runtime_error("Images require --vision");
        vision_input.layout(prompt_tokens.data(),N,0,0,
                            images,image_cache_ids_);
    }
    const auto& cache_keys = images ? vision_input.keys : prompt_tokens;
    int use_mtp = w_.mtp.loaded ? std::clamp(params.mtp_steps, 0, MAX_SPEC_K) : 0;
    bool use_suffix = params.spec_suffix;
    bool use_dflash = dflash2_.loaded();
    bool has_spec_mode = (use_mtp > 0 || use_suffix || use_dflash);

    // 1. Multi-session paged prefix cache resolution (compare live state + all checkpoints)
    int cached = 0;
    prune_invalid_checkpoints();
    if (params.enable_prefix_cache) {
        m_prefix_queries_.fetch_add(1, std::memory_order_relaxed);
        size_t live_lcp = common_prefix_len(active_tokens_, cache_keys);
        if (live_lcp >= static_cast<size_t>(N)) live_lcp = static_cast<size_t>(N - 1);
        bool live_ok = (live_lcp > 0 && static_cast<int>(live_lcp) == cur_pos_ &&
                        (!use_mtp || mtp_kv_valid_len_ >= cur_pos_ - 1));

        uint64_t best_id = 0;
        size_t best_len = live_ok ? live_lcp : 0;
        for (const auto& ck : prefix_checkpoints_) {
            if (use_mtp && !ck.has_mtp_kv) continue;
            size_t ck_lcp = common_prefix_len(ck.tokens, cache_keys);
            if (ck_lcp == ck.tokens.size() && ck_lcp < static_cast<size_t>(N) && ck_lcp > best_len) {
                best_id = ck.id;
                best_len = ck_lcp;
            }
        }

        if (best_id != 0) {
            restore_prefix_checkpoint(best_id);
            cached = cur_pos_;
            m_prefix_hits_.fetch_add(1, std::memory_order_relaxed);
        } else if (live_ok) {
            cached = cur_pos_;
            m_prefix_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            reset_state();
            cached = 0;
        }
    } else {
        reset_state();
        cached = 0;
    }

    if (images) vision_input.upload(vision_,images,cached,stream_);
    const int32_t decode_delta = images ? vision_input.next_position - N : 0;
    CUDA_CHECK(cudaMemcpyAsync(d_rope_delta_, &decode_delta, sizeof(decode_delta), cudaMemcpyHostToDevice, stream_));
    stats.cached_tokens = cached;
    active_tokens_.resize(cur_pos_);
    // A target-only extension can replace the last predicted token
    // without recomputing its draft pair. Never reuse that pair later.
    if (cur_pos_ == 0 || use_mtp == 0) {
        mtp_kv_valid_len_ = 0;
        mtp_last_synced_tok_ = -1;
    }

    int seen_uploaded = 0;
    bool need_penalties = (params.temperature > 0.0f) &&
                          (params.repetition_penalty != 1.0f || params.presence_penalty != 0.0f);
    if (need_penalties) {
        sync_seen_tokens_from_prefix(active_tokens_);
        upload_new_seen_tokens(seen_uploaded);
    }

    // Locate natural end of system turn (`<|im_start|>system ... <|im_end|>\n`) for sticky system checkpoint
    int sys_boundary = -1;
    if (prefix_cache_slots_ > 0 && N > 128 && prompt_tokens[0] == Tokenizer::TOK_IM_START) {
        for (int i = 1; i < N - 1; ++i) {
            if (prompt_tokens[i] == Tokenizer::TOK_IM_END) {
                int cand = (i + 1 < N && prompt_tokens[i + 1] == 198) ? (i + 2) : (i + 1);
                if (cand >= 128 && cand > cached && cand < N) sys_boundary = cand;
                break;
            }
        }
    }

    // 2. Chunked prefill of [cached .. N - 1]
    uint64_t rng = params.seed;
    int32_t next_tok = 0;
    int last_ckpt_pos = cached;
    int32_t dummy_tok = 0;
    float dummy_prob = 0.0f;

    int offset = cached;
    while (offset < N) {
        int max_step = MAX_CHUNK;
        if (sys_boundary > offset && offset + max_step > sys_boundary) {
            max_step = sys_boundary - offset;
        }
        int c = std::min(N - offset, max_step);
        bool is_last = (offset + c == N);
        int chunk_pos = cur_pos_;

        ensure_blocks_writable(chunk_pos, c, (use_mtp > 0 || w_.mtp.loaded));

        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, prompt_tokens.data() + offset,
                                   c * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        if (use_mtp > 0 && chunk_pos > 0) {
            if (mtp_kv_valid_len_ < chunk_pos ||
                (mtp_kv_valid_len_ == chunk_pos && mtp_last_synced_tok_ != prompt_tokens[chunk_pos])) {
                int32_t bridge_tok = prompt_tokens[chunk_pos];
                emit_mtp_forward_ops(1, d_tok_ids_, d_cur_last_hid_, nullptr, chunk_pos - 1,
                                     images ? &vision_input : nullptr);
                mtp_kv_valid_len_ = chunk_pos;
                mtp_last_synced_tok_ = bridge_tok;
            }
        }

        launch_embed_lookup_w8(d_tok_ids_, c, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        if (images) vision_input.splice(d_x_,offset,c,stream_);
        run_target_layers(c, chunk_pos, false, false, vision_input.at(offset));
        if (use_dflash) dflash2_.commit_taps(d_df_taps_, c, chunk_pos, stream_);
        cur_pos_ += c;
        for (int i = 0; i < c; ++i) {
            active_tokens_.push_back(cache_keys[offset + i]);
            if (need_penalties) mark_seen_token(prompt_tokens[offset + i]);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_,
                                   d_last_hid_ + static_cast<int64_t>(c - 1) * 5120,
                                   5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));

        if (use_mtp > 0 && c > 1) {
            emit_mtp_forward_ops(c - 1, d_tok_ids_ + 1, d_last_hid_, nullptr, chunk_pos,
                                 images ? &vision_input : nullptr);
            mtp_kv_valid_len_ = cur_pos_ - 1;
            mtp_last_synced_tok_ = -1;
        } else if (use_mtp > 0) {
            mtp_kv_valid_len_ = cur_pos_ - 1;
            mtp_last_synced_tok_ = -1;
        }

        if (images) {
            // A checkpoint can end mid-grid. Track the largest axis seen in its prefix.
            int next = chunk_pos + live_rope_delta_;
            for (int i = offset; i < offset + c; ++i) {
                int3 p = vision_input.positions[i];
                next = std::max(next, std::max({p.x, p.y, p.z}) + 1);
            }
            live_rope_delta_ = next - cur_pos_;
        }

        bool at_sys = (cur_pos_ == sys_boundary);
        bool at_step = (cur_pos_ - last_ckpt_pos >= 8192);
        bool at_tail = (is_last && c >= 64);
        if (prefix_cache_slots_ > 0 && params.enable_prefix_cache && (at_sys || at_step || at_tail)) {
            save_prefix_checkpoint(active_tokens_, (use_mtp > 0), (at_sys || at_step));
            last_ckpt_pos = cur_pos_;
        }

        if (is_last) {
            if (need_penalties) upload_new_seen_tokens(seen_uploaded);
            dispatch_w8a16(w_, w_.lm_head, d_cur_last_hid_, d_logits_, 1, stream_);
            if (params.temperature <= 0.0f) {
                launch_argmax_bf16(d_logits_, 1, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                                   d_argmax_vals_, d_argmax_idxs_, stream_);
                CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_argmax_out_, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                float p_dummy = 0.0f;
                sample_target_probs_row(0, params, rng, nullptr, nullptr, next_tok, p_dummy);
            }
            if (params.return_logprobs) {
                stats.logprobs.push_back(compute_row_token_logprob(0, next_tok, params.top_logprobs));
            }

            if (use_mtp > 0) {
                int mtp_pos0 = cur_pos_ - 1;
                CUDA_CHECK(cudaMemcpyAsync(d_last_hid_, d_cur_last_hid_,
                                           5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, &next_tok, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_in_, &mtp_pos0, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                if (params.temperature > 0.0f) {
                    float u0 = rand_uniform01(rng);
                    CUDA_CHECK(cudaMemcpyAsync(d_draft_u_, &u0, sizeof(float), cudaMemcpyHostToDevice, stream_));
                }
                run_mtp_sync_graph(1, (params.temperature > 0.0f) ? &params : nullptr);
                mtp_kv_valid_len_ = cur_pos_;
                mtp_last_synced_tok_ = next_tok;
            }
        }
        offset += c;
    }

    auto t_prefill = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
    stats.first_token_ms = stats.prefill_ms;

    // 3. Emit + stop-sequence detection + reasoning budget state
    std::string accum_text;
    size_t max_stop_len = 0;
    for (const auto& s : params.stop_sequences) {
        if (s.size() > max_stop_len) max_stop_len = s.size();
    }
    StreamUtf8Decoder utf8_dec;
    bool in_thinking = params.start_in_thinking;
    int think_tokens = 0;

    auto emit = [&](int32_t tok) -> bool {
        out_tokens.push_back(tok);
        stats.gen_tokens++;
        m_gen_tokens_live_.fetch_add(1, std::memory_order_relaxed);
        if (in_thinking) {
            if (tok == Tokenizer::TOK_THINK_END) {
                in_thinking = false;
            } else {
                ++think_tokens;
            }
        }
        if (params.stop_on_eos && tok_.is_eos(tok)) return false;

        std::string piece = utf8_dec.push_token(tok_, tok, true);
        if (max_stop_len > 0 && !piece.empty()) {
            accum_text += piece;
            size_t scan_from = (accum_text.size() > max_stop_len + piece.size() + 8)
                ? (accum_text.size() - max_stop_len - piece.size() - 8) : 0;
            for (const auto& st : params.stop_sequences) {
                if (!st.empty() && accum_text.find(st, scan_from) != std::string::npos) {
                    stats.stopped_by_stop_seq = true;
                    if (on_piece) on_piece(tok, piece);
                    return false;
                }
            }
        }
        if (on_piece && !on_piece(tok, piece)) return false;
        return true;
    };

    // Forces </think> close once reasoning_budget thinking tokens are reached.
    // Precondition: active_tokens_ holds [0..cur_pos_-1], d_cur_last_hid_ holds h_{cur_pos_-1},
    // and (if use_mtp > 0) mtp_kv_valid_len_ == cur_pos_ - 1.
    auto force_close_thinking = [&](int32_t unfed_tok) -> bool {
        in_thinking = false;
        stats.reasoning_budget_triggered = true;
        m_reasoning_budget_hits_.fetch_add(1, std::memory_order_relaxed);

        std::vector<int32_t> feed;
        if (unfed_tok >= 0) feed.push_back(unfed_tok);
        for (int32_t ct : think_close_toks_) {
            feed.push_back(ct);
            if (!emit(ct) || stats.gen_tokens >= params.max_tokens) {
                return false;
            }
        }
        if (feed.empty() || cur_pos_ + static_cast<int>(feed.size()) >= max_ctx_) return false;

        int feed_len = static_cast<int>(feed.size());
        int prev_pos = cur_pos_;
        ensure_blocks_writable(prev_pos, feed_len, (use_mtp > 0 || w_.mtp.loaded));
        if (use_mtp > 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_mtp_hid_in_, d_cur_last_hid_,
                                       5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        }

        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, feed.data(), feed_len * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));
        launch_embed_lookup_w8(d_tok_ids_, feed_len, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers(feed_len, prev_pos, false, false);
        if (use_dflash) dflash2_.commit_taps(d_df_taps_, feed_len, prev_pos, stream_);
        cur_pos_ += feed_len;
        for (int32_t ft : feed) {
            active_tokens_.push_back(ft);
            if (need_penalties) mark_seen_token(ft);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_,
                                   d_last_hid_ + static_cast<int64_t>(feed_len - 1) * 5120,
                                   5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));

        if (use_mtp > 0) {
            run_mtp_forward_and_draft(&feed[0], d_mtp_hid_in_, 1, prev_pos - 1,
                                      nullptr, nullptr, -1, dummy_tok, dummy_prob);
            if (feed_len > 1) {
                run_mtp_forward_and_draft(&feed[1], d_last_hid_, feed_len - 1, prev_pos,
                                          nullptr, nullptr, -1, dummy_tok, dummy_prob);
            }
            mtp_kv_valid_len_ = cur_pos_ - 1;
            mtp_last_synced_tok_ = -1;
        }

        if (need_penalties) upload_new_seen_tokens(seen_uploaded);
        dispatch_w8a16(w_, w_.lm_head, d_cur_last_hid_, d_logits_, 1, stream_);
        if (params.temperature <= 0.0f) {
            launch_argmax_bf16(d_logits_, 1, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                               d_argmax_vals_, d_argmax_idxs_, stream_);
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_argmax_out_, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            float p_dummy = 0.0f;
            sample_target_probs_row(0, params, rng, nullptr, nullptr, next_tok, p_dummy);
        }
        if (params.return_logprobs) {
            stats.logprobs.push_back(compute_row_token_logprob(0, next_tok, params.top_logprobs));
        }

        if (use_mtp > 0) {
            int mtp_pos0 = cur_pos_ - 1;
            CUDA_CHECK(cudaMemcpyAsync(d_last_hid_, d_cur_last_hid_,
                                       5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, &next_tok, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_in_, &mtp_pos0, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
            if (params.temperature > 0.0f) {
                float u0 = rand_uniform01(rng);
                CUDA_CHECK(cudaMemcpyAsync(d_draft_u_, &u0, sizeof(float), cudaMemcpyHostToDevice, stream_));
            }
            run_mtp_sync_graph(1, (params.temperature > 0.0f) ? &params : nullptr);
            mtp_kv_valid_len_ = cur_pos_;
            mtp_last_synced_tok_ = next_tok;
        }
        return emit(next_tok) && (stats.gen_tokens < params.max_tokens);
    };

    bool running = emit(next_tok) && (stats.gen_tokens < params.max_tokens);
    if (running && in_thinking && params.reasoning_budget >= 0 && think_tokens >= params.reasoning_budget) {
        if (use_mtp > 0) mtp_kv_valid_len_ = cur_pos_ - 1;
        running = force_close_thinking(next_tok);
    }

    if (!running) {
        if (on_piece) {
            std::string tail = utf8_dec.flush();
            if (!tail.empty()) on_piece(-1, tail);
        }
        if (prefix_cache_slots_ > 0 && params.enable_prefix_cache && cur_pos_ >= 64 &&
            cur_pos_ > last_ckpt_pos) {
            save_prefix_checkpoint(active_tokens_, (use_mtp > 0), false);
        }
        stats.decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_prefill).count();
        return stats;
    }

    // The scheduler supplies handoff only for a batchable request.
    // Queue occupancy alone cannot tell us whether a peer can join.
    auto try_handoff = [&]() {
        if (!handoff || pending_count_.load(std::memory_order_acquire) == 0) return false;
        const int reserved = batch_pages(max_ctx_, N, params.max_tokens, use_mtp > 0,
                                         static_cast<int>(active_blocks_.size()));
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            if (!head_fits_locked(num_kv_blocks_ - reserved)) return false;
        }
        handoff->active = true;
        handoff->next_tok = next_tok;
        handoff->rng = rng;
        handoff->in_thinking = in_thinking;
        handoff->think_tokens = think_tokens;
        handoff->last_ckpt_pos = last_ckpt_pos;
        handoff->utf8_dec = std::move(utf8_dec);
        handoff->accum_text = std::move(accum_text);
        handoff->stats = stats;
        handoff->t_prefill = t_prefill;
        return true;
    };

    if (!has_spec_mode) {
        while (stats.gen_tokens < params.max_tokens && cur_pos_ < max_ctx_) {
            if (try_handoff()) return stats;
            ensure_blocks_writable(cur_pos_, 1, w_.mtp.loaded);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, &next_tok, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_, &cur_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            run_target_t1_graph();
            active_tokens_.push_back(next_tok);
            cur_pos_ += 1;
            CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_, d_last_hid_,
                                       5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            if (need_penalties) {
                mark_seen_token(next_tok);
                upload_new_seen_tokens(seen_uploaded);
            }

            if (params.temperature <= 0.0f) {
                CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_argmax_out_, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                float p_dummy = 0.0f;
                sample_target_probs_row(0, params, rng, nullptr, nullptr, next_tok, p_dummy);
            }
            if (params.return_logprobs) {
                stats.logprobs.push_back(compute_row_token_logprob(0, next_tok, params.top_logprobs));
            }
            if (!emit(next_tok) || stats.gen_tokens >= params.max_tokens) break;
            if (in_thinking && params.reasoning_budget >= 0 && think_tokens >= params.reasoning_budget) {
                if (!force_close_thinking(next_tok)) break;
            }
        }
    } else {
        bool prof = (std::getenv("QWEN_PROFILE") != nullptr);
        double prof_draft = 0, prof_ver = 0, prof_rb = 0, prof_sync = 0;
        int prof_steps = 0;
        int suffix_cooldown = 0;

        auto find_suffix_match = [&](int32_t cur_tok, std::vector<int32_t>& out_suff) -> bool {
            out_suff.clear();
            int len = static_cast<int>(active_tokens_.size());
            if (len < 12) return false;
            update_suffix_index();
            const int32_t* t = active_tokens_.data();
            int32_t t_1 = t[len - 1];
            int32_t t_2 = t[len - 2];
            int32_t t_3 = t[len - 3];
            int32_t t_4 = t[len - 4];

            uint32_t b = hash5_tokens(t_4, t_3, t_2, t_1, cur_tok) & (SUFFIX_HT_SIZE - 1);
            int best_p = -1;
            int best_mlen = 4;  // Require >= 5-gram match ending at cur_tok
            int hops = 0;
            for (int p = suffix_ht_[b]; p >= 4 && hops < 16; p = suffix_prev_[p], ++hops) {
                if (p > len - 5) continue;
                if (t[p] == cur_tok &&
                    t[p - 1] == t_1 &&
                    t[p - 2] == t_2 &&
                    t[p - 3] == t_3 &&
                    t[p - 4] == t_4) {
                    int mlen = 5;
                    while (mlen < 32 && p - mlen >= 0 &&
                           t[p - mlen] == t[len - mlen]) {
                        ++mlen;
                    }
                    int avail = (len - 1) - p;
                    if (avail >= 4 && mlen > best_mlen) {
                        best_mlen = mlen;
                        best_p = p;
                        if (mlen >= 16) break;
                    }
                }
            }
            if (best_p < 0) return false;
            int K_suf = std::min({MAX_SPEC_K, (len - 1) - best_p, max_ctx_ - cur_pos_ - 1});
            // Synthetic image keys identify cached patches and cannot be embedded as draft tokens.
            const int32_t* begin = t + best_p + 1;
            auto end = std::find_if(begin, begin + K_suf, [](int32_t tok) { return tok < 0; });
            if (end - begin < 4) return false;
            out_suff.assign(begin, end);
            return true;
        };

        std::vector<int32_t> suff_cand;
        while (stats.gen_tokens < params.max_tokens && cur_pos_ + 2 <= max_ctx_) {
            if (try_handoff()) return stats;
            bool step_suffix = false;
            int K_eff = use_dflash ? dflash2_.max_drafts() : use_mtp;
            if (use_suffix) {
                if (suffix_cooldown > 0) {
                    --suffix_cooldown;
                } else if (find_suffix_match(next_tok, suff_cand)) {
                    step_suffix = true;
                    K_eff = static_cast<int>(suff_cand.size());
                }
            }
            if (K_eff <= 0) {
                // Suffix-only mode (--spec-suffix --mtp 0) with no match -> exact T=1 step
                ensure_blocks_writable(cur_pos_, 1, w_.mtp.loaded);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_, &cur_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                run_target_t1_graph();
                active_tokens_.push_back(next_tok);
                cur_pos_ += 1;
                CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_, d_last_hid_,
                                           5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
                if (need_penalties) {
                    mark_seen_token(next_tok);
                    upload_new_seen_tokens(seen_uploaded);
                }
                if (params.temperature <= 0.0f) {
                    CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                } else {
                    float p_dummy = 0.0f;
                    sample_target_probs_row(0, params, rng, nullptr, nullptr, next_tok, p_dummy);
                }
                if (params.return_logprobs) {
                    stats.logprobs.push_back(compute_row_token_logprob(0, next_tok, params.top_logprobs));
                }
                if (!emit(next_tok) || stats.gen_tokens >= params.max_tokens) break;
                if (in_thinking && params.reasoning_budget >= 0 && think_tokens >= params.reasoning_budget) {
                    if (!force_close_thinking(next_tok)) break;
                }
                continue;
            }

            if (cur_pos_ + K_eff + 1 > max_ctx_) {
                K_eff = max_ctx_ - cur_pos_ - 1;
                if (K_eff <= 0) break;
            }
            int T_ver = K_eff + 1;
            int pos_before = cur_pos_;
            auto tp0 = std::chrono::steady_clock::now();
            ensure_blocks_writable(pos_before, T_ver, (use_mtp > 0 || w_.mtp.loaded));

            int accepted = 0;
            bool stopped = false;
            bool budget_on_draft = false;
            bool budget_on_next = false;
            int32_t drafts[MAX_SPEC_K] = {};
            int32_t target_picks[MAX_T_VER] = {};
            int32_t gpu_accepted = 0;
            int32_t gpu_bonus_tok = 0;
            auto tp1 = tp0;

            if (step_suffix) {
                int32_t ver_buf[MAX_T_VER];
                ver_buf[0] = next_tok;
                for (int i = 0; i < K_eff; ++i) {
                    ver_buf[i + 1] = suff_cand[i];
                    drafts[i] = suff_cand[i];
                }
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, ver_buf, T_ver * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_, &pos_before, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                tp1 = std::chrono::steady_clock::now();
                stats.spec_suffix_steps++;
                stats.spec_suffix_proposed += K_eff;
                m_suffix_steps_.fetch_add(1, std::memory_order_relaxed);
            } else if (use_dflash) {
                float draft_uniforms[MAX_SPEC_K] = {};
                if (params.temperature > 0.0f)
                    for (int position = 0; position < K_eff; ++position)
                        draft_uniforms[position] = rand_uniform01(rng);
                dflash2_.draft(next_tok, pos_before, w_, d_logits_, K_eff, stream_, drafts,
                              params.temperature, draft_uniforms);
                int32_t verify_tokens[MAX_T_VER];
                verify_tokens[0] = next_tok;
                std::copy(drafts, drafts + K_eff, verify_tokens + 1);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, verify_tokens, T_ver * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_, &pos_before, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                stats.draft_proposed += K_eff;
                m_draft_proposed_.fetch_add(K_eff, std::memory_order_relaxed);
                for (int position = 0; position < K_eff; ++position) {
                    ++stats.draft_proposed_per_pos[position];
                    m_draft_prop_pos_[position].fetch_add(1, std::memory_order_relaxed);
                }
                tp1 = std::chrono::steady_clock::now();
            } else {
                // MTP drafting: drafts[0] already sits in d_tok_ids_[1] and d_mtp_tok_in_, hidden in d_mtp_hid_in_
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, &next_tok, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_, &pos_before, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_in_, &pos_before, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                if (params.temperature <= 0.0f) {
                    run_mtp_draft_greedy_graph(K_eff);
                } else {
                    if (K_eff >= 2) {
                        float h_u[MAX_SPEC_K];
                        for (int d = 1; d < K_eff; ++d) h_u[d] = rand_uniform01(rng);
                        CUDA_CHECK(cudaMemcpyAsync(d_draft_u_ + 1, h_u + 1, (K_eff - 1) * sizeof(float),
                                                   cudaMemcpyHostToDevice, stream_));
                    }
                    run_mtp_draft_sample_graph(K_eff, params);
                }
                if (prof) {
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                    tp1 = std::chrono::steady_clock::now();
                }
                stats.draft_proposed += K_eff;
                m_draft_proposed_.fetch_add(K_eff, std::memory_order_relaxed);
                for (int d = 0; d < K_eff; ++d) {
                    stats.draft_proposed_per_pos[d]++;
                    m_draft_prop_pos_[d].fetch_add(1, std::memory_order_relaxed);
                }
            }

            bool greedy = (params.temperature <= 0.0f);
            run_target_ver_graph(T_ver, greedy);
            if (!step_suffix) {
                CUDA_CHECK(cudaMemcpyAsync(drafts, d_tok_ids_ + 1, K_eff * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
            }
            if (greedy) {
                CUDA_CHECK(cudaMemcpyAsync(target_picks, d_argmax_out_, T_ver * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                // Single-sync GPU speculative rejection + residual bonus sampling!
                float h_spec_u[MAX_SPEC_K + 1];
                for (int d = 0; d <= K_eff; ++d) h_spec_u[d] = rand_uniform01(rng);
                CUDA_CHECK(cudaMemcpyAsync(d_spec_u_, h_spec_u, (K_eff + 1) * sizeof(float),
                                           cudaMemcpyHostToDevice, stream_));
                if (need_penalties) {
                    upload_new_seen_tokens(seen_uploaded);
                    const int seen = static_cast<int>(unique_seen_toks_.size());
                    launch_apply_penalties_bf16(d_logits_, T_ver, ModelConfig::VOCAB_SIZE,
                        d_seen_toks_, seen, params.repetition_penalty, params.presence_penalty, stream_);
                    // Row j has consumed the pending token and drafts [0,j).
                    // This kernel uses no drafter state. It skips duplicate IDs
                    // and tokens already penalized by the prefix pass above.
                    dflash2_.penalize_verify(d_logits_, d_tok_ids_, T_ver, d_seen_toks_, seen,
                        params.repetition_penalty, params.presence_penalty, stream_);
                }
                if (use_dflash) {
                    launch_softmax_probs_bf16(d_logits_, d_probs_f32_, T_ver, ModelConfig::VOCAB_SIZE,
                        1.0f / params.temperature, params.min_p, d_sample_scratch_, stream_);
                    if (params.top_p < 0.9999f || (params.top_k > 0 && params.top_k < ModelConfig::VOCAB_SIZE))
                        launch_topk_topp_filter_probs(d_probs_f32_, T_ver, ModelConfig::VOCAB_SIZE,
                            params.top_k, params.top_p, d_sample_scratch_, stream_);
                    if (step_suffix) {
                        launch_spec_accept_decide(d_probs_f32_, d_tok_ids_ + 1, nullptr,
                            d_spec_u_, K_eff, ModelConfig::VOCAB_SIZE, true, d_spec_accepted_, stream_);
                        launch_spec_build_bonus_row(d_probs_f32_, nullptr, nullptr, d_tok_ids_ + 1,
                            d_spec_accepted_, K_eff, ModelConfig::VOCAB_SIZE, ModelConfig::MTP_DRAFT_VOCAB,
                            true, d_residual_row_, stream_);
                    } else {
                        dflash2_.reject(d_probs_f32_, K_eff, d_spec_u_, d_spec_accepted_, d_residual_row_, stream_);
                    }
                    launch_sample_from_probs(d_residual_row_, d_probs_f32_, ModelConfig::VOCAB_SIZE, 0.0f,
                        d_spec_u_ + K_eff, d_sample_tok_, d_sample_prob_, d_sample_scratch_, stream_, d_spec_accepted_);
                } else if (need_penalties) {
                    launch_softmax_probs_bf16(d_logits_, d_probs_f32_, T_ver, ModelConfig::VOCAB_SIZE,
                                              1.0f / params.temperature, params.min_p,
                                              d_sample_scratch_, stream_);
                    if (params.top_p < 0.9999f || (params.top_k > 0 && params.top_k < ModelConfig::VOCAB_SIZE)) {
                        launch_topk_topp_filter_probs(d_probs_f32_, T_ver, ModelConfig::VOCAB_SIZE,
                                                      params.top_k, params.top_p, d_sample_scratch_, stream_);
                    }
                    launch_spec_accept_decide(d_probs_f32_, d_tok_ids_ + 1,
                                              step_suffix ? nullptr : d_draft_probs_,
                                              d_spec_u_, K_eff, ModelConfig::VOCAB_SIZE,
                                              step_suffix, d_spec_accepted_, stream_);
                    launch_spec_build_bonus_row(d_probs_f32_, d_mtp_probs_f32_,
                                                w_.mtp.loaded ? w_.mtp.draft_vocab_ids : nullptr,
                                                d_tok_ids_ + 1, d_spec_accepted_,
                                                K_eff, ModelConfig::VOCAB_SIZE, ModelConfig::MTP_DRAFT_VOCAB,
                                                step_suffix, d_residual_row_, stream_);
                    launch_sample_from_probs(d_residual_row_, d_probs_f32_, ModelConfig::VOCAB_SIZE, 0.0f,
                                             d_spec_u_ + K_eff, d_sample_tok_, d_sample_prob_,
                                             d_sample_scratch_, stream_, d_spec_accepted_);
                } else {
                    run_ver_reject_sample_graph(T_ver, step_suffix, params);
                }
                CUDA_CHECK(cudaMemcpyAsync(&gpu_accepted, d_spec_accepted_, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(&gpu_bonus_tok, d_sample_tok_, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            }
            auto tp2 = std::chrono::steady_clock::now();
            if (prof) {
                prof_draft += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                prof_ver += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
            }

            int32_t prev_next_tok = next_tok;
            int n_acc = greedy ? 0 : gpu_accepted;
            if (greedy) {
                while (n_acc < K_eff && target_picks[n_acc] == drafts[n_acc]) ++n_acc;
            }
            for (int d = 0; d < n_acc; ++d) {
                if (params.return_logprobs) {
                    stats.logprobs.push_back(compute_row_token_logprob(d, drafts[d], params.top_logprobs));
                }
                ++accepted;
                if (step_suffix) {
                    stats.spec_suffix_accepted++;
                    m_suffix_accepted_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    stats.draft_accepted++;
                    m_draft_accepted_.fetch_add(1, std::memory_order_relaxed);
                    stats.draft_accepted_per_pos[d]++;
                    m_draft_acc_pos_[d].fetch_add(1, std::memory_order_relaxed);
                }
                if (!emit(drafts[d]) || stats.gen_tokens >= params.max_tokens) {
                    stopped = true;
                    break;
                }
                if (in_thinking && params.reasoning_budget >= 0 && think_tokens >= params.reasoning_budget) {
                    budget_on_draft = true;
                    break;
                }
            }

            if (step_suffix && accepted * 5 < K_eff * 2) {
                suffix_cooldown = 8;
            }

            if (!stopped && !budget_on_draft && stats.gen_tokens < params.max_tokens) {
                next_tok = greedy ? target_picks[accepted] : gpu_bonus_tok;
                if (params.return_logprobs) {
                    stats.logprobs.push_back(compute_row_token_logprob(accepted, next_tok, params.top_logprobs));
                }
                if (!emit(next_tok) || stats.gen_tokens >= params.max_tokens) {
                    stopped = true;
                } else if (in_thinking && params.reasoning_budget >= 0 && think_tokens >= params.reasoning_budget) {
                    budget_on_next = true;
                }
            }

            auto tp2_done = std::chrono::steady_clock::now();
            // Commit kept target steps to GDN & conv states bit-exact via compact kernels
            int keep_steps = budget_on_draft ? (accepted + 1) : (accepted + 1);
            int hist_slot = keep_steps - 1;
            active_tokens_.push_back(prev_next_tok);
            if (need_penalties) mark_seen_token(prev_next_tok);
            for (int i = 0; i < accepted; ++i) {
                active_tokens_.push_back(drafts[i]);
                if (need_penalties) mark_seen_token(drafts[i]);
            }
            if (need_penalties && !stopped && !budget_on_draft) mark_seen_token(next_tok);
            cur_pos_ += keep_steps;

            CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_,
                                       d_last_hid_ + static_cast<int64_t>(hist_slot) * 5120,
                                       5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));

            if (use_dflash) dflash2_.commit_taps(d_df_taps_, keep_steps, pos_before, stream_);
            launch_conv_commit_compact(conv_state_buf_, d_conv_raw_in_, keep_steps, stream_);
            launch_gdn_commit_compact(ssm_state_buf_, d_gdn_decay_, d_gdn_knorm_, d_gdn_delta_, keep_steps, stream_);

            if (prof) CUDA_CHECK(cudaStreamSynchronize(stream_));
            auto tp3 = std::chrono::steady_clock::now();

            if (stopped) {
                if (use_mtp > 0) {
                    if (accepted > 0) {
                        run_mtp_forward_and_draft(drafts, d_last_hid_, accepted, pos_before,
                                                  nullptr, nullptr, -1, dummy_tok, dummy_prob);
                    }
                    mtp_kv_valid_len_ = pos_before + accepted;
                    mtp_last_synced_tok_ = -1;
                }
                if (prof) {
                    prof_rb += std::chrono::duration<double, std::milli>(tp3 - tp2_done).count();
                    ++prof_steps;
                }
                break;
            }

            if (budget_on_draft) {
                if (use_mtp > 0) {
                    // Commit MTP KV through pos_before + accepted - 1 (last pair = (d_last_hid_[accepted-1], drafts[accepted-1]))
                    run_mtp_forward_and_draft(drafts, d_last_hid_, accepted, pos_before,
                                              nullptr, nullptr, -1, dummy_tok, dummy_prob);
                    mtp_kv_valid_len_ = cur_pos_ - 1;
                    mtp_last_synced_tok_ = -1;
                }
                if (!force_close_thinking(-1)) break;
                continue;
            }

            if (budget_on_next) {
                if (use_mtp > 0) {
                    if (accepted > 0) {
                        run_mtp_forward_and_draft(drafts, d_last_hid_, accepted, pos_before,
                                                  nullptr, nullptr, -1, dummy_tok, dummy_prob);
                    }
                    mtp_kv_valid_len_ = cur_pos_ - 1;
                    mtp_last_synced_tok_ = -1;
                }
                if (!force_close_thinking(next_tok)) break;
                continue;
            }

            if (use_mtp > 0) {
                int32_t sync_toks[MAX_T_VER];
                for (int i = 0; i < accepted; ++i) sync_toks[i] = drafts[i];
                sync_toks[accepted] = next_tok;
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, sync_toks, keep_steps * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_in_, &pos_before, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                if (!greedy) {
                    float u0 = rand_uniform01(rng);
                    CUDA_CHECK(cudaMemcpyAsync(d_draft_u_, &u0, sizeof(float), cudaMemcpyHostToDevice, stream_));
                }
                run_mtp_sync_graph(keep_steps, greedy ? nullptr : &params);
                mtp_kv_valid_len_ = cur_pos_;
                mtp_last_synced_tok_ = next_tok;
            }

            if (prof) {
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                auto tp4 = std::chrono::steady_clock::now();
                prof_rb += std::chrono::duration<double, std::milli>(tp3 - tp2_done).count();
                prof_sync += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
                ++prof_steps;
            }
        }
        if (prof && prof_steps > 0) {
            std::fprintf(stderr, "[MTP PROFILE %d steps] avg/step: draft1-K=%.2f ms, verify=%.2f ms, commit=%.2f ms, mtp_sync=%.2f ms\n",
                         prof_steps, prof_draft / prof_steps, prof_ver / prof_steps,
                         prof_rb / prof_steps, prof_sync / prof_steps);
        }
    }

    if (on_piece) {
        std::string tail = utf8_dec.flush();
        if (!tail.empty()) on_piece(-1, tail);
    }

    if (prefix_cache_slots_ > 0 && params.enable_prefix_cache && cur_pos_ >= 64 &&
        (cur_pos_ > last_ckpt_pos || stats.gen_tokens > 0)) {
        save_prefix_checkpoint(active_tokens_, (use_mtp > 0), false);
    }

    auto t_end = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    return stats;
}

// ============================================================================
// Continuous Batching (2..4 concurrent slots sharing paged KV + Marlin W4A16/W8A16)
// ============================================================================
void QwenEngine::sync_slot_block_table(int slot, const std::vector<int32_t>& blocks,
                                       int first_lb, int end_lb) {
    if (first_lb >= end_lb) return;
    CUDA_CHECK(cudaMemcpyAsync(batch_slots_[slot].d_block_table + first_lb,
                               blocks.data() + first_lb,
                               static_cast<size_t>(end_lb - first_lb) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
}

void QwenEngine::release_slot_blocks(std::vector<int32_t>& blocks) {
    for (int32_t b : blocks) {
        if (b >= 0 && b < num_kv_blocks_ && kv_blocks_[b].ref_count > 0) {
            kv_blocks_[b].ref_count--;
        }
    }
    blocks.clear();
    update_live_kv_gauges();
}

void QwenEngine::ensure_blocks_writable_slot(int slot, std::vector<int32_t>& blocks,
                                             int pos_start, int count) {
    if (count <= 0) return;
    int first_lb = pos_start >> 4;
    int last_lb = (pos_start + count - 1) >> 4;
    if (last_lb >= num_kv_blocks_) {
        throw std::runtime_error("Context length exceeded KV block pool");
    }

    int dirty_begin = -1;
    int dirty_end = -1;
    auto mark_dirty = [&](int lb) {
        if (dirty_begin < 0 || lb < dirty_begin) dirty_begin = lb;
        if (lb + 1 > dirty_end) dirty_end = lb + 1;
    };

    while (static_cast<int>(blocks.size()) <= last_lb) {
        int lb = static_cast<int>(blocks.size());
        int32_t nb = alloc_kv_block();
        blocks.push_back(nb);
        mark_dirty(lb);
    }

    for (int lb = first_lb; lb <= last_lb; ++lb) {
        int32_t cur_b = blocks[lb];
        if (kv_blocks_[cur_b].sealed || kv_blocks_[cur_b].ref_count > 1) {
            int32_t new_b = alloc_kv_block(cur_b);
            if (new_b != cur_b) {
                copy_kv_page_dev(cur_b, new_b);
                kv_blocks_[cur_b].ref_count--;
            }
            blocks[lb] = new_b;
            mark_dirty(lb);
        }
    }

    if (dirty_begin >= 0) {
        sync_slot_block_table(slot, blocks, dirty_begin, dirty_end);
        prune_invalid_checkpoints();
    }
}

bool QwenEngine::restore_prefix_to_slot(int slot, uint64_t ckpt_id,
                                        std::vector<int32_t>& out_blocks,
                                        std::vector<int32_t>& out_tokens,
                                        int& out_pos) {
    wait_ckpt_inflight();
    PrefixCheckpoint* cp = acquire_prefix_blocks(ckpt_id, out_blocks);
    if (!cp) return false;

    constexpr size_t conv_bytes = ModelConfig::NUM_LINEAR * 10240ULL * 3 * sizeof(__nv_bfloat16);
    constexpr size_t ssm_bytes = ModelConfig::NUM_LINEAR * 48ULL * 128 * 128 * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(batch_slots_[slot].conv_buf, cp->conv_host, conv_bytes, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_slots_[slot].ssm_buf, cp->ssm_host, ssm_bytes, cudaMemcpyHostToDevice, stream_));

    sync_slot_block_table(slot, out_blocks, 0, static_cast<int>(out_blocks.size()));
    if (cp->last_hid_host) {
        CUDA_CHECK(cudaMemcpyAsync(batch_slots_[slot].d_last_hid, cp->last_hid_host,
                                   5120ULL * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    update_live_kv_gauges();

    out_pos = static_cast<int>(cp->tokens.size());
    out_tokens = cp->tokens;
    return true;
}

void QwenEngine::save_prefix_from_slot(int slot, const std::vector<int32_t>& tokens,
                                       const std::vector<int32_t>& blocks, bool pinned_keep, bool has_mtp_kv) {
    if (prefix_cache_slots_ <= 0 || tokens.size() < 64) return;
    int need_blocks = (static_cast<int>(tokens.size()) + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
    if (need_blocks > static_cast<int>(blocks.size())) return;

    wait_ckpt_inflight();
    std::vector<int32_t> bids(blocks.begin(), blocks.begin() + need_blocks);
    std::vector<uint64_t> beps(need_blocks);
    int64_t tick = ++lru_clock_;
    for (int i = 0; i < need_blocks; ++i) {
        kv_blocks_[bids[i]].sealed = true;
        kv_blocks_[bids[i]].last_used_tick = tick;
        beps[i] = kv_blocks_[bids[i]].epoch;
    }

    int vic = -1;
    for (size_t i = 0; i < prefix_checkpoints_.size(); ++i) {
        auto& ck = prefix_checkpoints_[i];
        if (ck.tokens != tokens) continue;
        pinned_keep = pinned_keep || ck.pinned_keep;
        if (ck.block_ids == bids && ck.block_epochs == beps &&
            ck.rope_delta == 0 && ck.dflash_rings.empty()) {
            ck.has_mtp_kv = has_mtp_kv;
            ck.lru_tick = tick;
            ck.pinned_keep = pinned_keep;
            return;
        }
        vic = static_cast<int>(i);
        break;
    }

    constexpr size_t conv_bytes = ModelConfig::NUM_LINEAR * 10240ULL * 3 * sizeof(__nv_bfloat16);
    constexpr size_t ssm_bytes = ModelConfig::NUM_LINEAR * 48ULL * 128 * 128 * sizeof(float);
    constexpr size_t hid_bytes = 5120ULL * sizeof(__nv_bfloat16);

    PrefixCheckpoint ck;
    if (vic < 0 && static_cast<int>(prefix_checkpoints_.size()) >= prefix_cache_slots_) {
        int64_t oldest = std::numeric_limits<int64_t>::max();
        for (int i = 0; i < static_cast<int>(prefix_checkpoints_.size()); ++i) {
            if (!prefix_checkpoints_[i].pinned_keep && prefix_checkpoints_[i].lru_tick < oldest) {
                oldest = prefix_checkpoints_[i].lru_tick;
                vic = i;
            }
        }
        if (vic < 0) {
            for (int i = 0; i < static_cast<int>(prefix_checkpoints_.size()); ++i) {
                if (prefix_checkpoints_[i].lru_tick < oldest) {
                    oldest = prefix_checkpoints_[i].lru_tick;
                    vic = i;
                }
            }
        }
    }
    if (vic >= 0) {
        ck.conv_host = prefix_checkpoints_[vic].conv_host;
        ck.ssm_host = prefix_checkpoints_[vic].ssm_host;
        ck.last_hid_host = prefix_checkpoints_[vic].last_hid_host;
        prefix_checkpoints_.erase(prefix_checkpoints_.begin() + vic);
    }
    if (!ck.conv_host) CUDA_CHECK(cudaMallocHost(&ck.conv_host, conv_bytes));
    if (!ck.ssm_host) CUDA_CHECK(cudaMallocHost(&ck.ssm_host, ssm_bytes));
    if (!ck.last_hid_host) CUDA_CHECK(cudaMallocHost(&ck.last_hid_host, hid_bytes));

    ck.id = next_ckpt_id_++;
    ck.tokens = tokens;
    ck.block_ids = std::move(bids);
    ck.block_epochs = std::move(beps);
    ck.lru_tick = tick;
    ck.has_mtp_kv = has_mtp_kv;
    ck.pinned_keep = pinned_keep;

    CUDA_CHECK(cudaMemcpyAsync(ck.conv_host, batch_slots_[slot].conv_buf, conv_bytes, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(ck.ssm_host, batch_slots_[slot].ssm_buf, ssm_bytes, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(ck.last_hid_host, batch_slots_[slot].d_last_hid,
                               hid_bytes, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    prefix_checkpoints_.push_back(std::move(ck));
    update_live_kv_gauges();
}

void QwenEngine::run_target_layers_slot(int slot, int T, int pos_start) {
    const W4Dispatch dispatch_w4a16{d_gqa_split_};
    const auto& sa = batch_slots_[slot];
    int kv_hint = pos_start + T;
    int lin_idx = 0;
    int full_idx = 0;

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        const LayerWeights& lw = w_.layers[l];
        if (l == 0) {
            launch_gemma_rmsnorm(d_x_, lw.input_norm, d_norm_, T, 5120, ModelConfig::RMS_EPS, stream_);
        } else {
            launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, lw.input_norm, d_norm_, T, 5120, ModelConfig::RMS_EPS, stream_);
        }

        if (!lw.is_full) {
            const auto& lin = lw.lin;
            __nv_bfloat16* qkv_ptr = nullptr;
            const __nv_bfloat16* z_ptr = nullptr;
            int qkv_stride = 10240;
            int z_stride = 6144;
            if (w_.has_fused_qkv) {
                dispatch_w4a16(w_, lin.in_proj_qkvz, d_norm_, d_lin_qkvz_, T, stream_);
                qkv_ptr = d_lin_qkvz_;
                z_ptr = d_lin_qkvz_ + 10240;
                qkv_stride = 16384;
                z_stride = 16384;
            } else {
                dispatch_w4a16(w_, lin.in_proj_qkv, d_norm_, d_lin_qkv_, T, stream_);
                dispatch_w4a16(w_, lin.in_proj_z, d_norm_, d_lin_z_, T, stream_);
                qkv_ptr = d_lin_qkv_;
                z_ptr = d_lin_z_;
            }
            launch_bf16_linear(d_norm_, lin.in_proj_a, d_lin_a_, T, 48, 5120, stream_);
            launch_bf16_linear(d_norm_, lin.in_proj_b, d_lin_b_, T, 48, 5120, stream_);

            launch_causal_conv1d_silu(qkv_ptr, sa.conv_state[lin_idx], lin.conv1d_w,
                                      T, nullptr, stream_, qkv_stride);
            if (T >= 32) {
                launch_gated_deltanet_chunkwise(
                    qkv_ptr, d_lin_a_, d_lin_b_, lin.A_log, lin.dt_bias,
                    sa.ssm_state[lin_idx], d_lin_core_, T, qkv_stride,
                    d_mlp_gate_up_, stream_);
            } else {
                launch_gated_deltanet_recurrent(
                    qkv_ptr, d_lin_a_, d_lin_b_, lin.A_log, lin.dt_bias,
                    sa.ssm_state[lin_idx], d_lin_core_, T, nullptr, nullptr, nullptr,
                    stream_, qkv_stride, reinterpret_cast<float*>(d_mlp_gate_up_));
            }
            launch_rmsnorm_gated_silu(d_lin_core_, z_ptr, lin.norm_w, d_attn_out_,
                                      T, 48, 128, ModelConfig::RMS_EPS, stream_, z_stride);
            dispatch_w4a16(w_, lin.out_proj, d_attn_out_, d_proj_out_, T, stream_);
            ++lin_idx;
        } else {
            const auto& fa = lw.full;
            const __nv_bfloat16* qg_ptr = nullptr;
            const __nv_bfloat16* k_ptr = nullptr;
            const __nv_bfloat16* v_ptr = nullptr;
            int qg_stride = 12288;
            int kv_stride = 1024;
            if (w_.has_fused_qkv) {
                dispatch_w4a16(w_, fa.qkv_proj, d_norm_, d_full_qkv_, T, stream_);
                qg_ptr = d_full_qkv_;
                k_ptr = d_full_qkv_ + 12288;
                v_ptr = d_full_qkv_ + 13312;
                qg_stride = 14336;
                kv_stride = 14336;
            } else {
                dispatch_w4a16(w_, fa.q_proj, d_norm_, d_q_gate_, T, stream_);
                dispatch_w4a16(w_, fa.k_proj, d_norm_, d_k_in_, T, stream_);
                dispatch_w4a16(w_, fa.v_proj, d_norm_, d_v_in_, T, stream_);
                qg_ptr = d_q_gate_;
                k_ptr = d_k_in_;
                v_ptr = d_v_in_;
            }

            if (kv_type_ == KvCacheType::WHT4) {
                launch_qk_norm_rope_split_gate_wht4(
                    qg_ptr, k_ptr, v_ptr, fa.q_norm_w, fa.k_norm_w, nullptr, pos_start, T,
                    d_q_rot_, d_gate_rot_,
                    reinterpret_cast<uint8_t*>(k_cache_i8_[full_idx]),
                    reinterpret_cast<uint8_t*>(v_cache_i8_[full_idx]),
                    k_scale_[full_idx], v_scale_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                    qg_stride, kv_stride, sa.d_block_table);
                launch_gqa_attention_gated_wht4(
                    d_q_rot_, d_gate_rot_,
                    reinterpret_cast<const uint8_t*>(k_cache_i8_[full_idx]),
                    reinterpret_cast<const uint8_t*>(v_cache_i8_[full_idx]),
                    k_scale_[full_idx], v_scale_[full_idx],
                    nullptr, pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_,
                    sa.d_block_table);
            } else if (kv_type_ == KvCacheType::INT8) {
                launch_qk_norm_rope_split_gate_kv8(
                    qg_ptr, k_ptr, v_ptr, fa.q_norm_w, fa.k_norm_w, nullptr, pos_start, T,
                    d_q_rot_, d_gate_rot_, k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                    k_scale_[full_idx], v_scale_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                    qg_stride, kv_stride, sa.d_block_table);
                launch_gqa_attention_gated_kv8(
                    d_q_rot_, d_gate_rot_, k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                    k_scale_[full_idx], v_scale_[full_idx],
                    nullptr, pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_,
                    sa.d_block_table);
            } else {
                launch_qk_norm_rope_split_gate(
                    qg_ptr, k_ptr, v_ptr, fa.q_norm_w, fa.k_norm_w, nullptr, pos_start, T,
                    d_q_rot_, d_gate_rot_, k_cache_[full_idx], v_cache_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                    qg_stride, kv_stride, sa.d_block_table);
                launch_gqa_attention_gated(
                    d_q_rot_, d_gate_rot_, k_cache_[full_idx], v_cache_[full_idx],
                    nullptr, pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_,
                    sa.d_block_table);
            }
            dispatch_w4a16(w_, fa.o_proj, d_attn_out_, d_proj_out_, T, stream_);
            ++full_idx;
        }

        launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, lw.post_norm, d_norm_,
                                       T, 5120, ModelConfig::RMS_EPS, stream_);

        if (w_.has_fused_qkv) {
            dispatch_w4a16(w_, lw.gate_up_proj, d_norm_, d_mlp_gate_up_, T, stream_);
            launch_swiglu_split(d_mlp_gate_up_, d_mlp_act_, T, 17408, stream_);
        } else {
            dispatch_w4a16(w_, lw.gate_proj, d_norm_, d_mlp_gate_, T, stream_);
            dispatch_w4a16(w_, lw.up_proj, d_norm_, d_mlp_up_, T, stream_);
            launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, T * 17408, stream_);
        }
        dispatch_w4a16(w_, lw.down_proj, d_mlp_act_, d_proj_out_, T, stream_);
    }

    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, w_.final_norm, d_last_hid_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);
}

void QwenEngine::run_target_layers_batch(const int* slot_ids, const int* positions, int B, bool use_d_pos) {
    const W4Dispatch dispatch_w4a16{d_gqa_split_};
    int lin_idx = 0;
    int full_idx = 0;

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        const LayerWeights& lw = w_.layers[l];
        if (l == 0) {
            launch_gemma_rmsnorm(d_x_, lw.input_norm, d_norm_, B, 5120, ModelConfig::RMS_EPS, stream_);
        } else {
            launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, lw.input_norm, d_norm_, B, 5120, ModelConfig::RMS_EPS, stream_);
        }

        if (!lw.is_full) {
            const auto& lin = lw.lin;
            __nv_bfloat16* qkv_ptr = nullptr;
            const __nv_bfloat16* z_ptr = nullptr;
            int qkv_stride = 10240;
            int z_stride = 6144;
            if (w_.has_fused_qkv) {
                dispatch_w4a16(w_, lin.in_proj_qkvz, d_norm_, d_lin_qkvz_, B, stream_);
                qkv_ptr = d_lin_qkvz_;
                z_ptr = d_lin_qkvz_ + 10240;
                qkv_stride = 16384;
                z_stride = 16384;
            } else {
                dispatch_w4a16(w_, lin.in_proj_qkv, d_norm_, d_lin_qkv_, B, stream_);
                dispatch_w4a16(w_, lin.in_proj_z, d_norm_, d_lin_z_, B, stream_);
                qkv_ptr = d_lin_qkv_;
                z_ptr = d_lin_z_;
            }
            launch_gdn_projections(d_norm_, lin.in_proj_a, lin.in_proj_b, d_lin_a_, d_lin_b_, B, stream_);

            for (int b = 0; b < B; ++b) {
                const auto& sa = batch_slots_[slot_ids[b]];
                launch_causal_conv1d_silu(qkv_ptr + static_cast<int64_t>(b) * qkv_stride,
                                          sa.conv_state[lin_idx], lin.conv1d_w,
                                          1, nullptr, stream_, qkv_stride);
                launch_gated_deltanet_recurrent(
                    qkv_ptr + static_cast<int64_t>(b) * qkv_stride,
                    d_lin_a_ + static_cast<int64_t>(b) * 48,
                    d_lin_b_ + static_cast<int64_t>(b) * 48,
                    lin.A_log, lin.dt_bias, sa.ssm_state[lin_idx],
                    d_lin_core_ + static_cast<int64_t>(b) * 6144,
                    1, nullptr, nullptr, nullptr, stream_, qkv_stride);
            }
            launch_rmsnorm_gated_silu(d_lin_core_, z_ptr, lin.norm_w, d_attn_out_,
                                      B, 48, 128, ModelConfig::RMS_EPS, stream_, z_stride);
            dispatch_w4a16(w_, lin.out_proj, d_attn_out_, d_proj_out_, B, stream_);
            ++lin_idx;
        } else {
            const auto& fa = lw.full;
            const __nv_bfloat16* qg_ptr = nullptr;
            const __nv_bfloat16* k_ptr = nullptr;
            const __nv_bfloat16* v_ptr = nullptr;
            int qg_stride = 12288;
            int kv_stride = 1024;
            if (w_.has_fused_qkv) {
                dispatch_w4a16(w_, fa.qkv_proj, d_norm_, d_full_qkv_, B, stream_);
                qg_ptr = d_full_qkv_;
                k_ptr = d_full_qkv_ + 12288;
                v_ptr = d_full_qkv_ + 13312;
                qg_stride = 14336;
                kv_stride = 14336;
            } else {
                dispatch_w4a16(w_, fa.q_proj, d_norm_, d_q_gate_, B, stream_);
                dispatch_w4a16(w_, fa.k_proj, d_norm_, d_k_in_, B, stream_);
                dispatch_w4a16(w_, fa.v_proj, d_norm_, d_v_in_, B, stream_);
                qg_ptr = d_q_gate_;
                k_ptr = d_k_in_;
                v_ptr = d_v_in_;
            }

            for (int b = 0; b < B; ++b) {
                const auto& sa = batch_slots_[slot_ids[b]];
                int p = use_d_pos ? 0 : positions[b];
                const int32_t* d_p = use_d_pos ? (d_pos_batch_ + b) : nullptr;
                int kv_hint = use_d_pos ? max_ctx_ : (p + 1);
                if (kv_type_ == KvCacheType::WHT4) {
                    launch_qk_norm_rope_split_gate_wht4(
                        qg_ptr + static_cast<int64_t>(b) * qg_stride,
                        k_ptr + static_cast<int64_t>(b) * kv_stride,
                        v_ptr + static_cast<int64_t>(b) * kv_stride,
                        fa.q_norm_w, fa.k_norm_w, d_p, p, 1,
                        d_q_rot_ + static_cast<int64_t>(b) * 6144,
                        d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                        reinterpret_cast<uint8_t*>(k_cache_i8_[full_idx]),
                        reinterpret_cast<uint8_t*>(v_cache_i8_[full_idx]),
                        k_scale_[full_idx], v_scale_[full_idx],
                        ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                        qg_stride, kv_stride, sa.d_block_table);
                    launch_gqa_attention_gated_wht4(
                        d_q_rot_ + static_cast<int64_t>(b) * 6144,
                        d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                        reinterpret_cast<const uint8_t*>(k_cache_i8_[full_idx]),
                        reinterpret_cast<const uint8_t*>(v_cache_i8_[full_idx]),
                        k_scale_[full_idx], v_scale_[full_idx],
                        d_p, p, 1, kv_hint, d_gqa_split_,
                        d_attn_out_ + static_cast<int64_t>(b) * 6144, stream_,
                        sa.d_block_table);
                } else if (kv_type_ == KvCacheType::INT8) {
                    launch_qk_norm_rope_split_gate_kv8(
                        qg_ptr + static_cast<int64_t>(b) * qg_stride,
                        k_ptr + static_cast<int64_t>(b) * kv_stride,
                        v_ptr + static_cast<int64_t>(b) * kv_stride,
                        fa.q_norm_w, fa.k_norm_w, d_p, p, 1,
                        d_q_rot_ + static_cast<int64_t>(b) * 6144,
                        d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                        k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                        k_scale_[full_idx], v_scale_[full_idx],
                        ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                        qg_stride, kv_stride, sa.d_block_table);
                    launch_gqa_attention_gated_kv8(
                        d_q_rot_ + static_cast<int64_t>(b) * 6144,
                        d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                        k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                        k_scale_[full_idx], v_scale_[full_idx],
                        d_p, p, 1, kv_hint, d_gqa_split_,
                        d_attn_out_ + static_cast<int64_t>(b) * 6144, stream_,
                        sa.d_block_table);
                } else {
                    launch_qk_norm_rope_split_gate(
                        qg_ptr + static_cast<int64_t>(b) * qg_stride,
                        k_ptr + static_cast<int64_t>(b) * kv_stride,
                        v_ptr + static_cast<int64_t>(b) * kv_stride,
                        fa.q_norm_w, fa.k_norm_w, d_p, p, 1,
                        d_q_rot_ + static_cast<int64_t>(b) * 6144,
                        d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                        k_cache_[full_idx], v_cache_[full_idx],
                        ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                        qg_stride, kv_stride, sa.d_block_table);
                    launch_gqa_attention_gated(
                        d_q_rot_ + static_cast<int64_t>(b) * 6144,
                        d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                        k_cache_[full_idx], v_cache_[full_idx],
                        d_p, p, 1, kv_hint, d_gqa_split_,
                        d_attn_out_ + static_cast<int64_t>(b) * 6144, stream_,
                        sa.d_block_table);
                }
            }
            dispatch_w4a16(w_, fa.o_proj, d_attn_out_, d_proj_out_, B, stream_);
            ++full_idx;
        }

        launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, lw.post_norm, d_norm_,
                                       B, 5120, ModelConfig::RMS_EPS, stream_);

        if (w_.has_fused_qkv) {
            dispatch_w4a16(w_, lw.gate_up_proj, d_norm_, d_mlp_gate_up_, B, stream_);
            launch_swiglu_split(d_mlp_gate_up_, d_mlp_act_, B, 17408, stream_);
        } else {
            dispatch_w4a16(w_, lw.gate_proj, d_norm_, d_mlp_gate_, B, stream_);
            dispatch_w4a16(w_, lw.up_proj, d_norm_, d_mlp_up_, B, stream_);
            launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, B * 17408, stream_);
        }
        dispatch_w4a16(w_, lw.down_proj, d_mlp_act_, d_proj_out_, B, stream_);
    }

    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, w_.final_norm, d_last_hid_,
                                   B, 5120, ModelConfig::RMS_EPS, stream_);
}

void QwenEngine::run_target_batch_graph(const int* slot_ids, const int* positions, int B) {
    int mask = 0;
    for (int b = 0; b < B; ++b) mask |= (1 << slot_ids[b]);
    CUDA_CHECK(cudaMemcpyAsync(d_pos_batch_, positions, B * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    if (!graph_batch_exec_[mask]) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        launch_embed_lookup_w8(d_tok_ids_, B, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers_batch(slot_ids, positions, B, /*use_d_pos=*/true);
        dispatch_w8a16(w_, w_.lm_head, d_last_hid_, d_logits_, B, stream_);
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        CUDA_CHECK(cudaGraphInstantiate(&graph_batch_exec_[mask], g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    CUDA_CHECK(cudaGraphLaunch(graph_batch_exec_[mask], stream_));
}

void QwenEngine::run_target_layers_batch_spec(const int* slot_ids, int B, int T_ver, int kv_hint) {
    const W4Dispatch dispatch_w4a16{d_gqa_split_};
    const int M = B * T_ver;
    // Marlin uses the same split tree up to 16 rows. Legacy packed
    // weights switch from GEMV to a different MMA sum above eight rows.
    // For those weights keep one verification group per slot.
    auto project = [&](auto dispatch, const QuantLinear& matrix, const __nv_bfloat16* in, __nv_bfloat16* out) {
        const int rows = w_.is_marlin ? M : T_ver;
        for (int start = 0; start < M; start += rows) {
            dispatch(w_, matrix, in + start * matrix.K, out + start * matrix.N, rows, stream_);
        }
    };
    int lin_idx = 0;
    int full_idx = 0;

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        const LayerWeights& lw = w_.layers[l];
        if (l == 0) {
            launch_gemma_rmsnorm(d_x_, lw.input_norm, d_norm_, M, 5120, ModelConfig::RMS_EPS, stream_);
        } else {
            launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, lw.input_norm, d_norm_, M, 5120, ModelConfig::RMS_EPS, stream_);
        }

        if (!lw.is_full) {
            const auto& lin = lw.lin;
            __nv_bfloat16* qkv_ptr = nullptr;
            const __nv_bfloat16* z_ptr = nullptr;
            int qkv_stride = 10240;
            int z_stride = 6144;
            if (w_.has_fused_qkv) {
                project(dispatch_w4a16, lin.in_proj_qkvz, d_norm_, d_lin_qkvz_);
                qkv_ptr = d_lin_qkvz_;
                z_ptr = d_lin_qkvz_ + 10240;
                qkv_stride = 16384;
                z_stride = 16384;
            } else {
                project(dispatch_w4a16, lin.in_proj_qkv, d_norm_, d_lin_qkv_);
                project(dispatch_w4a16, lin.in_proj_z, d_norm_, d_lin_z_);
                qkv_ptr = d_lin_qkv_;
                z_ptr = d_lin_z_;
            }
            launch_gdn_projections(d_norm_, lin.in_proj_a, lin.in_proj_b, d_lin_a_, d_lin_b_,
                                   M, stream_, /*batch_verify=*/true);

            for (int b = 0; b < B; ++b) {
                const auto& sa = batch_slots_[slot_ids[b]];
                int64_t row_off = static_cast<int64_t>(b) * T_ver;
                __nv_bfloat16* raw_dst = sa.d_conv_raw_in + static_cast<size_t>(lin_idx) * (8ULL * 10240);
                float* dec_dst = sa.d_gdn_decay + static_cast<size_t>(lin_idx) * (8ULL * 48);
                float* kn_dst = sa.d_gdn_knorm + static_cast<size_t>(lin_idx) * (8ULL * 16 * 128);
                float* dt_dst = sa.d_gdn_delta + static_cast<size_t>(lin_idx) * (8ULL * 48 * 128);
                launch_causal_conv1d_silu(qkv_ptr + row_off * qkv_stride,
                                          sa.conv_state[lin_idx], lin.conv1d_w,
                                          T_ver, raw_dst, stream_, qkv_stride);
                // Each slot prepares and consumes its scratch on stream_ before
                // the next slot reuses it. The MLP overwrites it after attention.
                launch_gated_deltanet_recurrent(
                    qkv_ptr + row_off * qkv_stride,
                    d_lin_a_ + row_off * 48,
                    d_lin_b_ + row_off * 48,
                    lin.A_log, lin.dt_bias, sa.ssm_state[lin_idx],
                    d_lin_core_ + row_off * 6144,
                    T_ver, dec_dst, kn_dst, dt_dst, stream_, qkv_stride,
                    reinterpret_cast<float*>(d_mlp_gate_up_));
            }
            launch_rmsnorm_gated_silu(d_lin_core_, z_ptr, lin.norm_w, d_attn_out_,
                                      M, 48, 128, ModelConfig::RMS_EPS, stream_, z_stride);
            project(dispatch_w4a16, lin.out_proj, d_attn_out_, d_proj_out_);
            ++lin_idx;
        } else {
            const auto& fa = lw.full;
            const __nv_bfloat16* qg_ptr = nullptr;
            const __nv_bfloat16* k_ptr = nullptr;
            const __nv_bfloat16* v_ptr = nullptr;
            int qg_stride = 12288;
            int kv_stride = 1024;
            if (w_.has_fused_qkv) {
                project(dispatch_w4a16, fa.qkv_proj, d_norm_, d_full_qkv_);
                qg_ptr = d_full_qkv_;
                k_ptr = d_full_qkv_ + 12288;
                v_ptr = d_full_qkv_ + 13312;
                qg_stride = 14336;
                kv_stride = 14336;
            } else {
                project(dispatch_w4a16, fa.q_proj, d_norm_, d_q_gate_);
                project(dispatch_w4a16, fa.k_proj, d_norm_, d_k_in_);
                project(dispatch_w4a16, fa.v_proj, d_norm_, d_v_in_);
                qg_ptr = d_q_gate_;
                k_ptr = d_k_in_;
                v_ptr = d_v_in_;
            }

            for (int b = 0; b < B; ++b) {
                const auto& sa = batch_slots_[slot_ids[b]];
                int64_t row_off = static_cast<int64_t>(b) * T_ver;
                const int32_t* d_p = d_pos_batch_ + b;
                if (kv_type_ == KvCacheType::WHT4) {
                    launch_qk_norm_rope_split_gate_wht4(
                        qg_ptr + row_off * qg_stride,
                        k_ptr + row_off * kv_stride,
                        v_ptr + row_off * kv_stride,
                        fa.q_norm_w, fa.k_norm_w, d_p, 0, T_ver,
                        d_q_rot_ + row_off * 6144,
                        d_gate_rot_ + row_off * 6144,
                        reinterpret_cast<uint8_t*>(k_cache_i8_[full_idx]),
                        reinterpret_cast<uint8_t*>(v_cache_i8_[full_idx]),
                        k_scale_[full_idx], v_scale_[full_idx],
                        ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                        qg_stride, kv_stride, sa.d_block_table);
                    launch_gqa_attention_gated_wht4(
                        d_q_rot_ + row_off * 6144,
                        d_gate_rot_ + row_off * 6144,
                        reinterpret_cast<const uint8_t*>(k_cache_i8_[full_idx]),
                        reinterpret_cast<const uint8_t*>(v_cache_i8_[full_idx]),
                        k_scale_[full_idx], v_scale_[full_idx],
                        d_p, 0, T_ver, kv_hint, d_gqa_split_,
                        d_attn_out_ + row_off * 6144, stream_,
                        sa.d_block_table);
                } else if (kv_type_ == KvCacheType::INT8) {
                    launch_qk_norm_rope_split_gate_kv8(
                        qg_ptr + row_off * qg_stride,
                        k_ptr + row_off * kv_stride,
                        v_ptr + row_off * kv_stride,
                        fa.q_norm_w, fa.k_norm_w, d_p, 0, T_ver,
                        d_q_rot_ + row_off * 6144,
                        d_gate_rot_ + row_off * 6144,
                        k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                        k_scale_[full_idx], v_scale_[full_idx],
                        ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                        qg_stride, kv_stride, sa.d_block_table);
                    launch_gqa_attention_gated_kv8(
                        d_q_rot_ + row_off * 6144,
                        d_gate_rot_ + row_off * 6144,
                        k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                        k_scale_[full_idx], v_scale_[full_idx],
                        d_p, 0, T_ver, kv_hint, d_gqa_split_,
                        d_attn_out_ + row_off * 6144, stream_,
                        sa.d_block_table);
                } else {
                    launch_qk_norm_rope_split_gate(
                        qg_ptr + row_off * qg_stride,
                        k_ptr + row_off * kv_stride,
                        v_ptr + row_off * kv_stride,
                        fa.q_norm_w, fa.k_norm_w, d_p, 0, T_ver,
                        d_q_rot_ + row_off * 6144,
                        d_gate_rot_ + row_off * 6144,
                        k_cache_[full_idx], v_cache_[full_idx],
                        ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                        qg_stride, kv_stride, sa.d_block_table);
                    launch_gqa_attention_gated(
                        d_q_rot_ + row_off * 6144,
                        d_gate_rot_ + row_off * 6144,
                        k_cache_[full_idx], v_cache_[full_idx],
                        d_p, 0, T_ver, kv_hint, d_gqa_split_,
                        d_attn_out_ + row_off * 6144, stream_,
                        sa.d_block_table);
                }
            }
            project(dispatch_w4a16, fa.o_proj, d_attn_out_, d_proj_out_);
            ++full_idx;
        }

        launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, lw.post_norm, d_norm_,
                                       M, 5120, ModelConfig::RMS_EPS, stream_);

        if (w_.has_fused_qkv) {
            project(dispatch_w4a16, lw.gate_up_proj, d_norm_, d_mlp_gate_up_);
            launch_swiglu_split(d_mlp_gate_up_, d_mlp_act_, M, 17408, stream_);
        } else {
            project(dispatch_w4a16, lw.gate_proj, d_norm_, d_mlp_gate_);
            project(dispatch_w4a16, lw.up_proj, d_norm_, d_mlp_up_);
            launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, M * 17408, stream_);
        }
        project(dispatch_w4a16, lw.down_proj, d_mlp_act_, d_proj_out_);
    }

    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, w_.final_norm, d_last_hid_,
                                   M, 5120, ModelConfig::RMS_EPS, stream_);
    project(dispatch_w8a16, w_.lm_head, d_last_hid_, d_logits_);
}

void QwenEngine::run_target_batch_spec_graph(const int* slot_ids, const int* positions, int B, bool long_ctx) {
    int mask = 0;
    for (int b = 0; b < B; ++b) mask |= (1 << slot_ids[b]);
    int bkt = long_ctx ? 1 : 0;
    int kv_hint = long_ctx ? max_ctx_ : 128;
    int K_eff = batch_spec_k_for_b(B);
    int T_ver = K_eff + 1;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_batch_, positions, B * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    if (!graph_batch_spec_exec_[bkt][mask]) {
        int M = B * T_ver;
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        launch_embed_lookup_w8(d_tok_ids_, M, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers_batch_spec(slot_ids, B, T_ver, kv_hint);
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        CUDA_CHECK(cudaGraphInstantiate(&graph_batch_spec_exec_[bkt][mask], g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    CUDA_CHECK(cudaGraphLaunch(graph_batch_spec_exec_[bkt][mask], stream_));
}

void QwenEngine::run_batch_spec_greedy_full_graph(const int* slot_ids, const int* positions, int B, bool long_ctx) {
    int mask = 0;
    for (int b = 0; b < B; ++b) mask |= (1 << slot_ids[b]);
    int bkt = long_ctx ? 1 : 0;
    int kv_hint = long_ctx ? max_ctx_ : 128;
    int K_eff = batch_spec_k_for_b(B);
    int T_ver = K_eff + 1;
    int mtp_pos[MAX_BATCH_SLOTS];
    for (int b = 0; b < B; ++b) mtp_pos[b] = positions[b] - 1;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_batch_, positions, B * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_pos_, mtp_pos, B * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    if (!graph_batch_spec_greedy_[bkt][mask]) {
        int M = B * T_ver;
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        for (int b = 0; b < B; ++b) {
            CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_hids_ + static_cast<int64_t>(b) * 5120,
                                       batch_slots_[slot_ids[b]].d_last_hid,
                                       5120ULL * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_ + b * T_ver,
                                       d_mtp_batch_toks_ + b, sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, stream_));
        }
        for (int k = 0; k < K_eff; ++k) {
            emit_mtp_batch_ops(slot_ids, mtp_pos, B, /*use_d_pos=*/true, kv_hint);
            launch_argmax_bf16(d_mtp_logits_, B, ModelConfig::MTP_DRAFT_VOCAB,
                               d_argmax_out_, d_argmax_vals_, d_argmax_idxs_, stream_);
            for (int b = 0; b < B; ++b) {
                launch_map_draft_id(d_argmax_out_ + b, w_.mtp.draft_vocab_ids,
                                    d_tok_ids_ + (b * T_ver + 1 + k), stream_);
                if (k + 1 < K_eff) {
                    CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_toks_ + b,
                                               d_tok_ids_ + (b * T_ver + 1 + k),
                                               sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
                    launch_inc_int32(d_mtp_batch_pos_ + b, 1, stream_);
                }
            }
            if (k + 1 < K_eff) {
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_hids_, d_mtp_out_,
                                           static_cast<size_t>(B) * 5120ULL * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream_));
            }
        }
        launch_embed_lookup_w8(d_tok_ids_, M, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers_batch_spec(slot_ids, B, T_ver, kv_hint);
        launch_argmax_bf16(d_logits_, M, ModelConfig::VOCAB_SIZE,
                           d_argmax_out_, d_argmax_vals_, d_argmax_idxs_, stream_);
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        CUDA_CHECK(cudaGraphInstantiate(&graph_batch_spec_greedy_[bkt][mask], g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    CUDA_CHECK(cudaGraphLaunch(graph_batch_spec_greedy_[bkt][mask], stream_));
}

void QwenEngine::emit_mtp_forward_ops_slot(
    int slot, int T, const int32_t* d_toks, const __nv_bfloat16* d_prev_hids,
    int host_pos_start) {
    if (T <= 0 || !w_.mtp.loaded) return;
    const auto& m = w_.mtp;
    const auto& sa = batch_slots_[slot];
    int kv_hint = host_pos_start + T;

    launch_embed_lookup_w8(d_toks, T, w_.embed_tokens.packed, w_.embed_tokens.scale,
                           d_mtp_emb_, stream_);
    launch_concat_normed_mtp(d_mtp_emb_, m.pre_fc_norm_emb, d_prev_hids, m.pre_fc_norm_hid,
                             d_mtp_cat_, T, 5120, ModelConfig::RMS_EPS, stream_);
    dispatch_w8a16(w_, m.fc, d_mtp_cat_, d_mtp_hid_, T, stream_);

    launch_gemma_rmsnorm(d_mtp_hid_, m.input_norm, d_norm_, T, 5120, ModelConfig::RMS_EPS, stream_);
    const __nv_bfloat16* qg_ptr = nullptr;
    const __nv_bfloat16* k_ptr = nullptr;
    const __nv_bfloat16* v_ptr = nullptr;
    int qg_stride = 12288;
    int kv_stride = 1024;
    if (m.has_fused) {
        dispatch_w8a16(w_, m.qkv_proj, d_norm_, d_full_qkv_, T, stream_);
        qg_ptr = d_full_qkv_;
        k_ptr = d_full_qkv_ + 12288;
        v_ptr = d_full_qkv_ + 13312;
        qg_stride = 14336;
        kv_stride = 14336;
    } else {
        dispatch_w8a16(w_, m.q_proj, d_norm_, d_q_gate_, T, stream_);
        dispatch_w8a16(w_, m.k_proj, d_norm_, d_k_in_, T, stream_);
        dispatch_w8a16(w_, m.v_proj, d_norm_, d_v_in_, T, stream_);
        qg_ptr = d_q_gate_;
        k_ptr = d_k_in_;
        v_ptr = d_v_in_;
    }

    if (kv_type_ == KvCacheType::WHT4) {
        launch_qk_norm_rope_split_gate_wht4(
            qg_ptr, k_ptr, v_ptr, m.q_norm_w, m.k_norm_w, nullptr, host_pos_start, T,
            d_q_rot_, d_gate_rot_,
            reinterpret_cast<uint8_t*>(mtp_k_cache_i8_),
            reinterpret_cast<uint8_t*>(mtp_v_cache_i8_),
            mtp_k_scale_, mtp_v_scale_, ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
            qg_stride, kv_stride, sa.d_block_table);
        launch_gqa_attention_gated_wht4(
            d_q_rot_, d_gate_rot_,
            reinterpret_cast<const uint8_t*>(mtp_k_cache_i8_),
            reinterpret_cast<const uint8_t*>(mtp_v_cache_i8_),
            mtp_k_scale_, mtp_v_scale_, nullptr, host_pos_start, T, kv_hint,
            d_gqa_split_, d_attn_out_, stream_, sa.d_block_table);
    } else if (kv_type_ == KvCacheType::INT8) {
        launch_qk_norm_rope_split_gate_kv8(
            qg_ptr, k_ptr, v_ptr, m.q_norm_w, m.k_norm_w, nullptr, host_pos_start, T,
            d_q_rot_, d_gate_rot_, mtp_k_cache_i8_, mtp_v_cache_i8_,
            mtp_k_scale_, mtp_v_scale_, ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
            qg_stride, kv_stride, sa.d_block_table);
        launch_gqa_attention_gated_kv8(
            d_q_rot_, d_gate_rot_, mtp_k_cache_i8_, mtp_v_cache_i8_,
            mtp_k_scale_, mtp_v_scale_, nullptr, host_pos_start, T, kv_hint,
            d_gqa_split_, d_attn_out_, stream_, sa.d_block_table);
    } else {
        launch_qk_norm_rope_split_gate(
            qg_ptr, k_ptr, v_ptr, m.q_norm_w, m.k_norm_w, nullptr, host_pos_start, T,
            d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
            ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
            qg_stride, kv_stride, sa.d_block_table);
        launch_gqa_attention_gated(
            d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
            nullptr, host_pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_, sa.d_block_table);
    }
    dispatch_w8a16(w_, m.o_proj, d_attn_out_, d_proj_out_, T, stream_);
    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.post_norm, d_norm_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);
    if (m.has_fused) {
        dispatch_w8a16(w_, m.gate_up_proj, d_norm_, d_mlp_gate_up_, T, stream_);
        launch_swiglu_split(d_mlp_gate_up_, d_mlp_act_, T, 17408, stream_);
    } else {
        dispatch_w8a16(w_, m.gate_proj, d_norm_, d_mlp_gate_, T, stream_);
        dispatch_w8a16(w_, m.up_proj, d_norm_, d_mlp_up_, T, stream_);
        launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, T * 17408, stream_);
    }
    dispatch_w8a16(w_, m.down_proj, d_mlp_act_, d_proj_out_, T, stream_);
    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.norm_w, d_mtp_out_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);
}

void QwenEngine::emit_mtp_batch_ops(const int* slot_ids, const int* positions, int B,
                                    bool use_d_pos, int kv_hint) {
    const auto& m = w_.mtp;
    launch_embed_lookup_w8(d_mtp_batch_toks_, B, w_.embed_tokens.packed, w_.embed_tokens.scale,
                           d_mtp_emb_, stream_);
    launch_concat_normed_mtp(d_mtp_emb_, m.pre_fc_norm_emb, d_mtp_batch_hids_, m.pre_fc_norm_hid,
                             d_mtp_cat_, B, 5120, ModelConfig::RMS_EPS, stream_);
    dispatch_w8a16(w_, m.fc, d_mtp_cat_, d_mtp_hid_, B, stream_);

    launch_gemma_rmsnorm(d_mtp_hid_, m.input_norm, d_norm_, B, 5120, ModelConfig::RMS_EPS, stream_);
    const __nv_bfloat16* qg_ptr = nullptr;
    const __nv_bfloat16* k_ptr = nullptr;
    const __nv_bfloat16* v_ptr = nullptr;
    int qg_stride = 12288;
    int kv_stride = 1024;
    if (m.has_fused) {
        dispatch_w8a16(w_, m.qkv_proj, d_norm_, d_full_qkv_, B, stream_);
        qg_ptr = d_full_qkv_;
        k_ptr = d_full_qkv_ + 12288;
        v_ptr = d_full_qkv_ + 13312;
        qg_stride = 14336;
        kv_stride = 14336;
    } else {
        dispatch_w8a16(w_, m.q_proj, d_norm_, d_q_gate_, B, stream_);
        dispatch_w8a16(w_, m.k_proj, d_norm_, d_k_in_, B, stream_);
        dispatch_w8a16(w_, m.v_proj, d_norm_, d_v_in_, B, stream_);
        qg_ptr = d_q_gate_;
        k_ptr = d_k_in_;
        v_ptr = d_v_in_;
    }

    for (int b = 0; b < B; ++b) {
        const auto& sa = batch_slots_[slot_ids[b]];
        int p = use_d_pos ? 0 : positions[b];
        const int32_t* d_p = use_d_pos ? (d_mtp_batch_pos_ + b) : nullptr;
        int kh = use_d_pos ? kv_hint : (p + 1);
        if (kv_type_ == KvCacheType::WHT4) {
            launch_qk_norm_rope_split_gate_wht4(
                qg_ptr + static_cast<int64_t>(b) * qg_stride,
                k_ptr + static_cast<int64_t>(b) * kv_stride,
                v_ptr + static_cast<int64_t>(b) * kv_stride,
                m.q_norm_w, m.k_norm_w, d_p, p, 1,
                d_q_rot_ + static_cast<int64_t>(b) * 6144,
                d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                reinterpret_cast<uint8_t*>(mtp_k_cache_i8_),
                reinterpret_cast<uint8_t*>(mtp_v_cache_i8_),
                mtp_k_scale_, mtp_v_scale_,
                ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                qg_stride, kv_stride, sa.d_block_table);
            launch_gqa_attention_gated_wht4(
                d_q_rot_ + static_cast<int64_t>(b) * 6144,
                d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                reinterpret_cast<const uint8_t*>(mtp_k_cache_i8_),
                reinterpret_cast<const uint8_t*>(mtp_v_cache_i8_),
                mtp_k_scale_, mtp_v_scale_,
                d_p, p, 1, kh, d_gqa_split_,
                d_attn_out_ + static_cast<int64_t>(b) * 6144, stream_,
                sa.d_block_table);
        } else if (kv_type_ == KvCacheType::INT8) {
            launch_qk_norm_rope_split_gate_kv8(
                qg_ptr + static_cast<int64_t>(b) * qg_stride,
                k_ptr + static_cast<int64_t>(b) * kv_stride,
                v_ptr + static_cast<int64_t>(b) * kv_stride,
                m.q_norm_w, m.k_norm_w, d_p, p, 1,
                d_q_rot_ + static_cast<int64_t>(b) * 6144,
                d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                mtp_k_cache_i8_, mtp_v_cache_i8_,
                mtp_k_scale_, mtp_v_scale_,
                ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                qg_stride, kv_stride, sa.d_block_table);
            launch_gqa_attention_gated_kv8(
                d_q_rot_ + static_cast<int64_t>(b) * 6144,
                d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                mtp_k_cache_i8_, mtp_v_cache_i8_,
                mtp_k_scale_, mtp_v_scale_,
                d_p, p, 1, kh, d_gqa_split_,
                d_attn_out_ + static_cast<int64_t>(b) * 6144, stream_,
                sa.d_block_table);
        } else {
            launch_qk_norm_rope_split_gate(
                qg_ptr + static_cast<int64_t>(b) * qg_stride,
                k_ptr + static_cast<int64_t>(b) * kv_stride,
                v_ptr + static_cast<int64_t>(b) * kv_stride,
                m.q_norm_w, m.k_norm_w, d_p, p, 1,
                d_q_rot_ + static_cast<int64_t>(b) * 6144,
                d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                mtp_k_cache_, mtp_v_cache_,
                ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                qg_stride, kv_stride, sa.d_block_table);
            launch_gqa_attention_gated(
                d_q_rot_ + static_cast<int64_t>(b) * 6144,
                d_gate_rot_ + static_cast<int64_t>(b) * 6144,
                mtp_k_cache_, mtp_v_cache_,
                d_p, p, 1, kh, d_gqa_split_,
                d_attn_out_ + static_cast<int64_t>(b) * 6144, stream_,
                sa.d_block_table);
        }
    }
    dispatch_w8a16(w_, m.o_proj, d_attn_out_, d_proj_out_, B, stream_);
    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.post_norm, d_norm_,
                                   B, 5120, ModelConfig::RMS_EPS, stream_);
    if (m.has_fused) {
        dispatch_w8a16(w_, m.gate_up_proj, d_norm_, d_mlp_gate_up_, B, stream_);
        launch_swiglu_split(d_mlp_gate_up_, d_mlp_act_, B, 17408, stream_);
    } else {
        dispatch_w8a16(w_, m.gate_proj, d_norm_, d_mlp_gate_, B, stream_);
        dispatch_w8a16(w_, m.up_proj, d_norm_, d_mlp_up_, B, stream_);
        launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, B * 17408, stream_);
    }
    dispatch_w8a16(w_, m.down_proj, d_mlp_act_, d_proj_out_, B, stream_);
    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.norm_w, d_mtp_out_,
                                   B, 5120, ModelConfig::RMS_EPS, stream_);
    dispatch_w8a16(w_, m.draft_lm_head, d_mtp_out_, d_mtp_logits_, B, stream_);
}

void QwenEngine::start_scheduler_if_needed() {
    std::lock_guard<std::mutex> lk(sched_mu_);
    if (!sched_started_) {
        sched_stop_ = false;
        sched_started_ = true;
        sched_thread_ = std::thread(&QwenEngine::scheduler_loop, this);
    }
}

void QwenEngine::stop_scheduler() {
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        if (!sched_started_) return;
        sched_stop_ = true;
    }
    sched_cv_.notify_all();
    if (sched_thread_.joinable()) sched_thread_.join();
    sched_started_ = false;
}

GenStats QwenEngine::generate_concurrent(
    const std::vector<int32_t>& prompt_tokens,
    const GenParams& params,
    std::vector<int32_t>& out_tokens,
    const std::function<bool(int32_t tok, const std::string& text_chunk)>& on_piece,
    const std::function<void()>& on_admit) {
    start_scheduler_if_needed();
    ConcurrentReq req;
    req.prompt_tokens = &prompt_tokens;
    req.params = params;
    if (req.params.images && req.params.images->empty()) req.params.images = nullptr;
    req.out_tokens = &out_tokens;
    req.on_piece = on_piece;
    req.on_admit = on_admit;
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        pending_reqs_.push_back(&req);
        pending_count_.fetch_add(1, std::memory_order_release);
    }
    sched_cv_.notify_one();

    std::unique_lock<std::mutex> lk(req.mu);
    req.cv.wait(lk, [&] { return req.done; });
    if (req.error) std::rethrow_exception(req.error);
    return req.stats;
}

int QwenEngine::queued_pages(const ConcurrentReq& req) const {
    return batch_pages(max_ctx_, static_cast<int>(req.prompt_tokens->size()), req.params.max_tokens,
                       w_.mtp.loaded && req.params.mtp_steps > 0, 0);
}

// The scheduler is the only consumer. A fitting FIFO head stays at the
// front until pop_pending, even if another producer appends a request.
bool QwenEngine::head_fits_locked(int available) const {
    if (pending_reqs_.empty()) return false;
    const auto& head = *pending_reqs_.front();
    return !solo_only(head.params) && queued_pages(head) <= available;
}

void QwenEngine::scheduler_loop() {
    struct ActiveSlot {
        int slot_id = -1;
        ConcurrentReq* req = nullptr;
        std::vector<int32_t> blocks;
        std::vector<int32_t> tokens;
        int pos = 0;
        int32_t next_tok = 0;
        uint64_t rng = 0;
        bool has_mtp_kv = false;  // All pairs through pos - 2 are present.
        bool in_thinking = false;
        int think_tokens = 0;
        int last_ckpt_pos = 0;
        size_t max_stop_len = 0;
        StreamUtf8Decoder utf8_dec;
        std::string accum_text;
        GenStats stats;
        std::chrono::steady_clock::time_point t_prefill;
    };

    auto finish_req = [&](ConcurrentReq* req, const GenStats& st, std::exception_ptr err) {
        // The caller owns req on its stack and may return as soon as it
        // observes done, even before a notification on a spurious wake.
        std::lock_guard<std::mutex> lk(req->mu);
        req->stats = st;
        req->error = err;
        req->done = true;
        req->cv.notify_one();
    };

    // The penalty scratch belongs to the engine. Reload just this slot's
    // history before sampling. Each call synchronizes before the next slot.
    auto sample_slot = [&](ActiveSlot& as, int row, bool consuming_pending) {
        const auto& gp = as.req->params;
        if (gp.repetition_penalty != 1.0f || gp.presence_penalty != 0.0f) {
            sync_seen_tokens_from_prefix(as.tokens);
            if (consuming_pending) mark_seen_token(as.next_tok);
            int uploaded = 0;
            upload_new_seen_tokens(uploaded);
        }
        float prob = 0.0f;
        int32_t token = 0;
        sample_target_probs_row(row, gp, as.rng, nullptr, nullptr, token, prob);
        return token;
    };

    auto emit_slot_tok = [&](ActiveSlot& as, int32_t tok) -> bool {
        as.req->out_tokens->push_back(tok);
        as.stats.gen_tokens++;
        m_gen_tokens_live_.fetch_add(1, std::memory_order_relaxed);
        if (as.in_thinking) {
            if (tok == Tokenizer::TOK_THINK_END) as.in_thinking = false;
            else ++as.think_tokens;
        }
        if (as.req->params.stop_on_eos && tok_.is_eos(tok)) return false;

        std::string piece = as.utf8_dec.push_token(tok_, tok, true);
        if (as.max_stop_len > 0 && !piece.empty()) {
            as.accum_text += piece;
            size_t scan_from = (as.accum_text.size() > as.max_stop_len + piece.size() + 8)
                ? (as.accum_text.size() - as.max_stop_len - piece.size() - 8) : 0;
            for (const auto& st : as.req->params.stop_sequences) {
                if (!st.empty() && as.accum_text.find(st, scan_from) != std::string::npos) {
                    as.stats.stopped_by_stop_seq = true;
                    if (as.req->on_piece) as.req->on_piece(tok, piece);
                    return false;
                }
            }
        }
        if (as.req->on_piece && !as.req->on_piece(tok, piece)) return false;
        return as.stats.gen_tokens < as.req->params.max_tokens;
    };

    auto budget_due = [](const ActiveSlot& as) {
        return as.in_thinking && as.req->params.reasoning_budget >= 0 &&
               as.think_tokens >= as.req->params.reasoning_budget;
    };

    // Both single-step and verified slots leave the boundary token pending.
    // Feed it once, then checkpoint the actual final hidden row in either path.
    auto close_thinking = [&](ActiveSlot& as) {
        as.in_thinking = false;
        as.stats.reasoning_budget_triggered = true;
        m_reasoning_budget_hits_.fetch_add(1, std::memory_order_relaxed);
        std::vector<int32_t> feed{as.next_tok};
        for (int32_t ct : think_close_toks_) {
            feed.push_back(ct);
            if (!emit_slot_tok(as, ct)) return false;
        }
        const int fl = static_cast<int>(feed.size());
        if (as.pos + fl >= max_ctx_) return false;
        const int prev = as.has_mtp_kv ? 1 : 0;
        ensure_blocks_writable_slot(as.slot_id, as.blocks, as.pos - prev, fl + prev);
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, feed.data(), fl * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));
        launch_embed_lookup_w8(d_tok_ids_, fl, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers_slot(as.slot_id, fl, as.pos);
        auto* last = batch_slots_[as.slot_id].d_last_hid;
        if (as.has_mtp_kv) {
            emit_mtp_forward_ops_slot(as.slot_id, 1, d_tok_ids_, last, as.pos - 1);
            if (fl >= 2) emit_mtp_forward_ops_slot(as.slot_id, fl - 1, d_tok_ids_ + 1, d_last_hid_, as.pos);
        }
        CUDA_CHECK(cudaMemcpyAsync(last, d_last_hid_ + static_cast<int64_t>(fl - 1) * 5120,
                                   5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        as.tokens.insert(as.tokens.end(), feed.begin(), feed.end());
        as.pos += fl;
        dispatch_w8a16(w_, w_.lm_head, last, d_logits_, 1, stream_);
        if (as.req->params.temperature <= 0.0f) {
            launch_argmax_bf16(d_logits_, 1, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                               d_argmax_vals_, d_argmax_idxs_, stream_);
            CUDA_CHECK(cudaMemcpyAsync(&as.next_tok, d_argmax_out_, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            as.next_tok = sample_slot(as, 0, false);
        }
        return emit_slot_tok(as, as.next_tok);
    };

    auto retire_slot = [&](ActiveSlot& as, std::exception_ptr err) {
        if (!err && as.req->on_piece) {
            std::string tail = as.utf8_dec.flush();
            if (!tail.empty()) as.req->on_piece(-1, tail);
        }
        if (!err && prefix_cache_slots_ > 0 && as.req->params.enable_prefix_cache &&
            as.pos >= 64 && (as.pos > as.last_ckpt_pos || as.stats.gen_tokens > 0)) {
            save_prefix_from_slot(as.slot_id, as.tokens, as.blocks, false, as.has_mtp_kv);
        }
        release_slot_blocks(as.blocks);
        as.stats.decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - as.t_prefill).count();
        finish_req(as.req, as.stats, err);
    };

    std::vector<ActiveSlot> active;
    std::vector<bool> slot_in_use(num_batch_slots_, false);

    auto pop_pending = [&]() -> ConcurrentReq* {
        std::lock_guard<std::mutex> lk(sched_mu_);
        if (pending_reqs_.empty()) return nullptr;
        // One shared pool backs all slots. Delay admission in FIFO order
        // when a later decode or COW could exhaust it mid-graph.
        int available = num_kv_blocks_;
        for (const auto& as : active) {
            available -= batch_pages(max_ctx_, as.stats.prompt_tokens, as.req->params.max_tokens,
                                     as.has_mtp_kv, static_cast<int>(as.blocks.size()));
        }
        if (!head_fits_locked(available)) return nullptr;
        ConcurrentReq* r = pending_reqs_.front();
        pending_reqs_.pop_front();
        pending_count_.fetch_sub(1, std::memory_order_release);
        return r;
    };

    auto admit_to_slot = [&](ConcurrentReq* req, int s) -> bool {
        ActiveSlot as;
        as.slot_id = s;
        as.req = req;
        as.req->out_tokens->clear();
        as.stats.prompt_tokens = static_cast<int>(req->prompt_tokens->size());
        as.rng = req->params.seed;
        as.has_mtp_kv = w_.mtp.loaded && req->params.mtp_steps > 0;
        as.in_thinking = req->params.start_in_thinking;
        for (const auto& st : req->params.stop_sequences) {
            if (st.size() > as.max_stop_len) as.max_stop_len = st.size();
        }
        if (req->on_admit) req->on_admit();

        try {
            const auto& prompt = *req->prompt_tokens;
            int N = static_cast<int>(prompt.size());
            if (prompt.empty() || req->params.max_tokens <= 0) {
                finish_req(req, as.stats, nullptr);
                return false;
            }
            if (N >= max_ctx_) {
                throw std::runtime_error("Prompt length exceeded max_ctx");
            }

            auto t_start = std::chrono::steady_clock::now();
            // Slot zero aliases the solo arenas. A direct batch admission
            // replaces their contents, invalidating the previous live key.
            // Detached checkpoints remain available for reuse.
            if (s == 0 && (cur_pos_ > 0 || !active_blocks_.empty())) reset_state();
            int cached = 0;
            prune_invalid_checkpoints();
            if (req->params.enable_prefix_cache) {
                m_prefix_queries_.fetch_add(1, std::memory_order_relaxed);
                uint64_t best_id = 0;
                size_t best_len = 0;
                for (const auto& ck : prefix_checkpoints_) {
                    if (as.has_mtp_kv && !ck.has_mtp_kv) continue;
                    size_t lcp = common_prefix_len(ck.tokens, prompt);
                    if (lcp == ck.tokens.size() && lcp < static_cast<size_t>(N) && lcp > best_len) {
                        best_id = ck.id;
                        best_len = lcp;
                    }
                }
                if (best_id != 0 && restore_prefix_to_slot(s, best_id, as.blocks, as.tokens, as.pos)) {
                    cached = as.pos;
                    m_prefix_hits_.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (cached == 0) {
                as.pos = 0;
                as.tokens.clear();
                constexpr size_t conv_bytes = ModelConfig::NUM_LINEAR * 10240ULL * 3 * sizeof(__nv_bfloat16);
                constexpr size_t ssm_bytes = ModelConfig::NUM_LINEAR * 48ULL * 128 * 128 * sizeof(float);
                CUDA_CHECK(cudaMemsetAsync(batch_slots_[s].conv_buf, 0, conv_bytes, stream_));
                CUDA_CHECK(cudaMemsetAsync(batch_slots_[s].ssm_buf, 0, ssm_bytes, stream_));
            }
            as.stats.cached_tokens = cached;
            as.last_ckpt_pos = cached;

            int offset = cached;
            while (offset < N) {
                int c = std::min(N - offset, MAX_CHUNK);
                // The first MTP pair updates the *preceding* position,
                // which can still be a shared page at a prefix boundary.
                const int prev = as.has_mtp_kv && offset > 0 ? 1 : 0;
                ensure_blocks_writable_slot(s, as.blocks, as.pos - prev, c + prev);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, prompt.data() + offset,
                                           c * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                launch_embed_lookup_w8(d_tok_ids_, c, w_.embed_tokens.packed, w_.embed_tokens.scale,
                                       d_x_, stream_);
                run_target_layers_slot(s, c, as.pos);
                if (as.has_mtp_kv) {
                    if (offset > 0) {
                        emit_mtp_forward_ops_slot(s, 1, d_tok_ids_, batch_slots_[s].d_last_hid, as.pos - 1);
                    }
                    if (c >= 2) {
                        emit_mtp_forward_ops_slot(s, c - 1, d_tok_ids_ + 1, d_last_hid_, as.pos);
                    }
                }
                CUDA_CHECK(cudaMemcpyAsync(batch_slots_[s].d_last_hid,
                                           d_last_hid_ + static_cast<int64_t>(c - 1) * 5120,
                                           5120ULL * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream_));
                as.pos += c;
                for (int i = 0; i < c; ++i) as.tokens.push_back(prompt[offset + i]);
                offset += c;
            }

            // Sample first token from last prompt position
            dispatch_w8a16(w_, w_.lm_head, batch_slots_[s].d_last_hid, d_logits_, 1, stream_);
            if (req->params.temperature <= 0.0f) {
                launch_argmax_bf16(d_logits_, 1, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                                   d_argmax_vals_, d_argmax_idxs_, stream_);
                CUDA_CHECK(cudaMemcpyAsync(&as.next_tok, d_argmax_out_, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                as.next_tok = sample_slot(as, 0, false);
            }

            if (prefix_cache_slots_ > 0 && req->params.enable_prefix_cache && N - cached >= 64) {
                save_prefix_from_slot(s, as.tokens, as.blocks, false, as.has_mtp_kv);
                as.last_ckpt_pos = as.pos;
            }

            as.t_prefill = std::chrono::steady_clock::now();
            as.stats.prefill_ms = std::chrono::duration<double, std::milli>(as.t_prefill - t_start).count();
            as.stats.first_token_ms = as.stats.prefill_ms;

            if (!emit_slot_tok(as, as.next_tok) || (budget_due(as) && !close_thinking(as))) {
                retire_slot(as, nullptr);
                return false;
            }

            slot_in_use[s] = true;
            active.push_back(std::move(as));
            return true;
        } catch (...) {
            release_slot_blocks(as.blocks);
            finish_req(req, as.stats, std::current_exception());
            return false;
        }
    };

    while (true) {
        if (active.empty()) {
            ConcurrentReq* req = nullptr;
            bool batchable = false;
            bool start_batch = false;
            {
                std::unique_lock<std::mutex> lk(sched_mu_);
                sched_cv_.wait(lk, [&] { return sched_stop_ || !pending_reqs_.empty(); });
                if (sched_stop_ && pending_reqs_.empty()) break;
                req = pending_reqs_.front();
                pending_reqs_.pop_front();
                pending_count_.fetch_sub(1, std::memory_order_release);
                batchable = num_batch_slots_ >= 2 && !solo_only(req->params);
                start_batch = batchable && head_fits_locked(num_kv_blocks_ - queued_pages(*req));
            }

            // Preserve solo speculation until a second request can actually run.
            if (!start_batch) {
                if (req->on_admit) req->on_admit();
                SoloHandoff handoff;
                try {
                    GenStats st = generate_internal(*req->prompt_tokens, req->params, *req->out_tokens,
                                                    req->on_piece,
                                                    batchable ? &handoff : nullptr);
                    if (!handoff.active) {
                        finish_req(req, st, nullptr);
                        continue;
                    }
                    // Seamless handoff of live slot 0 into continuous batching!
                    ActiveSlot as;
                    as.slot_id = 0;
                    as.req = req;
                    as.blocks = std::move(active_blocks_);
                    active_blocks_.clear();
                    as.tokens = std::move(active_tokens_);
                    active_tokens_.clear();
                    as.pos = cur_pos_;
                    as.has_mtp_kv = w_.mtp.loaded && req->params.mtp_steps > 0 &&
                                    mtp_kv_valid_len_ >= as.pos - 1;
                    cur_pos_ = 0;
                    mtp_kv_valid_len_ = 0;
                    mtp_last_synced_tok_ = -1;
                    as.next_tok = handoff.next_tok;
                    as.rng = handoff.rng;
                    as.in_thinking = handoff.in_thinking;
                    as.think_tokens = handoff.think_tokens;
                    as.last_ckpt_pos = handoff.last_ckpt_pos;
                    for (const auto& sseq : req->params.stop_sequences) {
                        if (sseq.size() > as.max_stop_len) as.max_stop_len = sseq.size();
                    }
                    as.utf8_dec = std::move(handoff.utf8_dec);
                    as.accum_text = std::move(handoff.accum_text);
                    as.stats = handoff.stats;
                    as.t_prefill = handoff.t_prefill;
                    slot_in_use[0] = true;
                    active.push_back(std::move(as));
                } catch (...) {
                    finish_req(req, GenStats{}, std::current_exception());
                    continue;
                }
            } else {
                // Multiple requests already queued: admit first directly into slot 0
                admit_to_slot(req, 0);
            }
        }

        // Admit any pending requests into free batch slots
        while (static_cast<int>(active.size()) < num_batch_slots_) {
            ConcurrentReq* next_req = pop_pending();
            if (!next_req) break;
            int free_s = -1;
            for (int s = 0; s < num_batch_slots_; ++s) {
                if (!slot_in_use[s]) { free_s = s; break; }
            }
            if (free_s < 0) break;
            admit_to_slot(next_req, free_s);
        }

        if (active.empty()) continue;

        // Sort active by slot_id so bitmask uniquely identifies the exact slot_ids ordering for CUDA graph cache
        std::sort(active.begin(), active.end(),
                  [](const auto& a, const auto& b) { return a.slot_id < b.slot_id; });

        int B = static_cast<int>(active.size());
        int K_eff = batch_spec_k_for_b(B);
        int T_ver = K_eff + 1;
        int slot_ids[MAX_BATCH_SLOTS];
        int positions[MAX_BATCH_SLOTS];
        int32_t h_toks[MAX_BATCH_SLOTS];
        bool all_greedy = true;
        bool can_batch_mtp = (B >= 2) && w_.mtp.loaded;

        for (int b = 0; b < B; ++b) {
            auto& as = active[b];
            slot_ids[b] = as.slot_id;
            positions[b] = as.pos;
            h_toks[b] = as.next_tok;
            if (as.req->params.temperature > 0.0f) all_greedy = false;
            if (!as.has_mtp_kv ||
                as.pos < 1 ||
                as.pos + T_ver + 2 > max_ctx_ ||
                (as.req->params.max_tokens - as.stats.gen_tokens) < 2 ||
                as.req->params.repetition_penalty != 1.0f ||
                as.req->params.presence_penalty != 0.0f) {
                can_batch_mtp = false;
            }
        }

        if (can_batch_mtp) {
            // Adaptive Batched MTP Speculative Decoding (B=2->K=5 M=12, B=3->K=4 M=15, B=4->K=3 M=16!)
            int max_pos = 0;
            for (int b = 0; b < B; ++b) {
                if (positions[b] > max_pos) max_pos = positions[b];
                ensure_blocks_writable_slot(active[b].slot_id, active[b].blocks,
                                            std::max(0, active[b].pos - 1), T_ver + 2);
                active[b].stats.draft_proposed += K_eff;
                m_draft_proposed_.fetch_add(K_eff, std::memory_order_relaxed);
                for (int k = 0; k < K_eff; ++k) {
                    active[b].stats.draft_proposed_per_pos[k]++;
                    m_draft_prop_pos_[k].fetch_add(1, std::memory_order_relaxed);
                }
            }
            const bool long_ctx = batch_full_splits(max_ctx_, max_pos, T_ver);

            int32_t draft_tok[MAX_BATCH_SLOTS][MAX_BATCH_SPEC_K] = {};
            int n_acc_arr[MAX_BATCH_SLOTS] = {};
            int32_t bonus_arr[MAX_BATCH_SLOTS] = {};

            if (all_greedy) {
                // FUSED SINGLE-CUDA-GRAPH: K_eff-step MTP draft + M=B*T_ver target verify + argmax -> 1 sync!
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_toks_, h_toks, B * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                run_batch_spec_greedy_full_graph(slot_ids, positions, B, long_ctx);
                int32_t ver_toks[MAX_BATCH_SPEC_ROWS] = {};
                int32_t target_picks[MAX_BATCH_SPEC_ROWS] = {};
                CUDA_CHECK(cudaMemcpyAsync(ver_toks, d_tok_ids_,
                                           static_cast<size_t>(B * T_ver) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(target_picks, d_argmax_out_,
                                           static_cast<size_t>(B * T_ver) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                for (int b = 0; b < B; ++b) {
                    for (int k = 0; k < K_eff; ++k) {
                        draft_tok[b][k] = ver_toks[b * T_ver + 1 + k];
                    }
                    int n_acc = 0;
                    while (n_acc < K_eff &&
                           target_picks[b * T_ver + n_acc] == draft_tok[b][n_acc]) {
                        ++n_acc;
                    }
                    n_acc_arr[b] = n_acc;
                    bonus_arr[b] = target_picks[b * T_ver + n_acc];
                }
            } else {
                // ZERO-SYNC DRAFTING + CUDA-GRAPHED M=B*T_ver VERIFY + ZERO-SYNC REJECTION -> 1 sync total!
                int mtp_pos[MAX_BATCH_SLOTS];
                float h_draft_u[MAX_BATCH_SLOTS * MAX_BATCH_SPEC_K];
                float h_spec_u[MAX_BATCH_SLOTS * (MAX_BATCH_SPEC_K + 1)];
                for (int b = 0; b < B; ++b) {
                    mtp_pos[b] = positions[b] - 1;
                    for (int k = 0; k < K_eff; ++k) {
                        h_draft_u[b * K_eff + k] = rand_uniform01(active[b].rng);
                    }
                    for (int d = 0; d <= K_eff; ++d) {
                        h_spec_u[b * T_ver + d] = rand_uniform01(active[b].rng);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_hids_ + static_cast<int64_t>(b) * 5120,
                                               batch_slots_[slot_ids[b]].d_last_hid,
                                               5120ULL * sizeof(__nv_bfloat16),
                                               cudaMemcpyDeviceToDevice, stream_));
                }
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_toks_, h_toks, B * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_batch_draft_u_, h_draft_u,
                                           static_cast<size_t>(B * K_eff) * sizeof(float),
                                           cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_batch_spec_u_, h_spec_u,
                                           static_cast<size_t>(B * T_ver) * sizeof(float),
                                           cudaMemcpyHostToDevice, stream_));
                for (int b = 0; b < B; ++b) {
                    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_ + b * T_ver,
                                               d_mtp_batch_toks_ + b, sizeof(int32_t),
                                               cudaMemcpyDeviceToDevice, stream_));
                }

                for (int k = 0; k < K_eff; ++k) {
                    emit_mtp_batch_ops(slot_ids, mtp_pos, B);
                    for (int b = 0; b < B; ++b) {
                        const auto& gp = active[b].req->params;
                        const __nv_bfloat16* row_logits = d_mtp_logits_ +
                            static_cast<int64_t>(b) * ModelConfig::MTP_DRAFT_VOCAB;
                        if (gp.temperature <= 0.0f) {
                            launch_argmax_bf16(row_logits, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                               d_argmax_out_, d_argmax_vals_, d_argmax_idxs_, stream_);
                            launch_map_draft_id(d_argmax_out_, w_.mtp.draft_vocab_ids,
                                                d_tok_ids_ + (b * T_ver + 1 + k), stream_);
                        } else {
                            float* probs_dst = d_mtp_batch_probs_ +
                                (static_cast<size_t>(b) * K_eff + k) * ModelConfig::MTP_DRAFT_VOCAB;
                            launch_softmax_probs_bf16(row_logits, probs_dst, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                                      1.0f / gp.temperature, gp.min_p,
                                                      d_sample_scratch_, stream_);
                            if (gp.top_p < 0.9999f || (gp.top_k > 0 && gp.top_k < ModelConfig::MTP_DRAFT_VOCAB)) {
                                launch_topk_topp_filter_probs(probs_dst, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                                              gp.top_k, gp.top_p, d_sample_scratch_, stream_);
                            }
                            launch_sample_from_probs(probs_dst, nullptr, ModelConfig::MTP_DRAFT_VOCAB, 0.0f,
                                                     d_batch_draft_u_ + (b * K_eff + k),
                                                     d_sample_tok_,
                                                     d_mtp_batch_dprobs_ + (b * K_eff + k),
                                                     d_sample_scratch_, stream_);
                            launch_map_draft_id(d_sample_tok_, w_.mtp.draft_vocab_ids,
                                                d_tok_ids_ + (b * T_ver + 1 + k), stream_);
                        }
                        if (k + 1 < K_eff) {
                            CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_toks_ + b,
                                                       d_tok_ids_ + (b * T_ver + 1 + k),
                                                       sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
                        }
                    }
                    if (k + 1 < K_eff) {
                        CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_hids_, d_mtp_out_,
                                                   static_cast<size_t>(B) * 5120ULL * sizeof(__nv_bfloat16),
                                                   cudaMemcpyDeviceToDevice, stream_));
                        for (int b = 0; b < B; ++b) mtp_pos[b] += 1;
                    }
                }

                run_target_batch_spec_graph(slot_ids, positions, B, long_ctx);

                bool any_greedy_slot = false;
                for (int b = 0; b < B; ++b) {
                    const auto& gp = active[b].req->params;
                    const __nv_bfloat16* slot_logits = d_logits_ +
                        static_cast<int64_t>(b * T_ver) * ModelConfig::VOCAB_SIZE;
                    if (gp.temperature <= 0.0f) {
                        any_greedy_slot = true;
                        launch_argmax_bf16(slot_logits, T_ver, ModelConfig::VOCAB_SIZE,
                                           d_argmax_out_ + b * T_ver,
                                           d_argmax_vals_, d_argmax_idxs_, stream_);
                    } else {
                        launch_softmax_probs_bf16(slot_logits, d_probs_f32_, T_ver, ModelConfig::VOCAB_SIZE,
                                                  1.0f / gp.temperature, gp.min_p, d_sample_scratch_, stream_);
                        if (gp.top_p < 0.9999f || (gp.top_k > 0 && gp.top_k < ModelConfig::VOCAB_SIZE)) {
                            launch_topk_topp_filter_probs(d_probs_f32_, T_ver, ModelConfig::VOCAB_SIZE,
                                                          gp.top_k, gp.top_p, d_sample_scratch_, stream_);
                        }
                        launch_spec_accept_decide(d_probs_f32_, d_tok_ids_ + b * T_ver + 1,
                                                  d_mtp_batch_dprobs_ + b * K_eff,
                                                  d_batch_spec_u_ + b * T_ver,
                                                  K_eff, ModelConfig::VOCAB_SIZE,
                                                  false, d_batch_accepted_ + b, stream_);
                        launch_spec_build_bonus_row(d_probs_f32_,
                                                    d_mtp_batch_probs_ + static_cast<size_t>(b) * K_eff * ModelConfig::MTP_DRAFT_VOCAB,
                                                    w_.mtp.draft_vocab_ids,
                                                    d_tok_ids_ + b * T_ver + 1, d_batch_accepted_ + b,
                                                    K_eff, ModelConfig::VOCAB_SIZE, ModelConfig::MTP_DRAFT_VOCAB,
                                                    false, d_residual_row_, stream_);
                        launch_sample_from_probs(d_residual_row_, d_probs_f32_, ModelConfig::VOCAB_SIZE, 0.0f,
                                                 d_batch_spec_u_ + b * T_ver + K_eff,
                                                 d_batch_bonus_tok_ + b, d_sample_prob_,
                                                 d_sample_scratch_, stream_, d_batch_accepted_ + b);
                    }
                }

                int32_t ver_toks[MAX_BATCH_SPEC_ROWS] = {};
                int32_t greedy_picks[MAX_BATCH_SPEC_ROWS] = {};
                CUDA_CHECK(cudaMemcpyAsync(ver_toks, d_tok_ids_,
                                           static_cast<size_t>(B * T_ver) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(n_acc_arr, d_batch_accepted_, B * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(bonus_arr, d_batch_bonus_tok_, B * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                if (any_greedy_slot) {
                    CUDA_CHECK(cudaMemcpyAsync(greedy_picks, d_argmax_out_,
                                               static_cast<size_t>(B * T_ver) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream_));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                for (int b = 0; b < B; ++b) {
                    for (int k = 0; k < K_eff; ++k) {
                        draft_tok[b][k] = ver_toks[b * T_ver + 1 + k];
                    }
                    if (active[b].req->params.temperature <= 0.0f) {
                        int n_acc = 0;
                        while (n_acc < K_eff &&
                               greedy_picks[b * T_ver + n_acc] == draft_tok[b][n_acc]) {
                            ++n_acc;
                        }
                        n_acc_arr[b] = n_acc;
                        bonus_arr[b] = greedy_picks[b * T_ver + n_acc];
                    }
                }
            }

            // Stop, cancellation and budget decisions can truncate a run of
            // matching drafts. Commit only the rows represented by the slot's
            // token history. Finish all commits before a forced forward reuses
            // the shared token and hidden buffers.
            bool continuing[MAX_BATCH_SLOTS] = {};
            for (int b = B - 1; b >= 0; --b) {
                auto& as = active[b];
                const int keep_steps = consume_verified_batch(
                    as.tokens, as.next_tok, draft_tok[b], n_acc_arr[b], bonus_arr[b],
                    [&](int32_t token) {
                        continuing[b] = emit_slot_tok(as, token);
                        return continuing[b] && !budget_due(as);
                    });
                as.pos += keep_steps;
                const int emitted_matches = std::min(n_acc_arr[b], keep_steps);
                as.stats.draft_accepted += emitted_matches;
                m_draft_accepted_.fetch_add(emitted_matches, std::memory_order_relaxed);
                for (int d = 0; d < emitted_matches; ++d) {
                    as.stats.draft_accepted_per_pos[d]++;
                    m_draft_acc_pos_[d].fetch_add(1, std::memory_order_relaxed);
                }

                const auto& sa = batch_slots_[slot_ids[b]];
                const int consumed_matches = keep_steps - 1;
                launch_conv_commit_compact(sa.conv_buf, sa.d_conv_raw_in, keep_steps, stream_);
                launch_gdn_commit_compact(sa.ssm_buf, sa.d_gdn_decay, sa.d_gdn_knorm, sa.d_gdn_delta,
                                          keep_steps, stream_);
                CUDA_CHECK(cudaMemcpyAsync(sa.d_last_hid,
                                           d_last_hid_ + static_cast<int64_t>(b * T_ver + consumed_matches) * 5120,
                                           5120ULL * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream_));
                if (consumed_matches > 0) {
                    emit_mtp_forward_ops_slot(slot_ids[b], consumed_matches,
                                              d_tok_ids_ + b * T_ver + 1,
                                              d_last_hid_ + static_cast<int64_t>(b * T_ver) * 5120,
                                              positions[b]);
                }
            }

            for (int b = B - 1; b >= 0; --b) {
                auto& as = active[b];
                bool keep = continuing[b];
                if (keep && budget_due(as)) keep = close_thinking(as);
                if (!keep) {
                    int sid = as.slot_id;
                    retire_slot(as, nullptr);
                    slot_in_use[sid] = false;
                    active.erase(active.begin() + b);
                }
            }
            continue;
        }

        // Fallback: 1-token-per-slot CUDA-graphed batched decode (B=1 or non-MTP edge cases)
        for (int b = 0; b < B; ++b) {
            const int prev = active[b].has_mtp_kv ? 1 : 0;
            ensure_blocks_writable_slot(active[b].slot_id, active[b].blocks, active[b].pos - prev, 1 + prev);
        }

        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, h_toks, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        run_target_batch_graph(slot_ids, positions, B);
        for (int b = 0; b < B; ++b) {
            // A temporary fallback can be followed by a speculative batch.
            // Fill the missing pair before overwriting its previous hidden row.
            if (active[b].has_mtp_kv) {
                emit_mtp_forward_ops_slot(slot_ids[b], 1, d_tok_ids_ + b,
                                          batch_slots_[slot_ids[b]].d_last_hid, positions[b] - 1);
            }
            CUDA_CHECK(cudaMemcpyAsync(batch_slots_[slot_ids[b]].d_last_hid,
                                       d_last_hid_ + static_cast<int64_t>(b) * 5120,
                                       5120ULL * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream_));
        }

        int32_t sampled[MAX_BATCH_SLOTS] = {};
        if (all_greedy) {
            launch_argmax_bf16(d_logits_, B, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                               d_argmax_vals_, d_argmax_idxs_, stream_);
            CUDA_CHECK(cudaMemcpyAsync(sampled, d_argmax_out_, B * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            for (int b = 0; b < B; ++b) {
                const auto& gp = active[b].req->params;
                if (gp.temperature <= 0.0f) {
                    launch_argmax_bf16(d_logits_ + static_cast<int64_t>(b) * ModelConfig::VOCAB_SIZE,
                                       1, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                                       d_argmax_vals_, d_argmax_idxs_, stream_);
                    CUDA_CHECK(cudaMemcpyAsync(&sampled[b], d_argmax_out_, sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream_));
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                } else {
                    sampled[b] = sample_slot(active[b], b, true);
                }
            }
        }

        // Advance each active slot, stream tokens, handle reasoning_budget & retire finished slots
        for (int b = B - 1; b >= 0; --b) {
            auto& as = active[b];
            as.tokens.push_back(as.next_tok);
            as.pos += 1;
            as.next_tok = sampled[b];

            bool keep = (as.pos < max_ctx_) && emit_slot_tok(as, as.next_tok);
            if (keep && budget_due(as)) keep = close_thinking(as);

            if (!keep) {
                int sid = as.slot_id;
                retire_slot(as, nullptr);
                slot_in_use[sid] = false;
                active.erase(active.begin() + b);
            }
        }
    }
}

}  // namespace qwen
