#include "model.hpp"
#include "kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

namespace inkling {

namespace {

inline size_t align256(size_t n) { return (n + 255ull) & ~255ull; }

inline uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

inline uint64_t hash_preprocessed_image(const PreprocessedImage& im) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(im.rows));
    mix(static_cast<uint64_t>(im.cols));
    mix(static_cast<uint64_t>(im.patches_bf16.size()));
    const uint8_t* p = reinterpret_cast<const uint8_t*>(im.patches_bf16.data());
    size_t nbytes = im.patches_bf16.size() * sizeof(__nv_bfloat16);
    size_t i = 0;
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        mix(w);
    }
    for (; i < nbytes; ++i) {
        mix(p[i]);
    }
    return h;
}

}  // namespace

InklingModel::InklingModel() = default;

InklingModel::~InklingModel() {
    free_all();
}

void InklingModel::free_all() {
    if (graph_t1_exec_) { cudaGraphExecDestroy(graph_t1_exec_); graph_t1_exec_ = nullptr; }
    if (graph_t8_exec_) { cudaGraphExecDestroy(graph_t8_exec_); graph_t8_exec_ = nullptr; }
    if (graph_draft_exec_) { cudaGraphExecDestroy(graph_draft_exec_); graph_draft_exec_ = nullptr; }
    if (graph_dspark_step_exec_) { cudaGraphExecDestroy(graph_dspark_step_exec_); graph_dspark_step_exec_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    if (global_kv_data_pool_) { cudaFree(global_kv_data_pool_); global_kv_data_pool_ = nullptr; }
    if (global_kv_scale_pool_) { cudaFree(global_kv_scale_pool_); global_kv_scale_pool_ = nullptr; }
    if (local_kv_pool_) { cudaFree(local_kv_pool_); local_kv_pool_ = nullptr; }
    if (hidden_conv_states_) { cudaFree(hidden_conv_states_); hidden_conv_states_ = nullptr; }
    if (kv_conv_states_) { cudaFree(kv_conv_states_); kv_conv_states_ = nullptr; }
    if (hidden_conv_hist_) { cudaFree(hidden_conv_hist_); hidden_conv_hist_ = nullptr; }
    if (kv_conv_hist_) { cudaFree(kv_conv_hist_); kv_conv_hist_ = nullptr; }
    if (draft_local_kv_pool_) { cudaFree(draft_local_kv_pool_); draft_local_kv_pool_ = nullptr; }
    if (draft_global_k_fp8_) { cudaFree(draft_global_k_fp8_); draft_global_k_fp8_ = nullptr; }
    if (draft_global_v_fp8_) { cudaFree(draft_global_v_fp8_); draft_global_v_fp8_ = nullptr; }
    if (d_page_table_) { cudaFree(d_page_table_); d_page_table_ = nullptr; }
    if (d_token_ids_) { cudaFree(d_token_ids_); d_token_ids_ = nullptr; }
    if (d_step_pos_) { cudaFree(d_step_pos_); d_step_pos_ = nullptr; }
    if (d_argmax_) { cudaFree(d_argmax_); d_argmax_ = nullptr; }
    if (d_spec_probs_) { cudaFree(d_spec_probs_); d_spec_probs_ = nullptr; }
    if (scratch_arena_) { cudaFree(scratch_arena_); scratch_arena_ = nullptr; }
    if (h_logits_) { cudaFreeHost(h_logits_); h_logits_ = nullptr; }
    if (h_tokens_pinned_) { cudaFreeHost(h_tokens_pinned_); h_tokens_pinned_ = nullptr; }
    if (h_step_pos_pinned_) { cudaFreeHost(h_step_pos_pinned_); h_step_pos_pinned_ = nullptr; }
    if (h_argmax_pinned_) { cudaFreeHost(h_argmax_pinned_); h_argmax_pinned_ = nullptr; }
    if (h_spec_pinned_) { cudaFreeHost(h_spec_pinned_); h_spec_pinned_ = nullptr; }
    if (h_spec_probs_pinned_) { cudaFreeHost(h_spec_probs_pinned_); h_spec_probs_pinned_ = nullptr; }
    if (h_stage_pinned_) { cudaFreeHost(h_stage_pinned_); h_stage_pinned_ = nullptr; }
    for (int i = 0; i < STAGE_SLOTS; ++i) {
        if (stage_events_[i]) { cudaEventDestroy(stage_events_[i]); stage_events_[i] = nullptr; }
    }
}

bool InklingModel::init(const std::string& ibin_path,
                        const std::string& tokenizer_json_path,
                        int max_model_len,
                        bool enable_dspark,
                        int default_reasoning_budget,
                        size_t host_kv_budget_mb,
                        const std::string& lora_path,
                        float lora_scale) {
    max_model_len_ = max_model_len;
    default_reasoning_budget_ = default_reasoning_budget;
    host_kv_budget_bytes_ = host_kv_budget_mb * 1024ull * 1024ull;

    double t0 = now_ms();
    if (!tokenizer_.load(tokenizer_json_path)) {
        std::fprintf(stderr, "[model] Failed to load tokenizer: %s\n", tokenizer_json_path.c_str());
        return false;
    }
    std::fprintf(stderr, "[model] Tokenizer loaded in %.1f ms (vocab=%d)\n",
                 now_ms() - t0, tokenizer_.vocab_size());

    double t1 = now_ms();
    if (!weights_.load_ibin(ibin_path)) {
        std::fprintf(stderr, "[model] Failed to load weights: %s\n", ibin_path.c_str());
        return false;
    }
    std::fprintf(stderr, "[model] Weights loaded in %.1f ms (GPU=%.2f GiB, UVA=%.1f MiB, draft=%s)\n",
                 now_ms() - t1,
                 weights_.gpu_arena_bytes / (1024.0 * 1024.0 * 1024.0),
                 weights_.host_uva_bytes / (1024.0 * 1024.0),
                 weights_.draft.present ? "yes" : "no");

    if (!lora_path.empty()) {
        if (!weights_.apply_lora(lora_path, lora_scale)) {
            std::fprintf(stderr, "[model] Failed to apply LoRA: %s\n", lora_path.c_str());
            return false;
        }
    }

    dspark_enabled_ = enable_dspark && weights_.draft.present;

    // Auto-load companion .vbin vision encoder if present next to .ibin
    std::string vbin_path = ibin_path;
    if (vbin_path.size() >= 5 && vbin_path.substr(vbin_path.size() - 5) == ".ibin") {
        vbin_path.replace(vbin_path.size() - 5, 5, ".vbin");
    } else {
        vbin_path += ".vbin";
    }
    double tv0 = now_ms();
    if (vision_.load_vbin(vbin_path)) {
        std::fprintf(stderr, "[model] Vision encoder loaded in %.1f ms (%s)\n",
                     now_ms() - tv0, vbin_path.c_str());
    }

    // Build 48-visit schedule: prelude [0..5], 3x core [6..17], coda [18..23]
    int v = 0;
    num_local_visits_ = 0;
    num_global_visits_ = 0;
    auto add_visit = [&](int layer_id, int pass_idx) {
        VisitInfo vi;
        vi.layer_id = layer_id;
        vi.pass_idx = pass_idx;
        vi.is_local = InklingConfig::is_local_layer(layer_id);
        if (vi.is_local) vi.local_slot = num_local_visits_++;
        else vi.global_slot = num_global_visits_++;
        visits_[v++] = vi;
    };
    for (int i = 0; i < InklingConfig::CORE_START; ++i) add_visit(i, 0);
    for (int p = 0; p < InklingConfig::NUM_PASSES; ++p) {
        for (int i = InklingConfig::CORE_START; i < InklingConfig::CORE_END; ++i) add_visit(i, p);
    }
    for (int i = InklingConfig::CORE_END; i < InklingConfig::NUM_LAYERS; ++i) add_visit(i, 0);

    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) return false;
    if (!allocate_kv_and_workspace()) return false;

    reset_sequence();
    return true;
}

bool InklingModel::allocate_kv_and_workspace() {
    constexpr int MAX_T = MAX_PREFILL_CHUNK;
    constexpr int H = InklingConfig::HIDDEN;
    constexpr int V = InklingConfig::VOCAB_SIZE;

    // 1. Local SWA-1024 ring buffers (exact BF16): 40 visits x 2 (K/V) x SWA_CAP x 8 x 128 x 2 bytes (~240 MiB)
    size_t local_one = static_cast<size_t>(SWA_CAP) * 8 * 128;
    size_t local_total = static_cast<size_t>(num_local_visits_) * 2 * local_one;
    if (cudaMalloc(&local_kv_pool_, local_total * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
    for (int i = 0; i < num_local_visits_; ++i) {
        local_k_bf16_[i] = local_kv_pool_ + static_cast<size_t>(2 * i) * local_one;
        local_v_bf16_[i] = local_kv_pool_ + static_cast<size_t>(2 * i + 1) * local_one;
    }

    // 2. Conv states (active + 11-slot verify histories for zero-cost DSpark rollback)
    size_t h_conv_bytes = static_cast<size_t>(InklingConfig::NUM_VISITS) * 2 * 3 * H * sizeof(__nv_bfloat16);
    size_t kv_conv_bytes = static_cast<size_t>(InklingConfig::NUM_VISITS) * 2 * 3 * 1024 * sizeof(__nv_bfloat16);
    size_t h_hist_bytes = static_cast<size_t>(InklingConfig::NUM_VISITS) * 2 * 11 * H * sizeof(__nv_bfloat16);
    size_t kv_hist_bytes = static_cast<size_t>(InklingConfig::NUM_VISITS) * 2 * 11 * 1024 * sizeof(__nv_bfloat16);
    if (cudaMalloc(&hidden_conv_states_, h_conv_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&kv_conv_states_, kv_conv_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&hidden_conv_hist_, h_hist_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&kv_conv_hist_, kv_hist_bytes) != cudaSuccess) return false;

    // 3. Draft local SWA ring buffers (2 local draft layers, BF16: ~9 MiB)
    if (dspark_enabled_) {
        size_t dl_one = static_cast<size_t>(SWA_CAP) * 8 * 128;
        if (cudaMalloc(&draft_local_kv_pool_, 4 * dl_one * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
        draft_local_k_[0] = draft_local_kv_pool_ + 0 * dl_one;
        draft_local_v_[0] = draft_local_kv_pool_ + 1 * dl_one;
        draft_local_k_[1] = draft_local_kv_pool_ + 2 * dl_one;
        draft_local_v_[1] = draft_local_kv_pool_ + 3 * dl_one;
    }

    // 4. Scratch workspace arena
    size_t off = 0;
    auto reserve = [&](size_t bytes) -> size_t {
        size_t r = off;
        off += align256(bytes);
        return r;
    };
    size_t o_stack = reserve(5ull * MAX_T * H * sizeof(__nv_bfloat16));
    size_t o_pp    = reserve(1ull * MAX_T * H * sizeof(__nv_bfloat16));
    size_t o_bank  = reserve(2ull * MAX_T * H * sizeof(__nv_bfloat16));
    size_t o_pdest = reserve(1ull * MAX_T * H * sizeof(float));
    size_t o_inf32 = reserve(3ull * MAX_T * H * sizeof(float));
    size_t o_msg   = reserve(4ull * MAX_T * H * sizeof(float));
    size_t o_mdest = reserve(1ull * MAX_T * H * sizeof(float));
    size_t o_inb16 = reserve(3ull * MAX_T * H * sizeof(__nv_bfloat16));
    size_t o_pair  = reserve(3ull * MAX_T * 2 * H * sizeof(__nv_bfloat16));
    size_t o_chid  = reserve(3ull * MAX_T * 64 * sizeof(__nv_bfloat16));
    size_t o_cgf   = reserve(3ull * MAX_T * 2 * H * sizeof(float));
    size_t o_qkvr  = reserve(1ull * MAX_T * InklingConfig::QKVR_DIM * sizeof(__nv_bfloat16));
    size_t o_ksep  = reserve(1ull * MAX_T * 1024 * sizeof(__nv_bfloat16));
    size_t o_vsep  = reserve(1ull * MAX_T * 1024 * sizeof(__nv_bfloat16));
    size_t o_kdyn  = reserve(1ull * MAX_T * 32 * sizeof(__nv_bfloat16));
    size_t o_vdyn  = reserve(1ull * MAX_T * 32 * sizeof(__nv_bfloat16));
    size_t o_qclip = reserve(1ull * MAX_T * 3072 * sizeof(__nv_bfloat16));
    size_t o_rclip = reserve(1ull * MAX_T * 384 * sizeof(__nv_bfloat16));
    size_t o_relb  = reserve(1ull * MAX_T * 24 * 1024 * sizeof(__nv_bfloat16));
    size_t o_aout  = reserve(1ull * MAX_T * 3072 * sizeof(__nv_bfloat16));
    size_t o_wo    = reserve(1ull * MAX_T * H * sizeof(__nv_bfloat16));
    size_t o_asconv= reserve(1ull * MAX_T * H * sizeof(__nv_bfloat16));
    size_t o_min   = reserve(1ull * MAX_T * H * sizeof(__nv_bfloat16));
    size_t o_rlog  = reserve(1ull * MAX_T * 128 * sizeof(float));
    size_t o_tids  = reserve(1ull * MAX_T * 8 * sizeof(int32_t));
    size_t o_tw    = reserve(1ull * MAX_T * 8 * sizeof(float));
    size_t o_eoff  = reserve(129ull * sizeof(int32_t));
    size_t o_esort = reserve(1ull * MAX_T * 8 * sizeof(int32_t));
    size_t o_inter = reserve(1ull * MAX_T * 8 * InklingConfig::INTER_SIZE * sizeof(__nv_bfloat16));
    size_t o_w2sl  = reserve(1ull * MAX_T * 8 * H * sizeof(__nv_bfloat16));
    size_t o_mout  = reserve(1ull * MAX_T * H * sizeof(__nv_bfloat16));
    size_t o_sout  = reserve(8ull * 24 * 32 * 128 * sizeof(float));
    size_t o_slse  = reserve(8ull * 24 * 32 * sizeof(float));
    size_t o_taps[4];
    for (int k = 0; k < 4; ++k) o_taps[k] = reserve(1ull * MAX_T * H * sizeof(__nv_bfloat16));
    size_t o_dctx  = reserve(1ull * MAX_T * H * sizeof(__nv_bfloat16));
    size_t o_dkvc  = reserve(1ull * MAX_T * 2048 * sizeof(__nv_bfloat16));
    size_t o_dres  = reserve(8ull * H * sizeof(__nv_bfloat16));
    size_t o_dx    = reserve(8ull * H * sizeof(__nv_bfloat16));
    size_t o_dqkv  = reserve(8ull * 5120 * sizeof(__nv_bfloat16));
    size_t o_dao   = reserve(8ull * 3072 * sizeof(__nv_bfloat16));
    size_t o_dgu   = reserve(8ull * 2 * InklingConfig::DRAFT_INTER * sizeof(__nv_bfloat16));
    size_t o_dact  = reserve(8ull * InklingConfig::DRAFT_INTER * sizeof(__nv_bfloat16));
    size_t o_mkin  = reserve(7ull * 2 * H * sizeof(__nv_bfloat16));
    size_t o_mkctx = reserve(7ull * 768 * sizeof(float));
    size_t o_mkst0 = reserve(256 * sizeof(__nv_bfloat16));
    size_t o_mkst1 = reserve(256 * sizeof(__nv_bfloat16));
    size_t o_mklat = reserve(256 * sizeof(__nv_bfloat16));
    size_t o_dblg  = reserve(7ull * V * sizeof(float));
    size_t o_lg    = reserve(8ull * V * sizeof(float));

    if (cudaMalloc(&scratch_arena_, off) != cudaSuccess) {
        std::fprintf(stderr, "[model] Failed to alloc scratch arena (%.1f MiB)\n", off / (1024.0 * 1024.0));
        return false;
    }
    auto ptr = [&](size_t o) -> void* { return static_cast<uint8_t*>(scratch_arena_) + o; };
    ws_stack_ = static_cast<__nv_bfloat16*>(ptr(o_stack));
    ws_prelude_partial_ = static_cast<__nv_bfloat16*>(ptr(o_pp));
    ws_bank_ = static_cast<__nv_bfloat16*>(ptr(o_bank));
    ws_prelude_dest_ = static_cast<float*>(ptr(o_pdest));
    ws_inputs_f32_ = static_cast<float*>(ptr(o_inf32));
    ws_messages_f32_ = static_cast<float*>(ptr(o_msg));
    ws_mlp_dest_f32_ = static_cast<float*>(ptr(o_mdest));
    ws_inputs_bf16_ = static_cast<__nv_bfloat16*>(ptr(o_inb16));
    ws_pair_bf16_ = static_cast<__nv_bfloat16*>(ptr(o_pair));
    ws_ctrl_hid_ = static_cast<__nv_bfloat16*>(ptr(o_chid));
    ws_ctrl_gf_ = static_cast<float*>(ptr(o_cgf));
    ws_qkvr_ = static_cast<__nv_bfloat16*>(ptr(o_qkvr));
    ws_k_sep_ = static_cast<__nv_bfloat16*>(ptr(o_ksep));
    ws_v_sep_ = static_cast<__nv_bfloat16*>(ptr(o_vsep));
    ws_k_dyn_ = static_cast<__nv_bfloat16*>(ptr(o_kdyn));
    ws_v_dyn_ = static_cast<__nv_bfloat16*>(ptr(o_vdyn));
    ws_q_clip_ = static_cast<__nv_bfloat16*>(ptr(o_qclip));
    ws_r_clip_ = static_cast<__nv_bfloat16*>(ptr(o_rclip));
    ws_rel_bias_ = static_cast<__nv_bfloat16*>(ptr(o_relb));
    ws_attn_out_ = static_cast<__nv_bfloat16*>(ptr(o_aout));
    ws_wo_out_ = static_cast<__nv_bfloat16*>(ptr(o_wo));
    ws_attn_sconv_ = static_cast<__nv_bfloat16*>(ptr(o_asconv));
    ws_mlp_in_ = static_cast<__nv_bfloat16*>(ptr(o_min));
    ws_router_logits_ = static_cast<float*>(ptr(o_rlog));
    ws_topk_ids_ = static_cast<int32_t*>(ptr(o_tids));
    ws_topk_weights_ = static_cast<float*>(ptr(o_tw));
    ws_exp_offsets_ = static_cast<int32_t*>(ptr(o_eoff));
    ws_exp_sorted_ts_ = static_cast<int32_t*>(ptr(o_esort));
    ws_moe_inter_ = static_cast<__nv_bfloat16*>(ptr(o_inter));
    ws_moe_w2_slots_ = static_cast<__nv_bfloat16*>(ptr(o_w2sl));
    ws_moe_out_ = static_cast<__nv_bfloat16*>(ptr(o_mout));
    ws_split_out_ = static_cast<float*>(ptr(o_sout));
    ws_split_lse_ = static_cast<float*>(ptr(o_slse));
    for (int k = 0; k < 4; ++k) ws_dflare_taps_[k] = static_cast<__nv_bfloat16*>(ptr(o_taps[k]));
    ws_dflare_ctx_ = static_cast<__nv_bfloat16*>(ptr(o_dctx));
    ws_draft_kv_ctx_ = static_cast<__nv_bfloat16*>(ptr(o_dkvc));
    ws_draft_res_ = static_cast<__nv_bfloat16*>(ptr(o_dres));
    ws_draft_x_ = static_cast<__nv_bfloat16*>(ptr(o_dx));
    ws_draft_qkv_ = static_cast<__nv_bfloat16*>(ptr(o_dqkv));
    ws_draft_ao_ = static_cast<__nv_bfloat16*>(ptr(o_dao));
    ws_draft_gu_ = static_cast<__nv_bfloat16*>(ptr(o_dgu));
    ws_draft_act_ = static_cast<__nv_bfloat16*>(ptr(o_dact));
    ws_markov_in_ = static_cast<__nv_bfloat16*>(ptr(o_mkin));
    ws_markov_ctx_ = static_cast<float*>(ptr(o_mkctx));
    ws_markov_state_[0] = static_cast<__nv_bfloat16*>(ptr(o_mkst0));
    ws_markov_state_[1] = static_cast<__nv_bfloat16*>(ptr(o_mkst1));
    ws_markov_latent_ = static_cast<__nv_bfloat16*>(ptr(o_mklat));
    ws_draft_base_logits_ = static_cast<float*>(ptr(o_dblg));
    ws_logits_ = static_cast<float*>(ptr(o_lg));

    // 5. Auto-size global paged KV cache from remaining free GPU memory!
    size_t free_bytes = 0, total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    size_t headroom = 512ull * 1024 * 1024;
    size_t avail = (free_bytes > headroom) ? (free_bytes - headroom) : 0;

    // Bytes per page:
    //   target (WHT-KV4): 8 global visits * 2 (K/V) * PAGE_SIZE * 8 * (64 + 2) bytes = 135,168 bytes (132 KiB)
    //   draft (FP8, if enabled): 1 global layer * 2 (K/V) * PAGE_SIZE * 8 * 128 * 1 byte = 32,768 bytes (32 KiB)
    size_t target_page_bytes = static_cast<size_t>(num_global_visits_) * 2 * PAGE_SIZE * 8 * (64 + sizeof(__half));
    size_t draft_page_bytes  = dspark_enabled_ ? (2ull * PAGE_SIZE * 8 * 128) : 0;
    size_t bytes_per_page = target_page_bytes + draft_page_bytes;

    int max_needed_pages = (max_model_len_ + PAGE_SIZE - 1) / PAGE_SIZE + 4;
    int max_fit_pages = static_cast<int>(avail / bytes_per_page);
    total_pages_ = std::min(max_needed_pages, max_fit_pages);
    if (total_pages_ < 64) {
        std::fprintf(stderr, "[model] Insufficient VRAM for KV cache: free=%.1f MiB, pages=%d\n",
                     free_bytes / (1024.0 * 1024.0), total_pages_);
        return false;
    }
    max_model_len_ = std::min(max_model_len_, (total_pages_ - 2) * PAGE_SIZE);

    size_t one_global_data = static_cast<size_t>(total_pages_) * PAGE_SIZE * 8 * 64;
    size_t one_global_scale = static_cast<size_t>(total_pages_) * PAGE_SIZE * 8;
    if (cudaMalloc(&global_kv_data_pool_, static_cast<size_t>(num_global_visits_) * 2 * one_global_data) != cudaSuccess) {
        return false;
    }
    if (cudaMalloc(&global_kv_scale_pool_, static_cast<size_t>(num_global_visits_) * 2 * one_global_scale * sizeof(__half)) != cudaSuccess) {
        return false;
    }
    for (int g = 0; g < num_global_visits_; ++g) {
        global_k_data_[g]  = global_kv_data_pool_ + static_cast<size_t>(2 * g) * one_global_data;
        global_v_data_[g]  = global_kv_data_pool_ + static_cast<size_t>(2 * g + 1) * one_global_data;
        global_k_scale_[g] = global_kv_scale_pool_ + static_cast<size_t>(2 * g) * one_global_scale;
        global_v_scale_[g] = global_kv_scale_pool_ + static_cast<size_t>(2 * g + 1) * one_global_scale;
    }
    if (dspark_enabled_) {
        size_t dg_elems = static_cast<size_t>(total_pages_) * PAGE_SIZE * 8 * 128;
        if (cudaMalloc(&draft_global_k_fp8_, dg_elems) != cudaSuccess) return false;
        if (cudaMalloc(&draft_global_v_fp8_, dg_elems) != cudaSuccess) return false;
    }

    if (cudaMalloc(&d_page_table_, total_pages_ * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&d_token_ids_, MAX_T * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&d_step_pos_, sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&d_argmax_, 8 * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&d_spec_probs_, 7 * sizeof(float)) != cudaSuccess) return false;
    if (cudaHostAlloc(&h_logits_, 8ull * V * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return false;
    if (cudaHostAlloc(&h_tokens_pinned_, MAX_T * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) return false;
    if (cudaHostAlloc(&h_step_pos_pinned_, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) return false;
    if (cudaHostAlloc(&h_argmax_pinned_, 8 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) return false;
    if (cudaHostAlloc(&h_spec_pinned_, 7 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) return false;
    if (cudaHostAlloc(&h_spec_probs_pinned_, 7 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return false;
    if (host_kv_budget_bytes_ > 0) {
        if (cudaHostAlloc(&h_stage_pinned_, static_cast<size_t>(STAGE_SLOTS) * STAGE_CHUNK_BYTES,
                          cudaHostAllocDefault) != cudaSuccess) {
            return false;
        }
        for (int i = 0; i < STAGE_SLOTS; ++i) {
            if (cudaEventCreateWithFlags(&stage_events_[i], cudaEventDisableTiming) != cudaSuccess) {
                return false;
            }
        }
    }
    prealloc_markov_scratch();

    stats_.kv_pages_total.store(total_pages_);
    std::fprintf(stderr,
                 "[model] Ready! KV pages=%d (max_ctx=%d tokens, global_kv=%.2f GiB WHT-KV4+FP8, local_swa=BF16, scratch=%.1f MiB)\n",
                 total_pages_, max_model_len_,
                 (static_cast<double>(total_pages_) * bytes_per_page) / (1024.0 * 1024.0 * 1024.0),
                 off / (1024.0 * 1024.0));
    return true;
}

void InklingModel::reset_sequence() {
    seq_.tokens.clear();
    seq_.image_hashes.clear();
    seq_.global_pages.clear();
    stats_.kv_pages_used.store(0);
    cudaMemsetAsync(hidden_conv_states_, 0,
                    static_cast<size_t>(InklingConfig::NUM_VISITS) * 2 * 3 * InklingConfig::HIDDEN * sizeof(__nv_bfloat16),
                    stream_);
    cudaMemsetAsync(kv_conv_states_, 0,
                    static_cast<size_t>(InklingConfig::NUM_VISITS) * 2 * 3 * 1024 * sizeof(__nv_bfloat16),
                    stream_);
}

bool InklingModel::ensure_pages_for_len(int needed_len) {
    int need_pages = (needed_len + PAGE_SIZE - 1) / PAGE_SIZE;
    if (need_pages > total_pages_) return false;
    while (static_cast<int>(seq_.global_pages.size()) < need_pages) {
        seq_.global_pages.push_back(static_cast<int32_t>(seq_.global_pages.size()));
    }
    stats_.kv_pages_used.store(static_cast<int64_t>(seq_.global_pages.size()));
    cudaMemcpyAsync(d_page_table_, seq_.global_pages.data(),
                    seq_.global_pages.size() * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_);
    return true;
}

void InklingModel::commit_conv_verify(int commit_count) {
    launch_commit_conv_hist(hidden_conv_hist_, hidden_conv_states_,
                            kv_conv_hist_, kv_conv_states_,
                            InklingConfig::NUM_VISITS, commit_count, stream_);
}

void InklingModel::copy_d2h_staged(void* dst_host, const void* src_dev, size_t bytes) {
    if (bytes == 0) return;
    if (!h_stage_pinned_) {
        cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        return;
    }
    auto* dst = static_cast<uint8_t*>(dst_host);
    const auto* src = static_cast<const uint8_t*>(src_dev);
    size_t nchunks = (bytes + STAGE_CHUNK_BYTES - 1) / STAGE_CHUNK_BYTES;
    uint8_t* pending_dst[STAGE_SLOTS] = {};
    size_t pending_len[STAGE_SLOTS] = {};

    for (size_t k = 0; k < nchunks; ++k) {
        int slot = static_cast<int>(k % STAGE_SLOTS);
        uint8_t* stage = h_stage_pinned_ + static_cast<size_t>(slot) * STAGE_CHUNK_BYTES;
        if (k >= static_cast<size_t>(STAGE_SLOTS)) {
            cudaEventSynchronize(stage_events_[slot]);
            std::memcpy(pending_dst[slot], stage, pending_len[slot]);
        }
        size_t off = k * STAGE_CHUNK_BYTES;
        size_t len = std::min(STAGE_CHUNK_BYTES, bytes - off);
        cudaMemcpyAsync(stage, src + off, len, cudaMemcpyDeviceToHost, stream_);
        cudaEventRecord(stage_events_[slot], stream_);
        pending_dst[slot] = dst + off;
        pending_len[slot] = len;
    }
    size_t drain_start = (nchunks > static_cast<size_t>(STAGE_SLOTS)) ? (nchunks - STAGE_SLOTS) : 0;
    for (size_t k = drain_start; k < nchunks; ++k) {
        int slot = static_cast<int>(k % STAGE_SLOTS);
        uint8_t* stage = h_stage_pinned_ + static_cast<size_t>(slot) * STAGE_CHUNK_BYTES;
        cudaEventSynchronize(stage_events_[slot]);
        std::memcpy(pending_dst[slot], stage, pending_len[slot]);
    }
}

void InklingModel::copy_h2d_staged(void* dst_dev, const void* src_host, size_t bytes) {
    if (bytes == 0) return;
    if (!h_stage_pinned_) {
        cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, stream_);
        return;
    }
    auto* dst = static_cast<uint8_t*>(dst_dev);
    const auto* src = static_cast<const uint8_t*>(src_host);
    size_t nchunks = (bytes + STAGE_CHUNK_BYTES - 1) / STAGE_CHUNK_BYTES;
    for (size_t k = 0; k < nchunks; ++k) {
        int slot = static_cast<int>(k % STAGE_SLOTS);
        uint8_t* stage = h_stage_pinned_ + static_cast<size_t>(slot) * STAGE_CHUNK_BYTES;
        if (k >= static_cast<size_t>(STAGE_SLOTS)) {
            cudaEventSynchronize(stage_events_[slot]);
        }
        size_t off = k * STAGE_CHUNK_BYTES;
        size_t len = std::min(STAGE_CHUNK_BYTES, bytes - off);
        std::memcpy(stage, src + off, len);
        cudaMemcpyAsync(dst + off, stage, len, cudaMemcpyHostToDevice, stream_);
        cudaEventRecord(stage_events_[slot], stream_);
    }
    size_t drain_start = (nchunks > static_cast<size_t>(STAGE_SLOTS)) ? (nchunks - STAGE_SLOTS) : 0;
    for (size_t k = drain_start; k < nchunks; ++k) {
        int slot = static_cast<int>(k % STAGE_SLOTS);
        cudaEventSynchronize(stage_events_[slot]);
    }
}

void InklingModel::save_current_session_to_host() {
    if (host_kv_budget_bytes_ == 0 || seq_.tokens.size() < 64) return;

    // Avoid duplicate save if exact token + image sequence already cached
    for (auto& s : saved_sessions_) {
        if (s.tokens == seq_.tokens && s.image_hashes == seq_.image_hashes) {
            s.lru_tick = ++host_lru_clock_;
            return;
        }
    }

    int seq_len = static_cast<int>(seq_.tokens.size());
    int npages = (seq_len + PAGE_SIZE - 1) / PAGE_SIZE;

    // Global WHT-KV4 sizes (8.25 KiB/tok)
    size_t one_global_data = static_cast<size_t>(total_pages_) * PAGE_SIZE * 8 * 64;
    size_t copy_data_per_slot = static_cast<size_t>(npages) * PAGE_SIZE * 8 * 64;
    size_t one_global_scale = static_cast<size_t>(total_pages_) * PAGE_SIZE * 8;
    size_t copy_scale_per_slot = static_cast<size_t>(npages) * PAGE_SIZE * 8;
    size_t gkv_data_bytes = static_cast<size_t>(num_global_visits_) * 2 * copy_data_per_slot;
    size_t gkv_scale_bytes = static_cast<size_t>(num_global_visits_) * 2 * copy_scale_per_slot * sizeof(__half);

    // Draft global FP8 (2.00 KiB/tok)
    size_t dg_half_bytes = static_cast<size_t>(npages) * PAGE_SIZE * 8 * 128;
    size_t dgkv_bytes = dspark_enabled_ ? (2ull * dg_half_bytes) : 0;

    // Active-window-only local SWA BF16 (saves <= 1024 tokens instead of SWA_CAP=1536)
    constexpr size_t tok_bf16_bytes = 8ull * 128 * sizeof(__nv_bfloat16);  // 2048 B/tok per slab
    int swa_win = std::min(seq_len, InklingConfig::SLIDING_WINDOW);
    int swa_lo = seq_len - swa_win;
    int swa_ring_lo = swa_lo % SWA_CAP;
    int swa_seg1 = std::min(swa_win, SWA_CAP - swa_ring_lo);
    int swa_seg2 = swa_win - swa_seg1;
    size_t lkv_slab_bytes = static_cast<size_t>(swa_win) * tok_bf16_bytes;
    size_t lkv_bytes = static_cast<size_t>(num_local_visits_) * 2 * lkv_slab_bytes;

    int dswa_cap_win = InklingConfig::SLIDING_WINDOW + InklingConfig::DRAFT_BLOCK_SIZE;
    int dswa_win = std::min(seq_len, dswa_cap_win);
    int dswa_lo = seq_len - dswa_win;
    int dswa_ring_lo = dswa_lo % SWA_CAP;
    int dswa_seg1 = std::min(dswa_win, SWA_CAP - dswa_ring_lo);
    int dswa_seg2 = dswa_win - dswa_seg1;
    size_t dlkv_slab_bytes = static_cast<size_t>(dswa_win) * tok_bf16_bytes;
    size_t dlkv_bytes = dspark_enabled_ ? (4ull * dlkv_slab_bytes) : 0;

    size_t hconv_bytes = static_cast<size_t>(InklingConfig::NUM_VISITS) * 2 * 3 * InklingConfig::HIDDEN * sizeof(__nv_bfloat16);
    size_t kvconv_bytes = static_cast<size_t>(InklingConfig::NUM_VISITS) * 2 * 3 * 1024 * sizeof(__nv_bfloat16);
    size_t dflare_bytes = dspark_enabled_ ? (4ull * InklingConfig::HIDDEN * sizeof(__nv_bfloat16)) : 0;
    size_t need_bytes = gkv_data_bytes + gkv_scale_bytes + dgkv_bytes + lkv_bytes + dlkv_bytes +
                        hconv_bytes + kvconv_bytes + dflare_bytes;

    if (need_bytes > host_kv_budget_bytes_) return;

    // Evict LRU sessions until budget fits
    while (host_kv_used_bytes_ + need_bytes > host_kv_budget_bytes_ && !saved_sessions_.empty()) {
        size_t victim = 0;
        for (size_t i = 1; i < saved_sessions_.size(); ++i) {
            if (saved_sessions_[i].lru_tick < saved_sessions_[victim].lru_tick) victim = i;
        }
        host_kv_used_bytes_ -= saved_sessions_[victim].total_bytes();
        saved_sessions_.erase(saved_sessions_.begin() + static_cast<ptrdiff_t>(victim));
    }

    SavedSession s;
    s.tokens = seq_.tokens;
    s.image_hashes = seq_.image_hashes;
    s.num_pages = npages;
    s.lru_tick = ++host_lru_clock_;

    s.global_kv_data.resize(gkv_data_bytes);
    for (int slot = 0; slot < num_global_visits_ * 2; ++slot) {
        copy_d2h_staged(s.global_kv_data.data() + static_cast<size_t>(slot) * copy_data_per_slot,
                        global_kv_data_pool_ + static_cast<size_t>(slot) * one_global_data,
                        copy_data_per_slot);
    }
    s.global_kv_scale.resize(gkv_scale_bytes);
    for (int slot = 0; slot < num_global_visits_ * 2; ++slot) {
        copy_d2h_staged(s.global_kv_scale.data() + static_cast<size_t>(slot) * copy_scale_per_slot * sizeof(__half),
                        global_kv_scale_pool_ + static_cast<size_t>(slot) * one_global_scale,
                        copy_scale_per_slot * sizeof(__half));
    }
    if (dspark_enabled_) {
        s.draft_gkv.resize(dgkv_bytes);
        copy_d2h_staged(s.draft_gkv.data(), draft_global_k_fp8_, dg_half_bytes);
        copy_d2h_staged(s.draft_gkv.data() + dg_half_bytes, draft_global_v_fp8_, dg_half_bytes);
    }

    // Batch active local SWA slabs into the pinned staging ring
    s.local_kv.resize(lkv_bytes);
    size_t local_one_elems = static_cast<size_t>(SWA_CAP) * 8 * 128;
    for (int slab = 0; slab < num_local_visits_ * 2; ++slab) {
        const __nv_bfloat16* dev_slab = local_kv_pool_ + static_cast<size_t>(slab) * local_one_elems;
        uint8_t* host_slab = s.local_kv.data() + static_cast<size_t>(slab) * lkv_slab_bytes;
        size_t b1 = static_cast<size_t>(swa_seg1) * tok_bf16_bytes;
        size_t b2 = static_cast<size_t>(swa_seg2) * tok_bf16_bytes;
        copy_d2h_staged(host_slab, dev_slab + static_cast<size_t>(swa_ring_lo) * 8 * 128, b1);
        if (b2 > 0) {
            copy_d2h_staged(host_slab + b1, dev_slab, b2);
        }
    }
    if (dspark_enabled_) {
        s.draft_lkv.resize(dlkv_bytes);
        for (int slab = 0; slab < 4; ++slab) {
            const __nv_bfloat16* dev_slab = draft_local_kv_pool_ + static_cast<size_t>(slab) * local_one_elems;
            uint8_t* host_slab = s.draft_lkv.data() + static_cast<size_t>(slab) * dlkv_slab_bytes;
            size_t b1 = static_cast<size_t>(dswa_seg1) * tok_bf16_bytes;
            size_t b2 = static_cast<size_t>(dswa_seg2) * tok_bf16_bytes;
            copy_d2h_staged(host_slab, dev_slab + static_cast<size_t>(dswa_ring_lo) * 8 * 128, b1);
            if (b2 > 0) {
                copy_d2h_staged(host_slab + b1, dev_slab, b2);
            }
        }
    }

    s.hidden_conv.resize(hconv_bytes);
    copy_d2h_staged(s.hidden_conv.data(), hidden_conv_states_, hconv_bytes);
    s.kv_conv.resize(kvconv_bytes);
    copy_d2h_staged(s.kv_conv.data(), kv_conv_states_, kvconv_bytes);
    if (dspark_enabled_) {
        s.last_dflare.resize(dflare_bytes);
        size_t tap_b = InklingConfig::HIDDEN * sizeof(__nv_bfloat16);
        for (int tap = 0; tap < 4; ++tap) {
            copy_d2h_staged(s.last_dflare.data() + tap * tap_b, ws_dflare_taps_[tap], tap_b);
        }
    }
    host_kv_used_bytes_ += s.total_bytes();
    saved_sessions_.push_back(std::move(s));
}

bool InklingModel::restore_best_session_from_host(const std::vector<int32_t>& prompt_ids,
                                                  const std::vector<uint64_t>& cur_image_hashes,
                                                  int& out_common) {
    int best_idx = -1;
    size_t best_len = 0;
    for (size_t i = 0; i < saved_sessions_.size(); ++i) {
        const auto& s = saved_sessions_[i];
        if (s.tokens.size() < prompt_ids.size() && s.tokens.size() > best_len &&
            s.image_hashes.size() <= cur_image_hashes.size() &&
            std::equal(s.image_hashes.begin(), s.image_hashes.end(), cur_image_hashes.begin()) &&
            std::equal(s.tokens.begin(), s.tokens.end(), prompt_ids.begin())) {
            best_idx = static_cast<int>(i);
            best_len = s.tokens.size();
        }
    }
    if (best_idx < 0) return false;

    auto& s = saved_sessions_[best_idx];
    s.lru_tick = ++host_lru_clock_;
    reset_sequence();
    seq_.tokens = s.tokens;
    seq_.image_hashes = s.image_hashes;
    int seq_len = static_cast<int>(s.tokens.size());
    ensure_pages_for_len(seq_len);

    size_t one_global_data = static_cast<size_t>(total_pages_) * PAGE_SIZE * 8 * 64;
    size_t copy_data_per_slot = static_cast<size_t>(s.num_pages) * PAGE_SIZE * 8 * 64;
    size_t one_global_scale = static_cast<size_t>(total_pages_) * PAGE_SIZE * 8;
    size_t copy_scale_per_slot = static_cast<size_t>(s.num_pages) * PAGE_SIZE * 8;

    for (int slot = 0; slot < num_global_visits_ * 2; ++slot) {
        copy_h2d_staged(global_kv_data_pool_ + static_cast<size_t>(slot) * one_global_data,
                        s.global_kv_data.data() + static_cast<size_t>(slot) * copy_data_per_slot,
                        copy_data_per_slot);
    }
    for (int slot = 0; slot < num_global_visits_ * 2; ++slot) {
        copy_h2d_staged(global_kv_scale_pool_ + static_cast<size_t>(slot) * one_global_scale,
                        s.global_kv_scale.data() + static_cast<size_t>(slot) * copy_scale_per_slot * sizeof(__half),
                        copy_scale_per_slot * sizeof(__half));
    }
    if (dspark_enabled_ && !s.draft_gkv.empty()) {
        size_t dg_half_bytes = static_cast<size_t>(s.num_pages) * PAGE_SIZE * 8 * 128;
        copy_h2d_staged(draft_global_k_fp8_, s.draft_gkv.data(), dg_half_bytes);
        copy_h2d_staged(draft_global_v_fp8_, s.draft_gkv.data() + dg_half_bytes, dg_half_bytes);
    }

    constexpr size_t tok_bf16_bytes = 8ull * 128 * sizeof(__nv_bfloat16);
    size_t local_one_elems = static_cast<size_t>(SWA_CAP) * 8 * 128;
    int swa_win = std::min(seq_len, InklingConfig::SLIDING_WINDOW);
    int swa_lo = seq_len - swa_win;
    int swa_ring_lo = swa_lo % SWA_CAP;
    int swa_seg1 = std::min(swa_win, SWA_CAP - swa_ring_lo);
    int swa_seg2 = swa_win - swa_seg1;
    size_t lkv_slab_bytes = static_cast<size_t>(swa_win) * tok_bf16_bytes;
    for (int slab = 0; slab < num_local_visits_ * 2; ++slab) {
        __nv_bfloat16* dev_slab = local_kv_pool_ + static_cast<size_t>(slab) * local_one_elems;
        const uint8_t* host_slab = s.local_kv.data() + static_cast<size_t>(slab) * lkv_slab_bytes;
        size_t b1 = static_cast<size_t>(swa_seg1) * tok_bf16_bytes;
        size_t b2 = static_cast<size_t>(swa_seg2) * tok_bf16_bytes;
        copy_h2d_staged(dev_slab + static_cast<size_t>(swa_ring_lo) * 8 * 128, host_slab, b1);
        if (b2 > 0) {
            copy_h2d_staged(dev_slab, host_slab + b1, b2);
        }
    }
    if (dspark_enabled_ && !s.draft_lkv.empty()) {
        int dswa_cap_win = InklingConfig::SLIDING_WINDOW + InklingConfig::DRAFT_BLOCK_SIZE;
        int dswa_win = std::min(seq_len, dswa_cap_win);
        int dswa_lo = seq_len - dswa_win;
        int dswa_ring_lo = dswa_lo % SWA_CAP;
        int dswa_seg1 = std::min(dswa_win, SWA_CAP - dswa_ring_lo);
        int dswa_seg2 = dswa_win - dswa_seg1;
        size_t dlkv_slab_bytes = static_cast<size_t>(dswa_win) * tok_bf16_bytes;
        for (int slab = 0; slab < 4; ++slab) {
            __nv_bfloat16* dev_slab = draft_local_kv_pool_ + static_cast<size_t>(slab) * local_one_elems;
            const uint8_t* host_slab = s.draft_lkv.data() + static_cast<size_t>(slab) * dlkv_slab_bytes;
            size_t b1 = static_cast<size_t>(dswa_seg1) * tok_bf16_bytes;
            size_t b2 = static_cast<size_t>(dswa_seg2) * tok_bf16_bytes;
            copy_h2d_staged(dev_slab + static_cast<size_t>(dswa_ring_lo) * 8 * 128, host_slab, b1);
            if (b2 > 0) {
                copy_h2d_staged(dev_slab, host_slab + b1, b2);
            }
        }
    }
    copy_h2d_staged(hidden_conv_states_, s.hidden_conv.data(), s.hidden_conv.size());
    copy_h2d_staged(kv_conv_states_, s.kv_conv.data(), s.kv_conv.size());
    if (dspark_enabled_ && !s.last_dflare.empty()) {
        size_t tap_b = InklingConfig::HIDDEN * sizeof(__nv_bfloat16);
        for (int tap = 0; tap < 4; ++tap) {
            copy_h2d_staged(ws_dflare_taps_[tap], s.last_dflare.data() + tap * tap_b, tap_b);
        }
    }
    out_common = static_cast<int>(best_len);
    return true;
}

void InklingModel::forward_target(const int32_t* h_tokens, int T, int start_pos,
                                  bool compute_all_logits, bool record_verify_hist,
                                  const __nv_bfloat16* d_img_embeds,
                                  const std::vector<ImgSpan>* img_spans) {
    std::memcpy(h_tokens_pinned_, h_tokens, static_cast<size_t>(T) * sizeof(int32_t));
    cudaMemcpyAsync(d_token_ids_, h_tokens_pinned_, static_cast<size_t>(T) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_);

    if (T == 1 && !compute_all_logits && !record_verify_hist && !d_img_embeds) {
        *h_step_pos_pinned_ = start_pos;
        cudaMemcpyAsync(d_step_pos_, h_step_pos_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        if (!graph_t1_exec_) {
            cudaStreamSynchronize(stream_);
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                forward_target_body(1, 0, d_step_pos_, false, false);
                if (cudaStreamEndCapture(stream_, &g) == cudaSuccess && g) {
                    cudaGraphInstantiate(&graph_t1_exec_, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                }
            }
        }
        if (graph_t1_exec_) {
            cudaGraphLaunch(graph_t1_exec_, stream_);
            return;
        }
    } else if (T == 8 && compute_all_logits && record_verify_hist && !d_img_embeds) {
        *h_step_pos_pinned_ = start_pos;
        cudaMemcpyAsync(d_step_pos_, h_step_pos_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        if (!graph_t8_exec_) {
            cudaStreamSynchronize(stream_);
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                forward_target_body(8, 0, d_step_pos_, true, true);
                if (cudaStreamEndCapture(stream_, &g) == cudaSuccess && g) {
                    cudaGraphInstantiate(&graph_t8_exec_, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                }
            }
        }
        if (graph_t8_exec_) {
            cudaGraphLaunch(graph_t8_exec_, stream_);
            return;
        }
    }

    forward_target_body(T, start_pos, nullptr, compute_all_logits, record_verify_hist,
                        d_img_embeds, img_spans);
}

void InklingModel::forward_target_body(int T, int start_pos, const int32_t* d_start_pos,
                                       bool compute_all_logits, bool record_verify_hist,
                                       const __nv_bfloat16* d_img_embeds,
                                       const std::vector<ImgSpan>* img_spans) {
    constexpr int H = InklingConfig::HIDDEN;
    constexpr int MAX_T = MAX_PREFILL_CHUNK;
    const size_t stack_stride = static_cast<size_t>(MAX_T) * H;
    const size_t t_h = static_cast<size_t>(T) * H;

    // stack[0] = embed_norm(embed_uva[ids])
    launch_embed_rms_norm(d_token_ids_, weights_.embed_uva, weights_.embed_norm,
                          ws_stack_, T, H, InklingConfig::RMS_NORM_EPS, stream_);
    if (d_img_embeds && img_spans && !img_spans->empty()) {
        for (const auto& sp : *img_spans) {
            cudaMemcpyAsync(
                ws_stack_ + static_cast<size_t>(sp.chunk_offset) * H,
                d_img_embeds + static_cast<size_t>(sp.img_offset) * H,
                static_cast<size_t>(sp.count) * H * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_);
        }
    }

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool have_prelude_dest = false;
    bool inputs_ready = false;

    for (int visit = 0; visit < InklingConfig::NUM_VISITS; ++visit) {
        const VisitInfo& vi = visits_[visit];
        const int i = vi.layer_id;
        const int pass_idx = vi.pass_idx;
        const bool looped = (pass_idx > 0);
        const LayerWeights& lw = weights_.layers[i];

        // Loop pass boundaries (exact match to loop.py lines 349-371)
        if (i == InklingConfig::CORE_START && !looped) {
            prelude_blocks = num_blocks;
            cudaMemcpyAsync(ws_prelude_partial_, ws_stack_ + static_cast<size_t>(num_blocks) * stack_stride,
                            t_h * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        } else if (i == InklingConfig::CORE_START && looped) {
            // bank = stack[prelude_blocks + 1 .. num_blocks] (always 2 blocks: stack[2], stack[3])
            cudaMemcpyAsync(ws_bank_, ws_stack_ + static_cast<size_t>(prelude_blocks + 1) * stack_stride,
                            t_h * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(ws_bank_ + t_h, ws_stack_ + static_cast<size_t>(prelude_blocks + 2) * stack_stride,
                            t_h * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            num_blocks = prelude_blocks;
            cudaMemcpyAsync(ws_stack_ + static_cast<size_t>(num_blocks) * stack_stride,
                            ws_prelude_partial_, t_h * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_);
            if (!have_prelude_dest) {
                launch_attn_res(ws_stack_, stack_stride, num_blocks,
                                ws_prelude_partial_, nullptr,
                                weights_.attn_queries[i - 1], 1,
                                nullptr, nullptr, ws_prelude_dest_,
                                T, H, InklingConfig::RMS_NORM_EPS, stream_);
                have_prelude_dest = true;
            }
            cudaMemcpyAsync(ws_inputs_f32_, ws_prelude_dest_, t_h * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream_);
            inputs_ready = true;
        }

        __nv_bfloat16* partial = ws_stack_ + static_cast<size_t>(num_blocks) * stack_stride;

        // Capture DFlare taps at visits {5, 23, 41}
        if (dspark_enabled_) {
            if (visit == 5) {
                cudaMemcpyAsync(ws_dflare_taps_[0], partial, t_h * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_);
            } else if (visit == 23) {
                cudaMemcpyAsync(ws_dflare_taps_[1], partial, t_h * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_);
            } else if (visit == 41) {
                cudaMemcpyAsync(ws_dflare_taps_[2], partial, t_h * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_);
            }
        }

        // Prepare attention inputs (1 stream if local & pass 0; 3 streams if global or pass > 0)
        int num_attn_streams = (lw.is_local && !looped) ? 1 : 3;
        if (looped) {
            // Compute 4-stream cross-pass messages from bank[0..1]
            const float* mq = weights_.message_queries + static_cast<size_t>(i - InklingConfig::CORE_START) * 4 * H;
            launch_attn_res(ws_bank_, t_h, 1, ws_bank_ + t_h, nullptr,
                            mq, 4, nullptr, nullptr, ws_messages_f32_,
                            T, H, InklingConfig::RMS_NORM_EPS, stream_);
            // Blend streams 0..2 (attn, k, v) into BF16 ws_inputs_bf16_[0..2]
            int dest_streams = lw.is_local ? 1 : 3;
            int norm_streams = lw.is_local ? 1 : 3;
            launch_pair_rms_norm(ws_inputs_f32_, dest_streams, ws_messages_f32_,
                                 ws_pair_bf16_, 3, T, H, InklingConfig::RMS_NORM_EPS, stream_);
            launch_bf16_bmm(ws_pair_bf16_, lw.ctrl_down, ws_ctrl_hid_, nullptr,
                            3, T, InklingConfig::GATE_RANK, 2 * H, stream_);
            launch_bf16_bmm(ws_ctrl_hid_, lw.ctrl_gain_forget, nullptr, ws_ctrl_gf_,
                            3, T, 2 * H, InklingConfig::GATE_RANK, stream_);
            launch_blend_rms_norm(ws_inputs_f32_, dest_streams, ws_messages_f32_,
                                  ws_ctrl_gf_, lw.attn_norm, norm_streams,
                                  ws_inputs_bf16_, 3, T, H, InklingConfig::RMS_NORM_EPS, stream_);
        } else if (!inputs_ready) {
            // Visit 0 (num_blocks == 0): direct attn_norm on stack[0]
            launch_rms_norm(partial, lw.attn_norm, ws_inputs_bf16_, T, H, InklingConfig::RMS_NORM_EPS, stream_);
        }

        // Attention projections
        const __nv_bfloat16* x_q = ws_inputs_bf16_;
        const __nv_bfloat16* x_k = (num_attn_streams == 3) ? (ws_inputs_bf16_ + t_h) : x_q;
        const __nv_bfloat16* x_v = (num_attn_streams == 3) ? (ws_inputs_bf16_ + 2 * t_h) : x_q;

        const __nv_bfloat16* k_in = nullptr;
        const __nv_bfloat16* v_in = nullptr;
        int ld_qkvr = 0, ld_k = 0, ld_v = 0;

        if (num_attn_streams == 1) {
            ld_qkvr = InklingConfig::QKVR_DIM;
            launch_bf16_gemm(x_q, lw.qkvr_weight, ws_qkvr_, nullptr,
                             T, InklingConfig::QKVR_DIM, H, H, ld_qkvr, stream_);
            k_in = ws_qkvr_ + InklingConfig::Q_SIDE_DIM;
            v_in = ws_qkvr_ + InklingConfig::Q_SIDE_DIM + InklingConfig::KV_DIM;
            ld_k = ld_qkvr;
            ld_v = ld_qkvr;
        } else {
            ld_qkvr = InklingConfig::Q_SIDE_DIM;
            launch_bf16_gemm(x_q, lw.qkvr_weight, ws_qkvr_, nullptr,
                             T, InklingConfig::Q_SIDE_DIM, H, H, ld_qkvr, stream_);
            const __nv_bfloat16* wk = lw.qkvr_weight + static_cast<size_t>(InklingConfig::Q_SIDE_DIM) * H;
            const __nv_bfloat16* wv = wk + static_cast<size_t>(InklingConfig::KV_DIM) * H;
            launch_bf16_gemm(x_k, wk, ws_k_sep_, nullptr, T, InklingConfig::KV_DIM, H, H, InklingConfig::KV_DIM, stream_);
            launch_bf16_gemm(x_v, wv, ws_v_sep_, nullptr, T, InklingConfig::KV_DIM, H, H, InklingConfig::KV_DIM, stream_);
            k_in = ws_k_sep_;
            v_in = ws_v_sep_;
            ld_k = InklingConfig::KV_DIM;
            ld_v = InklingConfig::KV_DIM;
        }

        // Dynamic K/V sconv tap deltas on global layers
        if (!lw.is_local) {
            launch_bf16_gemm(x_k, lw.k_sconv_proj, ws_k_dyn_, nullptr, T, 32, H, H, 32, stream_);
            launch_bf16_gemm(x_v, lw.v_sconv_proj, ws_v_dyn_, nullptr, T, 32, H, H, 32, stream_);
        }

        __nv_bfloat16* visit_kv_conv = kv_conv_states_ + static_cast<size_t>(visit) * 2 * 3 * 1024;
        __nv_bfloat16* visit_kv_hist = record_verify_hist
            ? (kv_conv_hist_ + static_cast<size_t>(visit) * 2 * 11 * 1024) : nullptr;
        void* kc = vi.is_local ? static_cast<void*>(local_k_bf16_[vi.local_slot])
                               : static_cast<void*>(global_k_data_[vi.global_slot]);
        void* vc = vi.is_local ? static_cast<void*>(local_v_bf16_[vi.local_slot])
                               : static_cast<void*>(global_v_data_[vi.global_slot]);
        __half* ks = vi.is_local ? nullptr : global_k_scale_[vi.global_slot];
        __half* vs = vi.is_local ? nullptr : global_v_scale_[vi.global_slot];

        launch_attn_prologue(ws_qkvr_, k_in, v_in, ld_qkvr, ld_k, ld_v,
                             lw.q_scale, lw.r_scale,
                             lw.k_sconv_w, lw.v_sconv_w,
                             lw.is_local ? nullptr : ws_k_dyn_,
                             lw.is_local ? nullptr : ws_v_dyn_,
                             visit_kv_conv, visit_kv_hist, ws_q_clip_, ws_r_clip_,
                             kc, ks, vc, vs, vi.is_local ? nullptr : d_page_table_,
                             PAGE_SIZE, SWA_CAP, vi.is_local, T, start_pos, stream_, d_start_pos);

        // Relative bias: [T * 24, 16] @ rel_logits_proj_T[1024, 16]^T -> [T * 24, 1024]
        launch_bf16_gemm(ws_r_clip_, lw.rel_logits_proj, ws_rel_bias_, nullptr,
                         T * InklingConfig::NUM_HEADS, InklingConfig::REL_EXTENT,
                         InklingConfig::D_REL, InklingConfig::D_REL, InklingConfig::REL_EXTENT, stream_);

        const __nv_bfloat16* gate_ptr = ws_qkvr_ + InklingConfig::Q_DIM + InklingConfig::R_DIM;
        const __nv_bfloat16* sink_ptr = gate_ptr + InklingConfig::Q_DIM;
        launch_rel_attention(ws_q_clip_, kc, ks, vc, vs, ws_rel_bias_,
                             gate_ptr, ld_qkvr, sink_ptr, ld_qkvr,
                             vi.is_local ? nullptr : d_page_table_,
                             PAGE_SIZE, SWA_CAP, vi.is_local, T, start_pos,
                             ws_attn_out_, ws_split_out_, ws_split_lse_, stream_, d_start_pos);

        // Output projection wo_ud: [T, 3072] -> [T, 2304]
        launch_bf16_gemm(ws_attn_out_, lw.wo_ud, ws_wo_out_, nullptr,
                         T, H, InklingConfig::Q_DIM, InklingConfig::Q_DIM, H, stream_);

        // Attention short conv
        __nv_bfloat16* visit_attn_conv = hidden_conv_states_ + static_cast<size_t>(visit * 2 + 0) * 3 * H;
        __nv_bfloat16* visit_mlp_conv  = hidden_conv_states_ + static_cast<size_t>(visit * 2 + 1) * 3 * H;
        __nv_bfloat16* visit_attn_hist = record_verify_hist
            ? (hidden_conv_hist_ + static_cast<size_t>(visit * 2 + 0) * 11 * H) : nullptr;
        __nv_bfloat16* visit_mlp_hist  = record_verify_hist
            ? (hidden_conv_hist_ + static_cast<size_t>(visit * 2 + 1) * 11 * H) : nullptr;
        launch_hidden_sconv(ws_wo_out_, lw.attn_sconv_w, visit_attn_conv, visit_attn_hist,
                            nullptr, nullptr, ws_attn_sconv_, T, H, start_pos, stream_, d_start_pos);

        // AttnRes for MLP input
        bool first = (i % InklingConfig::ATTN_RES_BLOCK == 0);
        int mlp_n_stack = num_blocks + (first ? 1 : 0);
        const __nv_bfloat16* mlp_last   = first ? ws_attn_sconv_ : partial;
        const __nv_bfloat16* mlp_addend = first ? nullptr : ws_attn_sconv_;

        if (looped) {
            launch_attn_res(ws_stack_, stack_stride, mlp_n_stack, mlp_last, mlp_addend,
                            weights_.mlp_queries[i], 1, nullptr, nullptr, ws_mlp_dest_f32_,
                            T, H, InklingConfig::RMS_NORM_EPS, stream_);
            const float* mlp_msg = ws_messages_f32_ + 3 * t_h;
            const __nv_bfloat16* cdown_mlp = lw.ctrl_down + 3ull * InklingConfig::GATE_RANK * (2 * H);
            const __nv_bfloat16* cgf_mlp   = lw.ctrl_gain_forget + 3ull * (2 * H) * InklingConfig::GATE_RANK;
            launch_pair_rms_norm(ws_mlp_dest_f32_, 1, mlp_msg, ws_pair_bf16_,
                                 1, T, H, InklingConfig::RMS_NORM_EPS, stream_);
            launch_bf16_gemm(ws_pair_bf16_, cdown_mlp, ws_ctrl_hid_, nullptr,
                             T, InklingConfig::GATE_RANK, 2 * H, 2 * H, InklingConfig::GATE_RANK, stream_);
            launch_bf16_gemm(ws_ctrl_hid_, cgf_mlp, nullptr, ws_ctrl_gf_,
                             T, 2 * H, InklingConfig::GATE_RANK, InklingConfig::GATE_RANK, 2 * H, stream_);
            launch_blend_rms_norm(ws_mlp_dest_f32_, 1, mlp_msg, ws_ctrl_gf_,
                                  lw.mlp_norm, 1, ws_mlp_in_, 1, T, H, InklingConfig::RMS_NORM_EPS, stream_);
        } else {
            launch_attn_res(ws_stack_, stack_stride, mlp_n_stack, mlp_last, mlp_addend,
                            weights_.mlp_queries[i], 1, lw.mlp_norm, ws_mlp_in_, nullptr,
                            T, H, InklingConfig::RMS_NORM_EPS, stream_);
        }

        // MoE Router + Top-8 NVFP4 / MXFP8 Experts + SiTU + Combine
        launch_bf16_gemm(ws_mlp_in_, lw.gate_weight, nullptr, ws_router_logits_,
                         T, InklingConfig::NUM_EXPERTS, H, H, InklingConfig::NUM_EXPERTS, stream_);
        launch_moe_route(ws_router_logits_, lw.gate_bias, ws_topk_ids_, ws_topk_weights_,
                         T, InklingConfig::ROUTE_SCALE, stream_);
        if (!lw.is_mxfp8) {
            launch_moe_nvfp4_w13_situ(ws_mlp_in_, lw.w13_weight, lw.w13_scale, lw.w13_global_scale,
                                      ws_topk_ids_, ws_topk_weights_,
                                      ws_exp_offsets_, ws_exp_sorted_ts_,
                                      ws_moe_inter_, T, stream_);
            launch_moe_nvfp4_w2_combine(ws_moe_inter_, lw.w2_weight, lw.w2_scale, lw.w2_global_scale,
                                        ws_topk_ids_, ws_exp_offsets_, ws_exp_sorted_ts_,
                                        ws_moe_w2_slots_, ws_moe_out_, T, stream_);
        } else {
            launch_moe_mxfp8_w13_situ(ws_mlp_in_, lw.w13_weight, lw.w13_scale,
                                      ws_topk_ids_, ws_topk_weights_,
                                      ws_exp_offsets_, ws_exp_sorted_ts_,
                                      ws_moe_inter_, T, stream_);
            launch_moe_mxfp8_w2_combine(ws_moe_inter_, lw.w2_weight, lw.w2_scale,
                                        ws_topk_ids_, ws_exp_offsets_, ws_exp_sorted_ts_,
                                        ws_moe_w2_slots_, ws_moe_out_, T, stream_);
        }

        // MLP short conv + residual update into stack[num_blocks]
        const __nv_bfloat16* residual = first ? nullptr : partial;
        if (first) num_blocks += 1;
        __nv_bfloat16* dst_block = ws_stack_ + static_cast<size_t>(num_blocks) * stack_stride;
        launch_hidden_sconv(ws_moe_out_, lw.mlp_sconv_w, visit_mlp_conv, visit_mlp_hist,
                            ws_attn_sconv_, residual, dst_block, T, H, start_pos, stream_, d_start_pos);

        // Compute AttnRes inputs for next visit (or final output after visit 47)
        if (visit + 1 == InklingConfig::NUM_VISITS) {
            launch_attn_res(ws_stack_, stack_stride, num_blocks, dst_block, nullptr,
                            weights_.output_query, 1, weights_.final_norm, ws_inputs_bf16_, nullptr,
                            T, H, InklingConfig::RMS_NORM_EPS, stream_);
        } else {
            const VisitInfo& nxt = visits_[visit + 1];
            if (!(nxt.layer_id == InklingConfig::CORE_START && nxt.pass_idx > 0)) {
                int nq = nxt.is_local ? 1 : 3;
                const float* q_ptr = weights_.attn_queries[nxt.layer_id - 1];
                if (nxt.pass_idx > 0) {
                    launch_attn_res(ws_stack_, stack_stride, num_blocks, dst_block, nullptr,
                                    q_ptr, nq, nullptr, nullptr, ws_inputs_f32_,
                                    T, H, InklingConfig::RMS_NORM_EPS, stream_);
                } else {
                    launch_attn_res(ws_stack_, stack_stride, num_blocks, dst_block, nullptr,
                                    q_ptr, nq, weights_.layers[nxt.layer_id].attn_norm,
                                    ws_inputs_bf16_, nullptr,
                                    T, H, InklingConfig::RMS_NORM_EPS, stream_);
                }
                inputs_ready = true;
            }
        }
    }

    // Final output is in ws_inputs_bf16_ [T, H]; capture as DFlare tap 3 (visit 48)
    if (dspark_enabled_) {
        cudaMemcpyAsync(ws_dflare_taps_[3], ws_inputs_bf16_, t_h * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream_);
    }

    // LM head: compute logits for all T tokens (spec verify) or only the last token (prefill/decode)
    if (compute_all_logits) {
        launch_int8_linear(ws_inputs_bf16_, weights_.lm_head.weight, weights_.lm_head.scale,
                           nullptr, nullptr, ws_logits_,
                           T, InklingConfig::VOCAB_SIZE, H,
                           InklingConfig::FINAL_LOGIT_SOFTCAP, stream_);
    } else {
        const __nv_bfloat16* last_h = ws_inputs_bf16_ + static_cast<size_t>(T - 1) * H;
        launch_int8_linear(last_h, weights_.lm_head.weight, weights_.lm_head.scale,
                           nullptr, nullptr, ws_logits_,
                           1, InklingConfig::VOCAB_SIZE, H,
                           InklingConfig::FINAL_LOGIT_SOFTCAP, stream_);
    }
}

void InklingModel::draft_store_context(int T, int start_pos) {
    if (!dspark_enabled_ || T <= 0) return;
    constexpr int H = InklingConfig::HIDDEN;
    for (int l = 0; l < InklingConfig::DRAFT_LAYERS; ++l) {
        const auto& dl = weights_.draft.layers[l];
        launch_dflare_mix(ws_dflare_taps_, weights_.draft.fuse_alpha + l * 4,
                          dl.dflare_norm, ws_dflare_ctx_, T, H, InklingConfig::RMS_NORM_EPS, stream_);
        launch_int8_linear(ws_dflare_ctx_, dl.kv_proj_ctx.weight, dl.kv_proj_ctx.scale,
                           nullptr, ws_draft_kv_ctx_, nullptr, T, 2048, H, 0.0f, stream_);
        bool is_local = InklingConfig::is_draft_local_layer(l);
        int local_idx = (l == 0) ? 0 : 1;
        void* kc = is_local ? static_cast<void*>(draft_local_k_[local_idx])
                            : static_cast<void*>(draft_global_k_fp8_);
        void* vc = is_local ? static_cast<void*>(draft_local_v_[local_idx])
                            : static_cast<void*>(draft_global_v_fp8_);
        launch_draft_store_kv(ws_draft_kv_ctx_, dl.k_norm_ctx, kc, vc,
                              is_local ? nullptr : d_page_table_,
                              PAGE_SIZE, SWA_CAP, is_local, /*apply_norm_rope=*/true,
                              T, start_pos, InklingConfig::DRAFT_ROPE_THETA,
                              InklingConfig::RMS_NORM_EPS, stream_);
    }
}

void InklingModel::draft_propose(int32_t anchor_token, int anchor_pos, int32_t out_spec[7]) {
    constexpr int B = InklingConfig::DRAFT_BLOCK_SIZE;  // 8

    // Ensure pages exist up to anchor_pos + B BEFORE graph launch
    ensure_pages_for_len(anchor_pos + B);

    *h_tokens_pinned_ = anchor_token;
    cudaMemcpyAsync(d_token_ids_, h_tokens_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    *h_step_pos_pinned_ = anchor_pos;
    cudaMemcpyAsync(d_step_pos_, h_step_pos_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    if (!graph_draft_exec_) {
        cudaStreamSynchronize(stream_);
        cudaGraph_t g = nullptr;
        if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            draft_propose_body();
            if (cudaStreamEndCapture(stream_, &g) == cudaSuccess && g) {
                cudaGraphInstantiate(&graph_draft_exec_, g, nullptr, nullptr, 0);
                cudaGraphDestroy(g);
            }
        }
    }
    if (graph_draft_exec_) {
        cudaGraphLaunch(graph_draft_exec_, stream_);
    } else {
        draft_propose_body();
    }

    cudaMemcpyAsync(h_argmax_pinned_, d_argmax_, 7 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    for (int s = 0; s < 7; ++s) out_spec[s] = h_argmax_pinned_[s];
}

void InklingModel::draft_propose_and_verify(int32_t anchor_token, int anchor_pos) {
    constexpr int B = InklingConfig::DRAFT_BLOCK_SIZE;  // 8

    // Ensure pages exist up to anchor_pos + B BEFORE graph launch
    ensure_pages_for_len(anchor_pos + B);

    *h_tokens_pinned_ = anchor_token;
    cudaMemcpyAsync(d_token_ids_, h_tokens_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    *h_step_pos_pinned_ = anchor_pos;
    cudaMemcpyAsync(d_step_pos_, h_step_pos_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    if (!graph_dspark_step_exec_) {
        cudaStreamSynchronize(stream_);
        cudaGraph_t g = nullptr;
        if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            draft_propose_body();
            cudaMemcpyAsync(d_token_ids_ + 1, d_argmax_, 7 * sizeof(int32_t),
                            cudaMemcpyDeviceToDevice, stream_);
            forward_target_body(8, 0, d_step_pos_, true, true);
            if (cudaStreamEndCapture(stream_, &g) == cudaSuccess && g) {
                cudaGraphInstantiate(&graph_dspark_step_exec_, g, nullptr, nullptr, 0);
                cudaGraphDestroy(g);
            }
        }
    }
    if (graph_dspark_step_exec_) {
        cudaGraphLaunch(graph_dspark_step_exec_, stream_);
    } else {
        draft_propose_body();
        cudaMemcpyAsync(d_token_ids_ + 1, d_argmax_, 7 * sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, stream_);
        forward_target_body(8, 0, d_step_pos_, true, true);
    }
    // Async D2H of proposed spec[0..6] (overlaps with downstream argmax/Gumbel-Max kernel!)
    cudaMemcpyAsync(h_spec_pinned_, d_token_ids_ + 1, 7 * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream_);
}

void InklingModel::draft_propose_body() {
    constexpr int H = InklingConfig::HIDDEN;
    constexpr int B = InklingConfig::DRAFT_BLOCK_SIZE;  // 8
    constexpr int V = InklingConfig::VOCAB_SIZE;
    constexpr int R = InklingConfig::MARKOV_RANK;

    // 1. Embed anchor (pos = anchor_pos) + 7 mask tokens (pos = anchor_pos+1 .. anchor_pos+7)
    launch_draft_embed_block(0, weights_.embed_uva, weights_.embed_norm,
                             weights_.draft.mask_embed, ws_draft_res_, H,
                             InklingConfig::RMS_NORM_EPS, stream_, d_token_ids_);

    // 2. Run 3 dense draft layers with bidirectional block attention
    for (int l = 0; l < InklingConfig::DRAFT_LAYERS; ++l) {
        const auto& dl = weights_.draft.layers[l];
        if (l == 0) {
            launch_rms_norm(ws_draft_res_, dl.input_layernorm, ws_draft_x_,
                            B, H, InklingConfig::RMS_NORM_EPS, stream_);
        } else {
            launch_add_rms_norm(ws_draft_res_, ws_draft_x_, dl.input_layernorm, ws_draft_x_,
                                B, H, InklingConfig::RMS_NORM_EPS, stream_);
        }
        launch_int8_linear(ws_draft_x_, dl.qkv_proj.weight, dl.qkv_proj.scale,
                           nullptr, ws_draft_qkv_, nullptr, B, 5120, H, 0.0f, stream_);
        launch_draft_qk_norm_rope(ws_draft_qkv_, dl.q_norm, dl.k_norm, B, 0,
                                  InklingConfig::DRAFT_ROPE_THETA, InklingConfig::RMS_NORM_EPS,
                                  stream_, d_step_pos_);

        bool is_local = InklingConfig::is_draft_local_layer(l);
        int local_idx = (l == 0) ? 0 : 1;
        void* kc = is_local ? static_cast<void*>(draft_local_k_[local_idx])
                            : static_cast<void*>(draft_global_k_fp8_);
        void* vc = is_local ? static_cast<void*>(draft_local_v_[local_idx])
                            : static_cast<void*>(draft_global_v_fp8_);

        // Temporarily write block K/V at [anchor_pos .. anchor_pos + 7]
        launch_draft_store_kv(ws_draft_qkv_, nullptr, kc, vc,
                              is_local ? nullptr : d_page_table_,
                              PAGE_SIZE, SWA_CAP, is_local, /*apply_norm_rope=*/false,
                              B, 0, InklingConfig::DRAFT_ROPE_THETA,
                              InklingConfig::RMS_NORM_EPS, stream_, d_step_pos_);

        launch_draft_block_attention(ws_draft_qkv_, kc, vc,
                                     is_local ? nullptr : d_page_table_,
                                     PAGE_SIZE, SWA_CAP, is_local, 0,
                                     ws_draft_ao_, stream_, d_step_pos_);

        launch_int8_linear(ws_draft_ao_, dl.o_proj.weight, dl.o_proj.scale,
                           nullptr, ws_draft_x_, nullptr, B, H, 3072, 0.0f, stream_);
        launch_add_rms_norm(ws_draft_res_, ws_draft_x_, dl.post_attention_layernorm, ws_draft_x_,
                            B, H, InklingConfig::RMS_NORM_EPS, stream_);

        launch_int8_linear(ws_draft_x_, dl.gate_up_proj.weight, dl.gate_up_proj.scale,
                           nullptr, ws_draft_gu_, nullptr, B, 2 * InklingConfig::DRAFT_INTER, H, 0.0f, stream_);
        launch_silu_mul(ws_draft_gu_, ws_draft_act_, B, InklingConfig::DRAFT_INTER, stream_);
        launch_int8_linear(ws_draft_act_, dl.down_proj.weight, dl.down_proj.scale,
                           nullptr, ws_draft_x_, nullptr, B, H, InklingConfig::DRAFT_INTER, 0.0f, stream_);
    }

    // Final draft norm on all 8 rows; rows 1..7 predict tokens at anchor_pos+1 .. anchor_pos+7
    launch_add_rms_norm(ws_draft_res_, ws_draft_x_, weights_.draft.norm, ws_draft_x_,
                        B, H, InklingConfig::RMS_NORM_EPS, stream_);

    // 3. Base logits for the 7 mask rows [1..7] (un-softcapped FP32!)
    launch_int8_linear(ws_draft_x_ + H, weights_.lm_head.weight, weights_.lm_head.scale,
                       nullptr, nullptr, ws_draft_base_logits_, 7, V, H, 0.0f, stream_);

    // 4. Compute f_rnn from last committed token's DFlare taps (row 0 of ws_dflare_taps_)
    launch_dflare_mix(ws_dflare_taps_, weights_.draft.fuse_alpha + 3 * 4,
                      weights_.draft.markov_dflare_norm, ws_dflare_ctx_, 1, H,
                      InklingConfig::RMS_NORM_EPS, stream_);

    // Assemble markov context inputs [7, 2*H] = [hidden[1..7], f_rnn]
    for (int s = 0; s < 7; ++s) {
        cudaMemcpyAsync(ws_markov_in_ + static_cast<size_t>(s) * (2 * H),
                        ws_draft_x_ + static_cast<size_t>(s + 1) * H,
                        H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(ws_markov_in_ + static_cast<size_t>(s) * (2 * H) + H,
                        ws_dflare_ctx_, H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
    }
    // ctx[7, 768] = rnn_bias + [hidden[1..7], f_rnn] @ rnn_proj_ctx[768, 4608]^T
    launch_bf16_gemm(ws_markov_in_, weights_.draft.rnn_proj_ctx, nullptr, ws_markov_ctx_,
                     7, 3 * R, 2 * H, 2 * H, 3 * R, stream_);
    launch_add_bias_f32(ws_markov_ctx_, weights_.draft.rnn_proj_bias, 7, 3 * R, stream_);
    cudaMemsetAsync(ws_markov_state_[0], 0, R * sizeof(__nv_bfloat16), stream_);

    // Run all 7 Markov steps back-to-back inside the CUDA graph with ZERO host syncs!
    for (int s = 0; s < 7; ++s) {
        launch_markov_step(ws_markov_state_[s & 1],
                           0,
                           (s == 0) ? d_token_ids_ : (d_argmax_ + s - 1),
                           weights_.draft.markov_w1_uva,
                           ws_markov_ctx_ + static_cast<size_t>(s) * 3 * R,
                           weights_.draft.rnn_proj_step,
                           ws_markov_state_[(s + 1) & 1], ws_markov_latent_, stream_);
        launch_markov_logits_argmax(ws_draft_base_logits_ + static_cast<size_t>(s) * V,
                                    weights_.draft.fold_bias, ws_markov_latent_,
                                    weights_.draft.fold_weight.weight,
                                    weights_.draft.fold_weight.scale,
                                    nullptr, d_argmax_ + s,
                                    InklingConfig::UNPADDED_VOCAB_SIZE,
                                    InklingConfig::FINAL_LOGIT_SOFTCAP, stream_);
    }
}

int32_t InklingModel::sample_token(const float* logits, const GenerateParams& params,
                                   const std::vector<int32_t>& history, uint64_t& rng_state) {
    const int V = InklingConfig::UNPADDED_VOCAB_SIZE;

    // Fast greedy path
    if (params.temperature <= 1e-5f) {
        int best = 0;
        float best_v = -1e30f;
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            if (v > best_v) { best_v = v; best = i; }
        }
        return best;
    }

    // Apply optional repetition penalty on a small working copy
    std::vector<float> adj(logits, logits + V);
    if (params.repetition_penalty != 1.0f && !history.empty()) {
        int start = std::max(0, static_cast<int>(history.size()) - 256);
        for (int idx = start; idx < static_cast<int>(history.size()); ++idx) {
            int32_t tok = history[idx];
            if (tok >= 0 && tok < V) {
                if (adj[tok] > 0.0f) adj[tok] /= params.repetition_penalty;
                else adj[tok] *= params.repetition_penalty;
            }
        }
    }

    float max_l = -1e30f;
    for (int i = 0; i < V; ++i) if (adj[i] > max_l) max_l = adj[i];

    // Collect candidates above a safe threshold (exp((x - max)/T) > 1e-7)
    float inv_t = 1.0f / params.temperature;
    float cutoff = max_l - 16.0f * params.temperature;
    std::vector<std::pair<float, int32_t>> cands;
    cands.reserve(256);
    for (int i = 0; i < V; ++i) {
        if (adj[i] >= cutoff) cands.emplace_back(adj[i], i);
    }
    if (cands.empty()) return 0;

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (params.top_k > 0 && static_cast<int>(cands.size()) > params.top_k) {
        cands.resize(params.top_k);
    }

    double sum = 0.0;
    for (auto& c : cands) {
        c.first = std::exp((c.first - max_l) * inv_t);
        sum += c.first;
    }
    if (params.min_p > 0.0f) {
        float min_prob = cands[0].first * params.min_p;
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].first >= min_prob) ++keep;
        cands.resize(keep);
        sum = 0.0;
        for (const auto& c : cands) sum += c.first;
    }
    if (params.top_p < 1.0f && params.top_p > 0.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].first / sum;
            if (cum >= params.top_p) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
        sum = 0.0;
        for (const auto& c : cands) sum += c.first;
    }

    double u = (static_cast<double>(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0)) * sum;
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += c.first;
        if (acc >= u) return c.second;
    }
    return cands.back().second;
}

GenerateResult InklingModel::generate(const std::vector<int32_t>& prompt_ids,
                                      const GenerateParams& params,
                                      const std::function<bool(int32_t)>& on_token,
                                      const std::vector<PreprocessedImage>* images) {
    std::lock_guard<std::mutex> lock(gpu_mu_);
    stats_.requests_total.fetch_add(1);
    stats_.requests_active.fetch_add(1);

    GenerateResult res;
    res.prompt_tokens = static_cast<int>(prompt_ids.size());
    stats_.prompt_tokens_total.fetch_add(res.prompt_tokens);

    if (prompt_ids.empty() || static_cast<int>(prompt_ids.size()) >= max_model_len_) {
        res.finish_reason = "length";
        stats_.requests_active.fetch_sub(1);
        return res;
    }

    const bool has_images = (images != nullptr && !images->empty());
    if (has_images && !vision_.loaded()) {
        res.finish_reason = "error";
        stats_.requests_active.fetch_sub(1);
        return res;
    }

    // Content-hash each image so multimodal conversations safely reuse prefix cache
    std::vector<uint64_t> cur_image_hashes;
    if (has_images) {
        cur_image_hashes.reserve(images->size());
        for (const auto& im : *images) cur_image_hashes.push_back(hash_preprocessed_image(im));
    }

    uint64_t rng_state = params.seed;
    if (rng_state == 0) {
        std::random_device rd;
        rng_state = (static_cast<uint64_t>(rd()) << 32) ^ rd() ^ 0x9E3779B97F4A7C15ULL;
    }

    // Prefix cache check (text + multimodal via per-image content hashes)
    int common = 0;
    if (!seq_.tokens.empty() && seq_.tokens.size() < prompt_ids.size() &&
        seq_.image_hashes.size() <= cur_image_hashes.size() &&
        std::equal(seq_.image_hashes.begin(), seq_.image_hashes.end(), cur_image_hashes.begin()) &&
        std::equal(seq_.tokens.begin(), seq_.tokens.end(), prompt_ids.begin())) {
        common = static_cast<int>(seq_.tokens.size());
    }
    if (common == 0) {
        if (seq_.tokens.size() >= 64) {
            save_current_session_to_host();
        }
        if (restore_best_session_from_host(prompt_ids, cur_image_hashes, common)) {
            res.cached_tokens = common;
            stats_.cached_tokens_total.fetch_add(common);
        } else {
            reset_sequence();
        }
    } else {
        res.cached_tokens = common;
        stats_.cached_tokens_total.fetch_add(common);
    }

    // Only ViT-encode images that appear in the uncached suffix [common, prompt_len)
    size_t cached_img_count = seq_.image_hashes.size();
    __nv_bfloat16* d_img_embeds = nullptr;
    int total_new_img_tokens = 0;
    if (has_images && cached_img_count < images->size()) {
        for (size_t idx = cached_img_count; idx < images->size(); ++idx) {
            total_new_img_tokens += (*images)[idx].num_tokens();
        }
        if (total_new_img_tokens > 0) {
            if (cudaMalloc(&d_img_embeds,
                           static_cast<size_t>(total_new_img_tokens) * InklingConfig::HIDDEN * sizeof(__nv_bfloat16)) != cudaSuccess) {
                res.finish_reason = "error";
                stats_.requests_active.fetch_sub(1);
                return res;
            }
            int cur = 0;
            for (size_t idx = cached_img_count; idx < images->size(); ++idx) {
                if (!vision_.encode_image((*images)[idx], d_img_embeds + static_cast<size_t>(cur) * InklingConfig::HIDDEN, stream_)) {
                    cudaFree(d_img_embeds);
                    res.finish_reason = "error";
                    stats_.requests_active.fetch_sub(1);
                    return res;
                }
                cur += (*images)[idx].num_tokens();
            }
        }
    }

    // Prefill uncached prompt tokens in chunks of MAX_PREFILL_CHUNK
    double t_prefill0 = now_ms();
    int pos = common;
    int prompt_len = static_cast<int>(prompt_ids.size());
    if (!ensure_pages_for_len(prompt_len + params.max_tokens + 16)) {
        if (d_img_embeds) cudaFree(d_img_embeds);
        res.finish_reason = "length";
        stats_.requests_active.fetch_sub(1);
        return res;
    }

    int last_chunk = 0;
    int img_cursor = 0;
    std::vector<ImgSpan> chunk_spans;
    while (pos < prompt_len) {
        int chunk = std::min(MAX_PREFILL_CHUNK, prompt_len - pos);
        chunk_spans.clear();
        if (d_img_embeds) {
            int k = 0;
            while (k < chunk) {
                if (prompt_ids[pos + k] == VisionConfig::IMAGE_TOKEN_ID) {
                    int start_k = k;
                    while (k < chunk && prompt_ids[pos + k] == VisionConfig::IMAGE_TOKEN_ID) ++k;
                    int cnt = k - start_k;
                    if (img_cursor + cnt <= total_new_img_tokens) {
                        chunk_spans.push_back({start_k, img_cursor, cnt});
                    }
                    img_cursor += cnt;
                } else {
                    ++k;
                }
            }
        }
        forward_target(prompt_ids.data() + pos, chunk, pos, /*compute_all_logits=*/false, false,
                       d_img_embeds, chunk_spans.empty() ? nullptr : &chunk_spans);
        if (dspark_enabled_) {
            draft_store_context(chunk, pos);
        }
        for (int k = 0; k < chunk; ++k) seq_.tokens.push_back(prompt_ids[pos + k]);
        pos += chunk;
        last_chunk = chunk;
    }
    seq_.image_hashes = cur_image_hashes;
    if (d_img_embeds) {
        cudaStreamSynchronize(stream_);
        cudaFree(d_img_embeds);
        d_img_embeds = nullptr;
    }
    // Copy last prompt token's DFlare taps to row 0 for the first draft_propose()!
    if (dspark_enabled_ && last_chunk > 1) {
        for (int tap = 0; tap < 4; ++tap) {
            cudaMemcpyAsync(ws_dflare_taps_[tap],
                            ws_dflare_taps_[tap] + static_cast<size_t>(last_chunk - 1) * InklingConfig::HIDDEN,
                            InklingConfig::HIDDEN * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_);
        }
    }

    cudaMemcpyAsync(h_logits_, ws_logits_, InklingConfig::VOCAB_SIZE * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    // Snapshot prompt-end state if we prefilled a substantial uncached suffix (>= 256 tokens),
    // so multi-turn clients that strip assistant reasoning still get a fast prefix cache hit!
    if (prompt_len - common >= 256) {
        save_current_session_to_host();
    }
    res.prefill_ms = now_ms() - t_prefill0;
    stats_.prefill_us_total.fetch_add(static_cast<uint64_t>(res.prefill_ms * 1000.0));

    // Track thinking state for reasoning_budget enforcement
    bool in_thinking = false;
    int thinking_tokens = 0;
    int budget = (params.reasoning_budget > 0) ? params.reasoning_budget : 0;
    auto is_stop = [&](int32_t tok) -> bool {
        if (tokenizer_.is_eos(tok)) return true;
        for (int32_t s : params.stop_token_ids) if (tok == s) return true;
        return false;
    };

    auto track_thinking = [&](int32_t tok) {
        if (tok == tokenizer_.content_thinking_id()) in_thinking = true;
        else if (tok == tokenizer_.end_message_id() || tok == tokenizer_.content_text_id() ||
                 tok == tokenizer_.content_model_end_sampling_id()) in_thinking = false;
        else if (in_thinking && !tokenizer_.is_control_token(tok)) ++thinking_tokens;
    };

    // Sample first completion token
    double t_decode0 = now_ms();
    int32_t next_tok = sample_token(h_logits_, params, seq_.tokens, rng_state);

    auto emit_tok = [&](int32_t tok) -> bool {
        res.token_ids.push_back(tok);
        res.completion_tokens++;
        stats_.generated_tokens_total.fetch_add(1);
        track_thinking(tok);
        if (on_token && !on_token(tok)) {
            res.finish_reason = "stop";
            return false;
        }
        return true;
    };

    if (is_stop(next_tok)) {
        emit_tok(next_tok);
        res.decode_ms = now_ms() - t_decode0;
        stats_.decode_us_total.fetch_add(static_cast<uint64_t>(res.decode_ms * 1000.0));
        stats_.requests_active.fetch_sub(1);
        return res;
    }

    if (!emit_tok(next_tok)) {
        res.decode_ms = now_ms() - t_decode0;
        stats_.decode_us_total.fetch_add(static_cast<uint64_t>(res.decode_ms * 1000.0));
        stats_.requests_active.fetch_sub(1);
        return res;
    }

    // Decode loop (1-token or DSpark 7-token speculative verification with zero-cost conv rollback!)
    // Supports BOTH greedy (temperature <= 1e-5) AND exact lossless probabilistic rejection sampling
    // (temperature > 0, e.g. Inkling v3's recommended temperature=0.6)!
    bool use_spec = dspark_enabled_ && params.use_dspark && (params.repetition_penalty == 1.0f);

    // Sparse top-candidate softmax helper (zero 200K vector allocations!)
    auto build_target_cands = [&](const float* lg, float temp, float top_p, int top_k, float min_p,
                                  std::vector<std::pair<float, int32_t>>& cands) {
        const int V = InklingConfig::UNPADDED_VOCAB_SIZE;
        cands.clear();
        float mx = -1e30f;
        for (int i = 0; i < V; ++i) if (lg[i] > mx) mx = lg[i];
        float inv_t = 1.0f / temp;
        float cutoff = mx - 16.0f * temp;
        for (int i = 0; i < V; ++i) if (lg[i] >= cutoff) cands.emplace_back(lg[i], i);
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        if (top_k > 0 && static_cast<int>(cands.size()) > top_k) cands.resize(top_k);
        double sum = 0.0;
        for (auto& c : cands) { c.first = std::exp((c.first - mx) * inv_t); sum += c.first; }
        if (min_p > 0.0f && !cands.empty()) {
            float mp = cands[0].first * min_p;
            size_t keep = 1;
            while (keep < cands.size() && cands[keep].first >= mp) ++keep;
            cands.resize(keep);
            sum = 0.0;
            for (const auto& c : cands) sum += c.first;
        }
        if (top_p < 1.0f && top_p > 0.0f && !cands.empty()) {
            double cum = 0.0;
            size_t keep = 0;
            for (; keep < cands.size(); ++keep) {
                cum += cands[keep].first / sum;
                if (cum >= top_p) { ++keep; break; }
            }
            cands.resize(std::max<size_t>(1, keep));
            sum = 0.0;
            for (const auto& c : cands) sum += c.first;
        }
        double inv_s = (sum > 0.0) ? (1.0 / sum) : 0.0;
        for (auto& c : cands) c.first = static_cast<float>(c.first * inv_s);
    };
    std::vector<std::pair<float, int32_t>> cands_buf;
    cands_buf.reserve(256);

    // Degenerate repetition-loop detector: catches exact P-token cycles (P in 1..64)
    // repeated at least max(6, 48/P) consecutive times in the generated tail.
    auto detect_rep_loop = [&]() -> bool {
        const auto& tv = res.token_ids;
        const size_t n = tv.size();
        if (n < 48) return false;
        for (size_t p = 1; p <= 64; ++p) {
            size_t reps = std::max<size_t>(6, (48 + p - 1) / p);
            size_t need = p * reps;
            if (n < need) continue;
            bool match = true;
            for (size_t k = 0; k < need - p; ++k) {
                if (tv[n - 1 - k] != tv[n - 1 - k - p]) { match = false; break; }
            }
            if (match) return true;
        }
        return false;
    };

    while (res.completion_tokens < params.max_tokens && pos + 8 < max_model_len_) {
        bool rep_loop = detect_rep_loop();
        if (rep_loop && !in_thinking) {
            res.finish_reason = "stop";
            break;
        }
        // Check reasoning budget (or stuck thinking loop): inject <|end_message|><|message_model|><|content_text|>
        if ((budget > 0 && in_thinking && thinking_tokens >= budget) || (rep_loop && in_thinking)) {
            int32_t forced[3] = {
                tokenizer_.end_message_id(),
                tokenizer_.message_model_id(),
                tokenizer_.content_text_id()
            };
            int32_t batch[4] = { next_tok, forced[0], forced[1], forced[2] };
            forward_target(batch, 4, pos, false, false);
            if (dspark_enabled_) {
                draft_store_context(4, pos);
                for (int tap = 0; tap < 4; ++tap) {
                    cudaMemcpyAsync(ws_dflare_taps_[tap],
                                    ws_dflare_taps_[tap] + 3ull * InklingConfig::HIDDEN,
                                    InklingConfig::HIDDEN * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream_);
                }
            }
            for (int k = 0; k < 4; ++k) seq_.tokens.push_back(batch[k]);
            pos += 4;
            in_thinking = false;
            bool cont = true;
            for (int k = 0; k < 3 && cont; ++k) cont = emit_tok(forced[k]);
            if (!cont) break;
            cudaMemcpyAsync(h_logits_, ws_logits_, InklingConfig::VOCAB_SIZE * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            next_tok = sample_token(h_logits_, params, seq_.tokens, rng_state);
            if (is_stop(next_tok)) { emit_tok(next_tok); break; }
            if (!emit_tok(next_tok)) break;
            continue;
        }

        if (use_spec) {
            // Fused single-CUDA-graph DSpark propose + 8-token target verify (ZERO mid-step host sync!)
            bool greedy = (params.temperature <= 1e-5f);
            draft_propose_and_verify(next_tok, pos);
            res.dspark_draft_tokens += 7;
            stats_.dspark_draft_total.fetch_add(7);

            int accepted = 0;
            int32_t bonus = 0;
            const int32_t* spec = h_spec_pinned_;

            if (greedy) {
                launch_argmax_f32(ws_logits_, d_argmax_, 8, InklingConfig::UNPADDED_VOCAB_SIZE,
                                  InklingConfig::VOCAB_SIZE, stream_);
                cudaMemcpyAsync(h_argmax_pinned_, d_argmax_, 8 * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                while (accepted < 7 && h_argmax_pinned_[accepted] == spec[accepted]) ++accepted;
                bonus = h_argmax_pinned_[accepted];
            } else if (params.top_p >= 0.9999f && params.top_k <= 0) {
                // Fast GPU exact speculative rejection sampling (Gumbel-Max residual with min_p):
                // Copies only 88 bytes D2H total (spec + probs + argmax) instead of 6.4 MB!
                uint64_t step_seed = xorshift64(rng_state);
                launch_spec_verify_sample_f32(
                    ws_logits_, d_token_ids_ + 1, params.temperature, step_seed,
                    d_spec_probs_, d_argmax_,
                    InklingConfig::UNPADDED_VOCAB_SIZE, InklingConfig::VOCAB_SIZE, stream_,
                    params.min_p);
                cudaMemcpyAsync(h_spec_probs_pinned_, d_spec_probs_, 7 * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(h_argmax_pinned_, d_argmax_, 8 * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);

                bool rejected = false;
                for (int s = 0; s < 7; ++s) {
                    double r = static_cast<double>(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
                    if (r < static_cast<double>(h_spec_probs_pinned_[s])) {
                        ++accepted;
                    } else {
                        bonus = h_argmax_pinned_[s];
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = h_argmax_pinned_[7];
                }
            } else {
                // Exact lossless speculative rejection sampling for deterministic (delta) draft proposal:
                //   Accept spec[s] with probability p_s(spec[s]);
                //   On reject, sample bonus from residual p_s'(x) = p_s(x) / (1 - p_s(spec[s])) for x != spec[s].
                // Marginal output distribution is provably 100% identical to target p_s(x)!
                cudaMemcpyAsync(h_logits_, ws_logits_, 8ull * InklingConfig::VOCAB_SIZE * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);

                bool rejected = false;
                for (int s = 0; s < 7; ++s) {
                    const float* p_lg = h_logits_ + static_cast<size_t>(s) * InklingConfig::VOCAB_SIZE;
                    build_target_cands(p_lg, params.temperature, params.top_p, params.top_k, params.min_p, cands_buf);
                    int32_t tok = spec[s];
                    float pt = 0.0f;
                    for (const auto& c : cands_buf) {
                        if (c.second == tok) { pt = c.first; break; }
                    }
                    double r = static_cast<double>(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
                    if (r < static_cast<double>(pt)) {
                        ++accepted;
                    } else {
                        double rsum = 0.0;
                        for (const auto& c : cands_buf) if (c.second != tok) rsum += c.first;
                        if (rsum > 1e-12) {
                            double u = static_cast<double>(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0) * rsum;
                            double acc = 0.0;
                            bonus = cands_buf.back().second;
                            for (const auto& c : cands_buf) {
                                if (c.second == tok) continue;
                                acc += c.first;
                                if (acc >= u) { bonus = c.second; break; }
                            }
                        } else {
                            bonus = tok;  // p(tok) == 1.0
                        }
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sample_token(h_logits_ + 7ull * InklingConfig::VOCAB_SIZE,
                                         params, seq_.tokens, rng_state);
                }
            }

            // Truncate accepted at first EOS or max_tokens BEFORE committing KV/conv state
            // so post-EOS phantom tokens are never stored in seq_.tokens or prefix cache.
            int emit_accepted = 0;
            bool hit_stop_in_spec = false;
            for (int k = 0; k < accepted; ++k) {
                ++emit_accepted;
                if (is_stop(spec[k]) || (res.completion_tokens + emit_accepted) >= params.max_tokens) {
                    hit_stop_in_spec = true;
                    break;
                }
            }
            accepted = emit_accepted;

            res.dspark_accepted_tokens += accepted;
            stats_.dspark_accepted_total.fetch_add(accepted);

            int commit_count = accepted + 1;  // next_tok + accepted spec tokens
            // ZERO-COST exact conv-state rollback to exact `commit_count` (1..8)!
            if (commit_count < 8) {
                commit_conv_verify(commit_count);
            }
            // Store draft context KV for the exact committed tokens & copy tail DFlare tap to row 0
            draft_store_context(commit_count, pos);
            if (commit_count > 1) {
                for (int tap = 0; tap < 4; ++tap) {
                    cudaMemcpyAsync(ws_dflare_taps_[tap],
                                    ws_dflare_taps_[tap] + static_cast<size_t>(commit_count - 1) * InklingConfig::HIDDEN,
                                    InklingConfig::HIDDEN * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream_);
                }
            }
            seq_.tokens.push_back(next_tok);
            for (int k = 0; k < accepted; ++k) seq_.tokens.push_back(spec[k]);
            pos += commit_count;

            bool stopped = false;
            for (int k = 0; k < accepted; ++k) {
                if (is_stop(spec[k])) { emit_tok(spec[k]); stopped = true; break; }
                if (!emit_tok(spec[k]) || res.completion_tokens >= params.max_tokens) {
                    stopped = true; break;
                }
            }
            if (stopped || hit_stop_in_spec) break;

            next_tok = bonus;
            if (is_stop(next_tok)) { emit_tok(next_tok); break; }
            if (!emit_tok(next_tok)) break;
        } else {
            // Standard 1-token autoregressive decode step
            forward_target(&next_tok, 1, pos, /*compute_all_logits=*/false, false);
            if (dspark_enabled_) draft_store_context(1, pos);
            seq_.tokens.push_back(next_tok);
            pos += 1;

            if (params.temperature <= 1e-5f && params.repetition_penalty == 1.0f) {
                // Fast GPU argmax (4 bytes D2H instead of 800 KB!)
                launch_argmax_f32(ws_logits_, d_argmax_, 1, InklingConfig::UNPADDED_VOCAB_SIZE,
                                  InklingConfig::VOCAB_SIZE, stream_);
                cudaMemcpyAsync(h_argmax_pinned_, d_argmax_, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                next_tok = h_argmax_pinned_[0];
            } else {
                cudaMemcpyAsync(h_logits_, ws_logits_, InklingConfig::VOCAB_SIZE * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                next_tok = sample_token(h_logits_, params, seq_.tokens, rng_state);
            }
            if (is_stop(next_tok)) { emit_tok(next_tok); break; }
            if (!emit_tok(next_tok)) break;
        }
    }

    if (res.completion_tokens >= params.max_tokens && !res.token_ids.empty() && !is_stop(res.token_ids.back())) {
        res.finish_reason = "length";
    }
    res.decode_ms = now_ms() - t_decode0;
    stats_.decode_us_total.fetch_add(static_cast<uint64_t>(res.decode_ms * 1000.0));
    stats_.requests_active.fetch_sub(1);
    return res;
}

void InklingModel::run_profile_bench() {
    std::lock_guard<std::mutex> lock(gpu_mu_);
    reset_sequence();
    ensure_pages_for_len(4096);

    std::vector<int32_t> toks(512, 1000);
    // Warmup
    forward_target(toks.data(), 64, 0, false, false);
    if (dspark_enabled_) draft_store_context(64, 0);
    cudaStreamSynchronize(stream_);

    auto bench_fn = [&](const char* name, int iters, auto&& fn) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventRecord(e0, stream_);
        for (int i = 0; i < iters; ++i) fn(i);
        cudaEventRecord(e1, stream_);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        std::printf("[prof] %-28s: %7.3f ms/call\n", name, ms / iters);
    };

    bench_fn("target T=1 (1 logits)", 10, [&](int i) {
        forward_target(toks.data(), 1, 64 + i, false, false);
    });
    bench_fn("target T=8 (8 logits)", 10, [&](int i) {
        forward_target(toks.data(), 8, 80 + i * 8, true, true);
    });
    if (dspark_enabled_) {
        int32_t spec[7];
        // Warmup graph capture before timing
        draft_propose(1000, 160, spec);
        bench_fn("draft_propose (7 spec)", 10, [&](int) {
            draft_propose(1000, 160, spec);
        });
        bench_fn("draft_store_context T=8", 10, [&](int i) {
            draft_store_context(8, 160 + i * 8);
        });
    }
    bench_fn("prefill T=512 (1 chunk=512)", 1, [&](int) {
        reset_sequence();
        ensure_pages_for_len(1024);
        forward_target(toks.data(), 512, 0, false, false);
        if (dspark_enabled_) draft_store_context(512, 0);
    });

    // Sub-component breakdown on Layer 0 (NVFP4) & Layer 20 (MXFP8) & LM head for T=1, 8, 128, 512
    for (int T : {1, 8, 128, 512}) {
        const auto& lw0 = weights_.layers[0];
        const auto& lw20 = weights_.layers[20];
        char buf[64];
        std::snprintf(buf, sizeof(buf), "L0 qkvr BF16 T=%d", T);
        bench_fn(buf, 20, [&](int) {
            launch_bf16_gemm(ws_inputs_bf16_, lw0.qkvr_weight, ws_qkvr_, nullptr,
                             T, InklingConfig::QKVR_DIM, InklingConfig::HIDDEN,
                             InklingConfig::HIDDEN, InklingConfig::QKVR_DIM, stream_);
        });
        std::snprintf(buf, sizeof(buf), "L0 NVFP4 w13 T=%d", T);
        bench_fn(buf, 20, [&](int) {
            launch_moe_nvfp4_w13_situ(ws_mlp_in_, lw0.w13_weight, lw0.w13_scale, lw0.w13_global_scale,
                                      ws_topk_ids_, ws_topk_weights_, ws_exp_offsets_, ws_exp_sorted_ts_,
                                      ws_moe_inter_, T, stream_);
        });
        std::snprintf(buf, sizeof(buf), "L0 NVFP4 w2  T=%d", T);
        bench_fn(buf, 20, [&](int) {
            launch_moe_nvfp4_w2_combine(ws_moe_inter_, lw0.w2_weight, lw0.w2_scale, lw0.w2_global_scale,
                                        ws_topk_ids_, ws_exp_offsets_, ws_exp_sorted_ts_,
                                        ws_moe_w2_slots_, ws_moe_out_, T, stream_);
        });
        std::snprintf(buf, sizeof(buf), "L20 MXFP8 w13 T=%d", T);
        bench_fn(buf, 20, [&](int) {
            launch_moe_mxfp8_w13_situ(ws_mlp_in_, lw20.w13_weight, lw20.w13_scale,
                                      ws_topk_ids_, ws_topk_weights_, ws_exp_offsets_, ws_exp_sorted_ts_,
                                      ws_moe_inter_, T, stream_);
        });
        if (T <= 8) {
            std::snprintf(buf, sizeof(buf), "lm_head INT8 T=%d", T);
            bench_fn(buf, 10, [&](int) {
                launch_int8_linear(ws_inputs_bf16_, weights_.lm_head.weight, weights_.lm_head.scale,
                                   nullptr, nullptr, ws_logits_, T, InklingConfig::VOCAB_SIZE,
                                   InklingConfig::HIDDEN, 30.0f, stream_);
            });
        }
    }
}

}  // namespace inkling
