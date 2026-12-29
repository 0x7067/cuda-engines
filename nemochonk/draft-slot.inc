// One NCX worker issues complete draft chains on e.st. The immutable proxy
// head stays resident. Only its last 512 rows change between requests.
struct DraftContext {
    static constexpr int rows = Engine::Mtp::PROXY_CTX;
    static constexpr int pairs = rows * (H / 64);
    static_assert(Engine::Mtp::PROXY_BASE % 32 == 0 && rows % 32 == 0);
    int32_t vocab[rows];
    uint4 codes[pairs];
    __half2 scales[pairs];
};

// The proxy kernel packs whole 32-row tiles. Exchange the mutable tail in
// stream order so CUDA graphs can keep using the original base addresses.
__global__ void swap_draft_context(DraftContext* saved, int32_t* vocab,
                                   uint4* codes, __half2* scales) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < DraftContext::rows) {
        const int32_t tok = vocab[i];
        vocab[i] = saved->vocab[i];
        saved->vocab[i] = tok;
    }
    if (i < DraftContext::pairs) {
        const uint4 c = codes[i];
        const __half2 s = scales[i];
        codes[i] = saved->codes[i];
        scales[i] = saved->scales[i];
        saved->codes[i] = c;
        saved->scales[i] = s;
    }
}

struct DraftSlot {
    DraftSlot() = default;
    DraftSlot(const DraftSlot&) = delete;
    DraftSlot& operator=(const DraftSlot&) = delete;

    DraftContext* ctx = nullptr;
    int8_t *kc = nullptr, *vc = nullptr;
    float *ks = nullptr, *vs = nullptr;
    bf16 *prev = nullptr, *anchor = nullptr, *attn = nullptr;
    int pos = 0, lo = 0, written = 0;
    bool ready = false;
    std::vector<uint8_t> membership;
    std::vector<int32_t> ids, rows, tokens;
    int prompt_used = 0, cursor = 0;
    cudaGraphExec_t first = nullptr, reuse = nullptr, ab = nullptr, ba = nullptr;

    void init(Engine& e) {
        auto& m = e.mtp;
        if (!m.loaded) return;
        ctx = e.dalloc<DraftContext>(1);
        CK(cudaMemsetAsync(ctx, 0, sizeof(*ctx), e.st));
        CK(cudaMemsetAsync(ctx->vocab, 0xff, sizeof(ctx->vocab), e.st));
        kc = e.dalloc<int8_t>((size_t)m.W_mtp * ATT_HD);
        vc = e.dalloc<int8_t>((size_t)m.W_mtp * ATT_HD);
        ks = e.dalloc<float>(m.W_mtp);
        vs = e.dalloc<float>(m.W_mtp);
        prev = e.dalloc<bf16>(H);
        anchor = e.dalloc<bf16>(H);
        attn = e.dalloc<bf16>(H);
        membership = m.in_sub;
        for (auto& entry : membership) if (entry == 2) entry = 0;
        ids.assign(DraftContext::rows, -1);
    }

    // Pair calls around prefill, a complete mtp_chain or a KV catch-up.
    // Chain scratch and ring metadata are consumed before mtp_draft_step
    // returns. Graphs capture private ring and anchor pointers per slot.
    void swap(Engine& e) {
        if (!ctx) return;
        auto& m = e.mtp;
        constexpr int base = Engine::Mtp::PROXY_BASE;
        constexpr int offset = base * (H / 64);
        swap_draft_context<<<(DraftContext::pairs + 255) / 256, 256, 0, e.st>>>(
            ctx, m.d_dvocab + base, m.d_proxy_codes + offset, m.d_proxy_scales + offset);
        CK(cudaGetLastError());
        std::swap(kc, m.kc_i8);
        std::swap(vc, m.vc_i8);
        std::swap(ks, m.ks_f32);
        std::swap(vs, m.vs_f32);
        std::swap(prev, m.h_prev);
        std::swap(anchor, m.u0_anchor);
        std::swap(attn, m.x_attn_anchor);
        std::swap(pos, m.mpos);
        std::swap(lo, m.mpos_lo);
        std::swap(written, m.ring_max_written);
        std::swap(ready, m.anchor_ready);
        membership.swap(m.in_sub);
        ids.swap(m.ctx_ids);
        rows.swap(m.pend_rows);
        tokens.swap(m.pend_toks);
        std::swap(prompt_used, m.ctx_prompt_used);
        std::swap(cursor, m.ctx_reply_cursor);
        std::swap(first, m.g_step0);
        std::swap(reuse, m.g_reuse);
        std::swap(ab, m.g_chain_ab);
        std::swap(ba, m.g_chain_ba);
    }

    void note_tokens(const int* toks, int n) {
        if (!ctx) return;
        for (int i = 0; i < n; ++i) {
            const int tok = toks[i];
            if (tok < 0 || tok >= VOCAB || membership[(size_t)tok] != 0) continue;
            const int slot = Engine::Mtp::PROXY_PROMPT +
                             (cursor++ & (Engine::Mtp::PROXY_CTX - Engine::Mtp::PROXY_PROMPT - 1));
            if (ids[(size_t)slot] >= 0) membership[(size_t)ids[(size_t)slot]] = 0;
            membership[(size_t)tok] = 2;
            ids[(size_t)slot] = tok;
            rows.push_back(slot);
            tokens.push_back(tok);
        }
    }

    // Pack pending dynamic context tokens directly into this slot's private DraftContext
    // without touching global proxy memory or running swap_draft_context.
    // Uses a disjoint per-slot slice of m.{h,d}_ctx_{rows,toks} so all 3 slots can flush async.
    void flush_ctx(Engine& e, int slot_idx) {
        if (!ctx || rows.empty()) return;
        auto& m = e.mtp;
        const int n = (int)std::min<size_t>(rows.size(), (size_t)Engine::Mtp::PROXY_CTX);
        const size_t off = (size_t)slot_idx * Engine::Mtp::PROXY_CTX;
        int32_t* h_r = m.h_ctx_rows + off;
        int32_t* h_t = m.h_ctx_toks + off;
        int32_t* d_r = m.d_ctx_rows + off;
        int32_t* d_t = m.d_ctx_toks + off;
        for (int i = 0; i < n; ++i) {
            int r = rows[(size_t)i];
            if (r >= Engine::Mtp::PROXY_BASE) r -= Engine::Mtp::PROXY_BASE;
            h_r[i] = r;
            h_t[i] = tokens[(size_t)i];
        }
        CK(cudaMemcpyAsync(d_r, h_r, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(d_t, h_t, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, e.st));
        ncx::launch_mtp_proxy_pack_rows(make_lm_view(e.lm_head), d_r, d_t, n,
                                        ctx->vocab, ctx->codes, ctx->scales, e.st);
        rows.clear();
        tokens.clear();
    }

    void release(Engine& e) {
        if (!ctx) return;
        CK(cudaStreamSynchronize(e.st));
        for (auto graph : {first, reuse, ab, ba}) if (graph) CK(cudaGraphExecDestroy(graph));
        CK(cudaFree(kc));
        CK(cudaFree(vc));
        CK(cudaFree(ks));
        CK(cudaFree(vs));
        CK(cudaFree(prev));
        CK(cudaFree(anchor));
        CK(cudaFree(attn));
        CK(cudaFree(ctx));
        ctx = nullptr;
        first = reuse = ab = ba = nullptr;
    }
};
