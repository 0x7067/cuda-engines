// One window per active slot. GDP kernels capture these offsets, while
// attention receives the current per-request position outside the graphs.
struct PackedRows {
    PackedGdp gdp;
    struct Window { int start, count, pos; } win[3]{};
    bf16* kv = nullptr;
    NcPackedDsa* h_dsa = nullptr;
    NcPackedDsa* d_dsa = nullptr;
    std::vector<const Dsa*> layers;
    static constexpr size_t stride = DSA_TOPK * ATT_HD;
    static constexpr uint64_t graph_flag = 1ull << 60;
    uint64_t key() const {
        uint64_t layout = 0;
        for (auto w : win) layout = (layout << 4) | w.count;
        return graph_flag | (layout << 32);
    }
    // Limit graph memory when changing acceptance lengths and cancellations
    // create many layouts. Serial graphs use a separate key space.
    std::vector<uint64_t> layouts;
    void touch(Engine& e) {
        const auto k = key();
        auto it = std::find(layouts.begin(), layouts.end(), k);
        if (it != layouts.end()) layouts.erase(it);
        else if (layouts.size() == 48) {
            const auto victim = layouts.front();
            layouts.erase(layouts.begin());
            auto& graphs = e.seg_graphs;
            graphs.erase(std::remove_if(graphs.begin(), graphs.end(), [victim](const auto& g) {
                if ((g.first & 0xffffffff00000000ull) != victim) return false;
                CK(cudaGraphExecDestroy(g.second));
                return true;
            }), graphs.end());
        }
        layouts.push_back(k);
    }
    bool direct() const {
        return win[0].count <= 1 && win[1].count <= 1 && win[2].count <= 1;
    }
    // No speculative suffix can be rejected in this layout. Update each
    // state directly instead of reading and recomputing it during commit.
    void plain(Engine& e, Layer& l, int n) const {
        NcGdpBatch states{};
        const int layer = gdp.layer_index[&l - e.L.data()];
        for (int s = 0; s < 3; ++s) {
            if (!win[s].count) continue;
            const int r = win[s].start;
            const auto& d = gdp.host[gdp.base(s, r, 1) + layer];
            states.q[r] = d.q_conv;
            states.k[r] = d.k_conv;
            states.v[r] = d.v_conv;
            states.ssm[r] = d.ssm;
        }
        auto& g = l.gdp;
        nc_gdp_batch(states, g.ver_fused, g.conv_w, g.A_log, g.dt_bias, g.o_norm,
                     e.d_gdp_onorm, n, GDP_HEADS, -1e30f, EPS, e.st);
    }
    void init(Engine& e) {
        gdp.init(e);
        for (const auto& l : e.L) if (l.mixer == 2) layers.push_back(&l.dsa);
        kv = e.dalloc<bf16>(3 * layers.size() * 2 * stride);
        CK(cudaMallocHost(&h_dsa, sizeof(NcPackedDsa)));
        d_dsa = e.dalloc<NcPackedDsa>(1);
    }
    bf16* keys(int slot, int layer) {
        return kv + (slot * layers.size() + layer) * 2 * stride;
    }
    void upload_dsa(Engine& e) {
        for (int s = 0; s < 3; ++s) {
            const auto w = win[s];
            for (int k = 0; k < w.count; ++k) {
                if (w.pos + k >= DSA_TOPK) std::abort();
                h_dsa->slot[w.start + k] = s;
                h_dsa->pos[w.start + k] = w.pos + k;
            }
        }
        CK(cudaMemcpyAsync(d_dsa, h_dsa, sizeof(NcPackedDsa), cudaMemcpyHostToDevice, e.st));
    }
    void verify_gdp(Engine& e, Layer& l, int T) const {
        int starts[3] = {win[0].start, win[1].start, win[2].start};
        int counts[3] = {win[0].count, win[1].count, win[2].count};
        gdp.verify_batch(e, l, starts, counts, T);
    }
    void save(Engine& e, int slot) {
        gdp.save(e, slot);
        const size_t bytes = size_t(e.pos) * ATT_HD * sizeof(bf16);
        for (int j = 0; j < (int)layers.size(); ++j) {
            bf16* k = keys(slot, j);
            CK(cudaMemcpyAsync(k, layers[j]->kc, bytes, cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(k + stride, layers[j]->vc, bytes, cudaMemcpyDeviceToDevice, e.st));
        }
    }
    // All rows fit below the sparse threshold. Uses device-resident per-row
    // (slot, pos) metadata so all 8 DSA layers capture into ONE unified CUDA graph.
    void attention(Engine& e, Dsa& d, int T) {
        const auto layer = std::find(layers.begin(), layers.end(), &d);
        if (layer == layers.end()) std::abort();
        const size_t j = size_t(layer - layers.begin());
        const int64_t slot_stride = (int64_t)layers.size() * 2 * (int64_t)stride;
        bf16* kv_layer = kv + j * 2 * stride;
        nc_packed_kv_append(e.d_dsa_k, e.d_dsa_v, kv_layer, slot_stride, (int64_t)stride,
                            d_dsa, T, ATT_HD, e.st);
        nc_packed_mqa_attention(e.d_dsa_q, kv_layer, slot_stride, (int64_t)stride,
                                d_dsa, e.d_dsa_o, e.d_split_o, e.d_split_ml,
                                T, ATT_HEADS, ATT_HD, e.st);
    }
    void release(Engine& e) {
        CK(cudaStreamSynchronize(e.st));
        for (auto& graph : e.seg_graphs)
            if (graph.first & graph_flag) CK(cudaGraphExecDestroy(graph.second));
        e.seg_graphs.erase(std::remove_if(e.seg_graphs.begin(), e.seg_graphs.end(),
            [](auto& graph){ return graph.first & graph_flag; }), e.seg_graphs.end());
        CK(cudaFree(d_dsa));
        CK(cudaFreeHost(h_dsa));
        CK(cudaFree(kv));
        gdp.release(e);
    }
};
