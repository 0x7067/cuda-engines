// Included after Engine in ncx_main.cu. The engine's ordinary state remains
// available for prefill. Only the projected verification rows are shared.
struct PackedGdp {
    static constexpr int slots = 3;
    struct alignas(16) State {
        bf16 q[3 * DQ], k[3 * DK], v[3 * DV];
        float ssm[GDP_HEADS * GDP_V * GDP_QK];
    };
    using Desc = ncx::GdpCommitDesc;
    State* states = nullptr;
    Desc* device = nullptr;
    std::vector<Desc> host;
    std::vector<int> layer_index;
    int layers = 0;

    // Each possible start row has a contiguous array of all GDP layers.
    // Graph capture bakes in slot, start and count. Commit may consume a
    // shorter prefix, using the same base address as verification.
    int base(int slot, int start, int count) const {
        if (slot < 0 || slot >= slots || start < 0 || count < 1 || count > HIST_SLOTS - start) {
            std::fprintf(stderr, "packed GDP: invalid slot %d or window %d+%d\n", slot, start, count);
            std::exit(2);
        }
        return (slot * HIST_SLOTS + start) * layers;
    }

    void init(Engine& e) {
        layer_index.assign(e.L.size(), -1);
        for (size_t i = 0; i < e.L.size(); ++i)
            if (e.L[i].mixer == 1) layer_index[i] = layers++;
        if (!layers || layers != e.mtp.n_gdp_commit) {
            std::fprintf(stderr, "packed GDP: verification history not initialized\n");
            std::exit(2);
        }
        states = e.dalloc<State>(slots * layers);
        host.resize(slots * HIST_SLOTS * layers);
        for (int s = 0; s < slots; ++s) {
            for (size_t i = 0; i < e.L.size(); ++i) {
                const int j = layer_index[i];
                if (j < 0) continue;
                const Gdp& g = e.L[i].gdp;
                State* p = states + s * layers + j;
                for (int r = 0; r < HIST_SLOTS; ++r)
                    host[base(s, r, 1) + j] = {g.ver_fused + r * GDP_FUSED, p->q, p->k, p->v,
                                               g.conv_w, g.A_log, g.dt_bias, p->ssm};
            }
        }
        device = e.dalloc<Desc>(host.size());
        CK(cudaMemcpy(device, host.data(), host.size() * sizeof(Desc), cudaMemcpyHostToDevice));
    }

    void save(Engine& e, int slot) {
        const Desc* dst = host.data() + base(slot, 0, 1);
        for (const Layer& l : e.L) {
            if (l.mixer != 1) continue;
            const Gdp& g = l.gdp;
            CK(cudaMemcpyAsync(dst->q_conv, g.q_conv, sizeof(State::q), cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(dst->k_conv, g.k_conv, sizeof(State::k), cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(dst->v_conv, g.v_conv, sizeof(State::v), cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(dst->ssm, g.ssm, sizeof(State::ssm), cudaMemcpyDeviceToDevice, e.st));
            ++dst;
        }
    }

    void verify(Engine& e, Layer& l, int slot, int start, int count) const {
        const int j = layer_index[&l - e.L.data()];
        const Desc& desc = host[base(slot, start, count) + j];
        ncx::launch_gdp_verify_ro(desc, l.gdp.o_norm, e.d_gdp_o + start * DG,
                                  e.d_gdp_onorm + start * DG, count, GDP_HEADS, -1e30f, EPS, e.st);
    }

    void verify_batch(Engine& e, Layer& l, const int starts[3], const int counts[3], int total_T) const {
        const int j = layer_index[&l - e.L.data()];
        ncx::GdpVerifyBatch batch{};
        int active = 0;
        for (int s = 0; s < 3; ++s) {
            if (!counts[s]) continue;
            batch.desc[active] = host[base(s, starts[s], counts[s]) + j];
            batch.start[active] = starts[s];
            batch.count[active] = counts[s];
            ++active;
        }
        if (active) {
            ncx::launch_gdp_verify_ro_batch(batch, active, l.gdp.ver_fused, l.gdp.o_norm,
                                            e.d_gdp_o, e.d_gdp_onorm, total_T, GDP_HEADS, -1e30f, EPS, e.st);
        }
    }

    void commit(Engine& e, int slot, int start, int count) const {
        ncx::launch_gdp_commit(device + base(slot, start, count), layers, count, GDP_HEADS, -1e30f, e.st);
    }

    void commit_batch(Engine& e, const int slots_in[3], const int starts[3], const int counts[3], int n_active,
                      cudaStream_t stream = nullptr) const {
        if (n_active <= 0) return;
        ncx::GdpCommitBatch batch{};
        for (int k = 0; k < n_active; ++k) {
            batch.descs[k] = device + base(slots_in[k], starts[k], counts[k]);
            batch.count[k] = counts[k];
        }
        ncx::launch_gdp_commit_batch(batch, n_active, layers, GDP_HEADS, -1e30f, stream ? stream : e.st);
    }

    void release(Engine& e) {
        CK(cudaStreamSynchronize(e.st));
        CK(cudaFree(device));
        CK(cudaFree(states));
        device = nullptr;
        states = nullptr;
        layers = 0;
    }
};
