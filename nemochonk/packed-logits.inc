// Test mode only. Tagged serial requests 0..2 supply the reference for
// the same three tagged prompts. Never retain logits in a normal server.
struct PackedLogits {
    bool enabled = false;
    std::vector<float> reference[3], scratch;
    int compared[3]{};

    int index(const std::string& tag) {
        if (tag.size() != 1 || tag[0] < '0' || tag[0] > '2') {
            std::fprintf(stderr, "logit audit requires rid=0,1,2\n");
            std::exit(2);
        }
        return tag[0] - '0';
    }
    void capture(Engine& e, const std::string& tag) {
        auto& ref = reference[index(tag)];
        const size_t offset = ref.size();
        if (offset >= 256ull * VOCAB) {
            std::fprintf(stderr, "logit audit limit exceeded\n");
            std::exit(2);
        }
        ref.resize(offset + VOCAB);
        CK(cudaMemcpyAsync(ref.data() + offset, e.d_logits, VOCAB*sizeof(float), cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        for (int v = 0; v < VOCAB; ++v) {
            if (!std::isfinite(ref[offset + v])) {
                std::fprintf(stderr, "nonfinite serial logit rid=%s row=%zu index=%d\n", tag.c_str(), offset/VOCAB, v);
                std::exit(3);
            }
        }
    }
    void check(Engine& e, const std::string& tag, int position, int row) {
        const int i = index(tag);
        const size_t offset = size_t(position)*VOCAB;
        if (offset + VOCAB > reference[i].size()) {
            std::fprintf(stderr, "serial reference missing for rid=%d row=%d\n", i, position);
            std::exit(3);
        }
        scratch.resize(VOCAB);
        CK(cudaMemcpyAsync(scratch.data(), e.d_logits + size_t(row)*VOCAB, VOCAB*sizeof(float), cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        auto ref = reference[i].data() + offset;
        if (std::memcmp(ref, scratch.data(), VOCAB*sizeof(float))) {
            int changed = 0, first = -1;
            double worst = 0;
            for (int v = 0; v < VOCAB; ++v) {
                if (!std::memcmp(ref + v, scratch.data() + v, sizeof(float))) continue;
                if (!changed++) first = v;
                worst = std::max(worst, std::abs(double(ref[v]) - scratch[v]));
            }
            std::fprintf(stderr, "LOGITS DIFFER rid=%d row=%d first=%d changed=%d maximum=%g serial=%a packed=%a\n",
                i, position, first, changed, worst, double(ref[first]), double(scratch[first]));
            std::exit(3);
        }
        ++compared[i];
    }
};
