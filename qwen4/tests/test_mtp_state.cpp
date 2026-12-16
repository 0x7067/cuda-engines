// Full-pack Qwen4 draft-state control. Compare proposal logits, since a
// correct target verifier can hide arbitrary changes in the proposals.
#include "model.hpp"
#include "../../common/test_verifier.hpp"

#include <array>
#include <bit>

namespace qwen4 {
using namespace verifier_test;
using C = ModelConfig;
using Snapshot = Qwen4StateSnapshot;
constexpr int page = C::KV_BLOCK_SIZE, depth = 4, prefix = 2050, chunk = 128;
constexpr auto mode = KvCacheMode::K8V5;
static_assert(page == 16 && prefix + 2 == (C::IDX_BUDGET_BLOCKS + 1) * C::IDX_COMPRESS_RATIO);
static_assert(std::endian::native == std::endian::little);

static Tokens prompt(const char* path) {
    Tokens ids(prefix);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(int32_t));
    require(f && f.peek() == EOF && !f.bad(), "Expected exactly 2050 little-endian int32 IDs");
    for (int id : ids) require(id >= 0 && id < C::VOCAB_SIZE, "Invalid prompt ID");
    return ids;
}

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Chain {
    int32_t pending;
    std::array<int32_t, depth> ids;
    std::array<Row, depth> rows;
    bool causal = true;
    bool absolute = true;
};

static void compare(const Chain& ref, const Chain& got, const std::string& tag) {
    require(ref.pending == got.pending, "Pending ID drift " + tag);
    for (int k = 0; k < depth; ++k) {
        const auto& a = ref.rows[k];
        const auto& b = got.rows[k];
        auto diff = std::mismatch(a.begin(), a.end(), b.begin());
        if (diff.first != a.end()) {
            std::fprintf(stderr, "%s k=%d token=%td BF16=%04x/%04x draft=%d/%d\n",
                         tag.c_str(), k, diff.first - a.begin(), unsigned(*diff.first),
                         unsigned(*diff.second), ref.ids[k], got.ids[k]);
            throw std::runtime_error("MTP proposal logits differ");
        }
        require(ref.ids[k] == got.ids[k], "Draft ID drift " + tag);
    }
    require(ref.causal && got.causal, "MTP selected rows outside the written chain " + tag);
    require(ref.absolute && got.absolute, "MTP lost absolute RoPE positions " + tag);
}

static void same(const Snapshot& a, const Snapshot& b) {
    require(a.cur_pos == b.cur_pos && a.rope_delta == b.rope_delta &&
            a.num_linear == b.num_linear && a.total_full == b.total_full && a.kv_mode == b.kv_mode &&
            std::equal(a.ple_ctx_host, a.ple_ctx_host + 2, b.ple_ctx_host) &&
            a.gdn_conv == b.gdn_conv && a.gdn_ssm == b.gdn_ssm && a.ple_conv == b.ple_conv &&
            a.k_cache == b.k_cache && a.v_cache == b.v_cache &&
            a.k_scale == b.k_scale && a.v_scale == b.v_scale &&
            a.idx_compressed_k == b.idx_compressed_k && a.idx_tail_k == b.idx_tail_k &&
            a.idx_tail_pos == b.idx_tail_pos && a.last_hc_hidden == b.last_hc_hidden &&
            a.draft_rings == b.draft_rings, "Committed target snapshot changed");
}

struct Case {
    Snapshot saved;
    Chain drafts;
};

struct VerifierTest {
    Qwen4Model m;

    VerifierTest(const ModelWeights& w, int ctx, PagedKvPool* pool = nullptr) {
        require(m.init(w, ctx, chunk, mode, true, false, pool) &&
                m.state_.has_mtp && m.state_.num_full == C::NUM_FULL &&
                m.state_.owns_kv == !pool && !m.fast_verify_, "Worker init failed");
    }

    // Only used on a private worker. FP16 scales and BF16 index keys are
    // finite in both patterns. Quantized values have opposite signs.
    void poison(bool b) {
        const auto& s = m.state_;
        require(s.owns_kv, "Cannot poison a shared pool");
        auto fill = [&](void* p, size_t stride, int byte) {
            check(cudaMemsetAsync(static_cast<uint8_t*>(p) + s.num_full * stride,
                                  byte, stride, m.stream_));
        };
        fill(s.k_cache, s.kv_layer_bytes_k, b ? 1 : 0);
        fill(s.v_cache, s.kv_layer_bytes_v, b ? 0xff : 0x11);
        fill(s.k_scale, s.kv_layer_scale_elems * sizeof(uint16_t), b ? 0x24 : 0x20);
        fill(s.v_scale, s.kv_layer_scale_elems * sizeof(uint16_t), b ? 0x30 : 0x28);
        const size_t index = C::IDX_HEAD_DIM * sizeof(__nv_bfloat16);
        fill(s.idx_compressed_k, s.max_blocks * index, b ? 0xbf : 0x3f);
        fill(s.idx_tail_k, C::IDX_COMPRESS_RATIO * index, b ? 0xbf : 0x3f);
        fill(s.idx_tail_pos, C::IDX_COMPRESS_RATIO * sizeof(int3), b ? 1 : 0);
    }

    Snapshot capture(int pos) {
        Snapshot s;
        require(m.capture_state_snapshot(s) && s.cur_pos == pos &&
                s.total_bytes() == m.snapshot_bytes(pos), "Snapshot failed");
        return s;
    }

    void pages(const Tokens& expected) {
        Tokens device(expected.size());
        check(cudaMemcpy(device.data(), m.d_block_table_, device.size() * sizeof(int32_t),
                         cudaMemcpyDeviceToHost));
        require(m.h_block_table_ == expected && device == expected, "Wrong MTP page mapping");
    }

    Chain propose(int32_t pending, int pos) {
        Chain out;
        out.pending = pending;
        require(pending >= 0 && pending < C::VOCAB_SIZE && m.state_.cur_pos == pos, "Bad anchor");
        int32_t token = pending;
        for (int k = 0; k < depth; ++k) {
            out.ids[k] = token = m.mtp_step(token, pos + k);
            check(cudaGetLastError());
            require(m.state_.cur_pos == pos && token >= 0 && token < C::VOCAB_SIZE, "Invalid MTP step");
            auto& row = out.rows[k];
            row.resize(C::VOCAB_SIZE);
            check(cudaMemcpy(row.data(), m.d_logits_, row.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            int best = -1;
            float value = -INFINITY;
            for (int i = 0; i < C::VOCAB_SIZE; ++i) {
                float x = std::bit_cast<float>(uint32_t(row[i]) << 16);
                if (!std::isfinite(x)) throw std::runtime_error("Nonfinite proposal logit");
                if (x > value) { best = i; value = x; }
            }
            require(best == token, "Draft argmax drift");
            int32_t count, selected[depth];
            check(cudaMemcpy(&count, m.d_idx_nsel_, sizeof(count), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(selected, m.d_idx_sel_, (k + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            out.causal &= count == k + 1;
            for (int i = 0; i <= k; ++i) out.causal &= selected[i] == i;
            // The fourth index key closes the block instead of entering
            // the tail. Earlier keys expose the actual RoPE coordinates.
            if (k + 1 < C::IDX_COMPRESS_RATIO) {
                int3 xyz;
                check(cudaMemcpy(&xyz, m.state_.idx_tail_pos + C::NUM_FULL * C::IDX_COMPRESS_RATIO + k,
                                 sizeof(xyz), cudaMemcpyDeviceToHost));
                out.absolute &= xyz.x == pos + k && xyz.y == pos + k && xyz.z == pos + k;
            }
        }
        return out;
    }

    Case cold(const Tokens& ids, int pos) {
        auto start = [&](bool b) {
            poison(b);
            m.reset_state();
            return m.forward_tokens(ids.data(), pos);
        };
        const int32_t anchor = start(false);
        Case ref{capture(pos), propose(anchor, pos)};
        // Do this before any paging. Old objects must fail here on real
        // proposal logits, before reaching an unsafe old page crossing.
        compare(ref.drafts, propose(start(true), pos), "poison A/B P=" + std::to_string(pos));
        require(ref.saved.total_full == C::NUM_FULL &&
                ref.saved.k_cache.size() == size_t(pos) * C::NUM_FULL * C::ATTN_KV_DIM &&
                ref.saved.v_cache.size() == ref.saved.k_cache.size() * 5 / 8,
                "Host snapshot included MTP scratch");
        same(ref.saved, capture(pos));
        // Restore directly over a live chain at the same target cursor.
        poison(true);
        restore(ref);
        std::printf("mtp_state static P=%d poison=A/B restored=1 depth=%d cells=%d EXACT\n",
                    pos, depth, depth * C::VOCAB_SIZE);
        return ref;
    }

    void restore(const Case& ref) {
        const int pos = ref.saved.cur_pos;
        require(m.restore_state_snapshot(ref.saved), "Host restore failed");
        require(m.mtp_step(ref.drafts.ids.back(), pos + depth) == -1, "Old proposal chain survived restore");
        compare(ref.drafts, propose(ref.drafts.pending, pos), "restored P=" + std::to_string(pos));
        same(ref.saved, capture(pos));
    }
};

// The occupied even pages belong to a different user of the same pool.
// Canary all layers, both caches and both scale tables before the worker starts.
static void guards(const PagedKvPool& pool, bool initialize) {
    auto region = [&](void* device, size_t pitch) {
        const size_t bytes = pitch / pool.total_blocks;
        for (int b : {0, 2}) {
            auto* start = static_cast<uint8_t*>(device) + b * bytes;
            const uint8_t marker = b ? 0x30 : 0x24;
            if (initialize) {
                check(cudaMemset2D(start, pitch, marker, bytes, pool.total_full));
            } else {
                std::vector<uint8_t> host(bytes * pool.total_full);
                check(cudaMemcpy2D(host.data(), bytes, start, pitch, bytes, pool.total_full,
                                   cudaMemcpyDeviceToHost));
                require(std::all_of(host.begin(), host.end(), [=](uint8_t v) { return v == marker; }),
                        "Unrelated physical page modified");
            }
        }
    };
    region(pool.k_cache, pool.kv_layer_bytes_k);
    region(pool.v_cache, pool.kv_layer_bytes_v);
    region(pool.k_scale, pool.kv_layer_scale_elems * sizeof(uint16_t));
    region(pool.v_scale, pool.kv_layer_scale_elems * sizeof(uint16_t));
}

static void run(const ModelWeights& w, const Tokens& ids) {
    Case aligned, partial;
    Tokens serial;
    {
        VerifierTest t(w, 2064);
        aligned = t.cold(ids, page);
        t.cold(ids, prefix);
        require(t.m.restore_state_snapshot(aligned.saved), "Serial reference restore failed");
        int32_t token = aligned.drafts.pending;
        for (int i = 0; i <= depth; ++i) {
            token = t.m.forward_tokens(&token, 1);
            require(token >= 0, "Serial reference failed");
            serial.push_back(token);
            if (!i) partial.saved = t.capture(page + 1);
        }
        require(t.m.restore_state_snapshot(partial.saved), "Partial reference restore failed");
        partial.drafts = t.propose(serial.front(), page + 1);
    }

    PagedKvPool pool;
    require(pool.init(4 * page, C::NUM_FULL + 1, mode), "Pool init failed");
    Tokens occupied, spare;
    require(pool.allocate_blocks(1, occupied) && pool.allocate_blocks(1, spare) &&
            pool.allocate_blocks(1, occupied) && occupied == Tokens{0, 2} && spare == Tokens{1},
            "Unexpected allocation order");
    guards(pool, true);
    VerifierTest t(w, 4 * page, &pool);
    auto& m = t.m;
    const int32_t anchor = m.forward_tokens(ids.data(), page);
    require(anchor == aligned.drafts.pending && pool.free_blocks.empty(), "Paged prefill failed");
    require(m.decode_step_mtp_greedy(anchor, depth).empty() && pool.free_blocks.empty(),
            "MTP did not reject a full pool");
    t.pages({3});
    same(aligned.saved, t.capture(page));
    guards(pool, false);

    pool.release_blocks(spare);
    const auto out = m.decode_step_mtp_greedy(anchor, depth);
    size_t keep = 1;
    while (keep <= depth && serial[keep - 1] != C::EOS_TOKEN_ID &&
           serial[keep - 1] == aligned.drafts.ids[keep - 1]) ++keep;
    require(out.size() == keep && std::equal(out.begin(), out.end(), serial.begin()) &&
            m.state().cur_pos == page + int(keep) && pool.free_blocks.empty(), "MTP verification drift");
    t.pages({3, 1});
    guards(pool, false);
    // LIFO remaps logical pages [3,1] to [1,3] at a one-token partial page.
    m.reset_state();
    t.restore(partial);
    t.pages({1, 3});
    m.reset_state();
    t.restore(aligned);
    m.reset_state();
    guards(pool, false);
    pool.release_blocks(occupied);
    std::sort(pool.free_blocks.begin(), pool.free_blocks.end());
    require(pool.free_blocks == Tokens{0, 1, 2, 3}, "Page leak or duplicate release");
    std::printf("mtp_state paged P=16,17 pressure=1 accepted=%zu guards=2 depth=%d EXACT\n", keep, depth);
}
} // namespace qwen4

int main(int argc, char** argv) try {
    using namespace qwen4;
    require(argc == 3, "Usage: test_mtp_state PACK.qbin PROMPT.i32");
    const auto ids = prompt(argv[2]);
    ModelWeights w;
    require(w.load_from_qbin(argv[1], true) && w.mtp.loaded && w.vocab_size == C::VOCAB_SIZE &&
            w.num_layers == C::NUM_LAYERS, "Expected a full Qwen4 pack with MTP");
    run(w, ids);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
