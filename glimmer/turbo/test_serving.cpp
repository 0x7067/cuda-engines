// Run make check-glimmer-turbo with the patched Turbo sources.
// Include the implementation for the private sampler. Section GC drops the
// unused llama.cpp entry points, so no model, CUDA or server build is needed.
#include "sampling.cpp"
#include "llama-kv-state.h"

#include <cassert>
#include <cstdio>
#include <numeric>

#ifdef NDEBUG
#error This test requires assertions
#endif

static void test_banned_top_k() {
    common_sampler sampler{.prev = ring_buffer<llama_token>(32)};
    std::mt19937 rng(971);
    llama_tokens ids(257);
    std::iota(ids.begin(), ids.end(), 0);
    llama_top_k_row row{};

    // Simulate a device prefix of a larger vocabulary. Keep the reference
    // candidates in token ID order, just like set_logits() on the full row.
    std::vector<llama_token_data> full(ids.size());
    auto shuffle_row = [&] {
        std::shuffle(ids.begin(), ids.end(), rng);
        row.n = 128;
        for (int i = 0; i < int(ids.size()); ++i) {
            full[ids[i]] = {ids[i], (100 - i) * 0.125f, 0.0f};
            if (i < row.n) {
                row.id[i] = ids[i];
                row.logit[i] = full[ids[i]].logit;
            }
        }
    };
    auto check = [&](int k, bool expect_fast) {
        const bool fast = sampler.set_logits_banned_top_k(row, k);
        assert(fast == expect_fast);
        if (!fast) return;

        auto ref = full;
        for (auto id : sampler.banned) ref.at(id).logit = -INFINITY;
        std::partial_sort(ref.begin(), ref.begin() + k, ref.end(),
                [](const auto & a, const auto & b) { return a.logit > b.logit; });
        const auto & got = sampler.cur_p;
        assert(got.data == sampler.cur.data() && got.size == size_t(k));
        assert(got.sorted && got.selected == -1);
        for (int i = 0; i < k; ++i) {
            assert(got.data[i].id == ref[i].id);
            assert(got.data[i].logit == ref[i].logit && got.data[i].p == 0);
        }
    };

    shuffle_row();
    sampler.banned = {ids[200]}; // ban outside the captured prefix
    check(0, false);
    check(127, true);
    check(128, false);
    sampler.banned = {ids[0], ids[0], ids[2]};
    check(1, true);
    for (int n : {-1, 0, 1, 2, 3, 4, 5}) {
        row.n = n;
        check(2, n == 5); // survivors 1 and 3, plus proof of a lower score
    }
    row.n = 128;
    sampler.banned.assign(ids.begin(), ids.begin() + row.n);
    check(1, false);

    sampler.banned = {ids[0]};
    for (int i : {1, 4, 5}) {
        const auto save = row.logit[i + 1];
        row.logit[i + 1] = row.logit[i];
        check(4, i == 5); // interior and cutoff ties force the full CPU sort
        row.logit[i + 1] = save;
    }
    for (float x : {NAN, INFINITY, -INFINITY}) {
        const auto save = row.logit[0];
        row.logit[0] = x;
        check(1, false);
        row.logit[0] = save;
    }

    for (int trial = 0; trial < 32; ++trial) {
        shuffle_row();
        sampler.banned = {ids[200]};
        int available = row.n - 1;
        for (int i = 0; i < row.n - 1; ++i) {
            if (rng() % 4 == 0) {
                sampler.banned.push_back(ids[i]);
                --available;
            }
        }
        for (int k = 1; k <= 128; ++k) check(k, k <= available);
    }
}

struct metadata_buffer final : llama_io_write_i {
    std::vector<uint8_t> bytes;

    void write(const void * src, size_t n) override {
        const auto * p = static_cast<const uint8_t *>(src);
        bytes.insert(bytes.end(), p, p + n);
    }
    void write_tensor(ggml_tensor *, size_t, size_t) override { assert(false); }
    size_t n_bytes() override { return bytes.size(); }
    template<class T> void append(const T & x) { write(&x, sizeof(x)); }
};

// Mirror the full-capacity scan and per-cell ID filtering in the original
// writer. A different range split also changes the tensor copy descriptors.
static void check_state(const llama_kv_cells & cells) {
    for (int id : {-1, 0, 1, 2, LLAMA_MAX_SEQ - 1}) {
        for (auto type : {LLAMA_SWA_TYPE_NONE, LLAMA_SWA_TYPE_STANDARD, LLAMA_SWA_TYPE_CHUNKED, LLAMA_SWA_TYPE_SYMMETRIC}) {
            const uint32_t window = type == LLAMA_SWA_TYPE_NONE ? 0 : 9;
            llama_kv_state::ranges ref, got;
            uint32_t count = 0;
            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (cells.is_empty(i)) continue;
                if (id != -1 && (!cells.seq_has(i, id) ||
                        llama_hparams::is_masked_swa(window, type, cells.pos_get(i), cells.seq_pos_max(id)))) continue;
                if (ref.empty() || ref.back().second != i) ref.emplace_back(i, i);
                ++ref.back().second;
                ++count;
            }
            assert(llama_kv_state::collect(cells, id, window, type, got) == count);
            assert(got == ref);

            for (int limit : {3, LLAMA_MAX_SEQ}) {
                for (bool ext : {false, true}) {
                    metadata_buffer expected, actual;
                    for (auto [start, end] : ref) {
                        for (uint32_t i = start; i < end; ++i) {
                            std::vector<llama_seq_id> ids;
                            for (int s = 0; s < limit; ++s) {
                                if ((s == id || id == -1) && cells.seq_has(i, s)) ids.push_back(s);
                            }
                            expected.append(cells.pos_get(i));
                            expected.append(uint32_t(ids.size()));
                            if (ext) expected.append(cells.ext_get(i));
                            for (auto s : ids) expected.append(s);
                        }
                    }
                    llama_kv_state::write_meta(actual, cells, got, id, limit, ext);
                    assert(actual.bytes == expected.bytes);
                }
            }
        }
    }
}

static void test_seq_pos() {
    llama_kv_cells cells;
    cells.resize(195);
    auto check = [&] {
        check_state(cells);
        for (int s : {0, 1, 2, LLAMA_MAX_SEQ - 1}) {
            for (uint32_t n = 0; n <= cells.size(); ++n) {
                std::vector<llama_pos> out(n + 2, -2);
                cells.get_seq_pos(s, out.data() + 1, n);
                assert(out.front() == -2 && out.back() == -2);
                std::vector<llama_pos> compact(n + 2, -2);
                cells.get_seq_pos(s, compact.data() + 1, n, true);
                assert(compact.front() == -2 && compact.back() == -2);
                for (uint32_t i = 0; i < n; ++i) {
                    const bool visible = !cells.is_empty(i) && cells.seq_has(i, s);
                    assert(out[i + 1] == (visible ? cells.pos_get(i) : -1));
                    const auto p = compact[i + 1];
                    if (p >= -1) {
                        assert(p == out[i + 1]);
                    } else {
                        const uint32_t next = uint32_t(~p) * 64;
                        assert(i % 64 == 0 && next > i && next <= n);
                        for (uint32_t k = i; k < next; ++k) assert(out[k + 1] == -1);
                    }
                }
            }
        }
    };

    check();
    // Complete, absent, mixed and partial words. Positions can repeat, and
    // one cell may be visible to multiple sequences in a unified cache.
    for (uint32_t i = 0; i < cells.size(); ++i) {
        cells.pos_set(i, (i * 13) % 71);
        cells.ext_set(i, {int(i), int(i % 7), int(2*i)});
        cells.seq_add(i, i < 64 ? 0 : i < 128 ? 1 : i % 2);
        if (i % 7 == 0) cells.seq_add(i, LLAMA_MAX_SEQ - 1);
    }
    check();
    const auto saved = cells.cp(60, 72);
    cells.seq_rm(0, 4, 48);
    cells.seq_keep(63, LLAMA_MAX_SEQ - 1);
    cells.pos_add(64, -100);
    cells.pos_add(129, 13);
    check();
    cells.reset_shift();
    cells.set(60, saved);
    check();
    cells.reset();
    cells.pos_set(194, 1234);
    cells.seq_add(194, 0);
    check();
    cells.rm(194);
    cells.pos_set(63, 7);
    cells.pos_set(64, 8);
    cells.seq_add(63, 1);
    cells.seq_add(64, 1);
    cells.pos_set(66, 17); // occupied without a sequence, in a full save
    check();
}

int main() {
    test_banned_top_k();
    test_seq_pos();
    puts("Glimmer Turbo hard bans, KV sequence positions and state metadata passed");
}
