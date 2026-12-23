#pragma once

#include "model.hpp"
#include "../../common/test_verifier.hpp"

#include <algorithm>
#include <chrono>
#include <limits>

namespace qwen {

// Run before the scheduler starts, with a dedicated model and host spill enabled.
struct CacheLifetimeTest {
    using Tokens = verifier_test::Tokens;

    // Independent linear scan of the VRAM-only policy, including ties.
    static int scan(const std::vector<QwenEngine::KvBlock>& pages) {
        int cold = -1, sealed = -1;
        for (int i = 0; i < int(pages.size()); ++i) {
            const auto& b = pages[i];
            if (b.ref_count) continue;
            if (!b.last_used_tick) return i;
            auto& best = b.sealed ? sealed : cold;
            if (best < 0 || b.last_used_tick < pages[best].last_used_tick) best = i;
        }
        return cold < 0 ? sealed : cold;
    }

    static uint64_t occupancy(const std::vector<QwenEngine::KvBlock>& pages) {
        return std::count_if(pages.begin(), pages.end(),
                             [](const auto& b) { return b.ref_count || b.sealed; });
    }

    // No CUDA context or weights needed. Include ragged pools, shared owners,
    // tied ticks, retired checkpoints and exact-capacity reuse.
    static void page_index() {
        using verifier_test::require;
        QwenEngine m;
        for (int n : {1, 5, 63, 128, 257}) {
            m.num_kv_blocks_ = n;
            m.kv_blocks_.assign(n, {});
            m.rebuild_kv_pool_index();
            auto check = [&] {
                require(m.metrics_snapshot().kv_blocks_used == occupancy(m.kv_blocks_),
                        "KV occupancy differs from page scan");
            };
            for (int cycle = 0; cycle < 4; ++cycle) {
                for (int j = 0; j < n; ++j) {
                    const int id = scan(m.kv_blocks_);
                    require(id >= 0, "No unowned test page");
                    const auto epoch = m.kv_blocks_[id].epoch;
                    const auto tick = m.lru_clock_;
                    require(m.alloc_kv_block() == id, "KV victim differs from page scan");
                    const auto& b = m.kv_blocks_[id];
                    require(!b.sealed && b.ref_count == 1 && b.epoch == epoch + 1 &&
                            b.last_used_tick == tick + 1, "KV ownership or epoch mismatch");
                    check();
                }
                m.kv_blocks_.front().sealed = true;
                require(m.alloc_kv_block(0) == 0, "Sole owner could not reuse its page");
                for (int i = n - 1; i >= 0; --i) {
                    auto& b = m.kv_blocks_[i];
                    b.sealed = (i + cycle) % 3 == 0;
                    b.last_used_tick = 1 + (i * 17 + cycle) % 7;
                    ++b.ref_count;
                    m.release_kv_block(i);
                    check();
                    m.release_kv_block(i);
                    check();
                }
                if (cycle == 2) m.clear_prefix_cache();
            }
            // Exercise both incremental and bulk updates with a full prefix.
            m.clear_prefix_cache();
            auto& ck = m.prefix_checkpoints_.emplace_back();
            ck.id = 1;
            for (int i = 0; i < n; ++i) {
                const int id = m.alloc_kv_block();
                m.kv_blocks_[id].sealed = true;
                ck.block_ids.push_back(id);
                ck.block_epochs.push_back(m.kv_blocks_[id].epoch);
            }
            auto blocks = ck.block_ids;
            m.release_slot_blocks(blocks);
            check();
            require(m.acquire_prefix_blocks(ck.id, blocks) && blocks == ck.block_ids &&
                    m.kv_pool_index_[1].victim < 0, "Restored pages could be evicted");
            check();
            m.release_slot_blocks(blocks);
            m.clear_prefix_cache();
            check();
        }
        std::puts("Qwen KV page selection, epochs and occupancy EXACT");
    }

    static void bench_pages() {
        using Clock = std::chrono::steady_clock;
        constexpr int n = 262144 / 16;
        QwenEngine m;
        m.num_kv_blocks_ = n;
        m.kv_blocks_.resize(n);
        auto ref = m.kv_blocks_;
        uint64_t expected = 0, actual = 0;
        const auto start = Clock::now();
        for (int j = 0; j < n; ++j) {
            const int id = scan(ref);
            auto& b = ref[id];
            b.ref_count = 1;
            ++b.epoch;
            b.last_used_tick = j + 1;
            expected += (id + 1) * occupancy(ref);
        }
        const auto mid = Clock::now();
        m.rebuild_kv_pool_index();
        for (int j = 0; j < n; ++j) {
            const int id = m.alloc_kv_block();
            actual += (id + 1) * m.m_kv_used_.load(std::memory_order_relaxed);
        }
        const auto end = Clock::now();
        verifier_test::require(actual == expected, "KV cold fill disagrees with scan");
        using Millis = std::chrono::duration<double, std::milli>;
        std::printf("Qwen CPU cold fill %d pages, linear scan %.3f ms, index build + fill %.3f ms\n",
                    n, Millis(mid - start).count(), Millis(end - mid).count());
    }

    static void mark(QwenEngine& m, int slot, int tag) {
        auto& s = m.batch_slots_[slot];
        verifier_test::require(cudaMemsetAsync(s.conv_buf, tag, 1, m.stream_) == cudaSuccess &&
                               cudaMemsetAsync(s.ssm_buf, tag+1, 1, m.stream_) == cudaSuccess &&
                               cudaMemsetAsync(s.d_last_hid, tag+2, 1, m.stream_) == cudaSuccess,
                               "Could not mark checkpoint state");
    }

    static bool coherent(QwenEngine& m, const Tokens& blocks, int tag) {
        m.wait_ckpt_inflight();
        if (m.prefix_checkpoints_.size() != 1 || m.prefix_cache_count() != 1) return false;
        const auto& ck = m.prefix_checkpoints_.front();
        auto first = [](const void* p) { return *static_cast<const unsigned char*>(p); };
        return ck.pinned_keep && ck.block_ids == blocks &&
               first(ck.conv_host) == tag && first(ck.ssm_host) == tag+1 &&
               first(ck.last_hid_host) == tag+2;
    }

    static int references(const QwenEngine& m) {
        int refs = 0;
        for (const auto& b : m.kv_blocks_) refs += b.ref_count;
        return refs;
    }

    // At capacity the last pending MTP pair needs to write into a sealed
    // page. Reclaim only its snapshot, keeping both the data and sole owner.
    static void exact_fit(QwenEngine& m) {
        using verifier_test::require;
        m.reset_state();
        m.clear_prefix_cache();
        const Tokens key(64, 42);
        m.forward_tokens(key.data(), int(key.size()), false);
        m.save_prefix_checkpoint(key, false);
        const int tail = m.active_blocks_.back();
        const auto epoch = m.kv_blocks_[tail].epoch;
        require(m.kv_blocks_[tail].sealed && m.prefix_checkpoints_.size() == 1,
                "No sealed last page");
        Tokens others;
        while (references(m) < m.num_kv_blocks_) others.push_back(m.alloc_kv_block());
        // An extra live owner must prevent both overwrite and epoch change.
        ++m.kv_blocks_[tail].ref_count;
        bool refused = false;
        try {
            m.ensure_blocks_writable(63, 1, false);
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()) != "KV block pool exhausted") throw;
            refused = true;
        }
        require(refused && m.kv_blocks_[tail].epoch == epoch, "Overwrote a shared page");
        --m.kv_blocks_[tail].ref_count;
        m.ensure_blocks_writable(63, 1, false);
        require(m.active_blocks_.back() == tail && m.kv_blocks_[tail].ref_count == 1 &&
                m.kv_blocks_[tail].epoch != epoch && !m.kv_blocks_[tail].sealed &&
                m.prefix_checkpoints_.empty() && m.prefix_cache_count() == 0 && !m.ckpt_inflight_,
                "Full pool retained a stale or in-flight snapshot");
        m.release_slot_blocks(others);
        m.reset_state();
        require(references(m) == 0, "Exact fit leaked a page");
        std::puts("Sealed page at capacity and shared-owner refusal EXACT");
    }

    static void run(QwenEngine& m) {
        using verifier_test::require;
        require(m.num_batch_slots_ >= 2 && m.prefix_cache_slots_ >= 2 && m.host_kv_max_slots_ >= 2,
                "Need two batch slots, prefix caching and two host pages");
        std::string failures;
        auto check = [&](bool ok, const char* reason) {
            if (!ok) failures += std::string("\n  ") + reason;
        };
        const Tokens key(64, 42);
        Tokens blocks, tokens;
        int pos = 0;
        auto fresh = [&] {
            m.reset_state();
            m.clear_prefix_cache();
            m.forward_tokens(key.data(), int(key.size()), false);
            mark(m, 0, 10);
            m.save_prefix_checkpoint(key, false, true);
            require(m.prefix_checkpoints_.size() == 1, "No checkpoint");
            return m.prefix_checkpoints_.front().id;
        };
        // Re-save the same token key with a different page and distinct
        // activation bytes. Only an unchanged page map may reuse the snapshot.
        auto first = fresh();
        const bool pending = m.ckpt_inflight_;
        m.ensure_blocks_writable_slot(1, blocks, 0, 1);
        m.release_slot_blocks(blocks);
        check(!pending || m.ckpt_inflight_, "Allocating a free page drained checkpoint DMA");
        m.save_prefix_checkpoint(key, false);
        check(m.find_prefix_ckpt(first) && coherent(m, m.active_blocks_, 10),
              "Same-page solo save replaced the checkpoint");
        m.ensure_blocks_writable(0, 1, false);
        mark(m, 0, 20);
        m.save_prefix_checkpoint(key, false);
        check(coherent(m, m.active_blocks_, 20), "Duplicate solo key mixed snapshots");
        require(m.restore_prefix_to_slot(1, m.prefix_checkpoints_.front().id, blocks, tokens, pos),
                "Could not share resident checkpoint");
        require(blocks == m.active_blocks_ && references(m) == 2 * int(blocks.size()),
                "Resident pages must have two owners");
        m.ensure_blocks_writable_slot(1, blocks, 0, 1);
        mark(m, 1, 30);
        m.save_prefix_from_slot(1, key, blocks, false, true);
        check(coherent(m, blocks, 30), "Duplicate slot key mixed snapshots");
        auto slot_id = m.prefix_checkpoints_.front().id;
        check(m.prefix_checkpoints_.front().has_mtp_kv, "Slot save lost MTP validity");
        m.save_prefix_from_slot(1, key, blocks, false, false);
        check(m.find_prefix_ckpt(slot_id) && !m.prefix_checkpoints_.front().has_mtp_kv,
              "Same-page slot save replaced the checkpoint or retained MTP validity");
        m.release_slot_blocks(blocks);
        m.reset_state();

        auto spill = [&](uint64_t id) {
            m.wait_ckpt_inflight();
            require(m.spill_coldest_vram_blocks_to_host(2), "No cold pages");
            auto* cp = m.find_prefix_ckpt(id);
            require(cp && std::count_if(cp->block_ids.begin(), cp->block_ids.end(),
                                       [](int b) { return b < 0; }) == 2, "Expected two spilled pages");
        };
        for (int slot : {0, 1}) {
            spill(slot_id);
            const int before = references(m);
            if (slot == 0) m.restore_prefix_checkpoint(slot_id);
            else require(m.restore_prefix_to_slot(1, slot_id, blocks, tokens, pos), "Slot restore failed");
            const auto& pages = slot ? blocks : m.active_blocks_;
            auto* ck = m.find_prefix_ckpt(slot_id);
            require(ck && (slot ? tokens : m.active_tokens_) == key && pages.size() == 4 &&
                    pages == ck->block_ids && !m.m_host_kv_used_.load(),
                    "Mixed resident and host restore returned the wrong pages");
            bool held = references(m) == before + int(pages.size());
            if (slot == 0) m.reset_state();
            else m.release_slot_blocks(blocks);
            check(held && references(m) == before, slot ? "Slot restore leaked KV references"
                                                       : "Solo restore leaked KV references");
        }

        // The previous live prefix gives up one page, enough for the first
        // destination only. All references, host pins and live keys must unwind.
        const auto id = fresh();
        m.reset_state();
        spill(id);
        const Tokens unrelated(17, 43);
        m.forward_tokens(unrelated.data(), 1, false);
        Tokens fillers;
        auto fill_free = [&] {
            int free = 0;
            for (const auto& b : m.kv_blocks_) free += !b.is_active() && !b.sealed;
            while (free-- > 0) fillers.push_back(m.alloc_kv_block());
        };
        fill_free();
        const int expected = references(m) - int(m.active_blocks_.size());
        bool exhausted = false;
        try {
            m.restore_prefix_checkpoint(id);
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()) != "KV block pool exhausted") throw;
            exhausted = true;
        }
        check(exhausted && references(m) == expected &&
              std::none_of(m.host_slots_.begin(), m.host_slots_.end(),
                           [](const auto& h) {
                               return h.last_used_tick == std::numeric_limits<int64_t>::max();
                           }),
              "Failed restore leaked destination pages or host pins");
        check(m.active_blocks_.empty() && m.active_tokens_.empty() && !m.cur_pos_,
              "Failed restore retained the old live key");
        m.release_slot_blocks(fillers);
        m.reset_state();

        // Retry with a cold two-page checkpoint as the only source of VRAM.
        // Limit the existing slab to the two pending host pages, so the nested
        // spill has to discard the cold checkpoint without evicting either.
        m.forward_tokens(unrelated.data(), int(unrelated.size()), false);
        m.save_prefix_checkpoint(unrelated, false);
        m.reset_state();
        fill_free();
        const auto capacity = m.host_kv_max_slots_;
        const auto allocated = m.host_slots_.size();
        m.host_slots_.resize(2);
        m.host_kv_max_slots_ = 2;
        bool restored = m.restore_prefix_to_slot(1, id, blocks, tokens, pos);
        check(restored && tokens == key && m.find_prefix_ckpt(id) && m.prefix_checkpoints_.size() == 1,
              "Nested spill overwrote a pending restore");
        m.host_slots_.resize(allocated);
        m.host_kv_max_slots_ = capacity;
        m.release_slot_blocks(blocks);
        m.release_slot_blocks(fillers);
        m.clear_prefix_cache();
        m.reset_state();
        require(failures.empty(), "Cache lifetime regressions" + failures);
        std::puts("Qwen duplicate snapshots, mixed host restores and exhausted KV rollback EXACT");
    }
};

} // namespace qwen
