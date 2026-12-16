#pragma once

#include "model.hpp"
#include "../../common/test_verifier.hpp"

#include <algorithm>
#include <limits>

namespace qwen {

// Run before the scheduler starts, with a dedicated model and host spill enabled.
struct CacheLifetimeTest {
    using Tokens = verifier_test::Tokens;

    static void mark(QwenEngine& m, int slot, int tag) {
        auto& s = m.batch_slots_[slot];
        verifier_test::require(cudaMemsetAsync(s.conv_buf, tag, 1, m.stream_) == cudaSuccess &&
                               cudaMemsetAsync(s.ssm_buf, tag+1, 1, m.stream_) == cudaSuccess &&
                               cudaMemsetAsync(s.d_last_hid, tag+2, 1, m.stream_) == cudaSuccess,
                               "Could not mark checkpoint state");
    }

    static bool coherent(QwenEngine& m, const Tokens& blocks, int tag) {
        m.wait_ckpt_inflight();
        if (m.prefix_checkpoints_.size() != 1) return false;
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
                m.prefix_checkpoints_.empty(), "Full pool retained a stale snapshot");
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
