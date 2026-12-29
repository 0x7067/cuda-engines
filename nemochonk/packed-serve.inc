#include "packed-logits.inc"

// Opt-in short-context scheduler for the GSQ text server. Prefill is serial.
// Between decode rounds we can fill a vacant slot without touching another
// request's recurrence, attention, draft buffers or sampling state.
struct PackedServe {
    using Job = std::shared_ptr<NemoJob<NcxParkedConv>>;
    using Queue = NemoQueue<NcxParkedConv>;
    Engine& e;
    Queue& q;
    std::vector<float>& row;
    PackedRows rows;
    PackedLogits audit;
    int active = 0, width = 0;
    int rounds[4]{};
    bool prof_step = false;
    cudaEvent_t pev[5]{};
    cudaEvent_t ev_commit_fork = nullptr, ev_commit_done = nullptr;
    bool commit_pending = false;
    void wait_commit() {
        if (commit_pending) {
            CK(cudaStreamWaitEvent(e.st, ev_commit_done, 0));
            commit_pending = false;
        }
    }
    struct ProfAcc {
        int steps = 0, rows = 0, committed = 0;
        uint64_t hits = 0, misses = 0;
        double wall = 0, draft = 0, fwd_wall = 0, fwd_gpu = 0, logits_gpu = 0, argmax_gpu = 0, argmax_wall = 0, pick_wall = 0, post_wall = 0;
    } pacc[4];
    void prof_dump() {
        if (e.prof) {
            int tot = pacc[1].steps + pacc[2].steps + pacc[3].steps;
            if (tot > 0) e.pprint(tot);
        }
        if (!prof_step) return;
        for (int a = 1; a <= 3; ++a) {
            auto& p = pacc[a];
            if (!p.steps) continue;
            const double inv = 1.0 / p.steps;
            std::fprintf(stderr,
                "[pprof] active=%d steps=%d rows/s=%.2f comm/s=%.2f hits/s=%.1f miss/s=%.2f | "
                "wall=%.3fms (draft=%.3f fwd_w=%.3f fwd_g=%.3f logits=%.3f amax_g=%.3f amax_w=%.3f pick=%.3f post=%.3f) => %.1f tok/s\n",
                a, p.steps, p.rows * inv, p.committed * inv, p.hits * inv, p.misses * inv,
                p.wall * inv, p.draft * inv, p.fwd_wall * inv, p.fwd_gpu * inv,
                p.logits_gpu * inv, p.argmax_gpu * inv, p.argmax_wall * inv, p.pick_wall * inv, p.post_wall * inv,
                p.wall > 0 ? 1000.0 * p.committed / p.wall : 0.0);
            p = {};
        }
    }
    struct Slot {
        Job job;
        DraftSlot draft;
        std::unique_ptr<Spec2> policy;
        int limit, width, top_k;
        float temp, top_p, min_p;
        strata::core::SlotHold hold;
        int remaining() const { return int(strata::core::slot_cap(limit, hold)) - job->emitted; }
        void emit(int y) {
            job->token(y);
            strata::core::slot_hold_emitted(hold, y);
            ++job->emitted;
        }
    } slots[3];

    PackedServe(Engine& eng, Queue& queue, std::vector<float>& scratch, bool enabled)
        : e(eng), q(queue), row(scratch) {
        const char* setting = std::getenv("NCX_PACKED");
        if (!setting || !enabled || e.arch.sm != 86 || e.kv_type != NcKvType::BF16 ||
            !g_serve_spec || !e.mtp.loaded || e.Tmax < HIST_SLOTS || e.peer || !e.cold) return;
        width = std::clamp(std::atoi(setting), 0, 6);
        if (!width) return;
        e.acfg.graph_max_t = std::max(e.acfg.graph_max_t, HIST_SLOTS);
        audit.enabled = std::getenv("NCX_CHECK_LOGITS") != nullptr;
        prof_step = std::getenv("NCX_PACKED_PROF") != nullptr;
        if (prof_step) for (auto& ev : pev) CK(cudaEventCreate(&ev));
        CK(cudaEventCreateWithFlags(&ev_commit_fork, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_commit_done, cudaEventDisableTiming));
        rows.init(e);
        for (auto& s : slots) s.draft.init(e);
        std::fprintf(stderr, "[ncx] packed verification enabled: slots=3 width=%d ctx=%d\n", width, DSA_TOPK);
    }
    void release() {
        if (!width) return;
        wait_commit();
        if (ev_commit_fork) CK(cudaEventDestroy(ev_commit_fork));
        if (ev_commit_done) CK(cudaEventDestroy(ev_commit_done));
        ev_commit_fork = ev_commit_done = nullptr;
        if (audit.enabled)
            std::fprintf(stderr, "[ncx] LOGITS EXACT rows=%d,%d,%d vocab=%d\n",
                         audit.compared[0], audit.compared[1], audit.compared[2], VOCAB);
        if (prof_step) {
            prof_dump();
            for (auto& ev : pev) if (ev) CK(cudaEventDestroy(ev));
        } else if (e.prof) {
            prof_dump();
        }
        rows.release(e);
        for (auto& s : slots) s.draft.release(e);
    }
    void finish(int i) {
        auto& s = slots[i];
        auto& j = *s.job;
        const char* reason = j.cancelled ? "stopped" : j.last == 2 ? "stop" :
            strata::core::slot_hold_reached(s.hold, j.emitted, s.limit) ? "hold" : "length";
        j.reply("DONE %d %d %.2f %.2f %s %llu %llu 0 %llu %llu 0 0\n",
                j.emitted, j.prompt, j.pp, (now_s()-j.started)*1000, reason,
                j.accepted, j.drafted, j.hits, j.lookups);
        q.track(i, {});
        s.job.reset();
        s.policy.reset();
        if (!--active) {
            std::fprintf(stderr, "[ncx] packed rounds solo=%d pair=%d triple=%d\n", rounds[1], rounds[2], rounds[3]);
            prof_dump();
            for (auto& r : rounds) r = 0;
        }
    }
    int pick(Slot& s, int r, int greedy) {
        if (audit.enabled) audit.check(e, s.job->rid, s.job->emitted, r);
        // The packed argmax just computed every row maximum. The prefill
        // draw, before any token is emitted, has no such cached result.
        return s.temp <= 0 ? greedy :
            ncx_sample_gpu_ptr(e, e.d_logits + size_t(r) * VOCAB, row, s.temp,
                               s.top_p, s.min_p, s.top_k, s.job->rng,
                               s.job->emitted ? e.d_amax_val + r : nullptr);
    }
    void add(Job job, const std::vector<int>& ids, int limit, int requested,
             float temp, float top_p, float min_p, int top_k, int hold_n, int hold_id) {
        wait_commit();
        int i = 0;
        while (slots[i].job) ++i;
        auto& s = slots[i];
        q.track(i, job);
        s.job = job;
        ++active;
        s.limit = limit;
        s.hold = strata::core::slot_hold_from(hold_n, hold_id, true);
        s.width = requested;
        s.temp = std::isfinite(temp) && temp > 0 ? temp : 0;
        s.top_p = top_p;
        s.min_p = min_p;
        s.top_k = top_k;
        const auto h = e.tier.hits, m = e.tier.misses;
        const double start = now_s();
        const bool spec = requested > 1;
        if (spec) s.draft.swap(e);
        spec2_prefill(e, ids, spec);
        rows.save(e, i);
        const int y = pick(s, 0, s.temp > 0 ? 0 : e.argmax_row0());
        if (spec) {
            e.mtp_note_tokens(&y, 1);
            s.policy = std::make_unique<Spec2>(e);
            s.policy->begin(ids, y);
            s.draft.swap(e);
        }
        job->hits = e.tier.hits - h;
        job->lookups = job->hits + (e.tier.misses - m);
        job->started = now_s();
        job->pp = 1000 * (job->started - start);
        if (!job->cancelled) s.emit(y);
        if (job->cancelled || y == 2 || !s.remaining()) finish(i);
        std::fflush(stdout);
    }

    void step() {
        const double t0 = prof_step ? now_s() : 0.0;
        const int a0 = active;
        int input[HIST_SLOTS], greedy[HIST_SLOTS];
        std::vector<int> chains[3];
        int cap_slot[3]{}, max_d_slot[3]{};
        bool mtp_ran[3]{};
        int n_active = 0;
        for (int i = 0; i < 3; ++i) {
            auto& s = slots[i];
            rows.win[i] = {};
            if (!s.job) continue;
            if (s.job->cancelled) { finish(i); continue; }
            ++n_active;
        }
        if (!n_active) { std::fflush(stdout); return; }

        // 1. Smart row budgeting: stay in the NT=1 (<= 8 rows) Tensor Core sweet spot for width<=3
        //    (explicit width>=4 uses up to HIST_SLOTS=12). Prioritize lagging slots (most remaining
        //    tokens) so all 3 sessions finish together, and let solo/pair tails use full DMTP-5 depth!
        static const bool suffix_on = !std::getenv("NCX_PACKED_SUFFIX") || std::atoi(std::getenv("NCX_PACKED_SUFFIX")) != 0;
        int active_ids[3], na = 0, max_req_w = 1;
        for (int i = 0; i < 3; ++i) if (slots[i].job) {
            active_ids[na++] = i;
            max_req_w = std::max(max_req_w, slots[i].width);
        }
        // Sort active_ids by remaining() descending so lagging slots receive extra draft rows first.
        for (int a = 0; a < na; ++a)
            for (int b = a + 1; b < na; ++b)
                if (slots[active_ids[b]].remaining() > slots[active_ids[a]].remaining())
                    std::swap(active_ids[a], active_ids[b]);
        const int row_cap = (max_req_w >= 4) ? HIST_SLOTS : std::min(8, HIST_SLOTS);
        int rem_budget = row_cap - n_active;
        for (int k = 0; k < na; ++k) {
            const int i = active_ids[k];
            auto& s = slots[i];
            const int eff_w = (s.width <= 1) ? 1 : ((na == 1) ? 6 : (na == 2 ? std::max(s.width, 4) : s.width));
            const int fair = (rem_budget + (na - k) - 1) / (na - k);
            const int want = std::min(eff_w - 1, s.remaining() - 1);
            const int give = std::max(0, std::min(want, fair));
            cap_slot[i] = 1 + give;
            rem_budget -= give;
        }
        // Distribute any leftover budget within row_cap to lagging speculative slots.
        for (int k = 0; k < na && rem_budget > 0; ++k) {
            const int i = active_ids[k];
            auto& s = slots[i];
            if (s.width <= 1) continue;
            const int eff_w = (na == 1) ? 6 : (na == 2 ? std::max(s.width, 4) : s.width);
            const int room = std::min(eff_w, s.remaining()) - cap_slot[i];
            if (room > 0) {
                const int add = std::min(room, rem_budget);
                cap_slot[i] += add;
                rem_budget -= add;
            }
        }

        int mtp_slots[3], n_mtp = 0;
        for (int k = 0; k < na; ++k) {
            const int i = active_ids[k];
            auto& s = slots[i];
            if (cap_slot[i] <= 1 || !s.policy) continue;
            // Try high-confidence lossless SuffixDrafter first (0.00 ms GPU draft cost, strictly within row_cap).
            if (suffix_on && s.temp <= 0.f) {
                int match_len = 0;
                const int end = s.policy->look.find(s.policy->H, match_len);
                const int avail = (end >= 0) ? ((int)s.policy->H.size() - 1 - end) : 0;
                if (end >= 0 && match_len >= 6 && avail >= 1) {
                    const int extra = std::min({rem_budget, 5 - (cap_slot[i] - 1), s.remaining() - cap_slot[i]});
                    if (extra > 0) { cap_slot[i] += extra; rem_budget -= extra; }
                    const int take = std::min(cap_slot[i] - 1, avail);
                    chains[i].assign(s.policy->H.begin() + end + 1, s.policy->H.begin() + end + 1 + take);
                    continue;
                }
            }
            // Queue for batched N-row DMTP5 forward (0 swap_draft_context!).
            s.draft.flush_ctx(e, i);
            mtp_slots[n_mtp++] = i;
            max_d_slot[i] = cap_slot[i] - 1;
        }

        // 2. Batched N=1..3 DMTP5 drafting (1 forward + 1 shared 32K proxy scan + 1 sync per depth).
        if (n_mtp > 0) {
            int cur_slots[3], cur_n = n_mtp;
            int cur_toks[3];
            for (int k = 0; k < cur_n; ++k) {
                const int i = mtp_slots[k];
                cur_slots[k] = i;
                cur_toks[k] = slots[i].job->last;
                CK(cudaMemcpyAsync(e.mtp.out + (size_t)k * H, slots[i].draft.prev, (size_t)H * sizeof(bf16),
                                   cudaMemcpyDeviceToDevice, e.st));
            }
            int max_depth = 0;
            for (int k = 0; k < cur_n; ++k) max_depth = std::max(max_depth, max_d_slot[cur_slots[k]]);
            max_depth = std::min(max_depth, 5);
            for (int d = 0; d < max_depth && cur_n > 0; ++d) {
                ncx::MtpRingBatch rb{};
                ncx::MtpProxyBatch pb{};
                for (int k = 0; k < cur_n; ++k) {
                    const int i = cur_slots[k];
                    auto& dr = slots[i].draft;
                    const int cpos = (d == 0) ? dr.pos : (dr.pos + d - 1);
                    dr.lo = std::max(dr.lo, cpos + 1 - e.mtp.W_mtp);
                    dr.written = std::max(dr.written, cpos + 1);
                    rb.kc[k] = dr.kc; rb.vc[k] = dr.vc;
                    rb.ks[k] = dr.ks; rb.vs[k] = dr.vs;
                    rb.pos[k] = cpos; rb.pos_lo[k] = dr.lo;
                    pb.ctx_vocab[k] = dr.ctx->vocab;
                    pb.ctx_codes[k] = dr.ctx->codes;
                    pb.ctx_scales[k] = dr.ctx->scales;
                    if (d == 0) {
                        dr.pos = cpos + 1;
                        mtp_ran[i] = true;
                    }
                }
                const bf16* h_in = (d & 1) ? e.mtp.out_b : e.mtp.out;
                bf16* h_out = (d & 1) ? e.mtp.out : e.mtp.out_b;
                ncx::MtpProxyResult res[3];
                e.mtp_draft_batch(cur_n, cur_toks, h_in, rb, pb, h_out, res);

                static const float d0_cut = std::getenv("NCX_PACKED_D0CUT") ? (float)std::atof(std::getenv("NCX_PACKED_D0CUT")) : 0.0f;
                static const float d1_cut_env = std::getenv("NCX_PACKED_DCUT") ? (float)std::atof(std::getenv("NCX_PACKED_DCUT")) : -1.0f;
                int next_slots[3], next_toks[3], next_n = 0;
                for (int k = 0; k < cur_n; ++k) {
                    const int i = cur_slots[k];
                    if (d == 0 && na == 3 && slots[i].temp <= 0.f && d0_cut > 0.f && res[k].prob < d0_cut) continue;
                    chains[i].push_back(res[k].tok);
                    const float greedy_cut = (d1_cut_env >= 0.f && na == 3) ? d1_cut_env : e.mtp.dcut;
                    const float pcut = (slots[i].temp > 0.f) ? 0.55f : greedy_cut;
                    if (d + 1 < max_d_slot[i] && res[k].tok != 2 && res[k].prob >= pcut) {
                        if (next_n != k) {
                            CK(cudaMemcpyAsync(h_out + (size_t)next_n * H, h_out + (size_t)k * H,
                                               (size_t)H * sizeof(bf16), cudaMemcpyDeviceToDevice, e.st));
                        }
                        next_slots[next_n] = i;
                        next_toks[next_n] = res[k].tok;
                        ++next_n;
                    }
                }
                cur_n = next_n;
                for (int k = 0; k < cur_n; ++k) { cur_slots[k] = next_slots[k]; cur_toks[k] = next_toks[k]; }
            }
            // Free suffix tail extension on greedy MTP chains
            if (suffix_on) {
                for (int k = 0; k < n_mtp; ++k) {
                    const int i = mtp_slots[k];
                    auto& s = slots[i];
                    if (s.temp > 0.f || chains[i].empty() || chains[i].back() == 2) continue;
                    const int room = cap_slot[i] - 1 - (int)chains[i].size();
                    if (room <= 0) continue;
                    int ext[HIST_SLOTS], ext_L = 0;
                    const int ext_n = s.policy->look.propose_after(s.policy->H, chains[i].data(), (int)chains[i].size(), room, ext, ext_L);
                    if (ext_n > 0 && ext_L >= 5) {
                        for (int j = 0; j < ext_n; ++j) chains[i].push_back(ext[j]);
                    }
                }
            }
        }

        int n = 0;
        for (int i = 0; i < 3; ++i) {
            auto& s = slots[i];
            auto& w = rows.win[i];
            if (!s.job) continue;
            w = {n, 1, s.job->prompt + s.job->emitted - 1};
            input[n++] = s.job->last;
            for (int t : chains[i]) {
                if (n >= HIST_SLOTS) break;
                input[n++] = t;
                ++w.count;
                ++s.job->drafted;
            }
        }
        if (!n) { std::fflush(stdout); return; }
        const double t1 = prof_step ? now_s() : 0.0;
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;
        // No more than 3+3+2 rows. All position-dependent operations use
        // win[].pos. Engine::pos only controls the ordinary KV high-water mark.
        e.pos = 0;
        ++rounds[active];
        rows.touch(e);
        rows.upload_dsa(e);
        e.packed = &rows;
        e.record_hist = true;
        ncx::set_iq_dedup(true);
        wait_commit();
        if (prof_step) CK(cudaEventRecord(pev[0], e.st));
        e.forward(input, n);
        if (prof_step) CK(cudaEventRecord(pev[1], e.st));
        const double t2 = prof_step ? now_s() : 0.0;
        ncx::set_iq_dedup(false);
        e.record_hist = false;
        e.packed = nullptr;
        e.logits(0, n);
        if (prof_step) CK(cudaEventRecord(pev[2], e.st));
        e.argmax_rows(n, greedy);
        if (prof_step) CK(cudaEventRecord(pev[3], e.st));
        const double t3 = prof_step ? now_s() : 0.0;
        int step_comm = 0;
        double t_pick = 0.0, t_post = 0.0;
        int c_slots[3], c_starts[3], c_counts[3], c_n = 0;
        int emitted_all[3][HIST_SLOTS], used_all[3]{};
        for (int i = 0; i < 3; ++i) {
            auto& s = slots[i];
            if (!s.job) continue;
            const auto w = rows.win[i];
            int used = 0;
            const double tp0 = prof_step ? now_s() : 0.0;
            while (used < w.count && !s.job->cancelled) {
                const int r = w.start + used;
                const int y = pick(s, r, greedy[r]);
                emitted_all[i][used++] = y;
                s.emit(y);
                // Stop sampling on the first mismatch, before any rejected
                // row can consume this client's next random draw.
                if (y == 2 || used == w.count || y != input[r+1]) break;
                ++s.job->accepted;
            }
            const double tp1 = prof_step ? now_s() : 0.0;
            step_comm += used;
            t_pick += tp1 - tp0;
            if (s.job->cancelled || s.job->last == 2 || !s.remaining()) {
                finish(i);
                continue;
            }
            used_all[i] = used;
            if (!rows.direct()) {
                c_slots[c_n] = i;
                c_starts[c_n] = w.start;
                c_counts[c_n] = used;
                ++c_n;
            }
        }
        const double tpost0 = prof_step ? now_s() : 0.0;
        if (c_n) {
            if (e.st3) {
                CK(cudaEventRecord(ev_commit_fork, e.st));
                CK(cudaStreamWaitEvent(e.st3, ev_commit_fork, 0));
                rows.gdp.commit_batch(e, c_slots, c_starts, c_counts, c_n, e.st3);
                CK(cudaEventRecord(ev_commit_done, e.st3));
                commit_pending = true;
            } else {
                rows.gdp.commit_batch(e, c_slots, c_starts, c_counts, c_n);
            }
        }
        // Batched MTP K/V ring catch-up + SuffixDrafter history sync (0 swap_draft_context!).
        int kv_toks[HIST_SLOTS], kv_n = 0;
        ncx::MtpRingBatch kv_rb{};
        for (int i = 0; i < 3; ++i) {
            auto& s = slots[i];
            const int used = used_all[i];
            if (!used || !s.job || !s.policy) continue;
            const auto w = rows.win[i];
            for (int k = 0; k < used; ++k) {
                s.policy->H.push_back(emitted_all[i][k]);
                s.policy->look.note_committed(s.policy->H, emitted_all[i][k]);
            }
            if (s.policy->H.size() >= 2)
                s.policy->look.sync_gen(s.policy->H, s.policy->H.size() - 2);
            s.draft.note_tokens(emitted_all[i], used);
            auto hidden = e.d_final_h + (size_t)w.start * H;
            // Append any cells not yet written to this slot's INT8 KV ring:
            // - if MTP ran Pass 1: (input[w.start], prev) is already at pos-1 -> append emitted[0..used-2] with hidden[0..used-2]
            // - if MTP was skipped (SuffixDrafter / hold): append (input[w.start], prev) + emitted[0..used-2] with hidden[0..used-2]
            if (!mtp_ran[i] && kv_n < HIST_SLOTS) {
                CK(cudaMemcpyAsync(e.mtp.u1 + (size_t)kv_n * H, s.draft.prev, (size_t)H * sizeof(bf16),
                                   cudaMemcpyDeviceToDevice, e.st));
                kv_toks[kv_n] = input[w.start];
                const int cpos = s.draft.pos++;
                s.draft.lo = std::max(s.draft.lo, s.draft.pos - e.mtp.W_mtp);
                s.draft.written = std::max(s.draft.written, s.draft.pos);
                kv_rb.kc[kv_n] = s.draft.kc; kv_rb.vc[kv_n] = s.draft.vc;
                kv_rb.ks[kv_n] = s.draft.ks; kv_rb.vs[kv_n] = s.draft.vs;
                kv_rb.pos[kv_n] = cpos; kv_rb.pos_lo[kv_n] = s.draft.lo;
                ++kv_n;
            }
            for (int k = 0; k < used - 1 && kv_n < HIST_SLOTS; ++k) {
                CK(cudaMemcpyAsync(e.mtp.u1 + (size_t)kv_n * H, hidden + (size_t)k * H, (size_t)H * sizeof(bf16),
                                   cudaMemcpyDeviceToDevice, e.st));
                kv_toks[kv_n] = emitted_all[i][k];
                const int cpos = s.draft.pos++;
                s.draft.lo = std::max(s.draft.lo, s.draft.pos - e.mtp.W_mtp);
                s.draft.written = std::max(s.draft.written, s.draft.pos);
                kv_rb.kc[kv_n] = s.draft.kc; kv_rb.vc[kv_n] = s.draft.vc;
                kv_rb.ks[kv_n] = s.draft.ks; kv_rb.vs[kv_n] = s.draft.vs;
                kv_rb.pos[kv_n] = cpos; kv_rb.pos_lo[kv_n] = s.draft.lo;
                ++kv_n;
            }
            CK(cudaMemcpyAsync(s.draft.prev, hidden + (size_t)(used - 1) * H, (size_t)H * sizeof(bf16),
                               cudaMemcpyDeviceToDevice, e.st));
        }
        if (kv_n > 0) e.mtp_kv_only_batch(kv_n, kv_toks, e.mtp.u1, kv_rb);
        if (prof_step) t_post = now_s() - tpost0;
        if (prof_step || e.prof) {
            auto& p = pacc[a0];
            ++p.steps;
            p.rows += n;
            p.committed += step_comm;
            if (prof_step) {
                const double t4 = now_s();
                float fg = 0, lg = 0, ag = 0;
                CK(cudaEventSynchronize(pev[3]));
                CK(cudaEventElapsedTime(&fg, pev[0], pev[1]));
                CK(cudaEventElapsedTime(&lg, pev[1], pev[2]));
                CK(cudaEventElapsedTime(&ag, pev[2], pev[3]));
                p.hits += e.tier.hits - h0;
                p.misses += e.tier.misses - m0;
                p.wall += (t4 - t0) * 1000.0;
                p.draft += (t1 - t0) * 1000.0;
                p.fwd_wall += (t2 - t1) * 1000.0;
                p.fwd_gpu += fg;
                p.logits_gpu += lg;
                p.argmax_gpu += ag;
                p.argmax_wall += (t3 - t2) * 1000.0;
                p.pick_wall += t_pick * 1000.0;
                p.post_wall += t_post * 1000.0;
            }
        }
        std::fflush(stdout);
    }
};
