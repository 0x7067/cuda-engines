#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

// One GPU worker owns NCX and every CUDA graph. The reader may only enqueue
// commands and cancel jobs. A parked job owns its exact state independently
// of the evictable conversation cache (including when two prompts coincide).
template<class Snapshot>
struct NemoJob {
    std::string line, rid;
    std::atomic<bool> cancelled{false};
    std::unique_ptr<Snapshot> saved;
    std::mt19937_64 rng;
    std::vector<int> prompt_ids;
    int last = -1, emitted = 0, prompt = 0, reused = 0, prefill_done = 0;
    bool prefill_paused = false, mtp_was_live = false, prefill_have_prev = false;
    double pp = 0, started = 0;
    unsigned long long accepted = 0, drafted = 0, hits = 0, lookups = 0;

    template<class... Args>
    void reply(const char* fmt, Args... args) const {
        if (!rid.empty()) {
            // The Strata multi-request protocol tags each frame after its verb.
            const char* space = std::strchr(fmt, ' ');
            std::printf("%.*s %s", int(space - fmt), fmt, rid.c_str());
            if constexpr (sizeof...(args)) std::printf(space, args...);
            else std::fputs(space, stdout);
            if (!std::strncmp(fmt, "ERR ", 4))
                std::printf("DONE %s 0 0 0 0 stopped 0 0 0 0 0\n", rid.c_str());
        } else {
            if constexpr (sizeof...(args)) std::printf(fmt, args...);
            else std::fputs(fmt, stdout);
        }
    }

    void token(int id) {
        last = id;
        reply("T %d\n", id);
    }
};

template<class Snapshot>
class NemoQueue {
    using Job = std::shared_ptr<NemoJob<Snapshot>>;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> waiting;
    std::weak_ptr<NemoJob<Snapshot>> running, latest;
    std::weak_ptr<NemoJob<Snapshot>> packed[3];
    bool closed = false;

public:
    // The GPU worker retains ownership. Keep STOP and QUIT effective after
    // the next take() changes the ordinary running job.
    void track(int slot, const Job& job) {
        std::lock_guard<std::mutex> lock(mu);
        packed[slot] = job;
    }

    // The untagged protocol cancels only the most recently submitted GEN.
    void submit(std::string line) {
        std::lock_guard<std::mutex> lock(mu);
        if (line == "STOP") {
            if (auto job = latest.lock()) job->cancelled = true;
        } else if (line.rfind("STOP ", 0) == 0) {
            const auto id = line.substr(5);
            if (auto job = running.lock(); job && job->rid == id) job->cancelled = true;
            for (auto& active : packed)
                if (auto job = active.lock(); job && job->rid == id) job->cancelled = true;
            for (auto& job : waiting) if (job->rid == id) job->cancelled = true;
        } else if (line.rfind("GEN ", 0) == 0 || line.rfind("EDIT ", 0) == 0 ||
                   line.rfind("TAP ", 0) == 0 || line.rfind("LOGITS ", 0) == 0) {
            auto job = std::make_shared<NemoJob<Snapshot>>();
            auto pos = line.find(" rid=");
            if (pos != std::string::npos)
                job->rid = line.substr(pos + 5, line.find(' ', pos + 5) - pos - 5);
            job->line = std::move(line);
            latest = job;
            waiting.push_back(std::move(job));
            cv.notify_one();
        }
    }

    void close(bool abort = false) {
        std::lock_guard<std::mutex> lock(mu);
        closed = true;
        if (abort) {
            if (auto job = running.lock()) job->cancelled = true;
            for (auto& active : packed)
                if (auto job = active.lock()) job->cancelled = true;
            waiting.clear();
        }
        cv.notify_one();
    }

    Job take() {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return closed || !waiting.empty(); });
        if (waiting.empty()) return {};
        auto job = std::move(waiting.front());
        waiting.pop_front();
        running = job;
        return job;
    }

    bool contended() {
        std::lock_guard<std::mutex> lock(mu);
        return !waiting.empty();
    }

    bool should_yield_decode(int context, int generated) {
        if (generated < 48) return false;
        std::lock_guard<std::mutex> lock(mu);
        if (waiting.empty()) return false;
        // Resuming a large prefill entails another full round of prompt
        // processing and two state transfers. Use the longer turn only
        // after that prompt has started, never for a new arrival.
        int paused = 0;
        for (const auto& next : waiting) {
            if (next->cancelled) continue;
            if (next->prefill_paused) paused = std::max(paused, next->prompt);
            else if (!next->emitted) { paused = 0; break; }
        }
        context = std::max(context, paused);
        return generated >= (context >= 131072 ? 384 : context >= 16384 ? 192 : 48);
    }

    void yield(Job job) {
        std::lock_guard<std::mutex> lock(mu);
        waiting.push_back(std::move(job));
    }
};
