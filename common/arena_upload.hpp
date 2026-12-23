#pragma once

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <system_error>
#include <thread>

namespace cuda_engines {

inline bool read_at(int fd, void* dst, size_t bytes, uint64_t offset) {
    constexpr uint64_t max_offset = std::numeric_limits<off_t>::max();
    if (offset > max_offset || bytes > max_offset - offset) return false;
    auto* p = static_cast<uint8_t*>(dst);
    while (bytes) {
        auto n = ::pread(fd, p, std::min<size_t>(bytes, 1u << 28), static_cast<off_t>(offset));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        offset += n;
        bytes -= n;
    }
    return true;
}

struct Arena {
    void* dst;
    size_t bytes;
    uint64_t offset;
    bool to_device;
};

// File spans can be separated by omitted draft weights. Give each reader
// two pinned buffers so pread can overlap the previous H2D copy. Host/UVA
// spans are read straight into their destination without touching staging.
inline bool load_arenas(int fd, std::initializer_list<Arena> spans) {
    // Four readers × two buffers × 8 MiB keeps the pinned staging budget at 64 MiB.
    constexpr size_t chunk = 8u << 20;
    constexpr size_t workers = 4;
    size_t jobs = 0;
    for (const auto& span : spans) {
        if (!span.bytes) continue;
        constexpr uint64_t max_offset = std::numeric_limits<off_t>::max();
        if (!span.dst || span.offset > max_offset || span.bytes > max_offset - span.offset)
            return false;
        jobs += 1 + (span.bytes - 1) / chunk;
    }
    if (!jobs) return true;
    int device;
    uint8_t* stage = nullptr;
    const size_t count = std::min(jobs, workers);
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaMallocHost(&stage, count * 2 * chunk) != cudaSuccess) return false;

    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto worker = [&](size_t index) {
        cudaStream_t stream = nullptr;
        if (cudaSetDevice(device) != cudaSuccess ||
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            ok = false;
            return;
        }
        size_t buffer = 0;
        while (ok.load(std::memory_order_relaxed)) {
            size_t job = next.fetch_add(1, std::memory_order_relaxed);
            if (job >= jobs) break;
            for (const auto& span : spans) {
                if (!span.bytes) continue;
                const size_t parts = 1 + (span.bytes - 1) / chunk;
                if (job >= parts) {
                    job -= parts;
                    continue;
                }
                size_t off = job * chunk, len = std::min(chunk, span.bytes - off);
                auto* dst = static_cast<uint8_t*>(span.dst) + off;
                auto* src = span.to_device ? stage + (2 * index + buffer) * chunk : dst;
                if (!read_at(fd, src, len, span.offset + off)) {
                    ok = false;
                } else if (span.to_device) {
                    if (cudaStreamSynchronize(stream) != cudaSuccess ||
                        cudaMemcpyAsync(dst, src, len, cudaMemcpyHostToDevice, stream) != cudaSuccess)
                        ok = false;
                    buffer ^= 1;
                }
                break;
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        if (cudaStreamDestroy(stream) != cudaSuccess) ok = false;
    };
    {
        std::array<std::jthread, workers - 1> pool;
        try {
            for (size_t i = 1; i < count; ++i) pool[i-1] = std::jthread(worker, i);
        } catch (const std::system_error&) {
            // Finish with the caller and any workers already started.
        }
        worker(0);
    }
    return cudaFreeHost(stage) == cudaSuccess && ok.load();
}

}  // namespace cuda_engines
