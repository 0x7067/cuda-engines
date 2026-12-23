#include "arena_upload.hpp"

#include <sys/mman.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "arena upload failed: %s\n", what);
        std::exit(1);
    }
}
} // namespace

int main() {
    using cuda_engines::load_arenas;
    // More chunks than both sets of staging buffers combined. Offset the
    // file and every span, and leave a gap like a disabled draft suffix.
    constexpr size_t chunk = 8u << 20;
    constexpr size_t first = 19, size = 9 * chunk + 37, gap = 789;
    constexpr size_t second = first + size + gap, other = chunk + 13;
    constexpr size_t tail = second + other, n = 221;
    std::vector<uint8_t> source(tail+n), host(other), result(size+n+2, 0x55);
    uint32_t state = 31;
    for (auto& v : source) {
        state = state * 1664525u + 1013904223u;
        v = state >> 24;
    }
    const int fd = memfd_create("synthetic-arenas", MFD_CLOEXEC);
    check(fd >= 0 && write(fd, source.data(), source.size()) == ssize_t(source.size()), "fixture");
    uint8_t* gpu = nullptr;
    check(cudaMalloc(&gpu, result.size()) == cudaSuccess, "device allocation");
    check(cudaMemset(gpu, 0x55, result.size()) == cudaSuccess, "guards");
    check(cudaDeviceSynchronize() == cudaSuccess, "guard initialization");
    check(load_arenas(fd, {{nullptr, 0, 0, true}}), "empty upload");
    check(!load_arenas(fd, {{nullptr, 1, 0, true}}), "missing destination");
    check(!load_arenas(fd, {{gpu, 2, UINT64_MAX-1, true}}), "offset overflow");
    check(!load_arenas(fd, {{gpu+1, size, first, true}, {host.data(), n, tail+1, false}}),
          "short read with other transfers outstanding");
    check(load_arenas(fd, {{gpu+1, size, first, true},
                           {host.data(), other, second, false},
                           {gpu+1+size, n, tail, true}}), "retry");
    check(cudaMemcpy(result.data(), gpu, result.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
          "read back");
    check(!std::memcmp(result.data()+1, source.data()+first, size), "device bytes");
    check(!std::memcmp(host.data(), source.data()+second, other), "host bytes");
    check(!std::memcmp(result.data()+1+size, source.data()+tail, n), "tail");
    check(result.front() == 0x55 && result.back() == 0x55, "guard bytes");
    check(lseek(fd, 0, SEEK_CUR) == off_t(source.size()), "changed file position");
    check(cudaFree(gpu) == cudaSuccess && close(fd) == 0, "teardown");
    std::puts("Multi-buffer upload with gapped arenas, partial tails and short-read retry EXACT");
}
