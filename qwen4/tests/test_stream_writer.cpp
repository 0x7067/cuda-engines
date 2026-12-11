#include "stream_writer.hpp"

#include <unistd.h>
#include <cassert>
#include <cstdio>
#include <thread>

using namespace std::chrono_literals;

struct Pair {
    int fd[2];
    Pair() {
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        int size = 4096;
        assert(setsockopt(fd[0], SOL_SOCKET, SO_SNDBUF, &size, sizeof(size)) == 0);
    }
    ~Pair() { close(fd[0]); close(fd[1]); }
};

int main() {
    alarm(5);
    Pair slow;
    qwen4::StreamWriter writer(slow.fd[0]);
    std::string payload(128 * 1024, 'a');
    assert(writer.push(payload));
    assert(writer.push("second"));
    assert(!writer.finish(10ms));
    // The peer is still stalled. A different request can proceed.
    Pair fast;
    qwen4::StreamWriter other(fast.fd[0]);
    assert(other.push("ok") && other.finish());
    char reply[2];
    assert(read(fast.fd[1], reply, 2) == 2 && std::string_view(reply, 2) == "ok");
    std::string received;
    std::thread reader([&] {
        char buf[1024];
        while (received.size() < payload.size() + 6) {
            ssize_t n = read(slow.fd[1], buf, sizeof(buf));
            assert(n > 0);
            received.append(buf, n);
        }
    });
    assert(writer.finish());
    reader.join();
    assert(received == payload + "second");
    assert(shutdown(slow.fd[1], SHUT_RDWR) == 0);
    assert(!writer.push("disconnected"));

    Pair blocked;
    qwen4::StreamWriter limited(blocked.fd[0]);
    assert(limited.push(payload));
    assert(limited.push(payload));
    assert(!limited.push(payload));
    puts("PASS [stream writer partial writes, timeout, FIFO, disconnect, overflow]");
}
