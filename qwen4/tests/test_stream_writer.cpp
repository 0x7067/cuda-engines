#include "../../common/stream_writer.hpp"

#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <thread>

using cuda_engines::StreamWriter;
using namespace std::chrono_literals;

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "Stream test failed: %s\n", message);
        std::abort();
    }
}

struct Pair {
    int fd[2];
    Pair() {
        check(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0, "socketpair");
        int size = 4096;
        check(setsockopt(fd[0], SOL_SOCKET, SO_SNDBUF, &size, sizeof(size)) == 0, "small send buffer");
    }
    ~Pair() { close(fd[0]); close(fd[1]); }

    std::string drain() const {
        std::string result;
        char buf[4096];
        for (;;) {
            ssize_t n = read(fd[1], buf, sizeof(buf));
            if (n < 0 && errno == EINTR) continue;
            check(n >= 0, "read");
            if (!n) return result;
            result.append(buf, n);
        }
    }
};

static void check_delivery(bool error) {
    const std::string header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
    const std::string first = "data: {\"role\":\"assistant\"}\n\n";
    const std::string payload = "data: {\"content\":\"" + std::string(128 * 1024, 'a') + "\"}\n\n";
    const std::string second = "data: {\"content\":\"second\"}\n\n";
    const std::string done = "data: [DONE]\n\n";
    const std::string terminal = error ? "data: {\"error\":{\"message\":\"failed\"}}\n\n"
                                       : "data: {\"finish_reason\":\"stop\"}\n\n"
                                         "data: {\"usage\":{\"completion_tokens\":2}}\n\n" + done;
    Pair slow, fast;
    StreamWriter writer(slow.fd[0]), other(fast.fd[0]);
    check(writer.push(header), "header");
    // The same scheduler must deliver to the fast peer before the slow
    // peer reads a single byte. The callback's stream dies on return.
    std::thread scheduler([&] {
        std::ostringstream delta;
        delta << payload;
        check(writer.push(first) && writer.push(delta.view()), "partial delta");
        check(other.push("ok"), "unrelated callback");
        check(writer.push(second), "queued delta");
    });
    scheduler.join();
    check(other.push(done) && other.finish(), "fast completion");
    check(shutdown(fast.fd[0], SHUT_WR) == 0 && fast.drain() == "ok" + done, "fast stream");
    check(!writer.finish(10ms), "slow reader must time out");

    // Free some socket space so pushing the trailer retries a partial write.
    std::string received(payload.size(), '\0');
    ssize_t n = recv(slow.fd[1], received.data(), received.size(), MSG_DONTWAIT);
    check(n > ssize_t(header.size() + first.size()) && n < ssize_t(payload.size()), "partial send");
    received.resize(n);
    check(writer.push(terminal), "terminal event");
    std::thread reader([&] { received += slow.drain(); });
    check(writer.finish() && shutdown(slow.fd[0], SHUT_WR) == 0, "drain remaining bytes");
    reader.join();
    check(received == header + first + payload + second + terminal, "exact SSE bytes and order");
}

static void check_cancellation() {
    const std::string payload(128 * 1024, 'a');
    Pair blocked;
    StreamWriter limited(blocked.fd[0]);
    int accepted = 0;
    while (accepted < 4 && limited.push(payload)) ++accepted;
    check(accepted == 2, "256 KiB backlog must cancel the producer");

    Pair gone;
    StreamWriter writer(gone.fd[0]);
    check(writer.push(payload), "queue before disconnect");
    check(shutdown(gone.fd[1], SHUT_RDWR) == 0, "disconnect");
    check(!writer.push("more"), "disconnect with pending data must cancel the producer");

    Pair closed;
    StreamWriter early(closed.fd[0]);
    check(shutdown(closed.fd[1], SHUT_RDWR) == 0 && !early.push("header"), "disconnect before admission");
}

static void check_large_tail() {
    const std::string prefix(128 * 1024, 'p');
    const std::string payload = "data: {\"content\":\"" + std::string(1024 * 1024, 'x') + "\"}\n\n";
    const std::string done = "data: [DONE]\n\n";
    Pair peer;
    StreamWriter writer(peer.fd[0]);
    check(writer.push(prefix), "queue partial prefix before releasing the model");
    writer.begin_finish();
    std::string received;
    std::thread reader([&] { received = peer.drain(); });
    check(writer.push(payload) && writer.push(done) && writer.finish(), "large final event");
    check(shutdown(peer.fd[0], SHUT_WR) == 0, "end large response");
    reader.join();
    check(received == prefix + payload + done, "large final event delivered in order");

    Pair blocked;
    StreamWriter stalled(blocked.fd[0]);
    stalled.begin_finish(10ms);
    check(!stalled.push(payload), "stalled final event times out");

    Pair fast;
    StreamWriter expired(fast.fd[0]);
    expired.begin_finish(0ms);
    expired.begin_finish();
    check(!expired.push(done), "final events share one deadline");
}

int main() {
    alarm(10);
    check_delivery(false);
    check_delivery(true);
    check_cancellation();
    check_large_tail();
    puts("PASS [stream writer slow/fast peers, partial writes, ordered completion/error, timeout, disconnect, overflow]");
}
