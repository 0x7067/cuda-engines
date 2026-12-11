#pragma once

#include <poll.h>
#include <sys/socket.h>

#include <cerrno>
#include <chrono>
#include <string>
#include <string_view>

namespace qwen4 {

// Single producer. Send immediately on a writable socket and keep only the
// unsent suffix. A reader may fall behind by 256 KiB beyond the TCP buffer.
class StreamWriter {
public:
    explicit StreamWriter(int fd) : fd_(fd) {}

    bool push(std::string_view bytes) {
        if (!pump()) return false;
        if (pending_.empty() && !write_available(bytes)) return false;
        if (bytes.size() > capacity - pending_.size()) return false;
        pending_.append(bytes);
        return true;
    }

    // Caller must release model state before waiting for the peer.
    bool finish(std::chrono::milliseconds grace = std::chrono::seconds(5)) {
        using namespace std::chrono;
        auto deadline = steady_clock::now() + grace;
        while (!pending_.empty()) {
            auto left = ceil<milliseconds>(deadline - steady_clock::now());
            if (left.count() <= 0) return false;
            pollfd p{fd_, POLLOUT, 0};
            int ready = poll(&p, 1, static_cast<int>(left.count()));
            if (ready < 0 && errno == EINTR) continue;
            if (ready <= 0 || !(p.revents & POLLOUT) || !pump()) return false;
        }
        return true;
    }

private:
    static constexpr size_t capacity = 256 * 1024;
    int fd_;
    std::string pending_;

    bool pump() {
        if (pending_.empty()) return true;
        std::string_view tail = pending_;
        if (!write_available(tail)) return false;
        pending_.erase(0, pending_.size() - tail.size());
        return true;
    }

    bool write_available(std::string_view& bytes) {
        while (!bytes.empty()) {
            ssize_t n = send(fd_, bytes.data(), bytes.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return true;
            if (n <= 0) return false;
            bytes.remove_prefix(static_cast<size_t>(n));
        }
        return true;
    }
};

}  // namespace qwen4
