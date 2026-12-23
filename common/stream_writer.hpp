#pragma once

#include <poll.h>
#include <sys/socket.h>

#include <cerrno>
#include <chrono>
#include <string>
#include <string_view>

namespace cuda_engines {

// Single producer. Send immediately on a writable socket and keep only the
// unsent suffix. A reader may fall behind by 256 KiB beyond the TCP buffer.
// On a failed push, cancel generation and close without a success trailer.
class StreamWriter {
    using Clock = std::chrono::steady_clock;
    using Deadline = Clock::time_point;

public:
    explicit StreamWriter(int fd) : fd_(fd) {}

    bool push(std::string_view bytes) {
        if (!pump(deadline_)) return false;
        if (pending_.empty() && !write_bytes(bytes, deadline_)) return false;
        if (bytes.size() > capacity - pending_.size()) return false;
        if (!bytes.empty()) pending_.append(bytes);
        return true;
    }

    // Only after releasing the model. A final parser event can itself exceed
    // the queue limit. Drain it directly from the caller's view, sharing one
    // timeout with any pending bytes and all subsequent trailer events.
    void begin_finish(std::chrono::milliseconds grace = std::chrono::seconds(5)) {
        if (deadline_ == Deadline{}) deadline_ = Clock::now() + grace;
    }

    // A standalone finish waits for the queue without changing push mode.
    bool finish(std::chrono::milliseconds grace = std::chrono::seconds(5)) {
        return pump(deadline_ == Deadline{} ? Clock::now() + grace : deadline_);
    }

private:
    static constexpr size_t capacity = 256 * 1024;
    int fd_;
    std::string pending_;
    Deadline deadline_{};

    bool pump(Deadline deadline) {
        if (pending_.empty()) return true;
        std::string_view tail = pending_;
        bool ok = write_bytes(tail, deadline);
        pending_.erase(0, pending_.size() - tail.size());
        return ok;
    }

    bool write_bytes(std::string_view& bytes, Deadline deadline) {
        using namespace std::chrono;
        while (!bytes.empty()) {
            if (deadline != Deadline{} && Clock::now() >= deadline) return false;
            ssize_t n = send(fd_, bytes.data(), bytes.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if (deadline == Deadline{}) return true;
                auto left = ceil<milliseconds>(deadline - Clock::now());
                if (left.count() <= 0) return false;
                pollfd p{fd_, POLLOUT, 0};
                int ready = poll(&p, 1, static_cast<int>(left.count()));
                if (ready < 0 && errno == EINTR) continue;
                if (ready <= 0 || !(p.revents & POLLOUT)) return false;
                continue;
            }
            if (n <= 0) return false;
            bytes.remove_prefix(static_cast<size_t>(n));
        }
        return true;
    }
};

}  // namespace cuda_engines
