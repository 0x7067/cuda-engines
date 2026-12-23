#pragma once

#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <condition_variable>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <utility>

namespace cuda_engines {

// A request may end with a write-side FIN. EOF and POLLRDHUP alone do
// not tell us whether the peer can receive a response. A graceful TCP
// close may only become distinguishable when a later send fails.
inline bool socket_client_closed(int fd) {
    pollfd client{fd, 0, 0};
    return ::poll(&client, 1, 0) > 0 && (client.revents & (POLLERR | POLLHUP | POLLNVAL));
}

// One accept loop owns this object. Handlers borrow their socket and
// must return before the server releases the model and request state.
class HttpClients {
    std::mutex mutex_;
    std::condition_variable drained_;
    std::unordered_set<int> active_;

    void finish(int fd) {
        std::lock_guard lock(mutex_);
        // Serialize close and shutdown so a reused fd can never be targeted.
        ::close(fd);
        active_.erase(fd);
        if (active_.empty()) drained_.notify_one();
    }

public:
    template<class Handler>
    void start(int fd, Handler handle) {
        try {
            {
                std::lock_guard lock(mutex_);
                active_.insert(fd);
            }
            std::thread([this, fd, handle = std::move(handle)] {
                handle(fd);
                finish(fd);
            }).detach();
        } catch (const std::system_error&) {
            finish(fd);
        } catch (const std::bad_alloc&) {
            // Thread allocation can fail after registration. Never leave a
            // descriptor in the drain set without a worker to remove it.
            finish(fd);
        }
    }

    ~HttpClients() {
        std::unique_lock lock(mutex_);
        for (int fd : active_) ::shutdown(fd, SHUT_RDWR);
        drained_.wait(lock, [&] { return active_.empty(); });
    }
};

}  // namespace cuda_engines
