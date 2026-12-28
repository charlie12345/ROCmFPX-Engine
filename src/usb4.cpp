#include "rocmfpx/usb4.hpp"

#include <arpa/inet.h>
#include <dirent.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>

namespace rocmfpx {

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kFrameMagic   = 0x58463455u; // "U4FX"
constexpr uint32_t kHelloMagic   = 0x58504652u; // "RFPX"
constexpr uint32_t kByeMagic     = 0x45594255u; // "UBYE"
constexpr uint32_t kCtrlMagic    = 0x43504652u; // "RFPC"
constexpr uint32_t kCtrlVersion  = 1u;

struct FrameHdr {
    uint32_t magic;
    uint32_t seq32;
    uint32_t len;
    uint32_t crc;
};
static_assert(sizeof(FrameHdr) == 16, "FrameHdr");

struct HelloMsg {
    uint32_t magic;
    uint32_t rank;
    uint32_t index;
    uint32_t count;
    uint64_t nonce;
    uint64_t pad;
};
static_assert(sizeof(HelloMsg) == 32, "HelloMsg");

struct CtrlHandshake {
    uint32_t magic;
    uint32_t version;
    int32_t  rank;
    int32_t  world_size;
    uint64_t nonce;
    uint64_t free_vram;
    uint64_t total_vram;
    int32_t  data_port_base;
    int32_t  n_tcp_streams;
};

int env_int_or(const char * name, int def) {
    const char * v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : def;
}

uint32_t g_crc_table[256];
const bool g_crc_init = []() {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
        }
        g_crc_table[i] = c;
    }
    return true;
}();

bool set_nonblock(int fd, bool nb) {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    if (nb) flags |= O_NONBLOCK;
    else    flags &= ~O_NONBLOCK;
    return ::fcntl(fd, F_SETFL, flags) == 0;
}

void tune_tcp_socket(int fd, bool is_data) {
    int one = 1;
    (void) ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
    (void) ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    if (is_data) {
        int buf = 4 * 1024 * 1024;
        (void) ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
        (void) ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
    }
}

bool parse_host_port(const std::string & spec, std::string & host, int & port, int def_port) {
    host = "127.0.0.1";
    port = def_port;
    if (spec.empty()) return false;
    std::string s = spec;
    if (s.rfind("tcp://", 0) == 0) s = s.substr(6);
    auto colon = s.rfind(':');
    if (colon != std::string::npos) {
        host = s.substr(0, colon);
        port = std::atoi(s.substr(colon + 1).c_str());
    } else {
        host = s;
    }
    if (host.empty()) host = "0.0.0.0";
    return port > 0 && port <= 65535;
}

int create_listen_socket(const std::string & bind_host, int port, std::string & err) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        err = std::string("socket(): ") + std::strerror(errno);
        return -1;
    }
    int one = 1;
    (void) ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t) port);
    if (bind_host.empty() || bind_host == "0.0.0.0" || bind_host == "*") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
        addrinfo hints{}, *res = nullptr;
        hints.ai_family   = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (::getaddrinfo(bind_host.c_str(), nullptr, &hints, &res) == 0 && res) {
            addr.sin_addr = ((sockaddr_in *) res->ai_addr)->sin_addr;
            ::freeaddrinfo(res);
        } else {
            err = "cannot resolve bind host: " + bind_host;
            ::close(fd);
            return -1;
        }
    }
    if (::bind(fd, (sockaddr *) &addr, sizeof(addr)) != 0) {
        err = "bind(" + bind_host + ":" + std::to_string(port) + "): " + std::strerror(errno);
        ::close(fd);
        return -1;
    }
    if (::listen(fd, 8) != 0) {
        err = std::string("listen(): ") + std::strerror(errno);
        ::close(fd);
        return -1;
    }
    return fd;
}

int accept_with_timeout(int listen_fd, int timeout_ms, std::string & peer_ip, std::string & err) {
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (rem <= 0) {
            err = "timed out waiting for peer connection";
            return -1;
        }
        pollfd pfd{ listen_fd, POLLIN, 0 };
        int pr = ::poll(&pfd, 1, (int) std::min<int64_t>(rem, 250));
        if (pr < 0) {
            if (errno == EINTR) continue;
            err = std::string("poll(accept): ") + std::strerror(errno);
            return -1;
        }
        if (pr == 0) continue;
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(listen_fd, (sockaddr *) &cli, &clen);
        if (cfd >= 0) {
            char ipbuf[INET_ADDRSTRLEN] = {};
            if (::inet_ntop(AF_INET, &cli.sin_addr, ipbuf, sizeof(ipbuf))) peer_ip = ipbuf;
            return cfd;
        }
        if (errno != EINTR && errno != EAGAIN) {
            err = std::string("accept(): ") + std::strerror(errno);
            return -1;
        }
    }
}

int connect_with_timeout(const std::string & host, int port, int timeout_ms, std::string & err) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t) port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        addrinfo hints{}, *res = nullptr;
        hints.ai_family   = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (::getaddrinfo(host.c_str(), nullptr, &hints, &res) == 0 && res) {
            addr.sin_addr = ((sockaddr_in *) res->ai_addr)->sin_addr;
            ::freeaddrinfo(res);
        } else {
            err = "cannot resolve host: " + host;
            return -1;
        }
    }
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            err = std::string("socket(): ") + std::strerror(errno);
            return -1;
        }
        if (::connect(fd, (sockaddr *) &addr, sizeof(addr)) == 0) {
            return fd;
        }
        const int e = errno;
        ::close(fd);
        if (Clock::now() >= deadline) {
            err = "connect(" + host + ":" + std::to_string(port) + "): " + std::strerror(e);
            return -1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

bool nb_write_all(int fd, const uint8_t * buf, size_t n, int timeout_ms, std::string & err) {
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, buf + done, n - done);
        if (w > 0) { done += (size_t) w; continue; }
        if (w < 0 && (errno == EINTR)) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (rem <= 0) { err = "USB4 write timeout"; return false; }
            pollfd pfd{ fd, POLLOUT, 0 };
            (void) ::poll(&pfd, 1, (int) std::min<int64_t>(rem, 100));
            continue;
        }
        err = std::string("USB4 write error: ") + std::strerror(w == 0 ? EPIPE : errno);
        return false;
    }
    return true;
}

bool nb_read_all(int fd, uint8_t * buf, size_t n, int timeout_ms, std::string & err) {
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::read(fd, buf + done, n - done);
        if (r > 0) { done += (size_t) r; continue; }
        if (r < 0 && (errno == EINTR)) continue;
        if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (rem <= 0) { err = "USB4 read timeout"; return false; }
            pollfd pfd{ fd, POLLIN, 0 };
            (void) ::poll(&pfd, 1, (int) std::min<int64_t>(rem, 100));
            continue;
        }
        err = std::string("USB4 read error: ") + (r == 0 ? "EOF (peer closed)" : std::strerror(errno));
        return false;
    }
    return true;
}

} // namespace

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

uint32_t usb4_crc32c(const void * data, size_t n, uint32_t seed) {
    const auto * p = (const uint8_t *) data;
    uint32_t c = ~seed;
    for (size_t i = 0; i < n; ++i) {
        c = (c >> 8) ^ g_crc_table[(c ^ p[i]) & 0xFFu];
    }
    return ~c;
}

std::vector<std::string> discover_tbstream_devices() {
    // Prefer cable-interleaved round-robin ordering from configfs so 2-part messages always stripe across both physical cables!
    const char * cf_root = "/sys/kernel/config/thunderbolt/stream";
    if (DIR * rd = ::opendir(cf_root)) {
        std::vector<std::string> cables;
        while (dirent * ent = ::readdir(rd)) {
            if (ent->d_name[0] == '.') continue;
            cables.push_back(ent->d_name);
        }
        ::closedir(rd);
        std::sort(cables.begin(), cables.end());
        std::vector<std::vector<std::string>> per_cable;
        for (const auto & cable : cables) {
            const std::string cdir = std::string(cf_root) + "/" + cable;
            DIR * cd = ::opendir(cdir.c_str());
            if (!cd) continue;
            std::vector<std::string> chans;
            while (dirent * ce = ::readdir(cd)) {
                if (ce->d_name[0] == '.') continue;
                chans.push_back(ce->d_name);
            }
            ::closedir(cd);
            std::sort(chans.begin(), chans.end());
            std::vector<std::string> devs;
            for (const auto & ch : chans) {
                const std::string ip = cdir + "/" + ch + "/index";
                FILE * f = std::fopen(ip.c_str(), "r");
                if (!f) continue;
                int idx = -1;
                if (std::fscanf(f, "%d", &idx) == 1 && idx >= 0) {
                    const std::string dp = "/dev/tbstream" + std::to_string(idx);
                    struct stat st{};
                    if (::stat(dp.c_str(), &st) == 0) devs.push_back(dp);
                }
                std::fclose(f);
            }
            if (!devs.empty()) per_cable.push_back(std::move(devs));
        }
        if (per_cable.size() >= 2) {
            std::vector<std::string> ordered;
            size_t depth = 0;
            for (const auto & c : per_cable) depth = std::max(depth, c.size());
            for (size_t slot = 0; slot < depth; ++slot) {
                for (const auto & c : per_cable) {
                    if (slot < c.size()) ordered.push_back(c[slot]);
                }
            }
            if (!ordered.empty()) return ordered;
        }
    }

    std::vector<std::pair<int, std::string>> found;
    DIR * d = ::opendir("/dev");
    if (!d) return {};
    while (dirent * ent = ::readdir(d)) {
        const char * nm = ent->d_name;
        if (std::strncmp(nm, "tbstream", 8) == 0 && nm[8] >= '0' && nm[8] <= '9') {
            int idx = std::atoi(nm + 8);
            found.push_back({ idx, std::string("/dev/") + nm });
        }
    }
    ::closedir(d);
    std::sort(found.begin(), found.end());
    std::vector<std::string> out;
    out.reserve(found.size());
    for (const auto & kv : found) out.push_back(kv.second);
    return out;
}

// -----------------------------------------------------------------------------
// Usb4StreamGroup (Multi-stream nonblocking framed transport)
// -----------------------------------------------------------------------------

struct Usb4StreamGroup::FramePart {
    int       fd      = -1;
    bool      sending = false;
    FrameHdr  hdr{};
    uint8_t * payload = nullptr;
    size_t    len     = 0;
    size_t    done    = 0;
    size_t    total() const { return sizeof(FrameHdr) + len; }
    bool      finished() const { return done >= total(); }
};

struct alignas(64) Usb4StreamGroup::Worker {
    std::atomic<uint64_t> job_gen{0};
    std::atomic<uint64_t> done_gen{0};
    std::atomic<bool>     stop{false};
    FramePart *           parts      = nullptr;
    size_t                count      = 0;
    int                   timeout_ms = 30000;
    bool                  ok         = true;
    std::string           err;
    std::thread           th;
};

Usb4StreamGroup::Usb4StreamGroup() = default;

Usb4StreamGroup::~Usb4StreamGroup() {
    close_all();
}

bool Usb4StreamGroup::open_devices(const std::vector<std::string> & paths, int rank,
                                   int open_timeout_ms, std::string & err) {
    close_all();
    if (paths.empty()) {
        err = "no /dev/tbstream* devices specified";
        return false;
    }
    rank_        = rank;
    paths_       = paths;
    is_tbstream_ = true;
    min_part_    = (size_t) std::max(512, env_int_or("ROCMFPX_USB4_MIN_PART", 8192));
    thread_min_  = (size_t) std::max(4096, env_int_or("ROCMFPX_USB4_THREAD_MIN", 32768));
    spin_us_     = std::max(0, env_int_or("ROCMFPX_USB4_SPIN_US", 2000));
    use_crc_     = env_int_or("ROCMFPX_USB4_CRC", 0) != 0;

    const auto deadline = Clock::now() + std::chrono::milliseconds(open_timeout_ms);
    for (const auto & p : paths_) {
        int fd = -1;
        for (;;) {
            fd = ::open(p.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
            if (fd >= 0) break;
            if ((errno != EAGAIN && errno != ENOENT) || Clock::now() >= deadline) {
                const int e = errno;
                close_all();
                err = "open(" + p + "): " + std::strerror(e);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        fds_.push_back(fd);
    }
    return true;
}

bool Usb4StreamGroup::adopt_fds(std::vector<int> fds, int rank, bool is_tcp_socket, std::string & err) {
    close_all();
    if (fds.empty()) {
        err = "no file descriptors supplied to Usb4StreamGroup";
        return false;
    }
    rank_        = rank;
    is_tbstream_ = false;
    min_part_    = (size_t) std::max(512, env_int_or("ROCMFPX_USB4_MIN_PART", 8192));
    thread_min_  = (size_t) std::max(4096, env_int_or("ROCMFPX_USB4_THREAD_MIN", 32768));
    spin_us_     = std::max(0, env_int_or("ROCMFPX_USB4_SPIN_US", 2000));
    use_crc_     = env_int_or("ROCMFPX_USB4_CRC", 0) != 0;
    for (size_t i = 0; i < fds.size(); ++i) {
        if (is_tcp_socket) tune_tcp_socket(fds[i], true);
        (void) set_nonblock(fds[i], true);
        fds_.push_back(fds[i]);
        paths_.push_back((is_tcp_socket ? "tcp#" : "fd#") + std::to_string(i));
    }
    return true;
}

void Usb4StreamGroup::start_workers() {
    stop_workers();
    if (fds_.size() <= 1) return;
    const size_t nw = fds_.size() - 1;
    workers_.reserve(nw);
    for (size_t i = 0; i < nw; ++i) {
        auto w = std::make_unique<Worker>();
        Worker * wp = w.get();
        wp->th = std::thread([this, wp]() {
            uint64_t seen = 0;
            for (;;) {
                uint64_t g = wp->job_gen.load(std::memory_order_acquire);
                if (g == seen) {
                    if (wp->stop.load(std::memory_order_acquire)) return;
                    // Short spin then yield
                    for (int s = 0; s < 200 && g == seen; ++s) {
                        g = wp->job_gen.load(std::memory_order_acquire);
                    }
                    if (g == seen) {
                        if (wp->stop.load(std::memory_order_acquire)) return;
                        std::this_thread::sleep_for(std::chrono::microseconds(25));
                        continue;
                    }
                }
                seen = g;
                wp->err.clear();
                wp->ok = drive_range(wp->parts, wp->count, wp->timeout_ms, wp->err);
                wp->done_gen.store(seen, std::memory_order_release);
            }
        });
        workers_.push_back(std::move(w));
    }
}

void Usb4StreamGroup::stop_workers() {
    for (auto & w : workers_) {
        if (w) w->stop.store(true, std::memory_order_release);
    }
    for (auto & w : workers_) {
        if (w && w->th.joinable()) w->th.join();
    }
    workers_.clear();
}

bool Usb4StreamGroup::pair(uint64_t nonce, int timeout_ms, std::string & err) {
    if (fds_.empty()) {
        err = "Usb4StreamGroup not open";
        return false;
    }
    const size_t n = fds_.size();
    std::vector<HelloMsg> tx_h(n);
    std::vector<HelloMsg> rx_h(n);
    for (size_t i = 0; i < n; ++i) {
        tx_h[i].magic = kHelloMagic;
        tx_h[i].rank  = (uint32_t) rank_;
        tx_h[i].index = (uint32_t) i;
        tx_h[i].count = (uint32_t) n;
        tx_h[i].nonce = nonce;
        tx_h[i].pad   = 0;
    }
    // Send all hellos first (small 32B fits in kernel buffer without deadlock), then read all peer hellos.
    for (size_t i = 0; i < n; ++i) {
        if (!nb_write_all(fds_[i], (const uint8_t *) &tx_h[i], sizeof(HelloMsg), timeout_ms, err)) {
            err = "pair send stream " + std::to_string(i) + ": " + err;
            return false;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (!nb_read_all(fds_[i], (uint8_t *) &rx_h[i], sizeof(HelloMsg), timeout_ms, err)) {
            err = "pair recv stream " + std::to_string(i) + ": " + err;
            return false;
        }
        if (rx_h[i].magic != kHelloMagic) {
            err = "pair magic mismatch on stream " + std::to_string(i);
            return false;
        }
        if (rx_h[i].nonce != nonce) {
            err = "pair nonce mismatch on stream " + std::to_string(i);
            return false;
        }
        if (rx_h[i].count != n) {
            err = "pair stream count mismatch (local=" + std::to_string(n) +
                  " peer=" + std::to_string(rx_h[i].count) + ")";
            return false;
        }
        if (rx_h[i].rank == (uint32_t) rank_) {
            err = "pair peer reported identical rank " + std::to_string(rank_);
            return false;
        }
    }
    // Reorder rank 1 fds so stream index i always matches rank 0's stream index i across cables!
    if (rank_ == 1) {
        std::vector<int>         ordered_fds(n, -1);
        std::vector<std::string> ordered_paths(n);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t pidx = rx_h[i].index;
            if (pidx >= n || ordered_fds[pidx] >= 0) {
                err = "pair duplicate/invalid peer stream index " + std::to_string(pidx);
                return false;
            }
            ordered_fds[pidx]   = fds_[i];
            ordered_paths[pidx] = paths_[i];
        }
        fds_   = std::move(ordered_fds);
        paths_ = std::move(ordered_paths);
    }
    paired_   = true;
    said_bye_ = false;
    start_workers();
    return true;
}

bool Usb4StreamGroup::drive_range(FramePart * parts, size_t count, int timeout_ms, std::string & err) {
    const auto start    = Clock::now();
    const auto spin_end = start + std::chrono::microseconds(spin_us_);
    const auto deadline = start + std::chrono::milliseconds(timeout_ms);

    size_t remaining = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!parts[i].finished()) ++remaining;
    }

    std::vector<pollfd> pfds(count);
    while (remaining > 0) {
        bool progressed = false;
        for (size_t i = 0; i < count; ++i) {
            FramePart & p = parts[i];
            if (p.finished()) continue;

            iovec iov[2];
            int niov = 0;
            if (p.done < sizeof(FrameHdr)) {
                iov[niov].iov_base = ((uint8_t *) &p.hdr) + p.done;
                iov[niov].iov_len  = sizeof(FrameHdr) - p.done;
                ++niov;
                if (p.len > 0) {
                    iov[niov].iov_base = p.payload;
                    iov[niov].iov_len  = p.len;
                    ++niov;
                }
            } else {
                const size_t poff = p.done - sizeof(FrameHdr);
                iov[niov].iov_base = p.payload + poff;
                iov[niov].iov_len  = p.len - poff;
                ++niov;
            }

            ssize_t n = p.sending ? ::writev(p.fd, iov, niov) : ::readv(p.fd, iov, niov);
            if (n > 0) {
                p.done += (size_t) n;
                progressed = true;
                if (p.finished()) --remaining;
            } else if (n == 0) {
                err = p.sending ? "USB4 peer closed on write" : "USB4 peer closed (EOF) on read";
                return false;
            } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                err = std::string(p.sending ? "USB4 writev: " : "USB4 readv: ") + std::strerror(errno);
                return false;
            }
        }

        if (remaining == 0) break;
        if (progressed) continue;

        const auto now = Clock::now();
        if (now < spin_end) continue;
        if (now >= deadline) {
            err = "USB4 collective timed out after " + std::to_string(timeout_ms) + " ms";
            return false;
        }

        size_t np = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!parts[i].finished()) {
                pfds[np].fd      = parts[i].fd;
                pfds[np].events  = parts[i].sending ? POLLOUT : POLLIN;
                pfds[np].revents = 0;
                ++np;
            }
        }
        auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int pr = ::poll(pfds.data(), (nfds_t) np, (int) std::min<int64_t>(rem_ms, 50));
        if (pr < 0 && errno != EINTR) {
            err = std::string("USB4 poll(): ") + std::strerror(errno);
            return false;
        }
    }
    return true;
}

bool Usb4StreamGroup::run_parts(std::vector<FramePart> & parts, int timeout_ms, std::string & err) {
    if (parts.empty()) return true;

    // Count total bytes & distinct streams in this op.
    size_t total_payload = 0;
    for (const auto & p : parts) total_payload += p.len;

    // Group parts by fd for parallel worker dispatch when payload >= thread_min_ and multiple streams active.
    const bool use_workers = (!workers_.empty() && total_payload >= thread_min_ && parts.size() > 2);
    if (!use_workers) {
        return drive_range(parts.data(), parts.size(), timeout_ms, err);
    }

    // Parts are generated sequentially per stream: 1 part/stream (send/recv) or 2 parts/stream (exchange).
    const size_t n_streams = fds_.size();
    const size_t pps       = parts.size() / n_streams; // 1 or 2
    if (pps * n_streams != parts.size()) {
        return drive_range(parts.data(), parts.size(), timeout_ms, err);
    }

    // Dispatch streams 1..n_streams-1 to persistent workers, drive stream 0 on calling thread!
    std::vector<uint64_t> gens(workers_.size(), 0);
    for (size_t w = 0; w < workers_.size(); ++w) {
        Worker * wp = workers_[w].get();
        wp->parts      = parts.data() + (w + 1) * pps;
        wp->count      = pps;
        wp->timeout_ms = timeout_ms;
        gens[w]        = wp->job_gen.load(std::memory_order_relaxed) + 1;
        wp->job_gen.store(gens[w], std::memory_order_release);
    }

    bool ok0 = drive_range(parts.data(), pps, timeout_ms, err);

    for (size_t w = 0; w < workers_.size(); ++w) {
        Worker * wp = workers_[w].get();
        while (wp->done_gen.load(std::memory_order_acquire) < gens[w]) {
            std::this_thread::yield();
        }
        if (!wp->ok && ok0) {
            ok0 = false;
            err = wp->err;
        }
    }
    return ok0;
}

bool Usb4StreamGroup::exchange(const void * tx, void * rx, size_t bytes, uint64_t seq,
                               int timeout_ms, std::string & err) {
    if (bytes == 0) return true;
    const size_t n_streams = fds_.size();
    const size_t active    = (bytes <= min_part_ || n_streams == 1)
                                 ? 1
                                 : std::min(n_streams, (bytes + min_part_ - 1) / min_part_);
    const size_t base_idx  = (active == 1) ? (size_t) (seq % n_streams) : 0;

    std::vector<FramePart> parts;
    parts.reserve(active * 2);

    size_t off = 0;
    for (size_t i = 0; i < active; ++i) {
        const size_t sidx = (active == 1) ? base_idx : i;
        const size_t rem  = bytes - off;
        size_t chunk = (i + 1 == active) ? rem : ((rem / (active - i)) & ~63ull);
        if (chunk == 0 && rem > 0) chunk = rem;

        FramePart tp;
        tp.fd      = fds_[sidx];
        tp.sending = true;
        tp.payload = (uint8_t *) tx + off;
        tp.len     = chunk;
        tp.hdr     = { kFrameMagic, (uint32_t) seq, (uint32_t) chunk,
                       use_crc_ ? usb4_crc32c(tp.payload, chunk) : 0u };
        parts.push_back(tp);

        FramePart rp;
        rp.fd      = fds_[sidx];
        rp.sending = false;
        rp.payload = (uint8_t *) rx + off;
        rp.len     = chunk;
        parts.push_back(rp);

        off += chunk;
    }

    if (!run_parts(parts, timeout_ms, err)) return false;

    for (size_t i = 1; i < parts.size(); i += 2) {
        const FramePart & rp = parts[i];
        if (rp.hdr.magic != kFrameMagic || rp.hdr.seq32 != (uint32_t) seq || rp.hdr.len != (uint32_t) rp.len) {
            err = "USB4 frame desync on exchange seq=" + std::to_string(seq);
            return false;
        }
        if (use_crc_ && rp.hdr.crc != usb4_crc32c(rp.payload, rp.len)) {
            err = "USB4 CRC-32C mismatch on exchange seq=" + std::to_string(seq);
            return false;
        }
    }
    ++stats_.exchanges;
    stats_.tx_bytes += bytes;
    stats_.rx_bytes += bytes;
    return true;
}

bool Usb4StreamGroup::send(const void * tx, size_t bytes, uint64_t seq, int timeout_ms, std::string & err) {
    if (bytes == 0) return true;
    const size_t n_streams = fds_.size();
    const size_t active    = (bytes <= min_part_ || n_streams == 1)
                                 ? 1
                                 : std::min(n_streams, (bytes + min_part_ - 1) / min_part_);
    const size_t base_idx  = (active == 1) ? (size_t) (seq % n_streams) : 0;

    std::vector<FramePart> parts;
    parts.reserve(active);
    size_t off = 0;
    for (size_t i = 0; i < active; ++i) {
        const size_t sidx = (active == 1) ? base_idx : i;
        const size_t rem  = bytes - off;
        size_t chunk = (i + 1 == active) ? rem : ((rem / (active - i)) & ~63ull);
        if (chunk == 0 && rem > 0) chunk = rem;

        FramePart tp;
        tp.fd      = fds_[sidx];
        tp.sending = true;
        tp.payload = (uint8_t *) tx + off;
        tp.len     = chunk;
        tp.hdr     = { kFrameMagic, (uint32_t) seq, (uint32_t) chunk,
                       use_crc_ ? usb4_crc32c(tp.payload, chunk) : 0u };
        parts.push_back(tp);
        off += chunk;
    }
    if (!run_parts(parts, timeout_ms, err)) return false;
    ++stats_.sends;
    stats_.tx_bytes += bytes;
    return true;
}

bool Usb4StreamGroup::recv(void * rx, size_t bytes, uint64_t seq, int timeout_ms, std::string & err) {
    if (bytes == 0) return true;
    const size_t n_streams = fds_.size();
    const size_t active    = (bytes <= min_part_ || n_streams == 1)
                                 ? 1
                                 : std::min(n_streams, (bytes + min_part_ - 1) / min_part_);
    const size_t base_idx  = (active == 1) ? (size_t) (seq % n_streams) : 0;

    std::vector<FramePart> parts;
    parts.reserve(active);
    size_t off = 0;
    for (size_t i = 0; i < active; ++i) {
        const size_t sidx = (active == 1) ? base_idx : i;
        const size_t rem  = bytes - off;
        size_t chunk = (i + 1 == active) ? rem : ((rem / (active - i)) & ~63ull);
        if (chunk == 0 && rem > 0) chunk = rem;

        FramePart rp;
        rp.fd      = fds_[sidx];
        rp.sending = false;
        rp.payload = (uint8_t *) rx + off;
        rp.len     = chunk;
        parts.push_back(rp);
        off += chunk;
    }
    if (!run_parts(parts, timeout_ms, err)) return false;
    for (const auto & rp : parts) {
        if (rp.hdr.magic != kFrameMagic || rp.hdr.seq32 != (uint32_t) seq || rp.hdr.len != (uint32_t) rp.len) {
            err = "USB4 frame desync on recv seq=" + std::to_string(seq);
            return false;
        }
        if (use_crc_ && rp.hdr.crc != usb4_crc32c(rp.payload, rp.len)) {
            err = "USB4 CRC-32C mismatch on recv seq=" + std::to_string(seq);
            return false;
        }
    }
    ++stats_.recvs;
    stats_.rx_bytes += bytes;
    return true;
}

bool Usb4StreamGroup::goodbye(int timeout_ms) {
    if (!paired_ || said_bye_ || fds_.empty()) return true;
    said_bye_ = true;
    stop_workers();
    FrameHdr bye{ kByeMagic, (uint32_t) rank_, 0u, 0u };
    std::string dummy;
    bool all_ok = true;
    for (int fd : fds_) {
        all_ok &= nb_write_all(fd, (const uint8_t *) &bye, sizeof(bye), timeout_ms, dummy);
    }
    for (int fd : fds_) {
        FrameHdr peer_bye{};
        all_ok &= nb_read_all(fd, (uint8_t *) &peer_bye, sizeof(peer_bye), timeout_ms, dummy);
    }
    return all_ok;
}

void Usb4StreamGroup::close_all() {
    stop_workers();
    for (int fd : fds_) {
        if (fd >= 0) ::close(fd);
    }
    fds_.clear();
    paths_.clear();
    paired_ = false;
}

Usb4Stats Usb4StreamGroup::stats() const {
    return stats_;
}

std::string Usb4StreamGroup::describe() const {
    if (fds_.empty()) return "OFF";
    if (is_tbstream_) {
        return "USB4-tbstream(" + std::to_string(fds_.size()) + "ch)";
    }
    return "USB4-TCP(" + std::to_string(fds_.size()) + "ch)";
}

// -----------------------------------------------------------------------------
// Usb4Channel (GPU-driven coherent ring + progress thread + host-direct sync)
// -----------------------------------------------------------------------------

Usb4Channel::Usb4Channel() = default;

Usb4Channel::~Usb4Channel() {
    shutdown();
}

bool Usb4Channel::init_gpu_ring(int device_id, size_t slot_capacity_bytes, std::string & err) {
    device_id_     = device_id;
    slot_cap_      = std::max<size_t>(256 * 1024, (slot_capacity_bytes + 4095ull) & ~4095ull);
    slot_stride_   = slot_cap_;
    op_timeout_ms_ = std::max(5000, env_int_or("ROCMFPX_USB4_TIMEOUT_MS", 60000));
    idle_spin_us_  = std::max(0, env_int_or("ROCMFPX_USB4_IDLE_SPIN_US", 20000));

    if (hipSetDevice(device_id_) != hipSuccess) {
        err = "hipSetDevice(" + std::to_string(device_id_) + ") failed";
        return false;
    }

    int wall_khz = 100000;
#ifdef hipDeviceAttributeWallClockRate
    (void) hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, device_id_);
#endif
    if (wall_khz <= 0) wall_khz = 100000;
    timeout_ticks_ = (uint64_t) wall_khz * (uint64_t) op_timeout_ms_;

    const unsigned host_flags = hipHostMallocCoherent | hipHostMallocMapped;
    if (hipHostMalloc((void **) &ctl_host_, sizeof(Usb4HostCtl), host_flags) != hipSuccess ||
        hipHostGetDevicePointer((void **) &ctl_dev_, ctl_host_, 0) != hipSuccess) {
        err = "hipHostMallocCoherent(Usb4HostCtl) failed";
        return false;
    }
    std::memset(ctl_host_, 0, sizeof(Usb4HostCtl));

    if (hipHostMalloc((void **) &tx_host_, 2 * slot_stride_, host_flags) != hipSuccess ||
        hipHostGetDevicePointer((void **) &tx_dev_, tx_host_, 0) != hipSuccess) {
        err = "hipHostMallocCoherent(tx_ring) failed";
        return false;
    }
    if (hipHostMalloc((void **) &rx_host_, 2 * slot_stride_, host_flags) != hipSuccess ||
        hipHostGetDevicePointer((void **) &rx_dev_, rx_host_, 0) != hipSuccess) {
        err = "hipHostMallocCoherent(rx_ring) failed";
        return false;
    }
    if (hipMalloc((void **) &dev_state_, sizeof(Usb4DevState)) != hipSuccess) {
        err = "hipMalloc(Usb4DevState) failed";
        return false;
    }
    (void) hipMemset(dev_state_, 0, sizeof(Usb4DevState));
    return true;
}

bool Usb4Channel::init_devices(const std::vector<std::string> & paths, int device_id, int rank,
                               size_t slot_capacity_bytes, int open_timeout_ms, uint64_t nonce, std::string & err) {
    shutdown();
    rank_ = rank;
    if (!group_.open_devices(paths, rank, open_timeout_ms, err)) return false;
    if (!group_.pair(nonce, open_timeout_ms, err)) { group_.close_all(); return false; }
    if (!init_gpu_ring(device_id, slot_capacity_bytes, err)) { shutdown(); return false; }
    start_progress();
    ready_ = true;
    return true;
}

bool Usb4Channel::init_fds(std::vector<int> fds, bool is_tcp_socket, int device_id, int rank,
                           size_t slot_capacity_bytes, int pair_timeout_ms, uint64_t nonce, std::string & err) {
    shutdown();
    rank_ = rank;
    if (!group_.adopt_fds(std::move(fds), rank, is_tcp_socket, err)) return false;
    if (!group_.pair(nonce, pair_timeout_ms, err)) { group_.close_all(); return false; }
    if (!init_gpu_ring(device_id, slot_capacity_bytes, err)) { shutdown(); return false; }
    start_progress();
    ready_ = true;
    return true;
}

void Usb4Channel::record_error(const std::string & msg) {
    {
        std::lock_guard<std::mutex> lk(err_mtx_);
        if (error_.empty()) error_ = msg;
    }
    if (ctl_host_) {
        __atomic_store_n(&ctl_host_->abort_flag, 1ull, __ATOMIC_RELEASE);
    }
}

bool Usb4Channel::is_healthy() const {
    if (!ready_) return false;
    std::lock_guard<std::mutex> lk(err_mtx_);
    return error_.empty();
}

std::string Usb4Channel::last_error() const {
    std::lock_guard<std::mutex> lk(err_mtx_);
    return error_;
}

void Usb4Channel::start_progress() {
    stop_flag_.store(false, std::memory_order_release);
    pause_req_.store(false, std::memory_order_release);
    paused_ack_.store(false, std::memory_order_release);
    progress_th_ = std::thread([this]() { progress_loop(); });
}

void Usb4Channel::stop_progress() {
    stop_flag_.store(true, std::memory_order_release);
    if (ctl_host_) __atomic_store_n(&ctl_host_->abort_flag, 1ull, __ATOMIC_RELEASE);
    if (progress_th_.joinable()) progress_th_.join();
}

void Usb4Channel::progress_loop() {
    uint64_t cur_seq = 0;
    auto last_active = Clock::now();

    while (!stop_flag_.load(std::memory_order_acquire)) {
        if (pause_req_.load(std::memory_order_acquire)) {
            paused_ack_.store(true, std::memory_order_release);
            while (pause_req_.load(std::memory_order_acquire) &&
                   !stop_flag_.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            paused_ack_.store(false, std::memory_order_release);
            last_active = Clock::now();
            continue;
        }

        const uint64_t tx_seq = __atomic_load_n(&ctl_host_->tx_seq, __ATOMIC_ACQUIRE);
        if (tx_seq <= cur_seq) {
            if (__atomic_load_n(&ctl_host_->gpu_timeout, __ATOMIC_ACQUIRE) != 0) {
                record_error("GPU USB4 finish kernel timed out waiting for peer");
                return;
            }
            auto idle_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - last_active).count();
            if (idle_us > idle_spin_us_) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            continue;
        }

        const uint64_t next_seq = cur_seq + 1;
        const size_t   slot     = (size_t) (next_seq & 1ull);
        const size_t   nbytes   = (size_t) __atomic_load_n(&ctl_host_->op_bytes[slot], __ATOMIC_ACQUIRE);
        const uint32_t kind     = (uint32_t) __atomic_load_n(&ctl_host_->op_kind[slot], __ATOMIC_ACQUIRE);

        if (nbytes > slot_cap_) {
            record_error("USB4 op_bytes " + std::to_string(nbytes) + " exceeds slot_cap " + std::to_string(slot_cap_));
            return;
        }

        uint8_t * tx_ptr = tx_host_ + slot * slot_stride_;
        uint8_t * rx_ptr = rx_host_ + slot * slot_stride_;

        std::string err;
        bool ok = false;
        if (kind == (uint32_t) Usb4OpKind::EXCHANGE) {
            ok = group_.exchange(tx_ptr, rx_ptr, nbytes, next_seq, op_timeout_ms_, err);
        } else if (kind == (uint32_t) Usb4OpKind::SEND) {
            ok = group_.send(tx_ptr, nbytes, next_seq, op_timeout_ms_, err);
        } else if (kind == (uint32_t) Usb4OpKind::RECV) {
            ok = group_.recv(rx_ptr, nbytes, next_seq, op_timeout_ms_, err);
        } else {
            err = "unknown USB4 op_kind=" + std::to_string(kind);
        }

        if (!ok) {
            record_error(err);
            return;
        }

        cur_seq = next_seq;
        __atomic_store_n(&ctl_host_->rx_seq, cur_seq, __ATOMIC_RELEASE);
        last_active = Clock::now();
    }
}

void Usb4Channel::shutdown() {
    ready_ = false;
    stop_progress();
    (void) group_.goodbye(2000);
    group_.close_all();
    if (dev_state_) { (void) hipSetDevice(device_id_); (void) hipFree(dev_state_); dev_state_ = nullptr; }
    if (tx_host_)   { (void) hipHostFree(tx_host_); tx_host_ = nullptr; tx_dev_ = nullptr; }
    if (rx_host_)   { (void) hipHostFree(rx_host_); rx_host_ = nullptr; rx_dev_ = nullptr; }
    if (ctl_host_)  { (void) hipHostFree(ctl_host_); ctl_host_ = nullptr; ctl_dev_ = nullptr; }
    {
        std::lock_guard<std::mutex> lk(err_mtx_);
        error_.clear();
    }
}

bool Usb4Channel::quiesce(int timeout_ms) {
    if (!ready_) return true;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        const uint64_t tx = __atomic_load_n(&ctl_host_->tx_seq, __ATOMIC_ACQUIRE);
        const uint64_t rx = __atomic_load_n(&ctl_host_->rx_seq, __ATOMIC_ACQUIRE);
        if (rx >= tx) return true;
        if (!is_healthy() || Clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

bool Usb4Channel::all_reduce_sum(void * buf, size_t count, Usb4Dtype dtype, bool compress_bf16, hipStream_t s) {
    if (!ready_ || count == 0) return ready_;
    const bool use_bf16_wire = (dtype == Usb4Dtype::F32 && compress_bf16);
    const size_t elem_bytes  = (dtype == Usb4Dtype::F32) ? 4 : (dtype == Usb4Dtype::I8 ? 1 : 2);
    const size_t wire_eb     = use_bf16_wire ? 2 : elem_bytes;
    const size_t max_elems   = std::max<size_t>(1, (slot_cap_ / wire_eb) & ~63ull);

    // Single-launch fused small AllReduce for decode/verify messages <= 64 KiB (eliminates 80 launch gaps/step!)
    if (count <= max_elems && count * wire_eb <= 65536ull &&
        (dtype == Usb4Dtype::F32 || dtype == Usb4Dtype::BF16)) {
        launch_usb4_allreduce_small(buf, buf, ctl_dev_, dev_state_, tx_dev_, rx_dev_, slot_stride_,
                                    count, dtype, use_bf16_wire, timeout_ticks_, s);
        return true;
    }

    size_t off = 0;
    while (off < count) {
        const size_t chunk = std::min(count - off, max_elems);
        uint8_t * ptr      = (uint8_t *) buf + off * elem_bytes;
        const size_t wire_b = chunk * wire_eb;
        launch_usb4_post_copy(ptr, ctl_dev_, dev_state_, tx_dev_, slot_stride_, wire_b,
                              (uint32_t) Usb4OpKind::EXCHANGE, use_bf16_wire, s);
        launch_usb4_wait_and_sum(ptr, ptr, ctl_dev_, dev_state_, rx_dev_, slot_stride_,
                                 chunk, dtype, use_bf16_wire, timeout_ticks_, s);
        off += chunk;
    }
    return true;
}

bool Usb4Channel::all_reduce_sum_begin(void * buf, size_t count, Usb4Dtype dtype, bool compress_bf16, hipStream_t s) {
    if (!ready_ || count == 0) return false;
    const bool use_bf16_wire = (dtype == Usb4Dtype::F32 && compress_bf16);
    const size_t elem_bytes  = (dtype == Usb4Dtype::F32) ? 4 : (dtype == Usb4Dtype::I8 ? 1 : 2);
    const size_t wire_eb     = use_bf16_wire ? 2 : elem_bytes;
    const size_t wire_b      = count * wire_eb;
    if (wire_b > slot_cap_) return false;
    launch_usb4_post_copy(buf, ctl_dev_, dev_state_, tx_dev_, slot_stride_, wire_b,
                          (uint32_t) Usb4OpKind::EXCHANGE, use_bf16_wire, s);
    return true;
}

bool Usb4Channel::all_reduce_sum_finish(void * buf, size_t count, Usb4Dtype dtype, bool compress_bf16, hipStream_t s) {
    if (!ready_ || count == 0) return false;
    const bool use_bf16_wire = (dtype == Usb4Dtype::F32 && compress_bf16);
    const size_t elem_bytes  = (dtype == Usb4Dtype::F32) ? 4 : (dtype == Usb4Dtype::I8 ? 1 : 2);
    const size_t wire_eb     = use_bf16_wire ? 2 : elem_bytes;
    if (count * wire_eb > slot_cap_) return false;
    launch_usb4_wait_and_sum(buf, buf, ctl_dev_, dev_state_, rx_dev_, slot_stride_,
                             count, dtype, use_bf16_wire, timeout_ticks_, s);
    return true;
}

bool Usb4Channel::swap_bytes(const void * src_dev, void * dst_dev, size_t nbytes, hipStream_t s) {
    if (!ready_ || nbytes == 0) return ready_;
    size_t off = 0;
    while (off < nbytes) {
        const size_t chunk = std::min(nbytes - off, slot_cap_);
        launch_usb4_post_copy((const uint8_t *) src_dev + off, ctl_dev_, dev_state_, tx_dev_, slot_stride_,
                              chunk, (uint32_t) Usb4OpKind::EXCHANGE, false, s);
        launch_usb4_wait_and_copy((uint8_t *) dst_dev + off, ctl_dev_, dev_state_, rx_dev_, slot_stride_,
                                  chunk, timeout_ticks_, s);
        off += chunk;
    }
    return true;
}

bool Usb4Channel::send_dev(const void * src_dev, size_t nbytes, hipStream_t s) {
    if (!ready_ || nbytes == 0) return ready_;
    size_t off = 0;
    while (off < nbytes) {
        const size_t chunk = std::min(nbytes - off, slot_cap_);
        launch_usb4_post_copy((const uint8_t *) src_dev + off, ctl_dev_, dev_state_, tx_dev_, slot_stride_,
                              chunk, (uint32_t) Usb4OpKind::SEND, false, s);
        // Wait for progress thread to finish draining tx_ring[slot] before next slot reuse.
        launch_usb4_wait_and_copy(nullptr, ctl_dev_, dev_state_, rx_dev_, slot_stride_, 0, timeout_ticks_, s);
        off += chunk;
    }
    return true;
}

bool Usb4Channel::recv_dev(void * dst_dev, size_t nbytes, hipStream_t s) {
    if (!ready_ || nbytes == 0) return ready_;
    size_t off = 0;
    while (off < nbytes) {
        const size_t chunk = std::min(nbytes - off, slot_cap_);
        launch_usb4_post_copy(nullptr, ctl_dev_, dev_state_, tx_dev_, slot_stride_,
                              chunk, (uint32_t) Usb4OpKind::RECV, false, s);
        launch_usb4_wait_and_copy((uint8_t *) dst_dev + off, ctl_dev_, dev_state_, rx_dev_, slot_stride_,
                                  chunk, timeout_ticks_, s);
        off += chunk;
    }
    return true;
}

bool Usb4Channel::fused_hc_combine_norm_q8(void * kctx_ptr,
                                           const float * local_proj,
                                           float * res_buf,
                                           const float * hc_inject,
                                           const float * next_norm_w,
                                           float * norm_out,
                                           int n_tokens, int n_embd, int hc_count, float rms_eps,
                                           bool compress_bf16, hipStream_t s) {
    if (!ready_ || n_tokens <= 0 || n_tokens > 16 || (n_embd % 32) != 0) return false;
    const size_t elems  = (size_t) n_tokens * (size_t) n_embd;
    const size_t wire_b = elems * (compress_bf16 ? 2ull : 4ull);
    if (wire_b > slot_cap_) return false;
    launch_usb4_post_copy(local_proj, ctl_dev_, dev_state_, tx_dev_, slot_stride_,
                          wire_b, (uint32_t) Usb4OpKind::EXCHANGE, compress_bf16, s);
    return launch_usb4_wait_hc_combine_norm_q8(kctx_ptr, local_proj, ctl_dev_, dev_state_, rx_dev_, slot_stride_,
                                               res_buf, hc_inject, next_norm_w, norm_out,
                                               n_tokens, n_embd, hc_count, rms_eps,
                                               compress_bf16, timeout_ticks_, s);
}

bool Usb4Channel::host_send(const void * src, size_t nbytes, std::string & err) {
    if (!ready_) { err = "Usb4Channel not ready"; return false; }
    if (!quiesce(op_timeout_ms_)) { err = "Usb4Channel quiesce failed"; return false; }
    pause_req_.store(true, std::memory_order_release);
    while (!paused_ack_.load(std::memory_order_acquire)) std::this_thread::yield();
    bool ok = group_.send(src, nbytes, ++host_seq_, op_timeout_ms_, err);
    pause_req_.store(false, std::memory_order_release);
    return ok;
}

bool Usb4Channel::host_recv(void * dst, size_t nbytes, std::string & err) {
    if (!ready_) { err = "Usb4Channel not ready"; return false; }
    if (!quiesce(op_timeout_ms_)) { err = "Usb4Channel quiesce failed"; return false; }
    pause_req_.store(true, std::memory_order_release);
    while (!paused_ack_.load(std::memory_order_acquire)) std::this_thread::yield();
    bool ok = group_.recv(dst, nbytes, ++host_seq_, op_timeout_ms_, err);
    pause_req_.store(false, std::memory_order_release);
    return ok;
}

bool Usb4Channel::sync_file_send(const std::string & local_path, std::string & err) {
    int fd = ::open(local_path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "sync_file_send open(" + local_path + "): " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); err = "fstat failed"; return false; }
    const uint64_t fsize = (uint64_t) st.st_size;

    if (!quiesce(op_timeout_ms_)) { ::close(fd); err = "quiesce failed"; return false; }
    pause_req_.store(true, std::memory_order_release);
    while (!paused_ack_.load(std::memory_order_acquire)) std::this_thread::yield();

    bool ok = group_.send(&fsize, sizeof(fsize), ++host_seq_, op_timeout_ms_, err);
    const size_t chunk_sz = 4ull * 1024 * 1024;
    std::vector<uint8_t> buf(chunk_sz);
    uint64_t sent = 0;
    const auto t0 = Clock::now();
    while (ok && sent < fsize) {
        const size_t want = (size_t) std::min<uint64_t>(chunk_sz, fsize - sent);
        size_t got = 0;
        while (got < want) {
            ssize_t r = ::pread(fd, buf.data() + got, want - got, (off_t) (sent + got));
            if (r <= 0) { ok = false; err = "pread failed during USB4 sync"; break; }
            got += (size_t) r;
        }
        if (!ok) break;
        ok = group_.send(buf.data(), want, ++host_seq_, op_timeout_ms_, err);
#ifdef POSIX_FADV_DONTNEED
        (void) ::posix_fadvise(fd, (off_t) sent, (off_t) want, POSIX_FADV_DONTNEED);
#endif
        sent += want;
    }
    pause_req_.store(false, std::memory_order_release);
    ::close(fd);
    if (ok) {
        const double sec = std::max(1e-6, std::chrono::duration<double>(Clock::now() - t0).count());
        std::fprintf(stderr, "rocmfpx: USB4 host-direct sent %.2f GiB in %.2f s (%.1f MiB/s)\n",
                     (double) fsize / (1024.0 * 1024.0 * 1024.0), sec, (double) fsize / (1048576.0 * sec));
    }
    return ok;
}

bool Usb4Channel::sync_file_recv(const std::string & local_path, std::string & err) {
    if (!quiesce(op_timeout_ms_)) { err = "quiesce failed"; return false; }
    pause_req_.store(true, std::memory_order_release);
    while (!paused_ack_.load(std::memory_order_acquire)) std::this_thread::yield();

    uint64_t fsize = 0;
    bool ok = group_.recv(&fsize, sizeof(fsize), ++host_seq_, op_timeout_ms_, err);
    if (!ok) {
        pause_req_.store(false, std::memory_order_release);
        return false;
    }

    const std::string tmp_path = local_path + ".usb4tmp";
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        pause_req_.store(false, std::memory_order_release);
        err = "sync_file_recv open(" + tmp_path + "): " + std::strerror(errno);
        return false;
    }
    const size_t chunk_sz = 4ull * 1024 * 1024;
    std::vector<uint8_t> buf(chunk_sz);
    uint64_t recvd = 0;
    const auto t0 = Clock::now();
    while (ok && recvd < fsize) {
        const size_t want = (size_t) std::min<uint64_t>(chunk_sz, fsize - recvd);
        ok = group_.recv(buf.data(), want, ++host_seq_, op_timeout_ms_, err);
        if (!ok) break;
        size_t wrote = 0;
        while (wrote < want) {
            ssize_t w = ::write(fd, buf.data() + wrote, want - wrote);
            if (w <= 0) { ok = false; err = "write failed during USB4 sync"; break; }
            wrote += (size_t) w;
        }
#ifdef POSIX_FADV_DONTNEED
        (void) ::posix_fadvise(fd, (off_t) recvd, (off_t) want, POSIX_FADV_DONTNEED);
#endif
        recvd += want;
    }
    ::close(fd);
    pause_req_.store(false, std::memory_order_release);
    if (ok) {
        if (::rename(tmp_path.c_str(), local_path.c_str()) != 0) {
            err = std::string("rename failed: ") + std::strerror(errno);
            return false;
        }
        const double sec = std::max(1e-6, std::chrono::duration<double>(Clock::now() - t0).count());
        std::fprintf(stderr, "rocmfpx: USB4 host-direct received %.2f GiB in %.2f s (%.1f MiB/s)\n",
                     (double) fsize / (1024.0 * 1024.0 * 1024.0), sec, (double) fsize / (1048576.0 * sec));
    } else {
        (void) ::unlink(tmp_path.c_str());
    }
    return ok;
}

// -----------------------------------------------------------------------------
// DistControlPlane (TCP control socket for handshake & worker RPCs)
// -----------------------------------------------------------------------------

DistControlPlane::~DistControlPlane() {
    close();
}

void DistControlPlane::close() {
    if (sock_fd_ >= 0) {
        ::close(sock_fd_);
        sock_fd_ = -1;
    }
}

bool DistControlPlane::connect(int rank, int world_size, const std::string & master_addr,
                               int timeout_ms, std::string & err) {
    close();
    rank_       = rank;
    world_size_ = world_size;
    if (!parse_host_port(master_addr, master_host_, master_port_, 29500)) {
        err = "invalid --dist-master address: " + master_addr;
        return false;
    }

    if (rank_ == 0) {
        const std::string bind_h = (master_host_ == "localhost") ? "127.0.0.1" : "0.0.0.0";
        int lfd = create_listen_socket(bind_h, master_port_, err);
        if (lfd < 0) return false;
        std::fprintf(stderr, "rocmfpx: distributed coordinator (rank 0/%d) listening on %s:%d...\n",
                     world_size_, bind_h.c_str(), master_port_);
        sock_fd_ = accept_with_timeout(lfd, timeout_ms, peer_ip_, err);
        ::close(lfd);
        if (sock_fd_ < 0) return false;
        tune_tcp_socket(sock_fd_, false);
        std::fprintf(stderr, "rocmfpx: worker rank 1 connected from %s\n", peer_ip_.c_str());
    } else {
        std::fprintf(stderr, "rocmfpx: distributed worker (rank %d/%d) connecting to %s:%d...\n",
                     rank_, world_size_, master_host_.c_str(), master_port_);
        sock_fd_ = connect_with_timeout(master_host_, master_port_, timeout_ms, err);
        if (sock_fd_ < 0) return false;
        peer_ip_ = master_host_;
        tune_tcp_socket(sock_fd_, false);
        std::fprintf(stderr, "rocmfpx: connected to coordinator %s:%d\n", master_host_.c_str(), master_port_);
    }
    return true;
}

bool DistControlPlane::send_exact(const void * data, size_t nbytes) {
    const auto * p = (const uint8_t *) data;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = ::send(sock_fd_, p + done, nbytes - done, MSG_NOSIGNAL);
        if (w > 0) { done += (size_t) w; continue; }
        if (w < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

bool DistControlPlane::recv_exact(void * data, size_t nbytes) {
    auto * p = (uint8_t *) data;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::recv(sock_fd_, p + done, nbytes - done, 0);
        if (r > 0) { done += (size_t) r; continue; }
        if (r < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

bool DistControlPlane::handshake(uint64_t local_free_vram, uint64_t local_total_vram,
                                 int32_t req_tcp_streams, DistPeerInfo & out_info, std::string & err) {
    CtrlHandshake tx{};
    tx.magic          = kCtrlMagic;
    tx.version        = kCtrlVersion;
    tx.rank           = rank_;
    tx.world_size     = world_size_;
    tx.free_vram      = local_free_vram;
    tx.total_vram     = local_total_vram;
    tx.data_port_base = master_port_ + 1;
    tx.n_tcp_streams  = req_tcp_streams;
    if (rank_ == 0) {
        std::random_device rd;
        tx.nonce = ((uint64_t) rd() << 32) ^ (uint64_t) rd() ^ 0x524F434D46505834ull;
        if (tx.nonce == 0) tx.nonce = 0x123456789ABCDEF0ull;
    }

    CtrlHandshake rx{};
    if (rank_ == 0) {
        if (!send_exact(&tx, sizeof(tx)) || !recv_exact(&rx, sizeof(rx))) {
            err = "control-plane handshake I/O failed";
            return false;
        }
    } else {
        if (!recv_exact(&rx, sizeof(rx)) || !send_exact(&tx, sizeof(tx))) {
            err = "control-plane handshake I/O failed";
            return false;
        }
    }
    if (rx.magic != kCtrlMagic || rx.version != kCtrlVersion) {
        err = "control-plane handshake magic/version mismatch";
        return false;
    }
    if (rx.world_size != world_size_ || rx.rank == rank_) {
        err = "control-plane rank/world_size mismatch";
        return false;
    }
    out_info.nonce           = (rank_ == 0) ? tx.nonce : rx.nonce;
    out_info.peer_free_vram  = rx.free_vram;
    out_info.peer_total_vram = rx.total_vram;
    out_info.data_port_base  = (rank_ == 0) ? tx.data_port_base : rx.data_port_base;
    out_info.n_tcp_streams   = (rank_ == 0) ? tx.n_tcp_streams  : rx.n_tcp_streams;
    return true;
}

bool DistControlPlane::establish_tcp_data_sockets(const std::vector<std::string> & endpoints, int n_streams,
                                                  int base_port, int timeout_ms,
                                                  std::vector<int> & out_fds, std::string & err) {
    out_fds.clear();
    const int n = !endpoints.empty() ? (int) endpoints.size() : std::max(1, std::min(8, n_streams));
    out_fds.reserve((size_t) n);

    if (rank_ == 0) {
        std::vector<int> lfds((size_t) n, -1);
        for (int i = 0; i < n; ++i) {
            std::string h = "0.0.0.0";
            int p = base_port + i;
            if ((size_t) i < endpoints.size()) {
                (void) parse_host_port(endpoints[(size_t) i], h, p, base_port + i);
            }
            lfds[(size_t) i] = create_listen_socket(h, p, err);
            if (lfds[(size_t) i] < 0) {
                for (int fd : lfds) if (fd >= 0) ::close(fd);
                return false;
            }
        }
        // Tell rank 1 all data sockets are listening!
        uint64_t ready = 1;
        if (!send_exact(&ready, sizeof(ready))) {
            for (int fd : lfds) ::close(fd);
            err = "failed signaling TCP data listeners ready";
            return false;
        }
        for (int i = 0; i < n; ++i) {
            std::string pip;
            int cfd = accept_with_timeout(lfds[(size_t) i], timeout_ms, pip, err);
            ::close(lfds[(size_t) i]);
            if (cfd < 0) {
                for (int fd : out_fds) ::close(fd);
                out_fds.clear();
                for (int j = i + 1; j < n; ++j) ::close(lfds[(size_t) j]);
                return false;
            }
            tune_tcp_socket(cfd, true);
            out_fds.push_back(cfd);
        }
    } else {
        uint64_t ready = 0;
        if (!recv_exact(&ready, sizeof(ready)) || ready != 1) {
            err = "did not receive TCP data listener ready barrier";
            return false;
        }
        for (int i = 0; i < n; ++i) {
            std::string h = master_host_;
            int p = base_port + i;
            if ((size_t) i < endpoints.size()) {
                (void) parse_host_port(endpoints[(size_t) i], h, p, base_port + i);
            }
            int cfd = connect_with_timeout(h, p, timeout_ms, err);
            if (cfd < 0) {
                for (int fd : out_fds) ::close(fd);
                out_fds.clear();
                return false;
            }
            tune_tcp_socket(cfd, true);
            out_fds.push_back(cfd);
        }
    }
    return true;
}

bool DistControlPlane::send_cmd(const DistCmdHeader & hdr, const void * payload, size_t payload_bytes) {
    if (!send_exact(&hdr, sizeof(hdr))) return false;
    if (payload && payload_bytes > 0) return send_exact(payload, payload_bytes);
    return true;
}

bool DistControlPlane::recv_cmd(DistCmdHeader & hdr) {
    return recv_exact(&hdr, sizeof(hdr));
}

bool DistControlPlane::exchange_u64(uint64_t local_val, uint64_t & peer_val) {
    if (rank_ == 0) {
        return send_exact(&local_val, sizeof(local_val)) && recv_exact(&peer_val, sizeof(peer_val));
    }
    return recv_exact(&peer_val, sizeof(peer_val)) && send_exact(&local_val, sizeof(local_val));
}

} // namespace rocmfpx
