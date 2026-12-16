#pragma once

// ============================================================================================
// Windows/POSIX compatibility layer for the ROCmFPX host code.
//
// This is the ONLY place in the tree where platform #ifdefs should live. Every other
// translation unit uses standard C++ (std::filesystem, std::chrono, std::thread, ...) or
// the small cross-platform helpers declared here.
// ============================================================================================

#if defined(_WIN32)
#  define FPX_WINDOWS 1
#else
#  define FPX_WINDOWS 0
#endif

#if FPX_WINDOWS
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef _CRT_SECURE_NO_WARNINGS
#    define _CRT_SECURE_NO_WARNINGS
#  endif
// winsock2.h MUST precede windows.h.
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#  include <io.h>
#  include <fcntl.h>
#  include <process.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#else
#  include <arpa/inet.h>
#  include <fcntl.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <signal.h>
#  include <sys/mman.h>
#  include <sys/socket.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>

#if FPX_WINDOWS
// MSVC/clang-cl do not provide these POSIX types.
#  ifndef _SSIZE_T_DEFINED
typedef intptr_t ssize_t;
#    define _SSIZE_T_DEFINED
#  endif
#  ifndef _SOCKLEN_T_DEFINED
typedef int socklen_t;
#    define _SOCKLEN_T_DEFINED
#  endif
#endif

namespace fpx {

// ------------------------------------------------------------------------------------------------
// File I/O (CRT fds on both platforms; binary mode is mandatory on Windows)
// ------------------------------------------------------------------------------------------------

using file_t = int;

inline file_t open_read(const char * path) {
#if FPX_WINDOWS
    return ::_open(path, _O_RDONLY | _O_BINARY);
#else
    return ::open(path, O_RDONLY);
#endif
}

// Opens a file with O_DIRECT on Linux (bypassing OS page cache to prevent desktop thrashing on >RAM models).
// Falls back cleanly to standard open_read() if the filesystem does not support O_DIRECT.
inline file_t open_read_direct(const char * path, bool & used_direct) {
    used_direct = false;
#if !FPX_WINDOWS && defined(O_DIRECT)
    file_t fd = ::open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        used_direct = true;
        return fd;
    }
#endif
    return open_read(path);
}

inline void close_file(file_t fd) {
    if (fd < 0) return;
#if FPX_WINDOWS
    (void) ::_close(fd);
#else
    (void) ::close(fd);
#endif
}

inline void * aligned_alloc_bytes(size_t alignment, size_t size) {
    const size_t padded = (size + alignment - 1) & ~(alignment - 1);
#if FPX_WINDOWS
    return ::_aligned_malloc(padded, alignment);
#else
    void * ptr = nullptr;
    if (::posix_memalign(&ptr, alignment, padded) != 0) return nullptr;
    return ptr;
#endif
}

inline void aligned_free_bytes(void * ptr) {
    if (!ptr) return;
#if FPX_WINDOWS
    ::_aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline ssize_t read_some(file_t fd, void * buf, size_t n) {
#if FPX_WINDOWS
    return ::_read(fd, buf, (unsigned int) n);
#else
    return ::read(fd, buf, n);
#endif
}

inline ssize_t write_some(file_t fd, const void * buf, size_t n) {
#if FPX_WINDOWS
    return ::_write(fd, buf, (unsigned int) n);
#else
    return ::write(fd, buf, n);
#endif
}

inline int64_t file_size(file_t fd) {
#if FPX_WINDOWS
    struct _stat64 st {};
    if (::_fstat64(fd, &st) != 0) return -1;
#else
    struct stat st {};
    if (::fstat(fd, &st) != 0) return -1;
#endif
    return (int64_t) st.st_size;
}

// Creates a uniquely named temporary file opened for read/write in binary mode.
// Returns the open fd (or -1) and stores the path; the caller removes the file.
inline file_t make_temp_file(std::string & path) {
#if FPX_WINDOWS
    char tmpdir[MAX_PATH + 1] = {};
    const DWORD n = ::GetTempPathA(MAX_PATH, tmpdir);
    if (n == 0 || n > MAX_PATH) return -1;
    char buf[MAX_PATH + 1] = {};
    std::snprintf(buf, sizeof(buf), "%srocmfpx_tmp_XXXXXX", tmpdir);
    if (::_mktemp_s(buf, sizeof(buf)) != 0) return -1;
    const file_t fd = ::_open(buf, _O_RDWR | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
    if (fd >= 0) path = buf;
    return fd;
#else
    char buf[] = "/tmp/rocmfpx_tmp_XXXXXX";
    const file_t fd = ::mkstemp(buf);
    if (fd >= 0) path = buf;
    return fd;
#endif
}

// Positional read: does not touch the shared file pointer, thread-safe.
inline ssize_t pread_some(file_t fd, void * buf, size_t n, int64_t offset) {
#if FPX_WINDOWS
    // ReadFile with OVERLAPPED offset is the pread equivalent on a synchronous handle.
    HANDLE h = (HANDLE) ::_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED ov {};
    ov.Offset     = (DWORD) (uint64_t) offset;
    ov.OffsetHigh = (DWORD) ((uint64_t) offset >> 32);
    DWORD got = 0;
    if (!::ReadFile(h, buf, (DWORD) n, &got, &ov)) {
        const DWORD e = ::GetLastError();
        if (e == ERROR_HANDLE_EOF) return 0;
        return -1;
    }
    return (ssize_t) got;
#else
    return ::pread(fd, buf, n, (off_t) offset);
#endif
}

// Page-cache hints: a real feature on POSIX, a harmless no-op on Windows.
inline void advise_willneed(file_t fd, int64_t offset, int64_t len) {
#if FPX_WINDOWS
    (void) fd; (void) offset; (void) len;
#else
    (void) ::posix_fadvise(fd, (off_t) offset, (off_t) len, POSIX_FADV_WILLNEED);
#endif
}

inline void advise_dontneed(file_t fd, int64_t offset, int64_t len) {
#if FPX_WINDOWS
    (void) fd; (void) offset; (void) len;
#else
    (void) ::posix_fadvise(fd, (off_t) offset, (off_t) len, POSIX_FADV_DONTNEED);
#endif
}

inline void advise_random(file_t fd) {
#if FPX_WINDOWS
    (void) fd;
#else
    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
}

// ------------------------------------------------------------------------------------------------
// Read-only memory mapping
// ------------------------------------------------------------------------------------------------

inline void * map_read(file_t fd, size_t len) {
#if FPX_WINDOWS
    HANDLE h = (HANDLE) ::_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return nullptr;
    HANDLE m = ::CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) return nullptr;
    void * p = ::MapViewOfFile(m, FILE_MAP_READ, 0, 0, len);
    ::CloseHandle(m);
    return p;
#else
    void * p = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    return (p == MAP_FAILED) ? nullptr : p;
#endif
}

inline void unmap(void * base, size_t len) {
    if (!base) return;
#if FPX_WINDOWS
    (void) len;
    (void) ::UnmapViewOfFile(base);
#else
    (void) ::munmap(base, len);
#endif
}

// ------------------------------------------------------------------------------------------------
// Sockets (Winsock2 on Windows, BSD sockets on POSIX)
// ------------------------------------------------------------------------------------------------

#if FPX_WINDOWS
using sock_t = SOCKET;
#else
using sock_t = int;
#endif

inline bool socket_valid(sock_t s) {
#if FPX_WINDOWS
    return s != INVALID_SOCKET;
#else
    return s >= 0;
#endif
}

inline void socket_close(sock_t s) {
#if FPX_WINDOWS
    (void) ::closesocket(s);
#else
    (void) ::close(s);
#endif
}

// WSAStartup once per process (no-op on POSIX). Must run before any socket call.
inline void socket_init() {
#if FPX_WINDOWS
    static std::once_flag once;
    std::call_once(once, []() {
        WSADATA wsa {};
        (void) ::WSAStartup(MAKEWORD(2, 2), &wsa);
    });
#endif
}

// MSG_NOSIGNAL does not exist on Windows (no SIGPIPE there).
constexpr int k_msg_no_signal =
#if FPX_WINDOWS
    0;
#else
    MSG_NOSIGNAL;
#endif

inline int inet_pton4(const char * src, void * dst) {
#if FPX_WINDOWS
    return ::InetPtonA(AF_INET, src, dst);
#else
    return ::inet_pton(AF_INET, src, dst);
#endif
}

inline const char * inet_ntop4(const void * src, char * dst, size_t n) {
#if FPX_WINDOWS
    return ::InetNtopA(AF_INET, const_cast<void *>(src), dst, (DWORD) n);
#else
    return ::inet_ntop(AF_INET, src, dst, (socklen_t) n);
#endif
}

inline void set_reuseaddr(sock_t s) {
    int one = 1;
#if FPX_WINDOWS
    (void) ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *) &one, sizeof(one));
#else
    (void) ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#endif
}

inline void set_nodelay(sock_t s) {
    int one = 1;
#if FPX_WINDOWS
    (void) ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *) &one, sizeof(one));
#else
    (void) ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#endif
}

// Receive timeout: POSIX takes a timeval, Winsock takes a DWORD of milliseconds.
inline void set_recv_timeout(sock_t s, int ms) {
#if FPX_WINDOWS
    DWORD tv = (DWORD) ms;
    (void) ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *) &tv, sizeof(tv));
#else
    timeval tv {};
    tv.tv_sec  = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    (void) ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
}

// Socket-pair for in-process duplex channels. Windows has no socketpair(2),
// so emulate it with a connected loopback TCP pair.
inline int make_socketpair(sock_t sv[2]) {
    socket_init();
#if FPX_WINDOWS
    sock_t listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (!socket_valid(listener)) return -1;
    sockaddr_in addr {};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
    addr.sin_port        = 0;
    int rc = -1;
    do {
        if (::bind(listener, (const sockaddr *) &addr, sizeof(addr)) != 0) break;
        if (::listen(listener, 1) != 0) break;
        int alen = sizeof(addr);
        if (::getsockname(listener, (sockaddr *) &addr, &alen) != 0) break;
        sock_t client = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (!socket_valid(client)) break;
        if (::connect(client, (const sockaddr *) &addr, sizeof(addr)) != 0) { ::closesocket(client); break; }
        sock_t server = ::accept(listener, nullptr, nullptr);
        if (!socket_valid(server)) { ::closesocket(client); break; }
        sv[0] = client;
        sv[1] = server;
        rc = 0;
    } while (false);
    ::closesocket(listener);
    return rc;
#else
    return ::socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
#endif
}

// ------------------------------------------------------------------------------------------------
// Child processes (fork/exec on POSIX, CreateProcess on Windows)
// ------------------------------------------------------------------------------------------------

struct child_process {
#if FPX_WINDOWS
    PROCESS_INFORMATION pi {};
#else
    long long pid = -1;
#endif
    file_t read_fd = -1; // read end of the child's stdout/stderr pipe, -1 if not captured
};

// A value that can be stored by another thread to later terminate the child.
using process_id = intptr_t;

inline process_id child_id(const child_process & c) {
#if FPX_WINDOWS
    return (process_id) (intptr_t) c.pi.hProcess;
#else
    return (process_id) c.pid;
#endif
}

#if FPX_WINDOWS
// MSVCRT command-line quoting rules (the inverse of CommandLineToArgvW).
inline std::string quote_arg(const std::string & a) {
    if (!a.empty() && a.find_first_of(" \t\"") == std::string::npos) return a;
    std::string out = "\"";
    size_t backslashes = 0;
    for (char ch : a) {
        if (ch == '\\') {
            ++backslashes;
            out.push_back(ch);
        } else if (ch == '"') {
            out.append(backslashes + 1, '\\');
            out.push_back('"');
            backslashes = 0;
        } else {
            out.push_back(ch);
            backslashes = 0;
        }
    }
    out.append(backslashes, '\\');
    out.push_back('"');
    return out;
}
#endif

// Spawn argv[0] (resolved through PATH). mode: capture -> stdout (+stderr when
// merge_stderr) is readable through c.read_fd; discard -> both go to /dev/null.
enum class stdio_mode { capture, discard };

inline bool spawn_child(const std::vector<std::string> & args, stdio_mode mode, bool merge_stderr,
                        child_process & c) {
    if (args.empty()) return false;
#if FPX_WINDOWS
    std::string cmdline;
    for (const auto & a : args) {
        if (!cmdline.empty()) cmdline.push_back(' ');
        cmdline += quote_arg(a);
    }
    SECURITY_ATTRIBUTES sa { sizeof(sa), nullptr, TRUE };
    HANDLE rd = nullptr, wr = nullptr, nul = nullptr;
    if (mode == stdio_mode::capture) {
        if (!::CreatePipe(&rd, &wr, &sa, 0)) return false;
        (void) ::SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    } else {
        nul = ::CreateFileA("NUL", GENERIC_WRITE, FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    }
    STARTUPINFOA si {};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdInput  = ::GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = (mode == stdio_mode::capture) ? wr : nul;
    si.hStdError  = (mode == stdio_mode::capture)
                        ? (merge_stderr ? wr : ::GetStdHandle(STD_ERROR_HANDLE))
                        : nul;
    std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
    mutable_cmd.push_back('\0');
    const BOOL ok = ::CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE,
                                    CREATE_NO_WINDOW, nullptr, nullptr, &si, &c.pi);
    if (wr) ::CloseHandle(wr);
    if (nul) ::CloseHandle(nul);
    if (!ok) {
        if (rd) ::CloseHandle(rd);
        return false;
    }
    if (rd) {
        c.read_fd = ::_open_osfhandle((intptr_t) rd, _O_RDONLY | _O_BINARY);
        if (c.read_fd < 0) ::CloseHandle(rd);
    }
    return true;
#else
    int pfd[2] = { -1, -1 };
    if (mode == stdio_mode::capture && ::pipe(pfd) != 0) return false;
    const pid_t pid = ::fork();
    if (pid < 0) {
        if (pfd[0] >= 0) { ::close(pfd[0]); ::close(pfd[1]); }
        return false;
    }
    if (pid == 0) {
        if (mode == stdio_mode::capture) {
            (void) ::dup2(pfd[1], STDOUT_FILENO);
            if (merge_stderr) (void) ::dup2(pfd[1], STDERR_FILENO);
            ::close(pfd[0]);
            ::close(pfd[1]);
        } else {
            const int devnull = ::open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                (void) ::dup2(devnull, STDOUT_FILENO);
                (void) ::dup2(devnull, STDERR_FILENO);
                ::close(devnull);
            }
        }
        std::vector<char *> argv;
        argv.reserve(args.size() + 1);
        for (const auto & a : args) argv.push_back(const_cast<char *>(a.c_str()));
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }
    c.pid = (long long) pid;
    if (mode == stdio_mode::capture) {
        ::close(pfd[1]);
        c.read_fd = pfd[0];
    }
    return true;
#endif
}

// Non-blocking "is the child still running?" check (WNOHANG equivalent, never reaps).
inline bool child_running(const child_process & c) {
#if FPX_WINDOWS
    return ::WaitForSingleObject(c.pi.hProcess, 0) == WAIT_TIMEOUT;
#else
    if (c.pid <= 0) return false;
    siginfo_t si {};
    // waitid(WNOWAIT) peeks without reaping so child_wait() can still collect the exit status.
    // (Note: Linux waitpid(2) rejects WNOWAIT with EINVAL; waitid(2) is the POSIX-standard API.)
    if (::waitid(P_PID, (id_t) c.pid, &si, WEXITED | WNOHANG | WNOWAIT) != 0) return false;
    return si.si_pid == 0;
#endif
}

// Blocking wait. Returns the exit code (-1 when unavailable) and releases handles.
inline int child_wait(child_process & c) {
    int code = -1;
#if FPX_WINDOWS
    (void) ::WaitForSingleObject(c.pi.hProcess, INFINITE);
    DWORD ec = 1;
    if (::GetExitCodeProcess(c.pi.hProcess, &ec)) code = (int) ec;
    ::CloseHandle(c.pi.hProcess);
    ::CloseHandle(c.pi.hThread);
    c.pi.hProcess = nullptr;
    c.pi.hThread  = nullptr;
#else
    int status = 0;
    if (::waitpid((pid_t) c.pid, &status, 0) >= 0) {
        code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }
#endif
    if (c.read_fd >= 0) {
        close_file(c.read_fd);
        c.read_fd = -1;
    }
    return code;
}

inline void terminate_process(process_id id) {
    if (id == 0) return;
#if FPX_WINDOWS
    (void) ::TerminateProcess((HANDLE) (intptr_t) id, 1);
#else
    if (id <= 0) return;
    (void) ::kill((pid_t) id, SIGTERM);
#endif
}

// ------------------------------------------------------------------------------------------------
// Signals / console control
// ------------------------------------------------------------------------------------------------

// Install a handler for Ctrl+C / SIGINT / SIGTERM that calls `handler`, and ignore
// SIGPIPE on POSIX (writes to closed sockets then fail with EPIPE instead of killing
// the process; Windows has no SIGPIPE).
inline void install_stop_handler(void (*handler)()) {
    static void (*volatile s_handler)() = nullptr;
    s_handler = handler;
#if FPX_WINDOWS
    static std::once_flag once;
    std::call_once(once, []() {
        (void) ::SetConsoleCtrlHandler(
            [](DWORD) -> BOOL {
                if (s_handler) s_handler();
                return TRUE;
            },
            TRUE);
    });
#else
    (void) ::signal(SIGPIPE, SIG_IGN);
    (void) ::signal(SIGINT, [](int) { s_handler(); });
    (void) ::signal(SIGTERM, [](int) { s_handler(); });
#endif
}

// ------------------------------------------------------------------------------------------------
// Misc
// ------------------------------------------------------------------------------------------------

// Thread-safe conversion of a time_t to local calendar time.
inline std::tm localtime_local(std::time_t t) {
    std::tm out {};
#if FPX_WINDOWS
    (void) ::localtime_s(&out, &t);
#else
    (void) ::localtime_r(&t, &out);
#endif
    return out;
}

// Absolute path of the running executable (replaces readlink("/proc/self/exe")).
inline std::string executable_path() {
#if FPX_WINDOWS
    char buf[MAX_PATH * 4] = {};
    const DWORD n = ::GetModuleFileNameA(nullptr, buf, sizeof(buf));
    return (n > 0 && n < sizeof(buf)) ? std::string(buf, n) : std::string();
#else
    char buf[4096] = {};
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    return n > 0 ? std::string(buf, (size_t) n) : std::string();
#endif
}

} // namespace fpx
