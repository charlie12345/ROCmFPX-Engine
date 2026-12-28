#include "win_compat.h"

#include "rocmfpx/usb4.hpp"

#include <cstdio>
#include <utility>

// ============================================================================================
// Windows stub for the Dual-USB4 distributed transport.
//
// src/usb4.cpp is POSIX-only (thunderbolt_stream character devices, readv/writev, poll,
// coherent host mappings, posix_fadvise). The Windows port targets single-GPU serving, so
// this file satisfies the usb4.hpp interface instead of doing any I/O: every entry point
// reports "not available". comm.cpp / engine.cpp only call into this code when distributed
// mode is requested (--usb4 / --dist-*), which therefore fails cleanly on Windows.
//
// CMake selects usb4.cpp on POSIX and this file on Windows.
// ============================================================================================

namespace rocmfpx {

namespace {

constexpr const char * kUnavailable =
    "Dual-USB4 distributed transport is not available in this Windows build";

void report_unavailable(const char * where) {
    std::fprintf(stderr, "rocmfpx: %s (%s)\n", kUnavailable, where);
}

} // namespace

std::vector<std::string> discover_tbstream_devices() {
    // /dev/tbstream* is a Linux-only device family.
    return {};
}

uint32_t usb4_crc32c(const void * data, size_t n, uint32_t seed) {
    // Castagnoli CRC-32C, reflected polynomial 0x82F63B78 (software table-less variant).
    uint32_t crc = ~seed;
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0x82F63B78u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

// ------------------------------------------------------------------------------------------------
// Usb4StreamGroup
// ------------------------------------------------------------------------------------------------

// The header only forward-declares the nested worker type; the real one lives in usb4.cpp.
// Define an empty one so the class destructor can instantiate its member vector.
struct Usb4StreamGroup::Worker {};

Usb4StreamGroup::Usb4StreamGroup() = default;
Usb4StreamGroup::~Usb4StreamGroup() = default;

bool Usb4StreamGroup::open_devices(const std::vector<std::string> &, int, int, std::string & err) {
    err = kUnavailable;
    return false;
}

bool Usb4StreamGroup::adopt_fds(std::vector<int> fds, int, bool, std::string & err) {
    for (int fd : fds) fpx::socket_close(fd);
    err = kUnavailable;
    return false;
}

bool Usb4StreamGroup::pair(uint64_t, int, std::string & err) {
    err = kUnavailable;
    return false;
}

bool Usb4StreamGroup::exchange(const void *, void *, size_t, uint64_t, int, std::string & err) {
    err = kUnavailable;
    return false;
}

bool Usb4StreamGroup::send(const void *, size_t, uint64_t, int, std::string & err) {
    err = kUnavailable;
    return false;
}

bool Usb4StreamGroup::recv(void *, size_t, uint64_t, int, std::string & err) {
    err = kUnavailable;
    return false;
}

bool Usb4StreamGroup::goodbye(int) {
    return true;
}

void Usb4StreamGroup::close_all() {}

Usb4Stats Usb4StreamGroup::stats() const {
    return Usb4Stats{};
}

std::string Usb4StreamGroup::describe() const {
    return "USB4 (unavailable on Windows)";
}

// ------------------------------------------------------------------------------------------------
// Usb4Channel
// ------------------------------------------------------------------------------------------------

Usb4Channel::Usb4Channel() = default;
Usb4Channel::~Usb4Channel() = default;

bool Usb4Channel::init_devices(const std::vector<std::string> &, int, int, size_t, int, uint64_t,
                              std::string & err) {
    report_unavailable("Usb4Channel::init_devices");
    err = kUnavailable;
    return false;
}

bool Usb4Channel::init_fds(std::vector<int> fds, bool, int, int, size_t, int, uint64_t,
                          std::string & err) {
    for (int fd : fds) fpx::socket_close(fd);
    report_unavailable("Usb4Channel::init_fds");
    err = kUnavailable;
    return false;
}

void Usb4Channel::shutdown() {
    ready_ = false;
}

bool Usb4Channel::all_reduce_sum(void *, size_t, Usb4Dtype, bool, hipStream_t) {
    return false;
}

bool Usb4Channel::all_reduce_sum_begin(void *, size_t, Usb4Dtype, bool, hipStream_t) {
    return false;
}

bool Usb4Channel::all_reduce_sum_finish(void *, size_t, Usb4Dtype, bool, hipStream_t) {
    return false;
}

bool Usb4Channel::swap_bytes(const void *, void *, size_t, hipStream_t) {
    return false;
}

bool Usb4Channel::send_dev(const void *, size_t, hipStream_t) {
    return false;
}

bool Usb4Channel::recv_dev(void *, size_t, hipStream_t) {
    return false;
}

bool Usb4Channel::fused_hc_combine_norm_q8(void *, const float *, float *, const float *,
                                          const float *, float *, int, int, int, float, bool,
                                          hipStream_t) {
    return false;
}

bool Usb4Channel::quiesce(int) {
    return true;
}

bool Usb4Channel::host_send(const void *, size_t, std::string & err) {
    err = kUnavailable;
    return false;
}

bool Usb4Channel::host_recv(void *, size_t, std::string & err) {
    err = kUnavailable;
    return false;
}

bool Usb4Channel::sync_file_send(const std::string &, std::string & err) {
    err = kUnavailable;
    return false;
}

bool Usb4Channel::sync_file_recv(const std::string &, std::string & err) {
    err = kUnavailable;
    return false;
}

bool Usb4Channel::is_healthy() const {
    return false;
}

std::string Usb4Channel::last_error() const {
    std::lock_guard<std::mutex> lk(err_mtx_);
    return error_.empty() ? std::string(kUnavailable) : error_;
}

// ------------------------------------------------------------------------------------------------
// DistControlPlane
// ------------------------------------------------------------------------------------------------

DistControlPlane::~DistControlPlane() = default;

bool DistControlPlane::connect(int, int, const std::string &, int, std::string & err) {
    report_unavailable("DistControlPlane::connect");
    err = kUnavailable;
    return false;
}

void DistControlPlane::close() {}

bool DistControlPlane::handshake(uint64_t, uint64_t, int32_t, DistPeerInfo &, std::string & err) {
    err = kUnavailable;
    return false;
}

bool DistControlPlane::establish_tcp_data_sockets(const std::vector<std::string> &, int, int, int,
                                                 std::vector<int> &, std::string & err) {
    err = kUnavailable;
    return false;
}

bool DistControlPlane::send_exact(const void *, size_t) {
    return false;
}

bool DistControlPlane::recv_exact(void *, size_t) {
    return false;
}

bool DistControlPlane::send_cmd(const DistCmdHeader &, const void *, size_t) {
    return false;
}

bool DistControlPlane::recv_cmd(DistCmdHeader &) {
    return false;
}

bool DistControlPlane::exchange_u64(uint64_t, uint64_t &) {
    return false;
}

} // namespace rocmfpx
