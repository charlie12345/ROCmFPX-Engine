#include "rocmfpx/comm.hpp"

#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace rocmfpx {

namespace {

#if ROCMFPX_HAS_RCCL
ncclDataType_t to_nccl_dtype(CommDtype dt) {
    switch (dt) {
        case CommDtype::F32:  return ncclFloat32;
        case CommDtype::BF16: return ncclBfloat16;
        case CommDtype::F16:  return ncclFloat16;
        default:              return ncclFloat32;
    }
}
#endif

Usb4Dtype to_usb4_dtype(CommDtype dt) {
    switch (dt) {
        case CommDtype::F32:  return Usb4Dtype::F32;
        case CommDtype::BF16: return Usb4Dtype::BF16;
        case CommDtype::F16:  return Usb4Dtype::F16;
        default:              return Usb4Dtype::F32;
    }
}

size_t comm_dtype_bytes(CommDtype dt) {
    return (dt == CommDtype::F32) ? 4 : 2;
}

std::vector<std::string> split_csv(const std::string & s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

} // namespace

CommGroup::~CommGroup() {
    destroy();
}

bool CommGroup::init(const std::vector<int> & device_ids) {
    destroy();
    device_ids_   = device_ids;
    world_size_   = (int) device_ids_.size();
    dist_rank_    = 0;
    is_usb4_dist_ = false;
    if (device_ids_.empty()) return false;
    if (device_ids_.size() == 1) {
        p2p_enabled_ = false;
        return true;
    }

    // Enable peer-to-peer DMA where supported across AMD GPUs.
    p2p_enabled_ = true;
    for (size_t i = 0; i < device_ids_.size(); ++i) {
        (void) hipSetDevice(device_ids_[i]);
        for (size_t j = 0; j < device_ids_.size(); ++j) {
            if (i == j) continue;
            int can = 0;
            (void) hipDeviceCanAccessPeer(&can, device_ids_[i], device_ids_[j]);
            if (can) {
                hipError_t err = hipDeviceEnablePeerAccess(device_ids_[j], 0);
                if (err != hipSuccess && err != hipErrorPeerAccessAlreadyEnabled) {
                    p2p_enabled_ = false;
                }
            } else {
                p2p_enabled_ = false;
            }
        }
    }

#if ROCMFPX_HAS_RCCL
    comms_.resize(device_ids_.size(), nullptr);
    ncclResult_t res = ncclCommInitAll(comms_.data(), (int) device_ids_.size(), device_ids_.data());
    if (res != ncclSuccess) {
        std::fprintf(stderr, "rocmfpx: ncclCommInitAll failed: %s\n", ncclGetErrorString(res));
        comms_.clear();
        return false;
    }
    return true;
#else
    std::fprintf(stderr, "rocmfpx: multi-GPU requested but RCCL is not compiled in\n");
    return false;
#endif
}

bool CommGroup::init_distributed(int local_device_id, const DistConfig & dist) {
    destroy();
    if (dist.world_size != 2 || (dist.rank != 0 && dist.rank != 1)) {
        std::fprintf(stderr, "rocmfpx: Dual-USB4 distributed mode currently supports world_size=2 (rank 0 or 1)\n");
        return false;
    }
    if (dist.master_addr.empty()) {
        std::fprintf(stderr, "rocmfpx: --dist-master <host:port> is required for distributed mode\n");
        return false;
    }

    device_ids_     = { local_device_id };
    world_size_     = dist.world_size;
    dist_rank_      = dist.rank;
    is_usb4_dist_   = true;
    p2p_enabled_    = false;
    usb4_bf16_wire_ = dist.bf16_wire;

    if (hipSetDevice(local_device_id) != hipSuccess) {
        std::fprintf(stderr, "rocmfpx: hipSetDevice(%d) failed\n", local_device_id);
        destroy();
        return false;
    }
    size_t free_b = 0, tot_b = 0;
    (void) hipMemGetInfo(&free_b, &tot_b);

    // Parse --usb4 spec:
    //   "auto" or "" -> auto-discover /dev/tbstream* (Linux 7.2+), else fallback to tcp:4
    //   "/dev/tbstream0,/dev/tbstream1,..." -> explicit mainline thunderbolt_stream devices
    //   "tcp" or "tcp:N" -> N parallel TCP streams on master_port+1..+N
    //   "tcp://ip0:p0,ip1:p1" or "ip0:p0,ip1:p1" -> explicit Dual-USB4 IP-over-Thunderbolt endpoints
    std::vector<std::string> tb_paths;
    std::vector<std::string> tcp_endpoints;
    int req_tcp_streams = 4;
    const std::string spec = dist.usb4_spec.empty() ? "auto" : dist.usb4_spec;
    if (spec == "auto") {
        tb_paths = discover_tbstream_devices();
        if (tb_paths.empty()) {
            std::fprintf(stderr, "rocmfpx: no /dev/tbstream* found; using 4-stream TCP USB4/LAN fallback\n");
            req_tcp_streams = 4;
        }
    } else if (spec.rfind("/dev/", 0) == 0) {
        tb_paths = split_csv(spec);
    } else if (spec == "tcp") {
        req_tcp_streams = 4;
    } else if (spec.rfind("tcp:", 0) == 0 && spec.rfind("tcp://", 0) != 0) {
        req_tcp_streams = std::max(1, std::min(8, std::atoi(spec.c_str() + 4)));
    } else {
        tcp_endpoints   = split_csv(spec);
        req_tcp_streams = (int) tcp_endpoints.size();
    }

    std::string err;
    if (!ctrl_.connect(dist.rank, dist.world_size, dist.master_addr, dist.timeout_ms, err)) {
        std::fprintf(stderr, "rocmfpx: distributed control connect failed: %s\n", err.c_str());
        destroy();
        return false;
    }
    if (!ctrl_.handshake((uint64_t) free_b, (uint64_t) tot_b,
                         tb_paths.empty() ? req_tcp_streams : 0, peer_info_, err)) {
        std::fprintf(stderr, "rocmfpx: distributed handshake failed: %s\n", err.c_str());
        destroy();
        return false;
    }

    const size_t slot_cap = std::max<size_t>(4ull, dist.ring_cap_mb) * 1024ull * 1024ull;
    if (!tb_paths.empty()) {
        std::fprintf(stderr, "rocmfpx: opening %zu USB4 /dev/tbstream* channels (rank %d, ring=%zu MiB, wire=%s)...\n",
                     tb_paths.size(), dist.rank, dist.ring_cap_mb, usb4_bf16_wire_ ? "BF16" : "F32");
        if (!usb4_.init_devices(tb_paths, local_device_id, dist.rank, slot_cap,
                                dist.timeout_ms, peer_info_.nonce, err)) {
            std::fprintf(stderr, "rocmfpx: USB4 tbstream init failed: %s\n", err.c_str());
            destroy();
            return false;
        }
    } else {
        const int n_tcp = std::max(1, peer_info_.n_tcp_streams > 0 ? peer_info_.n_tcp_streams : req_tcp_streams);
        std::vector<int> data_fds;
        if (!ctrl_.establish_tcp_data_sockets(tcp_endpoints, n_tcp, peer_info_.data_port_base,
                                              dist.timeout_ms, data_fds, err)) {
            std::fprintf(stderr, "rocmfpx: USB4 TCP data-plane setup failed: %s\n", err.c_str());
            destroy();
            return false;
        }
        std::fprintf(stderr, "rocmfpx: paired %zu-channel TCP USB4 data plane (rank %d, ring=%zu MiB, wire=%s)\n",
                     data_fds.size(), dist.rank, dist.ring_cap_mb, usb4_bf16_wire_ ? "BF16" : "F32");
        if (!usb4_.init_fds(std::move(data_fds), true, local_device_id, dist.rank, slot_cap,
                            dist.timeout_ms, peer_info_.nonce, err)) {
            std::fprintf(stderr, "rocmfpx: USB4 TCP channel init failed: %s\n", err.c_str());
            destroy();
            return false;
        }
    }
    return true;
}

void CommGroup::destroy() {
    if (is_usb4_dist_) {
        usb4_.shutdown();
        ctrl_.close();
        is_usb4_dist_ = false;
    }
#if ROCMFPX_HAS_RCCL
    for (auto & c : comms_) {
        if (c) {
            (void) ncclCommDestroy(c);
            c = nullptr;
        }
    }
    comms_.clear();
#endif
    device_ids_.clear();
    world_size_  = 0;
    dist_rank_   = 0;
    p2p_enabled_ = false;
}

std::string CommGroup::transport_desc() const {
    if (is_usb4_dist_) return usb4_.describe();
    if (world_size_ > 1) return "RCCL";
    return "OFF";
}

bool CommGroup::all_reduce_sum(const std::vector<void *> & bufs,
                               size_t count,
                               CommDtype dtype,
                               const std::vector<hipStream_t> & streams) const {
    if (world_size_ <= 1 || count == 0) return true;
    if (is_usb4_dist_) {
        return usb4_.all_reduce_sum(bufs[0], count, to_usb4_dtype(dtype), usb4_bf16_wire_, streams[0]);
    }
#if ROCMFPX_HAS_RCCL
    const ncclDataType_t dt = to_nccl_dtype(dtype);
    ncclGroupStart();
    for (size_t r = 0; r < comms_.size(); ++r) {
        ncclResult_t res = ncclAllReduce(bufs[r], bufs[r], count, dt, ncclSum, comms_[r], streams[r]);
        if (res != ncclSuccess) {
            ncclGroupEnd();
            std::fprintf(stderr, "rocmfpx: ncclAllReduce rank %zu failed: %s\n", r, ncclGetErrorString(res));
            return false;
        }
    }
    ncclResult_t gres = ncclGroupEnd();
    return gres == ncclSuccess;
#else
    (void) bufs; (void) count; (void) dtype; (void) streams;
    return false;
#endif
}

bool CommGroup::all_reduce_sum_begin(void * buf, size_t count, CommDtype dtype, hipStream_t stream) const {
    if (!is_usb4_dist_ || world_size_ <= 1 || count == 0) return false;
    return usb4_.all_reduce_sum_begin(buf, count, to_usb4_dtype(dtype), usb4_bf16_wire_, stream);
}

bool CommGroup::all_reduce_sum_finish(void * buf, size_t count, CommDtype dtype, hipStream_t stream) const {
    if (!is_usb4_dist_ || world_size_ <= 1 || count == 0) return false;
    return usb4_.all_reduce_sum_finish(buf, count, to_usb4_dtype(dtype), usb4_bf16_wire_, stream);
}

bool CommGroup::reduce_scatter_sum(const std::vector<const void *> & send_bufs,
                                   const std::vector<void *> & recv_bufs,
                                   size_t recv_count,
                                   CommDtype dtype,
                                   const std::vector<hipStream_t> & streams) const {
    if (world_size_ <= 1 || recv_count == 0) return true;
    if (is_usb4_dist_) {
        // 2-rank ReduceScatter over USB4: copy local slice, swap peer slice, sum!
        const size_t eb = comm_dtype_bytes(dtype);
        const size_t chunk_b = recv_count * eb;
        const uint8_t * s0 = (const uint8_t *) send_bufs[0];
        const uint8_t * local_part = s0 + (size_t) dist_rank_ * chunk_b;
        const uint8_t * peer_part  = s0 + (size_t) (1 - dist_rank_) * chunk_b;
        if (hipMemcpyAsync(recv_bufs[0], local_part, chunk_b, hipMemcpyDeviceToDevice, streams[0]) != hipSuccess) {
            return false;
        }
        launch_usb4_post_copy(peer_part, usb4_.ctl_dev(), usb4_.dev_state(), usb4_.tx_dev(),
                              usb4_.slot_stride(), chunk_b, (uint32_t) Usb4OpKind::EXCHANGE, false, streams[0]);
        launch_usb4_wait_and_sum(recv_bufs[0], recv_bufs[0], usb4_.ctl_dev(), usb4_.dev_state(),
                                 usb4_.rx_dev(), usb4_.slot_stride(), recv_count, to_usb4_dtype(dtype),
                                 false, usb4_.timeout_ticks(), streams[0]);
        return true;
    }
#if ROCMFPX_HAS_RCCL
    const ncclDataType_t dt = to_nccl_dtype(dtype);
    ncclGroupStart();
    for (size_t r = 0; r < comms_.size(); ++r) {
        ncclResult_t res = ncclReduceScatter(send_bufs[r], recv_bufs[r], recv_count, dt, ncclSum, comms_[r], streams[r]);
        if (res != ncclSuccess) {
            ncclGroupEnd();
            std::fprintf(stderr, "rocmfpx: ncclReduceScatter rank %zu failed: %s\n", r, ncclGetErrorString(res));
            return false;
        }
    }
    return ncclGroupEnd() == ncclSuccess;
#else
    (void) send_bufs; (void) recv_bufs; (void) recv_count; (void) dtype; (void) streams;
    return false;
#endif
}

bool CommGroup::all_gather(const std::vector<const void *> & send_bufs,
                           const std::vector<void *> & recv_bufs,
                           size_t send_count,
                           CommDtype dtype,
                           const std::vector<hipStream_t> & streams) const {
    if (world_size_ <= 1 || send_count == 0) return true;
    if (is_usb4_dist_) {
        const size_t chunk_b = send_count * comm_dtype_bytes(dtype);
        uint8_t * dst_local = (uint8_t *) recv_bufs[0] + (size_t) dist_rank_ * chunk_b;
        uint8_t * dst_peer  = (uint8_t *) recv_bufs[0] + (size_t) (1 - dist_rank_) * chunk_b;
        if (dst_local != send_bufs[0]) {
            if (hipMemcpyAsync(dst_local, send_bufs[0], chunk_b, hipMemcpyDeviceToDevice, streams[0]) != hipSuccess) {
                return false;
            }
        }
        return usb4_.swap_bytes(send_bufs[0], dst_peer, chunk_b, streams[0]);
    }
#if ROCMFPX_HAS_RCCL
    const ncclDataType_t dt = to_nccl_dtype(dtype);
    ncclGroupStart();
    for (size_t r = 0; r < comms_.size(); ++r) {
        ncclResult_t res = ncclAllGather(send_bufs[r], recv_bufs[r], send_count, dt, comms_[r], streams[r]);
        if (res != ncclSuccess) {
            ncclGroupEnd();
            std::fprintf(stderr, "rocmfpx: ncclAllGather rank %zu failed: %s\n", r, ncclGetErrorString(res));
            return false;
        }
    }
    return ncclGroupEnd() == ncclSuccess;
#else
    (void) send_bufs; (void) recv_bufs; (void) send_count; (void) dtype; (void) streams;
    return false;
#endif
}

bool CommGroup::broadcast(const std::vector<void *> & bufs,
                          size_t count,
                          CommDtype dtype,
                          int root_rank,
                          const std::vector<hipStream_t> & streams) const {
    if (world_size_ <= 1 || count == 0) return true;
    if (is_usb4_dist_) {
        const size_t nbytes = count * comm_dtype_bytes(dtype);
        if (dist_rank_ == root_rank) return usb4_.send_dev(bufs[0], nbytes, streams[0]);
        return usb4_.recv_dev(bufs[0], nbytes, streams[0]);
    }
#if ROCMFPX_HAS_RCCL
    const ncclDataType_t dt = to_nccl_dtype(dtype);
    ncclGroupStart();
    for (size_t r = 0; r < comms_.size(); ++r) {
        ncclResult_t res = ncclBroadcast(bufs[r], bufs[r], count, dt, root_rank, comms_[r], streams[r]);
        if (res != ncclSuccess) {
            ncclGroupEnd();
            return false;
        }
    }
    return ncclGroupEnd() == ncclSuccess;
#else
    (void) bufs; (void) count; (void) dtype; (void) root_rank; (void) streams;
    return false;
#endif
}

bool CommGroup::send_p2p(int src_rank, const void * src_ptr,
                         int dst_rank, void * dst_ptr,
                         size_t nbytes, hipStream_t stream) const {
    if (nbytes == 0) return true;
    if (is_usb4_dist_) {
        if (dist_rank_ == src_rank) return usb4_.send_dev(src_ptr, nbytes, stream);
        if (dist_rank_ == dst_rank) return usb4_.recv_dev(dst_ptr, nbytes, stream);
        return true;
    }
    const int src_dev = device_ids_[src_rank];
    const int dst_dev = device_ids_[dst_rank];
    if (src_dev == dst_dev) {
        return hipMemcpyAsync(dst_ptr, src_ptr, nbytes, hipMemcpyDeviceToDevice, stream) == hipSuccess;
    }
    return hipMemcpyPeerAsync(dst_ptr, dst_dev, src_ptr, src_dev, nbytes, stream) == hipSuccess;
}

} // namespace rocmfpx
