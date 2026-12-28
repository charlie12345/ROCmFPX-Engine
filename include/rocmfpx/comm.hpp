#pragma once

#include "usb4.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if ROCMFPX_HAS_RCCL
#include <rccl/rccl.h>
#endif

namespace rocmfpx {

enum class CommDtype : uint8_t {
    F32  = 0,
    BF16 = 1,
    F16  = 2,
};

// Multi-GPU & Multi-Node (Dual-USB4 / TCP) collective communicator.
// Supports 1-GPU no-op, local multi-GPU RCCL + PCIe P2P, and 2-node Dual-USB4 (/dev/tbstream* or TCP) TP!
class CommGroup {
public:
    CommGroup() = default;
    ~CommGroup();

    bool init(const std::vector<int> & device_ids);
    bool init_distributed(int local_device_id, const DistConfig & dist);
    void destroy();

    int  world_size() const { return world_size_; }
    int  local_size() const { return (int) device_ids_.size(); }
    int  global_rank(int local_r = 0) const { return is_usb4_dist_ ? dist_rank_ : local_r; }
    bool is_distributed() const { return world_size_ > 1; }
    bool is_usb4_distributed() const { return is_usb4_dist_; }
    bool p2p_enabled() const { return p2p_enabled_; }
    bool bf16_wire() const { return usb4_bf16_wire_; }
    int  device_id(int local_r) const { return device_ids_[local_r]; }

    Usb4Channel &       usb4() { return usb4_; }
    const Usb4Channel & usb4() const { return usb4_; }
    DistControlPlane &       ctrl() { return ctrl_; }
    const DistControlPlane & ctrl() const { return ctrl_; }
    const DistPeerInfo &     peer_info() const { return peer_info_; }
    std::string              transport_desc() const;

    // In-place AllReduce-Sum across all ranks (each local rank supplies its device pointer & stream).
    bool all_reduce_sum(const std::vector<void *> & bufs,
                        size_t count,
                        CommDtype dtype,
                        const std::vector<hipStream_t> & streams) const;

    // Split async Dual-USB4 AllReduce for Dual-Batch Overlap (returns false if not USB4 or > slot_capacity).
    bool all_reduce_sum_begin(void * buf, size_t count, CommDtype dtype, hipStream_t stream) const;
    bool all_reduce_sum_finish(void * buf, size_t count, CommDtype dtype, hipStream_t stream) const;

    // ReduceScatter-Sum across all ranks (each rank supplies W*recv_count in send_bufs, gets recv_count in recv_bufs).
    bool reduce_scatter_sum(const std::vector<const void *> & send_bufs,
                            const std::vector<void *> & recv_bufs,
                            size_t recv_count,
                            CommDtype dtype,
                            const std::vector<hipStream_t> & streams) const;

    // AllGather across all ranks (each rank supplies send_count in send_bufs, gets W*send_count in recv_bufs).
    bool all_gather(const std::vector<const void *> & send_bufs,
                    const std::vector<void *> & recv_bufs,
                    size_t send_count,
                    CommDtype dtype,
                    const std::vector<hipStream_t> & streams) const;

    // Broadcast from root rank to all ranks.
    bool broadcast(const std::vector<void *> & bufs,
                   size_t count,
                   CommDtype dtype,
                   int root_rank,
                   const std::vector<hipStream_t> & streams) const;

    // Point-to-point copy for pipeline / layer-parallel handoff between adjacent GPUs.
    bool send_p2p(int src_rank, const void * src_ptr,
                  int dst_rank, void * dst_ptr,
                  size_t nbytes, hipStream_t stream) const;

private:
    std::vector<int> device_ids_;
    int              world_size_     = 0;
    int              dist_rank_      = 0;
    bool             is_usb4_dist_   = false;
    bool             p2p_enabled_    = false;
    bool             usb4_bf16_wire_ = true;
    mutable Usb4Channel      usb4_;
    mutable DistControlPlane ctrl_;
    DistPeerInfo             peer_info_;
#if ROCMFPX_HAS_RCCL
    std::vector<ncclComm_t> comms_;
#endif
};

} // namespace rocmfpx
