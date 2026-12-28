#pragma once

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rocmfpx {

// Wire dtype for GPU-driven Dual-USB4 collectives.
enum class Usb4Dtype : int {
    BF16 = 0,
    F16  = 1,
    F32  = 2,
    I8   = 3,
};

enum class Usb4OpKind : uint32_t {
    EXCHANGE = 1, // Bidirectional swap (AllReduce / AllGather)
    SEND     = 2, // One-way push to peer
    RECV     = 3, // One-way pull from peer
};

// Cache-line-isolated coherent host control page shared by GPU kernels and USB4 progress thread.
struct alignas(64) Usb4HostCtl {
    uint64_t tx_seq;        // GPU -> CPU: latest published sequence number
    uint64_t pad0[7];
    uint64_t rx_seq;        // CPU -> GPU: latest completed sequence number
    uint64_t pad1[7];
    uint64_t op_bytes[2];   // GPU -> CPU: payload bytes for slot = seq & 1
    uint64_t op_kind[2];    // GPU -> CPU: Usb4OpKind for slot = seq & 1
    uint64_t pad2[4];
    uint64_t abort_flag;    // CPU -> GPU: non-zero aborts any spinning GPU wait kernel
    uint64_t pad3[7];
    uint64_t gpu_timeout;   // GPU -> CPU: non-zero if a GPU finish kernel timed out
    uint64_t pad4[7];
};
static_assert(sizeof(Usb4HostCtl) == 320, "Usb4HostCtl layout");

// Device-resident monotonic state updated exclusively by GPU kernels (HIP-Graph replay safe!).
struct Usb4DevState {
    uint64_t seq;
    uint32_t blocks_done;
    uint32_t error;
    uint64_t gate;          // Block 0 publishes completed rx_seq here; other blocks poll L2 cache
};

struct Usb4Stats {
    uint64_t exchanges    = 0;
    uint64_t sends        = 0;
    uint64_t recvs        = 0;
    uint64_t tx_bytes     = 0;
    uint64_t rx_bytes     = 0;
    uint64_t host_bytes   = 0;
};

// Configuration for multi-node distributed Dual-USB4 / TCP Tensor Parallelism.
struct DistConfig {
    int                      rank        = 0;     // Global rank (0 = coordinator, 1 = worker)
    int                      world_size  = 1;     // Total distributed ranks (1 = local only, 2 = USB4 pair)
    std::string              master_addr;         // Control-plane "host:port" (e.g. 192.168.1.10:29500)
    std::string              usb4_spec;           // "auto" | "/dev/tbstream0,..." | "tcp" | "tcp:4" | "tcp://ip0:p0,ip1:p1"
    bool                     is_worker   = false; // Headless worker loop on rank > 0
    bool                     sync_model  = false; // Stream missing model file over USB4 host-direct on startup
    bool                     bf16_wire   = true;  // Compress F32 activations to BF16 on USB4 wire (2x faster!)
    size_t                   ring_cap_mb = 32;    // Per-slot coherent ring capacity in MiB (default 32 MiB)
    int                      timeout_ms  = 30000; // Open / handshake / op timeout
};

// Discover mainline Linux 7.2+ /dev/tbstream* devices sorted numerically.
std::vector<std::string> discover_tbstream_devices();

// Castagnoli CRC-32C for optional wire verification and bulk file sync checks.
uint32_t usb4_crc32c(const void * data, size_t n, uint32_t seed = 0);

// Multi-stream nonblocking framing transport over /dev/tbstream* OR parallel TCP sockets / socketpairs.
class Usb4StreamGroup {
public:
    Usb4StreamGroup();
    ~Usb4StreamGroup();

    Usb4StreamGroup(const Usb4StreamGroup &) = delete;
    Usb4StreamGroup & operator=(const Usb4StreamGroup &) = delete;

    bool open_devices(const std::vector<std::string> & paths, int rank, int open_timeout_ms, std::string & err);
    bool adopt_fds(std::vector<int> fds, int rank, bool is_tcp_socket, std::string & err);

    // Pair channels across rank 0 & rank 1 using control-plane nonce (reorders rank 1 fds to match rank 0).
    bool pair(uint64_t nonce, int timeout_ms, std::string & err);

    // Bidirectional striped exchange (tx -> peer, peer -> rx), one-way send, or one-way recv.
    bool exchange(const void * tx, void * rx, size_t bytes, uint64_t seq, int timeout_ms, std::string & err);
    bool send(const void * tx, size_t bytes, uint64_t seq, int timeout_ms, std::string & err);
    bool recv(void * rx, size_t bytes, uint64_t seq, int timeout_ms, std::string & err);

    // Clean goodbye barrier so kernel tbstream / TCP buffers drain without errors.
    bool goodbye(int timeout_ms);
    void close_all();

    int         rank() const { return rank_; }
    size_t      num_streams() const { return fds_.size(); }
    bool        is_open() const { return !fds_.empty(); }
    bool        is_tbstream() const { return is_tbstream_; }
    Usb4Stats   stats() const;
    std::string describe() const;

private:
    struct FramePart;
    struct Worker;

    void start_workers();
    void stop_workers();
    bool run_parts(std::vector<FramePart> & parts, int timeout_ms, std::string & err);
    bool drive_range(FramePart * parts, size_t count, int timeout_ms, std::string & err);

    std::vector<std::string> paths_;
    std::vector<int>         fds_;
    std::vector<std::unique_ptr<Worker>> workers_;
    int                      rank_         = 0;
    bool                     is_tbstream_  = false;
    bool                     paired_       = false;
    bool                     said_bye_     = false;
    size_t                   min_part_     = 8192;
    size_t                   thread_min_   = 32768;
    int                      spin_us_      = 2000;
    bool                     use_crc_      = false;
    Usb4Stats                stats_;
};

// GPU-driven, HIP-Graph-capturable Dual-USB4 collective channel + host-direct bulk transfer.
class Usb4Channel {
public:
    Usb4Channel();
    ~Usb4Channel();

    Usb4Channel(const Usb4Channel &) = delete;
    Usb4Channel & operator=(const Usb4Channel &) = delete;

    bool init_devices(const std::vector<std::string> & paths, int device_id, int rank,
                      size_t slot_capacity_bytes, int open_timeout_ms, uint64_t nonce, std::string & err);
    bool init_fds(std::vector<int> fds, bool is_tcp_socket, int device_id, int rank,
                  size_t slot_capacity_bytes, int pair_timeout_ms, uint64_t nonce, std::string & err);

    void shutdown();

    // HIP-Graph-capturable collectives on stream `s` (handles chunking transparently if > slot_capacity).
    bool all_reduce_sum(void * buf, size_t count, Usb4Dtype dtype, bool compress_bf16, hipStream_t s);
    // Split async AllReduce for Dual-Batch Overlap (caller MUST ensure wire_bytes <= slot_capacity and pair begin->finish!).
    bool all_reduce_sum_begin(void * buf, size_t count, Usb4Dtype dtype, bool compress_bf16, hipStream_t s);
    bool all_reduce_sum_finish(void * buf, size_t count, Usb4Dtype dtype, bool compress_bf16, hipStream_t s);
    bool swap_bytes(const void * src_dev, void * dst_dev, size_t nbytes, hipStream_t s);
    bool send_dev(const void * src_dev, size_t nbytes, hipStream_t s);
    bool recv_dev(void * dst_dev, size_t nbytes, hipStream_t s);

    // Fused HIP-Graph-capturable T=1..16 decode AllReduce + Residual/HC combine + optional next RMSNorm + Q8!
    bool fused_hc_combine_norm_q8(void * kctx_ptr,
                                  const float * local_proj,
                                  float * res_buf,
                                  const float * hc_inject,
                                  const float * next_norm_w,
                                  float * norm_out,
                                  int n_tokens, int n_embd, int hc_count, float rms_eps,
                                  bool compress_bf16, hipStream_t s);

    // Host-direct bulk transfers (quiesces GPU progress thread -> zero GPU kernel / compositor stalls!).
    bool quiesce(int timeout_ms = 30000);
    bool host_send(const void * src, size_t nbytes, std::string & err);
    bool host_recv(void * dst, size_t nbytes, std::string & err);
    bool sync_file_send(const std::string & local_path, std::string & err);
    bool sync_file_recv(const std::string & local_path, std::string & err);

    bool        is_ready() const { return ready_; }
    bool        is_healthy() const;
    std::string last_error() const;
    int         rank() const { return rank_; }
    int         device_id() const { return device_id_; }
    size_t      slot_capacity() const { return slot_cap_; }
    size_t      num_streams() const { return group_.num_streams(); }
    bool        is_tbstream() const { return group_.is_tbstream(); }
    std::string describe() const { return group_.describe(); }
    Usb4Stats   stats() const { return group_.stats(); }

    // Accessors for kernels.hip launchers
    Usb4HostCtl *  ctl_dev() const { return ctl_dev_; }
    Usb4DevState * dev_state() const { return dev_state_; }
    uint8_t *      tx_dev() const { return tx_dev_; }
    uint8_t *      rx_dev() const { return rx_dev_; }
    size_t         slot_stride() const { return slot_stride_; }
    uint64_t       timeout_ticks() const { return timeout_ticks_; }

private:
    bool init_gpu_ring(int device_id, size_t slot_capacity_bytes, std::string & err);
    void start_progress();
    void stop_progress();
    void progress_loop();
    void record_error(const std::string & msg);

    Usb4StreamGroup group_;
    int             device_id_     = 0;
    int             rank_          = 0;
    size_t          slot_cap_      = 0;
    size_t          slot_stride_   = 0;
    uint64_t        timeout_ticks_ = 0;
    int             op_timeout_ms_ = 60000;
    int             idle_spin_us_  = 20000;
    bool            ready_         = false;

    Usb4HostCtl *   ctl_host_  = nullptr;
    Usb4HostCtl *   ctl_dev_   = nullptr;
    uint8_t *       tx_host_   = nullptr;
    uint8_t *       tx_dev_    = nullptr;
    uint8_t *       rx_host_   = nullptr;
    uint8_t *       rx_dev_    = nullptr;
    Usb4DevState *  dev_state_ = nullptr;

    uint64_t                 host_seq_   = 0x100000000ull; // Separate seq namespace for host-direct transfers
    std::thread              progress_th_;
    std::atomic<bool>        stop_flag_{false};
    std::atomic<bool>        pause_req_{false};
    std::atomic<bool>        paused_ack_{false};
    mutable std::mutex       err_mtx_;
    std::string              error_;
};

// Lightweight TCP control plane for Rank 0 <-> Rank 1 coordination (handshake, RPCs, argmax/logits gather).
enum class DistCmdType : uint32_t {
    FORWARD             = 1,
    RESET_KV            = 2,
    SNAPSHOT_RECR       = 3,
    RESTORE_RECR        = 4,
    SAVE_PREFIX_CKPT    = 5,
    RESTORE_PREFIX_CKPT = 6,
    FETCH_LOGITS        = 7,
    SYNC_MODEL_FILE     = 8,
    SHUTDOWN            = 9,
    DS41_COMMIT_VERIFY  = 10,
    LING33_SET_VISION_CTX = 11,
    LING33_RESET_MROPE    = 12,
};

struct DistPeerInfo {
    uint64_t nonce            = 0;
    uint64_t peer_free_vram   = 0;
    uint64_t peer_total_vram  = 0;
    int32_t  data_port_base   = 0;
    int32_t  n_tcp_streams    = 0;
};

struct DistCmdHeader {
    uint32_t cmd    = 0;
    int32_t  arg0   = 0; // pos / slot / step_idx / row_idx
    int32_t  arg1   = 0; // n_tokens / n_rows
    uint32_t flags  = 0; // bit 0: compute_all_logits
};

class DistControlPlane {
public:
    DistControlPlane() = default;
    ~DistControlPlane();

    DistControlPlane(const DistControlPlane &) = delete;
    DistControlPlane & operator=(const DistControlPlane &) = delete;

    // Establish TCP control link (rank 0 listens on master_addr, rank 1 connects).
    bool connect(int rank, int world_size, const std::string & master_addr, int timeout_ms, std::string & err);
    void close();
    bool is_connected() const { return sock_fd_ >= 0; }
    int  rank() const { return rank_; }
    const std::string & peer_ip() const { return peer_ip_; }

    // Initial handshake exchanging pairing nonce, free/total VRAM, and optional TCP data-plane ports.
    bool handshake(uint64_t local_free_vram, uint64_t local_total_vram,
                   int32_t req_tcp_streams, DistPeerInfo & out_info, std::string & err);

    // Open N parallel TCP data-plane sockets between rank 0 and rank 1 (for --usb4 tcp:N or dual IP-over-USB4).
    bool establish_tcp_data_sockets(const std::vector<std::string> & endpoints, int n_streams,
                                    int base_port, int timeout_ms, std::vector<int> & out_fds, std::string & err);

    // Exact raw blocking framed I/O on the control socket.
    bool send_exact(const void * data, size_t nbytes);
    bool recv_exact(void * data, size_t nbytes);

    bool send_cmd(const DistCmdHeader & hdr, const void * payload = nullptr, size_t payload_bytes = 0);
    bool recv_cmd(DistCmdHeader & hdr);

    // Exchange 32-bit int (e.g. spec_snap_slots min-reduce or model fingerprint check).
    bool exchange_u64(uint64_t local_val, uint64_t & peer_val);

private:
    int         sock_fd_    = -1;
    int         rank_       = 0;
    int         world_size_ = 1;
    std::string master_host_;
    int         master_port_ = 29500;
    std::string peer_ip_;
};

// GPU kernel launchers for Usb4Channel (implemented in src/kernels.hip).
void launch_usb4_post_copy(const void * src_dev, Usb4HostCtl * ctl_dev, Usb4DevState * st_dev,
                           uint8_t * tx_dev, size_t slot_stride, size_t nbytes,
                           uint32_t op_kind, bool f32_to_bf16, hipStream_t stream);

void launch_usb4_wait_and_sum(void * dst_dev, const void * local_dev, Usb4HostCtl * ctl_dev,
                              Usb4DevState * st_dev, const uint8_t * rx_dev, size_t slot_stride,
                              size_t count, Usb4Dtype dtype, bool wire_bf16_to_f32,
                              uint64_t timeout_ticks, hipStream_t stream);

void launch_usb4_allreduce_small(void * dst_dev, const void * local_dev, Usb4HostCtl * ctl_dev,
                                 Usb4DevState * st_dev, uint8_t * tx_dev, const uint8_t * rx_dev,
                                 size_t slot_stride, size_t count, Usb4Dtype dtype,
                                 bool wire_bf16_to_f32, uint64_t timeout_ticks, hipStream_t stream);

void launch_usb4_wait_and_copy(void * dst_dev, Usb4HostCtl * ctl_dev, Usb4DevState * st_dev,
                               const uint8_t * rx_dev, size_t slot_stride, size_t nbytes,
                               uint64_t timeout_ticks, hipStream_t stream);

bool launch_usb4_wait_hc_combine_norm_q8(void * kctx_ptr,
                                         const float * local_proj,
                                         Usb4HostCtl * ctl_dev,
                                         Usb4DevState * st_dev,
                                         const uint8_t * rx_dev,
                                         size_t slot_stride,
                                         float * res_buf,
                                         const float * hc_inject,
                                         const float * next_norm_w,
                                         float * norm_out,
                                         int n_tokens, int n_embd, int hc_count, float rms_eps,
                                         bool wire_bf16, uint64_t timeout_ticks, hipStream_t stream);

} // namespace rocmfpx
