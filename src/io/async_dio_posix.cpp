#if !defined(_WIN32)

#include "io/async_dio.h"
#include "common/logger.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

#if defined(__linux__)
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#if defined(STREAM_MOE_HAVE_IO_URING)
#include <liburing.h>
#endif
#endif

namespace stream_moe {

namespace {

static int open_dio_fd(const std::string& path_u8, bool& used_direct) {
    used_direct = false;
    int flags = O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
    int fd = open(path_u8.c_str(), flags | O_DIRECT);
    if (fd >= 0) {
        used_direct = true;
        return fd;
    }
    // tmpfs / overlayfs / FUSE / compressed FS may reject O_DIRECT with EINVAL or EOPNOTSUPP.
    if (errno == EINVAL || errno == EOPNOTSUPP) {
        LOG_WARN("open(O_DIRECT) returned errno=" << errno << " for '" << path_u8
                 << "', falling back to buffered O_RDONLY");
        return open(path_u8.c_str(), flags);
    }
    return fd;
#else
    return open(path_u8.c_str(), flags);
#endif
}

static std::string get_requested_io_engine() {
    const char* env = std::getenv("STREAM_MOE_IO_ENGINE");
    if (!env || !*env) {
        return "auto";
    }
    std::string val(env);
    std::transform(val.begin(), val.end(), val.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return val;
}

// ============================================================================
// Base POSIX file tracking helper (shared by all 3 backends)
// ============================================================================
class async_dio_engine_posix_base : public async_dio_engine {
public:
    ~async_dio_engine_posix_base() override {
        std::lock_guard<std::mutex> lock(files_mutex_);
        for (auto* file : open_files_) {
            if (file) {
                int fd = extract_fd(file);
                if (fd >= 0) close(fd);
                delete file;
            }
        }
        open_files_.clear();
    }

    dio_file_t* open_file(const std::string& path_u8) override {
        bool used_direct = false;
        int fd = open_dio_fd(path_u8, used_direct);
        if (fd < 0) {
            LOG_ERROR("open failed for " << path_u8 << ", errno: " << errno);
            return nullptr;
        }

        struct stat st;
        if (fstat(fd, &st) != 0) {
            close(fd);
            return nullptr;
        }

        auto* file = new dio_file_t();
        // Store fd + 1 so fd == 0 is never confused with nullptr.
        file->raw_handle = reinterpret_cast<void*>(static_cast<intptr_t>(fd + 1));
        file->file_size  = static_cast<uint64_t>(st.st_size);
        file->path_u8    = path_u8;
        file->is_direct  = used_direct;
        if (used_direct) {
            LOG_INFO("Opened '" << path_u8 << "' with O_DIRECT");
        }

        {
            std::lock_guard<std::mutex> lock(files_mutex_);
            open_files_.push_back(file);
        }
        return file;
    }

    dio_file_t* open_file_w(const std::wstring& /*path_w*/) override {
        return nullptr;
    }

    void close_file(dio_file_t* file) override {
        if (!file) return;
        {
            std::lock_guard<std::mutex> lock(files_mutex_);
            auto it = std::find(open_files_.begin(), open_files_.end(), file);
            if (it != open_files_.end()) {
                open_files_.erase(it);
            }
        }
        if (file->raw_handle) {
            int fd = static_cast<int>(reinterpret_cast<intptr_t>(file->raw_handle)) - 1;
            if (fd >= 0) {
                close(fd);
            }
            file->raw_handle = nullptr;
        }
        delete file;
    }

protected:
    static int extract_fd(const dio_file_t* file) {
        if (!file || !file->raw_handle) return -1;
        return static_cast<int>(reinterpret_cast<intptr_t>(file->raw_handle)) - 1;
    }

    std::mutex               files_mutex_;
    std::vector<dio_file_t*> open_files_;
};

// ============================================================================
// Tier 3 Fallback: Synchronous pread() backend (always available)
// ============================================================================
class async_dio_engine_pread final : public async_dio_engine_posix_base {
public:
    explicit async_dio_engine_pread(uint32_t max_in_flight)
        : max_in_flight_(max_in_flight) {}

    int32_t submit_batch(aio_req_t* reqs, uint32_t count) override {
        if (!reqs || count == 0) return 0;
        int32_t submitted = 0;

        for (uint32_t i = 0; i < count; ++i) {
            aio_req_t& req = reqs[i];
            req.is_completed = false;
            req.bytes_read   = 0;
            req.error_code   = 0;

            int fd = extract_fd(req.file);
            if (fd < 0) {
                req.error_code   = EBADF;
                req.is_completed = true;
                std::lock_guard<std::mutex> lock(completed_mutex_);
                completed_queue_.push_back(&req);
                submitted++;
                continue;
            }

            ssize_t n = pread(fd, req.aligned_buf, req.aligned_len,
                              static_cast<off_t>(req.file_offset));
            if (n >= 0) {
                req.bytes_read   = static_cast<uint32_t>(n);
                req.error_code   = 0;
            } else {
                req.bytes_read   = 0;
                req.error_code   = errno;
            }
            req.is_completed = true;
            {
                std::lock_guard<std::mutex> lock(completed_mutex_);
                completed_queue_.push_back(&req);
            }
            submitted++;
        }
        return submitted;
    }

    uint32_t wait_events(aio_req_t** out_completed, uint32_t max_events,
                         uint32_t /*min_complete*/, uint32_t /*timeout_ms*/) override {
        if (!out_completed || max_events == 0) return 0;
        std::lock_guard<std::mutex> lock(completed_mutex_);
        uint32_t n = 0;
        while (n < max_events && !completed_queue_.empty()) {
            out_completed[n++] = completed_queue_.front();
            completed_queue_.pop_front();
        }
        return n;
    }

private:
    uint32_t                max_in_flight_ = 1024;
    std::mutex              completed_mutex_;
    std::deque<aio_req_t*>  completed_queue_;
};

#if defined(__linux__)

// ============================================================================
// Tier 2 Fallback: Linux Native AIO (io_setup / io_submit / io_getevents)
// Zero external library dependency (direct syscalls via <linux/aio_abi.h>).
// ============================================================================
class async_dio_engine_linux_aio final : public async_dio_engine_posix_base {
public:
    async_dio_engine_linux_aio(aio_context_t ctx, uint32_t max_in_flight)
        : ctx_(ctx), max_in_flight_(max_in_flight) {}

    ~async_dio_engine_linux_aio() override {
        if (ctx_ != 0) {
            syscall(__NR_io_destroy, ctx_);
            ctx_ = 0;
        }
    }

    static std::unique_ptr<async_dio_engine_linux_aio> try_create(uint32_t max_in_flight, int& out_errno) {
        uint32_t nr_events = std::max<uint32_t>(max_in_flight, 64);
        aio_context_t ctx = 0;
        long ret = syscall(__NR_io_setup, nr_events, &ctx);
        if (ret < 0) {
            out_errno = errno;
            return nullptr;
        }
        out_errno = 0;
        return std::make_unique<async_dio_engine_linux_aio>(ctx, nr_events);
    }

    int32_t submit_batch(aio_req_t* reqs, uint32_t count) override {
        if (!reqs || count == 0) return 0;

        constexpr uint32_t kStackCap = 64;
        struct iocb  stack_cbs[kStackCap];
        struct iocb* stack_ptrs[kStackCap];
        std::vector<struct iocb>  heap_cbs;
        std::vector<struct iocb*> heap_ptrs;
        struct iocb*  cbs_buf  = stack_cbs;
        struct iocb** ptrs_buf = stack_ptrs;
        if (count > kStackCap) {
            heap_cbs.resize(count);
            heap_ptrs.resize(count);
            cbs_buf  = heap_cbs.data();
            ptrs_buf = heap_ptrs.data();
        }

        uint32_t n_cbs = 0;
        int32_t immediate_errors = 0;

        for (uint32_t i = 0; i < count; ++i) {
            aio_req_t& req = reqs[i];
            req.is_completed = false;
            req.bytes_read   = 0;
            req.error_code   = 0;

            int fd = extract_fd(req.file);
            if (fd < 0) {
                req.error_code   = EBADF;
                req.is_completed = true;
                std::lock_guard<std::mutex> lock(err_mutex_);
                immediate_completed_.push_back(&req);
                immediate_errors++;
                continue;
            }

            struct iocb& cb = cbs_buf[n_cbs];
            std::memset(&cb, 0, sizeof(cb));
            cb.aio_data       = static_cast<__u64>(reinterpret_cast<uintptr_t>(&req));
            cb.aio_lio_opcode = IOCB_CMD_PREAD;
            cb.aio_fildes     = static_cast<__u32>(fd);
            cb.aio_buf        = static_cast<__u64>(reinterpret_cast<uintptr_t>(req.aligned_buf));
            cb.aio_nbytes     = static_cast<__u64>(req.aligned_len);
            cb.aio_offset     = static_cast<__s64>(req.file_offset);
            ptrs_buf[n_cbs]   = &cb;
            ++n_cbs;
        }

        int32_t kernel_submitted = 0;
        if (n_cbs > 0) {
            size_t offset = 0;
            while (offset < n_cbs) {
                long ret = syscall(__NR_io_submit, ctx_,
                                   static_cast<long>(n_cbs - offset),
                                   ptrs_buf + offset);
                if (ret > 0) {
                    kernel_submitted += static_cast<int32_t>(ret);
                    offset += static_cast<size_t>(ret);
                } else if (ret < 0 && errno == EINTR) {
                    continue;
                } else {
                    if (kernel_submitted == 0 && immediate_errors == 0) {
                        return -errno;
                    }
                    break;
                }
            }
        }

        return kernel_submitted + immediate_errors;
    }

    uint32_t wait_events(aio_req_t** out_completed, uint32_t max_events,
                         uint32_t min_complete, uint32_t timeout_ms) override {
        if (!out_completed || max_events == 0) return 0;

        uint32_t total = 0;
        {
            std::lock_guard<std::mutex> lock(err_mutex_);
            while (total < max_events && !immediate_completed_.empty()) {
                out_completed[total++] = immediate_completed_.front();
                immediate_completed_.pop_front();
            }
        }

        if (total >= max_events) {
            return total;
        }

        uint32_t remaining_max = max_events - total;
        uint32_t remaining_min = (min_complete > total) ? (min_complete - total) : 0;
        if (remaining_min > remaining_max) {
            remaining_min = remaining_max;
        }

        struct timespec ts;
        struct timespec* ts_ptr = nullptr;
        if (timeout_ms != 0xFFFFFFFFu) {
            ts.tv_sec  = static_cast<time_t>(timeout_ms / 1000u);
            ts.tv_nsec = static_cast<long>((timeout_ms % 1000u) * 1000000u);
            ts_ptr = &ts;
        }

        constexpr uint32_t kStackEvents = 64;
        struct io_event stack_events[kStackEvents];
        std::vector<struct io_event> heap_events;
        struct io_event* events_buf = stack_events;
        if (remaining_max > kStackEvents) {
            heap_events.resize(remaining_max);
            events_buf = heap_events.data();
        }
        long n = 0;
        do {
            n = syscall(__NR_io_getevents, ctx_,
                        static_cast<long>(remaining_min),
                        static_cast<long>(remaining_max),
                        events_buf,
                        ts_ptr);
        } while (n < 0 && errno == EINTR);

        if (n > 0) {
            for (long i = 0; i < n; ++i) {
                auto* req = reinterpret_cast<aio_req_t*>(static_cast<uintptr_t>(events_buf[i].data));
                if (!req) continue;
                int64_t res = static_cast<int64_t>(events_buf[i].res);
                if (res >= 0) {
                    req->bytes_read = static_cast<uint32_t>(res);
                    req->error_code = 0;
                } else {
                    req->bytes_read = 0;
                    req->error_code = static_cast<int32_t>(-res);
                }
                req->is_completed = true;
                out_completed[total++] = req;
            }
        }

        return total;
    }

private:
    aio_context_t          ctx_           = 0;
    uint32_t               max_in_flight_ = 1024;
    std::mutex             err_mutex_;
    std::deque<aio_req_t*> immediate_completed_;
};

#if defined(STREAM_MOE_HAVE_IO_URING)
// ============================================================================
// Tier 1 Primary: Linux io_uring backend (via liburing)
// ============================================================================
class async_dio_engine_io_uring final : public async_dio_engine_posix_base {
public:
    static constexpr uint32_t kMaxFixedFiles = 256;

    async_dio_engine_io_uring(struct io_uring ring, uint32_t max_in_flight,
                              uint32_t setup_flags, bool fixed_files_enabled)
        : ring_(ring),
          max_in_flight_(max_in_flight),
          setup_flags_(setup_flags),
          fixed_files_enabled_(fixed_files_enabled),
          fixed_slot_used_(fixed_files_enabled ? kMaxFixedFiles : 0, 0) {}

    ~async_dio_engine_io_uring() override {
        io_uring_queue_exit(&ring_);
    }

    static std::unique_ptr<async_dio_engine_io_uring> try_create(uint32_t max_in_flight, int& out_errno) {
        // Round up to power of two, clamped to reasonable SQ size.
        uint32_t entries = 64;
        uint32_t target = std::min<uint32_t>(std::max<uint32_t>(max_in_flight, 64), 4096);
        while (entries < target) {
            entries <<= 1;
        }

        // Try progressively more compatible setup flags so newer kernels benefit
        // from cooperative task_work (no IPI interruption of CPU compute threads)
        // and SUBMIT_ALL while older kernels fall back cleanly to flags=0.
        // Note: IORING_SETUP_SINGLE_ISSUER / DEFER_TASKRUN are intentionally NOT
        // enabled because the shared engine is created on the main thread and
        // submitted/reaped on the global scheduler thread.
        uint32_t flag_candidates[4] = {};
        uint32_t n_cands = 0;
#if defined(IORING_SETUP_COOP_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG) && defined(IORING_SETUP_SUBMIT_ALL)
        flag_candidates[n_cands++] = IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG | IORING_SETUP_SUBMIT_ALL;
#endif
#if defined(IORING_SETUP_COOP_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG)
        flag_candidates[n_cands++] = IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG;
#endif
#if defined(IORING_SETUP_SUBMIT_ALL)
        flag_candidates[n_cands++] = IORING_SETUP_SUBMIT_ALL;
#endif
        flag_candidates[n_cands++] = 0;

        struct io_uring ring;
        uint32_t chosen_flags = 0;
        int ret = -EINVAL;
        for (uint32_t i = 0; i < n_cands; ++i) {
            struct io_uring_params params;
            std::memset(&params, 0, sizeof(params));
            std::memset(&ring, 0, sizeof(ring));
            params.flags = flag_candidates[i];
            ret = io_uring_queue_init_params(entries, &ring, &params);
            if (ret == 0) {
                chosen_flags = flag_candidates[i];
                break;
            }
            if (ret != -EINVAL) {
                out_errno = -ret;
                return nullptr;
            }
        }
        if (ret < 0) {
            out_errno = -ret;
            return nullptr;
        }

        bool fixed_files = false;
#if defined(IORING_RSRC_REGISTER_SPARSE)
        if (io_uring_register_files_sparse(&ring, kMaxFixedFiles) == 0) {
            fixed_files = true;
        }
#endif

        out_errno = 0;
        bool coop = false;
#if defined(IORING_SETUP_COOP_TASKRUN)
        coop = (chosen_flags & IORING_SETUP_COOP_TASKRUN) != 0;
#endif
        bool submit_all = false;
#if defined(IORING_SETUP_SUBMIT_ALL)
        submit_all = (chosen_flags & IORING_SETUP_SUBMIT_ALL) != 0;
#endif
        LOG_INFO("[async_dio] io_uring ready: entries=" << entries
                 << " coop_taskrun=" << (coop ? 1 : 0)
                 << " submit_all=" << (submit_all ? 1 : 0)
                 << " fixed_files=" << (fixed_files ? kMaxFixedFiles : 0));
        return std::make_unique<async_dio_engine_io_uring>(ring, entries, chosen_flags, fixed_files);
    }

    dio_file_t* open_file(const std::string& path_u8) override {
        dio_file_t* file = async_dio_engine_posix_base::open_file(path_u8);
        if (!file || !fixed_files_enabled_) return file;

#if defined(IORING_RSRC_REGISTER_SPARSE)
        int fd = extract_fd(file);
        if (fd >= 0) {
            std::lock_guard<std::mutex> sq_lock(sq_mutex_);
            for (uint32_t slot = 0; slot < fixed_slot_used_.size(); ++slot) {
                if (!fixed_slot_used_[slot]) {
                    int ret = io_uring_register_files_update(&ring_, slot, &fd, 1);
                    if (ret == 1) {
                        fixed_slot_used_[slot] = 1;
                        file->fixed_idx = static_cast<int32_t>(slot);
                    }
                    break;
                }
            }
        }
#endif
        return file;
    }

    void close_file(dio_file_t* file) override {
        if (file && fixed_files_enabled_ && file->fixed_idx >= 0) {
#if defined(IORING_RSRC_REGISTER_SPARSE)
            std::lock_guard<std::mutex> sq_lock(sq_mutex_);
            const uint32_t slot = static_cast<uint32_t>(file->fixed_idx);
            if (slot < fixed_slot_used_.size() && fixed_slot_used_[slot]) {
                int neg1 = -1;
                io_uring_register_files_update(&ring_, slot, &neg1, 1);
                fixed_slot_used_[slot] = 0;
            }
            file->fixed_idx = -1;
#endif
        }
        async_dio_engine_posix_base::close_file(file);
    }

    void begin_batch() override {
        std::lock_guard<std::mutex> lock(sq_mutex_);
        ++batch_depth_;
    }

    void end_batch() override {
        std::lock_guard<std::mutex> lock(sq_mutex_);
        if (batch_depth_ > 0) {
            --batch_depth_;
        }
        if (batch_depth_ == 0 && deferred_sqes_ > 0) {
            int32_t ret = flush_sq_locked();
            if (ret < 0) {
                LOG_ERROR("[async_dio] io_uring end_batch flush failed: errno=" << -ret);
            }
        }
    }

    int32_t submit_batch(aio_req_t* reqs, uint32_t count) override {
        if (!reqs || count == 0) return 0;

        // SQ and CQ rings are independent; only lock sq_mutex_ during submission
        // so a concurrent waiter thread blocked on wait_events() cannot stall submits.
        std::lock_guard<std::mutex> lock(sq_mutex_);
        int32_t total_submitted = 0;
        uint32_t idx = 0;

        while (idx < count) {
            uint32_t queued_this_round = 0;
            while (idx < count) {
                aio_req_t& req = reqs[idx];
                req.is_completed = false;
                req.bytes_read   = 0;
                req.error_code   = 0;

                int fd = extract_fd(req.file);
                if (fd < 0) {
                    req.error_code   = EBADF;
                    req.is_completed = true;
                    {
                        std::lock_guard<std::mutex> imm_lock(immediate_mutex_);
                        immediate_completed_.push_back(&req);
                    }
                    total_submitted++;
                    idx++;
                    continue;
                }

                struct io_uring_sqe* sqe = io_uring_get_sqe(&ring_);
                if (!sqe) {
                    break;
                }
                if (req.file && req.file->fixed_idx >= 0) {
                    io_uring_prep_read(sqe, req.file->fixed_idx, req.aligned_buf, req.aligned_len,
                                       static_cast<__u64>(req.file_offset));
                    sqe->flags |= IOSQE_FIXED_FILE;
                } else {
                    io_uring_prep_read(sqe, fd, req.aligned_buf, req.aligned_len,
                                       static_cast<__u64>(req.file_offset));
                }
                io_uring_sqe_set_data(sqe, &req);
                queued_this_round++;
                idx++;
            }

            if (queued_this_round == 0) {
                if (idx < count) {
                    // SQ full with nothing queued in this round; flush deferred SQEs to free space.
                    int32_t fret = flush_sq_locked();
                    if (fret < 0) {
                        return total_submitted > 0 ? total_submitted : fret;
                    }
                    if (io_uring_sq_space_left(&ring_) == 0) {
                        break;
                    }
                }
                continue;
            }

            deferred_sqes_ += queued_this_round;

            // Inside an active begin_batch()/end_batch() wave, keep SQEs buffered
            // until end_batch() unless the SQ ring is full (idx < count).
            if (batch_depth_ > 0 && idx == count) {
                total_submitted += static_cast<int32_t>(queued_this_round);
                break;
            }

            const uint32_t before_flush = deferred_sqes_;
            int32_t fret = flush_sq_locked();
            if (fret < 0) {
                return total_submitted > 0 ? total_submitted : fret;
            }
            const uint32_t flushed_now = before_flush - deferred_sqes_;
            // Attribute at most queued_this_round to this call (earlier deferred SQEs
            // from prior calls inside a batch were already counted when queued).
            const uint32_t credited = std::min<uint32_t>(flushed_now, queued_this_round);
            total_submitted += static_cast<int32_t>(credited);
            if (deferred_sqes_ > 0) {
                // Kernel accepted 0 further SQEs; avoid spinning.
                break;
            }
        }

        return total_submitted;
    }

    uint32_t wait_events(aio_req_t** out_completed, uint32_t max_events,
                         uint32_t min_complete, uint32_t timeout_ms) override {
        if (!out_completed || max_events == 0) return 0;

        // Defensive flush: if a caller waits while deferred SQEs are pending,
        // push them to the kernel first so wait_events() can never deadlock.
        {
            std::lock_guard<std::mutex> sq_lock(sq_mutex_);
            if (deferred_sqes_ > 0) {
                flush_sq_locked();
            }
        }

        uint32_t total = 0;
        {
            std::lock_guard<std::mutex> imm_lock(immediate_mutex_);
            while (total < max_events && !immediate_completed_.empty()) {
                out_completed[total++] = immediate_completed_.front();
                immediate_completed_.pop_front();
            }
        }
        if (total >= max_events) {
            return total;
        }

        std::lock_guard<std::mutex> lock(cq_mutex_);

        auto harvest_ready = [&]() {
            constexpr uint32_t kBatch = 64;
            struct io_uring_cqe* cqes[kBatch];
            while (total < max_events) {
                const uint32_t want = std::min<uint32_t>(max_events - total, kBatch);
                unsigned got = io_uring_peek_batch_cqe(&ring_, cqes, want);
                if (got == 0) {
                    // With COOP_TASKRUN | TASKRUN_FLAG, completed task_work stays pending
                    // until an explicit get_events enter. When no flags are set, skip the
                    // syscall completely (0-syscall userspace poll).
                    bool need_enter = false;
                    if (ring_.sq.kflags) {
                        const unsigned kflags = __atomic_load_n(ring_.sq.kflags, __ATOMIC_RELAXED);
#if defined(IORING_SQ_CQ_OVERFLOW) && defined(IORING_SQ_TASKRUN)
                        need_enter = (kflags & (IORING_SQ_CQ_OVERFLOW | IORING_SQ_TASKRUN)) != 0;
#elif defined(IORING_SQ_CQ_OVERFLOW)
                        need_enter = (kflags & IORING_SQ_CQ_OVERFLOW) != 0;
#endif
                    }
                    if (!need_enter) break;
#if defined(IORING_SQ_TASKRUN)
                    // io_uring_get_events() was introduced in liburing 2.2 alongside IORING_SQ_TASKRUN.
                    int eret = io_uring_get_events(&ring_);
                    if (eret < 0 && eret != -EINTR) break;
#else
                    // liburing <= 2.1 (e.g. Ubuntu 22.04): io_uring_peek_cqe flushes CQ overflow.
                    struct io_uring_cqe* tmp_cqe = nullptr;
                    int eret = io_uring_peek_cqe(&ring_, &tmp_cqe);
                    if (eret < 0 && eret != -EAGAIN && eret != -EINTR) break;
#endif
                    got = io_uring_peek_batch_cqe(&ring_, cqes, want);
                    if (got == 0) break;
                }
                for (unsigned i = 0; i < got; ++i) {
                    struct io_uring_cqe* cqe = cqes[i];
                    auto* req = static_cast<aio_req_t*>(io_uring_cqe_get_data(cqe));
                    if (!req) continue;
                    const int32_t res = cqe->res;
                    if (res >= 0) {
                        req->bytes_read = static_cast<uint32_t>(res);
                        req->error_code = 0;
                    } else {
                        req->bytes_read = 0;
                        req->error_code = -res;
                    }
                    req->is_completed = true;
                    out_completed[total++] = req;
                }
                io_uring_cq_advance(&ring_, got);
            }
        };

        harvest_ready();

        while (total < min_complete && total < max_events) {
            if (timeout_ms == 0) {
                break;
            }
            const uint32_t need = std::min<uint32_t>(min_complete - total, max_events - total);
            struct io_uring_cqe* cqe = nullptr;
            int ret = 0;
            if (timeout_ms == 0xFFFFFFFFu) {
                ret = io_uring_wait_cqe_nr(&ring_, &cqe, need);
            } else {
                struct __kernel_timespec ts;
                ts.tv_sec  = static_cast<__kernel_time64_t>(timeout_ms / 1000u);
                ts.tv_nsec = static_cast<long long>((timeout_ms % 1000u) * 1000000u);
                // On kernels >= 5.11 (IORING_FEAT_EXT_ARG), wait_cqes does not touch the SQ ring.
                // On older kernels, liburing submits an internal timeout SQE, so guard SQ access.
#if defined(IORING_FEAT_EXT_ARG)
                if ((ring_.features & IORING_FEAT_EXT_ARG) != 0) {
                    ret = io_uring_wait_cqes(&ring_, &cqe, need, &ts, nullptr);
                } else
#endif
                {
                    std::lock_guard<std::mutex> sq_lock(sq_mutex_);
                    ret = io_uring_wait_cqes(&ring_, &cqe, need, &ts, nullptr);
                }
            }

            if (ret == -EINTR) {
                harvest_ready();
                continue;
            }
            harvest_ready();
            if (ret < 0 || !cqe) {
                break;
            }
        }

        return total;
    }

private:
    int32_t flush_sq_locked() {
        int32_t total_flushed = 0;
        while (deferred_sqes_ > 0) {
            int ret = io_uring_submit(&ring_);
            if (ret == -EINTR) {
                continue;
            }
            if (ret < 0) {
                return total_flushed > 0 ? total_flushed : ret;
            }
            if (ret == 0) {
                break;
            }
            total_flushed += ret;
            deferred_sqes_ = (static_cast<uint32_t>(ret) < deferred_sqes_)
                                 ? (deferred_sqes_ - static_cast<uint32_t>(ret))
                                 : 0u;
        }
        return total_flushed;
    }

    struct io_uring         ring_{};
    uint32_t                max_in_flight_       = 1024;
    uint32_t                setup_flags_         = 0;
    bool                    fixed_files_enabled_ = false;
    std::vector<uint8_t>    fixed_slot_used_;
    uint32_t                batch_depth_         = 0;
    uint32_t                deferred_sqes_       = 0;
    std::mutex              sq_mutex_;
    std::mutex              cq_mutex_;
    std::mutex              immediate_mutex_;
    std::deque<aio_req_t*>  immediate_completed_;
};
#endif // STREAM_MOE_HAVE_IO_URING

#endif // __linux__

} // namespace

void* async_dio_engine::alloc_aligned(size_t size, size_t alignment) {
    if (size == 0) return nullptr;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, align_ceil(size, alignment)) != 0) {
        return nullptr;
    }
    return ptr;
}

void async_dio_engine::free_aligned(void* ptr) {
    free(ptr);
}

std::unique_ptr<async_dio_engine> async_dio_engine::create(uint32_t max_in_flight) {
    const std::string pref = get_requested_io_engine();

#if defined(__linux__)
    if (pref == "auto" || pref == "uring" || pref == "io_uring") {
#if defined(STREAM_MOE_HAVE_IO_URING)
        int err = 0;
        if (auto eng = async_dio_engine_io_uring::try_create(max_in_flight, err)) {
            LOG_INFO("[async_dio] Using Linux io_uring backend");
            return eng;
        }
        LOG_WARN("[async_dio] io_uring unavailable (errno=" << err
                 << "), falling back to Linux AIO (io_submit)");
#else
        if (pref == "uring" || pref == "io_uring") {
            LOG_WARN("[async_dio] io_uring requested but built without liburing, "
                     "falling back to Linux AIO (io_submit)");
        }
#endif
    }

    if (pref != "pread") {
        int err = 0;
        if (auto eng = async_dio_engine_linux_aio::try_create(max_in_flight, err)) {
            LOG_INFO("[async_dio] Using Linux AIO (io_submit) backend");
            return eng;
        }
        LOG_WARN("[async_dio] Linux AIO (io_setup) unavailable (errno=" << err
                 << "), falling back to pread");
    }
#endif

    LOG_INFO("[async_dio] Using POSIX pread backend");
    return std::make_unique<async_dio_engine_pread>(max_in_flight);
}

} // namespace stream_moe

#endif // !_WIN32