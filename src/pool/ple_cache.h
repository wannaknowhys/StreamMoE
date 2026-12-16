#pragma once

// Bounded RAM + Direct I/O row cache for PLE / Engram tables
// (per_layer_token_embd.weight in Qwen4, DeepSeek-V4.1, Gemma4, HY-V4).
// Uses O(1) Aging-LFU eviction with per-batch pin_epoch protection,
// on-demand chunked slot pool, dynamically growing open-addressing hash map
// (<= 0.70 load factor, tombstone-free backward-shift deletion), and
// 4KB sector-coalesced async Direct I/O (zero OS mmap, zero pagefile thrashing).

#include "ggml.h"
#include "ggml-backend.h"
#include "io/async_dio.h"
#include "loader/model.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace stream_moe {

struct ple_cache_config_t {
    size_t                   budget_bytes = 0;
    uint64_t                 n_rows       = 0;
    int64_t                  ne0          = 0;
    ggml_type                type         = GGML_TYPE_F32;
    size_t                   row_bytes    = 0;
    std::vector<src_seg_t>   srcs;
    std::vector<std::string> shard_paths;
};

struct ple_cache_stats_t {
    uint64_t total_lookups   = 0;
    uint64_t cache_hits      = 0;
    uint64_t cache_misses    = 0;
    uint64_t evictions       = 0;
    uint64_t dio_reads       = 0;
    uint64_t dio_bytes       = 0;
    uint64_t dio_ns          = 0;
    uint64_t slots_used      = 0;
    uint64_t slots_cap       = 0;
    uint64_t allocated_bytes = 0;
    uint64_t budget_bytes    = 0;
};

// Parse "--ple-cache <SPEC>" (e.g. "RAM:2048", "RAM:0", "direct", or "2048" in MiB).
// Returns false if invalid. Empty spec sets out_enabled = false.
// "direct", "none", or size 0 sets out_enabled = true, out_bytes = 0 (zero-cache DIO).
bool parse_ple_cache_spec(const char* spec, size_t& out_bytes, bool& out_enabled, std::string& err);

class ple_cache {
public:
    ple_cache() = default;
    ~ple_cache();

    ple_cache(const ple_cache&) = delete;
    ple_cache& operator=(const ple_cache&) = delete;

    bool init(const ple_cache_config_t& cfg);

    // Pre-fetch a batch of row IDs into cache (e.g. combined L1+L14 Engram IDs
    // at graph entry so multiple modules coalesce into one Direct I/O wave).
    bool prefetch_rows(const int32_t* ids, size_t n_ids);

    // Wave-aware pre-fetch for multi-node graphs (single ubatch). In both direct
    // and cached modes with large batches (e.g. prefill), dispatches waves on a
    // background Direct I/O thread so GPU compute overlaps with PLE SSD reads.
    bool prefetch_rows_waves(const int32_t* ids, const size_t* wave_counts, size_t n_waves);

    // Multi-ubatch / full-prompt lookahead pre-fetch for bounded RAM cache mode.
    // Waves are fetched in order on the background Direct I/O thread with
    // cache-capacity backpressure so prefetched rows never thrash unconsumed waves.
    // No-op in direct mode (no persistent cache). If `only_if_idle` is true, skips
    // when a larger prompt-level prefetch queue is already active.
    bool prefetch_prompt_waves(const int32_t* ids, const size_t* wave_counts,
                               size_t n_waves, bool only_if_idle = false);

    // Execute GGML_OP_GET_ROWS on a virtual STREAMMOE_PLE weight tensor.
    // Reads indices from dst->src[1] via ggml_backend_tensor_get and writes
    // dequantized rows to dst via ggml_backend_tensor_set.
    enum ggml_status exec_get_rows(ggml_tensor* dst);

    ple_cache_stats_t stats() const;
    bool   is_direct_mode() const { return direct_mode_; }
    size_t max_slots() const { return max_slots_; }
    size_t row_bytes() const { return row_bytes_; }

private:
    static constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;
    static constexpr uint32_t kEmptyKey    = 0xFFFFFFFFu;
    static constexpr uint8_t  kMaxFreq     = 255u;

    // On-demand chunked pool: 65,536 slots per chunk (~5.5 MiB for 72 B rows).
    static constexpr uint32_t kChunkShift  = 16u;
    static constexpr uint32_t kChunkSlots  = 1u << kChunkShift;
    static constexpr uint32_t kChunkMask   = kChunkSlots - 1u;

    struct slot_meta_t {
        uint32_t row_id    = kEmptyKey;
        uint32_t prev      = kInvalidSlot;
        uint32_t next      = kInvalidSlot;
        uint16_t pin_epoch = 0;
        uint8_t  freq      = 0;
        uint8_t  flags     = 0;
    };
    static constexpr uint8_t kSlotFlagPrefetched = 1u;
    static_assert(sizeof(slot_meta_t) == 16, "slot_meta_t must be 16 bytes");

    struct hash_entry_t {
        uint32_t key  = kEmptyKey;
        uint32_t slot = kInvalidSlot;
    };

    struct chunk_t {
        uint8_t*                 data       = nullptr;
        size_t                   data_bytes = 0;
        std::vector<slot_meta_t> meta;
    };

    struct row_loc_t {
        uint32_t shard_idx = 0;
        uint64_t file_off  = 0;
    };

    // Open-addressing linear-probing hash map with backward-shift deletion.
    static uint32_t hash_row_id(uint32_t k) {
        k ^= k >> 16;
        k *= 0x7feb352du;
        k ^= k >> 15;
        k *= 0x846ca68bu;
        k ^= k >> 16;
        return k;
    }
    uint32_t map_find(uint32_t row_id) const;
    void     map_insert(uint32_t row_id, uint32_t slot);
    void     map_erase(uint32_t row_id);
    void     maybe_grow_hash();

    // On-demand chunk growth and O(1) slot accessors.
    bool     grow_one_chunk();
    void     update_allocated_bytes();

    slot_meta_t& slot_meta(uint32_t slot) {
        return chunks_[slot >> kChunkShift].meta[slot & kChunkMask];
    }
    const slot_meta_t& slot_meta(uint32_t slot) const {
        return chunks_[slot >> kChunkShift].meta[slot & kChunkMask];
    }
    uint8_t* slot_data(uint32_t slot) {
        return chunks_[slot >> kChunkShift].data +
               static_cast<size_t>(slot & kChunkMask) * slot_stride_;
    }
    const uint8_t* slot_data(uint32_t slot) const {
        return chunks_[slot >> kChunkShift].data +
               static_cast<size_t>(slot & kChunkMask) * slot_stride_;
    }

    // O(1) Aging-LFU bucket list operations.
    void     bucket_unlink(uint32_t slot);
    void     bucket_push_head(uint32_t slot, uint8_t freq);
    void     touch_slot(uint32_t slot);
    uint32_t alloc_or_evict_slot();
    void     age_decay_all();

    // Locate a row's (shard_idx, file_off). Fast O(1) path for single-segment.
    bool locate_row(uint32_t row_id, row_loc_t& out) const;

    // Coalesced Direct I/O fetch of unique missing row IDs into cache slots.
    bool fetch_missing_rows(const std::vector<uint32_t>& missing);

    // Zero-cache direct-read path (--ple-cache direct / RAM:0).
    bool             prefetch_rows_direct(const int32_t* ids, size_t n_ids);
    bool             fetch_direct_slice(const int32_t* ids, size_t n_ids,
                                        size_t& budget_rows_rem,
                                        std::vector<uint32_t>& out_ids,
                                        std::vector<uint8_t>& out_data);
    void             async_prefetch_loop();
    void             run_cached_wave_job(uint64_t cur_gen, size_t n_waves);
    bool             enqueue_cached_waves(const int32_t* ids, const size_t* wave_counts,
                                          size_t n_waves, bool is_prompt, bool only_if_idle);
    bool             ensure_bg_dio();
    bool             ensure_bg_staging(size_t bytes);
    void             wait_async_idle();
    enum ggml_status exec_get_rows_direct(ggml_tensor* dst);

    // Ensure scratch staging buffer is at least `bytes` (4KB aligned).
    bool ensure_staging(size_t bytes);

    mutable std::mutex mutex_;

    ple_cache_config_t cfg_;
    bool               direct_mode_     = false;
    size_t             row_bytes_       = 0;
    size_t             slot_stride_     = 0;
    size_t             max_slots_       = 0;
    size_t             allocated_slots_ = 0;
    size_t             used_slots_      = 0;
    size_t             max_table_cap_   = 0;
    uint32_t           table_mask_      = 0;

    std::vector<chunk_t>      chunks_;
    std::vector<hash_entry_t> hash_table_;

    uint32_t bucket_head_[kMaxFreq + 1] = {};
    uint32_t bucket_tail_[kMaxFreq + 1] = {};
    uint8_t  min_freq_                  = 1;

    uint16_t cur_epoch_          = 0;
    uint64_t access_since_decay_ = 0;
    uint64_t decay_interval_     = 1000000ULL;

    std::unique_ptr<async_dio_engine> dio_;
    std::vector<dio_file_t*>          shards_;
    uint8_t*                          staging_       = nullptr;
    size_t                            staging_bytes_ = 0;

    struct fetch_item_t {
        uint32_t row_id    = 0;
        uint32_t shard_idx = 0;
        uint64_t file_off  = 0;
        size_t   out_idx   = 0;
    };
    struct dio_span_t {
        uint32_t shard_idx   = 0;
        uint64_t aligned_off = 0;
        uint64_t aligned_len = 0;
        size_t   first_item  = 0;
        size_t   item_count  = 0;
    };

    // Bounded transient per-ubatch direct-read batch buffer (zero persistent cache).
    static constexpr size_t kDirectBatchMaxBytes  = 16u * 1024u * 1024u;
    static constexpr size_t kAsyncDirectThreshold = 128u;
    std::vector<uint32_t>   direct_batch_ids_;
    std::vector<uint8_t>    direct_batch_data_;

    struct direct_wave_t {
        std::vector<uint32_t> ids;
        std::vector<uint8_t>  data;
    };
    struct unresolved_row_t {
        size_t   out_idx = 0;
        uint32_t rid     = 0;
    };

    // Background Direct I/O worker for large prefill batches (direct & cached modes).
    std::mutex                 async_mtx_;
    std::condition_variable    async_cv_;
    std::thread                prefetch_thread_;
    bool                       async_stop_             = false;
    uint64_t                   async_job_gen_          = 0;
    uint64_t                   async_job_done_gen_     = 0;
    uint64_t                   cached_cancel_gen_      = 0;
    size_t                     async_waves_done_       = 0;
    size_t                     async_total_waves_      = 0;
    size_t                     async_active_waves_     = 0;
    size_t                     cached_consumed_waves_  = 0;
    size_t                     cached_in_flight_rows_  = 0;
    bool                       cached_prompt_active_   = false;
    std::vector<int32_t>       async_req_ids_;
    std::vector<size_t>        async_req_wave_counts_;
    std::vector<size_t>        cached_wave_inserted_;
    std::vector<direct_wave_t> direct_waves_;
    std::vector<unresolved_row_t> tmp_unresolved_;

    // Dedicated background DIO engine & scratch for lock-free cached-mode prefetch.
    std::unique_ptr<async_dio_engine> bg_dio_;
    std::vector<dio_file_t*>          bg_shards_;
    uint8_t*                          bg_staging_       = nullptr;
    size_t                            bg_staging_bytes_ = 0;
    bool                              bg_dio_failed_    = false;
    std::vector<uint32_t>             bg_missing_;
    std::vector<fetch_item_t>         bg_fetch_items_;
    std::vector<dio_span_t>           bg_spans_;
    std::vector<aio_req_t>            bg_reqs_;
    std::vector<aio_req_t*>           bg_done_;
    std::vector<size_t>               bg_span_buf_off_;

    // Reusable hot-path scratch vectors to avoid per-call heap churn.
    std::vector<int32_t>      tmp_ids_;
    std::vector<uint32_t>     tmp_missing_;
    std::vector<float>        tmp_out_f32_;
    std::vector<uint8_t>      tmp_raw_out_;
    std::vector<fetch_item_t> tmp_fetch_items_;
    std::vector<dio_span_t>   tmp_spans_;
    std::vector<aio_req_t>    tmp_reqs_;
    std::vector<aio_req_t*>   tmp_done_;
    std::vector<size_t>       tmp_span_buf_off_;

    // Telemetry counters.
    std::atomic<uint64_t> total_lookups_{0};
    std::atomic<uint64_t> cache_hits_{0};
    std::atomic<uint64_t> cache_misses_{0};
    std::atomic<uint64_t> evictions_{0};
    std::atomic<uint64_t> dio_reads_{0};
    std::atomic<uint64_t> dio_bytes_{0};
    std::atomic<uint64_t> dio_ns_{0};
    std::atomic<uint64_t> allocated_bytes_{0};
};

} // namespace stream_moe
