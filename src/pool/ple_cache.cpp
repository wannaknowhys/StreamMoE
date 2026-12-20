#include "pool/ple_cache.h"
#include "common/logger.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace stream_moe {

bool parse_ple_cache_spec(const char* spec, size_t& out_bytes, bool& out_enabled, std::string& err) {
    out_bytes = 0;
    out_enabled = false;
    err.clear();
    if (!spec || !*spec) return true;

    std::string s(spec);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.empty()) return true;

    std::string upper = s;
    for (char& c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (upper == "DIRECT" || upper == "NONE") {
        out_enabled = true;
        out_bytes = 0;
        return true;
    }

    std::string num_str = s;
    const size_t colon = s.find(':');
    if (colon != std::string::npos) {
        std::string dev = s.substr(0, colon);
        for (char& c : dev) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        if (dev != "RAM" && dev != "CPU") {
            err = "unsupported --ple-cache device '" + s.substr(0, colon) + "' (expected RAM:<MB> or direct)";
            return false;
        }
        num_str = s.substr(colon + 1);
    }

    if (num_str.empty()) {
        err = "missing size in --ple-cache '" + s + "' (expected RAM:<MB> or direct)";
        return false;
    }
    char* endp = nullptr;
    const unsigned long long mb = std::strtoull(num_str.c_str(), &endp, 10);
    if (!endp || *endp != '\0') {
        err = "invalid --ple-cache size '" + s + "' (expected MiB >= 0 or direct, e.g. RAM:2048, RAM:0, direct)";
        return false;
    }
    out_enabled = true;
    out_bytes = static_cast<size_t>(mb) * 1024ull * 1024ull;
    return true;
}

ple_cache::~ple_cache() {
    if (prefetch_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> alk(async_mtx_);
            async_stop_ = true;
        }
        async_cv_.notify_all();
        prefetch_thread_.join();
    }
    if (const char* prof_env = std::getenv("STREAM_MOE_SCHED_PROFILE");
        prof_env && prof_env[0] != '\0' && std::strtoll(prof_env, nullptr, 10) > 0) {
        const ple_cache_stats_t s = stats();
        const double hit_pct = s.total_lookups ? (100.0 * static_cast<double>(s.cache_hits) / static_cast<double>(s.total_lookups)) : 0.0;
        std::fprintf(stderr,
                     "[stream_moe] ple_prof lookups=%llu hits=%llu(%.1f%%) misses=%llu evict=%llu "
                     "dio_reads=%llu dio_mb=%.2f dio_ms=%.1f slots=%llu/%llu\n",
                     static_cast<unsigned long long>(s.total_lookups),
                     static_cast<unsigned long long>(s.cache_hits), hit_pct,
                     static_cast<unsigned long long>(s.cache_misses),
                     static_cast<unsigned long long>(s.evictions),
                     static_cast<unsigned long long>(s.dio_reads),
                     static_cast<double>(s.dio_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(s.dio_ns) * 1e-6,
                     static_cast<unsigned long long>(s.slots_used),
                     static_cast<unsigned long long>(s.slots_cap));
        std::fflush(stderr);
    }
    if (staging_) {
        async_dio_engine::free_aligned(staging_);
        staging_ = nullptr;
        staging_bytes_ = 0;
    }
    for (chunk_t& c : chunks_) {
        if (c.data) {
            async_dio_engine::free_aligned(c.data);
            c.data = nullptr;
        }
    }
    chunks_.clear();
    if (bg_staging_) {
        async_dio_engine::free_aligned(bg_staging_);
        bg_staging_ = nullptr;
        bg_staging_bytes_ = 0;
    }
    if (bg_dio_) {
        for (dio_file_t* f : bg_shards_) {
            if (f) bg_dio_->close_file(f);
        }
        bg_shards_.clear();
        bg_dio_.reset();
    }
    if (dio_) {
        for (dio_file_t* f : shards_) {
            if (f) dio_->close_file(f);
        }
        shards_.clear();
        dio_.reset();
    }
}

void ple_cache::update_allocated_bytes() {
    size_t total = hash_table_.size() * sizeof(hash_entry_t);
    for (const chunk_t& c : chunks_) {
        total += c.data_bytes + c.meta.size() * sizeof(slot_meta_t);
    }
    allocated_bytes_.store(static_cast<uint64_t>(total), std::memory_order_relaxed);
}

bool ple_cache::grow_one_chunk() {
    if (allocated_slots_ >= max_slots_) return false;
    const size_t n = std::min<size_t>(kChunkSlots, max_slots_ - allocated_slots_);
    const size_t dbytes = ((n * slot_stride_) + 4095u) & ~size_t(4095u);

    uint8_t* raw = static_cast<uint8_t*>(async_dio_engine::alloc_aligned(dbytes));
    if (!raw) {
        LOG_WARN("ple_cache: failed to allocate chunk of " << dbytes << " bytes");
        return false;
    }

    chunk_t ch;
    ch.data = raw;
    ch.data_bytes = dbytes;
    try {
        ch.meta.assign(n, slot_meta_t{});
        chunks_.push_back(std::move(ch));
    } catch (const std::bad_alloc&) {
        async_dio_engine::free_aligned(raw);
        LOG_WARN("ple_cache: failed to allocate chunk metadata for " << n << " slots");
        return false;
    }

    allocated_slots_ += n;
    update_allocated_bytes();
    return true;
}

bool ple_cache::init(const ple_cache_config_t& cfg) {
    if (cfg.n_rows == 0 || cfg.ne0 <= 0 || cfg.row_bytes == 0 ||
        cfg.srcs.empty() || cfg.shard_paths.empty()) {
        LOG_ERROR("ple_cache: invalid config (budget=" << cfg.budget_bytes
                  << " n_rows=" << cfg.n_rows << " row_bytes=" << cfg.row_bytes << ")");
        return false;
    }

    cfg_ = cfg;
    row_bytes_ = cfg.row_bytes;
    slot_stride_ = (row_bytes_ + 7u) & ~size_t(7u);
    direct_mode_ = (cfg.budget_bytes == 0);

    if (direct_mode_) {
        max_slots_ = 0;
        max_table_cap_ = 0;
        allocated_slots_ = 0;
        used_slots_ = 0;
        allocated_bytes_.store(0, std::memory_order_relaxed);

        dio_ = async_dio_engine::create(64);
        if (!dio_) {
            LOG_ERROR("ple_cache: failed to create async_dio_engine");
            return false;
        }
        shards_.reserve(cfg_.shard_paths.size());
        for (const auto& path : cfg_.shard_paths) {
            dio_file_t* f = dio_->open_file(path);
            if (!f) {
                LOG_ERROR("ple_cache: failed to open shard '" << path << "'");
                return false;
            }
            shards_.push_back(f);
        }
        if (!ensure_staging(2u * 1024u * 1024u)) {
            LOG_ERROR("ple_cache: failed to allocate DIO staging buffer");
            return false;
        }
        const bool direct_ok = !shards_.empty() && shards_[0] && shards_[0]->is_direct;
        std::fprintf(stderr,
                     "route B: PLE cache active (direct-read, zero-cache + %.1f MiB staging, %llu rows, row=%zu B, type=%s, direct_io=%s)\n",
                     static_cast<double>(staging_bytes_) / (1024.0 * 1024.0),
                     static_cast<unsigned long long>(cfg_.n_rows),
                     row_bytes_, ggml_type_name(cfg_.type), direct_ok ? "on" : "buffered");
        return true;
    }

    // Solve strictly for the maximum (max_slots_, max_table_cap_) whose worst-case
    // full-capacity footprint (payload + 16B meta + power-of-2 hash table at <= 0.70
    // load factor) never exceeds cfg.budget_bytes.
    const size_t per_slot = slot_stride_ + sizeof(slot_meta_t);
    size_t best_slots = 0;
    size_t best_tcap  = 0;
    const size_t row_limit = std::min<size_t>(
        static_cast<size_t>(std::min<uint64_t>(cfg.n_rows, 0xFFFFFFFDull)),
        size_t(0xFFFFFFFDu));

    for (size_t tcap = 1024u; tcap <= (size_t(1) << 31); tcap <<= 1) {
        const size_t hash_bytes = tcap * sizeof(hash_entry_t);
        if (hash_bytes >= cfg.budget_bytes) break;
        const size_t avail_slots = (cfg.budget_bytes - hash_bytes) / per_slot;
        const size_t load_cap    = (tcap * 7ull) / 10ull;
        const size_t cand        = std::min(std::min(avail_slots, load_cap), row_limit);
        if (cand > best_slots) {
            best_slots = cand;
            best_tcap  = tcap;
        }
        if (tcap == (size_t(1) << 31)) break;
    }

    if (best_slots == 0 || best_tcap == 0) {
        LOG_ERROR("ple_cache: budget " << cfg.budget_bytes << " bytes too small for a single slot");
        return false;
    }

    max_slots_       = best_slots;
    max_table_cap_   = best_tcap;
    allocated_slots_ = 0;
    used_slots_      = 0;

    // Start small (<= 16K hash entries = 128 KiB, 1 slot chunk <= 5.5 MiB) and grow on demand.
    const size_t init_tcap = std::min<size_t>(max_table_cap_, 16384u);
    try {
        hash_table_.assign(init_tcap, hash_entry_t{});
    } catch (const std::bad_alloc&) {
        LOG_ERROR("ple_cache: failed to allocate initial hash table (" << init_tcap << " entries)");
        return false;
    }
    table_mask_ = static_cast<uint32_t>(init_tcap - 1u);

    const size_t max_chunks = (max_slots_ + kChunkSlots - 1u) / kChunkSlots;
    chunks_.reserve(max_chunks);
    if (!grow_one_chunk()) {
        LOG_ERROR("ple_cache: failed to allocate initial slot chunk");
        return false;
    }

    for (uint32_t f = 0; f <= kMaxFreq; ++f) {
        bucket_head_[f] = kInvalidSlot;
        bucket_tail_[f] = kInvalidSlot;
    }
    min_freq_           = 1;
    cur_epoch_          = 0;
    access_since_decay_ = 0;
    decay_interval_     = std::max<uint64_t>(static_cast<uint64_t>(max_slots_) * 2ULL, 1000000ULL);

    // Dedicated DIO engine for PLE so it never races with the expert scheduler's IOCP/io_uring.
    dio_ = async_dio_engine::create(64);
    if (!dio_) {
        LOG_ERROR("ple_cache: failed to create async_dio_engine");
        return false;
    }
    shards_.reserve(cfg_.shard_paths.size());
    for (const auto& path : cfg_.shard_paths) {
        dio_file_t* f = dio_->open_file(path);
        if (!f) {
            LOG_ERROR("ple_cache: failed to open shard '" << path << "'");
            return false;
        }
        shards_.push_back(f);
    }

    // Pre-allocate a 2 MiB 4KB-aligned staging buffer for coalesced Direct I/O waves.
    if (!ensure_staging(2u * 1024u * 1024u)) {
        LOG_ERROR("ple_cache: failed to allocate DIO staging buffer");
        return false;
    }

    const double init_mb = static_cast<double>(allocated_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0);
    const double cap_mb  = static_cast<double>(
        max_slots_ * per_slot + max_table_cap_ * sizeof(hash_entry_t)) / (1024.0 * 1024.0);
    const bool direct_ok = !shards_.empty() && shards_[0] && shards_[0]->is_direct;
    std::fprintf(stderr,
                 "route B: PLE cache active (Aging-LFU, %.1f MiB init / %.1f MiB cap, up to %zu / %llu rows [%.2f%%], row=%zu B, type=%s, direct_io=%s)\n",
                 init_mb, cap_mb, max_slots_, static_cast<unsigned long long>(cfg_.n_rows),
                 100.0 * static_cast<double>(max_slots_) / static_cast<double>(cfg_.n_rows),
                 row_bytes_, ggml_type_name(cfg_.type), direct_ok ? "on" : "buffered");
    return true;
}

bool ple_cache::ensure_staging(size_t bytes) {
    const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
    if (staging_ && staging_bytes_ >= aligned) return true;
    uint8_t* p = static_cast<uint8_t*>(async_dio_engine::alloc_aligned(aligned));
    if (!p) return false;
    if (staging_) async_dio_engine::free_aligned(staging_);
    staging_ = p;
    staging_bytes_ = aligned;
    return true;
}

void ple_cache::maybe_grow_hash() {
    const size_t cur_cap = hash_table_.size();
    if (cur_cap >= max_table_cap_) return;
    if (used_slots_ * 10u <= cur_cap * 7u) return;

    const size_t new_cap = std::min(cur_cap * 2u, max_table_cap_);
    std::vector<hash_entry_t> next;
    try {
        next.assign(new_cap, hash_entry_t{});
    } catch (const std::bad_alloc&) {
        LOG_WARN("ple_cache: hash table grow to " << new_cap << " failed, continuing at current size");
        return;
    }

    const uint32_t new_mask = static_cast<uint32_t>(new_cap - 1u);
    for (const hash_entry_t& e : hash_table_) {
        if (e.key == kEmptyKey) continue;
        uint32_t idx = hash_row_id(e.key) & new_mask;
        while (next[idx].key != kEmptyKey) {
            idx = (idx + 1u) & new_mask;
        }
        next[idx] = e;
    }
    hash_table_.swap(next);
    table_mask_ = new_mask;
    update_allocated_bytes();
}

uint32_t ple_cache::map_find(uint32_t row_id) const {
    uint32_t idx = hash_row_id(row_id) & table_mask_;
    for (;;) {
        const hash_entry_t& e = hash_table_[idx];
        if (e.key == row_id) return e.slot;
        if (e.key == kEmptyKey) return kInvalidSlot;
        idx = (idx + 1u) & table_mask_;
    }
}

void ple_cache::map_insert(uint32_t row_id, uint32_t slot) {
    maybe_grow_hash();
    uint32_t idx = hash_row_id(row_id) & table_mask_;
    for (;;) {
        hash_entry_t& e = hash_table_[idx];
        if (e.key == kEmptyKey || e.key == row_id) {
            e.key = row_id;
            e.slot = slot;
            return;
        }
        idx = (idx + 1u) & table_mask_;
    }
}

void ple_cache::map_erase(uint32_t row_id) {
    uint32_t idx = hash_row_id(row_id) & table_mask_;
    for (;;) {
        if (hash_table_[idx].key == row_id) break;
        if (hash_table_[idx].key == kEmptyKey) return;
        idx = (idx + 1u) & table_mask_;
    }
    // Backward-shift deletion: keeps probe chains compact with zero tombstones.
    uint32_t hole = idx;
    uint32_t cur = (hole + 1u) & table_mask_;
    for (;;) {
        const hash_entry_t e = hash_table_[cur];
        if (e.key == kEmptyKey) {
            hash_table_[hole].key = kEmptyKey;
            hash_table_[hole].slot = kInvalidSlot;
            return;
        }
        const uint32_t ideal = hash_row_id(e.key) & table_mask_;
        const uint32_t dist_cur  = (cur  - ideal) & table_mask_;
        const uint32_t dist_hole = (hole - ideal) & table_mask_;
        if (dist_hole < dist_cur) {
            hash_table_[hole] = e;
            hole = cur;
        }
        cur = (cur + 1u) & table_mask_;
    }
}

void ple_cache::bucket_unlink(uint32_t slot) {
    slot_meta_t& m = slot_meta(slot);
    const uint8_t f = m.freq;
    if (m.prev != kInvalidSlot) {
        slot_meta(m.prev).next = m.next;
    } else {
        bucket_head_[f] = m.next;
    }
    if (m.next != kInvalidSlot) {
        slot_meta(m.next).prev = m.prev;
    } else {
        bucket_tail_[f] = m.prev;
    }
    m.prev = kInvalidSlot;
    m.next = kInvalidSlot;
}

void ple_cache::bucket_push_head(uint32_t slot, uint8_t freq) {
    slot_meta_t& m = slot_meta(slot);
    m.freq = freq;
    m.prev = kInvalidSlot;
    m.next = bucket_head_[freq];
    if (bucket_head_[freq] != kInvalidSlot) {
        slot_meta(bucket_head_[freq]).prev = slot;
    } else {
        bucket_tail_[freq] = slot;
    }
    bucket_head_[freq] = slot;
}

void ple_cache::touch_slot(uint32_t slot) {
    slot_meta_t& m = slot_meta(slot);
    const uint8_t old_f = m.freq;
    const uint8_t new_f = (old_f < kMaxFreq) ? static_cast<uint8_t>(old_f + 1u) : kMaxFreq;
    bucket_unlink(slot);
    bucket_push_head(slot, new_f);
    if (old_f == min_freq_ && bucket_head_[old_f] == kInvalidSlot) {
        while (min_freq_ < kMaxFreq && bucket_head_[min_freq_] == kInvalidSlot) {
            ++min_freq_;
        }
    }
}

void ple_cache::age_decay_all() {
    for (uint32_t f = 0; f <= kMaxFreq; ++f) {
        bucket_head_[f] = kInvalidSlot;
        bucket_tail_[f] = kInvalidSlot;
    }
    min_freq_ = kMaxFreq;
    for (uint32_t s = 0; s < static_cast<uint32_t>(used_slots_); ++s) {
        slot_meta_t& m = slot_meta(s);
        if (m.row_id == kEmptyKey) continue;
        uint8_t nf = static_cast<uint8_t>(m.freq >> 1);
        if (nf == 0) nf = 1;
        bucket_push_head(s, nf);
        if (nf < min_freq_) min_freq_ = nf;
    }
    if (used_slots_ == 0) min_freq_ = 1;
    access_since_decay_ = 0;
}

uint32_t ple_cache::alloc_or_evict_slot() {
    if (used_slots_ < max_slots_) {
        if (used_slots_ == allocated_slots_) {
            if (!grow_one_chunk()) {
                // System OOM during lazy chunk growth: clamp cap to currently allocated slots and evict.
                max_slots_ = allocated_slots_;
            }
        }
        if (used_slots_ < allocated_slots_) {
            const uint32_t s = static_cast<uint32_t>(used_slots_++);
            slot_meta_t& m = slot_meta(s);
            m.prev = kInvalidSlot;
            m.next = kInvalidSlot;
            return s;
        }
    }

    // Evict from lowest-frequency bucket tail (LRU-within-LFU), skipping current-epoch pinned slots.
    uint32_t victim = kInvalidSlot;
    for (uint32_t f = min_freq_; f <= kMaxFreq && victim == kInvalidSlot; ++f) {
        uint32_t cur = bucket_tail_[f];
        while (cur != kInvalidSlot) {
            const slot_meta_t& cm = slot_meta(cur);
            if (cm.pin_epoch != cur_epoch_ && (cm.flags & kSlotFlagPrefetched) == 0) {
                victim = cur;
                break;
            }
            cur = cm.prev;
        }
    }
    // Fallback if every single slot was touched in this same batch (extremely rare).
    if (victim == kInvalidSlot) {
        for (uint32_t f = 1; f <= kMaxFreq; ++f) {
            if (bucket_tail_[f] != kInvalidSlot) {
                victim = bucket_tail_[f];
                break;
            }
        }
    }

    bucket_unlink(victim);
    map_erase(slot_meta(victim).row_id);
    evictions_.fetch_add(1, std::memory_order_relaxed);
    return victim;
}

bool ple_cache::locate_row(uint32_t row_id, row_loc_t& out) const {
    const uint64_t byte_off = static_cast<uint64_t>(row_id) * static_cast<uint64_t>(row_bytes_);
    if (cfg_.srcs.size() == 1) {
        const src_seg_t& seg = cfg_.srcs[0];
        if (byte_off + row_bytes_ > seg.len) return false;
        out.shard_idx = seg.file;
        out.file_off = seg.off + byte_off;
        return true;
    }
    for (const src_seg_t& seg : cfg_.srcs) {
        if (byte_off >= seg.in_off && byte_off + row_bytes_ <= seg.in_off + seg.len) {
            out.shard_idx = seg.file;
            out.file_off = seg.off + (byte_off - seg.in_off);
            return true;
        }
    }
    return false;
}

bool ple_cache::fetch_missing_rows(const std::vector<uint32_t>& missing) {
    if (missing.empty()) return true;

    const auto t0 = std::chrono::steady_clock::now();

    auto& items = tmp_fetch_items_;
    items.clear();
    items.reserve(missing.size());
    for (uint32_t rid : missing) {
        row_loc_t loc;
        if (!locate_row(rid, loc)) {
            LOG_ERROR("ple_cache: row_id " << rid << " out of tensor segment bounds");
            return false;
        }
        items.push_back({ rid, loc.shard_idx, loc.file_off, 0u });
    }

    std::sort(items.begin(), items.end(), [](const fetch_item_t& a, const fetch_item_t& b) {
        if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
        return a.file_off < b.file_off;
    });

    // Coalesce into 4KB-aligned spans (merge gaps <= 4KB, cap span <= 256KB).
    constexpr uint64_t kAlign   = 4096ull;
    constexpr uint64_t kMaxGap  = 4096ull;
    constexpr uint64_t kMaxSpan = 256ull * 1024ull;

    auto& spans = tmp_spans_;
    spans.clear();
    spans.reserve(items.size());

    size_t i = 0;
    while (i < items.size()) {
        const uint32_t sh = items[i].shard_idx;
        const uint64_t start_aligned = items[i].file_off & ~(kAlign - 1ull);
        uint64_t end_aligned = (items[i].file_off + row_bytes_ + kAlign - 1ull) & ~(kAlign - 1ull);
        size_t j = i + 1;
        while (j < items.size() && items[j].shard_idx == sh) {
            const uint64_t next_start = items[j].file_off & ~(kAlign - 1ull);
            const uint64_t next_end = (items[j].file_off + row_bytes_ + kAlign - 1ull) & ~(kAlign - 1ull);
            if (next_start <= end_aligned + kMaxGap && (next_end - start_aligned) <= kMaxSpan) {
                if (next_end > end_aligned) end_aligned = next_end;
                ++j;
            } else {
                break;
            }
        }
        spans.push_back({ sh, start_aligned, end_aligned - start_aligned, i, j - i });
        i = j;
    }

    // Submit spans in QD=64 waves.
    constexpr size_t kWaveMax = 64;
    auto& reqs = tmp_reqs_;
    auto& done = tmp_done_;
    auto& span_buf_off = tmp_span_buf_off_;
    if (done.size() < kWaveMax) done.assign(kWaveMax, nullptr);

    size_t s_idx = 0;
    uint64_t total_reads = 0;
    uint64_t total_bytes = 0;

    while (s_idx < spans.size()) {
        const size_t wave_n = std::min(kWaveMax, spans.size() - s_idx);
        size_t wave_bytes = 0;
        span_buf_off.resize(wave_n);
        for (size_t w = 0; w < wave_n; ++w) {
            span_buf_off[w] = wave_bytes;
            wave_bytes += static_cast<size_t>(spans[s_idx + w].aligned_len);
        }
        if (!ensure_staging(wave_bytes)) {
            LOG_ERROR("ple_cache: staging buffer resize failed for " << wave_bytes << " bytes");
            return false;
        }

        reqs.assign(wave_n, aio_req_t{});
        for (size_t w = 0; w < wave_n; ++w) {
            const dio_span_t& sp = spans[s_idx + w];
            reqs[w].file        = shards_[sp.shard_idx];
            reqs[w].file_offset = sp.aligned_off;
            reqs[w].aligned_buf = staging_ + span_buf_off[w];
            reqs[w].aligned_len = static_cast<uint32_t>(sp.aligned_len);
            reqs[w].user_data   = reinterpret_cast<void*>(w);
        }

        const int32_t submitted = dio_->submit_batch(reqs.data(), static_cast<uint32_t>(wave_n));
        if (submitted != static_cast<int32_t>(wave_n)) {
            LOG_ERROR("ple_cache: DIO submit_batch returned " << submitted << " expected " << wave_n);
            return false;
        }

        size_t completed = 0;
        while (completed < wave_n) {
            const uint32_t rem = static_cast<uint32_t>(wave_n - completed);
            const uint32_t got = dio_->wait_events(done.data(), rem, 1u, 0xFFFFFFFFu);
            if (got == 0) {
                LOG_ERROR("ple_cache: DIO wait_events returned 0");
                return false;
            }
            for (uint32_t e = 0; e < got; ++e) {
                if (!done[e] || done[e]->error_code != 0) {
                    LOG_ERROR("ple_cache: DIO read error code=" << (done[e] ? done[e]->error_code : -1));
                    return false;
                }
            }
            completed += static_cast<size_t>(got);
        }

        total_reads += wave_n;
        total_bytes += wave_bytes;

        // Scatter fetched rows from aligned staging into cache slots.
        for (size_t w = 0; w < wave_n; ++w) {
            const dio_span_t& sp = spans[s_idx + w];
            const uint8_t* base = staging_ + span_buf_off[w];
            for (size_t k = 0; k < sp.item_count; ++k) {
                const fetch_item_t& it = items[sp.first_item + k];
                const size_t rel = static_cast<size_t>(it.file_off - sp.aligned_off);
                const uint32_t slot = alloc_or_evict_slot();
                std::memcpy(slot_data(slot), base + rel, row_bytes_);
                slot_meta_t& m = slot_meta(slot);
                m.row_id = it.row_id;
                m.pin_epoch = cur_epoch_;
                m.flags = 0;
                map_insert(it.row_id, slot);
                bucket_push_head(slot, 1);
                min_freq_ = 1;
            }
        }

        s_idx += wave_n;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    dio_reads_.fetch_add(total_reads, std::memory_order_relaxed);
    dio_bytes_.fetch_add(total_bytes, std::memory_order_relaxed);
    dio_ns_.fetch_add(ns, std::memory_order_relaxed);
    return true;
}

void ple_cache::wait_async_idle() {
    std::unique_lock<std::mutex> alk(async_mtx_);
    async_cv_.wait(alk, [this]() { return async_job_done_gen_ == async_job_gen_; });
}

bool ple_cache::fetch_direct_slice(const int32_t* ids, size_t n_ids,
                                   size_t& budget_rows_rem,
                                   std::vector<uint32_t>& out_ids,
                                   std::vector<uint8_t>& out_data) {
    out_ids.clear();
    if (!ids || n_ids == 0 || row_bytes_ == 0) return true;
    const auto t0 = std::chrono::steady_clock::now();

    tmp_missing_.clear();
    tmp_missing_.reserve(n_ids);
    for (size_t i = 0; i < n_ids; ++i) {
        const int32_t raw_id = ids[i];
        if (raw_id < 0 || static_cast<uint64_t>(raw_id) >= cfg_.n_rows) continue;
        tmp_missing_.push_back(static_cast<uint32_t>(raw_id));
    }
    if (tmp_missing_.empty()) return true;

    std::sort(tmp_missing_.begin(), tmp_missing_.end());
    tmp_missing_.erase(std::unique(tmp_missing_.begin(), tmp_missing_.end()), tmp_missing_.end());

    // Bound transient ubatch buffer so huge prefill batches on large-row models
    // (e.g. DeepSeek-V4.1 Engram 264 B/row) never spike host RAM.
    if (tmp_missing_.size() > budget_rows_rem) {
        return true;
    }

    auto& items = tmp_fetch_items_;
    items.clear();
    items.reserve(tmp_missing_.size());
    for (size_t idx = 0; idx < tmp_missing_.size(); ++idx) {
        const uint32_t rid = tmp_missing_[idx];
        row_loc_t loc;
        if (!locate_row(rid, loc)) continue;
        items.push_back({ rid, loc.shard_idx, loc.file_off, idx });
    }
    if (items.empty()) return true;

    std::sort(items.begin(), items.end(), [](const fetch_item_t& a, const fetch_item_t& b) {
        if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
        return a.file_off < b.file_off;
    });

    constexpr uint64_t kAlign   = 4096ull;
    constexpr uint64_t kMaxGap  = 4096ull;
    constexpr uint64_t kMaxSpan = 256ull * 1024ull;

    auto& spans = tmp_spans_;
    spans.clear();
    spans.reserve(items.size());

    size_t i = 0;
    while (i < items.size()) {
        const uint32_t sh = items[i].shard_idx;
        const uint64_t start_aligned = items[i].file_off & ~(kAlign - 1ull);
        uint64_t end_aligned = (items[i].file_off + row_bytes_ + kAlign - 1ull) & ~(kAlign - 1ull);
        size_t j = i + 1;
        while (j < items.size() && items[j].shard_idx == sh) {
            const uint64_t next_start = items[j].file_off & ~(kAlign - 1ull);
            const uint64_t next_end = (items[j].file_off + row_bytes_ + kAlign - 1ull) & ~(kAlign - 1ull);
            if (next_start <= end_aligned + kMaxGap && (next_end - start_aligned) <= kMaxSpan) {
                if (next_end > end_aligned) end_aligned = next_end;
                ++j;
            } else {
                break;
            }
        }
        spans.push_back({ sh, start_aligned, end_aligned - start_aligned, i, j - i });
        i = j;
    }

    out_data.resize(tmp_missing_.size() * row_bytes_);

    constexpr size_t kWaveMax = 64;
    auto& reqs = tmp_reqs_;
    auto& done = tmp_done_;
    auto& span_buf_off = tmp_span_buf_off_;
    if (done.size() < kWaveMax) done.assign(kWaveMax, nullptr);

    size_t s_idx = 0;
    uint64_t total_reads = 0;
    uint64_t total_bytes = 0;

    while (s_idx < spans.size()) {
        const size_t wave_n = std::min(kWaveMax, spans.size() - s_idx);
        size_t wave_bytes = 0;
        span_buf_off.resize(wave_n);
        for (size_t w = 0; w < wave_n; ++w) {
            span_buf_off[w] = wave_bytes;
            wave_bytes += static_cast<size_t>(spans[s_idx + w].aligned_len);
        }
        if (!ensure_staging(wave_bytes)) {
            LOG_ERROR("ple_cache: staging buffer resize failed for " << wave_bytes << " bytes");
            return false;
        }

        reqs.assign(wave_n, aio_req_t{});
        for (size_t w = 0; w < wave_n; ++w) {
            const dio_span_t& sp = spans[s_idx + w];
            reqs[w].file        = shards_[sp.shard_idx];
            reqs[w].file_offset = sp.aligned_off;
            reqs[w].aligned_buf = staging_ + span_buf_off[w];
            reqs[w].aligned_len = static_cast<uint32_t>(sp.aligned_len);
            reqs[w].user_data   = reinterpret_cast<void*>(w);
        }

        const int32_t submitted = dio_->submit_batch(reqs.data(), static_cast<uint32_t>(wave_n));
        if (submitted != static_cast<int32_t>(wave_n)) {
            LOG_ERROR("ple_cache: DIO submit_batch returned " << submitted << " expected " << wave_n);
            return false;
        }

        size_t completed = 0;
        while (completed < wave_n) {
            const uint32_t rem = static_cast<uint32_t>(wave_n - completed);
            const uint32_t got = dio_->wait_events(done.data(), rem, 1u, 0xFFFFFFFFu);
            if (got == 0) {
                LOG_ERROR("ple_cache: DIO wait_events returned 0");
                return false;
            }
            for (uint32_t e = 0; e < got; ++e) {
                if (!done[e] || done[e]->error_code != 0) {
                    LOG_ERROR("ple_cache: DIO read error code=" << (done[e] ? done[e]->error_code : -1));
                    return false;
                }
            }
            completed += static_cast<size_t>(got);
        }

        total_reads += wave_n;
        total_bytes += wave_bytes;

        for (size_t w = 0; w < wave_n; ++w) {
            const dio_span_t& sp = spans[s_idx + w];
            const uint8_t* base = staging_ + span_buf_off[w];
            for (size_t k = 0; k < sp.item_count; ++k) {
                const fetch_item_t& it = items[sp.first_item + k];
                const uint8_t* raw = base + static_cast<size_t>(it.file_off - sp.aligned_off);
                std::memcpy(out_data.data() + it.out_idx * row_bytes_, raw, row_bytes_);
            }
        }
        s_idx += wave_n;
    }

    out_ids.assign(tmp_missing_.begin(), tmp_missing_.end());
    budget_rows_rem -= out_ids.size();

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    dio_reads_.fetch_add(total_reads, std::memory_order_relaxed);
    dio_bytes_.fetch_add(total_bytes, std::memory_order_relaxed);
    dio_ns_.fetch_add(ns, std::memory_order_relaxed);
    return true;
}

bool ple_cache::ensure_bg_dio() {
    if (bg_dio_) return true;
    if (bg_dio_failed_) return false;
    auto eng = async_dio_engine::create();
    if (!eng) {
        LOG_WARN("ple_cache: failed to create background async_dio_engine, falling back to sync");
        bg_dio_failed_ = true;
        return false;
    }
    std::vector<dio_file_t*> opened;
    opened.reserve(cfg_.shard_paths.size());
    for (const auto& path : cfg_.shard_paths) {
        dio_file_t* f = eng->open_file(path);
        if (!f) {
            LOG_WARN("ple_cache: bg DIO failed to open shard '" << path << "', falling back to sync");
            for (dio_file_t* of : opened) eng->close_file(of);
            bg_dio_failed_ = true;
            return false;
        }
        opened.push_back(f);
    }
    bg_dio_ = std::move(eng);
    bg_shards_ = std::move(opened);
    if (!ensure_bg_staging(4u * 1024u * 1024u)) {
        LOG_WARN("ple_cache: bg DIO staging alloc failed, falling back to sync");
        for (dio_file_t* f : bg_shards_) bg_dio_->close_file(f);
        bg_shards_.clear();
        bg_dio_.reset();
        bg_dio_failed_ = true;
        return false;
    }
    return true;
}

bool ple_cache::ensure_bg_staging(size_t bytes) {
    const size_t aligned = (bytes + 4095ull) & ~4095ull;
    if (aligned <= bg_staging_bytes_ && bg_staging_) return true;
    uint8_t* nb = static_cast<uint8_t*>(async_dio_engine::alloc_aligned(aligned, 4096));
    if (!nb) return false;
    if (bg_staging_) async_dio_engine::free_aligned(bg_staging_);
    bg_staging_ = nb;
    bg_staging_bytes_ = aligned;
    return true;
}

void ple_cache::run_cached_wave_job(uint64_t cur_gen, size_t n_waves) {
    if (!ensure_bg_dio()) return;

    // Cap lookahead to 70% of cache capacity so prefetched waves never evict
    // unconsumed earlier waves (leaves >= 30% headroom for active execution).
    const size_t max_lookahead = std::max<size_t>(1, (max_slots_ * 7u) / 10u);

    constexpr uint64_t kAlign   = 4096ull;
    constexpr uint64_t kMaxGap  = 4096ull;
    constexpr uint64_t kMaxSpan = 256ull * 1024ull;
    constexpr size_t   kWaveMax = 64;
    if (bg_done_.size() < kWaveMax) bg_done_.assign(kWaveMax, nullptr);

    size_t off = 0;
    for (size_t w = 0; w < n_waves; ++w) {
        const size_t cnt = async_req_wave_counts_[w];
        {
            std::unique_lock<std::mutex> alk(async_mtx_);
            async_cv_.wait(alk, [&]() {
                if (async_stop_ || cached_cancel_gen_ >= cur_gen) return true;
                if (w <= cached_consumed_waves_) return true;
                return cached_in_flight_rows_ < max_lookahead;
            });
            if (async_stop_ || cached_cancel_gen_ >= cur_gen) return;
        }

        // Phase 1 (brief lock): identify unique missing row IDs for this wave.
        bg_missing_.clear();
        {
            std::lock_guard<std::mutex> lk(mutex_);
            const int32_t* wids = async_req_ids_.data() + off;
            for (size_t i = 0; i < cnt; ++i) {
                const int32_t raw_id = wids[i];
                if (raw_id < 0 || static_cast<uint64_t>(raw_id) >= cfg_.n_rows) continue;
                const uint32_t rid = static_cast<uint32_t>(raw_id);
                if (map_find(rid) == kInvalidSlot) {
                    bg_missing_.push_back(rid);
                }
            }
        }

        size_t inserted_this_wave = 0;
        if (!bg_missing_.empty()) {
            std::sort(bg_missing_.begin(), bg_missing_.end());
            bg_missing_.erase(std::unique(bg_missing_.begin(), bg_missing_.end()), bg_missing_.end());

            const auto t0 = std::chrono::steady_clock::now();
            bg_fetch_items_.clear();
            bg_fetch_items_.reserve(bg_missing_.size());
            for (uint32_t rid : bg_missing_) {
                row_loc_t loc;
                if (!locate_row(rid, loc)) continue;
                bg_fetch_items_.push_back({ rid, loc.shard_idx, loc.file_off, 0u });
            }
            std::sort(bg_fetch_items_.begin(), bg_fetch_items_.end(),
                [](const fetch_item_t& a, const fetch_item_t& b) {
                    if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
                    return a.file_off < b.file_off;
                });

            bg_spans_.clear();
            bg_spans_.reserve(bg_fetch_items_.size());
            size_t i = 0;
            while (i < bg_fetch_items_.size()) {
                const uint32_t sh = bg_fetch_items_[i].shard_idx;
                const uint64_t start_aligned = bg_fetch_items_[i].file_off & ~(kAlign - 1ull);
                uint64_t end_aligned = (bg_fetch_items_[i].file_off + row_bytes_ + kAlign - 1ull) & ~(kAlign - 1ull);
                size_t j = i + 1;
                while (j < bg_fetch_items_.size() && bg_fetch_items_[j].shard_idx == sh) {
                    const uint64_t next_start = bg_fetch_items_[j].file_off & ~(kAlign - 1ull);
                    const uint64_t next_end = (bg_fetch_items_[j].file_off + row_bytes_ + kAlign - 1ull) & ~(kAlign - 1ull);
                    if (next_start <= end_aligned + kMaxGap && (next_end - start_aligned) <= kMaxSpan) {
                        if (next_end > end_aligned) end_aligned = next_end;
                        ++j;
                    } else {
                        break;
                    }
                }
                bg_spans_.push_back({ sh, start_aligned, end_aligned - start_aligned, i, j - i });
                i = j;
            }

            uint64_t total_reads = 0;
            uint64_t total_bytes = 0;
            size_t s_idx = 0;
            while (s_idx < bg_spans_.size()) {
                {
                    std::lock_guard<std::mutex> alk(async_mtx_);
                    if (async_stop_ || cached_cancel_gen_ >= cur_gen) return;
                }

                const size_t wave_n = std::min(kWaveMax, bg_spans_.size() - s_idx);
                size_t wave_bytes = 0;
                bg_span_buf_off_.resize(wave_n);
                for (size_t k = 0; k < wave_n; ++k) {
                    bg_span_buf_off_[k] = wave_bytes;
                    wave_bytes += static_cast<size_t>(bg_spans_[s_idx + k].aligned_len);
                }
                if (!ensure_bg_staging(wave_bytes)) {
                    LOG_ERROR("ple_cache: bg staging resize failed for " << wave_bytes << " bytes");
                    break;
                }

                // Phase 2 (lock-free DIO): submit & wait on dedicated bg_dio_.
                bg_reqs_.assign(wave_n, aio_req_t{});
                for (size_t k = 0; k < wave_n; ++k) {
                    const dio_span_t& sp = bg_spans_[s_idx + k];
                    bg_reqs_[k].file        = bg_shards_[sp.shard_idx];
                    bg_reqs_[k].file_offset = sp.aligned_off;
                    bg_reqs_[k].aligned_buf = bg_staging_ + bg_span_buf_off_[k];
                    bg_reqs_[k].aligned_len = static_cast<uint32_t>(sp.aligned_len);
                    bg_reqs_[k].user_data   = reinterpret_cast<void*>(k);
                }

                const int32_t submitted = bg_dio_->submit_batch(bg_reqs_.data(), static_cast<uint32_t>(wave_n));
                if (submitted != static_cast<int32_t>(wave_n)) {
                    LOG_ERROR("ple_cache: bg DIO submit_batch returned " << submitted << " expected " << wave_n);
                    break;
                }

                size_t completed = 0;
                bool io_ok = true;
                while (completed < wave_n) {
                    const uint32_t rem = static_cast<uint32_t>(wave_n - completed);
                    const uint32_t got = bg_dio_->wait_events(bg_done_.data(), rem, 1u, 0xFFFFFFFFu);
                    if (got == 0) { io_ok = false; break; }
                    for (uint32_t e = 0; e < got; ++e) {
                        if (!bg_done_[e] || bg_done_[e]->error_code != 0) {
                            io_ok = false;
                            break;
                        }
                    }
                    if (!io_ok) break;
                    completed += static_cast<size_t>(got);
                }
                if (!io_ok) break;

                total_reads += wave_n;
                total_bytes += wave_bytes;

                // Phase 3 (brief lock): scatter fetched rows into cache slots.
                {
                    std::lock_guard<std::mutex> lk(mutex_);
                    for (size_t k = 0; k < wave_n; ++k) {
                        const dio_span_t& sp = bg_spans_[s_idx + k];
                        const uint8_t* base = bg_staging_ + bg_span_buf_off_[k];
                        for (size_t m_idx = 0; m_idx < sp.item_count; ++m_idx) {
                            const fetch_item_t& it = bg_fetch_items_[sp.first_item + m_idx];
                            if (map_find(it.row_id) != kInvalidSlot) continue;
                            const size_t rel = static_cast<size_t>(it.file_off - sp.aligned_off);
                            const uint32_t slot = alloc_or_evict_slot();
                            std::memcpy(slot_data(slot), base + rel, row_bytes_);
                            slot_meta_t& sm = slot_meta(slot);
                            sm.row_id = it.row_id;
                            sm.pin_epoch = 0;
                            sm.flags = kSlotFlagPrefetched;
                            map_insert(it.row_id, slot);
                            bucket_push_head(slot, 1);
                            min_freq_ = 1;
                            ++inserted_this_wave;
                        }
                    }
                }

                s_idx += wave_n;
            }

            const auto t1 = std::chrono::steady_clock::now();
            const uint64_t ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            dio_reads_.fetch_add(total_reads, std::memory_order_relaxed);
            dio_bytes_.fetch_add(total_bytes, std::memory_order_relaxed);
            dio_ns_.fetch_add(ns, std::memory_order_relaxed);
        }

        off += cnt;
        {
            std::lock_guard<std::mutex> alk(async_mtx_);
            if (w < cached_wave_inserted_.size()) {
                cached_wave_inserted_[w] = inserted_this_wave;
            }
            cached_in_flight_rows_ += inserted_this_wave;
            async_waves_done_ = w + 1;
        }
        async_cv_.notify_all();
    }
}

void ple_cache::async_prefetch_loop() {
    uint64_t last_gen = 0;
    for (;;) {
        uint64_t cur_gen = 0;
        size_t n_waves = 0;
        {
            std::unique_lock<std::mutex> alk(async_mtx_);
            async_cv_.wait(alk, [this, last_gen]() {
                return async_stop_ || async_job_gen_ != last_gen;
            });
            if (async_stop_) return;
            cur_gen = async_job_gen_;
            n_waves = async_total_waves_;
        }

        if (direct_mode_) {
            size_t budget_rows_rem = (row_bytes_ > 0) ? (kDirectBatchMaxBytes / row_bytes_) : 0;
            size_t off = 0;
            for (size_t w = 0; w < n_waves; ++w) {
                const size_t cnt = async_req_wave_counts_[w];
                fetch_direct_slice(async_req_ids_.data() + off, cnt, budget_rows_rem,
                                   direct_waves_[w].ids, direct_waves_[w].data);
                off += cnt;
                {
                    std::lock_guard<std::mutex> alk(async_mtx_);
                    async_waves_done_ = w + 1;
                }
                async_cv_.notify_all();
            }
        } else {
            run_cached_wave_job(cur_gen, n_waves);
        }

        {
            std::lock_guard<std::mutex> alk(async_mtx_);
            async_job_done_gen_ = cur_gen;
        }
        async_cv_.notify_all();
        last_gen = cur_gen;
    }
}

bool ple_cache::prefetch_rows_direct(const int32_t* ids, size_t n_ids) {
    if (!ids || n_ids == 0) return true;
    std::lock_guard<std::mutex> lk(mutex_);
    wait_async_idle();
    async_active_waves_ = 0;
    size_t budget_rows_rem = (row_bytes_ > 0) ? (kDirectBatchMaxBytes / row_bytes_) : 0;
    return fetch_direct_slice(ids, n_ids, budget_rows_rem, direct_batch_ids_, direct_batch_data_);
}

bool ple_cache::enqueue_cached_waves(const int32_t* ids, const size_t* wave_counts,
                                     size_t n_waves, bool is_prompt, bool only_if_idle) {
    size_t total = 0;
    for (size_t w = 0; w < n_waves; ++w) total += wave_counts[w];
    if (total == 0) return true;

    {
        std::lock_guard<std::mutex> alk(async_mtx_);
        if (only_if_idle && cached_prompt_active_ && cached_consumed_waves_ < async_total_waves_) {
            return true;
        }
        if (async_job_done_gen_ != async_job_gen_) {
            cached_cancel_gen_ = async_job_gen_;
        }
    }
    async_cv_.notify_all();
    wait_async_idle();

    if (!prefetch_thread_.joinable()) {
        async_stop_ = false;
        prefetch_thread_ = std::thread(&ple_cache::async_prefetch_loop, this);
    }

    async_req_ids_.assign(ids, ids + total);
    async_req_wave_counts_.assign(wave_counts, wave_counts + n_waves);
    cached_wave_inserted_.assign(n_waves, 0);

    {
        std::lock_guard<std::mutex> alk(async_mtx_);
        async_waves_done_      = 0;
        async_total_waves_     = n_waves;
        async_active_waves_    = n_waves;
        cached_consumed_waves_ = 0;
        cached_in_flight_rows_ = 0;
        cached_prompt_active_  = is_prompt;
        ++async_job_gen_;
    }
    async_cv_.notify_all();
    return true;
}

bool ple_cache::prefetch_prompt_waves(const int32_t* ids, const size_t* wave_counts,
                                      size_t n_waves, bool only_if_idle) {
    if (direct_mode_ || !ids || !wave_counts || n_waves == 0) return true;
    return enqueue_cached_waves(ids, wave_counts, n_waves, /*is_prompt=*/true, only_if_idle);
}

bool ple_cache::prefetch_rows_waves(const int32_t* ids, const size_t* wave_counts, size_t n_waves) {
    if (!ids || !wave_counts || n_waves == 0) return true;
    size_t total = 0;
    for (size_t w = 0; w < n_waves; ++w) total += wave_counts[w];
    if (total == 0) return true;

    if (!direct_mode_) {
        if (total <= kAsyncDirectThreshold) {
            // Fast hit-check for small decode waves: return immediately if all rows
            // are already cached; otherwise overlap background DIO with Layer 0 GPU
            // work (canceling any stale leftover prompt prefetch state via only_if_idle=false).
            bool any_miss = false;
            {
                std::lock_guard<std::mutex> lk(mutex_);
                for (size_t i = 0; i < total; ++i) {
                    const int32_t raw_id = ids[i];
                    if (raw_id < 0 || static_cast<uint64_t>(raw_id) >= cfg_.n_rows) {
                        continue;
                    }
                    if (map_find(static_cast<uint32_t>(raw_id)) == kInvalidSlot) {
                        any_miss = true;
                        break;
                    }
                }
            }
            if (!any_miss) return true;
            return enqueue_cached_waves(ids, wave_counts, n_waves, /*is_prompt=*/false, /*only_if_idle=*/false);
        }
        return enqueue_cached_waves(ids, wave_counts, n_waves, /*is_prompt=*/false, /*only_if_idle=*/true);
    }
    if (total <= kAsyncDirectThreshold) {
        return prefetch_rows_direct(ids, total);
    }

    std::lock_guard<std::mutex> lk(mutex_);
    wait_async_idle();

    if (!prefetch_thread_.joinable()) {
        async_stop_ = false;
        prefetch_thread_ = std::thread(&ple_cache::async_prefetch_loop, this);
    }

    async_req_ids_.assign(ids, ids + total);
    async_req_wave_counts_.assign(wave_counts, wave_counts + n_waves);
    if (direct_waves_.size() < n_waves) {
        direct_waves_.resize(n_waves);
    }
    direct_batch_ids_.clear();

    {
        std::lock_guard<std::mutex> alk(async_mtx_);
        async_waves_done_   = 0;
        async_total_waves_  = n_waves;
        async_active_waves_ = n_waves;
        ++async_job_gen_;
    }
    async_cv_.notify_all();
    return true;
}

bool ple_cache::prefetch_rows(const int32_t* ids, size_t n_ids) {
    if (!ids || n_ids == 0) return true;
    if (direct_mode_) return prefetch_rows_direct(ids, n_ids);
    std::lock_guard<std::mutex> lk(mutex_);
    ++cur_epoch_;

    tmp_missing_.clear();
    for (size_t i = 0; i < n_ids; ++i) {
        const int32_t raw_id = ids[i];
        if (raw_id < 0 || static_cast<uint64_t>(raw_id) >= cfg_.n_rows) continue;
        const uint32_t rid = static_cast<uint32_t>(raw_id);
        const uint32_t slot = map_find(rid);
        if (slot != kInvalidSlot) {
            slot_meta(slot).pin_epoch = cur_epoch_;
        } else {
            tmp_missing_.push_back(rid);
        }
    }
    if (tmp_missing_.empty()) return true;

    std::sort(tmp_missing_.begin(), tmp_missing_.end());
    tmp_missing_.erase(std::unique(tmp_missing_.begin(), tmp_missing_.end()), tmp_missing_.end());
    return fetch_missing_rows(tmp_missing_);
}

enum ggml_status ple_cache::exec_get_rows(ggml_tensor* dst) {
    if (!dst || dst->op != GGML_OP_GET_ROWS || !dst->src[0] || !dst->src[1]) {
        return GGML_STATUS_FAILED;
    }
    const ggml_tensor* src0 = dst->src[0];
    const ggml_tensor* src1 = dst->src[1];
    const int64_t ne0 = src0->ne[0];
    const size_t n_ids = static_cast<size_t>(ggml_nelements(src1));
    if (ne0 != cfg_.ne0 || n_ids == 0) {
        return GGML_STATUS_SUCCESS;
    }
    if (direct_mode_) {
        return exec_get_rows_direct(dst);
    }

    // If background cached prefetch is active for this wave, wait (without holding
    // mutex_) for our wave to land in cache to avoid duplicate DIO reads.
    bool has_consumed_wave = false;
    size_t consumed_wave = 0;
    uint64_t consumed_gen = 0;
    {
        std::unique_lock<std::mutex> alk(async_mtx_);
        if (async_total_waves_ > 0 &&
            cached_consumed_waves_ < async_total_waves_ &&
            cached_consumed_waves_ < async_req_wave_counts_.size() &&
            async_req_wave_counts_[cached_consumed_waves_] == n_ids) {
            consumed_wave = cached_consumed_waves_;
            consumed_gen  = async_job_gen_;
            has_consumed_wave = true;
            async_cv_.wait(alk, [&]() {
                return async_stop_ ||
                       async_job_gen_ != consumed_gen ||
                       async_waves_done_ > consumed_wave ||
                       async_job_done_gen_ == consumed_gen;
            });
        }
    }

    {
    std::lock_guard<std::mutex> lk(mutex_);
    ++cur_epoch_;

    // Read int32 row indices safely via ggml_backend_tensor_get (Iron Rule).
    tmp_ids_.resize(n_ids);
    ggml_backend_tensor_get(src1, tmp_ids_.data(), 0, n_ids * sizeof(int32_t));

    // Pass 1: check cache hits, pin hits for this epoch, collect unique misses.
    tmp_missing_.clear();
    uint64_t hits = 0;
    uint64_t misses = 0;
    for (size_t i = 0; i < n_ids; ++i) {
        const int32_t raw_id = tmp_ids_[i];
        if (raw_id < 0 || static_cast<uint64_t>(raw_id) >= cfg_.n_rows) {
            LOG_ERROR("ple_cache: out-of-range row_id=" << raw_id << " (n_rows=" << cfg_.n_rows << ")");
            return GGML_STATUS_FAILED;
        }
        const uint32_t rid = static_cast<uint32_t>(raw_id);
        const uint32_t slot = map_find(rid);
        if (slot != kInvalidSlot) {
            ++hits;
            slot_meta_t& hm = slot_meta(slot);
            hm.pin_epoch = cur_epoch_;
            hm.flags = 0;
            touch_slot(slot);
        } else {
            ++misses;
            tmp_missing_.push_back(rid);
        }
    }

    total_lookups_.fetch_add(n_ids, std::memory_order_relaxed);
    cache_hits_.fetch_add(hits, std::memory_order_relaxed);
    cache_misses_.fetch_add(misses, std::memory_order_relaxed);

    if (!tmp_missing_.empty()) {
        std::sort(tmp_missing_.begin(), tmp_missing_.end());
        tmp_missing_.erase(std::unique(tmp_missing_.begin(), tmp_missing_.end()), tmp_missing_.end());
        if (!fetch_missing_rows(tmp_missing_)) {
            return GGML_STATUS_FAILED;
        }
    }

    // Pass 2: gather & dequantize rows into F32 output buffer.
    if (dst->type == GGML_TYPE_F32) {
        tmp_out_f32_.resize(n_ids * static_cast<size_t>(ne0));
        const ggml_type_traits* traits = ggml_get_type_traits(src0->type);
        for (size_t i = 0; i < n_ids; ++i) {
            const uint32_t rid = static_cast<uint32_t>(tmp_ids_[i]);
            const uint32_t slot = map_find(rid);
            if (slot == kInvalidSlot) {
                LOG_ERROR("ple_cache: row_id=" << rid << " missing after fetch (cache smaller than batch?)");
                return GGML_STATUS_FAILED;
            }
            float* out_row = tmp_out_f32_.data() + i * static_cast<size_t>(ne0);
            const uint8_t* raw = slot_data(slot);
            if (src0->type == GGML_TYPE_F32) {
                std::memcpy(out_row, raw, static_cast<size_t>(ne0) * sizeof(float));
            } else if (traits && traits->to_float) {
                traits->to_float(raw, out_row, ne0);
            } else {
                LOG_ERROR("ple_cache: unsupported dequant type " << ggml_type_name(src0->type));
                return GGML_STATUS_FAILED;
            }
        }
        ggml_backend_tensor_set(dst, tmp_out_f32_.data(), 0, tmp_out_f32_.size() * sizeof(float));
    } else if (dst->type == src0->type) {
        std::vector<uint8_t> raw_out(n_ids * row_bytes_);
        for (size_t i = 0; i < n_ids; ++i) {
            const uint32_t rid = static_cast<uint32_t>(tmp_ids_[i]);
            const uint32_t slot = map_find(rid);
            if (slot == kInvalidSlot) return GGML_STATUS_FAILED;
            std::memcpy(raw_out.data() + i * row_bytes_, slot_data(slot), row_bytes_);
        }
        ggml_backend_tensor_set(dst, raw_out.data(), 0, raw_out.size());
    } else {
        LOG_ERROR("ple_cache: unsupported dst type " << ggml_type_name(dst->type));
        return GGML_STATUS_FAILED;
    }

    // Periodic aging decay so stale hot rows cool down across long sessions.
    access_since_decay_ += n_ids;
    if (access_since_decay_ >= decay_interval_) {
        age_decay_all();
    }
    } // release mutex_ before updating backpressure watermark

    if (has_consumed_wave) {
        {
            std::lock_guard<std::mutex> alk(async_mtx_);
            if (async_job_gen_ == consumed_gen && cached_consumed_waves_ == consumed_wave) {
                const size_t ins = (consumed_wave < cached_wave_inserted_.size())
                                       ? cached_wave_inserted_[consumed_wave]
                                       : 0;
                cached_in_flight_rows_ = (cached_in_flight_rows_ > ins)
                                             ? (cached_in_flight_rows_ - ins)
                                             : 0;
                ++cached_consumed_waves_;
                if (cached_consumed_waves_ >= async_total_waves_) {
                    cached_prompt_active_ = false;
                }
            }
        }
        async_cv_.notify_all();
    }

    return GGML_STATUS_SUCCESS;
}

enum ggml_status ple_cache::exec_get_rows_direct(ggml_tensor* dst) {
    const ggml_tensor* src0 = dst->src[0];
    const ggml_tensor* src1 = dst->src[1];
    const int64_t ne0 = src0->ne[0];
    const size_t n_ids = static_cast<size_t>(ggml_nelements(src1));

    std::lock_guard<std::mutex> lk(mutex_);
    const auto t0 = std::chrono::steady_clock::now();

    tmp_ids_.resize(n_ids);
    ggml_backend_tensor_get(src1, tmp_ids_.data(), 0, n_ids * sizeof(int32_t));

    const bool out_f32 = (dst->type == GGML_TYPE_F32);
    const bool out_raw = (!out_f32 && dst->type == src0->type);
    if (!out_f32 && !out_raw) {
        LOG_ERROR("ple_cache: unsupported dst type " << ggml_type_name(dst->type));
        return GGML_STATUS_FAILED;
    }
    const ggml_type_traits* traits = out_f32 ? ggml_get_type_traits(src0->type) : nullptr;
    if (out_f32 && src0->type != GGML_TYPE_F32 && (!traits || !traits->to_float)) {
        LOG_ERROR("ple_cache: unsupported dequant type " << ggml_type_name(src0->type));
        return GGML_STATUS_FAILED;
    }

    if (out_f32) {
        tmp_out_f32_.resize(n_ids * static_cast<size_t>(ne0));
    } else {
        tmp_raw_out_.resize(n_ids * row_bytes_);
    }

    auto emit_row = [&](size_t out_idx, const uint8_t* raw) {
        if (out_f32) {
            float* out_row = tmp_out_f32_.data() + out_idx * static_cast<size_t>(ne0);
            if (src0->type == GGML_TYPE_F32) {
                std::memcpy(out_row, raw, static_cast<size_t>(ne0) * sizeof(float));
            } else {
                traits->to_float(raw, out_row, ne0);
            }
        } else {
            std::memcpy(tmp_raw_out_.data() + out_idx * row_bytes_, raw, row_bytes_);
        }
    };

    auto& unresolved = tmp_unresolved_;
    unresolved.clear();
    unresolved.reserve(n_ids);
    const bool has_sync_batch = (async_active_waves_ == 0 && !direct_batch_ids_.empty());
    for (size_t i = 0; i < n_ids; ++i) {
        const int32_t raw_id = tmp_ids_[i];
        if (raw_id < 0 || static_cast<uint64_t>(raw_id) >= cfg_.n_rows) {
            LOG_ERROR("ple_cache: out-of-range row_id=" << raw_id << " (n_rows=" << cfg_.n_rows << ")");
            return GGML_STATUS_FAILED;
        }
        const uint32_t rid = static_cast<uint32_t>(raw_id);
        if (has_sync_batch) {
            auto it = std::lower_bound(direct_batch_ids_.begin(), direct_batch_ids_.end(), rid);
            if (it != direct_batch_ids_.end() && *it == rid) {
                const size_t bidx = static_cast<size_t>(it - direct_batch_ids_.begin());
                emit_row(i, direct_batch_data_.data() + bidx * row_bytes_);
                continue;
            }
        }
        unresolved.push_back({ i, rid });
    }

    if (async_active_waves_ > 0 && !unresolved.empty()) {
        size_t searched_waves = 0;
        for (;;) {
            size_t avail_waves = 0;
            bool all_done = false;
            {
                std::lock_guard<std::mutex> alk(async_mtx_);
                avail_waves = async_waves_done_;
                all_done = (async_job_done_gen_ == async_job_gen_);
            }
            for (size_t w = searched_waves; w < avail_waves && !unresolved.empty(); ++w) {
                const auto& wids  = direct_waves_[w].ids;
                const auto& wdata = direct_waves_[w].data;
                if (wids.empty()) continue;
                size_t keep = 0;
                for (size_t u = 0; u < unresolved.size(); ++u) {
                    const auto& ur = unresolved[u];
                    auto it = std::lower_bound(wids.begin(), wids.end(), ur.rid);
                    if (it != wids.end() && *it == ur.rid) {
                        const size_t bidx = static_cast<size_t>(it - wids.begin());
                        emit_row(ur.out_idx, wdata.data() + bidx * row_bytes_);
                    } else {
                        unresolved[keep++] = ur;
                    }
                }
                unresolved.resize(keep);
            }
            searched_waves = avail_waves;
            if (unresolved.empty() || all_done) break;

            std::unique_lock<std::mutex> alk(async_mtx_);
            async_cv_.wait(alk, [this, searched_waves]() {
                return async_waves_done_ > searched_waves || async_job_done_gen_ == async_job_gen_;
            });
        }
    }

    uint64_t total_reads = 0;
    uint64_t total_bytes = 0;

    // Only access shared DIO/staging scratch if fallback synchronous reads are needed;
    // wait_async_idle() guarantees the background worker is completely idle.
    if (!unresolved.empty()) {
        wait_async_idle();
        auto& items = tmp_fetch_items_;
        items.clear();
        items.reserve(unresolved.size());
        for (const auto& ur : unresolved) {
            row_loc_t loc;
            if (!locate_row(ur.rid, loc)) {
                LOG_ERROR("ple_cache: row_id " << ur.rid << " out of tensor segment bounds");
                return GGML_STATUS_FAILED;
            }
            items.push_back({ ur.rid, loc.shard_idx, loc.file_off, ur.out_idx });
        }
        std::sort(items.begin(), items.end(), [](const fetch_item_t& a, const fetch_item_t& b) {
            if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
            if (a.file_off  != b.file_off)  return a.file_off  < b.file_off;
            return a.out_idx < b.out_idx;
        });

        constexpr uint64_t kAlign   = 4096ull;
        constexpr uint64_t kMaxGap  = 4096ull;
        constexpr uint64_t kMaxSpan = 256ull * 1024ull;

        auto& spans = tmp_spans_;
        spans.clear();
        spans.reserve(items.size());

        size_t i = 0;
        while (i < items.size()) {
            const uint32_t sh = items[i].shard_idx;
            const uint64_t start_aligned = items[i].file_off & ~(kAlign - 1ull);
            uint64_t end_aligned = (items[i].file_off + row_bytes_ + kAlign - 1ull) & ~(kAlign - 1ull);
            size_t j = i + 1;
            while (j < items.size() && items[j].shard_idx == sh) {
                const uint64_t next_start = items[j].file_off & ~(kAlign - 1ull);
                const uint64_t next_end = (items[j].file_off + row_bytes_ + kAlign - 1ull) & ~(kAlign - 1ull);
                if (next_start <= end_aligned + kMaxGap && (next_end - start_aligned) <= kMaxSpan) {
                    if (next_end > end_aligned) end_aligned = next_end;
                    ++j;
                } else {
                    break;
                }
            }
            spans.push_back({ sh, start_aligned, end_aligned - start_aligned, i, j - i });
            i = j;
        }

        constexpr size_t kWaveMax = 64;
        auto& reqs = tmp_reqs_;
        auto& done = tmp_done_;
        auto& span_buf_off = tmp_span_buf_off_;
        if (done.size() < kWaveMax) done.assign(kWaveMax, nullptr);

        size_t s_idx = 0;
        while (s_idx < spans.size()) {
            const size_t wave_n = std::min(kWaveMax, spans.size() - s_idx);
            size_t wave_bytes = 0;
            span_buf_off.resize(wave_n);
            for (size_t w = 0; w < wave_n; ++w) {
                span_buf_off[w] = wave_bytes;
                wave_bytes += static_cast<size_t>(spans[s_idx + w].aligned_len);
            }
            if (!ensure_staging(wave_bytes)) {
                LOG_ERROR("ple_cache: staging buffer resize failed for " << wave_bytes << " bytes");
                return GGML_STATUS_FAILED;
            }

            reqs.assign(wave_n, aio_req_t{});
            for (size_t w = 0; w < wave_n; ++w) {
                const dio_span_t& sp = spans[s_idx + w];
                reqs[w].file        = shards_[sp.shard_idx];
                reqs[w].file_offset = sp.aligned_off;
                reqs[w].aligned_buf = staging_ + span_buf_off[w];
                reqs[w].aligned_len = static_cast<uint32_t>(sp.aligned_len);
                reqs[w].user_data   = reinterpret_cast<void*>(w);
            }

            const int32_t submitted = dio_->submit_batch(reqs.data(), static_cast<uint32_t>(wave_n));
            if (submitted != static_cast<int32_t>(wave_n)) {
                LOG_ERROR("ple_cache: DIO submit_batch returned " << submitted << " expected " << wave_n);
                return GGML_STATUS_FAILED;
            }

            size_t completed = 0;
            while (completed < wave_n) {
                const uint32_t rem = static_cast<uint32_t>(wave_n - completed);
                const uint32_t got = dio_->wait_events(done.data(), rem, 1u, 0xFFFFFFFFu);
                if (got == 0) {
                    LOG_ERROR("ple_cache: DIO wait_events returned 0");
                    return GGML_STATUS_FAILED;
                }
                for (uint32_t e = 0; e < got; ++e) {
                    if (!done[e] || done[e]->error_code != 0) {
                        LOG_ERROR("ple_cache: DIO read error code=" << (done[e] ? done[e]->error_code : -1));
                        return GGML_STATUS_FAILED;
                    }
                }
                completed += static_cast<size_t>(got);
            }

            total_reads += wave_n;
            total_bytes += wave_bytes;

            for (size_t w = 0; w < wave_n; ++w) {
                const dio_span_t& sp = spans[s_idx + w];
                const uint8_t* base = staging_ + span_buf_off[w];
                for (size_t k = 0; k < sp.item_count; ++k) {
                    const fetch_item_t& it = items[sp.first_item + k];
                    const uint8_t* raw = base + static_cast<size_t>(it.file_off - sp.aligned_off);
                    emit_row(it.out_idx, raw);
                }
            }
            s_idx += wave_n;
        }
    }

    if (out_f32) {
        ggml_backend_tensor_set(dst, tmp_out_f32_.data(), 0, tmp_out_f32_.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(dst, tmp_raw_out_.data(), 0, tmp_raw_out_.size());
    }

    total_lookups_.fetch_add(n_ids, std::memory_order_relaxed);
    cache_misses_.fetch_add(n_ids, std::memory_order_relaxed);
    if (total_reads > 0) {
        const auto t1 = std::chrono::steady_clock::now();
        const uint64_t ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        dio_reads_.fetch_add(total_reads, std::memory_order_relaxed);
        dio_bytes_.fetch_add(total_bytes, std::memory_order_relaxed);
        dio_ns_.fetch_add(ns, std::memory_order_relaxed);
    }
    return GGML_STATUS_SUCCESS;
}

ple_cache_stats_t ple_cache::stats() const {
    ple_cache_stats_t s;
    s.total_lookups   = total_lookups_.load(std::memory_order_relaxed);
    s.cache_hits      = cache_hits_.load(std::memory_order_relaxed);
    s.cache_misses    = cache_misses_.load(std::memory_order_relaxed);
    s.evictions       = evictions_.load(std::memory_order_relaxed);
    s.dio_reads       = dio_reads_.load(std::memory_order_relaxed);
    s.dio_bytes       = dio_bytes_.load(std::memory_order_relaxed);
    s.dio_ns          = dio_ns_.load(std::memory_order_relaxed);
    s.allocated_bytes = allocated_bytes_.load(std::memory_order_relaxed);
    s.slots_cap       = max_slots_;
    s.budget_bytes    = cfg_.budget_bytes;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        s.slots_used = used_slots_;
    }
    return s;
}

} // namespace stream_moe
