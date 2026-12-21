// Integration test for expert_scheduler: synthetic MoE topology + temp file,
// exercises DIO load, slot pin/unpin, eviction and hit/miss telemetry.
// Cross-platform (async_dio Win IOCP / POSIX pread), no real GGUF needed.
#include "backend/scheduler.h"
#include "backend/hw_profile.h"
#include "io/async_dio.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <chrono>

using namespace stream_moe;

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { std::printf("[-] ASSERTION FAILED: %s (line %d)\n", msg, __LINE__); std::fflush(stdout); return false; } \
} while(0)

static const char* TMP_FILE = "temp/sched_test.bin";
static constexpr uint32_t N_LAYERS = 2;
static constexpr uint32_t N_EXPERTS = 4;
static constexpr size_t   SLOT_SIZE = 4096;
static constexpr size_t   EXPERT_BYTES = 2048;

static moe_model_topology_t build_topo() {
    moe_model_topology_t topo;
    topo.n_layer = N_LAYERS;
    topo.n_expert = N_EXPERTS;
    topo.n_expert_used = 2;
    topo.embedding_length = 16;
    topo.expert_slot_size = SLOT_SIZE;
    topo.experts.resize(static_cast<size_t>(N_LAYERS) * N_EXPERTS);

    // One homogeneous expert group covering both layers (SoA: one column whose
    // stride = EXPERT_BYTES; slot bytes per expert = the column stride).
    moe_model_topology_t::expert_group_t g;
    g.idx = 0;
    g.layers = {0, 1};
    g.expert_size = EXPERT_BYTES;   // per expert = column stride (compact)
    g.total_bytes = static_cast<uint64_t>(g.layers.size()) * N_EXPERTS * g.expert_size;
    moe_model_topology_t::expert_group_t::column_t col;
    col.col_index = 0;
    col.name = "blk.0.ffn_gate_exps.weight";
    col.tag = "gate";
    col.ggml_type = 0;
    col.ne[0] = 8; col.ne[1] = 8; col.ne[2] = 1; col.ne[3] = 1;
    col.per_expert = EXPERT_BYTES;
    g.columns.push_back(col);
    topo.groups.push_back(g);

    for (uint32_t l = 0; l < N_LAYERS; ++l) {
        for (uint32_t e = 0; e < N_EXPERTS; ++e) {
            auto& info = topo.experts[static_cast<size_t>(l) * N_EXPERTS + e];
            info.layer_idx = static_cast<int32_t>(l);
            info.expert_idx = static_cast<int32_t>(e);

            sub_tensor_info_t st;
            st.name = "ffn_gate_exps.weight";
            st.shard_idx = 0;
            st.abs_file_offset = static_cast<uint64_t>(e + 1) * SLOT_SIZE; // 4KB aligned
            st.byte_size = EXPERT_BYTES;
            st.slot_offset = 0;
            info.sub_tensors.push_back(st);
            info.total_expert_bytes = EXPERT_BYTES;

            sub_tensor_req_t req;
            req.shard_idx = st.shard_idx;
            req.file_offset = st.abs_file_offset;
            req.byte_size = st.byte_size;
            req.column = 0;       // single SoA column
            req.col_off = 0;
            info.read_plan = build_expert_read_plan(&req, 1);
        }
    }
    topo.expert_dio_staging_size = topo.experts[0].read_plan.total_staging_size;
    return topo;
}

static bool write_test_file() {
    {
        std::filesystem::path p(TMP_FILE);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
    }
    std::ofstream out(TMP_FILE, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;
    std::vector<uint8_t> zero(64 * 1024, 0);
    out.write(reinterpret_cast<const char*>(zero.data()), zero.size());
    // expert e's payload at offset (e+1)*4096: fill with 0x40+e
    for (uint32_t e = 0; e < N_EXPERTS; ++e) {
        std::vector<uint8_t> payload(EXPERT_BYTES, static_cast<uint8_t>(0x40 + e));
        out.seekp(static_cast<std::streamoff>((e + 1) * SLOT_SIZE));
        out.write(reinterpret_cast<const char*>(payload.data()), payload.size());
    }
    out.close();
    return true;
}

static bool test_scheduler_load_and_pin() {
    if (!write_test_file()) { std::printf("[-] cannot write test file\n"); return false; }

    auto dio = async_dio_engine::create(64);
    TEST_ASSERT(dio != nullptr, "DIO engine created");
    dio_file_t* f = dio->open_file(TMP_FILE);
    TEST_ASSERT(f != nullptr, "open test file via DIO");

    moe_model_topology_t topo = build_topo();
    expert_scheduler sched;
    TEST_ASSERT(sched.init(topo, *dio, {f}, 8 * EXPERT_BYTES), "scheduler init");
    TEST_ASSERT(sched.num_slots() == 8, "8 slots = whole group resident");
    sched.start();

    // pin all 4 experts of layer 0 in one batch
    {
        uint64_t need[BITMAP_WORDS] = { 0 };
        batch_await_t aw;
        for (uint32_t e = 0; e < N_EXPERTS; ++e) expert_scheduler::bit_set(need, e);
        std::vector<expert_handle_t> pins(N_EXPERTS);
        const int32_t np = sched.pin_layer(0, need, aw, pins.data(), N_EXPERTS);
        TEST_ASSERT(np == static_cast<int32_t>(N_EXPERTS), "all 4 pinned");
        for (const auto& h : pins) TEST_ASSERT(h.pinned && h.slot >= 0, "pin succeeded");
        for (const auto& h : pins) sched.unpin(h);
    }

    // telemetry: 4 lookups, 4 misses (first-touch), hits=0
    TEST_ASSERT(sched.total_lookups() == 4, "4 lookups");
    TEST_ASSERT(sched.disk_misses() == 4, "4 first-touch misses");
    TEST_ASSERT(sched.ram_hits() == 0, "0 hits on cold pool");

    // second touch: all resident now -> 4 hits, no new misses
    {
        uint64_t need[BITMAP_WORDS] = { 0 };
        batch_await_t aw;
        for (uint32_t e = 0; e < N_EXPERTS; ++e) expert_scheduler::bit_set(need, e);
        std::vector<expert_handle_t> pins(N_EXPERTS);
        const int32_t np = sched.pin_layer(0, need, aw, pins.data(), N_EXPERTS);
        TEST_ASSERT(np == static_cast<int32_t>(N_EXPERTS), "re-pin ok");
        for (const auto& h : pins) sched.unpin(h);
    }
    TEST_ASSERT(sched.total_lookups() == 8, "8 total lookups");
    TEST_ASSERT(sched.ram_hits() >= 4, "all 4 resident are hits");
    TEST_ASSERT(sched.disk_misses() == 4, "4 first-touch misses only");

    sched.stop();
    dio->close_file(f);
    std::printf("[+] test_scheduler_load_and_pin PASSED\n"); std::fflush(stdout);
    return true;
}

static bool test_scheduler_content() {
    if (!write_test_file()) return false;
    auto dio = async_dio_engine::create(64);
    dio_file_t* f = dio->open_file(TMP_FILE);
    moe_model_topology_t topo = build_topo();
    expert_scheduler sched;
    sched.init(topo, *dio, {f}, 8 * EXPERT_BYTES);
    sched.start();

    // exercise the full per-layer batch lifecycle across both layers
    for (uint32_t l = 0; l < N_LAYERS; ++l) {
        uint64_t need[BITMAP_WORDS] = { 0 };
        batch_await_t aw;
        for (uint32_t e = 0; e < N_EXPERTS; ++e) expert_scheduler::bit_set(need, e);
        std::vector<expert_handle_t> pins(N_EXPERTS);
        const int32_t np = sched.pin_layer(l, need, aw, pins.data(), N_EXPERTS);
        TEST_ASSERT(np == static_cast<int32_t>(N_EXPERTS), "layer batch pinned");
        for (const auto& h : pins) TEST_ASSERT(h.pinned, "all handles pinned");
        for (const auto& h : pins) sched.unpin(h);
    }
    TEST_ASSERT(sched.total_lookups() == 8, "8 lookups across layers");

    sched.stop();
    dio->close_file(f);
    std::printf("[+] test_scheduler_content PASSED\n"); std::fflush(stdout);
    return true;
}

static bool test_scheduler_ntier_pure_device_zero_ram() {
    if (!write_test_file()) return false;
    auto dio = async_dio_engine::create(64);
    TEST_ASSERT(dio != nullptr, "DIO engine created");
    dio_file_t* f = dio->open_file(TMP_FILE);
    TEST_ASSERT(f != nullptr, "open test file");

    moe_model_topology_t topo = build_topo();
    std::vector<uint8_t> buf1(2 * EXPERT_BYTES, 0);
    std::vector<uint8_t> buf2(2 * EXPERT_BYTES, 0);
    vram_region_t r1{ 1, 0, buf1.data(), true, 2, nullptr };
    vram_region_t r2{ 2, 0, buf2.data(), true, 2, nullptr };

    expert_scheduler sched;
    TEST_ASSERT(sched.init(topo, *dio, {f}, 0, {r1, r2}), "init with 0 RAM + 2 device tiers (2+2 slots)");
    TEST_ASSERT(sched.pool_bytes() == 0, "pool_bytes == 0");
    TEST_ASSERT(sched.num_slots() == 4, "total slots == 4 (1 layer)");
    sched.start();

    for (uint32_t l = 0; l < N_LAYERS; ++l) {
        uint64_t need[BITMAP_WORDS] = { 0 };
        batch_await_t aw;
        for (uint32_t e = 0; e < N_EXPERTS; ++e) expert_scheduler::bit_set(need, e);
        std::vector<expert_handle_t> pins(N_EXPERTS);
        const int32_t np = sched.pin_layer(l, need, aw, pins.data(), N_EXPERTS);
        TEST_ASSERT(np == static_cast<int32_t>(N_EXPERTS), "all 4 experts pinned cleanly with 0 RAM");
        for (const auto& h : pins) {
            TEST_ASSERT(h.pinned && h.slot >= 0, "pinned handle valid");
            const uint8_t* ptr = sched.slot_col_mem(h.slot, 0);
            TEST_ASSERT(ptr != nullptr, "slot_col_mem valid");
            std::vector<uint8_t> expected(EXPERT_BYTES, static_cast<uint8_t>(0x40 + h.expert));
            TEST_ASSERT(std::memcmp(ptr, expected.data(), EXPERT_BYTES) == 0, "resident bytes match file payload");
        }
        for (const auto& h : pins) sched.unpin(h);
    }

    sched.stop();
    dio->close_file(f);
    std::printf("[+] test_scheduler_ntier_pure_device_zero_ram PASSED\n"); std::fflush(stdout);
    return true;
}

static bool test_scheduler_tiny_single_digit_ram() {
    if (!write_test_file()) return false;
    auto dio = async_dio_engine::create(64);
    TEST_ASSERT(dio != nullptr, "DIO engine created");
    dio_file_t* f = dio->open_file(TMP_FILE);
    TEST_ASSERT(f != nullptr, "open test file");

    moe_model_topology_t topo = build_topo();
    std::vector<uint8_t> buf1(3 * EXPERT_BYTES, 0);
    vram_region_t r1{ 1, 0, buf1.data(), true, 3, nullptr };

    expert_scheduler sched;
    TEST_ASSERT(sched.init(topo, *dio, {f}, 1 * EXPERT_BYTES, {r1}), "init with 1 RAM slot + 3 device slots");
    TEST_ASSERT(sched.pool_bytes() == EXPERT_BYTES, "pool_bytes == 1 slot");
    TEST_ASSERT(sched.num_slots() == 4, "total slots == 4 (1 layer)");
    sched.start();

    for (uint32_t l = 0; l < N_LAYERS; ++l) {
        uint64_t need[BITMAP_WORDS] = { 0 };
        batch_await_t aw;
        for (uint32_t e = 0; e < N_EXPERTS; ++e) expert_scheduler::bit_set(need, e);
        std::vector<expert_handle_t> pins(N_EXPERTS);
        const int32_t np = sched.pin_layer(l, need, aw, pins.data(), N_EXPERTS);
        TEST_ASSERT(np == static_cast<int32_t>(N_EXPERTS), "all 4 experts pinned cleanly with 1 RAM slot");
        for (const auto& h : pins) {
            TEST_ASSERT(h.pinned && h.slot >= 0, "pinned handle valid");
            const uint8_t* ptr = sched.slot_col_mem(h.slot, 0);
            TEST_ASSERT(ptr != nullptr, "slot_col_mem valid");
            std::vector<uint8_t> expected(EXPERT_BYTES, static_cast<uint8_t>(0x40 + h.expert));
            TEST_ASSERT(std::memcmp(ptr, expected.data(), EXPERT_BYTES) == 0, "resident bytes match file payload");
        }
        for (const auto& h : pins) sched.unpin(h);
    }

    sched.stop();
    dio->close_file(f);
    std::printf("[+] test_scheduler_tiny_single_digit_ram PASSED\n"); std::fflush(stdout);
    return true;
}

namespace {
struct mock_dev_buf {
    std::vector<uint8_t>* mem = nullptr;
    uint64_t reads = 0;
    uint64_t writes = 0;
};

expert_scheduler::pool_dma_token_t mock_dma_read(void* dev_buf, size_t off, void* dst, size_t bytes) {
    auto* b = static_cast<mock_dev_buf*>(dev_buf);
    if (!b || !b->mem || off + bytes > b->mem->size()) return nullptr;
    std::memcpy(dst, b->mem->data() + off, bytes);
    b->reads++;
    return reinterpret_cast<void*>(0x1);
}

expert_scheduler::pool_dma_token_t mock_dma_write(void* dev_buf, size_t off, const void* src, size_t bytes) {
    auto* b = static_cast<mock_dev_buf*>(dev_buf);
    if (!b || !b->mem || off + bytes > b->mem->size()) return nullptr;
    std::memcpy(b->mem->data() + off, src, bytes);
    b->writes++;
    return reinterpret_cast<void*>(0x1);
}

bool mock_dma_wait(expert_scheduler::pool_dma_token_t) { return true; }
bool mock_dma_poll(expert_scheduler::pool_dma_token_t) { return true; }
} // namespace

static bool test_scheduler_two_hop_cross_device_bounce() {
    if (!write_test_file()) return false;
    auto dio = async_dio_engine::create(64);
    TEST_ASSERT(dio != nullptr, "DIO engine created");
    dio_file_t* f = dio->open_file(TMP_FILE);
    TEST_ASSERT(f != nullptr, "open test file");

    moe_model_topology_t topo = build_topo();
    std::vector<uint8_t> dev1(2 * EXPERT_BYTES, 0);
    std::vector<uint8_t> dev2(4 * EXPERT_BYTES, 0);
    mock_dev_buf ctx1{ &dev1, 0, 0 };
    mock_dev_buf ctx2{ &dev2, 0, 0 };

    uint8_t* const BASE1 = reinterpret_cast<uint8_t*>(0x10000000ULL);
    uint8_t* const BASE2 = reinterpret_cast<uint8_t*>(0x20000000ULL);
    vram_region_t r1{ 1, 0, BASE1, false, 2, &ctx1 };
    vram_region_t r2{ 2, 0, BASE2, false, 4, &ctx2 };

    expert_scheduler sched;
    sched.set_pool_dma_read(1, mock_dma_read);
    sched.set_pool_dma_write(1, mock_dma_write);
    sched.set_pool_dma_wait(1, mock_dma_wait);
    sched.set_pool_dma_poll(1, mock_dma_poll);
    sched.set_pool_dma_read(2, mock_dma_read);
    sched.set_pool_dma_write(2, mock_dma_write);
    sched.set_pool_dma_wait(2, mock_dma_wait);
    sched.set_pool_dma_poll(2, mock_dma_poll);

    TEST_ASSERT(sched.init(topo, *dio, {f}, 0, {r1, r2}), "init two non-host-mapped tiers with 0 RAM");
    sched.start();

    auto pin_and_verify = [&](uint32_t layer) -> bool {
        uint64_t need[BITMAP_WORDS] = { 0 };
        batch_await_t aw;
        for (uint32_t e = 0; e < N_EXPERTS; ++e) expert_scheduler::bit_set(need, e);
        std::vector<expert_handle_t> pins(N_EXPERTS);
        const int32_t np = sched.pin_layer(layer, need, aw, pins.data(), N_EXPERTS);
        TEST_ASSERT(np == static_cast<int32_t>(N_EXPERTS), "all 4 experts pinned");
        for (const auto& h : pins) {
            TEST_ASSERT(h.pinned && h.slot >= 0, "handle valid");
            const auto* sp = sched.subpool_of_slot(h.slot);
            const uint8_t* ptr = sched.slot_col_mem(h.slot, 0);
            TEST_ASSERT(sp != nullptr && ptr != nullptr, "subpool and slot ptr valid");
            const size_t off = static_cast<size_t>(ptr - sp->base);
            const std::vector<uint8_t>& backing = (sp->pool == 1) ? dev1 : dev2;
            std::vector<uint8_t> expected(EXPERT_BYTES, static_cast<uint8_t>(0x40 + h.expert));
            TEST_ASSERT(off + EXPERT_BYTES <= backing.size(), "offset within backing buffer");
            TEST_ASSERT(std::memcmp(backing.data() + off, expected.data(), EXPERT_BYTES) == 0,
                        "device backing bytes match payload");
        }
        for (const auto& h : pins) sched.unpin(h);
        return true;
    };

    if (!pin_and_verify(0)) { sched.stop(); dio->close_file(f); return false; }
    if (!pin_and_verify(1)) { sched.stop(); dio->close_file(f); return false; }
    if (!pin_and_verify(0)) { sched.stop(); dio->close_file(f); return false; }
    TEST_ASSERT(ctx1.reads > 0, "pool 1 DtoH read invoked for cross-device bounce");
    TEST_ASSERT(ctx2.writes > 0, "pool 2 HtoD write invoked for cross-device bounce");

    sched.stop();
    dio->close_file(f);
    std::printf("[+] test_scheduler_two_hop_cross_device_bounce PASSED\n"); std::fflush(stdout);
    return true;
}

static bool test_est2_and_markov_persistence() {
    const std::string est_path = "temp/test_est2_roundtrip.est";
    std::remove(est_path.c_str());

    {
        expert_stats_tracker st;
        TEST_ASSERT(st.init(est_path, 4, 8, 8192), "est2 init");
        const uint16_t l0_e[2] = { 1, 3 };
        const uint16_t l0_c[2] = { 1, 1 };
        const uint16_t l1_e[2] = { 5, 6 };
        const uint16_t l1_c[2] = { 1, 1 };
        for (int i = 0; i < 10; ++i) {
            st.record_layer_batch(0, 1, l0_e, l0_c, 2);
            st.record_layer_batch(1, 1, l1_e, l1_c, 2);
            st.record_cross_layer(1, l0_e, 2, l1_e, 2);
            st.notify_tokens_generated(1);
        }
        TEST_ASSERT(st.get_global_count(0, 1) == 10, "global count == 10");
        TEST_ASSERT(st.score_next_layer_markov(1, l0_e, 2, 5) >
                    st.score_next_layer_markov(1, l0_e, 2, 0),
                    "markov prefers observed transition");
        TEST_ASSERT(st.flush(), "est2 atomic flush");
    }

    // Reload into a fresh tracker and verify both FREQ and MRK1 sections survived
    {
        expert_stats_tracker st2;
        TEST_ASSERT(st2.init(est_path, 4, 8, 8192), "est2 reload");
        TEST_ASSERT(st2.get_global_count(0, 1) == 10, "reloaded global count == 10");
        TEST_ASSERT(st2.get_global_count(1, 5) == 10, "reloaded L1E5 count == 10");
        const uint16_t l0_e[2] = { 1, 3 };
        TEST_ASSERT(st2.score_next_layer_markov(1, l0_e, 2, 5) >= 20.0,
                    "reloaded MRK1 preserves cross-layer transition counts");
        TEST_ASSERT(st2.score_next_layer_markov(1, l0_e, 2, 0) < 1.0,
                    "reloaded MRK1 keeps unobserved transition low");
    }

    std::remove(est_path.c_str());
    std::printf("[+] test_est2_and_markov_persistence PASSED\n"); std::fflush(stdout);
    return true;
}

static bool test_scheduler_nine_markov_prefetch() {
    if (!write_test_file()) return false;
    auto dio = async_dio_engine::create(64);
    TEST_ASSERT(dio != nullptr, "DIO engine created");
    dio_file_t* f = dio->open_file(TMP_FILE);
    TEST_ASSERT(f != nullptr, "open test file");

    moe_model_topology_t topo = build_topo();
    topo.n_expert_used = 2;
    // 2 VRAM slots (pool 1) + 8 RAM slots (pool 0): RAM holds all experts
    std::vector<uint8_t> vram_buf(2 * EXPERT_BYTES, 0);
    vram_region_t r1{ 1, 0, vram_buf.data(), true, 2, nullptr };

    expert_scheduler sched;
    TEST_ASSERT(sched.init(topo, *dio, {f}, 8 * EXPERT_BYTES, {r1}), "init 2-tier NINE pool");
    sched.set_prefetch_enabled(false); // disable during initial placement setup
    sched.start();

    auto pin_one = [&](uint32_t l, uint32_t e, uint32_t* out_pool = nullptr) -> bool {
        uint64_t need[BITMAP_WORDS] = { 0 };
        expert_scheduler::bit_set(need, e);
        batch_await_t aw;
        expert_handle_t h{};
        const int32_t np = sched.pin_layer(l, need, aw, &h, 1);
        if (np != 1 || !h.pinned) return false;
        if (out_pool) *out_pool = h.pool;
        sched.unpin(h);
        return true;
    };

    // 1. Load L1E2, L1E0 into VRAM, touch both (L1E2 older than L1E0), then pin L1E1 -> L1E2 demotes to RAM.
    TEST_ASSERT(pin_one(1, 2), "load L1E2");
    TEST_ASSERT(pin_one(1, 0), "load L1E0");
    TEST_ASSERT(pin_one(1, 2), "touch L1E2 (older)");
    TEST_ASSERT(pin_one(1, 0), "touch L1E0 (newer)");
    TEST_ASSERT(pin_one(1, 1), "load L1E1 (demotes L1E2 to RAM)");

    // Wait briefly for async demote of L1E2 to settle in RAM (pool 0)
    for (int i = 0; i < 200 && sched.slot_in_pool(1, 2, 0) < 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    TEST_ASSERT(sched.slot_in_pool(1, 2, 0) >= 0, "L1E2 resident in RAM (pool 0)");
    TEST_ASSERT(sched.slot_in_pool(1, 2, 1) < 0, "L1E2 not in VRAM (pool 1) before prefetch");

    // 2. Warm up cross-layer Markov table: L0:{E0} -> L1:{E2} across 8 decode steps
    const uint16_t l0_e[1] = { 0 };
    const uint16_t l1_e[1] = { 2 };
    const uint16_t ones[1] = { 1 };
    for (uint32_t seq = 1; seq <= 8; ++seq) {
        sched.publish_layer_ids(0, seq, 1, 1000 + seq, l0_e, ones, 1);
        sched.publish_layer_ids(1, seq, 1, 2000 + seq, l1_e, ones, 1);
    }
    for (int i = 0; i < 200 && sched.telemetry_events() < 16; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    TEST_ASSERT(sched.telemetry_events() >= 16, "telemetry events drained");

    // 3. Enable proactive prefetch and publish L0:{E0} -> scheduler must prefetch L1E2 RAM->VRAM with keep_src=true!
    sched.set_prefetch_enabled(true);
    sched.publish_layer_ids(0, 9, 1, 9000, l0_e, ones, 1);
    for (int i = 0; i < 300 && sched.slot_in_pool(1, 2, 1) < 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    TEST_ASSERT(sched.prefetch_issued() >= 1, "proactive Markov prefetch issued");
    TEST_ASSERT(sched.slot_in_pool(1, 2, 1) >= 0, "L1E2 prefetched into VRAM (pool 1)");
    TEST_ASSERT(sched.slot_in_pool(1, 2, 0) >= 0, "NINE keep_src: L1E2 RAM replica preserved");

    // 4. Pin L1E2 -> must hit VRAM (pool 1), then publish L1:{E2} telemetry -> prefetch hit counted
    uint32_t hit_pool = 99;
    TEST_ASSERT(pin_one(1, 2, &hit_pool), "pin prefetched L1E2");
    TEST_ASSERT(hit_pool == 1, "L1E2 served directly from VRAM (pool 1)");
    sched.publish_layer_ids(1, 9, 1, 9500, l1_e, ones, 1);
    for (int i = 0; i < 200 && sched.prefetch_hits() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    TEST_ASSERT(sched.prefetch_hits() >= 1, "prefetch hit accounted");

    // 5. Disable prefetch and force eviction of L1E2 from VRAM -> must trigger NINE zero-cost overwrite!
    // Warm L0E3 above L1E2's Decayed-LFU score so once L0E3 fills the second VRAM slot,
    // pinning L0E2 must evict replicated L1E2 as the lowest-value VRAM victim.
    sched.set_prefetch_enabled(false);
    {
        const uint16_t l0_e3[1] = { 3 };
        const uint64_t ev_before = sched.telemetry_events();
        for (uint32_t seq = 10; seq <= 21; ++seq) {
            sched.publish_layer_ids(0, seq, 1, 10000 + seq, l0_e3, ones, 1);
        }
        for (int i = 0; i < 200 && sched.telemetry_events() < ev_before + 12; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    // In this wide pool (10 slots >= 8 total experts), adaptive capacity pressure is 0:
    // cold L1E0 is preserved in RAM (via proactive clean-copy or async D2H demote) rather than dropped.
    TEST_ASSERT(pin_one(0, 1), "pin L0E1 (evicts cold L1E0 from VRAM while preserving it in RAM)");
    TEST_ASSERT(sched.vram_direct_drops() == 0, "wide pool adaptive pressure avoids direct-dropping L1E0");
    TEST_ASSERT(sched.move_pipeline_cap() >= 4u, "move pipeline cap >= 4");
    TEST_ASSERT(pin_one(0, 3), "pin L0E3 (fills freed VRAM slot, hotter than L1E2)");
    TEST_ASSERT(sched.slot_in_pool(0, 3, 1) >= 0, "L0E3 resident in VRAM (pool 1)");
    TEST_ASSERT(pin_one(0, 2), "pin L0E2 (evicts replicated L1E2 at zero demote cost)");
    TEST_ASSERT(sched.nine_zero_cost_evicts() >= 1, "NINE zero-cost overwrite triggered");
    TEST_ASSERT(sched.slot_in_pool(1, 2, 0) >= 0, "L1E2 RAM replica still intact after VRAM overwrite");

    sched.stop();
    dio->close_file(f);
    std::printf("[+] test_scheduler_nine_markov_prefetch PASSED\n"); std::fflush(stdout);
    return true;
}

static bool test_scheduler_llc_evicts_replica_before_sole() {
    if (!write_test_file()) return false;
    auto dio = async_dio_engine::create(64);
    TEST_ASSERT(dio != nullptr, "DIO engine created");
    dio_file_t* f = dio->open_file(TMP_FILE);
    TEST_ASSERT(f != nullptr, "open test file");

    moe_model_topology_t topo = build_topo();
    topo.n_expert_used = 1;
    // 2 VRAM slots (pool 1) + 2 RAM slots (pool 0) -> 4 total slots for 4+ experts
    std::vector<uint8_t> vram_buf(2 * EXPERT_BYTES, 0);
    vram_region_t r1{ 1, 0, vram_buf.data(), true, 2, nullptr };

    expert_scheduler sched;
    {
        sched_policy_cfg_t cfg = sched.policy_cfg();
        cfg.vram_drop_lfu_thresh = -1.0; // keep cold VRAM demotes enabled so RAM fills up
        sched.set_policy_cfg(cfg);
    }
    TEST_ASSERT(sched.init(topo, *dio, {f}, 2 * EXPERT_BYTES, {r1}), "init 2+2 tier pool");
    sched.set_prefetch_enabled(false);
    sched.start();

    auto pin_one = [&](uint32_t l, uint32_t e) -> bool {
        uint64_t need[BITMAP_WORDS] = { 0 };
        expert_scheduler::bit_set(need, e);
        batch_await_t aw;
        expert_handle_t h{};
        const int32_t np = sched.pin_layer(l, need, aw, &h, 1);
        if (np != 1 || !h.pinned) return false;
        sched.unpin(h);
        return true;
    };

    // Load L1E2, L1E0 into VRAM, then L1E1 -> L1E2 demotes to RAM (pool 0)
    TEST_ASSERT(pin_one(1, 2), "load L1E2");
    TEST_ASSERT(pin_one(1, 0), "load L1E0");
    TEST_ASSERT(pin_one(1, 1), "load L1E1 (demotes L1E2 to RAM)");
    for (int i = 0; i < 200 && sched.slot_in_pool(1, 2, 0) < 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    TEST_ASSERT(sched.slot_in_pool(1, 2, 0) >= 0, "L1E2 in RAM");

    // Warm L0E0 -> L1E2 Markov and trigger NINE prefetch of L1E2 into VRAM (keeps RAM replica)
    const uint16_t l0_e[1] = { 0 };
    const uint16_t l1_e[1] = { 2 };
    const uint16_t ones[1] = { 1 };
    for (uint32_t seq = 1; seq <= 8; ++seq) {
        sched.publish_layer_ids(0, seq, 1, 100 + seq, l0_e, ones, 1);
        sched.publish_layer_ids(1, seq, 1, 200 + seq, l1_e, ones, 1);
    }
    for (int i = 0; i < 200 && sched.telemetry_events() < 16; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    sched.set_prefetch_enabled(true);
    sched.publish_layer_ids(0, 9, 1, 900, l0_e, ones, 1);
    for (int i = 0; i < 300 && sched.slot_in_pool(1, 2, 1) < 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    TEST_ASSERT(sched.slot_in_pool(1, 2, 1) >= 0 && sched.slot_in_pool(1, 2, 0) >= 0,
                "L1E2 replicated in both VRAM and RAM");

    // Disable prefetch, touch L1E2 (hot, replicated) and put a cold sole expert in the 2nd RAM slot.
    // Loading another expert that forces RAM eviction must drop L1E2's redundant RAM replica
    // rather than evicting a cold sole copy to disk.
    sched.set_prefetch_enabled(false);
    TEST_ASSERT(pin_one(1, 2), "touch hot replicated L1E2");
    TEST_ASSERT(pin_one(0, 1), "pin cold L0E1 (fills RAM/demotes)");
    TEST_ASSERT(pin_one(0, 2), "pin cold L0E2 (fills remaining RAM slot)");
    TEST_ASSERT(pin_one(0, 3), "pin cold L0E3 (forces RAM eviction -> must drop L1E2 replica first)");
    // L1E2 must still be in VRAM, and its redundant RAM replica must have been dropped
    TEST_ASSERT(sched.slot_in_pool(1, 2, 1) >= 0, "hot L1E2 still resident in VRAM");
    TEST_ASSERT(sched.slot_in_pool(1, 2, 0) < 0, "redundant L1E2 RAM replica evicted before sole copies");

    sched.stop();
    dio->close_file(f);
    std::printf("[+] test_scheduler_llc_evicts_replica_before_sole PASSED\n"); std::fflush(stdout);
    return true;
}

static bool test_scheduler_decode_scratch_slots() {
    // 1. Threshold & triple-cap math checks (docs/DECODE_SCRATCH_SLOT_DMA.md §2.2).
    TEST_ASSERT(expert_scheduler::compute_scratch_slots(2u,  1800u * 1024u) == 0u, "n_total=2 -> 0");
    TEST_ASSERT(expert_scheduler::compute_scratch_slots(5u,  1800u * 1024u) == 0u, "n_total=5 -> 0");
    TEST_ASSERT(expert_scheduler::compute_scratch_slots(16u, 1800u * 1024u) == 0u, "n_total=16 -> 0");
    TEST_ASSERT(expert_scheduler::compute_scratch_slots(31u, 1800u * 1024u) == 0u, "n_total=31 -> 0");
    TEST_ASSERT(expert_scheduler::compute_scratch_slots(32u, 1800u * 1024u) == 1u, "n_total=32 -> 1");
    TEST_ASSERT(expert_scheduler::compute_scratch_slots(512u, 1800u * 1024u) == 8u, "K_max cap = 8");
    TEST_ASSERT(expert_scheduler::compute_scratch_slots(512u, 12800u * 1024u) == 2u, "32 MiB cap -> 2");
    TEST_ASSERT(expert_scheduler::compute_scratch_slots(512u, 33u * 1024u * 1024u) == 0u, "S_exp > 32 MiB -> 0");

    if (!write_test_file()) return false;
    auto dio = async_dio_engine::create(64);
    TEST_ASSERT(dio != nullptr, "DIO engine created");
    dio_file_t* f = dio->open_file(TMP_FILE);
    TEST_ASSERT(f != nullptr, "open test file");

    // 2-column SoA topology to verify column stride includes both n_slots and n_scratch.
    moe_model_topology_t topo = build_topo();
    const size_t col0_sz = 1024;
    const size_t col1_sz = 1024;
    topo.groups[0].columns.clear();
    {
        moe_model_topology_t::expert_group_t::column_t c0{};
        c0.col_index = 0; c0.name = "blk.0.ffn_gate_exps.weight"; c0.tag = "gate";
        c0.per_expert = col0_sz;
        moe_model_topology_t::expert_group_t::column_t c1{};
        c1.col_index = 1; c1.name = "blk.0.ffn_down_exps.weight"; c1.tag = "down";
        c1.per_expert = col1_sz;
        topo.groups[0].columns.push_back(c0);
        topo.groups[0].columns.push_back(c1);
    }

    // 2. Mixed pool with partial VRAM residency (16 layers * 4 experts = 64 total > 40 VRAM):
    // 40 VRAM slots + 4 RAM slots -> n_scratch = floor(40*0.05) = 2, n_slots = 38.
    topo.n_layer = 16;
    topo.experts.resize(static_cast<size_t>(topo.n_layer) * topo.n_expert);
    topo.groups[0].layers.clear();
    for (uint32_t l = 0; l < topo.n_layer; ++l) topo.groups[0].layers.push_back(l);
    topo.groups[0].total_bytes = static_cast<uint64_t>(topo.n_layer) * topo.n_expert * EXPERT_BYTES;

    std::vector<uint8_t> vram_buf(40 * EXPERT_BYTES, 0);
    vram_region_t r1{ 1, 0, vram_buf.data(), true, 40, nullptr };
    {
        expert_scheduler sched;
        TEST_ASSERT(sched.init(topo, *dio, {f}, 4 * EXPERT_BYTES, {r1}), "init mixed 40 VRAM + 4 RAM");
        const auto* vsp = sched.vram_subpool(0);
        TEST_ASSERT(vsp != nullptr, "vram_subpool present");
        TEST_ASSERT(vsp->n_slots == 38u, "resident n_slots == 38");
        TEST_ASSERT(vsp->n_scratch == 2u, "tail n_scratch == 2");
        TEST_ASSERT(vsp->scratch_busy != nullptr, "scratch_busy initialized");
        TEST_ASSERT(sched.num_slots() == 4u + 38u, "scheduler num_slots excludes n_scratch");
        TEST_ASSERT(vsp->cols.size() == 2u, "2 SoA columns");
        TEST_ASSERT(vsp->cols[1].off == (38u + 2u) * col0_sz, "col1 offset accounts for n_slots + n_scratch");

        // Atomic scratch_busy non-blocking acquire/contention/release.
        TEST_ASSERT(vsp->scratch_busy->exchange(true, std::memory_order_acquire) == false, "first acquire succeeds");
        TEST_ASSERT(vsp->scratch_busy->exchange(true, std::memory_order_acquire) == true,  "second acquire contends");
        vsp->scratch_busy->store(false, std::memory_order_release);
        TEST_ASSERT(vsp->scratch_busy->exchange(true, std::memory_order_acquire) == false, "re-acquire succeeds after release");
        vsp->scratch_busy->store(false, std::memory_order_release);
    }

    // 3. Pure-device pool (pool_bytes == 0): n_scratch == 0 so no permanent slots are sacrificed.
    {
        expert_scheduler sched;
        TEST_ASSERT(sched.init(topo, *dio, {f}, 0, {r1}), "init pure-device 40 VRAM + 0 RAM");
        const auto* vsp = sched.vram_subpool(0);
        TEST_ASSERT(vsp != nullptr, "pure-device vram_subpool present");
        TEST_ASSERT(vsp->n_slots == 40u, "pure-device keeps all 40 slots");
        TEST_ASSERT(vsp->n_scratch == 0u, "pure-device reserves 0 scratch slots");
        TEST_ASSERT(vsp->scratch_busy == nullptr, "pure-device has null scratch_busy");
    }

    // 4. Full-group residency in VRAM (64 slots >= 16 layers * 4 experts): n_scratch == 0.
    std::vector<uint8_t> vram_full_buf(64 * EXPERT_BYTES, 0);
    vram_region_t r_full{ 1, 0, vram_full_buf.data(), true, 64, nullptr };
    {
        expert_scheduler sched;
        TEST_ASSERT(sched.init(topo, *dio, {f}, 4 * EXPERT_BYTES, {r_full}), "init full-group 64 VRAM + 4 RAM");
        const auto* vsp = sched.vram_subpool(0);
        TEST_ASSERT(vsp != nullptr, "full-group vram_subpool present");
        TEST_ASSERT(vsp->n_slots == 64u, "full-group keeps all 64 resident slots");
        TEST_ASSERT(vsp->n_scratch == 0u, "full-group reserves 0 scratch slots");
    }

    // 5. hw_profile adaptive n_scratch reservation (synthetic isolated device names).
    auto& hwp = hw_profile_store::instance();
    hwp.record_dma_h2d("TEST_SLOW_DMA", 20'000'000.0, 2.0);
    hwp.record_compute("TEST_SLOW_DMA", 200'000.0, 2.0, 4, 4.0);
    hwp.record_dma_h2d("TEST_FAST_DMA", 50'000.0, 2.0);
    hwp.record_compute("TEST_FAST_DMA", 50'000.0, 2.0, 4, 4.0);
    {
        vram_region_t r_slow = r1;
        r_slow.dev_name = "TEST_SLOW_DMA";
        expert_scheduler sched;
        TEST_ASSERT(sched.init(topo, *dio, {f}, 4 * EXPERT_BYTES, {r_slow}), "init TEST_SLOW_DMA");
        const auto* vsp = sched.vram_subpool(0);
        TEST_ASSERT(vsp != nullptr && vsp->n_scratch == 0u && vsp->n_slots == 40u,
                    "slow DMA profile skips scratch reservation");
    }
    {
        vram_region_t r_fast = r1;
        r_fast.dev_name = "TEST_FAST_DMA";
        expert_scheduler sched;
        TEST_ASSERT(sched.init(topo, *dio, {f}, 4 * EXPERT_BYTES, {r_fast}), "init TEST_FAST_DMA");
        const auto* vsp = sched.vram_subpool(0);
        TEST_ASSERT(vsp != nullptr && vsp->n_scratch == 2u && vsp->n_slots == 38u,
                    "fast DMA profile preserves scratch reservation");
    }

    dio->close_file(f);
    std::printf("[+] test_scheduler_decode_scratch_slots PASSED\n"); std::fflush(stdout);
    return true;
}

static bool test_scheduler_prefill_borrow_multicolumn_and_evict() {
    constexpr uint32_t M_LAYERS   = 16;
    constexpr uint32_t M_EXPERTS  = 4;
    constexpr size_t   COL_STRIDE = 4096;
    constexpr size_t   EXP_BYTES  = 3 * COL_STRIDE; // 3 SoA columns: gate, up, down

    const std::string path = "temp/test_sched_borrow_mcol.bin";
    {
        std::error_code ec;
        std::filesystem::create_directories("temp", ec);
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        TEST_ASSERT(ofs.is_open(), "create temp bin for borrow test");
        std::vector<uint8_t> buf(M_LAYERS * M_EXPERTS * EXP_BYTES, 0);
        for (uint32_t l = 0; l < M_LAYERS; ++l) {
            for (uint32_t e = 0; e < M_EXPERTS; ++e) {
                for (uint32_t c = 0; c < 3; ++c) {
                    const size_t off = (static_cast<size_t>(l) * M_EXPERTS + e) * EXP_BYTES + c * COL_STRIDE;
                    const uint8_t pat = static_cast<uint8_t>(0x20 + (((l * M_EXPERTS + e) * 3 + c) % 200));
                    std::memset(buf.data() + off, pat, COL_STRIDE);
                }
            }
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    auto dio = async_dio_engine::create(64);
    TEST_ASSERT(dio != nullptr, "create dio for borrow test");
    dio_file_t* f = dio->open_file(path);
    TEST_ASSERT(f != nullptr, "open temp bin for borrow test");

    moe_model_topology_t topo{};
    topo.n_layer          = M_LAYERS;
    topo.n_expert         = M_EXPERTS;
    topo.n_expert_used    = 1;
    topo.embedding_length = 16;
    topo.expert_slot_size = EXP_BYTES;

    moe_model_topology_t::expert_group_t g{};
    g.idx = 0;
    for (uint32_t l = 0; l < M_LAYERS; ++l) g.layers.push_back(l);
    g.expert_size = EXP_BYTES;
    g.total_bytes = static_cast<uint64_t>(M_LAYERS) * M_EXPERTS * EXP_BYTES;
    const char* tags[3] = { "gate", "up", "down" };
    for (uint32_t c = 0; c < 3; ++c) {
        moe_model_topology_t::expert_group_t::column_t col{};
        col.col_index  = c;
        col.name       = std::string("blk.0.ffn_") + tags[c] + "_exps.weight";
        col.tag        = tags[c];
        col.ggml_type  = 0;
        col.ne[0]      = 16; col.ne[1] = 16; col.ne[2] = 1; col.ne[3] = 1;
        col.per_expert = COL_STRIDE;
        g.columns.push_back(col);
    }
    topo.groups.push_back(g);

    topo.experts.resize(static_cast<size_t>(M_LAYERS) * M_EXPERTS);
    for (uint32_t l = 0; l < M_LAYERS; ++l) {
        for (uint32_t e = 0; e < M_EXPERTS; ++e) {
            auto& info = topo.experts[static_cast<size_t>(l) * M_EXPERTS + e];
            info.layer_idx  = static_cast<int32_t>(l);
            info.expert_idx = static_cast<int32_t>(e);
            info.total_expert_bytes = EXP_BYTES;
            sub_tensor_req_t reqs[3]{};
            for (uint32_t c = 0; c < 3; ++c) {
                const uint64_t foff = (static_cast<uint64_t>(l) * M_EXPERTS + e) * EXP_BYTES + c * COL_STRIDE;
                sub_tensor_info_t st{};
                st.name            = std::string("ffn_") + tags[c] + "_exps.weight";
                st.shard_idx       = 0;
                st.abs_file_offset = foff;
                st.byte_size       = COL_STRIDE;
                st.slot_offset     = c * COL_STRIDE;
                info.sub_tensors.push_back(st);

                reqs[c].shard_idx   = 0;
                reqs[c].file_offset = foff;
                reqs[c].byte_size   = COL_STRIDE;
                reqs[c].column      = c;
                reqs[c].col_off     = 0;
            }
            info.read_plan = build_expert_read_plan(reqs, 3);
        }
    }
    topo.expert_dio_staging_size = topo.experts[0].read_plan.total_staging_size;

    // 1. 3-column symmetrical tail borrowing: 40 VRAM slots, 3 regions of 10*4096 bytes each.
    // Single-column borrow would need 30 slots (75%, failing max_pct=50); 3-col needs <= 10 slots (25%).
    {
        std::vector<uint8_t> vram_buf(40 * EXP_BYTES, 0);
        int dummy_dev_buf = 1;
        vram_region_t r1{ 1, 0, vram_buf.data(), true, 40, &dummy_dev_buf, "TEST_BORROW_GPU" };
        expert_scheduler sched;
        TEST_ASSERT(sched.init(topo, *dio, {f}, 8 * EXP_BYTES, {r1}), "init 3-col borrow sched");
        const auto* vsp = sched.vram_subpool(0);
        TEST_ASSERT(vsp != nullptr && vsp->cols.size() == 3u, "3 SoA columns present");

        size_t req[expert_scheduler::kBorrowRegionCount] = { 10 * COL_STRIDE, 10 * COL_STRIDE, 10 * COL_STRIDE, 0, 0, 0 };
        expert_scheduler::borrowed_region_grant_t grants[expert_scheduler::kBorrowRegionCount]{};
        expert_scheduler::borrow_summary_t summary{};
        TEST_ASSERT(sched.borrow_device_regions("TEST_BORROW_GPU", req, 50, 2048, grants, &summary),
                    "3-col symmetrical borrow succeeds within 50% cap");
        TEST_ASSERT(summary.borrowed_slots <= 10u, "3-col symmetrical borrow uses <= 10 slots");
        TEST_ASSERT(summary.total_bytes == 30 * COL_STRIDE, "granted exact total bytes");

        for (size_t i = 0; i < 3; ++i) {
            TEST_ASSERT(grants[i].size == 10 * COL_STRIDE, "grant i size matches");
            bool in_valid_col = false;
            for (const auto& col : vsp->cols) {
                const size_t col_lo = col.off + static_cast<size_t>(vsp->active_slots) * col.stride;
                const size_t col_hi = col.off + static_cast<size_t>(vsp->n_slots + vsp->n_scratch) * col.stride;
                if (grants[i].base_off >= col_lo && grants[i].base_off + grants[i].size <= col_hi) {
                    in_valid_col = true;
                    break;
                }
            }
            TEST_ASSERT(in_valid_col, "grant lies strictly within borrowed tail of a column");
            for (size_t j = i + 1; j < 3; ++j) {
                const bool disjoint = (grants[i].base_off + grants[i].size <= grants[j].base_off) ||
                                      (grants[j].base_off + grants[j].size <= grants[i].base_off);
                TEST_ASSERT(disjoint, "granted regions are strictly non-overlapping");
            }
        }
        sched.release_device_regions("TEST_BORROW_GPU");
        TEST_ASSERT(vsp->borrowed_slots == 0u && vsp->active_slots == vsp->n_slots, "release restores active_slots");
    }

    // 2. Pre-borrow D2D hot-expert compaction (byte-exact) from tail into cold head slot.
    {
        std::vector<uint8_t> vram_buf(40 * EXP_BYTES, 0);
        int dummy_dev_buf = 1;
        vram_region_t r1{ 1, 0, vram_buf.data(), true, 40, &dummy_dev_buf, "TEST_D2D_GPU" };
        expert_scheduler sched;
        TEST_ASSERT(sched.init(topo, *dio, {f}, 8 * EXP_BYTES, {r1}), "init D2D compaction sched");
        // Disable adaptive_pressure so empty RAM does not trigger the low-pressure D2H override;
        // this isolates the high-pressure D2D compaction / large-ub direct-drop decision.
        { auto cfg = sched.policy_cfg(); cfg.adaptive_pressure = false; sched.set_policy_cfg(cfg); }
        sched.set_prefetch_enabled(false);
        sched.start();

        const auto* vsp = sched.vram_subpool(0);
        TEST_ASSERT(vsp != nullptr && vsp->n_slots >= 20u, "D2D subpool ready");

        auto pin_one = [&](uint32_t l, uint32_t e) -> bool {
            uint64_t need[BITMAP_WORDS] = { 0 };
            expert_scheduler::bit_set(need, e);
            batch_await_t aw;
            expert_handle_t h{};
            const int32_t np = sched.pin_layer(l, need, aw, &h, 1);
            if (np != 1 || !h.pinned) return false;
            sched.unpin(h);
            return true;
        };

        // Fill all resident VRAM slots so tail slots are occupied.
        uint32_t loaded = 0;
        uint32_t hot_l = 0, hot_e = 0;
        int32_t  hot_tail_slot = -1;
        for (uint32_t l = 0; l < M_LAYERS && loaded < vsp->n_slots; ++l) {
            for (uint32_t e = 0; e < M_EXPERTS && loaded < vsp->n_slots; ++e) {
                TEST_ASSERT(pin_one(l, e), "fill VRAM slot for D2D test");
                ++loaded;
                const int32_t sl = sched.slot_in_pool(l, e, 1);
                if (sl >= static_cast<int32_t>(vsp->slot_begin + vsp->n_slots - 4)) {
                    hot_l = l; hot_e = e; hot_tail_slot = sl;
                }
            }
        }
        TEST_ASSERT(hot_tail_slot >= 0, "found expert resident in VRAM tail");

        // Warm the tail expert via telemetry so its LFU >> cold head experts.
        const uint16_t ex_arr[1] = { static_cast<uint16_t>(hot_e) };
        const uint16_t ones[1]   = { 1 };
        const uint64_t ev_before = sched.telemetry_events();
        for (uint32_t seq = 1; seq <= 20; ++seq) {
            sched.publish_layer_ids(hot_l, seq, 1, 1000 + seq, ex_arr, ones, 1);
        }
        for (int i = 0; i < 300 && sched.telemetry_events() < ev_before + 20; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        size_t req[expert_scheduler::kBorrowRegionCount] = { 10 * COL_STRIDE, 10 * COL_STRIDE, 10 * COL_STRIDE, 0, 0, 0 };
        expert_scheduler::borrowed_region_grant_t grants[expert_scheduler::kBorrowRegionCount]{};
        expert_scheduler::borrow_summary_t summary{};
        TEST_ASSERT(sched.borrow_device_regions("TEST_D2D_GPU", req, 50, 2048, grants, &summary), "D2D borrow succeeds");
        TEST_ASSERT(summary.d2d_compacted >= 1u, "hot tail resident compacted via D2D");

        const int32_t new_slot = sched.slot_in_pool(hot_l, hot_e, 1);
        TEST_ASSERT(new_slot >= static_cast<int32_t>(vsp->slot_begin) &&
                    new_slot < static_cast<int32_t>(vsp->slot_begin + vsp->active_slots),
                    "compacted hot expert moved into reserved head range");
        const size_t local_idx = static_cast<size_t>(new_slot - static_cast<int32_t>(vsp->slot_begin));
        for (size_t c = 0; c < 3; ++c) {
            const uint8_t* ptr = vram_buf.data() + vsp->cols[c].off + local_idx * vsp->cols[c].stride;
            const uint8_t expected = static_cast<uint8_t>(0x20 + (((hot_l * M_EXPERTS + hot_e) * 3 + c) % 200));
            TEST_ASSERT(ptr[0] == expected && ptr[COL_STRIDE - 1] == expected,
                        "D2D compacted column data is byte-exact");
        }
        sched.release_device_regions("TEST_D2D_GPU");
        sched.stop();
    }

    // 3. Unified next_n_tok eviction: sole copy under small ub=16 -> D2H to RAM; under large ub=2048 -> direct drop.
    {
        std::vector<uint8_t> vram_buf(40 * EXP_BYTES, 0);
        mock_dev_buf dev_ctx{ &vram_buf, 0, 0 };
        vram_region_t r1{ 1, 0, vram_buf.data(), true, 40, &dev_ctx, "TEST_D2H_GPU" };
        expert_scheduler sched;
        sched.set_pool_dma_read(1, mock_dma_read);
        sched.set_pool_dma_write(1, mock_dma_write);
        sched.set_pool_dma_wait(1, mock_dma_wait);
        sched.set_pool_dma_poll(1, mock_dma_poll);
        TEST_ASSERT(sched.init(topo, *dio, {f}, 8 * EXP_BYTES, {r1}), "init D2H/drop sched");
        sched.set_prefetch_enabled(false);
        sched.start();

        const auto* vsp = sched.vram_subpool(0);
        TEST_ASSERT(vsp != nullptr && vsp->n_slots >= 20u, "D2H subpool ready");

        // Fill all resident VRAM slots, keeping head slots pinned so D2D cannot relocate tail residents.
        std::vector<expert_handle_t> pinned_heads;
        uint32_t tail_l = 0, tail_e = 0;
        bool have_tail = false;
        uint32_t loaded = 0;
        for (uint32_t l = 0; l < M_LAYERS && loaded < vsp->n_slots; ++l) {
            for (uint32_t e = 0; e < M_EXPERTS && loaded < vsp->n_slots; ++e) {
                uint64_t need[BITMAP_WORDS] = { 0 };
                expert_scheduler::bit_set(need, e);
                batch_await_t aw;
                expert_handle_t h{};
                const int32_t np = sched.pin_layer(l, need, aw, &h, 1);
                TEST_ASSERT(np == 1 && h.pinned, "pin VRAM slot for D2H test");
                ++loaded;
                const int32_t sl = sched.slot_in_pool(l, e, 1);
                if (sl < static_cast<int32_t>(vsp->slot_begin + vsp->n_slots - 4)) {
                    pinned_heads.push_back(h); // keep head slot pinned
                } else {
                    sched.unpin(h);
                    tail_l = l; tail_e = e; have_tail = true;
                }
            }
        }
        TEST_ASSERT(have_tail, "found unpinned sole expert in tail");

        // Subcase 3a: small next_n_tok=16 -> sole tail copies demote via D2H to RAM.
        size_t req[expert_scheduler::kBorrowRegionCount] = { 4 * COL_STRIDE, 4 * COL_STRIDE, 4 * COL_STRIDE, 0, 0, 0 };
        expert_scheduler::borrowed_region_grant_t grants[expert_scheduler::kBorrowRegionCount]{};
        expert_scheduler::borrow_summary_t summary{};
        TEST_ASSERT(sched.borrow_device_regions("TEST_D2H_GPU", req, 50, 16, grants, &summary), "borrow ub=16 succeeds");
        TEST_ASSERT(summary.d2h_demoted >= 1u, "sole copy under ub=16 demoted via D2H to RAM");
        for (int i = 0; i < 300 && sched.slot_in_pool(tail_l, tail_e, 0) < 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        TEST_ASSERT(sched.slot_in_pool(tail_l, tail_e, 0) >= 0, "demoted tail expert is now READY in RAM");
        sched.release_device_regions("TEST_D2H_GPU");

        for (auto& h : pinned_heads) sched.unpin(h);
        sched.stop();
    }

    // 3b. Unified next_n_tok eviction under large ub=2048 (fresh scheduler so sole_miss_cost uses deterministic default 4.0):
    // sole tail copies direct-drop instead of blocking on D2H.
    {
        std::vector<uint8_t> vram_buf(40 * EXP_BYTES, 0);
        mock_dev_buf dev_ctx{ &vram_buf, 0, 0 };
        vram_region_t r1{ 1, 0, vram_buf.data(), true, 40, &dev_ctx, "TEST_DROP_GPU" };
        expert_scheduler sched;
        sched.set_pool_dma_read(1, mock_dma_read);
        sched.set_pool_dma_write(1, mock_dma_write);
        sched.set_pool_dma_wait(1, mock_dma_wait);
        sched.set_pool_dma_poll(1, mock_dma_poll);
        TEST_ASSERT(sched.init(topo, *dio, {f}, 8 * EXP_BYTES, {r1}), "init drop sched");
        // Disable adaptive_pressure so empty RAM does not trigger the low-pressure D2H override;
        // this isolates the high-pressure D2D compaction / large-ub direct-drop decision.
        { auto cfg = sched.policy_cfg(); cfg.adaptive_pressure = false; sched.set_policy_cfg(cfg); }
        sched.set_prefetch_enabled(false);
        sched.start();

        const auto* vsp = sched.vram_subpool(0);
        TEST_ASSERT(vsp != nullptr && vsp->n_slots >= 20u, "drop subpool ready");

        std::vector<expert_handle_t> pinned_heads;
        uint32_t tail_l = 0, tail_e = 0;
        bool have_tail = false;
        uint32_t loaded = 0;
        for (uint32_t l = 0; l < M_LAYERS && loaded < vsp->n_slots; ++l) {
            for (uint32_t e = 0; e < M_EXPERTS && loaded < vsp->n_slots; ++e) {
                uint64_t need[BITMAP_WORDS] = { 0 };
                expert_scheduler::bit_set(need, e);
                batch_await_t aw;
                expert_handle_t h{};
                const int32_t np = sched.pin_layer(l, need, aw, &h, 1);
                TEST_ASSERT(np == 1 && h.pinned, "pin VRAM slot for drop test");
                ++loaded;
                const int32_t sl = sched.slot_in_pool(l, e, 1);
                if (sl < static_cast<int32_t>(vsp->slot_begin + vsp->n_slots - 4)) {
                    pinned_heads.push_back(h);
                } else {
                    sched.unpin(h);
                    tail_l = l; tail_e = e; have_tail = true;
                }
            }
        }
        TEST_ASSERT(have_tail, "found unpinned sole expert in tail for drop test");

        size_t req[expert_scheduler::kBorrowRegionCount] = { 4 * COL_STRIDE, 4 * COL_STRIDE, 4 * COL_STRIDE, 0, 0, 0 };
        expert_scheduler::borrowed_region_grant_t grants[expert_scheduler::kBorrowRegionCount]{};
        expert_scheduler::borrow_summary_t summary{};
        TEST_ASSERT(sched.borrow_device_regions("TEST_DROP_GPU", req, 50, 2048, grants, &summary), "borrow ub=2048 succeeds");
        TEST_ASSERT(summary.d2h_demoted == 0u && summary.direct_dropped >= 1u,
                    "cold sole copy under ub=2048 direct-dropped");
        TEST_ASSERT(sched.slot_in_pool(tail_l, tail_e, 0) < 0,
                    "direct-dropped expert not written to RAM");
        sched.release_device_regions("TEST_DROP_GPU");

        for (auto& h : pinned_heads) sched.unpin(h);
        sched.stop();
    }

    // 4. Concave per-subpool balance: a small wide-stride group (12 slots, 8KB/col) vs
    // a large narrower-stride group (60 slots, 7KB/col) should route a 64KB region to the
    // large group (~15% evicted) rather than crushing the small group (~67% evicted).
    {
        moe_model_topology_t asym_topo{};
        asym_topo.n_layer = 2;
        asym_topo.n_expert = 2;
        asym_topo.n_expert_used = 1;

        auto make_grp = [&](uint32_t gidx, uint32_t layer, size_t stride) {
            moe_model_topology_t::expert_group_t grp{};
            grp.idx = gidx;
            grp.layers = { layer };
            grp.expert_size = 3 * stride;
            grp.total_bytes = 2 * grp.expert_size;
            for (uint32_t c = 0; c < 3; ++c) {
                moe_model_topology_t::expert_group_t::column_t col{};
                col.col_index = c;
                col.name = std::string("blk.") + std::to_string(layer) + ".ffn_" + tags[c] + "_exps.weight";
                col.tag = tags[c];
                col.per_expert = stride;
                grp.columns.push_back(col);
            }
            return grp;
        };
        const auto g_small = make_grp(0, 0, 8192);
        const auto g_large = make_grp(1, 1, 7168);
        asym_topo.groups = { g_small, g_large };
        asym_topo.experts.resize(4);
        for (uint32_t l = 0; l < 2; ++l) {
            const size_t stride = (l == 0) ? 8192u : 7168u;
            for (uint32_t e = 0; e < 2; ++e) {
                auto& info = asym_topo.experts[l * 2 + e];
                info.layer_idx = static_cast<int32_t>(l);
                info.expert_idx = static_cast<int32_t>(e);
                info.total_expert_bytes = 3 * stride;
                sub_tensor_req_t reqs[3]{};
                for (uint32_t c = 0; c < 3; ++c) {
                    reqs[c].shard_idx = 0;
                    reqs[c].file_offset = c * stride;
                    reqs[c].byte_size = stride;
                    reqs[c].column = c;
                    reqs[c].col_off = 0;
                }
                info.read_plan = build_expert_read_plan(reqs, 3);
            }
        }
        asym_topo.expert_dio_staging_size = asym_topo.experts[0].read_plan.total_staging_size;

        std::vector<uint8_t> small_buf(12 * g_small.expert_size, 0);
        std::vector<uint8_t> large_buf(60 * g_large.expert_size, 0);
        int dummy_small = 1, dummy_large = 2;
        vram_region_t rs{ 1, 0, small_buf.data(), true, 12, &dummy_small, "TEST_ASYM_GPU" };
        vram_region_t rl{ 1, 1, large_buf.data(), true, 60, &dummy_large, "TEST_ASYM_GPU" };

        expert_scheduler sched;
        TEST_ASSERT(sched.init(asym_topo, *dio, {f}, 0, {rs, rl}), "init asym balance sched");
        size_t req[expert_scheduler::kBorrowRegionCount] = { 65536, 0, 0, 0, 0, 0 };
        expert_scheduler::borrowed_region_grant_t grants[expert_scheduler::kBorrowRegionCount]{};
        expert_scheduler::borrow_summary_t summary{};
        TEST_ASSERT(sched.borrow_device_regions("TEST_ASYM_GPU", req, 50, 2048, grants, &summary), "asym borrow succeeds");
        TEST_ASSERT(grants[0].dev_buf == &dummy_large, "balanced planner chooses large group over crushing small group");
        sched.release_device_regions("TEST_ASYM_GPU");
    }

    dio->close_file(f);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::printf("[+] test_scheduler_prefill_borrow_multicolumn_and_evict PASSED\n"); std::fflush(stdout);
    return true;
}

static bool test_scheduler_phase2_prior_and_bbr_isolation() {
    std::printf("--- test_scheduler_phase2_prior_and_bbr_isolation ---\n");
    const std::string path = "temp/test_sched_phase2.bin";
    constexpr uint32_t P_LAYERS = 4;
    constexpr uint32_t P_EXPERTS = 64;
    constexpr uint32_t COL_STRIDE = 4096;
    constexpr uint32_t EXP_BYTES = COL_STRIDE * 3;

    {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> blk(EXP_BYTES, 0x3A);
        for (uint32_t i = 0; i < P_LAYERS * P_EXPERTS; ++i) {
            ofs.write(reinterpret_cast<const char*>(blk.data()), blk.size());
        }
    }

    auto dio = async_dio_engine::create(64);
    TEST_ASSERT(dio != nullptr, "dio init");
    dio_file_t* f = dio->open_file(path);
    TEST_ASSERT(f != nullptr, "open file");

    moe_model_topology_t topo{};
    topo.n_layer          = P_LAYERS;
    topo.n_expert         = P_EXPERTS;
    topo.n_expert_used    = 8;
    topo.embedding_length = 16;
    topo.expert_slot_size = EXP_BYTES;

    moe_model_topology_t::expert_group_t g{};
    g.idx = 0;
    for (uint32_t l = 0; l < P_LAYERS; ++l) g.layers.push_back(l);
    g.expert_size = EXP_BYTES;
    g.total_bytes = static_cast<uint64_t>(P_LAYERS) * P_EXPERTS * EXP_BYTES;
    const char* tags[3] = { "gate", "up", "down" };
    for (uint32_t c = 0; c < 3; ++c) {
        moe_model_topology_t::expert_group_t::column_t col{};
        col.col_index  = c;
        col.name       = std::string("blk.0.ffn_") + tags[c] + "_exps.weight";
        col.tag        = tags[c];
        col.ggml_type  = 0;
        col.ne[0]      = 16; col.ne[1] = 16; col.ne[2] = 1; col.ne[3] = 1;
        col.per_expert = COL_STRIDE;
        g.columns.push_back(col);
    }
    topo.groups.push_back(g);

    topo.experts.resize(static_cast<size_t>(P_LAYERS) * P_EXPERTS);
    for (uint32_t l = 0; l < P_LAYERS; ++l) {
        for (uint32_t e = 0; e < P_EXPERTS; ++e) {
            auto& info = topo.experts[static_cast<size_t>(l) * P_EXPERTS + e];
            info.layer_idx  = static_cast<int32_t>(l);
            info.expert_idx = static_cast<int32_t>(e);
            info.total_expert_bytes = EXP_BYTES;
            sub_tensor_req_t reqs[3]{};
            for (uint32_t c = 0; c < 3; ++c) {
                const uint64_t foff = (static_cast<uint64_t>(l) * P_EXPERTS + e) * EXP_BYTES + c * COL_STRIDE;
                sub_tensor_info_t st{};
                st.name            = std::string("ffn_") + tags[c] + "_exps.weight";
                st.shard_idx       = 0;
                st.abs_file_offset = foff;
                st.byte_size       = COL_STRIDE;
                st.slot_offset     = c * COL_STRIDE;
                info.sub_tensors.push_back(st);
                reqs[c].shard_idx   = 0;
                reqs[c].file_offset = foff;
                reqs[c].byte_size   = COL_STRIDE;
                reqs[c].column      = c;
                reqs[c].col_off     = 0;
            }
            info.read_plan = build_expert_read_plan(reqs, 3);
        }
    }
    topo.expert_dio_staging_size = topo.experts[0].read_plan.total_staging_size;

    const uint32_t vram_slots = 16;
    std::vector<uint8_t> vram_buf(vram_slots * EXP_BYTES, 0);
    mock_dev_buf dev_ctx{ &vram_buf, 0, 0 };
    vram_region_t vr{ 1, 0, vram_buf.data(), true, vram_slots, &dev_ctx, "TEST_P2_GPU" };

    expert_scheduler sched;
    sched.set_pool_dma_read(1, mock_dma_read);
    sched.set_pool_dma_write(1, mock_dma_write);
    sched.set_pool_dma_wait(1, mock_dma_wait);
    sched.set_pool_dma_poll(1, mock_dma_poll);
    TEST_ASSERT(sched.init(topo, *dio, {f}, 64u * EXP_BYTES, {vr}), "init phase2 sched");
    sched.start();

    // 1. Dual-regime BBR isolation & BDP pipeline cap
    TEST_ASSERT(sched.bbr_max_if(0) == 2u, "decode BBR max_if starts at 2");
    TEST_ASSERT(sched.bbr_max_if(1) >= 8u, "prefill BBR max_if starts >= 8");
    TEST_ASSERT(sched.bbr_window_alpha(1) > sched.bbr_window_alpha(0),
                "prefill window_alpha > decode window_alpha");
    TEST_ASSERT(sched.move_pipeline_cap(1) >= sched.move_pipeline_cap(0),
                "prefill BDP move pipeline cap >= decode cap");

    // 2. Feedforward prior zero-lag jump from Decode (B=1) to Prefill (B=2048)
    const double t_dec = sched.estimate_layer_window_ns(1);
    const double t_pre = sched.estimate_layer_window_ns(2048);
    std::printf("  [p2] t_dec=%.1f us, t_pre=%.1f us, cap_dec=%u, cap_pre=%u\n",
                t_dec / 1e3, t_pre / 1e3, sched.move_pipeline_cap(0), sched.move_pipeline_cap(1));
    TEST_ASSERT(t_pre > t_dec * 1.5, "prefill prior window jumps immediately without EMA lag");

    // 3. Prefill (n_t >= 16) pauses preventive clean-copy D2H
    const auto* vsp = sched.vram_subpool(0);
    TEST_ASSERT(vsp != nullptr, "vram subpool ready");
    for (uint32_t e = 0; e < vsp->n_slots; ++e) {
        uint64_t need[BITMAP_WORDS] = { 0 };
        expert_scheduler::bit_set(need, e);
        batch_await_t aw;
        expert_handle_t h{};
        const int32_t np = sched.pin_layer(0, need, aw, &h, 1);
        TEST_ASSERT(np == 1 && h.pinned, "pin vram sole copy");
        sched.unpin(h);
    }
    const uint64_t clean_before = sched.vram_clean_copies();
    uint16_t active_ex[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    uint16_t active_cnt[8] = { 256, 256, 256, 256, 256, 256, 256, 256 };
    sched.publish_layer_ids(0, 1, /*n_t=*/2048, 0, active_ex, active_cnt, 8, nullptr, 0, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    TEST_ASSERT(sched.vram_clean_copies() == clean_before,
                "prefill (n_t=2048) pauses preventive clean-copy D2H");

    sched.stop();
    dio->close_file(f);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::printf("[+] test_scheduler_phase2_prior_and_bbr_isolation PASSED\n"); std::fflush(stdout);
    return true;
}

// Phase 3a: Verify tail scratch slots [n_slots, n_slots + n_scratch) remain strictly
// unborrowed by prefill borrow_device_regions, and Prefill overload scratch offload gating works.
static bool test_scheduler_phase3_prefill_scratch_disjoint_and_offload() {
    const std::string path = "temp/test_sched_phase3.bin";
    constexpr uint32_t P_LAYERS   = 2;
    constexpr uint32_t P_EXPERTS  = 32;
    constexpr size_t   COL_STRIDE = 4096;
    constexpr size_t   EXP_BYTES  = 3 * COL_STRIDE;
    {
        std::filesystem::create_directories("temp");
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        TEST_ASSERT(ofs.good(), "create phase3 test file");
        std::vector<uint8_t> buf(P_LAYERS * P_EXPERTS * EXP_BYTES, 0x33);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    auto dio = async_dio_engine::create(64);
    TEST_ASSERT(dio != nullptr, "dio init");
    dio_file_t* f = dio->open_file(path);
    TEST_ASSERT(f != nullptr, "open file");

    moe_model_topology_t topo{};
    topo.n_layer          = P_LAYERS;
    topo.n_expert         = P_EXPERTS;
    topo.n_expert_used    = 8;
    topo.embedding_length = 16;
    topo.expert_slot_size = EXP_BYTES;

    moe_model_topology_t::expert_group_t g{};
    g.idx = 0;
    for (uint32_t l = 0; l < P_LAYERS; ++l) g.layers.push_back(l);
    g.expert_size = EXP_BYTES;
    g.total_bytes = static_cast<uint64_t>(P_LAYERS) * P_EXPERTS * EXP_BYTES;
    const char* tags[3] = { "gate", "up", "down" };
    for (uint32_t c = 0; c < 3; ++c) {
        moe_model_topology_t::expert_group_t::column_t col{};
        col.col_index  = c;
        col.name       = std::string("blk.0.ffn_") + tags[c] + "_exps.weight";
        col.tag        = tags[c];
        col.ggml_type  = 0;
        col.ne[0]      = 16; col.ne[1] = 16; col.ne[2] = 1; col.ne[3] = 1;
        col.per_expert = COL_STRIDE;
        g.columns.push_back(col);
    }
    topo.groups.push_back(g);

    topo.experts.resize(static_cast<size_t>(P_LAYERS) * P_EXPERTS);
    for (uint32_t l = 0; l < P_LAYERS; ++l) {
        for (uint32_t e = 0; e < P_EXPERTS; ++e) {
            auto& info = topo.experts[static_cast<size_t>(l) * P_EXPERTS + e];
            info.layer_idx  = static_cast<int32_t>(l);
            info.expert_idx = static_cast<int32_t>(e);
            info.total_expert_bytes = EXP_BYTES;
            sub_tensor_req_t reqs[3]{};
            for (uint32_t c = 0; c < 3; ++c) {
                const uint64_t foff = (static_cast<uint64_t>(l) * P_EXPERTS + e) * EXP_BYTES + c * COL_STRIDE;
                sub_tensor_info_t st{};
                st.name            = std::string("ffn_") + tags[c] + "_exps.weight";
                st.shard_idx       = 0;
                st.abs_file_offset = foff;
                st.byte_size       = COL_STRIDE;
                st.slot_offset     = c * COL_STRIDE;
                info.sub_tensors.push_back(st);
                reqs[c].shard_idx   = 0;
                reqs[c].file_offset = foff;
                reqs[c].byte_size   = COL_STRIDE;
                reqs[c].column      = c;
                reqs[c].col_off     = 0;
            }
            info.read_plan = build_expert_read_plan(reqs, 3);
        }
    }
    topo.expert_dio_staging_size = topo.experts[0].read_plan.total_staging_size;

    // 40 VRAM slots (< 64 total experts) so tail scratch slots are reserved.
    const uint32_t vram_slots = 40;
    std::vector<uint8_t> vram_buf(vram_slots * EXP_BYTES, 0);
    mock_dev_buf dev_ctx{ &vram_buf, 0, 0 };
    vram_region_t vr{ 1, 0, vram_buf.data(), true, vram_slots, &dev_ctx, "TEST_P3_GPU" };

    expert_scheduler sched;
    sched.set_pool_dma_read(1, mock_dma_read);
    sched.set_pool_dma_write(1, mock_dma_write);
    sched.set_pool_dma_wait(1, mock_dma_wait);
    sched.set_pool_dma_poll(1, mock_dma_poll);
    TEST_ASSERT(sched.init(topo, *dio, {f}, 64u * EXP_BYTES, {vr}), "init phase3 sched");
    sched.start();

    const auto* vsp = sched.vram_subpool(0);
    TEST_ASSERT(vsp != nullptr && vsp->n_scratch > 0u, "tail scratch slots reserved on subpool");
    TEST_ASSERT(vsp->n_slots + vsp->n_scratch == vram_slots, "n_slots + n_scratch == total");

    // Borrow up to max_evict (n_slots - per_layer = 38 - 32 = 6 slots) and verify EVERY granted
    // byte range lies strictly below sp.n_slots * col.stride (disjoint from [n_slots, n_slots + n_scratch)).
    size_t req[expert_scheduler::kBorrowRegionCount] = { 6 * COL_STRIDE, 6 * COL_STRIDE, 6 * COL_STRIDE, 0, 0, 0 };
    expert_scheduler::borrowed_region_grant_t grants[expert_scheduler::kBorrowRegionCount]{};
    expert_scheduler::borrow_summary_t summary{};
    TEST_ASSERT(sched.borrow_device_regions("TEST_P3_GPU", req, 50, 2048, grants, &summary),
                "borrow with tail scratch reserved succeeds");
    for (size_t r = 0; r < 3; ++r) {
        TEST_ASSERT(grants[r].size == 6 * COL_STRIDE, "grant size matches");
        const size_t g_beg = grants[r].base_off;
        const size_t g_end = g_beg + grants[r].size;
        for (const auto& col : vsp->cols) {
            const size_t sc_beg = col.off + static_cast<size_t>(vsp->n_slots) * col.stride;
            const size_t sc_end = sc_beg + static_cast<size_t>(vsp->n_scratch) * col.stride;
            const bool overlaps = (g_beg < sc_end) && (sc_beg < g_end);
            TEST_ASSERT(!overlaps, "borrowed region strictly disjoint from tail scratch slots");
        }
    }
    // Verify Prefill overload scratch offload decision & counter work even while borrow is active.
    // Tiny 12KB synthetic expert hits the 50us DMA floor, so light (4 tok) stays on CPU while heavy (2048 tok) offloads.
    TEST_ASSERT(!sched.should_offload_prefill_scratch_expert(1, 0, 4),
                "light prefill expert (4 tok) stays on CPU when DMA floor dominates");
    TEST_ASSERT(sched.should_offload_prefill_scratch_expert(1, 0, 2048),
                "heavy prefill expert (2048 tok) eligible for scratch offload while borrow active");
    sched.record_prefill_scratch_experts(5);
    TEST_ASSERT(sched.prefill_scratch_experts() == 5u, "prefill_scratch_experts counter increments");

    sched.release_device_regions("TEST_P3_GPU");
    sched.stop();
    dio->close_file(f);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::printf("[+] test_scheduler_phase3_prefill_scratch_disjoint_and_offload PASSED\n"); std::fflush(stdout);
    return true;
}

int main() {
    std::filesystem::remove("temp/test_sched_hw_profile.json");
#ifdef _WIN32
    _putenv_s("STREAM_MOE_HW_PROFILE", "temp/test_sched_hw_profile.json");
#else
    setenv("STREAM_MOE_HW_PROFILE", "temp/test_sched_hw_profile.json", 1);
#endif
    bool ok = true;
    ok = test_scheduler_load_and_pin() && ok;
    ok = test_scheduler_content() && ok;
    ok = test_scheduler_ntier_pure_device_zero_ram() && ok;
    ok = test_scheduler_tiny_single_digit_ram() && ok;
    ok = test_scheduler_two_hop_cross_device_bounce() && ok;
    ok = test_est2_and_markov_persistence() && ok;
    ok = test_scheduler_nine_markov_prefetch() && ok;
    ok = test_scheduler_llc_evicts_replica_before_sole() && ok;
    ok = test_scheduler_decode_scratch_slots() && ok;
    ok = test_scheduler_prefill_borrow_multicolumn_and_evict() && ok;
    ok = test_scheduler_phase2_prior_and_bbr_isolation() && ok;
    ok = test_scheduler_phase3_prefill_scratch_disjoint_and_offload() && ok;
    if (ok) { std::printf("ALL SCHEDULER TESTS PASSED\n"); return 0; }
    std::printf("SOME SCHEDULER TESTS FAILED\n");
    return 1;
}
