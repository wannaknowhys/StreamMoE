// Integration test for expert_scheduler: synthetic MoE topology + temp file,
// exercises DIO load, slot pin/unpin, eviction and hit/miss telemetry.
// Cross-platform (async_dio Win IOCP / POSIX pread), no real GGUF needed.
#include "backend/scheduler.h"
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

int main() {
    bool ok = true;
    ok = test_scheduler_load_and_pin() && ok;
    ok = test_scheduler_content() && ok;
    ok = test_scheduler_ntier_pure_device_zero_ram() && ok;
    ok = test_scheduler_tiny_single_digit_ram() && ok;
    ok = test_scheduler_two_hop_cross_device_bounce() && ok;
    ok = test_est2_and_markov_persistence() && ok;
    if (ok) { std::printf("ALL SCHEDULER TESTS PASSED\n"); return 0; }
    std::printf("SOME SCHEDULER TESTS FAILED\n");
    return 1;
}
