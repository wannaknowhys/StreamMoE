#include "io/async_dio.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace stream_moe;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << (msg) << " (" << #cond << ")\n"; \
        std::exit(1); \
    } \
} while (0)

static void run_roundtrip(const std::string& path, const std::vector<uint8_t>& expected, const char* label) {
    auto engine = async_dio_engine::create(64);
    CHECK(engine != nullptr, "async_dio_engine::create");

    dio_file_t* file = engine->open_file(path);
    CHECK(file != nullptr, "open_file");
    CHECK(file->file_size == expected.size(), "file_size match");

    constexpr uint32_t kNumReqs = 8;
    constexpr uint32_t kChunkLen = 4096; // 4KB sector aligned

    std::vector<aligned_buffer_ptr> bufs;
    bufs.reserve(kNumReqs);
    std::vector<aio_req_t> reqs(kNumReqs);

    for (uint32_t i = 0; i < kNumReqs; ++i) {
        bufs.push_back(make_aligned_buffer(kChunkLen));
        reqs[i].file        = file;
        reqs[i].file_offset = static_cast<uint64_t>(i) * kChunkLen;
        reqs[i].aligned_buf = bufs[i].get();
        reqs[i].aligned_len = kChunkLen;
        reqs[i].user_data   = reinterpret_cast<void*>(static_cast<uintptr_t>(i + 1));
    }

    int32_t submitted = engine->submit_batch(reqs.data(), kNumReqs);
    CHECK(submitted == static_cast<int32_t>(kNumReqs), "submit_batch count");

    uint32_t completed_total = 0;
    aio_req_t* out[kNumReqs] = {};
    while (completed_total < kNumReqs) {
        uint32_t n = engine->wait_events(out, kNumReqs - completed_total, 1, 5000);
        CHECK(n > 0, "wait_events returned > 0");
        for (uint32_t i = 0; i < n; ++i) {
            aio_req_t* r = out[i];
            CHECK(r != nullptr, "completed req non-null");
            CHECK(r->is_completed, "req.is_completed");
            CHECK(r->error_code == 0, "req.error_code == 0");
            CHECK(r->bytes_read == kChunkLen, "req.bytes_read == kChunkLen");
            uintptr_t idx = reinterpret_cast<uintptr_t>(r->user_data) - 1;
            CHECK(idx < kNumReqs, "user_data index in range");
            CHECK(std::memcmp(r->aligned_buf, expected.data() + idx * kChunkLen, kChunkLen) == 0,
                  "payload byte-for-byte match");
            completed_total++;
        }
    }

    engine->close_file(file);
    std::cout << "[PASS] test_async_dio_engine (" << label << "): "
              << kNumReqs << " x " << kChunkLen << "B verified\n";
}

int main() {
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / "streammoe_test_async_dio_engine.bin";

    constexpr size_t kFileSize = 8 * 4096;
    std::vector<uint8_t> data(kFileSize);
    for (size_t i = 0; i < kFileSize; ++i) {
        data[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    }

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        CHECK(ofs.good(), "create temp test file");
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        ofs.flush();
        CHECK(ofs.good(), "write temp test file");
    }

    const std::string path_u8 = tmp.string();

#if defined(__linux__)
    for (const char* mode : {"auto", "uring", "aio", "pread"}) {
        setenv("STREAM_MOE_IO_ENGINE", mode, 1);
        run_roundtrip(path_u8, data, mode);
    }
    unsetenv("STREAM_MOE_IO_ENGINE");
#else
    run_roundtrip(path_u8, data, "default");
#endif

    std::error_code ec;
    fs::remove(tmp, ec);
    return 0;
}
