#pragma once

#include "loader/model.h"

#include <string>
#include <vector>

namespace stream_moe {

// Parse GGUF source file(s) into a uniform model_t (read direction, shared
// with the C++ converter). Layout knowledge for original / v2 / v2chunk / v3
// lives here; everything downstream (DIO plan, slot placement, staging
// decision) consumes only model_t.
//
//   parse_model_path(main)       - single main path; original shards
//                                  (-00001-of-N) auto-discovered
//   parse_model(paths)           - explicit list (chunk strip files)
struct external_ple_t {
    int64_t ne[4] = { 1, 1, 1, 1 };
    int32_t type  = 0;
    uint64_t size = 0;
    std::vector<std::string> shard_paths;
    std::vector<src_seg_t>   srcs;
};

model_t parse_model(const std::vector<std::string>& paths);
model_t parse_model_path(const std::string& main_path);

// Returns true if `path` is a standalone PLE GGUF: either an original
// 1-tensor split shard containing only per_layer_token_embd.weight, or
// a stream_moe.layout == "ple-v3" file (single or chunked).
bool is_standalone_ple_gguf(const std::string& path);

// Parse one or more external PLE GGUF files (original 00002 shard, single
// ple-v3, or chunked ple-v3 strips; a single chunk file auto-discovers its
// siblings). Throws std::runtime_error on failure.
external_ple_t parse_external_ple(const std::vector<std::string>& paths);

} // namespace stream_moe
