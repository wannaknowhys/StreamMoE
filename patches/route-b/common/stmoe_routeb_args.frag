    // RX590-class Vulkan drivers report a conservative Maintenance4
    // maxBufferSize (~2 GB) that rejects large expert-pool or dense compute
    // buffers before any real allocation (size check, not an OOM). Lift
    // ggml-vulkan's cap just above the requested size so the real
    // vkAllocateMemory heap decides. Argument parsing runs before
    // llama_backend_init, hence before the Vulkan device initializes and reads
    // the env. Track the running maximum so a later smaller pool never shrinks
    // an earlier larger cap. (Sizes come in MB.)
    static size_t stmoe_vk_force_max_mb = 0;
#ifdef _WIN32
#define STMOE_SET_ENV(k, v) ::_putenv_s((k), (v))
#else
#define STMOE_SET_ENV(k, v) ::setenv((k), (v), 1)
#endif
#define STMOE_VK_FORCE_MAX(mb) do { \
        size_t _mb = (size_t)(mb) + 256u; \
        if (_mb < 3072u) _mb = 3072u; \
        if (_mb > stmoe_vk_force_max_mb) { \
            stmoe_vk_force_max_mb = _mb; \
            char _buf[32]; ::snprintf(_buf, sizeof _buf, "%llu", (unsigned long long)_mb * 1024ull * 1024ull); \
            STMOE_SET_ENV("GGML_VK_FORCE_MAX_BUFFER_SIZE", _buf); \
        } \
    } while (0)
#define STMOE_VK_FORCE_MAX_DENSE(val) do { \
        if ((val).find("Vulkan") != std::string::npos) { \
            STMOE_VK_FORCE_MAX(4096u); \
        } \
    } while (0)
    add_opt(common_arg(
        {"--expert-backend"},
        "StreamMoE route B: route MoE expert tensors (ffn_*_exps / ffn_*_shexp) to the stream_moe expert pool",
        [](common_params & params) {
            params.expert_backend = true;
            params.fit_params = false;
            // route B owns where experts compute. Keep llama.cpp from
            // auto-offloading host compute to a GPU backend (op_offload):
            // it steals VRAM for device compute buffers and pulls CPU-numeric
            // runs through device kernels even at -ngl 0. Dense placement on a
            // GPU re-enables op_offload in common.cpp (weightless dense ops
            // must follow their weights).
            params.no_op_offload = true;
        }
    ));
    add_opt(common_arg(
        {"--dense-placement"}, "<C1:dev,C2:dev[,L<a>[-<b>]:dev...][,EMBD:dev][,HEAD:dev][,KV:dev]>",
        "StreamMoE: MAIN model dense placement (docs/DENSE_PLACEMENT.md). C1/LAYER = default per-layer dense, L<a>[-<b>] = per-layer/range override "
        "(all layers; KV cache follows C1 unless KV:dev is set), C2 = global dense default "
        "(alias GLOBAL), EMBD = input token_embd override, HEAD = output/head override. "
        "dev = RAM | CPU | Vulkan0 | CUDA0 | ... Empty = all dense on CPU. Standard llama.cpp "
        "placement options are rejected under --expert-backend.",
        [](common_params & params, const std::string & value) {
            params.dense_placement = value;
            STMOE_VK_FORCE_MAX_DENSE(value);
        }
    ));
    add_opt(common_arg(
        {"--draft-dense-placement"}, "<C1:dev,C2:dev[,L<a>[-<b>]:dev...][,EMBD:dev][,HEAD:dev][,KV:dev]>",
        "StreamMoE: DRAFT model dense placement (e.g. C1:Vulkan0,C2:Vulkan0 or C1:CUDA0,C2:CUDA0). "
        "Works with or without --draft-expert-pools under --expert-backend; KV cache follows C1.",
        [](common_params & params, const std::string & value) {
            params.draft_dense_placement = value;
            STMOE_VK_FORCE_MAX_DENSE(value);
        }
    ));
    add_opt(common_arg(
        {"--expert-pools"}, "DEV:MB,...",
        "StreamMoE: MAIN model expert pools as <device>:<MB> comma list, e.g. RAM:71680,Vulkan0:5120,CUDA0:4096",
        [](common_params & params, const std::string & value) {
            params.expert_backend = true;
            params.fit_params = false;
            params.no_op_offload = true;
            params.moe_expert_pools.clear();
            size_t start = 0;
            while (start <= value.size()) {
                size_t comma = value.find(',', start);
                std::string tok = value.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                if (!tok.empty()) {
                    params.moe_expert_pools.push_back(tok);
                    if (tok.rfind("Vulkan", 0) == 0) {
                        const size_t cl = tok.find(':');
                        if (cl != std::string::npos) STMOE_VK_FORCE_MAX(std::strtoull(tok.c_str() + cl + 1, nullptr, 10));
                    }
                }
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
    ));
    add_opt(common_arg(
        {"--draft-expert-pools"}, "DEV:MB,...",
        "StreamMoE: DRAFT model expert pools as <device>:<MB> comma list, e.g. RAM:0 or Vulkan0:4096,RAM:4096",
        [](common_params & params, const std::string & value) {
            params.moe_draft_expert_pools.clear();
            size_t start = 0;
            while (start <= value.size()) {
                size_t comma = value.find(',', start);
                std::string tok = value.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                if (!tok.empty()) {
                    params.moe_draft_expert_pools.push_back(tok);
                    if (tok.rfind("Vulkan", 0) == 0) {
                        const size_t cl = tok.find(':');
                        if (cl != std::string::npos) STMOE_VK_FORCE_MAX(std::strtoull(tok.c_str() + cl + 1, nullptr, 10));
                    }
                }
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
    ));
    add_opt(common_arg(
        {"--expert-files"}, "PATHS",
        "StreamMoE v2/v3-chunk: extra strip files (semicolon-joined) beyond the main -m model file",
        [](common_params & params, const std::string & value) {
            params.expert_model_files.clear();
            size_t start = 0;
            while (start <= value.size()) {
                size_t semi = value.find(';', start);
                std::string tok = value.substr(start, semi == std::string::npos ? std::string::npos : semi - start);
                if (!tok.empty()) params.expert_model_files.push_back(tok);
                if (semi == std::string::npos) break;
                start = semi + 1;
            }
        }
    ));
    add_opt(common_arg(
        {"--moe-warmup"}, "<off|bg|sync>",
        "StreamMoE: .est-ordered expert pool startup warmup mode (default: bg). "
        "off = disabled, bg = async background fill while idle, sync = block on startup until RAM+VRAM warmup completes",
        [](common_params & params, const std::string & value) {
            if (value != "off" && value != "bg" && value != "sync") {
                throw std::invalid_argument("invalid --moe-warmup mode '" + value + "' (expected: off, bg, or sync)");
            }
            params.moe_warmup = value;
        }
    ));
    add_opt(common_arg(
        {"--ple-cache"}, "RAM:MB",
        "StreamMoE: bounded RAM + Direct I/O cache for PLE/Engram tables (e.g. RAM:2048); Aging-LFU eviction, zero mmap",
        [](common_params & params, const std::string & value) {
            params.ple_cache = value;
        }
    ));
    add_opt(common_arg(
        {"--ple-file"}, "PATHS",
        "StreamMoE: external PLE/Engram GGUF file(s) (semicolon- or comma-joined; supports original 00002 shard, ple-v3, or ple-v3 chunks)",
        [](common_params & params, const std::string & value) {
            params.ple_files.clear();
            size_t start = 0;
            while (start <= value.size()) {
                size_t sep = value.find_first_of(";,", start);
                std::string tok = value.substr(start, sep == std::string::npos ? std::string::npos : sep - start);
                if (!tok.empty()) params.ple_files.push_back(tok);
                if (sep == std::string::npos) break;
                start = sep + 1;
            }
        }
    ));
    add_opt(common_arg(
        {"--prompt-log"}, "PATH",
        "StreamMoE: append every /v1/chat/completions request body to this file",
        [](common_params & params, const std::string & value) {
            params.prompt_log_path = value;
        }
    ));
