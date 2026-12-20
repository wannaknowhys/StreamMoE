    // StreamMoE route B (expert pool) opt-in
    bool    expert_backend   = false; // route MoE expert tensors to the stream_moe pool
    bool    moe_warmup       = true;  // background .est-ordered warmup of free expert slots on startup
    bool    moe_preload      = false; // block until .est warmup fills RAM/VRAM pools before serving
    // Expert pool spec per model: "<device>:<MB>[,...]" (device = RAM | Vulkan0 | CUDA0 | ...).
    std::vector<std::string> moe_expert_pools;
    std::vector<std::string> moe_draft_expert_pools;
    std::string prompt_log_path;      // append every /v1/chat/completions request body here

    // v2/v3-chunk strip files beyond the main -m model (c2.gguf;c3.gguf;...): passed
    // to route_b so the expert pool opens every strip file.
    std::vector<std::string> expert_model_files;

    // Dense placement (docs/DENSE_PLACEMENT.md, docs/CLI_PARAMETERS.md): "C1:<dev>,C2:<dev>"
    // (GLOBAL = C2 alias; RAM/CPU = host). Empty = all dense on CPU. KV cache follows C1.
    std::string dense_placement;
    std::string draft_dense_placement;
    std::string ple_cache;            // bounded RAM + DIO PLE/Engram row cache (e.g. RAM:2048)
    std::vector<std::string> ple_files; // external PLE GGUF file(s): original 00002, ple-v3, or ple-v3 chunks

    std::vector<std::string> route_b_placement_options;
    std::vector<std::string> route_b_draft_placement_options;
    std::string route_b_fit_source;

    void route_b_track_option(const std::vector<const char *> & names, const std::string & source) {
        for (const char * name : names) {
            const std::string option(name);
            if (option == "--fit") {
                route_b_fit_source = source;
                return;
            }
            if (option == "--spec-draft-ngl" || option == "--spec-draft-device" ||
                option == "--spec-draft-override-tensor" || option == "--spec-draft-cpu-moe" ||
                option == "--spec-draft-n-cpu-moe") {
                const std::string entry = option + " (" + source + ")";
                for (const auto & recorded : route_b_draft_placement_options) {
                    if (recorded == entry) {
                        return;
                    }
                }
                route_b_draft_placement_options.push_back(entry);
                return;
            }
            if (option != "--gpu-layers" && option != "--device" &&
                option != "--main-gpu" && option != "--split-mode" &&
                option != "--tensor-split" && option != "--cpu-moe" &&
                option != "--n-cpu-moe" && option != "--override-tensor" &&
                option != "--kv-offload" && option != "--op-offload" &&
                option != "--no-host") {
                continue;
            }
            const std::string entry = option + " (" + source + ")";
            for (const auto & recorded : route_b_placement_options) {
                if (recorded == entry) {
                    return;
                }
            }
            route_b_placement_options.push_back(entry);
            return;
        }
    }

    std::string route_b_placement_error() const {
        if (!draft_dense_placement.empty() && !expert_backend) {
            return "--draft-dense-placement requires --expert-backend.";
        }
        if (!moe_draft_expert_pools.empty() && !expert_backend) {
            return "--draft-expert-pools requires --expert-backend.";
        }
        if (!ple_cache.empty() && !expert_backend) {
            return "--ple-cache requires --expert-backend.";
        }
        if (!ple_files.empty() && !expert_backend) {
            return "--ple-file requires --expert-backend.";
        }
        if (!expert_backend) {
            return {};
        }
        if (moe_cache_size > 0 || moe_cache_fit || moe_cache_cpu_share > 0.0f) {
            return "--expert-backend cannot be combined with --moe-cache, --moe-cache-fit, or --moe-cache-cpu-share.";
        }
        std::string options;
        for (const auto & option : route_b_placement_options) {
            if (!options.empty()) {
                options += ", ";
            }
            options += option;
        }
        if (!moe_draft_expert_pools.empty() || !draft_dense_placement.empty()) {
            for (const auto & option : route_b_draft_placement_options) {
                if (!options.empty()) {
                    options += ", ";
                }
                options += option;
            }
        }
        if (!route_b_fit_source.empty() && fit_params) {
            if (!options.empty()) {
                options += ", ";
            }
            options += "--fit on (" + route_b_fit_source + ")";
        }
        if (options.empty()) {
            return {};
        }
        return "Route B does not support standard llama.cpp-style placement options with --expert-backend: " +
               options + ". Use --dense-placement / --draft-dense-placement and --expert-pools / --draft-expert-pools; KV cache placement follows C1.";
    }
