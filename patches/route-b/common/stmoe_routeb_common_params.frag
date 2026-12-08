    // StreamMoE route B (expert pool) opt-in
    bool    expert_backend   = false; // route MoE expert tensors to the stream_moe pool
    // Expert pool spec per model: "<device>:<MB>[,...]" (device = RAM | Vulkan0 | ...).
    // MAIN model pools. Legacy --moe-ram-pool N == "RAM:N", --moe-vram-pool N == "Vulkan0:N".
    std::vector<std::string> moe_expert_pools;
    // DRAFT model pools (legacy --moe-draft-ram-pool/--moe-draft-vram-pool feed here).
    std::vector<std::string> moe_draft_expert_pools;
    std::string prompt_log_path;      // append every /v1/chat/completions request body here

    // v2-chunk strip files beyond the main -m model (c2.gguf;c3.gguf;...): passed
    // to route_b so the expert pool opens every strip file.
    std::vector<std::string> expert_model_files;

    // KV placement as a collection, e.g. "RAM,VRAM0,VRAM1" (multi-replica
    // mirrors are a future feature; today only the first element is honored)
    std::vector<std::string> kv_placement;

    // Dense placement (docs/DENSE_PLACEMENT.md, Phase 1a): "C1:<dev>,C2:<dev>"
    // (GLOBAL = C2 alias; RAM/CPU = host). Empty = all dense on CPU.
    std::string dense_placement;
    std::string draft_dense_placement;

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
                option != "--no-host" && option != "--kv-placement") {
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
        if (!draft_dense_placement.empty() && (!expert_backend || moe_draft_expert_pools.empty())) {
            return "--moe-draft-dense-placement requires --expert-backend and --moe-draft-expert-pools.";
        }
        if (!expert_backend) {
            return {};
        }
        std::string options;
        for (const auto & option : route_b_placement_options) {
            if (!options.empty()) {
                options += ", ";
            }
            options += option;
        }
        if (!moe_draft_expert_pools.empty()) {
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
               options + ". Use --dense-placement / --moe-draft-dense-placement and --moe-expert-pools / --moe-draft-expert-pools; KV cache placement follows C1.";
    }
