    // StreamMoE route B: when opted in, register the expert-pool backend and
    // route MoE expert tensors (ffn_*_exps) to its weight buft before load.
    // Skip when this common_params IS the draft model (speculative.cpp binds
    // the draft to its own pool, never the main-pool budget).
    const std::string placement_error = params.route_b_placement_error();
    if (!placement_error.empty()) {
        fprintf(stderr, "%s\n", placement_error.c_str());
        exit(1);
    }
    if (params.expert_backend &&
            params.model.path != params.speculative.draft.mparams.path) {
        // common_params_parse pads tensor_buft_overrides with 4096 null entries
        // (llama_params_fit scratch). Our override must sit at the FRONT - the
        // loader reads from index 0 and stops at the first null pattern.
        params.tensor_buft_overrides.clear();
        // Bridge upstream --ple/--shard (params.model.shards) and StreamMoE --ple-file
        // so --no-ple main GGUFs + standalone --ple-only GGUFs work with either flag.
        std::vector<std::string> rb_extra = params.expert_model_files;
        for (const auto & sh : params.model.shards) {
            rb_extra.push_back(sh);
        }
        if (params.ple_files.size() == 1) {
            bool in_shards = false;
            for (const auto & sh : params.model.shards) {
                if (sh == params.ple_files[0]) { in_shards = true; break; }
            }
            if (!in_shards) {
                params.model.shards.push_back(params.ple_files[0]);
            }
        }
        auto * ovr = stream_moe::route_b_setup(params.model.path.c_str(), rb_extra, params.moe_expert_pools, params.cpuparams.n_threads, false, params.dense_placement.c_str(), params.moe_warmup != "off", params.ple_cache.c_str(), params.moe_warmup == "sync", params.ple_files);
        if (ovr) {
            for (auto * p = ovr; p->pattern != nullptr; ++p) {
                params.tensor_buft_overrides.push_back(*p);
            }
            params.tensor_buft_overrides.push_back({ nullptr, nullptr }); // terminator
        } else {
            const char * rb_err = stream_moe::route_b_last_error();
            if (rb_err && *rb_err) {
                exit(1);
            }
        }
        llama_model_kv_override flex_kvo{};
        if (stream_moe::route_b_flex_kv_override(params.model.path.c_str(), &flex_kvo)) {
            bool already_set = false;
            for (const auto & kvo : params.kv_overrides) {
                if (kvo.key[0] == '\0') break;
                if (std::strcmp(kvo.key, flex_kvo.key) == 0) { already_set = true; break; }
            }
            if (!already_set) {
                if (!params.kv_overrides.empty() && params.kv_overrides.back().key[0] == '\0') {
                    params.kv_overrides.pop_back();
                }
                params.kv_overrides.push_back(flex_kvo);
                llama_model_kv_override term{};
                term.key[0] = '\0';
                params.kv_overrides.push_back(term);
            }
        }

        mparams.n_gpu_layers = 0;   // dense default CPU; --dense-placement overrides
        if (!params.dense_placement.empty()) {
            if (!stream_moe::route_b_dense_placement_validate(params.dense_placement.c_str())) {
                fprintf(stderr, "route B: invalid --dense-placement '%s'\n", params.dense_placement.c_str());
                exit(1);
            }
            mparams.dense_placement = params.dense_placement.c_str();
            if (stream_moe::route_b_dense_placement_uses_gpu(params.dense_placement.c_str())) {
                params.no_op_offload = false;
            }
        }
    }
