        mparams.dense_placement = nullptr;
        if (params.expert_backend && !params.moe_draft_expert_pools.empty()) {
            const char * ddp = params.draft_dense_placement.c_str();
            if (!params.draft_dense_placement.empty() && !stream_moe::route_b_dense_placement_validate(ddp)) {
                fprintf(stderr, "route B: invalid --moe-draft-dense-placement '%s'\n", ddp);
                exit(1);
            }
            auto * ovr = stream_moe::route_b_setup(model_path.c_str(), {}, params.moe_draft_expert_pools, params.cpuparams.n_threads, true, ddp);
            if (ovr) {
                mparams.tensor_buft_overrides = ovr;
            }
            mparams.n_gpu_layers = 0;
            if (!params.draft_dense_placement.empty()) {
                mparams.dense_placement = ddp;
                if (stream_moe::route_b_dense_placement_uses_gpu(ddp)) {
                    cparams.op_offload = true;
                }
            }
        } else if (mparams.n_gpu_layers == 0) {
            cparams.op_offload = false;
        }
