        // StreamMoE multi-model pools (docs/MULTI_MODEL_POOL.md): the draft
        // model gets its own expert pool + buft only when --moe-draft-expert-pools
        // is specified. Otherwise load the draft model normally (full residency on
        // stock CPU/GPU) so it does not clobber the main model''s Route B chain.
        if (params.expert_backend && !params.moe_draft_expert_pools.empty()) {
            auto * ovr = stream_moe::route_b_setup(model_path.c_str(), {}, params.moe_draft_expert_pools, params.cpuparams.n_threads, true, "");
            if (ovr) {
                mparams.tensor_buft_overrides = ovr; // draft pool''s own (terminated) array
            }
        } else if (mparams.n_gpu_layers == 0) {
            cparams.op_offload = false;
        }
