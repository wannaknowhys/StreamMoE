        mparams.dense_placement = nullptr;
        if (params.expert_backend && (!params.moe_draft_expert_pools.empty() || !params.draft_dense_placement.empty())) {
            const char * ddp = params.draft_dense_placement.c_str();
            if (!params.draft_dense_placement.empty() && !stream_moe::route_b_dense_placement_validate(ddp)) {
                fprintf(stderr, "route B: invalid --draft-dense-placement '%s'\n", ddp);
                exit(1);
            }
            const bool has_draft_pool = !params.moe_draft_expert_pools.empty();
            if (has_draft_pool) {
                auto * ovr = stream_moe::route_b_setup(model_path.c_str(), {}, params.moe_draft_expert_pools, params.cpuparams.n_threads, true, ddp, params.moe_warmup != "off", nullptr, params.moe_warmup == "sync");
                if (ovr) {
                    mparams.tensor_buft_overrides = ovr;
                }
            } else {
                // Decoupled --draft-dense-placement without --draft-expert-pools:
                // keep any draft MoE experts natively on CPU (equivalent to -cmoed)
                // while placing draft dense + KV according to --draft-dense-placement.
                static const llama_model_tensor_buft_override k_draft_cpu_moe_ovr[] = {
                    llm_ffn_exps_cpu_override(),
                    { nullptr, nullptr },
                };
                mparams.tensor_buft_overrides = k_draft_cpu_moe_ovr;
            }
            mparams.n_gpu_layers = 0;
            if (!params.draft_dense_placement.empty()) {
                mparams.dense_placement = ddp;
                // Only enable op_offload when Route B owns draft experts; when draft
                // MoE experts stay natively on CPU, op_offload would try to offload
                // host-resident expert ops to device 0 (e.g. CUDA0) and blow up VRAM.
                cparams.op_offload = has_draft_pool && stream_moe::route_b_dense_placement_uses_gpu(ddp);
            } else {
                cparams.op_offload = false;
            }
        } else if (mparams.n_gpu_layers == 0) {
            cparams.op_offload = false;
        }
