        if (model.route_b_enabled()) {
            ggml_backend_t stmoe_be = nullptr;
            for (auto & b : backends) {
                if (std::strcmp(ggml_backend_name(b.get()), "STREAMMOE") == 0) { stmoe_be = b.get(); break; }
            }
            const void * chain_key = sched_alt ? static_cast<const void *>(sched.get()) : static_cast<const void *>(stmoe_be);
            if (stmoe_be) stream_moe::stream_moe_backend_set_chain_key(stmoe_be, chain_key);
            stream_moe::route_b_activate_state(model.route_b_key(), chain_key);
            std::vector<ggml_backend_dev_t> physical_layers;
            for (int il = 0; il < model.hparams.n_layer_all; ++il) {
                physical_layers.push_back(model.dev_layer_physical(il));
            }
            for (const auto & node : res->get_fused_nodes()) {
                stream_moe::route_b_on_node(node.tensor, node.il, model.dev_layer_physical(node.il));
            }
            for (auto & b : backends) {
                auto * dev = ggml_backend_get_device(b.get());
                if (std::strcmp(ggml_backend_dev_name(dev), "STREAMMOE") != 0) {
                    stream_moe::route_b_add_device_backend(ggml_backend_dev_name(dev), b.get());
                }
            }
            stream_moe::moe_chain_verify_graph(gf);
            if (stmoe_be) {
                stream_moe::moe_chain_assign_backend(gf, sched.get(), stmoe_be, physical_layers);
            }
        }
