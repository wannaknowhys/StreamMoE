    if (model.route_b_enabled()) {
        ggml_backend_t stmoe_be = nullptr;
        for (const auto & b : backends) {
            if (std::strcmp(ggml_backend_name(b.get()), "STREAMMOE") == 0) { stmoe_be = b.get(); break; }
        }
        stream_moe::route_b_activate_state(model.route_b_key(), stmoe_be);
        stream_moe::route_b_begin_graph();
    }
