    if (model.route_b_enabled()) {
        const int layer_idx = (il >= 0 && il < model.hparams.n_layer_all) ? il : -1;
        stream_moe::route_b_on_node(cur, layer_idx, layer_idx >= 0 ? model.dev_layer_physical(layer_idx) : model.dev_output());
    }
