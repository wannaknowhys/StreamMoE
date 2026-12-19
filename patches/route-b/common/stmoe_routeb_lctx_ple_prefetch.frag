void llama_context::ple_prefetch_tokens(const llama_token * tokens, int32_t n_tokens, int32_t n_past, bool only_if_idle) {
    if (!model.per_layer_tok_embd || !tokens || n_tokens <= 0 || n_past >= n_tokens) {
        return;
    }
    const int32_t n_ub = (int32_t) std::max<uint32_t>(1u, cparams.n_ubatch);
    std::vector<int32_t> ids;
    std::vector<size_t>  wave_counts;
    if (model.ple_compute_row_ids(tokens, n_tokens, n_past, n_ub, ids, wave_counts)) {
        stream_moe::stream_moe_prefetch_ple_prompt_waves(
                model.per_layer_tok_embd, ids.data(), wave_counts.data(), wave_counts.size(), only_if_idle);
    }
}

void llama_ple_prefetch_tokens(
        llama_context     * ctx,
        const llama_token * tokens,
        int32_t             n_tokens,
        int32_t             n_past) {
    if (!ctx) return;
    ctx->ple_prefetch_tokens(tokens, n_tokens, n_past, /*only_if_idle=*/false);
}
