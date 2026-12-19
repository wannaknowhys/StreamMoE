bool llama_model_gemma4::ple_compute_row_ids(
        const llama_token * tokens,
        int32_t             n_tokens,
        int32_t             n_past,
        int32_t             n_ubatch,
        std::vector<int32_t> & out_ids,
        std::vector<size_t>  & out_wave_counts) const {
    if (!per_layer_tok_embd || !tokens || n_ubatch <= 0) {
        return false;
    }
    if (n_past < 0) n_past = 0;
    if (n_past >= n_tokens) return false;

    const int32_t n_eval = n_tokens - n_past;
    const int64_t n_rows = per_layer_tok_embd->ne[1];
    out_ids.clear();
    out_ids.reserve((size_t) n_eval);
    out_wave_counts.clear();
    out_wave_counts.reserve(((size_t) n_eval + (size_t) n_ubatch - 1) / (size_t) n_ubatch);

    for (int32_t u0 = n_past; u0 < n_tokens; u0 += n_ubatch) {
        const int32_t u1 = std::min(u0 + n_ubatch, n_tokens);
        const size_t wave_start = out_ids.size();
        for (int32_t p = u0; p < u1; ++p) {
            const llama_token t = tokens[p];
            out_ids.push_back((t >= 0 && t < n_rows) ? (int32_t) t : 0);
        }
        out_wave_counts.push_back(out_ids.size() - wave_start);
    }
    return !out_wave_counts.empty();
}
