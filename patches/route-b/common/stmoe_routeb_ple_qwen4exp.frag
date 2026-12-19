bool llama_model_qwen4exp::ple_compute_row_ids(
        const llama_token * tokens,
        int32_t             n_tokens,
        int32_t             n_past,
        int32_t             n_ubatch,
        std::vector<int32_t> & out_ids,
        std::vector<size_t>  & out_wave_counts) const {
    if (!per_layer_tok_embd || hparams.ple_n_heads == 0 || !tokens || n_ubatch <= 0) {
        return false;
    }
    if (n_past < 0) n_past = 0;
    if (n_past >= n_tokens) return false;

    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int32_t n_eval   = n_tokens - n_past;

    out_ids.clear();
    out_ids.reserve((size_t) n_eval * (size_t) n_heads);
    out_wave_counts.clear();
    out_wave_counts.reserve(((size_t) n_eval + (size_t) n_ubatch - 1) / (size_t) n_ubatch);

    int64_t ctx[LLAMA_MAX_PLE_NGRAM];
    for (int32_t u0 = n_past; u0 < n_tokens; u0 += n_ubatch) {
        const int32_t u1 = std::min(u0 + n_ubatch, n_tokens);
        const size_t wave_start = out_ids.size();
        for (int32_t p = u0; p < u1; ++p) {
            ctx[0] = (tokens[p] == LLAMA_TOKEN_NULL) ? img_tok : tokens[p];
            bool cut = false;
            for (int64_t s = 1; s < n_gram; ++s) {
                const llama_token t = (cut || p - s < 0) ? LLAMA_TOKEN_NULL : tokens[p - s];
                cut = cut || t < 0 || t == eos;
                ctx[s] = cut ? eos : t;
            }
            for (int64_t n = 2; n <= n_gram; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
                for (int64_t j = 1; j < n; ++j) {
                    mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
                }
                const int64_t base = (n - 2) * per_gram;
                for (int64_t g = 0; g < per_gram; ++g) {
                    const int64_t h_i = base + g;
                    out_ids.push_back((int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]));
                }
            }
        }
        out_wave_counts.push_back(out_ids.size() - wave_start);
    }
    return !out_wave_counts.empty();
}
