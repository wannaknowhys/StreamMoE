bool llama_model_deepseek41::ple_compute_row_ids(
        const llama_token * tokens,
        int32_t             n_tokens,
        int32_t             n_past,
        int32_t             n_ubatch,
        std::vector<int32_t> & out_ids,
        std::vector<size_t>  & out_wave_counts) const {
    if (!per_layer_tok_embd || hparams.ple_n_heads == 0 || !tokens || n_ubatch <= 0 || engram_token_map.empty()) {
        return false;
    }
    if (n_past < 0) n_past = 0;
    if (n_past >= n_tokens) return false;

    int n_engram = 0;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (hparams.is_ple(il)) ++n_engram;
    }
    if (n_engram == 0) return false;

    const int64_t n_gram = hparams.ple_ngram_size;
    const int64_t n_head = hparams.ple_heads_per_ngram;
    const int64_t n_cols = hparams.ple_n_heads;
    const int64_t pad    = engram_token_map[hparams.engram_pad_id];
    const int32_t n_eval = n_tokens - n_past;

    const auto cid = [&](llama_token t) -> int64_t {
        return t < 0 || t >= (llama_token) engram_token_map.size() ? DSV41_ENGRAM_DEAD : engram_token_map[t];
    };

    out_ids.clear();
    out_ids.reserve((size_t) n_eval * (size_t) n_cols * (size_t) n_engram);
    out_wave_counts.clear();
    out_wave_counts.reserve((((size_t) n_eval + (size_t) n_ubatch - 1) / (size_t) n_ubatch) * (size_t) n_engram);

    std::vector<uint64_t> toks(n_gram);
    for (int32_t u0 = n_past; u0 < n_tokens; u0 += n_ubatch) {
        const int32_t u1 = std::min(u0 + n_ubatch, n_tokens);
        for (int e = 0; e < n_engram; ++e) {
            const uint64_t * mult   = hparams.ple_layer_multipliers.data() + (size_t) e * n_gram;
            const uint32_t * primes = hparams.ple_head_vocab_sizes.data()  + (size_t) e * n_cols;
            const uint32_t * offs   = hparams.ple_head_offsets.data()      + (size_t) e * n_cols;
            const size_t wave_start = out_ids.size();
            for (int32_t p = u0; p < u1; ++p) {
                int64_t c = (tokens[p] == LLAMA_TOKEN_NULL) ? DSV41_ENGRAM_DEAD : cid(tokens[p]);
                bool blocked = (c == DSV41_ENGRAM_DEAD);
                toks[0] = blocked ? pad : c;
                for (int64_t s = 1; s < n_gram; ++s) {
                    c = (p - s < 0) ? DSV41_ENGRAM_DEAD : cid(tokens[p - s]);
                    blocked = blocked || (c == DSV41_ENGRAM_DEAD);
                    toks[s] = blocked ? pad : c;
                }
                uint64_t rolling = toks[0] * mult[0];
                for (int64_t o = 1; o < n_gram; ++o) {
                    rolling ^= toks[o] * mult[o];
                    for (int64_t h = 0; h < n_head; ++h) {
                        const int64_t col = (o - 1) * n_head + h;
                        out_ids.push_back((int32_t) (rolling % primes[col] + offs[col]));
                    }
                }
            }
            out_wave_counts.push_back(out_ids.size() - wave_start);
        }
    }
    return !out_wave_counts.empty();
}
