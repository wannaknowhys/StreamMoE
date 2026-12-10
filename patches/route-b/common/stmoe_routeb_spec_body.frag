size_t common_speculative_n_gen_tokens(const common_speculative * spec) {
    size_t t = 0;
    for (const auto & impl : spec->impls) t += impl->n_gen_tokens;
    return t;
}

size_t common_speculative_n_acc_tokens(const common_speculative * spec) {
    size_t t = 0;
    for (const auto & impl : spec->impls) t += impl->n_acc_tokens;
    return t;
}

size_t common_speculative_n_acc_drafts(const common_speculative * spec) {
    size_t t = 0;
    for (const auto & impl : spec->impls) t += impl->n_acc_drafts;
    return t;
}

size_t common_speculative_n_call_accept(const common_speculative * spec) {
    size_t t = 0;
    for (const auto & impl : spec->impls) t += impl->n_call_accept;
    return t;
}

const std::vector<size_t> & common_speculative_n_acc_tokens_per_pos(const common_speculative * spec) {
    static thread_local std::vector<size_t> merged;
    merged.clear();
    size_t n = 0;
    for (const auto & impl : spec->impls) n = std::max(n, impl->n_acc_tokens_per_pos.size());
    merged.resize(n, 0);
    for (const auto & impl : spec->impls) {
        for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
            merged[i] += impl->n_acc_tokens_per_pos[i];
        }
    }
    return merged;
}

void common_speculative_print_stats(const common_speculative * spec, FILE * out) {
    if (!spec || !out) return;
    const size_t n_gen        = common_speculative_n_gen_tokens(spec);
    const size_t n_acc        = common_speculative_n_acc_tokens(spec);
    const size_t n_acc_drafts = common_speculative_n_acc_drafts(spec);
    const size_t n_calls      = common_speculative_n_call_accept(spec);
    const auto & per_pos      = common_speculative_n_acc_tokens_per_pos(spec);
    const double mean_len     = n_calls ? 1.0 + (double) n_acc / (double) n_calls : 1.0;
    std::fprintf(out, "[spec] draft tokens = %zu, accepted = %zu (%.2f%%), verif steps = %zu (nonzero = %zu), mean len = %.2f\n",
                 n_gen, n_acc, n_gen ? 100.0 * n_acc / n_gen : 0.0, n_calls, n_acc_drafts, mean_len);
    if (n_calls > 0 || !per_pos.empty()) {
        const size_t max_k = per_pos.size();
        std::fprintf(out, "[spec] hits[0..%zu] = [", max_k);
        for (size_t k = 0; k <= max_k; ++k) {
            size_t count = 0;
            if (k == 0) {
                const size_t p0 = max_k > 0 ? per_pos[0] : 0;
                count = n_calls >= p0 ? n_calls - p0 : 0;
            } else if (k < max_k) {
                count = per_pos[k - 1] >= per_pos[k] ? per_pos[k - 1] - per_pos[k] : 0;
            } else {
                count = per_pos[max_k - 1];
            }
            std::fprintf(out, "%s%zu", k ? ", " : "", count);
        }
        std::fprintf(out, "]");
        if (!per_pos.empty()) {
            std::fprintf(out, ", acc/pos = [");
            for (size_t i = 0; i < per_pos.size(); ++i) {
                std::fprintf(out, "%s%zu", i ? ", " : "", per_pos[i]);
            }
            std::fprintf(out, "]");
        }
        std::fprintf(out, "\n");
    }
}
