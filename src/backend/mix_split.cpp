#ifndef STREAMMOE_BUILD_VIA_SCRIPT
#error "This project must be compiled using build.bat only."
#endif

#include "backend/mix_split.h"

#include <algorithm>
#include <cstring>

namespace stream_moe {

namespace {

// Histogram-peeling: given bucket[] (bucket[c] = number of tokens that hit the
// pool exactly c times, c in [0, n_k]), produce the layer bounds v[1..m] of the
// nonzero counts and, per round, the set of tokens still active. Because tokens
// are only identified by their hit count here, the per-round token set is
// expressed as (count, n_tokens) pairs in the plan builder which keeps real
// token indices.
struct peel_bounds_t {
    std::vector<uint32_t> v;   // v[0]=0, v[j] = j-th distinct nonzero count
    std::vector<uint32_t> w;   // w[j] = v[j] - v[j-1]
};

peel_bounds_t peel_bounds(const std::vector<uint32_t>& bucket) {
    peel_bounds_t b;
    std::vector<uint32_t> counts;
    counts.reserve(bucket.size());
    for (uint32_t c = 1; c < bucket.size(); ++c) {
        if (bucket[c] != 0) counts.push_back(c);
    }
    // counts is ascending already (we scanned c=1..), so no sort needed.
    b.v.assign(counts.size() + 1, 0);
    b.w.assign(counts.size(), 0);
    for (size_t j = 0; j < counts.size(); ++j) {
        b.v[j + 1] = counts[j];
        b.w[j]     = counts[j] - (j == 0 ? 0 : counts[j - 1]);
    }
    return b;
}

} // namespace

mix_plan_t build_mix_plan(const int32_t* ids, uint32_t n_expert_used, uint32_t n_tokens,
                          const int32_t* expert_pool, uint32_t n_expert, uint32_t n_pools,
                          std::vector<int32_t>& out_ids,
                          std::vector<mix_scatter_t>& out_scatter,
                          std::vector<mix_round_t>& out_rounds) {
    out_ids.clear();
    out_scatter.clear();
    out_rounds.clear();

    mix_plan_t plan;
    plan.n_expert_used = n_expert_used;
    plan.n_tokens      = n_tokens;
    plan.n_pools       = n_pools;

    if (!ids || n_tokens == 0 || n_expert_used == 0 || !expert_pool || n_pools == 0) return plan;

    // Flat storage for per-(pool, token) routed slot indices (k) and hit counts.
    // Avoids O(n_pools * n_tokens) nested vector allocations per layer.
    const size_t stride_tok  = static_cast<size_t>(n_expert_used);
    const size_t stride_pool = static_cast<size_t>(n_tokens) * stride_tok;
    std::vector<uint32_t> hit_count(static_cast<size_t>(n_pools) * n_tokens, 0);
    std::vector<uint32_t> ks_flat(static_cast<size_t>(n_pools) * stride_pool);

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const size_t t_off = static_cast<size_t>(t) * stride_tok;
        for (uint32_t k = 0; k < n_expert_used; ++k) {
            const int32_t e = ids[t_off + k];
            if (e < 0 || static_cast<uint32_t>(e) >= n_expert) continue;
            const int32_t p = expert_pool[e];
            if (p < 0 || static_cast<uint32_t>(p) >= n_pools) continue;
            const size_t pi = static_cast<size_t>(p);
            const uint32_t pos = hit_count[pi * n_tokens + t]++;
            ks_flat[pi * stride_pool + t_off + pos] = k;
        }
    }

    std::vector<uint32_t> bucket(static_cast<size_t>(n_expert_used) + 1, 0);
    std::vector<uint32_t> active;
    active.reserve(n_tokens);

    for (uint32_t p = 0; p < n_pools; ++p) {
        const size_t pi = static_cast<size_t>(p);
        const uint32_t* hc = hit_count.data() + pi * n_tokens;
        const uint32_t* ks_pool = ks_flat.data() + pi * stride_pool;

        std::fill(bucket.begin(), bucket.end(), 0);
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const uint32_t c = hc[t];
            if (c > n_expert_used) continue;   // defensive
            bucket[c]++;
        }

        const peel_bounds_t bounds = peel_bounds(bucket);
        if (bounds.v.size() <= 1) continue;   // all-zero bucket: no work for this pool

        // Round j consumes, for each token with count >= v[j], the slice of its
        // ks from v[j-1] to v[j]. Tokens with a higher count keep the tail for
        // later rounds.
        for (size_t j = 1; j < bounds.v.size(); ++j) {
            const uint32_t w = bounds.w[j - 1];
            const uint32_t vj = bounds.v[j];
            active.clear();
            for (uint32_t t = 0; t < n_tokens; ++t) {
                if (hc[t] >= vj) active.push_back(t);
            }
            if (active.empty() || w == 0) continue;
            const uint32_t off = static_cast<uint32_t>(out_ids.size());
            const uint32_t n_active = static_cast<uint32_t>(active.size());
            out_ids.reserve(out_ids.size() + static_cast<size_t>(n_active) * w);
            out_scatter.reserve(out_scatter.size() + static_cast<size_t>(n_active) * w);
            // llama layout: row = token (a), k fastest. For each active token,
            // its ks slice [v[j-1], v[j]) are this round's slots.
            const uint32_t vprev = bounds.v[j - 1];
            for (const uint32_t t : active) {
                const size_t t_off = static_cast<size_t>(t) * stride_tok;
                const uint32_t* ks = ks_pool + t_off;
                for (uint32_t s = vprev; s < vj; ++s) {
                    const uint32_t k = ks[s];
                    out_ids.push_back(ids[t_off + k]);
                    out_scatter.push_back({ t, k });
                }
            }
            out_rounds.push_back({ p, w, n_active, off });
        }
    }

    plan.ids      = out_ids.data();
    plan.scatter  = out_scatter.data();
    plan.rounds   = out_rounds.data();
    plan.n_rounds = static_cast<uint32_t>(out_rounds.size());
    return plan;
}

} // namespace stream_moe
