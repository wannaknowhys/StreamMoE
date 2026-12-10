        if (n_draft_verif_steps > 0) {
            base["draft_verif_steps"] = n_draft_verif_steps;
            base["draft_mean_len"]    = 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps;
            const size_t max_k = n_draft_accepted_per_pos.size();
            std::vector<uint64_t> draft_hits(max_k + 1, 0);
            for (size_t k = 0; k <= max_k; ++k) {
                if (k == 0) {
                    const uint64_t p0 = max_k > 0 ? n_draft_accepted_per_pos[0] : 0;
                    draft_hits[0] = n_draft_verif_steps >= p0 ? n_draft_verif_steps - p0 : 0;
                } else if (k < max_k) {
                    draft_hits[k] = n_draft_accepted_per_pos[k - 1] >= n_draft_accepted_per_pos[k]
                                  ? n_draft_accepted_per_pos[k - 1] - n_draft_accepted_per_pos[k]
                                  : 0;
                } else {
                    draft_hits[k] = n_draft_accepted_per_pos[max_k - 1];
                }
            }
            base["draft_hits"]        = draft_hits;
            base["draft_acc_per_pos"] = n_draft_accepted_per_pos;
        }
