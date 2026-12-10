        common_speculative_print_stats(spec);
        if (n_draft_verif_steps > 0) {
            const size_t max_k = n_accepted_per_pos.size();
            std::string hits_str;
            for (size_t k = 0; k <= max_k; ++k) {
                uint64_t count = 0;
                if (k == 0) {
                    const uint64_t p0 = max_k > 0 ? n_accepted_per_pos[0] : 0;
                    count = (uint64_t) n_draft_verif_steps >= p0 ? (uint64_t) n_draft_verif_steps - p0 : 0;
                } else if (k < max_k) {
                    count = n_accepted_per_pos[k - 1] >= n_accepted_per_pos[k] ? n_accepted_per_pos[k - 1] - n_accepted_per_pos[k] : 0;
                } else {
                    count = n_accepted_per_pos[max_k - 1];
                }
                if (k > 0) hits_str += ", ";
                hits_str += std::to_string(count);
            }
            std::string pos_str;
            for (size_t i = 0; i < max_k; ++i) {
                if (i > 0) pos_str += ", ";
                pos_str += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
            }
            SLT_INF(*this, "draft hits[0..%zu] = [%s] (verif=%d), acc/pos = (%s)\n",
                    max_k, hits_str.c_str(), n_draft_verif_steps, pos_str.c_str());
        }
        {
            char stmoe_buf[512];
            if (stream_moe::route_b_format_perf_delta(stmoe_buf, sizeof(stmoe_buf)) > 0) {
                SLT_INF(*this, "%s\n", stmoe_buf);
            }
        }
