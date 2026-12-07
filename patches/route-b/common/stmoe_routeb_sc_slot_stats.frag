        common_speculative_print_stats(spec);
        {
            char stmoe_buf[512];
            if (stream_moe::route_b_format_perf_delta(stmoe_buf, sizeof(stmoe_buf)) > 0) {
                SLT_INF(*this, "%s\n", stmoe_buf);
            }
        }
