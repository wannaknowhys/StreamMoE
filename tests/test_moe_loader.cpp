#include "loader/moe_loader.h"
#include "loader/model_builder.h"
#include "loader/topo_builder.h"
#include "convert/writer.h"
#include "common/logger.h"

#include "ggml.h"
#include "gguf.h"

#include <iostream>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

using namespace stream_moe;

#define TEST_ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "[-] ASSERTION FAILED: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
            return false; \
        } \
    } while(0)

#define TEST_PASS(name) \
    std::cout << "[+] TEST PASSED: " << name << std::endl

// Test 1: Dense GGUF Model parsing (Qwen3-VL)
bool test_dense_gguf_parsing() {
    const std::string qwen_path = "F:/Dev/computer-use/Qwen3-VL-2B-Instruct-Q4_K_M.gguf";
    if (!std::filesystem::exists(qwen_path)) {
        LOG_WARN("Qwen3-VL test file not found (skipping)");
        return true;
    }

    auto topo = moe_loader::parse_gguf_topology(qwen_path);
    TEST_ASSERT(!topo.arch_name.empty(), "arch_name should not be empty");
    TEST_ASSERT(topo.n_layer > 0, "n_layer should be > 0");
    TEST_ASSERT(topo.n_expert == 0, "Dense model should have 0 experts");
    TEST_ASSERT(topo.moe_layers.empty(), "Dense model should have 0 MoE layers");

    LOG_INFO("Dense Model verified: arch=" << topo.arch_name << ", layers=" << topo.n_layer);
    TEST_PASS("test_dense_gguf_parsing");
    return true;
}

// Test 2: Real MoE Model Parsing & Homogeneity Verification (DeepSeek-V4 Shard 1)
bool test_real_moe_gguf_parsing() {
    const std::string ds_path = "N:/AI_LLM/DeepSeek-V4-Flash-0731/DeepSeek-V4-Flash-0731-UD-Q8_K_XL-00001-of-00005.gguf";
    if (!std::filesystem::exists(ds_path)) {
        LOG_WARN("DeepSeek-V4 Shard 1 test file not found (skipping)");
        return true;
    }

    auto topo = moe_loader::parse_gguf_topology(ds_path);
    TEST_ASSERT(!topo.arch_name.empty(), "arch_name should not be empty");
    TEST_ASSERT(topo.n_layer > 0, "n_layer should be > 0");
    TEST_ASSERT(topo.n_expert > 0, "MoE model must have n_expert > 0");
    TEST_ASSERT(!topo.groups.empty(), "MoE model must have expert groups");
    TEST_ASSERT(topo.groups[0].expert_size > 0, "group expert_size must be > 0");
    TEST_ASSERT(!topo.groups[0].columns.empty(), "group must have SoA columns");
    // SoA columns: every expert tensor of the group is one column with a
    // positive compact per-expert stride (the DIO/vulkan slice unit).
    for (const auto& c : topo.groups[0].columns) {
        TEST_ASSERT(c.per_expert > 0, "column per_expert must be > 0");
    }

    LOG_INFO("DeepSeek-V4 MoE Topology verified: "
             << "arch=" << topo.arch_name
             << ", layers=" << topo.n_layer
             << ", moe_layers=" << topo.moe_layers.size()
             << ", n_expert=" << topo.n_expert
             << ", n_expert_used=" << topo.n_expert_used
             << ", groups=" << topo.groups.size()
             << ", group0_expert_size=" << (topo.groups[0].expert_size / 1024) << " KB"
             << ", group0_columns=" << topo.groups[0].columns.size());

    // Inspect first MoE layer expert 0 read plan
    if (!topo.moe_layers.empty()) {
        uint32_t first_moe_l = topo.moe_layers[0];
        const auto& exp0 = topo.get_expert(first_moe_l, 0);
        TEST_ASSERT(exp0.layer_idx == static_cast<int32_t>(first_moe_l), "Layer idx mismatch");
        TEST_ASSERT(exp0.expert_idx == 0, "Expert idx mismatch");
        TEST_ASSERT(!exp0.sub_tensors.empty(), "Sub-tensors should not be empty");
        TEST_ASSERT(exp0.read_plan.num_tensors == exp0.sub_tensors.size(), "Read plan tensor count mismatch");
        
        LOG_INFO("Expert 0 in Layer " << first_moe_l << " has " << exp0.sub_tensors.size() << " sub-tensors:");
        for (const auto& st : exp0.sub_tensors) {
            LOG_INFO("  - Sub-tensor " << st.name << ": size=" << st.byte_size << " bytes, file_offset=" << st.abs_file_offset);
        }
    }

    TEST_PASS("test_real_moe_gguf_parsing");
    return true;
}

// Test 3: Heterogeneous MoVA (attn_v_exps n_value_expert=4 != ffn n_expert=8)
// Verifies raw/v2/v3/v3chunk parsing, virtual sched_layer mapping, per-group
// n_expert accounting, and byte-exact expert slice roundtrip.
bool test_hetero_mova_roundtrip() {
    namespace fs = std::filesystem;
    const fs::path work_dir = fs::path("temp") / "test_mova_hetero";
    std::error_code ec;
    fs::remove_all(work_dir, ec);
    fs::create_directories(work_dir, ec);

    struct dir_guard_t {
        fs::path p;
        ~dir_guard_t() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } guard{ work_dir };

    const fs::path raw_path     = work_dir / "mova_raw.gguf";
    const fs::path v2_path      = work_dir / "mova_v2.gguf";
    const fs::path v3_path      = work_dir / "mova_v3.gguf";
    const fs::path v3chunk_dir  = work_dir / "v3chunk";
    fs::create_directories(v3chunk_dir, ec);

    // Build a synthetic 2-layer MoVA GGUF:
    //   L0: dense
    //   L1: FFN experts (n_expert=8, 3 branches) + attn_v_exps (n_value_expert=4, 1 branch)
    constexpr uint32_t kNPhys    = 2;
    constexpr uint32_t kNFfnExp  = 8;
    constexpr uint32_t kNValExp  = 4;
    constexpr int64_t  kEmb      = 64;
    constexpr int64_t  kFfExp    = 32;
    constexpr int64_t  kValDim   = 16;

    std::vector<float> buf_emb(kEmb * 16, 0.25f);
    std::vector<float> buf_norm0(kEmb, 1.0f);
    std::vector<float> buf_norm1(kEmb, 1.5f);
    std::vector<float> buf_gate(kEmb * kFfExp * kNFfnExp);
    std::vector<float> buf_up(kEmb * kFfExp * kNFfnExp);
    std::vector<float> buf_down(kFfExp * kEmb * kNFfnExp);
    std::vector<float> buf_attnv(kEmb * kValDim * kNValExp);

    for (uint32_t e = 0; e < kNFfnExp; ++e) {
        const size_t n = static_cast<size_t>(kEmb * kFfExp);
        for (size_t i = 0; i < n; ++i) {
            buf_gate[e * n + i] = static_cast<float>(1000u + e * 100u + (i % 97u));
            buf_up  [e * n + i] = static_cast<float>(2000u + e * 100u + (i % 89u));
            buf_down[e * n + i] = static_cast<float>(3000u + e * 100u + (i % 83u));
        }
    }
    for (uint32_t e = 0; e < kNValExp; ++e) {
        const size_t n = static_cast<size_t>(kEmb * kValDim);
        for (size_t i = 0; i < n; ++i) {
            buf_attnv[e * n + i] = static_cast<float>(5000u + e * 100u + (i % 79u));
        }
    }

    ggml_init_params gp = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
    ggml_context* gctx = ggml_init(gp);
    TEST_ASSERT(gctx != nullptr, "ggml_init failed");
    gguf_context* ctx = gguf_init_empty();
    TEST_ASSERT(ctx != nullptr, "gguf_init_empty failed");

    gguf_set_val_str(ctx, "general.architecture", "k2-horizon");
    gguf_set_val_u32(ctx, "k2-horizon.block_count", kNPhys);
    gguf_set_val_u32(ctx, "k2-horizon.embedding_length", static_cast<uint32_t>(kEmb));
    gguf_set_val_u32(ctx, "k2-horizon.attention.head_count", 4u);
    gguf_set_val_u32(ctx, "k2-horizon.attention.head_count_kv", 2u);
    gguf_set_val_u32(ctx, "k2-horizon.expert_count", kNFfnExp);
    gguf_set_val_u32(ctx, "k2-horizon.expert_used_count", 2u);
    gguf_set_val_u32(ctx, "k2-horizon.attention.value_expert_count", kNValExp);
    gguf_set_val_u32(ctx, "k2-horizon.attention.value_expert_used_count", 2u);

    auto add_t = [&](const char* name, int nd, const int64_t ne[4], void* data) {
        ggml_tensor* t = ggml_new_tensor(gctx, GGML_TYPE_F32, nd, ne);
        ggml_set_name(t, name);
        t->data = data;
        gguf_add_tensor(ctx, t);
    };
    const int64_t ne_emb[4]   = { kEmb, 16, 1, 1 };
    const int64_t ne_norm[4]  = { kEmb, 1, 1, 1 };
    const int64_t ne_gu[4]    = { kEmb, kFfExp, static_cast<int64_t>(kNFfnExp), 1 };
    const int64_t ne_dn[4]    = { kFfExp, kEmb, static_cast<int64_t>(kNFfnExp), 1 };
    const int64_t ne_av[4]    = { kEmb, kValDim, static_cast<int64_t>(kNValExp), 1 };

    add_t("token_embd.weight",          2, ne_emb,  buf_emb.data());
    add_t("blk.0.attn_norm.weight",     1, ne_norm, buf_norm0.data());
    add_t("blk.1.attn_norm.weight",     1, ne_norm, buf_norm1.data());
    add_t("blk.1.ffn_gate_exps.weight", 3, ne_gu,   buf_gate.data());
    add_t("blk.1.ffn_up_exps.weight",   3, ne_gu,   buf_up.data());
    add_t("blk.1.ffn_down_exps.weight", 3, ne_dn,   buf_down.data());
    add_t("blk.1.attn_v_exps.weight",   3, ne_av,   buf_attnv.data());

    const bool wrote = gguf_write_to_file(ctx, raw_path.string().c_str(), /*only_meta=*/false);
    gguf_free(ctx);
    ggml_free(gctx);
    TEST_ASSERT(wrote, "failed to write synthetic MoVA GGUF");

    auto read_segs = [&](const model_t& m, const std::vector<src_seg_t>& segs, size_t expected_bytes, std::vector<uint8_t>& out) -> bool {
        out.assign(expected_bytes, 0);
        for (const auto& s : segs) {
            std::FILE* f = std::fopen(m.files[s.file].c_str(), "rb");
            TEST_ASSERT(f != nullptr, "cannot open source shard for verify");
#ifdef _WIN32
            _fseeki64(f, static_cast<long long>(s.off), SEEK_SET);
#else
            fseeko(f, static_cast<off_t>(s.off), SEEK_SET);
#endif
            const size_t nread = std::fread(out.data() + s.in_off, 1, static_cast<size_t>(s.len), f);
            std::fclose(f);
            TEST_ASSERT(nread == static_cast<size_t>(s.len), "short read verifying expert slice");
        }
        return true;
    };

    auto verify_model = [&](const std::string& label, const std::vector<std::string>& paths) -> bool {
        model_t m = parse_model(paths);
        moe_model_topology_t topo = build_topology(m, paths[0]);
        TEST_ASSERT(topo.n_phys_layer == kNPhys, label + ": n_phys_layer mismatch");
        TEST_ASSERT(topo.n_layer == 2u * kNPhys, label + ": n_layer should be 2*n_phys_layer");
        TEST_ASSERT(topo.has_attn_v, label + ": has_attn_v should be true");
        TEST_ASSERT(topo.n_expert == kNFfnExp, label + ": stride n_expert should be max(8,4)=8");
        TEST_ASSERT(topo.sched_layer_for_tensor("blk.1.ffn_gate_exps.weight") == 1, label + ": FFN sched_layer");
        TEST_ASSERT(topo.sched_layer_for_tensor("blk.1.attn_v_exps.weight") == 3, label + ": attn_v virtual sched_layer");
        TEST_ASSERT(topo.n_expert_for_layer(1) == kNFfnExp, label + ": FFN layer n_expert == 8");
        TEST_ASSERT(topo.n_expert_for_layer(3) == kNValExp, label + ": attn_v layer n_expert == 4");
        TEST_ASSERT(topo.groups.size() == 2, label + ": expected 2 expert groups (ffn + attn_v)");

        bool saw_ffn = false, saw_av = false;
        for (const auto& g : topo.groups) {
            if (g.is_attn_v) {
                saw_av = true;
                TEST_ASSERT(g.n_expert == kNValExp, label + ": attn_v group n_expert == 4");
                TEST_ASSERT(g.columns.size() == 1 && g.columns[0].tag == "attn_v", label + ": attn_v column tag");
                TEST_ASSERT(g.expert_size == static_cast<size_t>(kEmb * kValDim) * sizeof(float), label + ": attn_v expert_size");
                TEST_ASSERT(g.total_bytes == static_cast<uint64_t>(kNValExp) * g.expert_size, label + ": attn_v total_bytes");
            } else {
                saw_ffn = true;
                TEST_ASSERT(g.n_expert == kNFfnExp, label + ": ffn group n_expert == 8");
                TEST_ASSERT(g.columns.size() == 3, label + ": ffn group 3 columns");
                TEST_ASSERT(g.expert_size == static_cast<size_t>(3 * kEmb * kFfExp) * sizeof(float), label + ": ffn expert_size");
                TEST_ASSERT(g.total_bytes == static_cast<uint64_t>(kNFfnExp) * g.expert_size, label + ": ffn total_bytes");
            }
        }
        TEST_ASSERT(saw_ffn && saw_av, label + ": missing ffn or attn_v group");

        // Verify byte-exact slices for every FFN expert (0..7) and attn_v expert (0..3)
        for (const auto& et : m.expert) {
            const float* ref = nullptr;
            if (et.name == "blk.1.ffn_gate_exps.weight")      ref = buf_gate.data();
            else if (et.name == "blk.1.ffn_up_exps.weight")   ref = buf_up.data();
            else if (et.name == "blk.1.ffn_down_exps.weight") ref = buf_down.data();
            else if (et.name == "blk.1.attn_v_exps.weight")   ref = buf_attnv.data();
            TEST_ASSERT(ref != nullptr, label + ": unexpected expert tensor " + et.name);
            const uint32_t expected_ne = et.is_attn_v ? kNValExp : kNFfnExp;
            TEST_ASSERT(et.per_expert_srcs.size() == expected_ne, label + ": per_expert_srcs size mismatch");
            for (uint32_t e = 0; e < expected_ne; ++e) {
                std::vector<uint8_t> got;
                TEST_ASSERT(read_segs(m, et.per_expert_srcs[e], static_cast<size_t>(et.per_expert), got),
                            label + ": read_segs failed on " + et.name);
                const uint8_t* exp_ptr = reinterpret_cast<const uint8_t*>(ref) + static_cast<size_t>(e) * static_cast<size_t>(et.per_expert);
                TEST_ASSERT(std::memcmp(got.data(), exp_ptr, static_cast<size_t>(et.per_expert)) == 0,
                            label + ": byte mismatch on " + et.name + " expert " + std::to_string(e));
            }
        }
        return true;
    };

    TEST_ASSERT(verify_model("raw", { raw_path.string() }), "raw MoVA verify failed");

    model_t src_m = parse_model_path(raw_path.string());
    {
        convert_opts_t o; o.target = convert_opts_t::target_t::V2;
        convert_model(src_m, o, v2_path.string());
        TEST_ASSERT(verify_model("v2", { v2_path.string() }), "v2 MoVA verify failed");
    }
    {
        convert_opts_t o; o.target = convert_opts_t::target_t::V3;
        convert_model(src_m, o, v3_path.string());
        TEST_ASSERT(verify_model("v3", { v3_path.string() }), "v3 MoVA verify failed");
    }
    {
        convert_opts_t o; o.target = convert_opts_t::target_t::V3_CHUNK; o.chunks = 3;
        const fs::path v3chunk_base = v3chunk_dir / "mova_v3c";
        convert_model(src_m, o, v3chunk_base.string());
        fs::path c1;
        for (const auto& entry : fs::directory_iterator(v3chunk_dir)) {
            const std::string fn = entry.path().filename().string();
            if (fn.rfind("mova_v3c-", 0) == 0 && fn.find("-00001.gguf") != std::string::npos) {
                c1 = entry.path();
                break;
            }
            if (c1.empty() && entry.path().extension() == ".gguf") c1 = entry.path();
        }
        TEST_ASSERT(!c1.empty() && fs::exists(c1), "v3chunk first shard missing");
        TEST_ASSERT(verify_model("v3chunk", { c1.string() }), "v3chunk MoVA verify failed");
    }

    TEST_PASS("test_hetero_mova_roundtrip");
    return true;
}

int main() {
    std::cout << "===========================================" << std::endl;
    std::cout << "  Running StreamMoE Phase 3 Unit Tests     " << std::endl;
    std::cout << "===========================================" << std::endl;

    bool all_passed = true;
    all_passed &= test_dense_gguf_parsing();
    all_passed &= test_real_moe_gguf_parsing();
    all_passed &= test_hetero_mova_roundtrip();

    std::cout << "===========================================" << std::endl;
    if (all_passed) {
        std::cout << "  ALL PHASE 3 TESTS PASSED SUCCESSFULLY!    " << std::endl;
        std::cout << "===========================================" << std::endl;
        return 0;
    } else {
        std::cerr << "  SOME PHASE 3 TESTS FAILED!                " << std::endl;
        std::cout << "===========================================" << std::endl;
        return 1;
    }
}