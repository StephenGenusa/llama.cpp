#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "llama-model.h"
#include "llama-platos.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_failures = 0;

static void check_cond(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
    }
}

// Build a tiny deterministic 2-layer Llama GGUF model on disk for fast production-path tests (<20 ms load)
static std::string write_tiny_llama_gguf(const fs::path & path, uint32_t n_embd, uint32_t n_layer, uint32_t n_ff) {
    gguf_context * ctx = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", "llama");
    gguf_set_val_str(ctx, "general.name", "tiny-platos-test");
    gguf_set_val_u32(ctx, "llama.context_length", 128);
    gguf_set_val_u32(ctx, "llama.embedding_length", n_embd);
    gguf_set_val_u32(ctx, "llama.block_count", n_layer);
    gguf_set_val_u32(ctx, "llama.feed_forward_length", n_ff);
    gguf_set_val_u32(ctx, "llama.attention.head_count", 2);
    gguf_set_val_u32(ctx, "llama.attention.head_count_kv", 2);
    gguf_set_val_f32(ctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(ctx, "llama.rope.freq_base", 10000.0f);

    // Small vocab with real ASCII + UTF-8 punctuation + underscore + control token
    std::vector<const char *> toks = {
        "<unk>", "<s>", "</s>", " ", "The", " capital", " of", " Paris", " is", " France",
        " Albert", " Einstein", " city", "\xe2\x80\x9c", "\xe2\x80\x9d", "_", "paris", "foo", "bar", " and",
        " London", " UK", " Tokyo", " Japan", " in", " a", " the", ".", ",", "!",
        "?", ":", "alpha", "beta", "gamma", "delta", "one", "two", "three", "four",
        "five", "six", "seven", "eight", "nine", "ten", "red", "blue", "green", "gold",
        "north", "south", "east", "west", "cat", "dog", "sun", "moon", "star", "sky",
        "rock", "tree", "wind", "rain",
        " albert", " einstein", " New", " World", " new", " world",
    };
    const uint32_t n_vocab = (uint32_t) toks.size();
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> ttypes(n_vocab, LLAMA_TOKEN_TYPE_NORMAL);
    ttypes[0] = LLAMA_TOKEN_TYPE_UNKNOWN;
    ttypes[1] = LLAMA_TOKEN_TYPE_CONTROL;
    ttypes[2] = LLAMA_TOKEN_TYPE_CONTROL;

    gguf_set_val_str(ctx, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", toks.data(), n_vocab);
    gguf_set_arr_data(ctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), n_vocab);
    gguf_set_val_u32(ctx, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(ctx, "tokenizer.ggml.unknown_token_id", 0);

    ggml_init_params gp = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 128,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * gctx = ggml_init(gp);

    struct tbuf {
        ggml_tensor * t;
        std::vector<float> data;
    };
    std::vector<tbuf> bufs;
    auto add_1d = [&](const std::string & name, int64_t ne0, float val) {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        bufs.push_back({ t, std::vector<float>((size_t) ne0, val) });
    };
    auto add_2d = [&](const std::string & name, int64_t ne0, int64_t ne1, float scale, int seed) {
        ggml_tensor * t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        std::vector<float> d((size_t) (ne0 * ne1));
        for (size_t i = 0; i < d.size(); ++i) {
            d[i] = scale * (float) (((int) ((i * 31 + seed * 17) % 19) - 9)) * 0.1f;
        }
        bufs.push_back({ t, std::move(d) });
    };

    add_2d("token_embd.weight", n_embd, n_vocab, 0.2f, 1);
    add_1d("output_norm.weight", n_embd, 1.0f);
    add_2d("output.weight", n_embd, n_vocab, 0.2f, 2);

    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_1d(p + "attn_norm.weight", n_embd, 1.0f);
        add_2d(p + "attn_q.weight", n_embd, n_embd, 0.1f, 10 + (int) il);
        add_2d(p + "attn_k.weight", n_embd, n_embd, 0.1f, 20 + (int) il);
        add_2d(p + "attn_v.weight", n_embd, n_embd, 0.1f, 30 + (int) il);
        add_2d(p + "attn_output.weight", n_embd, n_embd, 0.1f, 40 + (int) il);
        add_1d(p + "ffn_norm.weight", n_embd, 1.0f);
        add_2d(p + "ffn_gate.weight", n_embd, n_ff, 0.1f, 50 + (int) il);
        add_2d(p + "ffn_up.weight", n_embd, n_ff, 0.1f, 60 + (int) il);
        add_2d(p + "ffn_down.weight", n_ff, n_embd, 0.1f, 70 + (int) il);
    }

    for (auto & b : bufs) {
        b.t->data = b.data.data();
        gguf_add_tensor(ctx, b.t);
    }

    gguf_write_to_file(ctx, path.string().c_str(), false);
    ggml_free(gctx);
    gguf_free(ctx);
    return path.string();
}

// Helper to write synthetic .platos.gguf files for unit + security testing
struct synthetic_bank_opts {
    std::string gtype = "platos_bank";
    uint32_t version = 1;
    uint32_t layer = 1;
    uint32_t d = 64;
    uint32_t int4_gs = 64;
    std::string storage = "fp32";
    std::string locus = "bundle";
    std::string span = "last";
    float alpha = 1.0f;
    float threshold = std::numeric_limits<float>::quiet_NaN();
    std::vector<std::string> subjects = { "Paris", "Albert Einstein" };
    std::vector<std::string> alias_keys;
    std::vector<uint32_t> alias_targets;
    bool alias_targets_as_i32 = false;
    bool transpose_vectors = false;
    bool has_gate = false;
    float gate_bias = 0.0f;
    std::vector<float> gate_w_last;
    std::vector<float> gate_w_subj;
    std::vector<float> raw_deltas; // [n_subjects * d]
    std::string alpha_schedule;    // empty = omit key (legacy v1)
    float alpha_gamma = std::numeric_limits<float>::quiet_NaN();
    int tiered_case = -1;          // -1 = omit key, 0 = false, 1 = true
    std::vector<uint8_t> subject_flags;
    std::vector<uint8_t> alias_flags;
};

static std::string write_synthetic_bank(const fs::path & path, const synthetic_bank_opts & o) {
    gguf_context * ctx = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", "platos_bank");
    gguf_set_val_str(ctx, "general.type", o.gtype.c_str());
    gguf_set_val_u32(ctx, "platos.version", o.version);
    gguf_set_val_u32(ctx, "platos.recipient_layer", o.layer);
    gguf_set_val_u32(ctx, "platos.hidden_size", o.d);
    gguf_set_val_u32(ctx, "platos.int4_group_size", o.int4_gs);
    gguf_set_val_str(ctx, "platos.write_locus", o.locus.c_str());
    gguf_set_val_str(ctx, "platos.patch_span", o.span.c_str());
    gguf_set_val_str(ctx, "platos.storage", o.storage.c_str());
    gguf_set_val_f32(ctx, "platos.alpha", o.alpha);
    gguf_set_val_f32(ctx, "platos.confidence_threshold", o.threshold);
    gguf_set_val_bool(ctx, "platos.has_gate", o.has_gate);
    if (!o.alpha_schedule.empty()) {
        gguf_set_val_str(ctx, "platos.alpha_schedule", o.alpha_schedule.c_str());
    }
    if (!std::isnan(o.alpha_gamma)) {
        gguf_set_val_f32(ctx, "platos.alpha_gamma", o.alpha_gamma);
    }
    if (o.tiered_case >= 0) {
        gguf_set_val_bool(ctx, "platos.tiered_case", o.tiered_case != 0);
    }
    if (!o.subject_flags.empty()) {
        gguf_set_arr_data(ctx, "platos.subject_flags", GGUF_TYPE_UINT8, o.subject_flags.data(), o.subject_flags.size());
    }
    if (!o.alias_flags.empty()) {
        gguf_set_arr_data(ctx, "platos.alias_flags", GGUF_TYPE_UINT8, o.alias_flags.data(), o.alias_flags.size());
    }

    std::vector<const char *> subj_ptrs;
    for (const auto & s : o.subjects) {
        subj_ptrs.push_back(s.c_str());
    }
    gguf_set_arr_str(ctx, "platos.subjects", subj_ptrs.data(), subj_ptrs.size());

    if (!o.alias_keys.empty()) {
        std::vector<const char *> ak_ptrs;
        for (const auto & s : o.alias_keys) {
            ak_ptrs.push_back(s.c_str());
        }
        gguf_set_arr_str(ctx, "platos.alias_keys", ak_ptrs.data(), ak_ptrs.size());
        if (o.alias_targets_as_i32) {
            std::vector<int32_t> i32_t(o.alias_targets.begin(), o.alias_targets.end());
            gguf_set_arr_data(ctx, "platos.alias_targets", GGUF_TYPE_INT32, i32_t.data(), i32_t.size());
        } else {
            gguf_set_arr_data(ctx, "platos.alias_targets", GGUF_TYPE_UINT32, o.alias_targets.data(), o.alias_targets.size());
        }
    }

    ggml_init_params gp = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * gctx = ggml_init(gp);

    const uint32_t n = (uint32_t) o.subjects.size();
    std::vector<float> deltas = o.raw_deltas;
    if (deltas.empty()) {
        deltas.assign((size_t) n * o.d, 0.25f);
    }

    std::vector<int8_t> vec_i8;
    std::vector<ggml_fp16_t> vec_f16;
    std::vector<float> scl_f32;
    std::vector<ggml_fp16_t> scl_f16;

    ggml_tensor * t_vec = nullptr;
    ggml_tensor * t_scl = nullptr;

    if (o.storage == "fp32") {
        t_vec = o.transpose_vectors
            ? ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n, o.d)
            : ggml_new_tensor_2d(gctx, GGML_TYPE_F32, o.d, n);
        t_vec->data = deltas.data();
    } else if (o.storage == "fp16") {
        vec_f16.resize(deltas.size());
        for (size_t i = 0; i < deltas.size(); ++i) {
            vec_f16[i] = ggml_fp32_to_fp16(deltas[i]);
        }
        t_vec = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, o.d, n);
        t_vec->data = vec_f16.data();
    } else if (o.storage == "int8") {
        vec_i8.resize((size_t) n * o.d);
        scl_f32.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            float mx = 0.0f;
            for (uint32_t j = 0; j < o.d; ++j) {
                mx = std::max(mx, std::fabs(deltas[(size_t) i * o.d + j]));
            }
            scl_f32[i] = mx > 0.0f ? (mx / 127.0f) : 1.0f;
            for (uint32_t j = 0; j < o.d; ++j) {
                int q = (int) std::llround(deltas[(size_t) i * o.d + j] / scl_f32[i]);
                vec_i8[(size_t) i * o.d + j] = (int8_t) std::max(-127, std::min(127, q));
            }
        }
        t_vec = ggml_new_tensor_2d(gctx, GGML_TYPE_I8, o.d, n);
        t_vec->data = vec_i8.data();
        t_scl = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, n);
        t_scl->data = scl_f32.data();
    } else if (o.storage == "int4") {
        const uint32_t gs = (o.int4_gs >= 2 && o.int4_gs <= 131072u) ? o.int4_gs : 64u;
        const uint32_t ng = (o.d + gs - 1) / gs;
        const uint32_t pcols = (ng * gs) / 2;
        vec_i8.assign((size_t) n * pcols, 0);
        scl_f16.assign((size_t) n * ng, ggml_fp32_to_fp16(1.0f));
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t g = 0; g < ng; ++g) {
                const uint32_t bcol = g * gs;
                const uint32_t ecol = std::min(o.d, bcol + gs);
                float mx = 0.0f;
                for (uint32_t c = bcol; c < ecol; ++c) {
                    mx = std::max(mx, std::fabs(deltas[(size_t) i * o.d + c]));
                }
                const float sf = mx > 0.0f ? (mx / 7.0f) : 1.0f;
                scl_f16[(size_t) i * ng + g] = ggml_fp32_to_fp16(sf);
                const float s_q = ggml_fp16_to_fp32(scl_f16[(size_t) i * ng + g]);
                for (uint32_t c = bcol; c < ecol; c += 2) {
                    int q0 = (int) std::llround(deltas[(size_t) i * o.d + c] / s_q);
                    q0 = std::max(-7, std::min(7, q0));
                    int q1 = 0;
                    if (c + 1 < ecol) {
                        q1 = (int) std::llround(deltas[(size_t) i * o.d + c + 1] / s_q);
                        q1 = std::max(-7, std::min(7, q1));
                    }
                    const uint8_t pk = (uint8_t) ((((q1 + 8) & 0xF) << 4) | ((q0 + 8) & 0xF));
                    vec_i8[(size_t) i * pcols + c / 2] = (int8_t) pk;
                }
            }
        }
        t_vec = ggml_new_tensor_2d(gctx, GGML_TYPE_I8, pcols, n);
        t_vec->data = vec_i8.data();
        t_scl = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, ng, n);
        t_scl->data = scl_f16.data();
    }
    ggml_set_name(t_vec, "platos.vectors");
    gguf_add_tensor(ctx, t_vec);
    if (t_scl) {
        ggml_set_name(t_scl, "platos.scales");
        gguf_add_tensor(ctx, t_scl);
    }

    std::vector<float> wl = o.gate_w_last;
    std::vector<float> ws = o.gate_w_subj;
    if (o.has_gate) {
        gguf_set_val_f32(ctx, "platos.gate.bias", o.gate_bias);
        if (wl.empty()) wl.assign(o.d, 0.0f);
        if (ws.empty()) ws.assign(o.d, 0.0f);
        ggml_tensor * twl = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, o.d);
        ggml_tensor * tws = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, o.d);
        ggml_set_name(twl, "platos.gate.w_last");
        ggml_set_name(tws, "platos.gate.w_subj");
        twl->data = wl.data();
        tws->data = ws.data();
        gguf_add_tensor(ctx, twl);
        gguf_add_tensor(ctx, tws);
    }

    gguf_write_to_file(ctx, path.string().c_str(), false);
    ggml_free(gctx);
    gguf_free(ctx);
    return path.string();
}

// 1. Test convert_platos_bank_to_gguf.py alias serialization + all 4 storage formats + decode_row
static void test_converter_and_decode_formats(const fs::path & tmp, const llama_model * model64, const llama_model * model70) {
    std::printf("[Test 1] Converter aliases + 4 storage formats (incl. non-64-aligned int4)\n");

    // 1a. Verify convert_platos_bank_to_gguf.py produces a GGUF with aliases that C++ loads cleanly (Blocking #1)
    const fs::path conv_py = fs::path(__FILE__).parent_path().parent_path() / "convert_platos_bank_to_gguf.py";
    const fs::path npz_p   = tmp / "conv_alias_test.npz";
    const fs::path gguf_p  = tmp / "conv_alias_test.platos.gguf";
    const std::string py_cmd =
        "python3 -c 'import json, numpy as np; "
        "np.savez(\"" + npz_p.string() + "\", "
        "subject_bank_kind=np.array(\"subject_delta_bank\"), storage=np.array(\"int8\"), "
        "subjects=np.array(json.dumps([\"Paris\", \"Albert Einstein\"])), "
        "recipient_layer=np.array(1, dtype=np.int64), hidden_size=np.array(64, dtype=np.int64), "
        "alpha=np.array(0.75, dtype=np.float64), confidence_threshold=np.array(float(\"nan\"), dtype=np.float64), "
        "donor_model=np.array(\"d\"), recipient_model=np.array(\"r\"), donor_layer=np.array(1, dtype=np.int64), "
        "metadata=np.array(json.dumps({\"aliases\": {\"City of Light\": \"Paris\", \"Einstein\": \"Albert Einstein\"}})), "
        "vectors=np.full((2, 64), 10, dtype=np.int8), scales=np.array([0.1, 0.2], dtype=np.float32))' "
        "&& python3 \"" + conv_py.string() + "\" \"" + npz_p.string() + "\" -o \"" + gguf_p.string() + "\"";
    const int rc = std::system(py_cmd.c_str());
    check_cond(rc == 0, "convert_platos_bank_to_gguf.py exited 0");
    if (rc == 0) {
        llama_adapter_platos * b = llama_adapter_platos_init(model64, gguf_p.string().c_str());
        check_cond(b != nullptr, "Blocking #1: C++ loads .platos.gguf with aliases converted by Python");
        if (b) {
            std::vector<float> row(64, 0.0f);
            b->decode_row(0, 0.5f, row.data());
            check_cond(std::fabs(row[0] - 0.5f) < 1e-5f, "int8 decode_row matches 10 * 0.1 * 0.5 = 0.5");
            llama_adapter_platos_free(b);
        }
    }

    // 1b. Test fp32, fp16, int8 on d=64 and int4 on non-64-aligned d=70
    for (const std::string & st : { std::string("fp32"), std::string("fp16"), std::string("int8"), std::string("int4") }) {
        synthetic_bank_opts o;
        o.storage = st;
        o.d = (st == "int4") ? 70u : 64u;
        o.raw_deltas.resize((size_t) 2 * o.d);
        for (uint32_t i = 0; i < 2 * o.d; ++i) {
            o.raw_deltas[i] = 0.1f * (float) ((int) (i % 13) - 6);
        }
        const std::string p = write_synthetic_bank(tmp / ("fmt_" + st + ".platos.gguf"), o);
        const llama_model * m = (st == "int4") ? model70 : model64;
        llama_adapter_platos * b = llama_adapter_platos_init(m, p.c_str());
        check_cond(b != nullptr, ("load format " + st).c_str());
        if (b) {
            std::vector<float> got(o.d, 0.0f);
            b->decode_row(1, 0.5f, got.data());
            float max_err = 0.0f;
            for (uint32_t j = 0; j < o.d; ++j) {
                max_err = std::max(max_err, std::fabs(got[j] - 0.5f * o.raw_deltas[o.d + j]));
            }
            const float tol = (st == "int4") ? 0.06f : ((st == "int8") ? 0.01f : 1e-3f);
            check_cond(max_err < tol, ("decode_row parity for " + st).c_str());
            llama_adapter_platos_free(b);
        }
    }
}

// 2. Test malformed GGUF security & attach validation (Blocking #6 + Hardening #4)
static void test_malformed_gguf_security(const fs::path & tmp, const llama_model * model64, const llama_model * model70) {
    std::printf("[Test 2] Malformed GGUF security + cross-model attach validation\n");

    // 2a. Transposed tensor [n_subjects, d] with identical byte size (Blocking #6a)
    {
        synthetic_bank_opts o;
        o.transpose_vectors = true;
        const std::string p = write_synthetic_bank(tmp / "bad_transpose.platos.gguf", o);
        llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
        check_cond(b == nullptr, "Blocking #6a: transposed [n_subjects, d] tensor must be rejected");
        llama_adapter_platos_free(b);
    }

    // 2b. int4_group_size uint32 overflow (Blocking #6b)
    {
        synthetic_bank_opts o;
        o.storage = "int4";
        o.int4_gs = 0xFFFFFFFEu;
        const std::string p = write_synthetic_bank(tmp / "bad_int4_gs.platos.gguf", o);
        llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
        check_cond(b == nullptr, "Blocking #6b: overflowing int4_group_size must be rejected");
        llama_adapter_platos_free(b);
    }

    // 2c. NaN / Inf default_alpha and gate_bias (Blocking #6c)
    {
        synthetic_bank_opts o;
        o.alpha = std::numeric_limits<float>::infinity();
        const std::string p = write_synthetic_bank(tmp / "bad_inf_alpha.platos.gguf", o);
        llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
        check_cond(b == nullptr, "Blocking #6c: Inf default_alpha must be rejected");
        llama_adapter_platos_free(b);
    }
    {
        synthetic_bank_opts o;
        o.has_gate = true;
        o.gate_bias = std::numeric_limits<float>::quiet_NaN();
        const std::string p = write_synthetic_bank(tmp / "bad_nan_bias.platos.gguf", o);
        llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
        check_cond(b == nullptr, "Blocking #6c: NaN gate_bias must be rejected");
        llama_adapter_platos_free(b);
    }

    // 2d. Unsupported platos.version and unsupported ffn_out on Llama (Hardening #4)
    {
        synthetic_bank_opts o;
        o.version = 99;
        const std::string p = write_synthetic_bank(tmp / "bad_version.platos.gguf", o);
        llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
        check_cond(b == nullptr, "Hardening #4: platos.version=99 must be rejected");
        llama_adapter_platos_free(b);
    }
    {
        synthetic_bank_opts o;
        o.locus = "ffn_out";
        const std::string p = write_synthetic_bank(tmp / "bad_ffn_out_llama.platos.gguf", o);
        llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
        check_cond(b == nullptr, "Hardening #4: ffn_out on non-qwen4exp model must be rejected");
        llama_adapter_platos_free(b);
    }

    // 2f. Negative default_threshold with NaN override must normalize to ungated (not block all patches)
    {
        synthetic_bank_opts o;
        o.has_gate = true;
        o.gate_bias = 0.9f; // high p1 -> would block if threshold were finite negative
        o.threshold = -1.0f;
        const std::string p = write_synthetic_bank(tmp / "neg_default_thresh.platos.gguf", o);
        llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
        check_cond(b != nullptr, "negative default_threshold loads cleanly");
        if (b) {
            check_cond(std::isnan(b->default_threshold), "Blocking #6c: negative default_threshold must normalize to NaN (ungated)");
            llama_adapter_platos_free(b);
        }
    }

    // 2e. Cross-model attach & Inf alpha_override in llama_set_adapter_platos
    {
        synthetic_bank_opts o;
        o.d = 70;
        const std::string p = write_synthetic_bank(tmp / "good_d70.platos.gguf", o);
        llama_adapter_platos * b70 = llama_adapter_platos_init(model70, p.c_str());
        check_cond(b70 != nullptr, "valid d=70 bank loads on model70");

        auto cparams = llama_context_default_params();
        cparams.n_ctx = 64;
        llama_context * ctx64 = llama_init_from_model(const_cast<llama_model *>(model64), cparams);
        check_cond(ctx64 != nullptr, "ctx64 init");
        if (b70 && ctx64) {
            check_cond(llama_set_adapter_platos(ctx64, b70, 1.0f, -1.0f) != 0,
                    "Hardening #4: cross-model bank attach (d=70 on d=64 ctx) must fail");
        }
        if (ctx64) {
            synthetic_bank_opts o64;
            const std::string p64 = write_synthetic_bank(tmp / "good_d64.platos.gguf", o64);
            llama_adapter_platos * b64 = llama_adapter_platos_init(model64, p64.c_str());
            if (b64) {
                check_cond(llama_set_adapter_platos(ctx64, b64, std::numeric_limits<float>::infinity(), -1.0f) != 0,
                        "Blocking #6c: Inf alpha_override must fail");
                llama_adapter_platos_free(b64);
            }
            llama_free(ctx64);
        }
        llama_adapter_platos_free(b70);
    }
}

// 3. Test production match_ubatch (Blocking #4, #5 + Hardening #2, #3)
static void test_match_ubatch(const fs::path & tmp, const llama_model * model64) {
    std::printf("[Test 3] Production match_ubatch (multi-seq, decode, tail eviction, UTF-8/underscore/control)\n");
    synthetic_bank_opts o;
    o.subjects = { "Paris", "Albert Einstein", "foo" };
    o.alias_keys = { "City of Light" };
    o.alias_targets = { 0 };
    const std::string p = write_synthetic_bank(tmp / "match_test.platos.gguf", o);
    llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
    check_cond(b != nullptr, "load match_test bank");
    if (!b) return;

    const auto & vocab = model64->vocab;
    // Helper token IDs from our tiny vocab:
    // 2="</s>"(CTRL), 4="The", 7=" Paris", 8=" is", 10=" Albert", 11=" Einstein",
    // 13="“", 14="”", 15="_", 16="paris", 17="foo", 18="bar", 19=" and"

    // 3a. Multi-seq ubatch: seq 0 and seq 1 BOTH mention "Paris" -> must get TWO distinct slots (Blocking #4)
    {
        std::vector<llama_token> toks = { 4, 7, 8,  4, 7, 9 };
        std::vector<llama_pos>   pos  = { 0, 1, 2,  0, 1, 2 };
        std::vector<int32_t>     nsid(6, 1);
        llama_seq_id s0 = 0, s1 = 1;
        std::vector<llama_seq_id *> sids = { &s0, &s0, &s0, &s1, &s1, &s1 };
        llama_ubatch ub = {};
        ub.n_tokens = 6;
        ub.token    = toks.data();
        ub.pos      = pos.data();
        ub.n_seq_id = nsid.data();
        ub.seq_id   = sids.data();

        llama_platos_seq_state st;
        llama_platos_match_result mr;
        b->match_ubatch(vocab, ub, 1.0f, &st, mr);
        check_cond(mr.n_patches == 2, "Blocking #4: same subject in 2 seqs must allocate 2 separate slots");
        check_cond(mr.token_ids[1] > 0 && mr.token_ids[4] > 0 && mr.token_ids[1] != mr.token_ids[4],
                "Blocking #4: seq 0 and seq 1 must not share a gate slot");
        if (mr.n_patches == 2) {
            const int32_t sl0 = mr.token_ids[1];
            const int32_t sl1 = mr.token_ids[4];
            check_cond(mr.gate_subj_pos[sl0] == 1 && mr.gate_last_pos[sl0] == 2, "seq 0 gate positions exact");
            check_cond(mr.gate_subj_pos[sl1] == 4 && mr.gate_last_pos[sl1] == 5, "seq 1 gate positions exact");
        }
    }

    // 3b. Repeated mention in one sequence: gate_subj_pos must track LAST mention (Blocking #4b)
    {
        std::vector<llama_token> toks = { 7, 19, 7, 8 }; // " Paris and Paris is"
        std::vector<llama_pos>   pos  = { 0, 1, 2, 3 };
        std::vector<int32_t>     nsid(4, 1);
        llama_seq_id s0 = 0;
        std::vector<llama_seq_id *> sids(4, &s0);
        llama_ubatch ub = {};
        ub.n_tokens = 4; ub.token = toks.data(); ub.pos = pos.data(); ub.n_seq_id = nsid.data(); ub.seq_id = sids.data();
        llama_platos_seq_state st;
        llama_platos_match_result mr;
        b->match_ubatch(vocab, ub, 1.0f, &st, mr);
        check_cond(mr.n_patches == 1 && mr.gate_subj_pos[1] == 2,
                "Blocking #4b: repeated mention must set gate_subj_pos to last mention");
    }

    // 3c. Concurrent 2-seq 1-token decode batch (n_tokens=2, 1 per seq) -> MUST NOT inject (Blocking #5)
    {
        std::vector<llama_token> toks = { 7, 7 }; // " Paris" generated on seq 0 and seq 1
        std::vector<llama_pos>   pos  = { 5, 8 };
        std::vector<int32_t>     nsid = { 1, 1 };
        llama_seq_id s0 = 0, s1 = 1;
        std::vector<llama_seq_id *> sids = { &s0, &s1 };
        llama_ubatch ub = {};
        ub.n_tokens = 2; ub.token = toks.data(); ub.pos = pos.data(); ub.n_seq_id = nsid.data(); ub.seq_id = sids.data();
        llama_platos_seq_state st;
        llama_platos_match_result mr;
        b->match_ubatch(vocab, ub, 1.0f, &st, mr);
        check_cond(mr.n_patches == 0, "Blocking #5: concurrent 1-token multi-seq decode must not inject");
    }

    // 3d. Chunked prefill continuity vs non-contiguous pos tail eviction (Hardening #2)
    {
        llama_platos_seq_state st;
        llama_platos_match_result mr;
        llama_seq_id s0 = 0;

        // Chunk 1: pos 0..1 = "The Albert" -> tail ends with "Albert", next_pos = 2
        std::vector<llama_token> t1 = { 4, 10 };
        std::vector<llama_pos>   p1 = { 0, 1 };
        std::vector<int32_t>     n1 = { 1, 1 };
        std::vector<llama_seq_id *> s1 = { &s0, &s0 };
        llama_ubatch ub1 = {};
        ub1.n_tokens = 2; ub1.token = t1.data(); ub1.pos = p1.data(); ub1.n_seq_id = n1.data(); ub1.seq_id = s1.data();
        b->match_ubatch(vocab, ub1, 1.0f, &st, mr);
        check_cond(mr.n_patches == 0, "chunk 1 ('The Albert') has no complete match yet");

        // Non-contiguous pos jump (prefix cache evicted suffix: pos=5 instead of 2) with " Einstein is"
        std::vector<llama_token> t2 = { 11, 8 };
        std::vector<llama_pos>   p2 = { 5, 6 };
        llama_ubatch ub2 = {};
        ub2.n_tokens = 2; ub2.token = t2.data(); ub2.pos = p2.data(); ub2.n_seq_id = n1.data(); ub2.seq_id = s1.data();
        b->match_ubatch(vocab, ub2, 1.0f, &st, mr);
        check_cond(mr.n_patches == 0, "Hardening #2: non-contiguous pos must clear stale seq tail");

        // Contiguous chunked prefill: pos 0..1 = "The Albert", then pos 2..3 = " Einstein is" -> MUST match!
        b->match_ubatch(vocab, ub1, 1.0f, &st, mr);
        std::vector<llama_pos> p2_cont = { 2, 3 };
        ub2.pos = p2_cont.data();
        b->match_ubatch(vocab, ub2, 1.0f, &st, mr);
        check_cond(mr.n_patches == 1 && mr.token_ids[0] == 1, "contiguous chunked prefill matches split entity");
    }

    // 3e. UTF-8 smart quotes, underscore word boundary, and control-token separator (Hardening #3)
    {
        // “Paris” -> tokens {13="“", 16="paris", 14="”"} MUST match "Paris"
        std::vector<llama_token> tq = { 13, 16, 14 };
        std::vector<llama_pos>   pq = { 0, 1, 2 };
        std::vector<int32_t>     nq(3, 1);
        llama_seq_id s0 = 0;
        std::vector<llama_seq_id *> sq(3, &s0);
        llama_ubatch ubq = {};
        ubq.n_tokens = 3; ubq.token = tq.data(); ubq.pos = pq.data(); ubq.n_seq_id = nq.data(); ubq.seq_id = sq.data();
        llama_platos_seq_state st;
        llama_platos_match_result mr;
        b->match_ubatch(vocab, ubq, 1.0f, &st, mr);
        check_cond(mr.n_patches == 1 && mr.token_ids[1] == 1, "Hardening #3a: UTF-8 smart quotes must not break word boundary");

        // foo_bar -> tokens {17="foo", 15="_", 18="bar"} MUST NOT match "foo"
        std::vector<llama_token> tu = { 17, 15, 18 };
        ubq.token = tu.data();
        st.clear();
        b->match_ubatch(vocab, ubq, 1.0f, &st, mr);
        check_cond(mr.n_patches == 0, "Hardening #3b: underscore must act as word char (no match in foo_bar)");

        // foo</s>bar -> tokens {17="foo", 2="</s>"(CTRL), 18="bar"} MUST match "foo" (not fuse into "foobar")
        std::vector<llama_token> tc = { 17, 2, 18 };
        ubq.token = tc.data();
        st.clear();
        b->match_ubatch(vocab, ubq, 1.0f, &st, mr);
        check_cond(mr.n_patches == 1 && mr.token_ids[0] == 1, "Hardening #3c: skipped control token must insert word break");
    }

    // 3f. Hybrid/recurrent split_equal 1-token prefill mixed with concurrent 1-token decode on another seq
    {
        llama_platos_seq_state st;
        llama_platos_match_result mr;
        llama_seq_id s0 = 0, s1 = 1;

        // First put seq 1 into decode state via a 2-token prompt ending with output=1
        std::vector<llama_token> p1_toks = { 4, 8 };
        std::vector<llama_pos>   p1_pos  = { 0, 1 };
        std::vector<int32_t>     p1_nsid = { 1, 1 };
        std::vector<llama_seq_id *> p1_sids = { &s1, &s1 };
        std::vector<int8_t>      p1_out  = { 0, 1 };
        llama_ubatch ub_p1 = {};
        ub_p1.n_tokens = 2; ub_p1.token = p1_toks.data(); ub_p1.pos = p1_pos.data();
        ub_p1.n_seq_id = p1_nsid.data(); ub_p1.seq_id = p1_sids.data(); ub_p1.output = p1_out.data();
        b->match_ubatch(vocab, ub_p1, 1.0f, &st, mr);

        // Now stream seq 0 ("The" " Albert" " Einstein" " is") 1 token/ubatch (output=0,0,0,1)
        // paired with seq 1 decoding " Paris" (output=1) in every ubatch
        std::vector<llama_token> s0_stream = { 4, 10, 11, 8 };
        std::vector<int8_t>      s0_outs   = { 0,  0,  0, 1 };
        int s0_matches = 0;
        int s1_false_injects = 0;
        for (size_t step = 0; step < s0_stream.size(); ++step) {
            std::vector<llama_token> toks = { s0_stream[step], 7 };
            std::vector<llama_pos>   pos  = { (llama_pos) step, (llama_pos) (2 + step) };
            std::vector<int32_t>     nsid = { 1, 1 };
            std::vector<llama_seq_id *> sids = { &s0, &s1 };
            std::vector<int8_t>      outs = { s0_outs[step], 1 };
            llama_ubatch ub = {};
            ub.n_tokens = 2; ub.token = toks.data(); ub.pos = pos.data();
            ub.n_seq_id = nsid.data(); ub.seq_id = sids.data(); ub.output = outs.data();
            b->match_ubatch(vocab, ub, 1.0f, &st, mr);
            if (step == 2 && mr.token_ids[0] > 0) {
                ++s0_matches;
            }
            if (mr.token_ids[1] > 0) {
                ++s1_false_injects;
            }
        }
        check_cond(s0_matches == 1, "split_equal 1-token prefill must match multi-token subject across slices");
        check_cond(s1_false_injects == 0, "concurrent 1-token decode paired with 1-token prefill must not inject");

        // Next step: seq 0 enters decode (" Paris" at pos=4, output=1) -> must NOT inject
        std::vector<llama_token> d_tok = { 7 };
        std::vector<llama_pos>   d_pos = { 4 };
        std::vector<int32_t>     d_ns  = { 1 };
        std::vector<llama_seq_id *> d_sid = { &s0 };
        std::vector<int8_t>      d_out = { 1 };
        llama_ubatch ub_dec = {};
        ub_dec.n_tokens = 1; ub_dec.token = d_tok.data(); ub_dec.pos = d_pos.data();
        ub_dec.n_seq_id = d_ns.data(); ub_dec.seq_id = d_sid.data(); ub_dec.output = d_out.data();
        b->match_ubatch(vocab, ub_dec, 1.0f, &st, mr);
        check_cond(mr.n_patches == 0, "seq 0 must stop injecting once autoregressive decode starts");
    }

    llama_adapter_platos_free(b);
}

// 4. Real llama_decode reused-graph 1-pass gate test (Blocking #2)
static void test_reused_graph_1pass_gate(const fs::path & tmp, const llama_model * model64) {
    std::printf("[Test 4] Real llama_decode reused-graph 1-pass InHookUncertaintyGate (Blocking #2)\n");

    auto run_twice = [&](float gate_bias, float threshold, std::vector<float> & out1, std::vector<float> & out2) {
        synthetic_bank_opts o;
        o.layer = 1;
        o.d = 64;
        o.storage = "fp32";
        o.alpha = 1.0f;
        o.threshold = threshold;
        o.has_gate = true;
        o.gate_bias = gate_bias;
        o.gate_w_last.assign(64, 0.05f);
        o.gate_w_subj.assign(64, 0.05f);
        o.raw_deltas.assign(2 * 64, 1.5f);
        const std::string p = write_synthetic_bank(tmp / (gate_bias < 0.5f ? "gate_fire.platos.gguf" : "gate_block.platos.gguf"), o);
        llama_adapter_platos * bank = llama_adapter_platos_init(model64, p.c_str());
        check_cond(bank != nullptr, "load 1-pass gated bank");
        if (!bank) return;

        auto cparams = llama_context_default_params();
        cparams.n_ctx = 64;
        cparams.n_batch = 16;
        cparams.n_ubatch = 16;
        llama_context * ctx = llama_init_from_model(const_cast<llama_model *>(model64), cparams);
        check_cond(ctx != nullptr, "create ctx for reused-graph gate test");
        if (!ctx) { llama_adapter_platos_free(bank); return; }

        check_cond(llama_set_adapter_platos(ctx, bank, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()) == 0,
                "attach gated bank");

        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model64));
        std::vector<llama_token> toks = { 1, 4, 7, 8 }; // "<s>The Paris is"

        auto eval_once = [&](std::vector<float> & logits_out) {
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_batch batch = llama_batch_get_one(toks.data(), (int32_t) toks.size());
            check_cond(llama_decode(ctx, batch) == 0, "llama_decode gated call");
            const float * lg = llama_get_logits_ith(ctx, (int32_t) toks.size() - 1);
            logits_out.assign(lg, lg + n_vocab);
        };

        eval_once(out1);
        eval_once(out2); // Second identical-shape call triggers graph reuse!

        llama_free(ctx);
        llama_adapter_platos_free(bank);
    };

    // Baseline unbanked logits
    std::vector<float> base_lg;
    {
        auto cparams = llama_context_default_params();
        cparams.n_ctx = 64; cparams.n_batch = 16; cparams.n_ubatch = 16;
        llama_context * ctx = llama_init_from_model(const_cast<llama_model *>(model64), cparams);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model64));
        std::vector<llama_token> toks = { 1, 4, 7, 8 };
        llama_batch batch = llama_batch_get_one(toks.data(), (int32_t) toks.size());
        check_cond(llama_decode(ctx, batch) == 0, "llama_decode baseline");
        const float * lg = llama_get_logits_ith(ctx, (int32_t) toks.size() - 1);
        base_lg.assign(lg, lg + n_vocab);
        llama_free(ctx);
    }

    // Gate fires (bias=0.2 < thresh=0.5): call 1 == call 2, and differs from baseline!
    std::vector<float> fire1, fire2;
    run_twice(0.2f, 0.5f, fire1, fire2);
    float diff_f12 = 0.0f, diff_f1b = 0.0f;
    for (size_t i = 0; i < base_lg.size(); ++i) {
        diff_f12 = std::max(diff_f12, std::fabs(fire1[i] - fire2[i]));
        diff_f1b = std::max(diff_f1b, std::fabs(fire1[i] - base_lg[i]));
    }
    check_cond(diff_f1b > 1e-3f, "gated fire call 1 changes logits vs baseline");
    check_cond(diff_f12 < 1e-5f, "Blocking #2: reused-graph gated fire call 2 must match call 1");

    // Gate blocks (bias=0.8 >= thresh=0.5): call 1 == call 2 == baseline!
    std::vector<float> blk1, blk2;
    run_twice(0.8f, 0.5f, blk1, blk2);
    float diff_b1 = 0.0f, diff_b2 = 0.0f;
    for (size_t i = 0; i < base_lg.size(); ++i) {
        diff_b1 = std::max(diff_b1, std::fabs(blk1[i] - base_lg[i]));
        diff_b2 = std::max(diff_b2, std::fabs(blk2[i] - base_lg[i]));
    }
    check_cond(diff_b1 < 1e-5f, "gated block call 1 matches baseline");
    check_cond(diff_b2 < 1e-5f, "Blocking #2: reused-graph gated block call 2 must still block and match baseline");
}

// 5. Test common_init_from_params bad --platos-bank returns non-null res with null context (Blocking #3)
static void test_common_init_bad_bank(const std::string & model_path) {
    std::printf("[Test 5] common_init_from_params bad --platos-bank safety (Blocking #3)\n");
    common_params params;
    params.model.path = model_path;
    params.n_gpu_layers = 0;
    params.n_ctx = 64;
    params.warmup = false;
    params.cpuparams.n_threads = 2;
    params.cpuparams_batch.n_threads = 2;
    params.platos_bank_path = "/nonexistent_platos_bank_file.gguf";

    auto res = common_init_from_params(params);
    check_cond(res != nullptr, "Blocking #3: common_init_from_params must not return nullptr on bad bank");
    if (res != nullptr) {
        check_cond(res->context() == nullptr, "Blocking #3: failed bank attach must leave context() == nullptr");
    }
}

// 6. Test CPU == CUDA graph op parity (dense + Qwen4 4-stream HC incl. n_tokens=1 + gated boundary)
static bool eval_graph_op(
        ggml_backend_t backend, int64_t n_embd, int64_t hc, int64_t n_tokens, bool use_gate,
        const std::vector<float> & cur_in, const std::vector<float> & deltas_in,
        const std::vector<int32_t> & ids_in, const std::vector<int32_t> & subj_pos_in,
        const std::vector<int32_t> & last_pos_in, const std::vector<float> & w_last_in,
        const std::vector<float> & w_subj_in, float bias_in, float thresh_in, std::vector<float> & out_vec) {
    const int64_t d = n_embd * hc;
    const int64_t max_p = 4;
    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * cur = (hc > 1) ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens)
                                 : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n_tokens);
    ggml_tensor * t_deltas = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, max_p + 1);
    ggml_tensor * t_ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tokens, 1);
    ggml_tensor * cur2d    = (hc > 1) ? ggml_reshape_2d(ctx, cur, d, n_tokens) : cur;
    ggml_tensor * deltas   = t_deltas;
    ggml_tensor * tsp = nullptr, * tlp = nullptr, * twl = nullptr, * tws = nullptr, * tb = nullptr, * tt = nullptr;
    if (use_gate) {
        tsp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, max_p + 1);
        tlp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, max_p + 1);
        twl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 1);
        tws = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 1);
        tb  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        tt  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_tensor * hs = ggml_get_rows(ctx, cur2d, tsp);
        ggml_tensor * hl = ggml_get_rows(ctx, cur2d, tlp);
        ggml_tensor * p1 = ggml_clamp(ctx, ggml_add(ctx, ggml_add(ctx, ggml_mul_mat(ctx, tws, hs), ggml_mul_mat(ctx, twl, hl)), tb), 0.0f, 1.0f);
        ggml_tensor * fire = ggml_step(ctx, ggml_sub(ctx, ggml_repeat(ctx, tt, p1), p1));
        deltas = ggml_mul(ctx, deltas, fire);
    }
    ggml_tensor * out2d = ggml_add_id(ctx, cur2d, deltas, t_ids);
    ggml_tensor * out   = (hc > 1) ? ggml_reshape_3d(ctx, out2d, n_embd, hc, n_tokens) : out2d;
    ggml_cgraph * gf    = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(cur, cur_in.data(), 0, cur_in.size() * sizeof(float));
    ggml_backend_tensor_set(t_deltas, deltas_in.data(), 0, deltas_in.size() * sizeof(float));
    ggml_backend_tensor_set(t_ids, ids_in.data(), 0, ids_in.size() * sizeof(int32_t));
    if (use_gate) {
        ggml_backend_tensor_set(tsp, subj_pos_in.data(), 0, subj_pos_in.size() * sizeof(int32_t));
        ggml_backend_tensor_set(tlp, last_pos_in.data(), 0, last_pos_in.size() * sizeof(int32_t));
        ggml_backend_tensor_set(twl, w_last_in.data(), 0, w_last_in.size() * sizeof(float));
        ggml_backend_tensor_set(tws, w_subj_in.data(), 0, w_subj_in.size() * sizeof(float));
        ggml_backend_tensor_set(tb, &bias_in, 0, sizeof(float));
        ggml_backend_tensor_set(tt, &thresh_in, 0, sizeof(float));
    }
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    out_vec.resize(cur_in.size());
    if (st == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(out, out_vec.data(), 0, out_vec.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return st == GGML_STATUS_SUCCESS;
}

static void test_backend_parity() {
    std::printf("[Test 6] CPU/CUDA graph parity (dense, Qwen4 HC4 n_tokens=1 & 6, gated)\n");
    struct cfg { int64_t ne; int64_t hc; int64_t nt; bool gate; const char * name; };
    const cfg cases[] = {
        { 64, 1, 6, false, "dense_ungated" },
        { 32, 4, 1, false, "qwen4_hc4_nt1" },
        { 32, 4, 6, true,  "qwen4_hc4_gated" },
    };
    int tested = 0;
    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
        const auto dt = ggml_backend_dev_type(dev);
        if (dt != GGML_BACKEND_DEVICE_TYPE_CPU && dt != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        ggml_backend_t bk = ggml_backend_dev_init(dev, nullptr);
        if (!bk) continue;
        for (const auto & tc : cases) {
            const int64_t d = tc.ne * tc.hc;
            std::vector<float> cur((size_t) (d * tc.nt), 0.1f);
            if (tc.nt > 3) cur[(size_t) (3 * d + 0)] = 2.0f;
            std::vector<float> del((size_t) (d * 5), 0.0f);
            for (int64_t j = 0; j < d; ++j) { del[(size_t) (1 * d + j)] = 0.5f; del[(size_t) (2 * d + j)] = 1.0f; }
            std::vector<int32_t> ids((size_t) tc.nt, 0);
            ids[0] = 1;
            if (tc.nt > 3) ids[3] = 2;
            std::vector<int32_t> sp = { 0, 0, (int32_t) std::min<int64_t>(3, tc.nt - 1), 0, 0 };
            std::vector<int32_t> lp(5, (int32_t) (tc.nt - 1));
            std::vector<float> wl((size_t) d, 0.0f), ws((size_t) d, 0.0f);
            wl[0] = 0.5f; ws[0] = 0.4f;
            std::vector<float> got;
            check_cond(eval_graph_op(bk, tc.ne, tc.hc, tc.nt, tc.gate, cur, del, ids, sp, lp, wl, ws, 0.05f, 0.50f, got), tc.name);
            float merr = 0.0f;
            for (int64_t t = 0; t < tc.nt; ++t) {
                const int32_t sl = ids[(size_t) t];
                float gm = 1.0f;
                if (tc.gate && sl > 0) {
                    const float p1 = std::max(0.0f, std::min(1.0f, cur[(size_t) (lp[sl] * d)] * wl[0] + cur[(size_t) (sp[sl] * d)] * ws[0] + 0.05f));
                    gm = (p1 < 0.50f) ? 1.0f : 0.0f;
                }
                for (int64_t j = 0; j < d; ++j) {
                    merr = std::max(merr, std::fabs(got[(size_t) (t * d + j)] - (cur[(size_t) (t * d + j)] + gm * del[(size_t) (sl * d + j)])));
                }
            }
            check_cond(merr < 1e-5f, tc.name);
        }
        ggml_backend_free(bk);
        ++tested;
    }
    check_cond(tested > 0, "at least one backend tested");
}

// 7. v0.12.1 converter: alpha_schedule, alpha_gamma, tiered_case, denylist/min_length flags, int4 zero-scale clamp, --gate auto
static void test_v012_converter(const fs::path & tmp, const llama_model * model64) {
    std::printf("[Test 7] v0.12.1 converter (alpha_schedule, tiered_case, flags, int4 zero-scale, --gate auto)\n");

    const fs::path conv_py = fs::path(__FILE__).parent_path().parent_path() / "convert_platos_bank_to_gguf.py";
    const fs::path banks_dir = tmp / "banks";
    const fs::path gates_dir = tmp / "gates";
    fs::create_directories(banks_dir);
    fs::create_directories(gates_dir);

    const fs::path bank_npz = banks_dir / "R_tiny64_L1_procrustes_int4_abcdef.npz";
    const fs::path gate_npz = gates_dir / "G_R_tiny64_L1_inhook.npz";
    const fs::path out_gguf = tmp / "v012_converted.platos.gguf";

    // Subjects cover: single-word cased ("Paris"), multi-word proper ("Albert Einstein"),
    // all-common-word title ("New World"), stopword ("capital"), short ("in")
    // Include an int4 scale underflow (0.0 in fp16) to verify 0.12.1 clamp to 1.0
    const std::string py_cmd =
        "python3 -c 'import json, numpy as np; "
        "n=5; d=64; "
        "vecs=np.full((n, 32), 0x99, dtype=np.uint8); "
        "scls=np.full((n, 1), 0.25, dtype=np.float16); scls[0, 0] = np.float16(0.0); "
        "meta={\"aliases\": {\"paris\": \"Paris\", \"The Capital\": \"capital\"}, "
        "\"method\": \"procrustes\", \"catalog_name\": \"testcat\", \"mix_hash\": \"abcdef\"}; "
        "np.savez(\"" + bank_npz.string() + "\", "
        "subject_bank_kind=np.array(\"subject_delta_bank\"), storage=np.array(\"int4\"), "
        "subjects=np.array(json.dumps([\"Paris\", \"Albert Einstein\", \"New World\", \"capital\", \"in\"])), "
        "recipient_layer=np.array(1, dtype=np.int64), hidden_size=np.array(d, dtype=np.int64), "
        "alpha=np.array(0.80, dtype=np.float64), confidence_threshold=np.array(0.70, dtype=np.float64), "
        "donor_model=np.array(\"d\"), recipient_model=np.array(\"r\"), donor_layer=np.array(1, dtype=np.int64), "
        "metadata=np.array(json.dumps(meta)), vectors=vecs, scales=scls); "
        "np.savez(\"" + gate_npz.string() + "\", gate_kind=np.array(\"inhook_uncertainty_gate\"), "
        "w_last=np.zeros(d, dtype=np.float32), w_subj=np.zeros(d, dtype=np.float32), "
        "bias=np.array(0.25, dtype=np.float64), layer=np.array(1, dtype=np.int64), hidden_size=np.array(d, dtype=np.int64))' "
        "&& python3 \"" + conv_py.string() + "\" \"" + bank_npz.string() + "\" -o \"" + out_gguf.string() + "\" "
        "--gate auto --alpha-schedule power --alpha-gamma 0.5 --tiered-case";

    const int rc = std::system(py_cmd.c_str());
    check_cond(rc == 0, "v0.12.1 convert_platos_bank_to_gguf.py exited 0");
    if (rc != 0) return;

    llama_adapter_platos * b = llama_adapter_platos_init(model64, out_gguf.string().c_str());
    check_cond(b != nullptr, "C++ loads v0.12.1 converted .platos.gguf");
    if (!b) return;

    check_cond(b->has_gate, "v0.12.1 --gate auto discovered companion G_R_tiny64_L1_inhook.npz");
    check_cond(b->default_alpha_schedule == LLAMA_PLATOS_ALPHA_SCHEDULE_POWER, "v0.12.1 alpha_schedule=power loaded");
    check_cond(std::fabs(b->default_alpha_gamma - 0.5f) < 1e-6f, "v0.12.1 alpha_gamma=0.5 loaded");
    check_cond(b->default_tiered_case == true, "v0.12.1 tiered_case=true loaded");

    // Verify int4 zero-scale was clamped to 1.0 (nibble 9 -> 9-8 = +1 -> 1 * 1.0 * 1.0 = 1.0)
    std::vector<float> row0(64, 0.0f);
    b->decode_row(0, 1.0f, row0.data());
    check_cond(std::fabs(row0[0] - 1.0f) < 1e-4f, "v0.12.1 int4 fp16 zero-scale clamped to 1.0");

    // Verify denylist ("capital") and short ("in") are skipped from matching
    const llama_vocab & vocab = model64->vocab;
    auto run_m = [&](const std::vector<llama_token> & toks, bool tiered) {
        llama_ubatch ub = {};
        ub.n_tokens = (uint32_t) toks.size();
        std::vector<llama_token> tcopy = toks;
        std::vector<llama_pos> pos(toks.size());
        for (size_t i = 0; i < toks.size(); ++i) pos[i] = (llama_pos) i;
        ub.token = tcopy.data();
        ub.pos   = pos.data();
        llama_platos_match_result mr;
        b->match_ubatch(vocab, ub, 1.0f, nullptr, mr, tiered);
        return mr;
    };

    // "capital" (5) and "in" (24) must NOT match (denylist / min_length=3)
    check_cond(run_m({ 1, 5, 24 }, true).n_patches == 0, "v0.12.1 stopword 'capital' and short 'in' skipped");
    // "New World" (66, 67) matches exact case; "new world" (68, 69) blocked under tiered_case=true
    check_cond(run_m({ 1, 66, 67 }, true).n_patches == 1, "v0.12.1 tiered_case matches exact 'New World'");
    check_cond(run_m({ 1, 68, 69 }, true).n_patches == 0, "v0.12.1 tiered_case blocks lowercase 'new world'");
    check_cond(run_m({ 1, 68, 69 }, false).n_patches == 1, "v0.12.1 tiered_case=false matches lowercase 'new world'");
    // Unambiguous multi-word proper name "Albert Einstein" matches lowercase "albert einstein" (64, 65) even under tiered_case=true
    check_cond(run_m({ 1, 64, 65 }, true).n_patches == 1, "v0.12.1 tiered_case matches lowercase 'albert einstein'");
    // 0.12.1 collision fix: canonical "Paris" (exact) + lowercase alias "paris" (case-insensitive) -> lowercase "paris" (16) MUST match!
    check_cond(run_m({ 1, 16 }, true).n_patches == 1, "v0.12.1 collision fix preserves case-insensitive 'paris' alias");

    llama_adapter_platos_free(b);
}

// 8. v0.12.1 tiered_case standalone single-word exact matching & malformed metadata security
static void test_v012_tiered_case_and_security(const fs::path & tmp, const llama_model * model64) {
    std::printf("[Test 8] v0.12.1 tiered_case single-word exact + malformed schedule/gamma/flags rejection\n");

    // Single-word cased subject "Paris" with NO lowercase alias -> blocks "paris" under tiered_case=true
    {
        synthetic_bank_opts o;
        o.subjects = { "Paris", "Albert Einstein" };
        o.subject_flags = { 1, 0 }; // Paris requires exact case; Albert Einstein does not
        o.tiered_case = 1;
        const std::string p = write_synthetic_bank(tmp / "tiered_exact_only.platos.gguf", o);
        llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
        check_cond(b != nullptr, "load tiered_case bank");
        if (b) {
            const llama_vocab & vocab = model64->vocab;
            auto match_toks = [&](std::vector<llama_token> toks, bool tc) {
                llama_ubatch ub = {};
                ub.n_tokens = (uint32_t) toks.size();
                std::vector<llama_pos> pos(toks.size());
                for (size_t i = 0; i < toks.size(); ++i) pos[i] = (llama_pos) i;
                ub.token = toks.data();
                ub.pos   = pos.data();
                llama_platos_match_result mr;
                b->match_ubatch(vocab, ub, 1.0f, nullptr, mr, tc);
                return mr.n_patches;
            };
            check_cond(match_toks({ 1, 7 }, true) == 1, "tiered_case=true matches exact 'Paris'");
            check_cond(match_toks({ 1, 16 }, true) == 0, "tiered_case=true rejects lowercase 'paris'");
            check_cond(match_toks({ 1, 16 }, false) == 1, "tiered_case=false matches lowercase 'paris'");
            llama_adapter_platos_free(b);
        }
    }

    // Security: invalid alpha_schedule, negative/Inf alpha_gamma, mismatched subject_flags length
    {
        synthetic_bank_opts o;
        o.alpha_schedule = "bogus";
        const std::string p = write_synthetic_bank(tmp / "bad_sched.platos.gguf", o);
        llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
        check_cond(b == nullptr, "invalid platos.alpha_schedule must be rejected");
        llama_adapter_platos_free(b);
    }
    {
        synthetic_bank_opts o;
        o.alpha_schedule = "power";
        o.alpha_gamma = -0.5f;
        const std::string p = write_synthetic_bank(tmp / "bad_gamma.platos.gguf", o);
        llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
        check_cond(b == nullptr, "negative platos.alpha_gamma must be rejected");
        llama_adapter_platos_free(b);
    }
    {
        synthetic_bank_opts o;
        o.subject_flags = { 1 }; // length 1 != 2 subjects
        const std::string p = write_synthetic_bank(tmp / "bad_flags.platos.gguf", o);
        llama_adapter_platos * b = llama_adapter_platos_init(model64, p.c_str());
        check_cond(b == nullptr, "mismatched platos.subject_flags length must be rejected");
        llama_adapter_platos_free(b);
    }
}

// 9. v0.12.1 1-pass continuous alpha_schedule (power, linear, sigmoid) via llama_set_adapter_platos_ext + llama_decode
static void test_v012_alpha_schedules(const fs::path & tmp, const llama_model * model64) {
    std::printf("[Test 9] v0.12.1 1-pass alpha_schedule (power, linear, sigmoid, zero-u safety)\n");

    // Zero gate weights so p1 = clamp(bias, 0, 1) is exact and independent of hidden activations
    auto eval_sched = [&](float bias, float alpha, float bank_thresh, float thresh, llama_platos_alpha_schedule sched, float gamma, std::vector<float> & out_lg) {
        synthetic_bank_opts o;
        o.layer = 1;
        o.d = 64;
        o.storage = "fp32";
        o.alpha = 1.0f;
        o.threshold = bank_thresh;
        o.has_gate = true;
        o.gate_bias = bias;
        o.gate_w_last.assign(64, 0.0f);
        o.gate_w_subj.assign(64, 0.0f);
        o.raw_deltas.assign(2 * 64, 1.0f);
        const std::string p = write_synthetic_bank(tmp / "sched_test.platos.gguf", o);
        llama_adapter_platos * bank = llama_adapter_platos_init(model64, p.c_str());
        check_cond(bank != nullptr, "load schedule bank");
        if (!bank) return;

        auto cparams = llama_context_default_params();
        cparams.n_ctx = 64; cparams.n_batch = 16; cparams.n_ubatch = 16;
        llama_context * ctx = llama_init_from_model(const_cast<llama_model *>(model64), cparams);
        check_cond(ctx != nullptr, "create ctx for schedule test");
        if (!ctx) { llama_adapter_platos_free(bank); return; }

        llama_platos_params pp = llama_platos_default_params();
        pp.alpha_override          = alpha;
        pp.threshold_override      = thresh;
        pp.alpha_schedule_override = sched;
        pp.alpha_gamma_override    = gamma;
        check_cond(llama_set_adapter_platos_ext(ctx, bank, pp) == 0, "attach bank with alpha_schedule");

        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model64));
        std::vector<llama_token> toks = { 1, 4, 7, 8 }; // "<s>The Paris is"
        llama_batch batch = llama_batch_get_one(toks.data(), (int32_t) toks.size());
        check_cond(llama_decode(ctx, batch) == 0, "llama_decode with schedule");
        const float * lg = llama_get_logits_ith(ctx, (int32_t) toks.size() - 1);
        out_lg.assign(lg, lg + n_vocab);

        // Second call tests graph reuse with continuous schedule
        llama_memory_clear(llama_get_memory(ctx), true);
        check_cond(llama_decode(ctx, batch) == 0, "llama_decode reused-graph with schedule");
        const float * lg2 = llama_get_logits_ith(ctx, (int32_t) toks.size() - 1);
        float rdiff = 0.0f;
        for (int i = 0; i < n_vocab; ++i) rdiff = std::max(rdiff, std::fabs(lg2[i] - out_lg[i]));
        check_cond(rdiff < 1e-5f, "reused-graph schedule call 2 matches call 1");

        llama_free(ctx);
        llama_adapter_platos_free(bank);
    };

    auto max_abs_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
        float m = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
        return m;
    };

    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // With p1 = 0.36 -> u = 0.64:
    //   power(gamma=0.5) => eff_a = 1.0 * sqrt(0.64) = 0.80
    //   linear           => eff_a = 1.0 * 0.64       = 0.64
    //   power(gamma=2.0) => eff_a = 1.0 * 0.64^2     = 0.4096
    //   sigmoid(mid=0.7) => eff_a = 1.0 / (1 + exp(-8*(0.7-0.36)))
    //   sigmoid(mid=0.5) => eff_a = 1.0 / (1 + exp(-8*(0.5-0.36))) when bank threshold is NaN
    std::vector<float> lg_pow05, lg_ref080, lg_lin, lg_ref064, lg_pow2, lg_ref04096;
    std::vector<float> lg_sig7, lg_refsig7, lg_sig5, lg_refsig5, lg_zero, lg_base;
    eval_sched(0.36f, 1.0f, 0.70f, 0.70f, LLAMA_PLATOS_ALPHA_SCHEDULE_POWER,   0.5f, lg_pow05);
    eval_sched(0.36f, 0.80f, 0.70f, -1.0f, LLAMA_PLATOS_ALPHA_SCHEDULE_FIXED,  0.5f, lg_ref080);
    check_cond(max_abs_diff(lg_pow05, lg_ref080) < 1e-4f, "v0.12.1 power(gamma=0.5) matches exact sqrt(1-p1) scaling");

    eval_sched(0.36f, 1.0f, 0.70f, 0.70f, LLAMA_PLATOS_ALPHA_SCHEDULE_LINEAR,  0.5f, lg_lin);
    eval_sched(0.36f, 0.64f, 0.70f, -1.0f, LLAMA_PLATOS_ALPHA_SCHEDULE_FIXED,  0.5f, lg_ref064);
    check_cond(max_abs_diff(lg_lin, lg_ref064) < 1e-4f, "v0.12.1 linear matches exact (1-p1) scaling");

    eval_sched(0.36f, 1.0f, 0.70f, 0.70f, LLAMA_PLATOS_ALPHA_SCHEDULE_POWER,   2.0f, lg_pow2);
    eval_sched(0.36f, 0.4096f, 0.70f, -1.0f, LLAMA_PLATOS_ALPHA_SCHEDULE_FIXED, 0.5f, lg_ref04096);
    check_cond(max_abs_diff(lg_pow2, lg_ref04096) < 1e-4f, "v0.12.1 power(gamma=2.0) matches exact (1-p1)^2 scaling");

    const float sig7_a = 1.0f / (1.0f + std::exp(-8.0f * (0.70f - 0.36f)));
    eval_sched(0.36f, 1.0f, 0.70f, qnan, LLAMA_PLATOS_ALPHA_SCHEDULE_SIGMOID, 0.5f, lg_sig7);
    eval_sched(0.36f, sig7_a, 0.70f, -1.0f, LLAMA_PLATOS_ALPHA_SCHEDULE_FIXED, 0.5f, lg_refsig7);
    check_cond(max_abs_diff(lg_sig7, lg_refsig7) < 1e-4f, "v0.12.1 sigmoid(bank mid=0.70) matches exact sigmoid(8*(0.70-p1))");

    const float sig5_a = 1.0f / (1.0f + std::exp(-8.0f * (0.50f - 0.36f)));
    eval_sched(0.36f, 1.0f, qnan, qnan, LLAMA_PLATOS_ALPHA_SCHEDULE_SIGMOID, 0.5f, lg_sig5);
    eval_sched(0.36f, sig5_a, qnan, -1.0f, LLAMA_PLATOS_ALPHA_SCHEDULE_FIXED, 0.5f, lg_refsig5);
    check_cond(max_abs_diff(lg_sig5, lg_refsig5) < 1e-4f, "v0.12.1 sigmoid(NaN bank threshold -> mid=0.50) matches exact sigmoid(8*(0.50-p1))");

    // p1 = 1.0 -> u = 0.0: power(gamma=2.0) must produce ZERO delta (no NaN from log(0)!) and match baseline
    eval_sched(1.0f, 1.0f, 0.70f, 0.70f, LLAMA_PLATOS_ALPHA_SCHEDULE_POWER, 2.0f, lg_zero);
    eval_sched(1.0f, 0.0f, 0.70f, -1.0f, LLAMA_PLATOS_ALPHA_SCHEDULE_FIXED, 0.5f, lg_base);
    check_cond(max_abs_diff(lg_zero, lg_base) < 1e-5f, "v0.12.1 power(gamma=2.0) at p1=1.0 (u=0) produces zero delta without NaN");
}

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    const fs::path tmp = fs::temp_directory_path() / "test_platos_bank_tdd";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    const std::string m64_path = write_tiny_llama_gguf(tmp / "tiny64.gguf", 64, 4, 512);
    const std::string m70_path = write_tiny_llama_gguf(tmp / "tiny70.gguf", 70, 2, 128);

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model64 = llama_model_load_from_file(m64_path.c_str(), mparams);
    llama_model * model70 = llama_model_load_from_file(m70_path.c_str(), mparams);
    check_cond(model64 != nullptr && model70 != nullptr, "load tiny test models");

    if (model64 && model70) {
        test_converter_and_decode_formats(tmp, model64, model70);
        test_malformed_gguf_security(tmp, model64, model70);
        test_match_ubatch(tmp, model64);
        test_reused_graph_1pass_gate(tmp, model64);
        test_common_init_bad_bank(m64_path);
        test_v012_converter(tmp, model64);
        test_v012_tiered_case_and_security(tmp, model64);
        test_v012_alpha_schedules(tmp, model64);
    }
    test_backend_parity();

    if (model64) llama_model_free(model64);
    if (model70) llama_model_free(model70);
    llama_backend_free();
    fs::remove_all(tmp);

    if (g_failures > 0) {
        std::fprintf(stderr, "RED: test-platos-bank failed with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("GREEN: test-platos-bank ALL PASSED\n");
    return 0;
}
