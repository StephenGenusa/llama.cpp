#include "llama-platos.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-vocab.h"
#include "unicode.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

namespace {

static constexpr uint32_t MAX_BANK_SUBJECTS    = 10000000u;
static constexpr uint32_t MAX_BANK_HIDDEN_SIZE = 131072u;
static constexpr size_t   SEQ_TAIL_KEEP_BYTES  = 128;
static constexpr size_t   MAX_SEQ_TAIL_ENTRIES = 1024;

struct word_span {
    std::string norm;
    size_t byte_start;
    size_t byte_end;
};

static bool is_word_cpt(uint32_t cpt) {
    if (cpt == '_') {
        return true;
    }
    const auto flags = unicode_cpt_flags_from_cpt(cpt);
    return flags.is_letter || flags.is_number || flags.is_accent_mark;
}

static void tokenize_words(const std::string & text, std::vector<word_span> & out) {
    out.clear();
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        size_t next_i = i;
        uint32_t cpt = 0;
        try {
            cpt = unicode_cpt_from_utf8(text, next_i);
        } catch (const std::exception &) {
            ++i;
            continue;
        }
        if (!is_word_cpt(cpt)) {
            i = (next_i > i) ? next_i : (i + 1);
            continue;
        }
        const size_t start = i;
        std::string w;
        while (i < n) {
            size_t adv = i;
            uint32_t c = 0;
            try {
                c = unicode_cpt_from_utf8(text, adv);
            } catch (const std::exception &) {
                break;
            }
            if (!is_word_cpt(c)) {
                break;
            }
            const uint32_t lc = unicode_tolower(c);
            w += unicode_cpt_to_utf8(lc);
            i = (adv > i) ? adv : (i + 1);
        }
        out.push_back({ std::move(w), start, i });
    }
}

static std::string utf8_safe_tail(const std::string & text, size_t max_bytes) {
    if (text.size() <= max_bytes) {
        return text;
    }
    size_t pos = text.size() - max_bytes;
    // Skip any UTF-8 continuation bytes so we never slice mid-codepoint
    while (pos < text.size() && (((unsigned char) text[pos] & 0xC0u) == 0x80u)) {
        ++pos;
    }
    // Advance past a leading partial word so tail starts at a clean word boundary
    while (pos < text.size()) {
        size_t adv = pos;
        uint32_t cpt = 0;
        try {
            cpt = unicode_cpt_from_utf8(text, adv);
        } catch (const std::exception &) {
            ++pos;
            break;
        }
        if (!is_word_cpt(cpt)) {
            break;
        }
        pos = (adv > pos) ? adv : (pos + 1);
    }
    return text.substr(pos);
}

static std::string norm_ws(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    bool in_ws = false;
    for (unsigned char ch : text) {
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' || ch == '\f') {
            if (!in_ws && !out.empty()) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            out.push_back((char) ch);
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out;
}

static bool fallback_needs_exact_case(const std::string & surface) {
    // Fallback for legacy v1 banks without platos.subject_flags
    bool has_upper = false;
    bool has_space = false;
    size_t n_words = 0;
    bool in_w = false;
    for (unsigned char ch : surface) {
        if (ch >= 'A' && ch <= 'Z') {
            has_upper = true;
        }
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
            has_space = true;
            in_w = false;
        } else if (!in_w) {
            in_w = true;
            ++n_words;
        }
    }
    if (!has_upper) {
        return false;
    }
    if (!has_space && (surface.find('.') != std::string::npos ||
                       surface.find("::") != std::string::npos ||
                       surface.find("->") != std::string::npos ||
                       surface.find('_') != std::string::npos)) {
        return false;
    }
    return n_words < 2;
}

static void trie_insert(
        std::vector<llama_adapter_platos::trie_node> & trie,
        uint32_t & max_words,
        const std::string & phrase,
        int32_t row_idx,
        bool is_canonical,
        bool needs_exact) {
    std::vector<word_span> words;
    tokenize_words(phrase, words);
    if (words.empty()) {
        return;
    }
    if (words.size() > max_words) {
        max_words = (uint32_t) words.size();
    }
    uint32_t cur = 0;
    for (const auto & w : words) {
        auto it = trie[cur].children.find(w.norm);
        if (it == trie[cur].children.end()) {
            const uint32_t next_id = (uint32_t) trie.size();
            trie[cur].children.emplace(w.norm, next_id);
            trie.emplace_back();
            cur = next_id;
        } else {
            cur = it->second;
        }
    }
    auto & node = trie[cur];
    const std::string exact_surf = needs_exact ? norm_ws(phrase) : std::string();
    if (node.row_idx < 0) {
        node.row_idx        = row_idx;
        node.from_canonical = is_canonical;
        node.exact_case     = needs_exact;
        node.exact_surface  = exact_surf;
    } else {
        // v0.12.1 collision rule: preserve case-insensitive matching if either variant is case-insensitive,
        // and prefer canonical over alias when both require exact case
        if (!node.exact_case || !needs_exact) {
            node.exact_case = false;
            node.exact_surface.clear();
        } else if (is_canonical && !node.from_canonical) {
            node.exact_surface = exact_surf;
        }
        if (is_canonical && !node.from_canonical) {
            node.row_idx        = row_idx;
            node.from_canonical = true;
        }
    }
}

static std::string gguf_req_string(const gguf_context * ctx, const char * key) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_STRING) {
        throw std::runtime_error(format("platos bank missing or invalid string key '%s'", key));
    }
    return gguf_get_val_str(ctx, kid);
}

static uint32_t gguf_req_u32(const gguf_context * ctx, const char * key) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_UINT32) {
        throw std::runtime_error(format("platos bank missing or invalid uint32 key '%s'", key));
    }
    return gguf_get_val_u32(ctx, kid);
}

static float gguf_req_f32(const gguf_context * ctx, const char * key) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_FLOAT32) {
        throw std::runtime_error(format("platos bank missing or invalid float32 key '%s'", key));
    }
    return gguf_get_val_f32(ctx, kid);
}

static float gguf_opt_f32(const gguf_context * ctx, const char * key, float def) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) {
        return def;
    }
    if (gguf_get_kv_type(ctx, kid) != GGUF_TYPE_FLOAT32) {
        throw std::runtime_error(format("platos bank invalid float32 key '%s'", key));
    }
    return gguf_get_val_f32(ctx, kid);
}

static bool gguf_opt_bool(const gguf_context * ctx, const char * key, bool def) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) {
        return def;
    }
    if (gguf_get_kv_type(ctx, kid) != GGUF_TYPE_BOOL) {
        throw std::runtime_error(format("platos bank invalid bool key '%s'", key));
    }
    return gguf_get_val_bool(ctx, kid);
}

static std::string gguf_opt_string(const gguf_context * ctx, const char * key, const char * def) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) {
        return def;
    }
    if (gguf_get_kv_type(ctx, kid) != GGUF_TYPE_STRING) {
        throw std::runtime_error(format("platos bank invalid string key '%s'", key));
    }
    return gguf_get_val_str(ctx, kid);
}

static const uint8_t * gguf_tensor_ptr_checked(
        const gguf_context * ctx,
        const llama_mmap & mmap,
        const char * name,
        ggml_type expected_type,
        int64_t expected_ne0,
        int64_t expected_ne1,
        size_t & out_nbytes) {
    const int64_t tid = gguf_find_tensor(ctx, name);
    if (tid < 0) {
        throw std::runtime_error(format("platos bank missing tensor '%s'", name));
    }
    const ggml_type ttype = gguf_get_tensor_type(ctx, tid);
    if (ttype != expected_type) {
        throw std::runtime_error(format("platos bank tensor '%s' has type %s, expected %s",
                name, ggml_type_name(ttype), ggml_type_name(expected_type)));
    }
    const int64_t * ne = gguf_get_tensor_ne(ctx, tid);
    if (!ne || ne[0] != expected_ne0 || ne[1] != expected_ne1 || ne[2] != 1 || ne[3] != 1) {
        throw std::runtime_error(format("platos bank tensor '%s' shape mismatch: got [%lld,%lld,%lld,%lld], expected [%lld,%lld,1,1]",
                name,
                ne ? (long long) ne[0] : -1LL, ne ? (long long) ne[1] : -1LL,
                ne ? (long long) ne[2] : -1LL, ne ? (long long) ne[3] : -1LL,
                (long long) expected_ne0, (long long) expected_ne1));
    }
    const size_t elem_size = ggml_type_size(ttype);
    if (expected_ne0 <= 0 || expected_ne1 <= 0) {
        throw std::runtime_error(format("platos bank tensor '%s' has invalid expected shape", name));
    }
    if ((uint64_t) expected_ne0 > std::numeric_limits<size_t>::max() / (uint64_t) expected_ne1) {
        throw std::runtime_error(format("platos bank tensor '%s' element count overflow", name));
    }
    const size_t n_elem = (size_t) expected_ne0 * (size_t) expected_ne1;
    if (n_elem > std::numeric_limits<size_t>::max() / elem_size) {
        throw std::runtime_error(format("platos bank tensor '%s' byte size overflow", name));
    }
    const size_t need_bytes = n_elem * elem_size;
    const size_t got_bytes  = gguf_get_tensor_size(ctx, tid);
    if (got_bytes != need_bytes) {
        throw std::runtime_error(format("platos bank tensor '%s' size mismatch: got %zu, expected %zu",
                name, got_bytes, need_bytes));
    }
    const size_t data_off = gguf_get_data_offset(ctx);
    const size_t t_off    = gguf_get_tensor_offset(ctx, tid);
    if (t_off > std::numeric_limits<size_t>::max() - data_off) {
        throw std::runtime_error(format("platos bank tensor '%s' offset overflow", name));
    }
    const size_t abs_off = data_off + t_off;
    if (abs_off > mmap.size() || need_bytes > mmap.size() - abs_off) {
        throw std::runtime_error(format("platos bank tensor '%s' out of file bounds", name));
    }
    out_nbytes = need_bytes;
    return (const uint8_t *) mmap.addr() + abs_off;
}

} // namespace

llama_adapter_platos::~llama_adapter_platos() {
    if (ctx_gguf != nullptr) {
        gguf_free(ctx_gguf);
        ctx_gguf = nullptr;
    }
}

void llama_adapter_platos::decode_row(uint32_t row_idx, float scale_mult, float * dst) const {
    if (row_idx >= n_subjects || dst == nullptr) {
        return;
    }
    const uint8_t * row_ptr = vectors_ptr + (size_t) row_idx * vectors_row_bytes;
    const uint32_t d = hidden_size;

    switch (storage) {
        case LLAMA_PLATOS_STORAGE_INT8: {
            float s = 1.0f;
            std::memcpy(&s, scales_ptr + (size_t) row_idx * sizeof(float), sizeof(float));
            const float eff = s * scale_mult;
            for (uint32_t j = 0; j < d; ++j) {
                const int8_t q = (int8_t) row_ptr[j];
                dst[j] = (float) q * eff;
            }
            break;
        }
        case LLAMA_PLATOS_STORAGE_INT4: {
            const uint8_t * sc_ptr = scales_ptr + (size_t) row_idx * scales_row_bytes;
            const uint32_t gs = int4_group_size;
            for (uint32_t g = 0; g < int4_n_groups; ++g) {
                ggml_fp16_t s_fp16 = 0;
                std::memcpy(&s_fp16, sc_ptr + (size_t) g * sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));
                const float eff = ggml_fp16_to_fp32(s_fp16) * scale_mult;
                const uint32_t base_col = g * gs;
                const uint32_t end_col  = std::min(d, base_col + gs);
                for (uint32_t col = base_col; col < end_col; col += 2) {
                    const uint8_t packed = row_ptr[col / 2];
                    const int lo = (int) (packed & 0x0Fu) - 8;
                    dst[col] = (float) lo * eff;
                    if (col + 1 < end_col) {
                        const int hi = (int) ((packed >> 4) & 0x0Fu) - 8;
                        dst[col + 1] = (float) hi * eff;
                    }
                }
            }
            break;
        }
        case LLAMA_PLATOS_STORAGE_FP16: {
            for (uint32_t j = 0; j < d; ++j) {
                ggml_fp16_t v = 0;
                std::memcpy(&v, row_ptr + (size_t) j * sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));
                dst[j] = ggml_fp16_to_fp32(v) * scale_mult;
            }
            break;
        }
        case LLAMA_PLATOS_STORAGE_FP32: {
            for (uint32_t j = 0; j < d; ++j) {
                float v = 0.0f;
                std::memcpy(&v, row_ptr + (size_t) j * sizeof(float), sizeof(float));
                dst[j] = v * scale_mult;
            }
            break;
        }
    }
}

void llama_adapter_platos::match_ubatch(
        const llama_vocab & vocab,
        const llama_ubatch & ubatch,
        float alpha,
        llama_platos_seq_state * seq_state,
        llama_platos_match_result & out,
        bool tiered_case) const {
    const int32_t n_tokens = (int32_t) ubatch.n_tokens;
    const size_t  d        = hidden_size;

    out.n_patches = 0;
    out.deltas.assign((size_t) (LLAMA_PLATOS_MAX_PATCHES + 1) * d, 0.0f);
    out.token_ids.assign((size_t) std::max(1, n_tokens), 0);
    out.gate_subj_pos.assign(LLAMA_PLATOS_MAX_PATCHES + 1, 0);
    out.gate_last_pos.assign(LLAMA_PLATOS_MAX_PATCHES + 1, 0);

    if (!ubatch.token || n_tokens <= 0 || alpha == 0.0f) {
        return;
    }

    // Group token indices in deterministic sorted seq_id order
    std::map<llama_seq_id, std::vector<int32_t>> seq_toks;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id sid = (ubatch.seq_id && ubatch.n_seq_id && ubatch.n_seq_id[i] > 0)
            ? ubatch.seq_id[i][0]
            : 0;
        seq_toks[sid].push_back(i);
    }

    std::vector<word_span> words;

    for (const auto & kv : seq_toks) {
        const llama_seq_id sid = kv.first;
        const auto & idxs = kv.second;
        if (idxs.empty()) {
            continue;
        }
        const int32_t seq_last_tok = idxs.back();

        // Scope subject slots strictly per sequence so concurrent requests never share gate state
        std::unordered_map<int32_t, int32_t> row_to_slot;

        // Clear rolling tail on new prompt (pos==0) or non-contiguous pos (prefix-cache suffix eviction)
        std::string prefix;
        bool prev_contiguous = false;
        bool prev_was_output = false;
        if (seq_state != nullptr) {
            if (seq_state->seq_tails.size() > MAX_SEQ_TAIL_ENTRIES &&
                seq_state->seq_tails.find(sid) == seq_state->seq_tails.end()) {
                seq_state->seq_tails.clear();
            }
            auto & st = seq_state->seq_tails[sid];
            prev_contiguous = (ubatch.pos != nullptr && st.valid && ubatch.pos[idxs.front()] > 0 &&
                               ubatch.pos[idxs.front()] == st.next_pos);
            prev_was_output = prev_contiguous ? st.prev_was_output : false;
            if (prev_contiguous) {
                prefix = st.tail;
            } else {
                st.tail.clear();
                st.valid = false;
                st.prev_was_output = false;
            }
        }

        // Skip 1-token autoregressive decode while allowing 1-token prefill slices (e.g. recurrent split_equal)
        const bool is_decode_step =
            (idxs.size() == 1) &&
            (ubatch.output == nullptr
                ? (ubatch.pos == nullptr || ubatch.pos[idxs[0]] > 0)
                : (ubatch.output[idxs[0]] != 0 &&
                   (ubatch.pos == nullptr || ubatch.pos[idxs[0]] > 0) &&
                   (!prev_contiguous || prev_was_output)));
        if (is_decode_step) {
            if (seq_state != nullptr && ubatch.pos != nullptr) {
                auto & st = seq_state->seq_tails[sid];
                st.next_pos = ubatch.pos[idxs[0]] + 1;
                st.valid = true;
                st.prev_was_output = true;
            }
            continue;
        }

        const size_t prefix_len = prefix.size();
        std::string text = prefix;
        std::vector<size_t> tok_byte_start(idxs.size());
        std::vector<size_t> tok_byte_end(idxs.size());

        for (size_t k = 0; k < idxs.size(); ++k) {
            const llama_token tid = ubatch.token[idxs[k]];
            if (tid >= 0 && tid < (llama_token) vocab.n_tokens() && !vocab.is_control(tid)) {
                tok_byte_start[k] = text.size();
                text += vocab.token_to_piece(tid);
                tok_byte_end[k] = text.size();
            } else {
                // Insert whitespace separator outside token byte range so skipped control tokens never fuse words
                text.push_back(' ');
                tok_byte_start[k] = text.size();
                tok_byte_end[k]   = text.size();
            }
        }

        if (seq_state != nullptr) {
            auto & st = seq_state->seq_tails[sid];
            st.tail = utf8_safe_tail(text, SEQ_TAIL_KEEP_BYTES);
            if (ubatch.pos != nullptr) {
                st.next_pos = ubatch.pos[idxs.back()] + 1;
                st.valid = true;
            } else {
                st.valid = false;
            }
            st.prev_was_output = (ubatch.output != nullptr && ubatch.output[idxs.back()] != 0);
        }

        tokenize_words(text, words);
        if (words.empty()) {
            continue;
        }

        // Longest-match-first scan across tokenized words (iterative, no recursion)
        size_t wi = 0;
        while (wi < words.size()) {
            uint32_t node = 0;
            int32_t  best_row = -1;
            size_t   best_end_wi = wi;

            const size_t max_wj = std::min(words.size(), wi + (size_t) max_phrase_words);
            for (size_t wj = wi; wj < max_wj; ++wj) {
                auto it = trie[node].children.find(words[wj].norm);
                if (it == trie[node].children.end()) {
                    break;
                }
                node = it->second;
                if (trie[node].row_idx >= 0) {
                    bool ok = true;
                    if (tiered_case && trie[node].exact_case) {
                        const size_t bs = words[wi].byte_start;
                        const size_t be = words[wj].byte_end;
                        ok = (norm_ws(text.substr(bs, be - bs)) == trie[node].exact_surface);
                    }
                    if (ok) {
                        best_row = trie[node].row_idx;
                        best_end_wi = wj;
                    }
                }
            }

            if (best_row < 0) {
                ++wi;
                continue;
            }

            const size_t match_bstart = words[wi].byte_start;
            const size_t match_bend   = words[best_end_wi].byte_end;
            wi = best_end_wi + 1;

            // Only inject if the match ends inside the current ubatch (not purely in the rolling tail)
            if (match_bend <= prefix_len) {
                continue;
            }

            size_t k_end = idxs.size();
            for (size_t k = 0; k < idxs.size(); ++k) {
                if (tok_byte_end[k] > tok_byte_start[k] && tok_byte_start[k] < match_bend && tok_byte_end[k] > match_bstart) {
                    k_end = k;
                }
            }
            if (k_end >= idxs.size()) {
                continue;
            }

            int32_t slot = -1;
            auto sit = row_to_slot.find(best_row);
            if (sit != row_to_slot.end()) {
                slot = sit->second;
                // Track latest mention for 1-pass uncertainty gate (matches platos_key model.py)
                out.gate_subj_pos[slot] = idxs[k_end];
            } else {
                if (out.n_patches >= LLAMA_PLATOS_MAX_PATCHES) {
                    continue;
                }
                slot = ++out.n_patches;
                row_to_slot.emplace(best_row, slot);
                decode_row((uint32_t) best_row, alpha, out.deltas.data() + (size_t) slot * d);
                out.gate_subj_pos[slot] = idxs[k_end];
                out.gate_last_pos[slot] = seq_last_tok;
            }

            if (span == LLAMA_PLATOS_SPAN_ALL) {
                for (size_t k = 0; k <= k_end; ++k) {
                    if (tok_byte_end[k] > tok_byte_start[k] && tok_byte_start[k] < match_bend && tok_byte_end[k] > match_bstart) {
                        out.token_ids[idxs[k]] = slot;
                    }
                }
            } else {
                out.token_ids[idxs[k_end]] = slot;
            }
        }
    }
}

llama_adapter_platos * llama_adapter_platos_init_impl(
        const llama_model * model,
        const char * path_bank) {
    if (!model || !path_bank) {
        LLAMA_LOG_ERROR("%s: null model or bank path\n", __func__);
        return nullptr;
    }

    try {
        auto bank = std::make_unique<llama_adapter_platos>();

        gguf_init_params gparams = {
            /*.no_alloc =*/ true,
            /*.ctx      =*/ nullptr,
        };
        bank->ctx_gguf = gguf_init_from_file(path_bank, gparams);
        if (!bank->ctx_gguf) {
            throw std::runtime_error(format("failed to open platos bank GGUF '%s'", path_bank));
        }

        const std::string gtype = gguf_req_string(bank->ctx_gguf, "general.type");
        if (gtype != "platos_bank") {
            throw std::runtime_error(format("expected general.type='platos_bank', got '%s'", gtype.c_str()));
        }

        const uint32_t version = gguf_req_u32(bank->ctx_gguf, "platos.version");
        if (version != 1u) {
            throw std::runtime_error(format("unsupported platos.version=%u (expected 1)", version));
        }

        bank->recipient_layer     = gguf_req_u32(bank->ctx_gguf, "platos.recipient_layer");
        bank->hidden_size         = gguf_req_u32(bank->ctx_gguf, "platos.hidden_size");
        bank->default_alpha       = gguf_req_f32(bank->ctx_gguf, "platos.alpha");
        bank->default_threshold   = gguf_req_f32(bank->ctx_gguf, "platos.confidence_threshold");
        bank->default_alpha_gamma = gguf_opt_f32(bank->ctx_gguf, "platos.alpha_gamma", 0.5f);
        bank->default_tiered_case = gguf_opt_bool(bank->ctx_gguf, "platos.tiered_case", false);
        bank->format_version      = gguf_opt_string(bank->ctx_gguf, "platos.format_version", "0.9.1");
        bank->donor_model         = gguf_opt_string(bank->ctx_gguf, "platos.donor_model", "");
        bank->recipient_model     = gguf_opt_string(bank->ctx_gguf, "platos.recipient_model", "");

        if (!std::isfinite(bank->default_alpha)) {
            throw std::runtime_error("platos.alpha must be finite");
        }
        if (!std::isfinite(bank->default_alpha_gamma) || bank->default_alpha_gamma < 0.0f) {
            throw std::runtime_error(format("platos.alpha_gamma=%g must be finite and >= 0", bank->default_alpha_gamma));
        }
        if (!std::isnan(bank->default_threshold)) {
            if (!std::isfinite(bank->default_threshold)) {
                throw std::runtime_error("platos.confidence_threshold must be finite or NaN");
            }
            if (bank->default_threshold < 0.0f) {
                bank->default_threshold = std::numeric_limits<float>::quiet_NaN();
            }
        }

        const std::string sched_str = gguf_opt_string(bank->ctx_gguf, "platos.alpha_schedule", "fixed");
        if (sched_str == "fixed") {
            bank->default_alpha_schedule = LLAMA_PLATOS_ALPHA_SCHEDULE_FIXED;
        } else if (sched_str == "power") {
            bank->default_alpha_schedule = LLAMA_PLATOS_ALPHA_SCHEDULE_POWER;
        } else if (sched_str == "linear") {
            bank->default_alpha_schedule = LLAMA_PLATOS_ALPHA_SCHEDULE_LINEAR;
        } else if (sched_str == "sigmoid") {
            bank->default_alpha_schedule = LLAMA_PLATOS_ALPHA_SCHEDULE_SIGMOID;
        } else {
            throw std::runtime_error(format("unsupported platos.alpha_schedule='%s'", sched_str.c_str()));
        }

        const std::string storage_str = gguf_req_string(bank->ctx_gguf, "platos.storage");
        if (storage_str == "int8") {
            bank->storage = LLAMA_PLATOS_STORAGE_INT8;
        } else if (storage_str == "int4") {
            bank->storage = LLAMA_PLATOS_STORAGE_INT4;
            bank->int4_group_size = gguf_req_u32(bank->ctx_gguf, "platos.int4_group_size");
            if (bank->int4_group_size < 2 || bank->int4_group_size > MAX_BANK_HIDDEN_SIZE ||
                (bank->int4_group_size % 2) != 0) {
                throw std::runtime_error(format("invalid platos.int4_group_size=%u", bank->int4_group_size));
            }
        } else if (storage_str == "fp16") {
            bank->storage = LLAMA_PLATOS_STORAGE_FP16;
        } else if (storage_str == "fp32") {
            bank->storage = LLAMA_PLATOS_STORAGE_FP32;
        } else {
            throw std::runtime_error(format("unsupported platos.storage='%s'", storage_str.c_str()));
        }

        const std::string locus_str = gguf_opt_string(bank->ctx_gguf, "platos.write_locus", "bundle");
        if (locus_str == "bundle") {
            bank->locus = LLAMA_PLATOS_LOCUS_BUNDLE;
        } else if (locus_str == "ffn_out") {
            bank->locus = LLAMA_PLATOS_LOCUS_FFN_OUT;
            if (model->arch != LLM_ARCH_QWEN4EXP) {
                throw std::runtime_error("platos.write_locus='ffn_out' is currently only supported on qwen4exp models");
            }
        } else {
            throw std::runtime_error(format("unsupported platos.write_locus='%s'", locus_str.c_str()));
        }

        const std::string span_str = gguf_opt_string(bank->ctx_gguf, "platos.patch_span", "last");
        if (span_str == "last") {
            bank->span = LLAMA_PLATOS_SPAN_LAST;
        } else if (span_str == "all") {
            bank->span = LLAMA_PLATOS_SPAN_ALL;
        } else {
            throw std::runtime_error(format("unsupported platos.patch_span='%s'", span_str.c_str()));
        }

        const auto & hparams = model->hparams;
        if (bank->recipient_layer < 1 || bank->recipient_layer > hparams.n_layer()) {
            throw std::runtime_error(format("platos.recipient_layer=%u out of [1, %u]",
                    bank->recipient_layer, hparams.n_layer()));
        }
        if (bank->recipient_layer == hparams.n_layer()) {
            LLAMA_LOG_WARN("%s: platos.recipient_layer=%u targets final layer; output cropping may skip injection\n",
                    __func__, bank->recipient_layer);
        }

        const uint64_t hc = std::max<uint64_t>(1u, hparams.dsv4_hc_mult);
        const uint64_t expected_d = (bank->locus == LLAMA_PLATOS_LOCUS_BUNDLE)
            ? ((uint64_t) hparams.n_embd * hc)
            : (uint64_t) hparams.n_embd;
        if (bank->hidden_size == 0 || bank->hidden_size > MAX_BANK_HIDDEN_SIZE ||
            (uint64_t) bank->hidden_size != expected_d) {
            throw std::runtime_error(format("platos.hidden_size=%u does not match model %s width %llu (n_embd=%u, hc=%llu)",
                    bank->hidden_size, locus_str.c_str(), (unsigned long long) expected_d,
                    hparams.n_embd, (unsigned long long) hc));
        }

        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            if (hparams.is_ple(il) && bank->recipient_layer <= il + 1) {
                LLAMA_LOG_WARN("%s: platos.recipient_layer=%u overlaps or precedes PLE layer %u\n",
                        __func__, bank->recipient_layer, il + 1);
            }
            if (il < model->layers.size() && model->layers[il].engram_kv != nullptr && bank->recipient_layer <= il + 1) {
                LLAMA_LOG_WARN("%s: platos.recipient_layer=%u overlaps or precedes Engram layer %u\n",
                        __func__, bank->recipient_layer, il + 1);
            }
        }

        // Read subjects array and optional v0.12.1 flags, then build iterative word trie
        const int64_t sid_key = gguf_find_key(bank->ctx_gguf, "platos.subjects");
        if (sid_key < 0 ||
            gguf_get_kv_type(bank->ctx_gguf, sid_key) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(bank->ctx_gguf, sid_key) != GGUF_TYPE_STRING) {
            throw std::runtime_error("platos bank missing or invalid string array 'platos.subjects'");
        }
        const size_t n_subj_raw = gguf_get_arr_n(bank->ctx_gguf, sid_key);
        if (n_subj_raw == 0 || n_subj_raw > MAX_BANK_SUBJECTS) {
            throw std::runtime_error(format("platos.subjects count %zu out of [1, %u]", n_subj_raw, MAX_BANK_SUBJECTS));
        }
        bank->n_subjects = (uint32_t) n_subj_raw;

        const uint8_t * subj_flags_ptr = nullptr;
        const int64_t sflags_id = gguf_find_key(bank->ctx_gguf, "platos.subject_flags");
        if (sflags_id >= 0) {
            if (gguf_get_kv_type(bank->ctx_gguf, sflags_id) != GGUF_TYPE_ARRAY ||
                gguf_get_arr_type(bank->ctx_gguf, sflags_id) != GGUF_TYPE_UINT8 ||
                gguf_get_arr_n(bank->ctx_gguf, sflags_id) != n_subj_raw) {
                throw std::runtime_error("platos.subject_flags must be a uint8 array matching platos.subjects length");
            }
            subj_flags_ptr = (const uint8_t *) gguf_get_arr_data(bank->ctx_gguf, sflags_id);
        }

        bank->trie.clear();
        bank->trie.emplace_back(); // root node 0
        for (uint32_t i = 0; i < bank->n_subjects; ++i) {
            const char * s = gguf_get_arr_str(bank->ctx_gguf, sid_key, i);
            if (s != nullptr) {
                const uint8_t fl = subj_flags_ptr ? subj_flags_ptr[i] : 0u;
                if (fl & LLAMA_PLATOS_ENTRY_SKIP_MATCH) {
                    continue;
                }
                const bool exact = subj_flags_ptr
                    ? ((fl & LLAMA_PLATOS_ENTRY_EXACT_CASE) != 0)
                    : fallback_needs_exact_case(norm_ws(s));
                trie_insert(bank->trie, bank->max_phrase_words, s, (int32_t) i, true, exact);
            }
        }

        // Optional aliases (must appear together if present)
        const int64_t akey_id = gguf_find_key(bank->ctx_gguf, "platos.alias_keys");
        const int64_t atgt_id = gguf_find_key(bank->ctx_gguf, "platos.alias_targets");
        size_t n_aliases = 0;
        if ((akey_id >= 0) != (atgt_id >= 0)) {
            throw std::runtime_error("platos bank has only one of platos.alias_keys / platos.alias_targets");
        }
        if (akey_id >= 0 && atgt_id >= 0) {
            if (gguf_get_kv_type(bank->ctx_gguf, akey_id) != GGUF_TYPE_ARRAY ||
                gguf_get_arr_type(bank->ctx_gguf, akey_id) != GGUF_TYPE_STRING ||
                gguf_get_kv_type(bank->ctx_gguf, atgt_id) != GGUF_TYPE_ARRAY ||
                gguf_get_arr_type(bank->ctx_gguf, atgt_id) != GGUF_TYPE_UINT32) {
                throw std::runtime_error("platos bank has invalid alias array types");
            }
            const size_t n_ak = gguf_get_arr_n(bank->ctx_gguf, akey_id);
            const size_t n_at = gguf_get_arr_n(bank->ctx_gguf, atgt_id);
            if (n_ak != n_at || n_ak > MAX_BANK_SUBJECTS) {
                throw std::runtime_error(format("platos alias array length mismatch (%zu vs %zu)", n_ak, n_at));
            }
            const uint8_t * aflags_ptr = nullptr;
            const int64_t aflags_id = gguf_find_key(bank->ctx_gguf, "platos.alias_flags");
            if (aflags_id >= 0) {
                if (gguf_get_kv_type(bank->ctx_gguf, aflags_id) != GGUF_TYPE_ARRAY ||
                    gguf_get_arr_type(bank->ctx_gguf, aflags_id) != GGUF_TYPE_UINT8 ||
                    gguf_get_arr_n(bank->ctx_gguf, aflags_id) != n_ak) {
                    throw std::runtime_error("platos.alias_flags must be a uint8 array matching platos.alias_keys length");
                }
                aflags_ptr = (const uint8_t *) gguf_get_arr_data(bank->ctx_gguf, aflags_id);
            }
            const uint8_t * tgts_bytes = (const uint8_t *) gguf_get_arr_data(bank->ctx_gguf, atgt_id);
            for (size_t i = 0; i < n_ak; ++i) {
                uint32_t tgt = 0;
                std::memcpy(&tgt, tgts_bytes + i * sizeof(uint32_t), sizeof(uint32_t));
                if (tgt >= bank->n_subjects) {
                    throw std::runtime_error(format("platos alias target %u >= n_subjects %u", tgt, bank->n_subjects));
                }
                const char * al = gguf_get_arr_str(bank->ctx_gguf, akey_id, i);
                if (al != nullptr) {
                    const uint8_t fl = aflags_ptr ? aflags_ptr[i] : 0u;
                    if (fl & LLAMA_PLATOS_ENTRY_SKIP_MATCH) {
                        continue;
                    }
                    const bool exact = aflags_ptr
                        ? ((fl & LLAMA_PLATOS_ENTRY_EXACT_CASE) != 0)
                        : fallback_needs_exact_case(norm_ws(al));
                    trie_insert(bank->trie, bank->max_phrase_words, al, (int32_t) tgt, false, exact);
                }
            }
            n_aliases = n_ak;
        }

        // Mmap file lazily in host RAM (prefetch=0 -> instant load, 0 MB GPU VRAM)
        bank->file = std::make_unique<llama_file>(path_bank, "rb");
        bank->mmap = std::make_unique<llama_mmap>(bank->file.get(), 0);

        size_t vec_bytes = 0;
        size_t scl_bytes = 0;
        switch (bank->storage) {
            case LLAMA_PLATOS_STORAGE_INT8:
                bank->vectors_ptr = gguf_tensor_ptr_checked(
                        bank->ctx_gguf, *bank->mmap, "platos.vectors",
                        GGML_TYPE_I8, bank->hidden_size, bank->n_subjects, vec_bytes);
                bank->vectors_row_bytes = (size_t) bank->hidden_size;
                bank->scales_ptr = gguf_tensor_ptr_checked(
                        bank->ctx_gguf, *bank->mmap, "platos.scales",
                        GGML_TYPE_F32, bank->n_subjects, 1, scl_bytes);
                bank->scales_row_bytes = sizeof(float);
                break;
            case LLAMA_PLATOS_STORAGE_INT4: {
                const uint64_t gs64 = bank->int4_group_size;
                const uint64_t ng64 = ((uint64_t) bank->hidden_size + gs64 - 1u) / gs64;
                const uint64_t pcols64 = (ng64 * gs64) / 2u;
                if (ng64 == 0 || ng64 > MAX_BANK_HIDDEN_SIZE || pcols64 > MAX_BANK_HIDDEN_SIZE) {
                    throw std::runtime_error("platos int4 geometry out of bounds");
                }
                bank->int4_n_groups = (uint32_t) ng64;
                bank->vectors_ptr = gguf_tensor_ptr_checked(
                        bank->ctx_gguf, *bank->mmap, "platos.vectors",
                        GGML_TYPE_I8, (int64_t) pcols64, bank->n_subjects, vec_bytes);
                bank->vectors_row_bytes = (size_t) pcols64;
                bank->scales_ptr = gguf_tensor_ptr_checked(
                        bank->ctx_gguf, *bank->mmap, "platos.scales",
                        GGML_TYPE_F16, (int64_t) ng64, bank->n_subjects, scl_bytes);
                bank->scales_row_bytes = (size_t) ng64 * sizeof(ggml_fp16_t);
                break;
            }
            case LLAMA_PLATOS_STORAGE_FP16:
                bank->vectors_ptr = gguf_tensor_ptr_checked(
                        bank->ctx_gguf, *bank->mmap, "platos.vectors",
                        GGML_TYPE_F16, bank->hidden_size, bank->n_subjects, vec_bytes);
                bank->vectors_row_bytes = (size_t) bank->hidden_size * sizeof(ggml_fp16_t);
                break;
            case LLAMA_PLATOS_STORAGE_FP32:
                bank->vectors_ptr = gguf_tensor_ptr_checked(
                        bank->ctx_gguf, *bank->mmap, "platos.vectors",
                        GGML_TYPE_F32, bank->hidden_size, bank->n_subjects, vec_bytes);
                bank->vectors_row_bytes = (size_t) bank->hidden_size * sizeof(float);
                break;
        }

        // Optional 1-pass InHookUncertaintyGate weights
        bank->has_gate = gguf_opt_bool(bank->ctx_gguf, "platos.has_gate", false);
        if (bank->has_gate) {
            bank->gate_bias = gguf_req_f32(bank->ctx_gguf, "platos.gate.bias");
            if (!std::isfinite(bank->gate_bias)) {
                throw std::runtime_error("platos.gate.bias must be finite");
            }
            size_t wl_bytes = 0, ws_bytes = 0;
            const uint8_t * wl_ptr = gguf_tensor_ptr_checked(
                    bank->ctx_gguf, *bank->mmap, "platos.gate.w_last",
                    GGML_TYPE_F32, bank->hidden_size, 1, wl_bytes);
            const uint8_t * ws_ptr = gguf_tensor_ptr_checked(
                    bank->ctx_gguf, *bank->mmap, "platos.gate.w_subj",
                    GGML_TYPE_F32, bank->hidden_size, 1, ws_bytes);
            bank->gate_w_last.resize(bank->hidden_size);
            bank->gate_w_subj.resize(bank->hidden_size);
            std::memcpy(bank->gate_w_last.data(), wl_ptr, wl_bytes);
            std::memcpy(bank->gate_w_subj.data(), ws_ptr, ws_bytes);
            for (uint32_t j = 0; j < bank->hidden_size; ++j) {
                if (!std::isfinite(bank->gate_w_last[j]) || !std::isfinite(bank->gate_w_subj[j])) {
                    throw std::runtime_error("platos gate weights must be finite");
                }
            }
        }

        LLAMA_LOG_INFO("%s: loaded '%s' (v%s, subjects=%u, aliases=%zu, layer=L%u, d=%u, storage=%s, locus=%s, span=%s, alpha=%.3f, sched=%s(gamma=%.2f), tiered_case=%s, gate=%s, mmap=%.2f MiB)\n",
                __func__, path_bank, bank->format_version.c_str(), bank->n_subjects, n_aliases, bank->recipient_layer, bank->hidden_size,
                storage_str.c_str(), locus_str.c_str(), span_str.c_str(), bank->default_alpha,
                sched_str.c_str(), bank->default_alpha_gamma, bank->default_tiered_case ? "on" : "off",
                bank->has_gate ? "on" : "off", (double) bank->mmap->size() / (1024.0 * 1024.0));

        return bank.release();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, err.what());
        return nullptr;
    }
}
