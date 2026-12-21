#pragma once

#include "llama.h"
#include "llama-batch.h"
#include "llama-mmap.h"

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_vocab;

static constexpr int32_t LLAMA_PLATOS_MAX_PATCHES = 32;

static constexpr uint8_t LLAMA_PLATOS_ENTRY_EXACT_CASE = 0x01;
static constexpr uint8_t LLAMA_PLATOS_ENTRY_SKIP_MATCH = 0x02;

enum llama_platos_storage {
    LLAMA_PLATOS_STORAGE_INT8 = 0,
    LLAMA_PLATOS_STORAGE_INT4 = 1,
    LLAMA_PLATOS_STORAGE_FP16 = 2,
    LLAMA_PLATOS_STORAGE_FP32 = 3,
};

enum llama_platos_locus {
    LLAMA_PLATOS_LOCUS_BUNDLE  = 0,
    LLAMA_PLATOS_LOCUS_FFN_OUT = 1,
};

enum llama_platos_span {
    LLAMA_PLATOS_SPAN_LAST = 0,
    LLAMA_PLATOS_SPAN_ALL  = 1,
};

struct llama_platos_match_result {
    int32_t n_patches = 0; // number of unique subjects matched in [1..LLAMA_PLATOS_MAX_PATCHES]
    std::vector<float>   deltas;         // [(MAX_PATCHES + 1) * hidden_size], row 0 = zeros
    std::vector<int32_t> token_ids;      // [n_tokens], 0 = untouched, 1..n_patches = slot
    std::vector<int32_t> gate_subj_pos;  // [MAX_PATCHES + 1], token index for each slot
    std::vector<int32_t> gate_last_pos;  // [MAX_PATCHES + 1], sequence last-token index for each slot
};

// Per-context rolling byte tail for chunked prefill across ubatches
struct llama_platos_seq_state {
    struct entry {
        std::string tail;
        llama_pos   next_pos        = 0;
        bool        valid           = false;
        bool        prev_was_output = false;
    };
    std::unordered_map<llama_seq_id, entry> seq_tails;

    void clear() { seq_tails.clear(); }
};

struct llama_adapter_platos {
    struct trie_node {
        std::unordered_map<std::string, uint32_t> children;
        int32_t     row_idx        = -1;
        bool        from_canonical = false;
        bool        exact_case     = false;
        std::string exact_surface;
    };

    uint32_t recipient_layer = 0; // 1-indexed (matches platos-key)
    uint32_t hidden_size     = 0;
    uint32_t n_subjects      = 0;
    uint32_t int4_group_size = 64;

    llama_platos_storage storage = LLAMA_PLATOS_STORAGE_INT8;
    llama_platos_locus   locus   = LLAMA_PLATOS_LOCUS_BUNDLE;
    llama_platos_span    span    = LLAMA_PLATOS_SPAN_LAST;

    float                       default_alpha          = 0.75f;
    float                       default_threshold      = 0.0f; // NaN means ungated
    llama_platos_alpha_schedule default_alpha_schedule = LLAMA_PLATOS_ALPHA_SCHEDULE_FIXED;
    float                       default_alpha_gamma    = 0.5f;
    bool                        default_tiered_case    = false;

    bool  has_gate  = false;
    float gate_bias = 0.0f;
    std::vector<float> gate_w_last; // [hidden_size]
    std::vector<float> gate_w_subj; // [hidden_size]

    std::string format_version;
    std::string donor_model;
    std::string recipient_model;

    // Host-mmap backing for platos.vectors and platos.scales (0 MB GPU VRAM)
    std::unique_ptr<llama_file> file;
    std::unique_ptr<llama_mmap> mmap;
    struct gguf_context * ctx_gguf = nullptr;

    const uint8_t * vectors_ptr = nullptr;
    size_t          vectors_row_bytes = 0;
    const uint8_t * scales_ptr  = nullptr;
    size_t          scales_row_bytes  = 0;
    uint32_t        int4_n_groups = 0;

    // Iterative word-level prefix trie over normalized subjects and aliases
    std::vector<trie_node> trie;
    uint32_t max_phrase_words = 1;

    llama_adapter_platos() = default;
    ~llama_adapter_platos();

    llama_adapter_platos(const llama_adapter_platos &) = delete;
    llama_adapter_platos & operator=(const llama_adapter_platos &) = delete;

    bool matches_layer(int il, llama_platos_locus check_locus) const {
        return locus == check_locus && recipient_layer >= 1 && il == (int) (recipient_layer - 1);
    }

    // Reconstruct a single subject delta row (scaled by scale_mult) into dst[hidden_size]
    void decode_row(uint32_t row_idx, float scale_mult, float * dst) const;

    // Match subjects in ubatch and populate deltas + per-token slot ids
    void match_ubatch(
            const llama_vocab & vocab,
            const llama_ubatch & ubatch,
            float alpha,
            llama_platos_seq_state * seq_state,
            llama_platos_match_result & out,
            bool tiered_case = false) const;
};

llama_adapter_platos * llama_adapter_platos_init_impl(
        const llama_model * model,
        const char * path_bank);
