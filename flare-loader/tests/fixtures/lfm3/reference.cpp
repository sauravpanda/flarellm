// Greedy decoding with the pinned llama.cpp: reference logits for Flare.
// Usage: reference MODEL IDS.txt OUT.json STEPS CONTEXT PROMPT_CHUNK f32|f16
#include "llama.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
int main(int argc, char ** argv) {
    if (argc != 8) return 1;
    const int steps = std::atoi(argv[4]), context = std::atoi(argv[5]), chunk = std::atoi(argv[6]);
    if (steps < 1 || context < 1 || chunk < 1) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = context;
    cp.n_threads = cp.n_threads_batch = 3;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = cp.type_v = std::string(argv[7]) == "f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    std::ifstream input(argv[2]);
    std::vector<llama_token> ids;
    for (int t; input >> t;) ids.push_back(t);
    for (size_t at = 0; at < ids.size(); at += chunk) {
        const int n = std::min<size_t>(chunk, ids.size() - at);
        if (llama_decode(ctx, llama_batch_get_one(ids.data() + at, n))) return 4;
    }
    const auto * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::ofstream out(argv[3]);
    out << std::setprecision(9) << "{\"steps\":[";
    for (int step = 0; step < steps; step++) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        llama_token token = std::max_element(logits, logits + n_vocab) - logits;
        out << (step ? "," : "") << "{\"token\":" << token << ",\"logits\":[";
        for (int i = 0; i < n_vocab; i++) out << (i ? "," : "") << logits[i];
        out << "]}";
        if (step + 1 == steps || llama_vocab_is_eog(vocab, token)) break;
        if (llama_decode(ctx, llama_batch_get_one(&token, 1))) return 5;
    }
    out << "]}";
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
