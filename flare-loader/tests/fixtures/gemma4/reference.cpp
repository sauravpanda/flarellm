// Greedy reference logits. Usage: reference MODEL IDS OUTPUT CONTEXT STEPS
#include "llama.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <vector>
int main(int argc, char** argv) {
    if (argc != 6) return 1;
    const int context = std::atoi(argv[4]), steps = std::atoi(argv[5]);
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    auto* model = llama_model_load_from_file(argv[1], mp); if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = context; cp.n_batch = context; cp.n_ubatch = context;
    cp.n_threads = 4; cp.n_threads_batch = 4;
    // Flare keeps f32 keys and values; f16 ones would only add rounding noise.
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto* ctx = llama_init_from_model(model, cp); if (!ctx) return 3;
    std::ifstream input(argv[2]); std::vector<llama_token> ids; int t; while (input >> t) ids.push_back(t);
    if (llama_decode(ctx, llama_batch_get_one(ids.data(), ids.size()))) return 4;
    auto* vocab = llama_model_get_vocab(model);
    const int size = llama_vocab_n_tokens(vocab);
    std::ofstream out(argv[3]); out << std::setprecision(9) << "{\"steps\":[";
    for (int step = 0; step < steps; step++) {
        auto* logits = llama_get_logits_ith(ctx, -1);
        llama_token token = std::max_element(logits, logits + size) - logits;
        if (step) out << ",";
        out << "{\"token\":" << token << ",\"logits\":[";
        for (int i = 0; i < size; i++) { if (i) out << ","; out << logits[i]; }
        out << "]}";
        if (llama_vocab_is_eog(vocab, token)) break;
        if (step + 1 < steps && llama_decode(ctx, llama_batch_get_one(&token, 1))) return 5;
    }
    out << "]}";
    llama_free(ctx); llama_model_free(model); llama_backend_free();
}
