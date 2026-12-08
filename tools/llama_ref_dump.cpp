#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

struct DebugCtx {
    std::string dir;
    int step = 0;
    bool enabled = false;
    std::unordered_set<std::string> wanted = {
        "model.input_embed", "hc_init", "ple_embd", "ple_gate-1", "ple_gated_value-1", "ple_conv_out-1",
        "hc_norm-0", "hc_inject-0", "hc_gate-0", "hc_mixed-0", "hc_combine-0",
        "linear_attn_qkvz-0", "beta_sigmoid-0", "gate-0", "conv_output_silu-0", "q_conv_predelta-0", "k_conv_predelta-0", "v_conv_predelta-0", "attn_output-0", "final_output-0", "linear_attn_out-0",
        "ffn_moe_logits-0", "ffn_moe_topk-0", "ffn_moe_out-0", "ffn_out-0", "l_last-0",
        "l_last-1", "l_last-2",
        "indexer_k_raw-3", "indexer_pool_k_new-3", "indexer_q-3", "indexer_score-3", "indexer_top_k-3",
        "Qcur-3", "Kcur-3", "Vcur-3", "kqv_out-3", "attn_output-3", "l_last-3",
        "l_last-39", "result_norm", "result_output"
    };
    std::unordered_map<std::string, int> counts;
};

static bool eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * ctx = static_cast<DebugCtx *>(user_data);
    if (!ctx || !ctx->enabled) {
        return true;
    }
    if (ask) {
        return ctx->wanted.count(t->name) > 0;
    }
    if (ctx->wanted.count(t->name) == 0) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32 && t->type != GGML_TYPE_F16) {
        return true;
    }
    size_t nb = ggml_nbytes(t);
    std::vector<uint8_t> buf(nb);
    if (ggml_backend_buffer_is_host(t->buffer)) {
        if (ggml_is_contiguous(t)) {
            std::memcpy(buf.data(), t->data, nb);
        } else {
            return true;
        }
    } else {
        ggml_backend_tensor_get(t, buf.data(), 0, nb);
    }
    std::string safe_name = t->name;
    for (char & c : safe_name) {
        if (c == '/' || c == '\\') c = '_';
    }
    int occ = ctx->counts[safe_name]++;
    std::string suffix = (occ == 0) ? "" : ("_occ" + std::to_string(occ));
    std::string out_path = ctx->dir + "/step" + std::to_string(ctx->step) + "_" + safe_name + suffix + ".bin";
    FILE * f = std::fopen(out_path.c_str(), "wb");
    if (f) {
        int32_t hdr[6] = {
            (int32_t)t->type,
            (int32_t)t->ne[0], (int32_t)t->ne[1], (int32_t)t->ne[2], (int32_t)t->ne[3],
            (int32_t)nb
        };
        std::fwrite(hdr, sizeof(int32_t), 6, f);
        std::fwrite(buf.data(), 1, nb, f);
        std::fclose(f);
    }
    return true;
}

static std::vector<int32_t> parse_tokens_csv(const std::string & s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

static void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt;
    std::string tokens_csv;
    std::string dump_logits_path;
    std::string dump_debug_dir;
    int n_predict = 0;
    int n_ctx = 4096;
    int n_batch = 512;
    int n_threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    std::string flash_attn = "off";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--n-predict" && i + 1 < argc) n_predict = std::stoi(argv[++i]);
        else if (a == "--n-ctx" && i + 1 < argc) n_ctx = std::stoi(argv[++i]);
        else if (a == "--n-batch" && i + 1 < argc) n_batch = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (a == "--flash-attn" && i + 1 < argc) flash_attn = argv[++i];
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--dump-debug-dir" && i + 1 < argc) dump_debug_dir = argv[++i];
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    if (model_path.empty() || (prompt.empty() && tokens_csv.empty())) {
        std::fprintf(stderr, "Usage: %s --model <gguf> (--prompt <text> | --tokens <csv>) [--n-predict N] [--n-ctx N] [--n-batch N] [--threads N] [--flash-attn off|on|auto] [--dump-logits path] [--dump-debug-dir dir]\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    auto t0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "Model loaded in %.2f s\n", std::chrono::duration<double>(t1 - t0).count());

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> tokens;
    if (!tokens_csv.empty()) {
        tokens = parse_tokens_csv(tokens_csv);
    } else {
        int n = -llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), nullptr, 0, false, true);
        tokens.resize(n);
        if (llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), tokens.data(), (int)tokens.size(), false, true) < 0) {
            std::fprintf(stderr, "Tokenization failed\n");
            return 1;
        }
    }

    std::printf("INPUT_TOKENS (%zu):", tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::printf("%s%d", i == 0 ? " " : ",", tokens[i]);
    }
    std::printf("\n");

    DebugCtx dbg;
    if (!dump_debug_dir.empty()) {
        fs::create_directories(dump_debug_dir);
        dbg.dir = dump_debug_dir;
        dbg.enabled = true;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = std::max<uint32_t>(n_ctx, (uint32_t)(tokens.size() + n_predict + 16));
    cparams.n_batch = std::min<uint32_t>(n_batch, cparams.n_ctx);
    cparams.n_ubatch = cparams.n_batch;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.no_perf = false;
    if (flash_attn == "off") cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    else if (flash_attn == "on") cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    else cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;

    if (dbg.enabled) {
        cparams.cb_eval = eval_cb;
        cparams.cb_eval_user_data = &dbg;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to init context\n");
        return 1;
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    // Prefill in chunks of n_batch
    int n_pos = 0;
    auto tp0 = std::chrono::steady_clock::now();
    for (size_t off = 0; off < tokens.size(); off += cparams.n_batch) {
        int32_t chunk = (int32_t)std::min<size_t>(cparams.n_batch, tokens.size() - off);
        batch_set_tokens(batch, tokens.data() + off, chunk, n_pos);
        // Only want logits on the very last chunk
        if (off + chunk < tokens.size()) {
            llama_batch_ext_set_output_logits(batch, chunk - 1, false);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::fprintf(stderr, "llama_process failed during prefill at off=%zu\n", off);
            return 1;
        }
        n_pos += chunk;
        dbg.step++;
    }
    auto tp1 = std::chrono::steady_clock::now();
    double prefill_s = std::chrono::duration<double>(tp1 - tp0).count();
    std::fprintf(stderr, "Prefill %zu tokens in %.3f s (%.2f tok/s)\n", tokens.size(), prefill_s, tokens.size() / prefill_s);

    std::vector<float> last_logits(n_vocab);
    auto record_and_print_step = [&](int step_idx) -> llama_token {
        const float * logits = llama_get_logits_ith(ctx, -1);
        std::memcpy(last_logits.data(), logits, sizeof(float) * n_vocab);
        struct Cand { int32_t id; float val; };
        std::vector<Cand> top(5, {-1, -1e30f});
        for (int32_t id = 0; id < n_vocab; ++id) {
            float v = logits[id];
            if (v > top[4].val) {
                top[4] = {id, v};
                for (int k = 4; k > 0 && top[k].val > top[k - 1].val; --k) {
                    std::swap(top[k], top[k - 1]);
                }
            }
        }
        std::printf("STEP %d TOP5:", step_idx);
        for (int k = 0; k < 5; ++k) {
            char piece[64] = {0};
            int pn = llama_token_to_piece(vocab, top[k].id, piece, sizeof(piece) - 1, 0, true);
            std::string ps = pn > 0 ? std::string(piece, pn) : "";
            for (char & c : ps) if (c == '\n') c = ' ';
            std::printf(" %d(%.5f:\"%s\")", top[k].id, top[k].val, ps.c_str());
        }
        std::printf("\n");
        return top[0].id;
    };

    llama_token next_tok = record_and_print_step(0);
    std::vector<llama_token> gen_tokens;

    auto td0 = std::chrono::steady_clock::now();
    for (int g = 0; g < n_predict; ++g) {
        gen_tokens.push_back(next_tok);
        batch_set_tokens(batch, &next_tok, 1, n_pos);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::fprintf(stderr, "llama_process failed during decode step %d\n", g);
            return 1;
        }
        n_pos += 1;
        dbg.step++;
        next_tok = record_and_print_step(g + 1);
    }
    auto td1 = std::chrono::steady_clock::now();
    if (n_predict > 0) {
        double dec_s = std::chrono::duration<double>(td1 - td0).count();
        std::fprintf(stderr, "Decode %d tokens in %.3f s (%.2f tok/s)\n", n_predict, dec_s, n_predict / dec_s);
        std::printf("GENERATED_TOKENS:");
        for (size_t i = 0; i < gen_tokens.size(); ++i) {
            std::printf("%s%d", i == 0 ? " " : ",", gen_tokens[i]);
        }
        std::printf("\nGENERATED_TEXT: ");
        for (auto id : gen_tokens) {
            char piece[128] = {0};
            int pn = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
            if (pn > 0) std::fwrite(piece, 1, pn, stdout);
        }
        std::printf("\n");
    }

    if (!dump_logits_path.empty()) {
        FILE * f = std::fopen(dump_logits_path.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "Failed to open %s for writing\n", dump_logits_path.c_str());
            return 1;
        }
        std::fwrite(last_logits.data(), sizeof(float), n_vocab, f);
        std::fclose(f);
        std::fprintf(stderr, "Dumped %d logits to %s\n", n_vocab, dump_logits_path.c_str());
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
