#include "nanoinfer.hpp"
#include "tokenizer.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace nanoinfer;

static std::string json_escape(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

int main(int argc, char** argv) {
    std::string model_path = "models/gpt2_fp32.bin";
    std::string tok_path = "models/gpt2_tokenizer.bin";
    std::string prompt = "The architecture of modern operating systems";
    std::string json_trace_path;
    std::string dump_logits_prompt;
    float temp = 0.8f;
    int top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    int max_tokens = 32;
    uint64_t seed = 42;
    bool use_int8 = false;
    bool use_kv_int8 = false;
    int opt_level = 2;
    bool bench_mode = false;
    bool mem_report = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--tokenizer" && i + 1 < argc) tok_path = argv[++i];
        else if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (arg == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
        else if (arg == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
        else if (arg == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
        else if (arg == "--min-p" && i + 1 < argc) min_p = std::stof(argv[++i]);
        else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (arg == "--opt" && i + 1 < argc) opt_level = std::stoi(argv[++i]);
        else if (arg == "--int8") use_int8 = true;
        else if (arg == "--kv-int8") use_kv_int8 = true;
        else if (arg == "--bench") bench_mode = true;
        else if (arg == "--mem-report") mem_report = true;
        else if (arg == "--json-trace" && i + 1 < argc) json_trace_path = argv[++i];
        else if (arg == "--dump-logits" && i + 1 < argc) dump_logits_prompt = argv[++i];
    }

    GPT2Tokenizer tok;
    tok.load(tok_path);

    GPT2Model model;
    model.opt_level = static_cast<OptLevel>(opt_level);
    model.load(model_path, use_int8 || bench_mode || mem_report);

    KVCache cache;
    cache.init(model.cfg, use_kv_int8);
    ScratchBuffers sb;
    sb.init(model.cfg);

    if (!dump_logits_prompt.empty()) {
        std::vector<int> ids = tok.encode(dump_logits_prompt);
        model.prefill(ids, cache, sb, use_int8);
        std::cout << "{\"tokens\":[";
        for (size_t i = 0; i < ids.size(); ++i) {
            std::cout << ids[i] << (i + 1 < ids.size() ? "," : "");
        }
        std::cout << "],\"logits\":[";
        for (int i = 0; i < model.cfg.vocab_size; ++i) {
            std::cout << std::setprecision(6) << sb.logits[i] << (i + 1 < model.cfg.vocab_size ? "," : "");
        }
        std::cout << "]}\n";
        return 0;
    }

    if (mem_report) {
        size_t fp32_b = model.fp32_model_bytes();
        size_t int8_b = model.int8_model_bytes();
        KVCache fp_kv, i8_kv;
        fp_kv.init(model.cfg, false);
        i8_kv.init(model.cfg, true);
        std::cout << "{\"fp32_model_mb\":" << std::fixed << std::setprecision(2) << (fp32_b / (1024.0 * 1024.0))
                  << ",\"int8_model_mb\":" << (int8_b / (1024.0 * 1024.0))
                  << ",\"kv_bytes_per_tok_fp32\":" << fp_kv.bytes_per_token()
                  << ",\"kv_bytes_per_tok_int8\":" << i8_kv.bytes_per_token()
                  << ",\"peak_rss_mb\":" << (get_peak_rss_bytes() / (1024.0 * 1024.0))
                  << "}\n";
        return 0;
    }

    if (bench_mode) {
        std::vector<int> prompt_ids = tok.encode(prompt);
        const int gen_n = max_tokens;
        std::cout << "{\n  \"opt_level\": " << opt_level
                  << ",\n  \"use_int8\": " << (use_int8 ? "true" : "false")
                  << ",\n  \"use_kv_int8\": " << (use_kv_int8 ? "true" : "false")
                  << ",\n  \"threads\": " << (opt_level == 2 ? model.num_threads : 1)
                  << ",\n  \"prompt_tokens\": " << prompt_ids.size()
                  << ",\n  \"gen_tokens\": " << gen_n;

        cache.reset();
        double prefill_ms = model.prefill(prompt_ids, cache, sb, use_int8);
        double prefill_tps = (prompt_ids.size() * 1000.0) / std::max(prefill_ms, 0.001);

        std::mt19937_64 rng(seed);
        auto t0 = std::chrono::steady_clock::now();
        int cur_pos = static_cast<int>(prompt_ids.size());
        std::vector<int> out_ids;
        for (int s = 0; s < gen_n; ++s) {
            auto sr = sample_logits(sb.logits, 0.0f, top_k, top_p, min_p, rng); // greedy for deterministic bench
            out_ids.push_back(sr.token);
            if (s + 1 < gen_n) {
                model.decode_step(sr.token, cur_pos++, cache, sb, use_int8, true);
            }
        }
        double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double decode_tps = (gen_n * 1000.0) / std::max(decode_ms, 0.001);

        std::cout << ",\n  \"prefill_ms\": " << std::fixed << std::setprecision(2) << prefill_ms
                  << ",\n  \"prefill_tok_s\": " << prefill_tps
                  << ",\n  \"decode_ms\": " << decode_ms
                  << ",\n  \"decode_tok_s\": " << decode_tps
                  << ",\n  \"peak_rss_mb\": " << (get_peak_rss_bytes() / (1024.0 * 1024.0))
                  << ",\n  \"text\": \"" << json_escape(tok.decode(out_ids)) << "\"\n}\n";
        return 0;
    }

    // Streaming CLI Generation
    std::vector<int> prompt_ids = tok.encode(prompt);
    double prefill_ms = model.prefill(prompt_ids, cache, sb, use_int8);
    double prefill_tps = (prompt_ids.size() * 1000.0) / std::max(prefill_ms, 0.001);

    std::cout << prompt << std::flush;
    std::mt19937_64 rng(seed);
    int cur_pos = static_cast<int>(prompt_ids.size());

    struct TraceStep {
        std::string token_text;
        float entropy;
        float top1;
        std::vector<std::pair<std::string, float>> top5;
    };
    std::vector<TraceStep> trace;

    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < max_tokens; ++s) {
        auto sr = sample_logits(sb.logits, temp, top_k, top_p, min_p, rng);
        std::string piece = tok.decode({sr.token});
        std::cout << piece << std::flush;

        if (!json_trace_path.empty()) {
            TraceStep ts{piece, sr.entropy_bits, sr.top1_prob, {}};
            for (auto& p : sr.top5) ts.top5.push_back({tok.decode({p.first}), p.second});
            trace.push_back(std::move(ts));
        }

        if (sr.token == 50256) break; // <|endoftext|>
        if (s + 1 < max_tokens) {
            model.decode_step(sr.token, cur_pos++, cache, sb, use_int8, true);
        }
    }
    double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double decode_tps = (max_tokens * 1000.0) / std::max(decode_ms, 0.001);

    std::cerr << "\n\n[NanoInfer] Prefill: " << prompt_ids.size() << " tok in " << std::fixed << std::setprecision(1)
              << prefill_ms << " ms (" << prefill_tps << " tok/s) | Decode: " << max_tokens << " tok in "
              << decode_ms << " ms (" << decode_tps << " tok/s) | Peak RSS: "
              << (get_peak_rss_bytes() / (1024.0 * 1024.0)) << " MB\n";

    if (!json_trace_path.empty()) {
        std::ofstream jf(json_trace_path);
        jf << "{\n  \"prompt\": \"" << json_escape(prompt) << "\",\n"
           << "  \"temp\": " << temp << ", \"top_k\": " << top_k << ", \"top_p\": " << top_p << ", \"min_p\": " << min_p << ",\n"
           << "  \"prefill_tok_s\": " << prefill_tps << ", \"decode_tok_s\": " << decode_tps << ",\n"
           << "  \"steps\": [\n";
        for (size_t i = 0; i < trace.size(); ++i) {
            jf << "    {\"token\": \"" << json_escape(trace[i].token_text)
               << "\", \"entropy\": " << trace[i].entropy
               << ", \"top1\": " << trace[i].top1 << ", \"top5\": [";
            for (size_t j = 0; j < trace[i].top5.size(); ++j) {
                jf << "{\"tok\":\"" << json_escape(trace[i].top5[j].first) << "\",\"p\":" << trace[i].top5[j].second << "}";
                if (j + 1 < trace[i].top5.size()) jf << ",";
            }
            jf << "]}";
            if (i + 1 < trace.size()) jf << ",";
            jf << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}
