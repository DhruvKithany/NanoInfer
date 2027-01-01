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
    std::string machine_label = "unspecified";
    std::string model_name = "GPT-2 small (124M)";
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
        else if (arg == "--machine" && i + 1 < argc) machine_label = argv[++i];
        else if (arg == "--model-name" && i + 1 < argc) model_name = argv[++i];
    }

    GPT2Tokenizer tok;
    tok.load(tok_path);

    GPT2Model model;
    model.opt_level = static_cast<OptLevel>(opt_level);
    model.load(model_path, use_int8 || mem_report, use_int8 || mem_report);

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
        int cur_pos = static_cast<int>(prompt_ids.size());
        std::vector<int> out_ids;
        out_ids.reserve(std::max(0, gen_n));
        int decode_steps = 0;

        // First token is sampled from the logits already produced by prefill().
        // Only subsequent tokens run decode_step(), so time those exact decode_steps.
        if (gen_n > 0) {
            sample_logits_into(sb.logits, 0.0f, top_k, top_p, min_p, rng, sb.sample_items, sb.sample_res);
            out_ids.push_back(sb.sample_res.token);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 1; s < gen_n; ++s) {
            model.decode_step(out_ids.back(), cur_pos++, cache, sb, use_int8, true);
            sample_logits_into(sb.logits, 0.0f, top_k, top_p, min_p, rng, sb.sample_items, sb.sample_res);
            out_ids.push_back(sb.sample_res.token);
            ++decode_steps;
        }
        double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double decode_tps = (decode_steps > 0) ? (decode_steps * 1000.0) / std::max(decode_ms, 0.001) : 0.0;

        std::cout << ",\n  \"decode_steps\": " << decode_steps
                  << ",\n  \"prefill_ms\": " << std::fixed << std::setprecision(2) << prefill_ms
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
        int token_id;
        float entropy;
        float top1;
        float sampled_p;
        int sampled_rank;
        std::vector<std::pair<std::string, float>> top5;
    };
    std::vector<TraceStep> trace;
    int decoded_count = 0;
    int decode_steps = 0;

    auto record_step = [&](const SampleResult& sr, const std::string& piece) {
        if (!json_trace_path.empty()) {
            TraceStep ts{piece, sr.token, sr.entropy_bits, sr.top1_prob, sr.sampled_prob, sr.sampled_rank, {}};
            for (auto& p : sr.top5) ts.top5.push_back({tok.decode({p.first}), p.second});
            trace.push_back(std::move(ts));
        }
    };

    // Sample token 0 from prefill logits before starting the decode_step timer
    int last_tok = 0;
    if (max_tokens > 0) {
        sample_logits_into(sb.logits, temp, top_k, top_p, min_p, rng, sb.sample_items, sb.sample_res);
        std::string piece = tok.decode({sb.sample_res.token});
        std::cout << piece << std::flush;
        ++decoded_count;
        last_tok = sb.sample_res.token;
        record_step(sb.sample_res, piece);
    }

    auto t0 = std::chrono::steady_clock::now();
    if (last_tok != 50256) {
        for (int s = 1; s < max_tokens; ++s) {
            model.decode_step(last_tok, cur_pos++, cache, sb, use_int8, true);
            ++decode_steps;
            sample_logits_into(sb.logits, temp, top_k, top_p, min_p, rng, sb.sample_items, sb.sample_res);
            std::string piece = tok.decode({sb.sample_res.token});
            std::cout << piece << std::flush;
            ++decoded_count;
            last_tok = sb.sample_res.token;
            record_step(sb.sample_res, piece);
            if (last_tok == 50256) break; // <|endoftext|>
        }
    }
    double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double decode_tps = (decode_steps > 0) ? (decode_steps * 1000.0) / std::max(decode_ms, 0.001) : 0.0;
    double peak_rss_mb = get_peak_rss_bytes() / (1024.0 * 1024.0);
    int active_threads = (opt_level == 2 ? model.num_threads : 1);
    std::string kernel_label;
    if (use_int8 && use_kv_int8) kernel_label = "AVX2 + OpenMP Q8_0 + KV-INT8";
    else if (use_int8) kernel_label = "AVX2 + OpenMP Q8_0 GEMM";
    else if (opt_level == 2) kernel_label = "AVX2 + OpenMP FP32";
    else if (opt_level == 1) kernel_label = "AVX2 FMA FP32";
    else kernel_label = "Scalar FP32";

    std::cerr << "\n\n[NanoInfer] Prefill: " << prompt_ids.size() << " tok in " << std::fixed << std::setprecision(1)
              << prefill_ms << " ms (" << prefill_tps << " tok/s) | Decode: " << decode_steps << " steps (" << decoded_count << " gen tok) in "
              << decode_ms << " ms (" << decode_tps << " tok/s) | Peak RSS: "
              << peak_rss_mb << " MB\n";

    if (!json_trace_path.empty()) {
        std::ofstream jf(json_trace_path);
        float dist_temp = (temp <= 1e-5f) ? 1.0f : temp;
        jf << "{\n"
           << "  \"schema_version\": 2,\n"
           << "  \"mode\": \"recorded\",\n"
           << "  \"model\": \"" << json_escape(model_name) << "\",\n"
           << "  \"kernel\": \"" << json_escape(kernel_label) << "\",\n"
           << "  \"opt_level\": " << opt_level << ",\n"
           << "  \"use_int8\": " << (use_int8 ? "true" : "false") << ",\n"
           << "  \"use_kv_int8\": " << (use_kv_int8 ? "true" : "false") << ",\n"
           << "  \"threads\": " << active_threads << ",\n"
           << "  \"machine\": \"" << json_escape(machine_label) << "\",\n"
           << "  \"seed\": " << seed << ",\n"
           << "  \"prompt\": \"" << json_escape(prompt) << "\",\n"
           << "  \"prompt_tokens\": " << prompt_ids.size() << ",\n"
           << "  \"gen_tokens\": " << decoded_count << ",\n"
           << "  \"decode_steps\": " << decode_steps << ",\n"
           << "  \"temp\": " << temp << ", \"dist_temp\": " << dist_temp
           << ", \"top_k\": " << top_k << ", \"top_p\": " << top_p << ", \"min_p\": " << min_p << ",\n"
           << "  \"prefill_ms\": " << prefill_ms << ", \"prefill_tok_s\": " << prefill_tps << ",\n"
           << "  \"decode_ms\": " << decode_ms << ", \"decode_tok_s\": " << decode_tps << ",\n"
           << "  \"peak_rss_mb\": " << std::fixed << std::setprecision(2) << peak_rss_mb << ",\n"
           << std::defaultfloat << std::setprecision(6)
           << "  \"steps\": [\n";
        for (size_t i = 0; i < trace.size(); ++i) {
            jf << "    {\"token\": \"" << json_escape(trace[i].token_text)
               << "\", \"token_id\": " << trace[i].token_id
               << ", \"entropy\": " << trace[i].entropy
               << ", \"top1\": " << trace[i].top1
               << ", \"sampled_p\": " << trace[i].sampled_p
               << ", \"sampled_rank\": " << trace[i].sampled_rank
               << ", \"top5\": [";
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
