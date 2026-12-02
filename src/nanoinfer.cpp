// NanoInfer — From-Scratch C++20 Transformer Inference & Quantization Engine
// Implements:
//   - GPT-style Decoder Transformer (Pre-LayerNorm, Multi-Head Causal Attention, GELU MLP)
//   - Naive O(T^2) Recompute vs. O(T) Incremental KV-Cache Decoding
//   - Symmetric Per-Channel INT8 Weight Quantization (~4x weight memory compression)
//   - Sampling Suite: Temperature, Top-K, Top-P (Nucleus), Min-P, Shannon Entropy Telemetry

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace nanoinfer {

struct Config {
    int vocab_size = 512;
    int max_seq_len = 512;
    int n_layer = 4;
    int n_head = 4;
    int d_model = 128;
    int d_ff = 512; // 4 * d_model
};

// Deterministic PRNG for reproducible weight initialization
static inline float rand_normal(uint64_t& state, float std = 0.02f) {
    auto next_u32 = [&state]() -> uint32_t {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
    };
    float u1 = (next_u32() + 1.0f) / 4294967297.0f;
    float u2 = (next_u32() + 1.0f) / 4294967297.0f;
    return std * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307f * u2);
}

struct QuantLinear {
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> w_fp32;     // [out_dim x in_dim]
    std::vector<int8_t> w_int8;    // [out_dim x in_dim]
    std::vector<float> scales;     // [out_dim] per-channel symmetric scale
    std::vector<float> bias;       // [out_dim]

    void init(int in_d, int out_d, uint64_t& seed) {
        in_dim = in_d;
        out_dim = out_d;
        w_fp32.resize(static_cast<size_t>(out_d) * in_d);
        w_int8.resize(static_cast<size_t>(out_d) * in_d);
        scales.resize(out_d);
        bias.assign(out_d, 0.0f);

        for (size_t i = 0; i < w_fp32.size(); ++i) {
            w_fp32[i] = rand_normal(seed, 0.04f);
        }
        quantize_per_channel();
    }

    void quantize_per_channel() {
        for (int o = 0; o < out_dim; ++o) {
            const float* row = &w_fp32[static_cast<size_t>(o) * in_dim];
            float max_abs = 0.0f;
            for (int i = 0; i < in_dim; ++i) {
                max_abs = std::max(max_abs, std::abs(row[i]));
            }
            float s = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
            scales[o] = s;
            float inv_s = 1.0f / s;
            int8_t* qrow = &w_int8[static_cast<size_t>(o) * in_dim];
            for (int i = 0; i < in_dim; ++i) {
                int q = static_cast<int>(std::round(row[i] * inv_s));
                qrow[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
        }
    }

    void forward_fp32(const float* x, float* y) const {
        for (int o = 0; o < out_dim; ++o) {
            const float* row = &w_fp32[static_cast<size_t>(o) * in_dim];
            float sum = bias[o];
            for (int i = 0; i < in_dim; ++i) sum += row[i] * x[i];
            y[o] = sum;
        }
    }

    void forward_int8(const float* x, float* y) const {
        for (int o = 0; o < out_dim; ++o) {
            const int8_t* qrow = &w_int8[static_cast<size_t>(o) * in_dim];
            float sum = 0.0f;
            for (int i = 0; i < in_dim; ++i) sum += static_cast<float>(qrow[i]) * x[i];
            y[o] = sum * scales[o] + bias[o];
        }
    }

    size_t fp32_bytes() const { return (w_fp32.size() + bias.size()) * sizeof(float); }
    size_t int8_bytes() const { return w_int8.size() * sizeof(int8_t) + (scales.size() + bias.size()) * sizeof(float); }
};

struct LayerNorm {
    int dim = 0;
    std::vector<float> gamma;
    std::vector<float> beta;

    void init(int d) {
        dim = d;
        gamma.assign(d, 1.0f);
        beta.assign(d, 0.0f);
    }

    void forward(const float* x, float* y) const {
        float mean = 0.0f;
        for (int i = 0; i < dim; ++i) mean += x[i];
        mean /= static_cast<float>(dim);

        float var = 0.0f;
        for (int i = 0; i < dim; ++i) {
            float d = x[i] - mean;
            var += d * d;
        }
        var /= static_cast<float>(dim);
        float inv_std = 1.0f / std::sqrt(var + 1e-5f);
        for (int i = 0; i < dim; ++i) {
            y[i] = gamma[i] * ((x[i] - mean) * inv_std) + beta[i];
        }
    }
};

struct TransformerBlock {
    LayerNorm ln1, ln2;
    QuantLinear wq, wk, wv, wo;
    QuantLinear fc1, fc2;
};

struct KVCache {
    // [n_layer][max_seq_len * d_model]
    std::vector<std::vector<float>> k;
    std::vector<std::vector<float>> v;
    int len = 0;

    void init(const Config& cfg) {
        k.assign(cfg.n_layer, std::vector<float>(static_cast<size_t>(cfg.max_seq_len) * cfg.d_model, 0.0f));
        v.assign(cfg.n_layer, std::vector<float>(static_cast<size_t>(cfg.max_seq_len) * cfg.d_model, 0.0f));
        len = 0;
    }
    void reset() { len = 0; }
};

static inline float gelu(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}

class GPTModel {
public:
    Config cfg;
    std::vector<float> wte; // [vocab_size x d_model]
    std::vector<float> wpe; // [max_seq_len x d_model]
    std::vector<TransformerBlock> blocks;
    LayerNorm ln_f;
    QuantLinear lm_head;

    explicit GPTModel(Config c = Config{}) : cfg(c) {
        uint64_t seed = 0x123456789ABCDEF0ULL;
        wte.resize(static_cast<size_t>(cfg.vocab_size) * cfg.d_model);
        wpe.resize(static_cast<size_t>(cfg.max_seq_len) * cfg.d_model);
        for (float& v : wte) v = rand_normal(seed, 0.02f);
        for (float& v : wpe) v = rand_normal(seed, 0.02f);

        blocks.resize(cfg.n_layer);
        for (int l = 0; l < cfg.n_layer; ++l) {
            auto& b = blocks[l];
            b.ln1.init(cfg.d_model);
            b.ln2.init(cfg.d_model);
            b.wq.init(cfg.d_model, cfg.d_model, seed);
            b.wk.init(cfg.d_model, cfg.d_model, seed);
            b.wv.init(cfg.d_model, cfg.d_model, seed);
            b.wo.init(cfg.d_model, cfg.d_model, seed);
            b.fc1.init(cfg.d_model, cfg.d_ff, seed);
            b.fc2.init(cfg.d_ff, cfg.d_model, seed);
        }
        ln_f.init(cfg.d_model);
        lm_head.init(cfg.d_model, cfg.vocab_size, seed);
    }

    size_t total_fp32_bytes() const {
        size_t total = (wte.size() + wpe.size()) * sizeof(float) + lm_head.fp32_bytes();
        for (const auto& b : blocks) {
            total += b.wq.fp32_bytes() + b.wk.fp32_bytes() + b.wv.fp32_bytes() + b.wo.fp32_bytes();
            total += b.fc1.fp32_bytes() + b.fc2.fp32_bytes();
        }
        return total;
    }

    size_t total_int8_bytes() const {
        size_t total = (wte.size() + wpe.size()) * sizeof(float) + lm_head.int8_bytes();
        for (const auto& b : blocks) {
            total += b.wq.int8_bytes() + b.wk.int8_bytes() + b.wv.int8_bytes() + b.wo.int8_bytes();
            total += b.fc1.int8_bytes() + b.fc2.int8_bytes();
        }
        return total;
    }

    // Incremental single-token forward pass using KV-Cache
    void forward_step_kv(int token_id, int pos, KVCache& cache, bool use_int8, std::vector<float>& logits) const {
        const int D = cfg.d_model;
        const int H = cfg.n_head;
        const int HD = D / H;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

        std::vector<float> x(D), xn(D), q(D), attn_out(D), proj(D), ff_hid(cfg.d_ff), ff_out(D);
        for (int i = 0; i < D; ++i) {
            x[i] = wte[static_cast<size_t>(token_id) * D + i] + wpe[static_cast<size_t>(pos) * D + i];
        }

        std::vector<float> scores(pos + 1);
        for (int l = 0; l < cfg.n_layer; ++l) {
            const auto& b = blocks[l];
            b.ln1.forward(x.data(), xn.data());

            float* k_dst = &cache.k[l][static_cast<size_t>(pos) * D];
            float* v_dst = &cache.v[l][static_cast<size_t>(pos) * D];
            if (use_int8) {
                b.wq.forward_int8(xn.data(), q.data());
                b.wk.forward_int8(xn.data(), k_dst);
                b.wv.forward_int8(xn.data(), v_dst);
            } else {
                b.wq.forward_fp32(xn.data(), q.data());
                b.wk.forward_fp32(xn.data(), k_dst);
                b.wv.forward_fp32(xn.data(), v_dst);
            }

            std::fill(attn_out.begin(), attn_out.end(), 0.0f);
            for (int h = 0; h < H; ++h) {
                const int off = h * HD;
                float max_s = -1e30f;
                for (int t = 0; t <= pos; ++t) {
                    const float* kt = &cache.k[l][static_cast<size_t>(t) * D + off];
                    float dot = 0.0f;
                    for (int i = 0; i < HD; ++i) dot += q[off + i] * kt[i];
                    scores[t] = dot * inv_sqrt_hd;
                    max_s = std::max(max_s, scores[t]);
                }
                float sum_e = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    scores[t] = std::exp(scores[t] - max_s);
                    sum_e += scores[t];
                }
                float inv_sum = 1.0f / sum_e;
                for (int t = 0; t <= pos; ++t) {
                    float w = scores[t] * inv_sum;
                    const float* vt = &cache.v[l][static_cast<size_t>(t) * D + off];
                    for (int i = 0; i < HD; ++i) attn_out[off + i] += w * vt[i];
                }
            }

            if (use_int8) b.wo.forward_int8(attn_out.data(), proj.data());
            else b.wo.forward_fp32(attn_out.data(), proj.data());
            for (int i = 0; i < D; ++i) x[i] += proj[i];

            b.ln2.forward(x.data(), xn.data());
            if (use_int8) b.fc1.forward_int8(xn.data(), ff_hid.data());
            else b.fc1.forward_fp32(xn.data(), ff_hid.data());
            for (int i = 0; i < cfg.d_ff; ++i) ff_hid[i] = gelu(ff_hid[i]);
            if (use_int8) b.fc2.forward_int8(ff_hid.data(), ff_out.data());
            else b.fc2.forward_fp32(ff_hid.data(), ff_out.data());
            for (int i = 0; i < D; ++i) x[i] += ff_out[i];
        }

        cache.len = pos + 1;
        b_ln_f_and_head:
        ln_f.forward(x.data(), xn.data());
        logits.resize(cfg.vocab_size);
        if (use_int8) lm_head.forward_int8(xn.data(), logits.data());
        else lm_head.forward_fp32(xn.data(), logits.data());
    }

    // Naive full-sequence recompute (no KV-cache) for baseline comparison & verification
    void forward_naive_full(const std::vector<int>& tokens, std::vector<float>& last_logits) const {
        const int T = static_cast<int>(tokens.size());
        const int D = cfg.d_model;
        const int H = cfg.n_head;
        const int HD = D / H;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

        std::vector<float> X(static_cast<size_t>(T) * D);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < D; ++i) {
                X[static_cast<size_t>(t) * D + i] =
                    wte[static_cast<size_t>(tokens[t]) * D + i] + wpe[static_cast<size_t>(t) * D + i];
            }
        }

        std::vector<float> Xn(static_cast<size_t>(T) * D);
        std::vector<float> Q(static_cast<size_t>(T) * D), K(static_cast<size_t>(T) * D), V(static_cast<size_t>(T) * D);
        std::vector<float> Attn(static_cast<size_t>(T) * D), Proj(D), ff_hid(cfg.d_ff), ff_out(D);
        std::vector<float> scores(T);

        for (int l = 0; l < cfg.n_layer; ++l) {
            const auto& b = blocks[l];
            for (int t = 0; t < T; ++t) {
                b.ln1.forward(&X[static_cast<size_t>(t) * D], &Xn[static_cast<size_t>(t) * D]);
                b.wq.forward_fp32(&Xn[static_cast<size_t>(t) * D], &Q[static_cast<size_t>(t) * D]);
                b.wk.forward_fp32(&Xn[static_cast<size_t>(t) * D], &K[static_cast<size_t>(t) * D]);
                b.wv.forward_fp32(&Xn[static_cast<size_t>(t) * D], &V[static_cast<size_t>(t) * D]);
            }

            std::fill(Attn.begin(), Attn.end(), 0.0f);
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < H; ++h) {
                    const int off = h * HD;
                    const float* qt = &Q[static_cast<size_t>(t) * D + off];
                    float max_s = -1e30f;
                    for (int s = 0; s <= t; ++s) {
                        const float* ks = &K[static_cast<size_t>(s) * D + off];
                        float dot = 0.0f;
                        for (int i = 0; i < HD; ++i) dot += qt[i] * ks[i];
                        scores[s] = dot * inv_sqrt_hd;
                        max_s = std::max(max_s, scores[s]);
                    }
                    float sum_e = 0.0f;
                    for (int s = 0; s <= t; ++s) {
                        scores[s] = std::exp(scores[s] - max_s);
                        sum_e += scores[s];
                    }
                    float inv_sum = 1.0f / sum_e;
                    float* out_t = &Attn[static_cast<size_t>(t) * D + off];
                    for (int s = 0; s <= t; ++s) {
                        float w = scores[s] * inv_sum;
                        const float* vs = &V[static_cast<size_t>(s) * D + off];
                        for (int i = 0; i < HD; ++i) out_t[i] += w * vs[i];
                    }
                }
            }

            for (int t = 0; t < T; ++t) {
                b.wo.forward_fp32(&Attn[static_cast<size_t>(t) * D], Proj.data());
                for (int i = 0; i < D; ++i) X[static_cast<size_t>(t) * D + i] += Proj[i];
                b.ln2.forward(&X[static_cast<size_t>(t) * D], &Xn[static_cast<size_t>(t) * D]);
                b.fc1.forward_fp32(&Xn[static_cast<size_t>(t) * D], ff_hid.data());
                for (int i = 0; i < cfg.d_ff; ++i) ff_hid[i] = gelu(ff_hid[i]);
                b.fc2.forward_fp32(ff_hid.data(), ff_out.data());
                for (int i = 0; i < D; ++i) X[static_cast<size_t>(t) * D + i] += ff_out[i];
            }
        }

        std::vector<float> xn_last(D);
        ln_f.forward(&X[static_cast<size_t>(T - 1) * D], xn_last.data());
        last_logits.resize(cfg.vocab_size);
        lm_head.forward_fp32(xn_last.data(), last_logits.data());
    }
};

struct SampleResult {
    int token = 0;
    float entropy_bits = 0.0f;
    float top1_prob = 0.0f;
};

SampleResult sample_logits(const std::vector<float>& logits, float temp, int top_k, float top_p, float min_p, uint64_t& rng) {
    const int V = static_cast<int>(logits.size());
    if (temp <= 1e-5f) {
        int best = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        return {best, 0.0f, 1.0f};
    }

    std::vector<std::pair<float, int>> items(V);
    float max_l = -1e30f;
    for (int i = 0; i < V; ++i) {
        float val = logits[i] / temp;
        items[i] = {val, i};
        max_l = std::max(max_l, val);
    }

    std::vector<float> probs(V);
    float sum_e = 0.0f;
    for (int i = 0; i < V; ++i) {
        probs[i] = std::exp(items[i].first - max_l);
        sum_e += probs[i];
    }
    float entropy = 0.0f;
    for (int i = 0; i < V; ++i) {
        probs[i] /= sum_e;
        items[i].first = probs[i];
        if (probs[i] > 1e-12f) entropy -= probs[i] * std::log2(probs[i]);
    }

    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float top1 = items[0].first;

    int limit = (top_k > 0 && top_k < V) ? top_k : V;
    float min_thresh = min_p * top1;
    float cum = 0.0f;
    int keep = 0;
    for (int i = 0; i < limit; ++i) {
        if (items[i].first < min_thresh && i > 0) break;
        cum += items[i].first;
        keep = i + 1;
        if (top_p < 1.0f && cum >= top_p) break;
    }

    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    float r = static_cast<float>((rng >> 32) / 4294967296.0) * cum;
    float acc = 0.0f;
    int chosen = items[0].second;
    for (int i = 0; i < keep; ++i) {
        acc += items[i].first;
        if (acc >= r) {
            chosen = items[i].second;
            break;
        }
    }
    return {chosen, entropy, top1};
}

} // namespace nanoinfer

int main(int argc, char** argv) {
    using namespace nanoinfer;
    Config cfg;
    GPTModel model(cfg);

    if (argc >= 2 && std::string(argv[1]) == "--verify") {
        std::vector<int> prompt = {12, 45, 78, 103, 211, 8, 99, 14};
        std::vector<float> naive_logits, kv_fp32_logits, kv_int8_logits;

        model.forward_naive_full(prompt, naive_logits);

        KVCache cache;
        cache.init(cfg);
        for (size_t i = 0; i < prompt.size(); ++i) {
            model.forward_step_kv(prompt[i], static_cast<int>(i), cache, false, kv_fp32_logits);
        }

        cache.reset();
        for (size_t i = 0; i < prompt.size(); ++i) {
            model.forward_step_kv(prompt[i], static_cast<int>(i), cache, true, kv_int8_logits);
        }

        float max_diff = 0.0f;
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int i = 0; i < cfg.vocab_size; ++i) {
            max_diff = std::max(max_diff, std::abs(naive_logits[i] - kv_fp32_logits[i]));
            dot += static_cast<double>(kv_fp32_logits[i]) * kv_int8_logits[i];
            n1 += static_cast<double>(kv_fp32_logits[i]) * kv_fp32_logits[i];
            n2 += static_cast<double>(kv_int8_logits[i]) * kv_int8_logits[i];
        }
        double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));

        std::cout << "{\"kv_max_diff\":" << std::scientific << max_diff
                  << ",\"int8_cosine_sim\":" << std::fixed << std::setprecision(6) << cos_sim
                  << ",\"fp32_bytes\":" << model.total_fp32_bytes()
                  << ",\"int8_bytes\":" << model.total_int8_bytes()
                  << "}\n";
        return 0;
    }

    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        std::vector<int> seq_lens = {32, 64, 128, 256};
        std::cout << "{\n  \"fp32_bytes\": " << model.total_fp32_bytes()
                  << ",\n  \"int8_bytes\": " << model.total_int8_bytes()
                  << ",\n  \"compression_ratio\": " << std::fixed << std::setprecision(2)
                  << (static_cast<double>(model.total_fp32_bytes()) / model.total_int8_bytes())
                  << ",\n  \"benchmarks\": [\n";

        for (size_t si = 0; si < seq_lens.size(); ++si) {
            int T = seq_lens[si];
            std::vector<float> logits;

            // 1. Naive Recompute FP32
            auto t0 = std::chrono::steady_clock::now();
            std::vector<int> tokens = {42};
            uint64_t rng = 12345;
            for (int t = 0; t < T; ++t) {
                model.forward_naive_full(tokens, logits);
                auto s = sample_logits(logits, 0.8f, 40, 0.95f, 0.05f, rng);
                tokens.push_back(s.token);
            }
            double naive_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            // 2. KV-Cache FP32
            KVCache cache;
            cache.init(cfg);
            t0 = std::chrono::steady_clock::now();
            int tok = 42;
            rng = 12345;
            for (int t = 0; t < T; ++t) {
                model.forward_step_kv(tok, t, cache, false, logits);
                auto s = sample_logits(logits, 0.8f, 40, 0.95f, 0.05f, rng);
                tok = s.token;
            }
            double kv_fp32_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            // 3. KV-Cache INT8
            cache.reset();
            t0 = std::chrono::steady_clock::now();
            tok = 42;
            rng = 12345;
            for (int t = 0; t < T; ++t) {
                model.forward_step_kv(tok, t, cache, true, logits);
                auto s = sample_logits(logits, 0.8f, 40, 0.95f, 0.05f, rng);
                tok = s.token;
            }
            double kv_int8_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            std::cout << "    {\"seq_len\": " << T
                      << ", \"naive_ms\": " << std::fixed << std::setprecision(2) << naive_ms
                      << ", \"kv_fp32_ms\": " << kv_fp32_ms
                      << ", \"kv_int8_ms\": " << kv_int8_ms
                      << ", \"kv_fp32_tok_s\": " << std::setprecision(1) << (T * 1000.0 / kv_fp32_ms)
                      << ", \"kv_int8_tok_s\": " << (T * 1000.0 / kv_int8_ms)
                      << ", \"speedup_vs_naive\": " << std::setprecision(2) << (naive_ms / kv_fp32_ms) << "}";
            if (si + 1 < seq_lens.size()) std::cout << ",";
            std::cout << "\n";
        }
        std::cout << "  ]\n}\n";
        return 0;
    }

    std::cout << "NanoInfer C++20 Transformer Inference Engine\nUsage: nanoinfer --verify | --bench\n";
    return 0;
}
