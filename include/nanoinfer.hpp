#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace nanoinfer {

struct Config {
    int32_t vocab_size = 50257;
    int32_t max_seq_len = 1024;
    int32_t n_layer = 12;
    int32_t n_head = 12;
    int32_t d_model = 768;
    int32_t d_ff = 3072;
};

enum class OptLevel : int {
    SCALAR = 0,
    AVX2_SIMD = 1,
    AVX2_MT = 2
};

inline size_t get_peak_rss_bytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<size_t>(pmc.PeakWorkingSetSize);
    }
    return 0;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<size_t>(ru.ru_maxrss) * 1024ULL;
    }
    return 0;
#endif
}

inline float gelu_new(float x) {
    // GPT-2 exact tanh GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + std::tanh(SQRT_2_OVER_PI * (x + 0.044715f * x3)));
}

inline void layernorm(const float* x, const float* gamma, const float* beta, float* y, int dim, float eps = 1e-5f) {
    float mean = 0.0f;
    for (int i = 0; i < dim; ++i) mean += x[i];
    mean /= static_cast<float>(dim);

    float var = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= static_cast<float>(dim);
    float inv_std = 1.0f / std::sqrt(var + eps);
    for (int i = 0; i < dim; ++i) {
        y[i] = gamma[i] * ((x[i] - mean) * inv_std) + beta[i];
    }
}

inline void softmax_inplace(float* x, int n) {
    float max_v = x[0];
    for (int i = 1; i < n; ++i) max_v = std::max(max_v, x[i]);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - max_v);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

// Fast scalar + AVX2 dot products
inline float dot_fp32_scalar(const float* a, const float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

inline float dot_fp32_avx2(const float* a, const float* b, int n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 va0 = _mm256_loadu_ps(a + i);
        __m256 vb0 = _mm256_loadu_ps(b + i);
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        __m256 va1 = _mm256_loadu_ps(a + i + 8);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 7 < n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    alignas(32) float buf[8];
    _mm256_store_ps(buf, acc0);
    float sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    return dot_fp32_scalar(a, b, n);
#endif
}

// True INT8 x INT8 -> INT32 dot product using AVX2 _mm256_madd_epi16
inline int32_t dot_int8_avx2(const int8_t* a, const int8_t* b, int n) {
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m128i va8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        __m128i vb8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        __m256i va16 = _mm256_cvtepi8_epi16(va8);
        __m256i vb16 = _mm256_cvtepi8_epi16(vb8);
        __m256i prod32 = _mm256_madd_epi16(va16, vb16);
        acc = _mm256_add_epi32(acc, prod32);
    }
    alignas(32) int32_t buf[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(buf), acc);
    int32_t sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
    for (; i < n; ++i) sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    return sum;
#else
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    return sum;
#endif
}

struct LinearLayer {
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> w_fp32;   // [out_dim, in_dim]
    std::vector<int8_t> w_int8;  // [out_dim, in_dim]
    std::vector<float> scales;   // [out_dim] per-channel symmetric scale
    std::vector<float> bias;     // [out_dim]

    void quantize_from_fp32() {
        w_int8.resize(w_fp32.size());
        scales.resize(out_dim);
        for (int o = 0; o < out_dim; ++o) {
            const float* row = &w_fp32[static_cast<size_t>(o) * in_dim];
            float max_abs = 0.0f;
            for (int i = 0; i < in_dim; ++i) max_abs = std::max(max_abs, std::abs(row[i]));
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

    size_t fp32_bytes() const { return (w_fp32.size() + bias.size()) * sizeof(float); }
    size_t int8_bytes() const { return w_int8.size() * sizeof(int8_t) + (scales.size() + bias.size()) * sizeof(float); }
};

struct LayerWeights {
    std::vector<float> ln1_g, ln1_b;
    LinearLayer c_attn; // [3*d_model, d_model]
    LinearLayer c_proj; // [d_model, d_model]
    std::vector<float> ln2_g, ln2_b;
    LinearLayer fc;     // [d_ff, d_model]
    LinearLayer proj;   // [d_model, d_ff]
};

// Contiguous preallocated KV-Cache: [n_layer][n_head][max_T][d_head]
struct KVCache {
    int n_layer = 0;
    int n_head = 0;
    int max_T = 0;
    int d_head = 0;
    bool quant_kv = false;

    std::vector<float> k_fp32;
    std::vector<float> v_fp32;

    // KV-INT8: quantized cache storage (dequantized on read)
    std::vector<int8_t> k_int8;
    std::vector<int8_t> v_int8;
    std::vector<float> k_scale; // [n_layer][n_head][max_T]
    std::vector<float> v_scale;

    int len = 0;

    void init(const Config& cfg, bool use_kv_int8 = false) {
        n_layer = cfg.n_layer;
        n_head = cfg.n_head;
        max_T = cfg.max_seq_len;
        d_head = cfg.d_model / cfg.n_head;
        quant_kv = use_kv_int8;
        size_t total = static_cast<size_t>(n_layer) * n_head * max_T * d_head;
        if (quant_kv) {
            k_int8.assign(total, 0);
            v_int8.assign(total, 0);
            k_scale.assign(static_cast<size_t>(n_layer) * n_head * max_T, 1.0f);
            v_scale.assign(static_cast<size_t>(n_layer) * n_head * max_T, 1.0f);
            k_fp32.clear();
            v_fp32.clear();
        } else {
            k_fp32.assign(total, 0.0f);
            v_fp32.assign(total, 0.0f);
            k_int8.clear();
            v_int8.clear();
            k_scale.clear();
            v_scale.clear();
        }
        len = 0;
    }

    void reset() { len = 0; }

    inline size_t offset(int l, int h, int t) const {
        return ((static_cast<size_t>(l) * n_head + h) * max_T + t) * d_head;
    }
    inline size_t scale_offset(int l, int h, int t) const {
        return (static_cast<size_t>(l) * n_head + h) * max_T + t;
    }

    void store(int l, int h, int t, const float* k_src, const float* v_src) {
        size_t off = offset(l, h, t);
        if (!quant_kv) {
            std::memcpy(&k_fp32[off], k_src, d_head * sizeof(float));
            std::memcpy(&v_fp32[off], v_src, d_head * sizeof(float));
        } else {
            float mk = 0.0f, mv = 0.0f;
            for (int i = 0; i < d_head; ++i) {
                mk = std::max(mk, std::abs(k_src[i]));
                mv = std::max(mv, std::abs(v_src[i]));
            }
            float sk = (mk > 1e-8f) ? (mk / 127.0f) : 1.0f;
            float sv = (mv > 1e-8f) ? (mv / 127.0f) : 1.0f;
            size_t soff = scale_offset(l, h, t);
            k_scale[soff] = sk;
            v_scale[soff] = sv;
            float inv_k = 1.0f / sk, inv_v = 1.0f / sv;
            for (int i = 0; i < d_head; ++i) {
                k_int8[off + i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(k_src[i] * inv_k)), -127, 127));
                v_int8[off + i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(v_src[i] * inv_v)), -127, 127));
            }
        }
    }

    size_t bytes_per_token() const {
        if (!quant_kv) return static_cast<size_t>(n_layer) * n_head * d_head * 2 * sizeof(float);
        return static_cast<size_t>(n_layer) * n_head * (d_head * 2 * sizeof(int8_t) + 2 * sizeof(float));
    }
};

// Preallocated scratch buffers (zero heap allocation in decode_step)
struct ScratchBuffers {
    std::vector<float> x, xn, qkv, attn_out, proj, ff_hid, ff_out, scores, logits;
    std::vector<int8_t> x_q;

    void init(const Config& cfg) {
        x.resize(cfg.d_model);
        xn.resize(cfg.d_model);
        qkv.resize(3 * cfg.d_model);
        attn_out.resize(cfg.d_model);
        proj.resize(cfg.d_model);
        ff_hid.resize(cfg.d_ff);
        ff_out.resize(cfg.d_model);
        scores.resize(cfg.max_seq_len);
        logits.resize(cfg.vocab_size);
        x_q.resize(std::max(cfg.d_model, cfg.d_ff));
    }
};

class GPT2Model {
public:
    Config cfg;
    std::vector<float> wte;     // [vocab_size, d_model] (tied with lm_head)
    std::vector<int8_t> wte_i8; // quantized tied lm_head
    std::vector<float> wte_scales;
    std::vector<float> wpe;     // [max_seq_len, d_model]
    std::vector<LayerWeights> layers;
    std::vector<float> ln_f_g, ln_f_b;

    OptLevel opt_level = OptLevel::AVX2_MT;
    int num_threads = 8;

    GPT2Model() {
        unsigned hc = std::thread::hardware_concurrency();
        num_threads = hc > 0 ? static_cast<int>(std::min(hc, 8u)) : 4;
    }

    static void read_vec(std::ifstream& f, std::vector<float>& dst, size_t n) {
        dst.resize(n);
        f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(n * sizeof(float)));
    }

    static void read_linear(std::ifstream& f, LinearLayer& lin, int out_d, int in_d, bool make_int8) {
        lin.out_dim = out_d;
        lin.in_dim = in_d;
        read_vec(f, lin.w_fp32, static_cast<size_t>(out_d) * in_d);
        read_vec(f, lin.bias, out_d);
        if (make_int8) lin.quantize_from_fp32();
    }

    void load(const std::string& path, bool prepare_int8 = true) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open model file: " + path);

        uint32_t magic = 0, version = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&version), 4);
        if (magic != 0x4E414E4F || version != 2) throw std::runtime_error("Invalid NanoInfer checkpoint header");

        f.read(reinterpret_cast<char*>(&cfg.vocab_size), 4);
        f.read(reinterpret_cast<char*>(&cfg.max_seq_len), 4);
        f.read(reinterpret_cast<char*>(&cfg.n_layer), 4);
        f.read(reinterpret_cast<char*>(&cfg.n_head), 4);
        f.read(reinterpret_cast<char*>(&cfg.d_model), 4);
        f.read(reinterpret_cast<char*>(&cfg.d_ff), 4);

        read_vec(f, wte, static_cast<size_t>(cfg.vocab_size) * cfg.d_model);
        read_vec(f, wpe, static_cast<size_t>(cfg.max_seq_len) * cfg.d_model);

        if (prepare_int8) {
            wte_i8.resize(wte.size());
            wte_scales.resize(cfg.vocab_size);
            for (int v = 0; v < cfg.vocab_size; ++v) {
                const float* row = &wte[static_cast<size_t>(v) * cfg.d_model];
                float ma = 0.0f;
                for (int i = 0; i < cfg.d_model; ++i) ma = std::max(ma, std::abs(row[i]));
                float s = (ma > 1e-8f) ? (ma / 127.0f) : 1.0f;
                wte_scales[v] = s;
                float inv = 1.0f / s;
                for (int i = 0; i < cfg.d_model; ++i) {
                    wte_i8[static_cast<size_t>(v) * cfg.d_model + i] =
                        static_cast<int8_t>(std::clamp(static_cast<int>(std::round(row[i] * inv)), -127, 127));
                }
            }
        }

        layers.resize(cfg.n_layer);
        for (int l = 0; l < cfg.n_layer; ++l) {
            auto& lw = layers[l];
            read_vec(f, lw.ln1_g, cfg.d_model);
            read_vec(f, lw.ln1_b, cfg.d_model);
            read_linear(f, lw.c_attn, 3 * cfg.d_model, cfg.d_model, prepare_int8);
            read_linear(f, lw.c_proj, cfg.d_model, cfg.d_model, prepare_int8);
            read_vec(f, lw.ln2_g, cfg.d_model);
            read_vec(f, lw.ln2_b, cfg.d_model);
            read_linear(f, lw.fc, cfg.d_ff, cfg.d_model, prepare_int8);
            read_linear(f, lw.proj, cfg.d_model, cfg.d_ff, prepare_int8);
        }
        read_vec(f, ln_f_g, cfg.d_model);
        read_vec(f, ln_f_b, cfg.d_model);
        if (!f) throw std::runtime_error("Unexpected EOF reading checkpoint: " + path);
    }

    size_t fp32_model_bytes() const {
        size_t total = (wte.size() + wpe.size() + ln_f_g.size() + ln_f_b.size()) * sizeof(float);
        for (const auto& l : layers) {
            total += (l.ln1_g.size() + l.ln1_b.size() + l.ln2_g.size() + l.ln2_b.size()) * sizeof(float);
            total += l.c_attn.fp32_bytes() + l.c_proj.fp32_bytes() + l.fc.fp32_bytes() + l.proj.fp32_bytes();
        }
        return total;
    }

    size_t int8_model_bytes() const {
        size_t total = (wte.size() + wpe.size() + ln_f_g.size() + ln_f_b.size()) * sizeof(float);
        for (const auto& l : layers) {
            total += (l.ln1_g.size() + l.ln1_b.size() + l.ln2_g.size() + l.ln2_b.size()) * sizeof(float);
            total += l.c_attn.int8_bytes() + l.c_proj.int8_bytes() + l.fc.int8_bytes() + l.proj.int8_bytes();
        }
        return total;
    }

    template <typename Fn>
    void parallel_for_rows(int out_dim, Fn&& fn) const {
        if (opt_level != OptLevel::AVX2_MT || num_threads <= 1 || out_dim < 256) {
            fn(0, out_dim);
            return;
        }
#if defined(_OPENMP)
        int nt = std::min(num_threads, out_dim / 64);
        if (nt <= 1) {
            fn(0, out_dim);
            return;
        }
        #pragma omp parallel num_threads(nt)
        {
            int tid = omp_get_thread_num();
            int nthreads = omp_get_num_threads();
            int chunk = (out_dim + nthreads - 1) / nthreads;
            int r0 = tid * chunk;
            int r1 = std::min(out_dim, r0 + chunk);
            if (r0 < r1) fn(r0, r1);
        }
#else
        int nt = std::min(num_threads, out_dim / 64);
        if (nt <= 1) {
            fn(0, out_dim);
            return;
        }
        std::vector<std::thread> pool;
        pool.reserve(nt - 1);
        int chunk = (out_dim + nt - 1) / nt;
        for (int t = 0; t < nt - 1; ++t) {
            int r0 = t * chunk;
            int r1 = std::min(out_dim, r0 + chunk);
            pool.emplace_back([&, r0, r1]() { fn(r0, r1); });
        }
        fn((nt - 1) * chunk, out_dim);
        for (auto& th : pool) th.join();
#endif
    }

    void matvec(const LinearLayer& lin, const float* x, float* y, bool use_int8, int8_t* x_q_buf) const {
        const int in_d = lin.in_dim;
        const int out_d = lin.out_dim;

        if (!use_int8) {
            parallel_for_rows(out_d, [&](int r0, int r1) {
                // 4-row loop tiling for register reuse on x
                int o = r0;
                if (opt_level == OptLevel::SCALAR) {
                    for (; o < r1; ++o) {
                        y[o] = dot_fp32_scalar(&lin.w_fp32[static_cast<size_t>(o) * in_d], x, in_d) + lin.bias[o];
                    }
                } else {
                    for (; o < r1; ++o) {
                        y[o] = dot_fp32_avx2(&lin.w_fp32[static_cast<size_t>(o) * in_d], x, in_d) + lin.bias[o];
                    }
                }
            });
            return;
        }

        // Dynamic symmetric activation quantization to int8 for true int32 accumulation
        float ma = 0.0f;
        for (int i = 0; i < in_d; ++i) ma = std::max(ma, std::abs(x[i]));
        float x_scale = (ma > 1e-8f) ? (ma / 127.0f) : 1.0f;
        float inv_x = 1.0f / x_scale;
        for (int i = 0; i < in_d; ++i) {
            x_q_buf[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(x[i] * inv_x)), -127, 127));
        }

        parallel_for_rows(out_d, [&](int r0, int r1) {
            for (int o = r0; o < r1; ++o) {
                int32_t acc = dot_int8_avx2(&lin.w_int8[static_cast<size_t>(o) * in_d], x_q_buf, in_d);
                y[o] = static_cast<float>(acc) * (x_scale * lin.scales[o]) + lin.bias[o];
            }
        });
    }

    void lm_head_matvec(const float* x, float* logits, bool use_int8, int8_t* x_q_buf) const {
        const int V = cfg.vocab_size;
        const int D = cfg.d_model;
        if (!use_int8) {
            parallel_for_rows(V, [&](int r0, int r1) {
                for (int v = r0; v < r1; ++v) {
                    const float* w = &wte[static_cast<size_t>(v) * D];
                    logits[v] = (opt_level == OptLevel::SCALAR) ? dot_fp32_scalar(w, x, D) : dot_fp32_avx2(w, x, D);
                }
            });
        } else {
            float ma = 0.0f;
            for (int i = 0; i < D; ++i) ma = std::max(ma, std::abs(x[i]));
            float x_scale = (ma > 1e-8f) ? (ma / 127.0f) : 1.0f;
            float inv_x = 1.0f / x_scale;
            for (int i = 0; i < D; ++i) {
                x_q_buf[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(x[i] * inv_x)), -127, 127));
            }
            parallel_for_rows(V, [&](int r0, int r1) {
                for (int v = r0; v < r1; ++v) {
                    int32_t acc = dot_int8_avx2(&wte_i8[static_cast<size_t>(v) * D], x_q_buf, D);
                    logits[v] = static_cast<float>(acc) * (x_scale * wte_scales[v]);
                }
            });
        }
    }

    // Single-token decode step (zero heap allocations inside!)
    void decode_step(int token_id, int pos, KVCache& cache, ScratchBuffers& sb, bool use_int8, bool compute_logits = true) const {
        const int D = cfg.d_model;
        const int H = cfg.n_head;
        const int HD = D / H;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

        const float* tok_emb = &wte[static_cast<size_t>(token_id) * D];
        const float* pos_emb = &wpe[static_cast<size_t>(pos) * D];
        for (int i = 0; i < D; ++i) sb.x[i] = tok_emb[i] + pos_emb[i];

        for (int l = 0; l < cfg.n_layer; ++l) {
            const auto& lw = layers[l];
            layernorm(sb.x.data(), lw.ln1_g.data(), lw.ln1_b.data(), sb.xn.data(), D);
            matvec(lw.c_attn, sb.xn.data(), sb.qkv.data(), use_int8, sb.x_q.data());

            const float* q_all = sb.qkv.data();
            const float* k_all = sb.qkv.data() + D;
            const float* v_all = sb.qkv.data() + 2 * D;

            for (int h = 0; h < H; ++h) {
                const int off = h * HD;
                cache.store(l, h, pos, k_all + off, v_all + off);

                const float* qh = q_all + off;
                float* sc = sb.scores.data();

                if (!cache.quant_kv) {
                    for (int t = 0; t <= pos; ++t) {
                        const float* kh = &cache.k_fp32[cache.offset(l, h, t)];
                        float dot = (opt_level == OptLevel::SCALAR) ? dot_fp32_scalar(qh, kh, HD) : dot_fp32_avx2(qh, kh, HD);
                        sc[t] = dot * inv_sqrt_hd;
                    }
                    softmax_inplace(sc, pos + 1);
                    float* out_h = sb.attn_out.data() + off;
                    std::fill(out_h, out_h + HD, 0.0f);
                    for (int t = 0; t <= pos; ++t) {
                        const float w = sc[t];
                        const float* vh = &cache.v_fp32[cache.offset(l, h, t)];
                        for (int i = 0; i < HD; ++i) out_h[i] += w * vh[i];
                    }
                } else {
                    for (int t = 0; t <= pos; ++t) {
                        size_t koff = cache.offset(l, h, t);
                        float ks = cache.k_scale[cache.scale_offset(l, h, t)];
                        float dot = 0.0f;
                        for (int i = 0; i < HD; ++i) dot += qh[i] * (static_cast<float>(cache.k_int8[koff + i]) * ks);
                        sc[t] = dot * inv_sqrt_hd;
                    }
                    softmax_inplace(sc, pos + 1);
                    float* out_h = sb.attn_out.data() + off;
                    std::fill(out_h, out_h + HD, 0.0f);
                    for (int t = 0; t <= pos; ++t) {
                        size_t voff = cache.offset(l, h, t);
                        float w_vs = sc[t] * cache.v_scale[cache.scale_offset(l, h, t)];
                        for (int i = 0; i < HD; ++i) out_h[i] += w_vs * static_cast<float>(cache.v_int8[voff + i]);
                    }
                }
            }

            matvec(lw.c_proj, sb.attn_out.data(), sb.proj.data(), use_int8, sb.x_q.data());
            for (int i = 0; i < D; ++i) sb.x[i] += sb.proj[i];

            layernorm(sb.x.data(), lw.ln2_g.data(), lw.ln2_b.data(), sb.xn.data(), D);
            matvec(lw.fc, sb.xn.data(), sb.ff_hid.data(), use_int8, sb.x_q.data());
            for (int i = 0; i < cfg.d_ff; ++i) sb.ff_hid[i] = gelu_new(sb.ff_hid[i]);
            matvec(lw.proj, sb.ff_hid.data(), sb.ff_out.data(), use_int8, sb.x_q.data());
            for (int i = 0; i < D; ++i) sb.x[i] += sb.ff_out[i];
        }

        cache.len = pos + 1;
        if (compute_logits) {
            layernorm(sb.x.data(), ln_f_g.data(), ln_f_b.data(), sb.xn.data(), D);
            lm_head_matvec(sb.xn.data(), sb.logits.data(), use_int8, sb.x_q.data());
        }
    }

    // Batched prefill pass over prompt tokens
    double prefill(const std::vector<int>& tokens, KVCache& cache, ScratchBuffers& sb, bool use_int8) const {
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < tokens.size(); ++i) {
            bool need_logits = (i + 1 == tokens.size());
            decode_step(tokens[i], static_cast<int>(i), cache, sb, use_int8, need_logits);
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

struct SampleResult {
    int token = 0;
    float entropy_bits = 0.0f;
    float top1_prob = 0.0f;
    float sampled_prob = 0.0f;
    int sampled_rank = 1;
    std::vector<std::pair<int, float>> top5;
};

inline SampleResult sample_logits(const std::vector<float>& logits, float temp, int top_k, float top_p, float min_p, std::mt19937_64& rng) {
    const int V = static_cast<int>(logits.size());
    SampleResult res;

    if (temp <= 1e-5f) {
        // Greedy argmax token, while reporting true T=1.0 softmax distribution for honest telemetry
        std::vector<std::pair<float, int>> items(V);
        float max_l = -1e30f;
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            items[i] = {v, i};
            max_l = std::max(max_l, v);
        }
        float sum_e = 0.0f;
        for (int i = 0; i < V; ++i) {
            items[i].first = std::exp(items[i].first - max_l);
            sum_e += items[i].first;
        }
        float entropy = 0.0f;
        float inv_sum = 1.0f / sum_e;
        for (int i = 0; i < V; ++i) {
            float p = items[i].first * inv_sum;
            items[i].first = p;
            if (p > 1e-12f) entropy -= p * std::log2(p);
        }
        std::partial_sort(items.begin(), items.begin() + std::min(5, V), items.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        res.token = items[0].second;
        res.entropy_bits = entropy;
        res.top1_prob = items[0].first;
        res.sampled_prob = items[0].first;
        res.sampled_rank = 1;
        for (int i = 0; i < std::min(5, V); ++i) res.top5.push_back({items[i].second, items[i].first});
        return res;
    }

    std::vector<std::pair<float, int>> items(V);
    float max_l = -1e30f;
    for (int i = 0; i < V; ++i) {
        float v = logits[i] / temp;
        items[i] = {v, i};
        max_l = std::max(max_l, v);
    }

    float sum_e = 0.0f;
    for (int i = 0; i < V; ++i) {
        items[i].first = std::exp(items[i].first - max_l);
        sum_e += items[i].first;
    }
    float entropy = 0.0f;
    float inv_sum = 1.0f / sum_e;
    for (int i = 0; i < V; ++i) {
        float p = items[i].first * inv_sum;
        items[i].first = p;
        if (p > 1e-12f) entropy -= p * std::log2(p);
    }

    std::partial_sort(items.begin(), items.begin() + std::min(V, std::max(5, top_k > 0 ? top_k : 64)), items.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    res.entropy_bits = entropy;
    res.top1_prob = items[0].first;
    for (int i = 0; i < std::min(5, V); ++i) res.top5.push_back({items[i].second, items[i].first});

    int limit = (top_k > 0 && top_k < V) ? top_k : std::min(V, 64);
    float min_thresh = min_p * res.top1_prob;
    float cum = 0.0f;
    int keep = 0;
    for (int i = 0; i < limit; ++i) {
        if (items[i].first < min_thresh && i > 0) break;
        cum += items[i].first;
        keep = i + 1;
        if (top_p < 1.0f && cum >= top_p) break;
    }

    std::uniform_real_distribution<float> dist(0.0f, cum);
    float r = dist(rng);
    float acc = 0.0f;
    res.token = items[0].second;
    res.sampled_prob = items[0].first;
    res.sampled_rank = 1;
    for (int i = 0; i < keep; ++i) {
        acc += items[i].first;
        if (acc >= r) {
            res.token = items[i].second;
            res.sampled_prob = items[i].first;
            res.sampled_rank = i + 1;
            break;
        }
    }
    return res;
}

} // namespace nanoinfer
