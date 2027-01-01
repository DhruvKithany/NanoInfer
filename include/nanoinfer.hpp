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

// Q8_0 block quantization: 32 int8 weights/activations per FP32 scale
constexpr int Q8_BLOCK_SIZE = 32;

inline int num_q8_blocks(int n) {
    return (n + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
}

inline void quantize_q8_0_row(const float* src, int n, int8_t* dst_q, float* dst_s) {
    const int nb = num_q8_blocks(n);
    for (int b = 0; b < nb; ++b) {
        const int start = b * Q8_BLOCK_SIZE;
        const int end = std::min(start + Q8_BLOCK_SIZE, n);
        float max_abs = 0.0f;
        for (int i = start; i < end; ++i) max_abs = std::max(max_abs, std::abs(src[i]));
        const float s = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
        dst_s[b] = s;
        const float inv_s = 1.0f / s;
        for (int i = start; i < end; ++i) {
            const int q = static_cast<int>(std::round(src[i] * inv_s));
            dst_q[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    }
}

// Q8_0 block-quantized INT8 x INT8 -> INT32 -> FP32 dot product (32-element blocks)
inline float dot_q8_0_avx2(const int8_t* w_q, const float* w_s, const int8_t* x_q, const float* x_s, int n) {
    float sum_f = 0.0f;
    int b = 0;
    int i = 0;
#if defined(__AVX2__)
    for (; i + 31 < n; i += 32, ++b) {
        __m128i wa0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_q + i));
        __m128i xa0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_q + i));
        __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(wa0), _mm256_cvtepi8_epi16(xa0));

        __m128i wa1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_q + i + 16));
        __m128i xa1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_q + i + 16));
        __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(wa1), _mm256_cvtepi8_epi16(xa1));

        __m256i acc = _mm256_add_epi32(p0, p1);
        __m128i lo = _mm256_castsi256_si128(acc);
        __m128i hi = _mm256_extracti128_si256(acc, 1);
        __m128i s4 = _mm_add_epi32(lo, hi);
        __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
        __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
        const int32_t block_acc = _mm_cvtsi128_si32(s1);
        sum_f += static_cast<float>(block_acc) * (w_s[b] * x_s[b]);
    }
#endif
    for (; i < n; ++b) {
        const int end = std::min(i + Q8_BLOCK_SIZE, n);
        int32_t block_acc = 0;
        for (; i < end; ++i) block_acc += static_cast<int32_t>(w_q[i]) * static_cast<int32_t>(x_q[i]);
        sum_f += static_cast<float>(block_acc) * (w_s[b] * x_s[b]);
    }
    return sum_f;
}

// Vectorized FP32 query x INT8 key dot product for KV-INT8 attention reads
inline float dot_fp32_int8_avx2(const float* q, const int8_t* k, int n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 k0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(k + i))));
        __m256 k1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(k + i + 8))));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), k0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8), k1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 7 < n; i += 8) {
        __m256 k0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(k + i))));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), k0, acc0);
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    float sum = _mm_cvtss_f32(s1);
    for (; i < n; ++i) sum += q[i] * static_cast<float>(k[i]);
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += q[i] * static_cast<float>(k[i]);
    return sum;
#endif
}

// Vectorized out[i] += w_vs * float(v[i]) for KV-INT8 value accumulation
inline void axpy_int8_avx2(float* out, float w_vs, const int8_t* v, int n) {
#if defined(__AVX2__)
    const __m256 vw = _mm256_set1_ps(w_vs);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(v + i))));
        __m256 o = _mm256_loadu_ps(out + i);
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(vw, vf, o));
    }
    for (; i < n; ++i) out[i] += w_vs * static_cast<float>(v[i]);
#else
    for (int i = 0; i < n; ++i) out[i] += w_vs * static_cast<float>(v[i]);
#endif
}

inline void axpy_fp32_avx2(float* out, float w, const float* v, int n) {
#if defined(__AVX2__)
    const __m256 vw = _mm256_set1_ps(w);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + i), _mm256_loadu_ps(out + i)));
    }
    for (; i < n; ++i) out[i] += w * v[i];
#else
    for (int i = 0; i < n; ++i) out[i] += w * v[i];
#endif
}

struct LinearLayer {
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> w_fp32;   // [out_dim, in_dim]
    std::vector<int8_t> w_int8;  // [out_dim, in_dim]
    std::vector<float> scales;   // [out_dim, num_q8_blocks(in_dim)] Q8_0 block scales
    std::vector<float> bias;     // [out_dim]

    int blocks_per_row() const { return num_q8_blocks(in_dim); }

    void quantize_from_fp32(bool free_fp32 = false) {
        const int nb = blocks_per_row();
        w_int8.resize(w_fp32.size());
        scales.resize(static_cast<size_t>(out_dim) * nb);
        for (int o = 0; o < out_dim; ++o) {
            quantize_q8_0_row(
                &w_fp32[static_cast<size_t>(o) * in_dim],
                in_dim,
                &w_int8[static_cast<size_t>(o) * in_dim],
                &scales[static_cast<size_t>(o) * nb]);
        }
        if (free_fp32) {
            std::vector<float>().swap(w_fp32);
        }
    }

    static size_t fp32_bytes_for(int out_d, int in_d) {
        return (static_cast<size_t>(out_d) * in_d + out_d) * sizeof(float);
    }
    static size_t int8_bytes_for(int out_d, int in_d) {
        return static_cast<size_t>(out_d) * in_d * sizeof(int8_t) +
               (static_cast<size_t>(out_d) * num_q8_blocks(in_d) + out_d) * sizeof(float);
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

struct SampleResult {
    int token = 0;
    float entropy_bits = 0.0f;
    float top1_prob = 0.0f;
    float sampled_prob = 0.0f;
    int sampled_rank = 1;
    std::vector<std::pair<int, float>> top5;
};

// Preallocated scratch buffers (zero heap allocation in decode_step and sample_logits_into)
struct ScratchBuffers {
    std::vector<float> x, xn, qkv, attn_out, proj, ff_hid, ff_out, scores, logits;
    std::vector<int8_t> x_q;
    std::vector<float> x_scales;
    std::vector<std::pair<float, int>> sample_items;
    SampleResult sample_res;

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
        int max_in = std::max(cfg.d_model, cfg.d_ff);
        x_q.resize(max_in);
        x_scales.resize(num_q8_blocks(max_in));
        sample_items.resize(cfg.vocab_size);
        sample_res.top5.reserve(5);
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

    static void read_linear(std::ifstream& f, LinearLayer& lin, int out_d, int in_d, bool make_int8, bool free_fp32) {
        lin.out_dim = out_d;
        lin.in_dim = in_d;
        read_vec(f, lin.w_fp32, static_cast<size_t>(out_d) * in_d);
        read_vec(f, lin.bias, out_d);
        if (make_int8) lin.quantize_from_fp32(free_fp32);
    }

    void quantize_wte_q8_0(bool free_fp32) {
        const int V = cfg.vocab_size;
        const int D = cfg.d_model;
        const int nb = num_q8_blocks(D);
        wte_i8.resize(wte.size());
        wte_scales.resize(static_cast<size_t>(V) * nb);
        for (int v = 0; v < V; ++v) {
            quantize_q8_0_row(
                &wte[static_cast<size_t>(v) * D],
                D,
                &wte_i8[static_cast<size_t>(v) * D],
                &wte_scales[static_cast<size_t>(v) * nb]);
        }
        if (free_fp32) {
            std::vector<float>().swap(wte);
        }
    }

    void load(const std::string& path, bool prepare_int8 = true, bool free_fp32 = false) {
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
            quantize_wte_q8_0(free_fp32);
        }

        layers.resize(cfg.n_layer);
        for (int l = 0; l < cfg.n_layer; ++l) {
            auto& lw = layers[l];
            read_vec(f, lw.ln1_g, cfg.d_model);
            read_vec(f, lw.ln1_b, cfg.d_model);
            read_linear(f, lw.c_attn, 3 * cfg.d_model, cfg.d_model, prepare_int8, free_fp32);
            read_linear(f, lw.c_proj, cfg.d_model, cfg.d_model, prepare_int8, free_fp32);
            read_vec(f, lw.ln2_g, cfg.d_model);
            read_vec(f, lw.ln2_b, cfg.d_model);
            read_linear(f, lw.fc, cfg.d_ff, cfg.d_model, prepare_int8, free_fp32);
            read_linear(f, lw.proj, cfg.d_model, cfg.d_ff, prepare_int8, free_fp32);
        }
        read_vec(f, ln_f_g, cfg.d_model);
        read_vec(f, ln_f_b, cfg.d_model);
        if (!f) throw std::runtime_error("Unexpected EOF reading checkpoint: " + path);
    }

    static size_t fp32_model_bytes_from_cfg(const Config& c) {
        size_t total = (static_cast<size_t>(c.vocab_size) * c.d_model +
                        static_cast<size_t>(c.max_seq_len) * c.d_model +
                        static_cast<size_t>(2) * c.d_model) * sizeof(float);
        size_t per_layer = static_cast<size_t>(4) * c.d_model * sizeof(float) +
                           LinearLayer::fp32_bytes_for(3 * c.d_model, c.d_model) +
                           LinearLayer::fp32_bytes_for(c.d_model, c.d_model) +
                           LinearLayer::fp32_bytes_for(c.d_ff, c.d_model) +
                           LinearLayer::fp32_bytes_for(c.d_model, c.d_ff);
        return total + static_cast<size_t>(c.n_layer) * per_layer;
    }

    size_t fp32_model_bytes() const {
        if (wte.empty()) return fp32_model_bytes_from_cfg(cfg);
        size_t total = (wte.size() + wpe.size() + ln_f_g.size() + ln_f_b.size()) * sizeof(float);
        for (const auto& l : layers) {
            total += (l.ln1_g.size() + l.ln1_b.size() + l.ln2_g.size() + l.ln2_b.size()) * sizeof(float);
            total += l.c_attn.fp32_bytes() + l.c_proj.fp32_bytes() + l.fc.fp32_bytes() + l.proj.fp32_bytes();
        }
        return total;
    }

    size_t int8_model_bytes() const {
        size_t total = wte_i8.size() * sizeof(int8_t) +
                       (wte_scales.size() + wpe.size() + ln_f_g.size() + ln_f_b.size()) * sizeof(float);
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

    void matvec(const LinearLayer& lin, const float* x, float* y, bool use_int8, int8_t* x_q_buf, float* x_s_buf = nullptr) const {
        const int in_d = lin.in_dim;
        const int out_d = lin.out_dim;

        if (!use_int8) {
            parallel_for_rows(out_d, [&](int r0, int r1) {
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

        // Dynamic Q8_0 (32-element block) activation quantization for true INT32 block accumulation
        const int nb = lin.blocks_per_row();
        std::vector<float> tmp_s;
        float* x_scales = x_s_buf;
        if (!x_scales) {
            tmp_s.resize(nb);
            x_scales = tmp_s.data();
        }
        quantize_q8_0_row(x, in_d, x_q_buf, x_scales);

        parallel_for_rows(out_d, [&](int r0, int r1) {
            for (int o = r0; o < r1; ++o) {
                y[o] = dot_q8_0_avx2(
                    &lin.w_int8[static_cast<size_t>(o) * in_d],
                    &lin.scales[static_cast<size_t>(o) * nb],
                    x_q_buf,
                    x_scales,
                    in_d) + lin.bias[o];
            }
        });
    }

    void lm_head_matvec(const float* x, float* logits, bool use_int8, int8_t* x_q_buf, float* x_s_buf = nullptr) const {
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
            const int nb = num_q8_blocks(D);
            std::vector<float> tmp_s;
            float* x_scales = x_s_buf;
            if (!x_scales) {
                tmp_s.resize(nb);
                x_scales = tmp_s.data();
            }
            quantize_q8_0_row(x, D, x_q_buf, x_scales);
            parallel_for_rows(V, [&](int r0, int r1) {
                for (int v = r0; v < r1; ++v) {
                    logits[v] = dot_q8_0_avx2(
                        &wte_i8[static_cast<size_t>(v) * D],
                        &wte_scales[static_cast<size_t>(v) * nb],
                        x_q_buf,
                        x_scales,
                        D);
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

        const float* pos_emb = &wpe[static_cast<size_t>(pos) * D];
        if (!use_int8 || !wte.empty()) {
            const float* tok_emb = &wte[static_cast<size_t>(token_id) * D];
            for (int i = 0; i < D; ++i) sb.x[i] = tok_emb[i] + pos_emb[i];
        } else {
            const int nb = num_q8_blocks(D);
            const int8_t* tok_q = &wte_i8[static_cast<size_t>(token_id) * D];
            const float* tok_s = &wte_scales[static_cast<size_t>(token_id) * nb];
            for (int i = 0; i < D; ++i) {
                sb.x[i] = static_cast<float>(tok_q[i]) * tok_s[i / Q8_BLOCK_SIZE] + pos_emb[i];
            }
        }

        for (int l = 0; l < cfg.n_layer; ++l) {
            const auto& lw = layers[l];
            layernorm(sb.x.data(), lw.ln1_g.data(), lw.ln1_b.data(), sb.xn.data(), D);
            matvec(lw.c_attn, sb.xn.data(), sb.qkv.data(), use_int8, sb.x_q.data(), sb.x_scales.data());

            const float* q_all = sb.qkv.data();
            const float* k_all = sb.qkv.data() + D;
            const float* v_all = sb.qkv.data() + 2 * D;

            for (int h = 0; h < H; ++h) {
                const int off = h * HD;
                cache.store(l, h, pos, k_all + off, v_all + off);

                const float* qh = q_all + off;
                float* sc = sb.scores.data();
                const size_t base_off = cache.offset(l, h, 0);

                if (!cache.quant_kv) {
                    const float* k_base = cache.k_fp32.data() + base_off;
                    for (int t = 0; t <= pos; ++t) {
                        const float* kh = k_base + static_cast<size_t>(t) * HD;
                        float dot = (opt_level == OptLevel::SCALAR) ? dot_fp32_scalar(qh, kh, HD) : dot_fp32_avx2(qh, kh, HD);
                        sc[t] = dot * inv_sqrt_hd;
                    }
                    softmax_inplace(sc, pos + 1);
                    float* out_h = sb.attn_out.data() + off;
                    std::fill(out_h, out_h + HD, 0.0f);
                    const float* v_base = cache.v_fp32.data() + base_off;
                    for (int t = 0; t <= pos; ++t) {
                        const float w = sc[t];
                        const float* vh = v_base + static_cast<size_t>(t) * HD;
                        if (opt_level == OptLevel::SCALAR) {
                            for (int i = 0; i < HD; ++i) out_h[i] += w * vh[i];
                        } else {
                            axpy_fp32_avx2(out_h, w, vh, HD);
                        }
                    }
                } else {
                    const size_t base_soff = cache.scale_offset(l, h, 0);
                    const int8_t* k_base = cache.k_int8.data() + base_off;
                    const float* ks_base = cache.k_scale.data() + base_soff;
                    for (int t = 0; t <= pos; ++t) {
                        const int8_t* kh = k_base + static_cast<size_t>(t) * HD;
                        float dot = dot_fp32_int8_avx2(qh, kh, HD);
                        sc[t] = dot * (ks_base[t] * inv_sqrt_hd);
                    }
                    softmax_inplace(sc, pos + 1);
                    float* out_h = sb.attn_out.data() + off;
                    std::fill(out_h, out_h + HD, 0.0f);
                    const int8_t* v_base = cache.v_int8.data() + base_off;
                    const float* vs_base = cache.v_scale.data() + base_soff;
                    for (int t = 0; t <= pos; ++t) {
                        axpy_int8_avx2(out_h, sc[t] * vs_base[t], v_base + static_cast<size_t>(t) * HD, HD);
                    }
                }
            }

            matvec(lw.c_proj, sb.attn_out.data(), sb.proj.data(), use_int8, sb.x_q.data(), sb.x_scales.data());
            for (int i = 0; i < D; ++i) sb.x[i] += sb.proj[i];

            layernorm(sb.x.data(), lw.ln2_g.data(), lw.ln2_b.data(), sb.xn.data(), D);
            matvec(lw.fc, sb.xn.data(), sb.ff_hid.data(), use_int8, sb.x_q.data(), sb.x_scales.data());
            for (int i = 0; i < cfg.d_ff; ++i) sb.ff_hid[i] = gelu_new(sb.ff_hid[i]);
            matvec(lw.proj, sb.ff_hid.data(), sb.ff_out.data(), use_int8, sb.x_q.data(), sb.x_scales.data());
            for (int i = 0; i < D; ++i) sb.x[i] += sb.ff_out[i];
        }

        cache.len = pos + 1;
        if (compute_logits) {
            layernorm(sb.x.data(), ln_f_g.data(), ln_f_b.data(), sb.xn.data(), D);
            lm_head_matvec(sb.xn.data(), sb.logits.data(), use_int8, sb.x_q.data(), sb.x_scales.data());
        }
    }

    // Sequential prefill pass over prompt tokens (calls decode_step() per token)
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

// Zero-allocation sampler reusing preallocated scratch items and SampleResult::top5
inline void sample_logits_into(
    const std::vector<float>& logits,
    float temp,
    int top_k,
    float top_p,
    float min_p,
    std::mt19937_64& rng,
    std::vector<std::pair<float, int>>& items,
    SampleResult& res) {
    const int V = static_cast<int>(logits.size());
    if (static_cast<int>(items.size()) < V) items.resize(V);
    res.top5.clear();

    const bool is_greedy = (temp <= 1e-5f);
    const float inv_t = is_greedy ? 1.0f : (1.0f / temp);

    float max_l = -1e30f;
    for (int i = 0; i < V; ++i) {
        float v = logits[i] * inv_t;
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

    const int sort_k = is_greedy ? std::min(5, V) : std::min(V, std::max(5, top_k > 0 ? top_k : 64));
    std::partial_sort(items.begin(), items.begin() + sort_k, items.begin() + V,
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    res.entropy_bits = entropy;
    res.top1_prob = items[0].first;
    for (int i = 0; i < std::min(5, V); ++i) res.top5.push_back({items[i].second, items[i].first});

    if (is_greedy) {
        // Greedy argmax token, while reporting true T=1.0 softmax distribution for honest telemetry
        res.token = items[0].second;
        res.sampled_prob = items[0].first;
        res.sampled_rank = 1;
        return;
    }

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
}

inline SampleResult sample_logits(const std::vector<float>& logits, float temp, int top_k, float top_p, float min_p, std::mt19937_64& rng) {
    std::vector<std::pair<float, int>> items(logits.size());
    SampleResult res;
    res.top5.reserve(5);
    sample_logits_into(logits, temp, top_k, top_p, min_p, rng, items, res);
    return res;
}

} // namespace nanoinfer
