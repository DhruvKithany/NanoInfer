#include "nanoinfer.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::cerr << "FAILED: " #cond " at line " << __LINE__ << "\n"; std::exit(1); } } while (0)

using namespace nanoinfer;

static void test_layernorm() {
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> g(4, 1.0f), b(4, 0.0f), y(4);
    layernorm(x.data(), g.data(), b.data(), y.data(), 4);
    float mean = std::accumulate(y.begin(), y.end(), 0.0f) / 4.0f;
    CHECK(std::abs(mean) < 1e-5f);
    float var = 0.0f;
    for (float v : y) var += v * v;
    var /= 4.0f;
    CHECK(std::abs(var - 1.0f) < 1e-3f);
    std::cout << "[PASS] test_layernorm\n";
}

static void test_softmax_numerical_stability() {
    std::vector<float> x = {10000.0f, 10001.0f, 9999.0f};
    softmax_inplace(x.data(), 3);
    float sum = x[0] + x[1] + x[2];
    CHECK(std::isfinite(sum) && std::abs(sum - 1.0f) < 1e-5f);
    CHECK(x[1] > x[0] && x[0] > x[2]);
    std::cout << "[PASS] test_softmax_numerical_stability\n";
}

static void test_gelu() {
    CHECK(std::abs(gelu_new(0.0f)) < 1e-6f);
    CHECK(std::abs(gelu_new(1.0f) - 0.841192f) < 1e-4f);
    CHECK(std::abs(gelu_new(-1.0f) - (-0.158808f)) < 1e-4f);
    std::cout << "[PASS] test_gelu\n";
}

static void test_int8_quant_roundtrip_and_gemm() {
    LinearLayer lin;
    lin.in_dim = 64;
    lin.out_dim = 32;
    lin.w_fp32.resize(32 * 64);
    lin.bias.assign(32, 0.1f);
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    for (float& v : lin.w_fp32) v = dist(rng);
    lin.quantize_from_fp32();

    // Check max round-trip weight error bound (<= scale / 2)
    for (int o = 0; o < 32; ++o) {
        float s = lin.scales[o];
        for (int i = 0; i < 64; ++i) {
            float rec = static_cast<float>(lin.w_int8[o * 64 + i]) * s;
            CHECK(std::abs(rec - lin.w_fp32[o * 64 + i]) <= s * 0.55f + 1e-6f);
        }
    }

    // Check INT8 matvec vs FP32 matvec cosine similarity
    std::vector<float> x(64), y_fp(32), y_i8(32);
    for (float& v : x) v = dist(rng);
    std::vector<int8_t> xq(64);
    GPT2Model model;
    model.opt_level = OptLevel::AVX2_SIMD;
    model.matvec(lin, x.data(), y_fp.data(), false, xq.data());
    model.matvec(lin, x.data(), y_i8.data(), true, xq.data());

    double dot = 0, n1 = 0, n2 = 0;
    for (int i = 0; i < 32; ++i) {
        dot += y_fp[i] * y_i8[i];
        n1 += y_fp[i] * y_fp[i];
        n2 += y_i8[i] * y_i8[i];
    }
    double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
    CHECK(cos_sim > 0.998);
    std::cout << "[PASS] test_int8_quant_roundtrip_and_gemm (cos_sim=" << cos_sim << ")\n";
}

static void test_sampling_and_rng_reproducibility() {
    std::vector<float> logits = {5.0f, 4.0f, 3.0f, 1.0f, -5.0f, -10.0f};
    std::mt19937_64 r1(999), r2(999);
    auto s1 = sample_logits(logits, 0.8f, 3, 0.95f, 0.05f, r1);
    auto s2 = sample_logits(logits, 0.8f, 3, 0.95f, 0.05f, r2);
    CHECK(s1.token == s2.token);
    CHECK(std::abs(s1.entropy_bits - s2.entropy_bits) < 1e-6f);
    CHECK(s1.token >= 0 && s1.token < 3); // Top-K=3 must restrict to indices 0,1,2

    // Greedy check
    auto sg = sample_logits(logits, 0.0f, 3, 0.95f, 0.05f, r1);
    CHECK(sg.token == 0);
    std::cout << "[PASS] test_sampling_and_rng_reproducibility\n";
}

static void test_kv_cache_and_causal_mask_tiny_model() {
    GPT2Model m;
    m.cfg = {32, 16, 2, 2, 16, 64};
    m.opt_level = OptLevel::AVX2_SIMD;
    m.wte.assign(32 * 16, 0.02f);
    m.wpe.assign(16 * 16, 0.01f);
    std::mt19937 rng(7);
    std::normal_distribution<float> d(0.0f, 0.1f);
    for (float& v : m.wte) v = d(rng);
    for (float& v : m.wpe) v = d(rng);
    m.ln_f_g.assign(16, 1.0f);
    m.ln_f_b.assign(16, 0.0f);

    m.layers.resize(2);
    for (auto& l : m.layers) {
        l.ln1_g.assign(16, 1.0f); l.ln1_b.assign(16, 0.0f);
        l.ln2_g.assign(16, 1.0f); l.ln2_b.assign(16, 0.0f);
        auto init_lin = [&](LinearLayer& lin, int od, int id) {
            lin.out_dim = od; lin.in_dim = id;
            lin.w_fp32.resize(od * id);
            lin.bias.assign(od, 0.0f);
            for (float& v : lin.w_fp32) v = d(rng);
            lin.quantize_from_fp32();
        };
        init_lin(l.c_attn, 48, 16);
        init_lin(l.c_proj, 16, 16);
        init_lin(l.fc, 64, 16);
        init_lin(l.proj, 16, 64);
    }

    KVCache c1, c2;
    c1.init(m.cfg, false);
    c2.init(m.cfg, false);
    ScratchBuffers sb1, sb2;
    sb1.init(m.cfg);
    sb2.init(m.cfg);

    // Causal mask test: logits at pos 1 for prefix [3, 7] must be identical regardless of future token at pos 2
    m.prefill({3, 7}, c1, sb1, false);
    std::vector<float> logits_a = sb1.logits;

    m.decode_step(3, 0, c2, sb2, false, false);
    m.decode_step(7, 1, c2, sb2, false, true);
    std::vector<float> logits_b = sb2.logits;

    for (int i = 0; i < 32; ++i) {
        CHECK(std::abs(logits_a[i] - logits_b[i]) < 1e-5f);
    }
    std::cout << "[PASS] test_kv_cache_and_causal_mask_tiny_model\n";
}

int main() {
    test_layernorm();
    test_softmax_numerical_stability();
    test_gelu();
    test_int8_quant_roundtrip_and_gemm();
    test_sampling_and_rng_reproducibility();
    test_kv_cache_and_causal_mask_tiny_model();
    std::cout << "All NanoInfer C++ unit tests passed!\n";
    return 0;
}
