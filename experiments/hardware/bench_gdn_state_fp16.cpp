// ============================================================================
// bench_gdn_state_fp16.cpp -- GDN Recurrent State (d_recr_ssm_state) FP16 /
// BF16-RNE vs FP32 Speed & 32K-Step Numerical Stability Study on Intel Arc A750.
//
// Matches launch_deltanet_conv_recurrent_t2 (src/gpu_kernels.hpp):
//   - 30 GDN layers, 32 V-heads (SSM_DT_RANK=32), 128x128 state (SSM_D_STATE=128)
//   - Per-layer state: 32 * 128 * 128 = 524,288 elems (2.0 MiB FP32 / 1.0 MiB 16-bit)
//   - 30 layers total: 60 MiB FP32 / 30 MiB 16-bit
//   - MTP verify (NT=2) with first_ssm_state: read S + write F + write S = 3x state
//     (188.74 MB FP32 vs 94.37 MB FP16/BF16 per step)
//   - Without first_ssm_state: read S + write S = 2x state
//     (125.83 MB FP32 vs 62.91 MB FP16/BF16 per step)
//
// Build (Main Agent):
//   icpx -fsycl -O3 -std=c++20 -fsycl-targets=spir64_gen -Xs '-device acm-g10' \
//     experiments/hardware/bench_gdn_state_fp16.cpp -o /tmp/bench_gdn_state_fp16
// Run:
//   ONEAPI_DEVICE_SELECTOR=level_zero:gpu /tmp/bench_gdn_state_fp16
// ============================================================================
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../../src/qwen4_config.hpp"

using namespace qwen4;

static constexpr int SG_SIZE     = 16;
static constexpr int WG_SIZE     = 256;
static constexpr int ROWS_PER_SG = SSM_D_STATE / (WG_SIZE / SG_SIZE); // 8
static constexpr size_t LAYER_ELEMS =
    static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE * SSM_D_STATE; // 524,288

enum class StateFmt { FP32, BF16_RNE, FP16 };

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = sycl::bit_cast<uint32_t>(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
    return sycl::bit_cast<float>(static_cast<uint32_t>(h) << 16);
}

template <StateFmt Fmt>
struct StateIO;

template <>
struct StateIO<StateFmt::FP32> {
    using Elem = float;
    static inline sycl::float4 load4(const Elem * row, int idx4) {
        return reinterpret_cast<const sycl::float4 *>(row)[idx4];
    }
    static inline void store4(Elem * row, int idx4, const sycl::float4 & v) {
        reinterpret_cast<sycl::float4 *>(row)[idx4] = v;
    }
};

template <>
struct StateIO<StateFmt::BF16_RNE> {
    using Elem = uint16_t;
    static inline sycl::float4 load4(const Elem * row, int idx4) {
        const sycl::ushort4 h = reinterpret_cast<const sycl::ushort4 *>(row)[idx4];
        return sycl::float4(bf16_to_f32(h.x()), bf16_to_f32(h.y()),
                            bf16_to_f32(h.z()), bf16_to_f32(h.w()));
    }
    static inline void store4(Elem * row, int idx4, const sycl::float4 & v) {
        sycl::ushort4 h(f32_to_bf16_rne(v.x()), f32_to_bf16_rne(v.y()),
                        f32_to_bf16_rne(v.z()), f32_to_bf16_rne(v.w()));
        reinterpret_cast<sycl::ushort4 *>(row)[idx4] = h;
    }
};

template <>
struct StateIO<StateFmt::FP16> {
    using Elem = sycl::half;
    static inline sycl::float4 load4(const Elem * row, int idx4) {
        const sycl::half4 h = reinterpret_cast<const sycl::half4 *>(row)[idx4];
        return h.convert<float>();
    }
    static inline void store4(Elem * row, int idx4, const sycl::float4 & v) {
        reinterpret_cast<sycl::half4 *>(row)[idx4] = v.convert<sycl::half>();
    }
};

// ============================================================================
// Part A: NT=2 GDN recurrent core matching launch_deltanet_conv_recurrent_t2
// ============================================================================
template <StateFmt Fmt, bool WriteFirst>
static void launch_gdn_t2_layer(
        sycl::queue & q,
        const float * q_in,    // [2][32][128] (already L2-normed)
        const float * k_in,    // [2][32][128] (already L2-normed)
        const float * v_in,    // [2][32][128]
        const float * dec_in,  // [2][32]
        const float * beta_in, // [2][32]
        typename StateIO<Fmt>::Elem * ssm_state,       // [32][128][128]
        typename StateIO<Fmt>::Elem * first_ssm_state, // [32][128][128] or nullptr
        float * out_buf) {     // [2][32][128]
    using IO = StateIO<Fmt>;
    using Elem = typename IO::Elem;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(SSM_D_STATE));

    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(SSM_DT_RANK) * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int vh    = static_cast<int>(item.get_group(0));
            const int sg_id = static_cast<int>(sg.get_group_id()[0]);
            const int lid   = static_cast<int>(sg.get_local_id()[0]);

            const float * q0_ptr = q_in + static_cast<size_t>(vh) * SSM_D_STATE;
            const float * q1_ptr = q_in + static_cast<size_t>(SSM_DT_RANK + vh) * SSM_D_STATE;
            const float * k0_ptr = k_in + static_cast<size_t>(vh) * SSM_D_STATE;
            const float * k1_ptr = k_in + static_cast<size_t>(SSM_DT_RANK + vh) * SSM_D_STATE;
            const float * v0_ptr = v_in + static_cast<size_t>(vh) * SSM_D_STATE;
            const float * v1_ptr = v_in + static_cast<size_t>(SSM_DT_RANK + vh) * SSM_D_STATE;

            const sycl::float4 q0a = reinterpret_cast<const sycl::float4 *>(q0_ptr)[lid];
            const sycl::float4 q0b = reinterpret_cast<const sycl::float4 *>(q0_ptr)[16 + lid];
            const sycl::float4 k0a = reinterpret_cast<const sycl::float4 *>(k0_ptr)[lid];
            const sycl::float4 k0b = reinterpret_cast<const sycl::float4 *>(k0_ptr)[16 + lid];
            const sycl::float4 q1a = reinterpret_cast<const sycl::float4 *>(q1_ptr)[lid];
            const sycl::float4 q1b = reinterpret_cast<const sycl::float4 *>(q1_ptr)[16 + lid];
            const sycl::float4 k1a = reinterpret_cast<const sycl::float4 *>(k1_ptr)[lid];
            const sycl::float4 k1b = reinterpret_cast<const sycl::float4 *>(k1_ptr)[16 + lid];

            const float dec0  = dec_in[vh];
            const float dec1  = dec_in[SSM_DT_RANK + vh];
            const float beta0 = beta_in[vh];
            const float beta1 = beta_in[SSM_DT_RANK + vh];
            const sycl::float4 dec0_v(dec0);
            const sycl::float4 dec1_v(dec1);

            const size_t vh_off = static_cast<size_t>(vh) * SSM_D_STATE * SSM_D_STATE;
            Elem * S_vh = ssm_state + vh_off;
            Elem * F_vh = first_ssm_state ? (first_ssm_state + vh_off) : nullptr;
            float * o0_ptr = out_buf + static_cast<size_t>(vh) * SSM_D_STATE;
            float * o1_ptr = out_buf + static_cast<size_t>(SSM_DT_RANK + vh) * SSM_D_STATE;

            for (int r = 0; r < ROWS_PER_SG; ++r) {
                const int j = sg_id * ROWS_PER_SG + r;
                Elem * s_row = S_vh + static_cast<size_t>(j) * SSM_D_STATE;
                sycl::float4 sv0 = IO::load4(s_row, lid) * dec0_v;
                sycl::float4 sv1 = IO::load4(s_row, 16 + lid) * dec0_v;

                // Token 0
                const float dot_sk0 =
                    sycl::fma(sv0.x(), k0a.x(), sycl::fma(sv0.y(), k0a.y(), sycl::fma(sv0.z(), k0a.z(), sycl::fma(sv0.w(), k0a.w(),
                    sycl::fma(sv1.x(), k0b.x(), sycl::fma(sv1.y(), k0b.y(), sycl::fma(sv1.z(), k0b.z(), sv1.w() * k0b.w())))))));
                const float sum_sk0 = sycl::reduce_over_group(sg, dot_sk0, sycl::plus<float>());
                const sycl::float4 del0_v((v0_ptr[j] - sum_sk0) * beta0);
                sv0 = sycl::fma(del0_v, k0a, sv0);
                sv1 = sycl::fma(del0_v, k0b, sv1);

                if constexpr (WriteFirst) {
                    Elem * f_row = F_vh + static_cast<size_t>(j) * SSM_D_STATE;
                    IO::store4(f_row, lid, sv0);
                    IO::store4(f_row, 16 + lid, sv1);
                }

                const float dot_sq0 =
                    sycl::fma(sv0.x(), q0a.x(), sycl::fma(sv0.y(), q0a.y(), sycl::fma(sv0.z(), q0a.z(), sycl::fma(sv0.w(), q0a.w(),
                    sycl::fma(sv1.x(), q0b.x(), sycl::fma(sv1.y(), q0b.y(), sycl::fma(sv1.z(), q0b.z(), sv1.w() * q0b.w())))))));
                const float sum_sq0 = sycl::reduce_over_group(sg, dot_sq0, sycl::plus<float>());
                if (lid == 0) o0_ptr[j] = sum_sq0 * q_scale;

                // Token 1 (in-register continuation)
                sv0 = sv0 * dec1_v;
                sv1 = sv1 * dec1_v;
                const float dot_sk1 =
                    sycl::fma(sv0.x(), k1a.x(), sycl::fma(sv0.y(), k1a.y(), sycl::fma(sv0.z(), k1a.z(), sycl::fma(sv0.w(), k1a.w(),
                    sycl::fma(sv1.x(), k1b.x(), sycl::fma(sv1.y(), k1b.y(), sycl::fma(sv1.z(), k1b.z(), sv1.w() * k1b.w())))))));
                const float sum_sk1 = sycl::reduce_over_group(sg, dot_sk1, sycl::plus<float>());
                const sycl::float4 del1_v((v1_ptr[j] - sum_sk1) * beta1);
                sv0 = sycl::fma(del1_v, k1a, sv0);
                sv1 = sycl::fma(del1_v, k1b, sv1);

                IO::store4(s_row, lid, sv0);
                IO::store4(s_row, 16 + lid, sv1);

                const float dot_sq1 =
                    sycl::fma(sv0.x(), q1a.x(), sycl::fma(sv0.y(), q1a.y(), sycl::fma(sv0.z(), q1a.z(), sycl::fma(sv0.w(), q1a.w(),
                    sycl::fma(sv1.x(), q1b.x(), sycl::fma(sv1.y(), q1b.y(), sycl::fma(sv1.z(), q1b.z(), sv1.w() * q1b.w())))))));
                const float sum_sq1 = sycl::reduce_over_group(sg, dot_sq1, sycl::plus<float>());
                if (lid == 0) o1_ptr[j] = sum_sq1 * q_scale;
            }
        });
}

// ============================================================================
// Part B: Multi-step numerical stability kernel (N consecutive steps on GPU,
//         round-tripping S through StateFmt storage after EVERY step!)
// ============================================================================
template <StateFmt Fmt>
static void launch_gdn_stability_chunk(
        sycl::queue & q,
        int n_steps,
        const float * q_seq,    // [n_steps][32][128]
        const float * k_seq,    // [n_steps][32][128]
        const float * v_seq,    // [n_steps][32][128]
        const float * dec_seq,  // [n_steps][32]
        const float * beta_seq, // [n_steps][32]
        typename StateIO<Fmt>::Elem * ssm_state, // [32][128][128]
        float * last_out) {     // [32][128]
    using IO = StateIO<Fmt>;
    using Elem = typename IO::Elem;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(SSM_D_STATE));

    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(SSM_DT_RANK) * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int vh    = static_cast<int>(item.get_group(0));
            const int sg_id = static_cast<int>(sg.get_group_id()[0]);
            const int lid   = static_cast<int>(sg.get_local_id()[0]);

            Elem * S_vh = ssm_state + static_cast<size_t>(vh) * SSM_D_STATE * SSM_D_STATE;
            float * o_ptr = last_out + static_cast<size_t>(vh) * SSM_D_STATE;

            for (int t = 0; t < n_steps; ++t) {
                const size_t step_vec_off =
                    (static_cast<size_t>(t) * SSM_DT_RANK + vh) * SSM_D_STATE;
                const float * q_ptr = q_seq + step_vec_off;
                const float * k_ptr = k_seq + step_vec_off;
                const float * v_ptr = v_seq + step_vec_off;
                const float dec  = dec_seq[static_cast<size_t>(t) * SSM_DT_RANK + vh];
                const float beta = beta_seq[static_cast<size_t>(t) * SSM_DT_RANK + vh];
                const sycl::float4 dec_v(dec);

                const sycl::float4 ka = reinterpret_cast<const sycl::float4 *>(k_ptr)[lid];
                const sycl::float4 kb = reinterpret_cast<const sycl::float4 *>(k_ptr)[16 + lid];
                const bool is_last = (t + 1 == n_steps);
                sycl::float4 qa(0.0f), qb(0.0f);
                if (is_last) {
                    qa = reinterpret_cast<const sycl::float4 *>(q_ptr)[lid];
                    qb = reinterpret_cast<const sycl::float4 *>(q_ptr)[16 + lid];
                }

                for (int r = 0; r < ROWS_PER_SG; ++r) {
                    const int j = sg_id * ROWS_PER_SG + r;
                    Elem * s_row = S_vh + static_cast<size_t>(j) * SSM_D_STATE;
                    sycl::float4 sv0 = IO::load4(s_row, lid) * dec_v;
                    sycl::float4 sv1 = IO::load4(s_row, 16 + lid) * dec_v;

                    const float dot_sk =
                        sycl::fma(sv0.x(), ka.x(), sycl::fma(sv0.y(), ka.y(), sycl::fma(sv0.z(), ka.z(), sycl::fma(sv0.w(), ka.w(),
                        sycl::fma(sv1.x(), kb.x(), sycl::fma(sv1.y(), kb.y(), sycl::fma(sv1.z(), kb.z(), sv1.w() * kb.w())))))));
                    const float sum_sk = sycl::reduce_over_group(sg, dot_sk, sycl::plus<float>());
                    const sycl::float4 del_v((v_ptr[j] - sum_sk) * beta);
                    sv0 = sycl::fma(del_v, ka, sv0);
                    sv1 = sycl::fma(del_v, kb, sv1);

                    // Round-trip through target storage format on EVERY step
                    IO::store4(s_row, lid, sv0);
                    IO::store4(s_row, 16 + lid, sv1);

                    if (is_last) {
                        const sycl::float4 rv0 = IO::load4(s_row, lid);
                        const sycl::float4 rv1 = IO::load4(s_row, 16 + lid);
                        const float dot_sq =
                            sycl::fma(rv0.x(), qa.x(), sycl::fma(rv0.y(), qa.y(), sycl::fma(rv0.z(), qa.z(), sycl::fma(rv0.w(), qa.w(),
                            sycl::fma(rv1.x(), qb.x(), sycl::fma(rv1.y(), qb.y(), sycl::fma(rv1.z(), qb.z(), rv1.w() * qb.w())))))));
                        const float sum_sq = sycl::reduce_over_group(sg, dot_sq, sycl::plus<float>());
                        if (lid == 0) o_ptr[j] = sum_sq * q_scale;
                    }
                }
            }
        });
}

// ============================================================================
// Deterministic PRNG + Metrics
// ============================================================================
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float uniform(float lo, float hi) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + u * (hi - lo));
    }
    float normal() {
        float u1 = std::max(1e-7f, uniform(0.0f, 1.0f));
        float u2 = uniform(0.0f, 1.0f);
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
    int    nan_inf = 0;
};

static ErrStats compare_vecs(const float * ref, const float * test, size_t n) {
    ErrStats st;
    double num = 0.0, den_r = 0.0, den_t = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float r = ref[i], t = test[i];
        if (!std::isfinite(t)) {
            ++st.nan_inf;
            continue;
        }
        double d = static_cast<double>(t) - static_cast<double>(r);
        st.max_abs = std::max(st.max_abs, std::abs(d));
        num   += d * d;
        den_r += static_cast<double>(r) * r;
        den_t += static_cast<double>(t) * t;
        dot   += static_cast<double>(r) * t;
    }
    st.rel_l2  = (den_r > 0.0) ? std::sqrt(num / den_r) : 0.0;
    st.cos_sim = (den_r > 0.0 && den_t > 0.0) ? (dot / std::sqrt(den_r * den_t)) : 0.0;
    return st;
}

template <typename Fn>
static double bench_median_ms(sycl::queue & q, int warmup, int samples, int iters_per_sample, Fn && fn) {
    for (int i = 0; i < warmup; ++i) fn();
    q.wait_and_throw();
    std::vector<double> times;
    times.reserve(samples);
    for (int s = 0; s < samples; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters_per_sample; ++i) fn();
        q.wait_and_throw();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters_per_sample;
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    auto dev = q.get_device();
    std::printf("=== GDN Recurrent State (d_recr_ssm_state) FP16 / BF16 vs FP32 Study ===\n");
    std::printf("Device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    std::printf("Config: %d layers x %d heads x %dx%d state (%.2f MiB FP32 / %.2f MiB 16-bit)\n\n",
                N_RECR_LAYERS, SSM_DT_RANK, SSM_D_STATE, SSM_D_STATE,
                N_RECR_LAYERS * LAYER_ELEMS * 4.0 / (1024.0 * 1024.0),
                N_RECR_LAYERS * LAYER_ELEMS * 2.0 / (1024.0 * 1024.0));

    // ------------------------------------------------------------------------
    // PART A: 30-layer NT=2 Speed Benchmark
    // ------------------------------------------------------------------------
    const size_t vec_elems = static_cast<size_t>(2) * SSM_DT_RANK * SSM_D_STATE;
    const size_t sc_elems  = static_cast<size_t>(2) * SSM_DT_RANK;
    std::vector<float> h_q(vec_elems), h_k(vec_elems), h_v(vec_elems);
    std::vector<float> h_dec(sc_elems), h_beta(sc_elems);
    Rng rng_a(0xA750BEEFULL);
    for (int t = 0; t < 2; ++t) {
        for (int vh = 0; vh < SSM_DT_RANK; ++vh) {
            float sq_q = 0.0f, sq_k = 0.0f;
            for (int d = 0; d < SSM_D_STATE; ++d) {
                size_t idx = (static_cast<size_t>(t) * SSM_DT_RANK + vh) * SSM_D_STATE + d;
                h_q[idx] = rng_a.normal();
                h_k[idx] = rng_a.normal();
                h_v[idx] = rng_a.normal();
                sq_q += h_q[idx] * h_q[idx];
                sq_k += h_k[idx] * h_k[idx];
            }
            float iq = 1.0f / std::sqrt(sq_q + RMS_EPS);
            float ik = 1.0f / std::sqrt(sq_k + RMS_EPS);
            for (int d = 0; d < SSM_D_STATE; ++d) {
                size_t idx = (static_cast<size_t>(t) * SSM_DT_RANK + vh) * SSM_D_STATE + d;
                h_q[idx] *= iq;
                h_k[idx] *= ik;
            }
            h_dec[t * SSM_DT_RANK + vh]  = rng_a.uniform(0.75f, 0.995f);
            h_beta[t * SSM_DT_RANK + vh] = rng_a.uniform(0.10f, 0.90f);
        }
    }

    float * d_q    = sycl::malloc_device<float>(vec_elems, q);
    float * d_k    = sycl::malloc_device<float>(vec_elems, q);
    float * d_v    = sycl::malloc_device<float>(vec_elems, q);
    float * d_dec  = sycl::malloc_device<float>(sc_elems, q);
    float * d_beta = sycl::malloc_device<float>(sc_elems, q);
    float * d_out  = sycl::malloc_device<float>(vec_elems, q);
    q.memcpy(d_q, h_q.data(), vec_elems * sizeof(float));
    q.memcpy(d_k, h_k.data(), vec_elems * sizeof(float));
    q.memcpy(d_v, h_v.data(), vec_elems * sizeof(float));
    q.memcpy(d_dec, h_dec.data(), sc_elems * sizeof(float));
    q.memcpy(d_beta, h_beta.data(), sc_elems * sizeof(float));

    const size_t total_elems = static_cast<size_t>(N_RECR_LAYERS) * LAYER_ELEMS;
    float *      d_s_f32  = sycl::malloc_device<float>(total_elems, q);
    float *      d_f_f32  = sycl::malloc_device<float>(total_elems, q);
    uint16_t *   d_s_bf16 = sycl::malloc_device<uint16_t>(total_elems, q);
    uint16_t *   d_f_bf16 = sycl::malloc_device<uint16_t>(total_elems, q);
    sycl::half * d_s_fp16 = sycl::malloc_device<sycl::half>(total_elems, q);
    sycl::half * d_f_fp16 = sycl::malloc_device<sycl::half>(total_elems, q);
    q.memset(d_s_f32, 0, total_elems * sizeof(float));
    q.memset(d_f_f32, 0, total_elems * sizeof(float));
    q.memset(d_s_bf16, 0, total_elems * sizeof(uint16_t));
    q.memset(d_f_bf16, 0, total_elems * sizeof(uint16_t));
    q.memset(d_s_fp16, 0, total_elems * sizeof(sycl::half));
    q.memset(d_f_fp16, 0, total_elems * sizeof(sycl::half));
    q.wait_and_throw();

    auto run_speed = [&]<StateFmt Fmt, bool WriteFirst>(const char * label, auto * s_buf, auto * f_buf, double ref_ms) -> double {
        double ms = bench_median_ms(q, 10, 7, 15, [&]() {
            for (int li = 0; li < N_RECR_LAYERS; ++li) {
                size_t off = static_cast<size_t>(li) * LAYER_ELEMS;
                launch_gdn_t2_layer<Fmt, WriteFirst>(
                    q, d_q, d_k, d_v, d_dec, d_beta,
                    s_buf + off, WriteFirst ? (f_buf + off) : nullptr, d_out);
            }
        });
        double bytes_per_elem = (Fmt == StateFmt::FP32) ? 4.0 : 2.0;
        double rw_mult = WriteFirst ? 3.0 : 2.0;
        double traffic_bytes = static_cast<double>(total_elems) * bytes_per_elem * rw_mult;
        double gbps = (traffic_bytes / 1e9) / (ms / 1e3);
        double us_per_layer = (ms * 1000.0) / N_RECR_LAYERS;
        double speedup = (ref_ms > 0.0) ? (ref_ms / ms) : 1.0;
        double saved = (ref_ms > 0.0) ? (ref_ms - ms) : 0.0;
        std::printf("  %-28s | %7.2f us/L | %6.3f ms/30L | %6.1f GB/s | %5.2fx | %+.3f ms\n",
                    label, us_per_layer, ms, gbps, speedup, -saved);
        return ms;
    };

    std::printf("=== PART A: 30-Layer NT=2 Speed Benchmark ===\n");
    std::printf("  %-28s | %12s | %13s | %11s | %6s | %s\n",
                "Mode", "us/layer", "30L ms/step", "Eff BW", "Speed", "Delta");
    std::printf("  ---------------------------------------------------------------------------------------------\n");
    double ref_wf = run_speed.operator()<StateFmt::FP32, true>("FP32  (3x: S+first_ssm)", d_s_f32, d_f_f32, 0.0);
    run_speed.operator()<StateFmt::BF16_RNE, true>("BF16  (3x: S+first_ssm)", d_s_bf16, d_f_bf16, ref_wf);
    run_speed.operator()<StateFmt::FP16, true>("FP16  (3x: S+first_ssm)", d_s_fp16, d_f_fp16, ref_wf);
    std::printf("  ---------------------------------------------------------------------------------------------\n");
    double ref_nf = run_speed.operator()<StateFmt::FP32, false>("FP32  (2x: S only)", d_s_f32, d_f_f32, 0.0);
    run_speed.operator()<StateFmt::BF16_RNE, false>("BF16  (2x: S only)", d_s_bf16, d_f_bf16, ref_nf);
    run_speed.operator()<StateFmt::FP16, false>("FP16  (2x: S only)", d_s_fp16, d_f_fp16, ref_nf);
    std::printf("\n");

    sycl::free(d_s_f32, q); sycl::free(d_f_f32, q);
    sycl::free(d_s_bf16, q); sycl::free(d_f_bf16, q);
    sycl::free(d_s_fp16, q); sycl::free(d_f_fp16, q);
    sycl::free(d_q, q); sycl::free(d_k, q); sycl::free(d_v, q);
    sycl::free(d_dec, q); sycl::free(d_beta, q); sycl::free(d_out, q);

    // ------------------------------------------------------------------------
    // PART B: Long-Sequence Numerical Stability (1K, 4K, 16K, 32K steps)
    // ------------------------------------------------------------------------
    std::printf("=== PART B: Long-Sequence Numerical Stability (1,024 -> 32,768 steps) ===\n");
    std::printf("  Heads 0..7  : fast decay       [0.500, 0.850]\n");
    std::printf("  Heads 8..15 : medium decay     [0.850, 0.970]\n");
    std::printf("  Heads 16..23: slow decay       [0.970, 0.995]\n");
    std::printf("  Heads 24..31: ultra-slow decay [0.995, 0.9995]\n\n");

    constexpr int CHUNK_STEPS = 1024;
    constexpr int TOTAL_STEPS = 32768;
    const size_t chunk_vec = static_cast<size_t>(CHUNK_STEPS) * SSM_DT_RANK * SSM_D_STATE;
    const size_t chunk_sc  = static_cast<size_t>(CHUNK_STEPS) * SSM_DT_RANK;
    const size_t out_elems = static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE;

    std::vector<float> h_qs(chunk_vec), h_ks(chunk_vec), h_vs(chunk_vec);
    std::vector<float> h_ds(chunk_sc), h_bs(chunk_sc);

    float *      dq_s  = sycl::malloc_device<float>(chunk_vec, q);
    float *      dk_s  = sycl::malloc_device<float>(chunk_vec, q);
    float *      dv_s  = sycl::malloc_device<float>(chunk_vec, q);
    float *      dd_s  = sycl::malloc_device<float>(chunk_sc, q);
    float *      db_s  = sycl::malloc_device<float>(chunk_sc, q);

    float *      ds32  = sycl::malloc_device<float>(LAYER_ELEMS, q);
    uint16_t *   dsbf  = sycl::malloc_device<uint16_t>(LAYER_ELEMS, q);
    sycl::half * dsf16 = sycl::malloc_device<sycl::half>(LAYER_ELEMS, q);
    float *      do32  = sycl::malloc_device<float>(out_elems, q);
    float *      dobf  = sycl::malloc_device<float>(out_elems, q);
    float *      dof16 = sycl::malloc_device<float>(out_elems, q);

    q.memset(ds32, 0, LAYER_ELEMS * sizeof(float));
    q.memset(dsbf, 0, LAYER_ELEMS * sizeof(uint16_t));
    q.memset(dsf16, 0, LAYER_ELEMS * sizeof(sycl::half));
    q.wait_and_throw();

    std::vector<float> ho32(out_elems), hobf(out_elems), hof16(out_elems);
    std::vector<float> hs32(LAYER_ELEMS), hsbf_f(LAYER_ELEMS), hsf16_f(LAYER_ELEMS);
    std::vector<uint16_t> hsbf_raw(LAYER_ELEMS);
    std::vector<sycl::half> hsf16_raw(LAYER_ELEMS);

    std::printf("  %-6s | %-6s | %10s %10s %10s %5s | %10s %10s %5s\n",
                "Step", "Fmt", "OutMaxAbs", "OutRelL2", "OutCosSim", "NaN",
                "StMaxAbs", "StRelL2", "StNaN");
    std::printf("  --------------------------------------------------------------------------------------\n");

    Rng rng_b(0x20261211ULL);
    for (int step_done = CHUNK_STEPS; step_done <= TOTAL_STEPS; step_done += CHUNK_STEPS) {
        for (int t = 0; t < CHUNK_STEPS; ++t) {
            bool spike = ((t & 63) == 37);
            for (int vh = 0; vh < SSM_DT_RANK; ++vh) {
                float sq_q = 0.0f, sq_k = 0.0f;
                size_t base = (static_cast<size_t>(t) * SSM_DT_RANK + vh) * SSM_D_STATE;
                for (int d = 0; d < SSM_D_STATE; ++d) {
                    float qv = rng_b.normal();
                    float kv = rng_b.normal();
                    float vv = rng_b.normal() * (spike ? 5.0f : 1.0f);
                    h_qs[base + d] = qv;
                    h_ks[base + d] = kv;
                    h_vs[base + d] = vv;
                    sq_q += qv * qv;
                    sq_k += kv * kv;
                }
                float iq = 1.0f / std::sqrt(sq_q + RMS_EPS);
                float ik = 1.0f / std::sqrt(sq_k + RMS_EPS);
                for (int d = 0; d < SSM_D_STATE; ++d) {
                    h_qs[base + d] *= iq;
                    h_ks[base + d] *= ik;
                }
                float dec = 0.9f;
                if (vh < 8)       dec = rng_b.uniform(0.500f, 0.850f);
                else if (vh < 16) dec = rng_b.uniform(0.850f, 0.970f);
                else if (vh < 24) dec = rng_b.uniform(0.970f, 0.995f);
                else              dec = rng_b.uniform(0.995f, 0.9995f);
                h_ds[static_cast<size_t>(t) * SSM_DT_RANK + vh] = dec;
                h_bs[static_cast<size_t>(t) * SSM_DT_RANK + vh] = rng_b.uniform(0.05f, 0.95f);
            }
        }

        q.memcpy(dq_s, h_qs.data(), chunk_vec * sizeof(float));
        q.memcpy(dk_s, h_ks.data(), chunk_vec * sizeof(float));
        q.memcpy(dv_s, h_vs.data(), chunk_vec * sizeof(float));
        q.memcpy(dd_s, h_ds.data(), chunk_sc * sizeof(float));
        q.memcpy(db_s, h_bs.data(), chunk_sc * sizeof(float));

        launch_gdn_stability_chunk<StateFmt::FP32>(q, CHUNK_STEPS, dq_s, dk_s, dv_s, dd_s, db_s, ds32, do32);
        launch_gdn_stability_chunk<StateFmt::BF16_RNE>(q, CHUNK_STEPS, dq_s, dk_s, dv_s, dd_s, db_s, dsbf, dobf);
        launch_gdn_stability_chunk<StateFmt::FP16>(q, CHUNK_STEPS, dq_s, dk_s, dv_s, dd_s, db_s, dsf16, dof16);

        if (step_done == 1024 || step_done == 4096 || step_done == 16384 || step_done == 32768) {
            q.memcpy(ho32.data(), do32, out_elems * sizeof(float));
            q.memcpy(hobf.data(), dobf, out_elems * sizeof(float));
            q.memcpy(hof16.data(), dof16, out_elems * sizeof(float));
            q.memcpy(hs32.data(), ds32, LAYER_ELEMS * sizeof(float));
            q.memcpy(hsbf_raw.data(), dsbf, LAYER_ELEMS * sizeof(uint16_t));
            q.memcpy(hsf16_raw.data(), dsf16, LAYER_ELEMS * sizeof(sycl::half));
            q.wait_and_throw();

            for (size_t i = 0; i < LAYER_ELEMS; ++i) {
                hsbf_f[i]  = bf16_to_f32(hsbf_raw[i]);
                hsf16_f[i] = static_cast<float>(hsf16_raw[i]);
            }

            ErrStats obf = compare_vecs(ho32.data(), hobf.data(), out_elems);
            ErrStats sbf = compare_vecs(hs32.data(), hsbf_f.data(), LAYER_ELEMS);
            ErrStats of16 = compare_vecs(ho32.data(), hof16.data(), out_elems);
            ErrStats sf16 = compare_vecs(hs32.data(), hsf16_f.data(), LAYER_ELEMS);

            std::printf("  %-6d | %-6s | %10.5f %10.5f %10.6f %5d | %10.5f %10.5f %5d\n",
                        step_done, "BF16", obf.max_abs, obf.rel_l2, obf.cos_sim, obf.nan_inf,
                        sbf.max_abs, sbf.rel_l2, sbf.nan_inf);
            std::printf("  %-6d | %-6s | %10.5f %10.5f %10.6f %5d | %10.5f %10.5f %5d\n",
                        step_done, "FP16", of16.max_abs, of16.rel_l2, of16.cos_sim, of16.nan_inf,
                        sf16.max_abs, sf16.rel_l2, sf16.nan_inf);

            if (step_done == 4096 || step_done == 32768) {
                const char * rnames[4] = {"fast[0.50-0.85]", "med [0.85-0.97]", "slow[0.97-0.995]", "ultr[0.995-.9995]"};
                std::printf("    Per-regime @ step %d:\n", step_done);
                for (int rg = 0; rg < 4; ++rg) {
                    size_t o_off = static_cast<size_t>(rg * 8) * SSM_D_STATE;
                    size_t o_cnt = static_cast<size_t>(8) * SSM_D_STATE;
                    ErrStats r_bf  = compare_vecs(ho32.data() + o_off, hobf.data() + o_off, o_cnt);
                    ErrStats r_f16 = compare_vecs(ho32.data() + o_off, hof16.data() + o_off, o_cnt);
                    std::printf("      %-18s | BF16 relL2=%.5f cos=%.6f | FP16 relL2=%.5f cos=%.6f\n",
                                rnames[rg], r_bf.rel_l2, r_bf.cos_sim, r_f16.rel_l2, r_f16.cos_sim);
                }
            }
        }
    }

    sycl::free(dq_s, q); sycl::free(dk_s, q); sycl::free(dv_s, q);
    sycl::free(dd_s, q); sycl::free(db_s, q);
    sycl::free(ds32, q); sycl::free(dsbf, q); sycl::free(dsf16, q);
    sycl::free(do32, q); sycl::free(dobf, q); sycl::free(dof16, q);
    return 0;
}
