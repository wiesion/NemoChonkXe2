#include "cpu/cpu_moe.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace nemo::cpu {

// ---- ThreadPool -------------------------------------------------------------

ThreadPool::ThreadPool(int threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        ++generation_;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::worker_loop() {
    uint64_t seen = 0;
    while (true) {
        const std::function<void(int)>* job;
        int n;
        if (const int us = spin_us_.load(std::memory_order_relaxed); us > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            long spins = 0;
            while (generation_.load(std::memory_order_acquire) == seen) {
                _mm_pause();
                if ((++spins & 255) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(us)) break;
            }
        }
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return generation_ != seen; });
            seen = generation_;
            if (stop_) return;
            job = job_;
            n = n_;
        }
        for (int i = next_++; i < n; i = next_++) (*job)(i);
        active_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void ThreadPool::parallel_for(int n, const std::function<void(int)>& fn) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        job_ = &fn;
        n_ = n;
        next_ = 0;
        active_ = int(workers_.size());
        ++generation_;
    }
    cv_.notify_all();
    for (int i = next_++; i < n; i = next_++) fn(i);
    while (active_.load(std::memory_order_acquire) != 0) _mm_pause();
}

// ---- Instruction set --------------------------------------------------------

bool isa_supported(Isa i) {
    if (i == Isa::Avx512) return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    if (i == Isa::Avx2) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return true;
}

const char* isa_name(Isa i) { return i == Isa::Avx512 ? "AVX-512" : i == Isa::Avx2 ? "AVX2" : "none"; }

static Isa detect_isa() {
    Isa best = isa_supported(Isa::Avx512) ? Isa::Avx512 : isa_supported(Isa::Avx2) ? Isa::Avx2 : Isa::None;
    if (const char* v = std::getenv("NEMO_CPU_ISA")) {  // can only lower the detected level
        if (!std::strcmp(v, "none")) best = Isa::None;
        else if (!std::strcmp(v, "avx2")) best = std::min(best, Isa::Avx2);
        else if (std::strcmp(v, "avx512")) throw std::runtime_error("NEMO_CPU_ISA must be avx512, avx2 or none");
    }
    return best;
}

static std::atomic<Isa>& isa_state() {
    static std::atomic<Isa> s{detect_isa()};
    return s;
}
Isa isa() { return isa_state().load(std::memory_order_relaxed); }
void set_isa(Isa i) {
    if (!isa_supported(i)) throw std::runtime_error(std::string(isa_name(i)) + " is not supported by this CPU");
    isa_state().store(i);
}

// ---- MXFP4 kernels ----------------------------------------------------------

namespace {

constexpr int kLatent = 768, kHidden = 4096;
constexpr uint64_t kW1 = 0, kW1S = 1572864, kW2 = 1671168, kW2S = 3244032;

inline float e8m0(uint8_t s) {
    const uint32_t u = uint32_t(s) << 23;  // 2^(s-127); s == 0 flushes to 0
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float clamped_relu2(float x) {
    const float t = 16.f * std::tanh(x / 16.f);
    return t > 0.f ? t * t : 0.f;
}

// Deinterleave x per 32-block: [16 even | 16 odd], matching (low, high) nibbles.
void deinterleave(const float* x, float* out, int n) {
    for (int b = 0; b < n / 32; ++b)
        for (int i = 0; i < 16; ++i) {
            out[b * 32 + i] = x[b * 32 + 2 * i];
            out[b * 32 + 16 + i] = x[b * 32 + 2 * i + 1];
        }
}

__attribute__((target("avx512f,avx512bw"))) inline float row_dot_avx512(const uint8_t* packed, const uint8_t* scales,
                                                                        const float* xd, int k) {
    const __m512 lut = _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
    const __m512i mask = _mm512_set1_epi32(0xF);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    const int blocks = k / 32;
    int b = 0;
    for (; b + 1 < blocks; b += 2) {
        _mm_prefetch(reinterpret_cast<const char*>(packed + b * 16 + 512), _MM_HINT_T0);
        const __m512i v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + b * 16)));
        const __m512i v1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + b * 16 + 16)));
        const __m512 lo0 = _mm512_permutexvar_ps(_mm512_and_si512(v0, mask), lut);
        const __m512 hi0 = _mm512_permutexvar_ps(_mm512_srli_epi32(v0, 4), lut);
        const __m512 lo1 = _mm512_permutexvar_ps(_mm512_and_si512(v1, mask), lut);
        const __m512 hi1 = _mm512_permutexvar_ps(_mm512_srli_epi32(v1, 4), lut);
        __m512 d0 = _mm512_mul_ps(lo0, _mm512_loadu_ps(xd + b * 32));
        d0 = _mm512_fmadd_ps(hi0, _mm512_loadu_ps(xd + b * 32 + 16), d0);
        __m512 d1 = _mm512_mul_ps(lo1, _mm512_loadu_ps(xd + b * 32 + 32));
        d1 = _mm512_fmadd_ps(hi1, _mm512_loadu_ps(xd + b * 32 + 48), d1);
        acc0 = _mm512_fmadd_ps(d0, _mm512_set1_ps(e8m0(scales[b])), acc0);
        acc1 = _mm512_fmadd_ps(d1, _mm512_set1_ps(e8m0(scales[b + 1])), acc1);
    }
    for (; b < blocks; ++b) {
        const __m512i v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + b * 16)));
        const __m512 lo0 = _mm512_permutexvar_ps(_mm512_and_si512(v0, mask), lut);
        const __m512 hi0 = _mm512_permutexvar_ps(_mm512_srli_epi32(v0, 4), lut);
        __m512 d0 = _mm512_mul_ps(lo0, _mm512_loadu_ps(xd + b * 32));
        d0 = _mm512_fmadd_ps(hi0, _mm512_loadu_ps(xd + b * 32 + 16), d0);
        acc0 = _mm512_fmadd_ps(d0, _mm512_set1_ps(e8m0(scales[b])), acc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

// Same as row_dot_avx512 for nx vectors (nx <= 8) with one weight decode: each out[j] is computed
// with exactly the operation order of row_dot_avx512(packed, scales, xd[j], k).
__attribute__((target("avx512f,avx512bw"))) inline void row_dot_multi_avx512(const uint8_t* packed, const uint8_t* scales,
                                                                             const float* const* xd, int nx, float* out, int k) {
    const __m512 lut = _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
    const __m512i mask = _mm512_set1_epi32(0xF);
    __m512 acc0[8], acc1[8];
    for (int j = 0; j < 8; ++j) acc0[j] = acc1[j] = _mm512_setzero_ps();
    const int blocks = k / 32;
    int b = 0;
    for (; b + 1 < blocks; b += 2) {
        _mm_prefetch(reinterpret_cast<const char*>(packed + b * 16 + 512), _MM_HINT_T0);
        const __m512i v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + b * 16)));
        const __m512i v1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + b * 16 + 16)));
        const __m512 lo0 = _mm512_permutexvar_ps(_mm512_and_si512(v0, mask), lut);
        const __m512 hi0 = _mm512_permutexvar_ps(_mm512_srli_epi32(v0, 4), lut);
        const __m512 lo1 = _mm512_permutexvar_ps(_mm512_and_si512(v1, mask), lut);
        const __m512 hi1 = _mm512_permutexvar_ps(_mm512_srli_epi32(v1, 4), lut);
        const __m512 s0 = _mm512_set1_ps(e8m0(scales[b])), s1 = _mm512_set1_ps(e8m0(scales[b + 1]));
        for (int j = 0; j < nx; ++j) {
            const float* x = xd[j];
            __m512 d0 = _mm512_mul_ps(lo0, _mm512_loadu_ps(x + b * 32));
            d0 = _mm512_fmadd_ps(hi0, _mm512_loadu_ps(x + b * 32 + 16), d0);
            __m512 d1 = _mm512_mul_ps(lo1, _mm512_loadu_ps(x + b * 32 + 32));
            d1 = _mm512_fmadd_ps(hi1, _mm512_loadu_ps(x + b * 32 + 48), d1);
            acc0[j] = _mm512_fmadd_ps(d0, s0, acc0[j]);
            acc1[j] = _mm512_fmadd_ps(d1, s1, acc1[j]);
        }
    }
    if (b < blocks) {
        const __m512i v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + b * 16)));
        const __m512 lo0 = _mm512_permutexvar_ps(_mm512_and_si512(v0, mask), lut);
        const __m512 hi0 = _mm512_permutexvar_ps(_mm512_srli_epi32(v0, 4), lut);
        const __m512 s0 = _mm512_set1_ps(e8m0(scales[b]));
        for (int j = 0; j < nx; ++j) {
            __m512 d0 = _mm512_mul_ps(lo0, _mm512_loadu_ps(xd[j] + b * 32));
            d0 = _mm512_fmadd_ps(hi0, _mm512_loadu_ps(xd[j] + b * 32 + 16), d0);
            acc0[j] = _mm512_fmadd_ps(d0, s0, acc0[j]);
        }
    }
    for (int j = 0; j < nx; ++j) out[j] = _mm512_reduce_add_ps(_mm512_add_ps(acc0[j], acc1[j]));
}

// AVX2 + FMA version of the two kernels above. Each 16-lane register becomes a pair of 8-lane
// ones and the operation order (including the final reduction) is the same, so results match the
// AVX-512 kernels bit for bit (checked by nemo_cpubench). The nibbles are looked up as int8 2*E2M1
// (exact) and the factor 1/2 moves into the power-of-two block scale.
__attribute__((target("avx2,fma"), always_inline)) inline void dot_avx2(const uint8_t* packed, const uint8_t* scales,
                                                                        const float* const* xd, int nx, float* out, int k) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask = _mm_set1_epi8(0xF);
    __m256 acc[8][2][2];  // [vector][even/odd block][low/high 8 lanes]
    for (int j = 0; j < nx; ++j)
        for (int o = 0; o < 2; ++o) acc[j][o][0] = acc[j][o][1] = _mm256_setzero_ps();
    const int blocks = k / 32;
    for (int b = 0; b < blocks; ++b) {
        if ((b & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(packed + b * 16 + 512), _MM_HINT_T0);
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + b * 16));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(v, mask));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(v, 4), mask));
        const __m256 lo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        const __m256 lo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        const __m256 hi0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        const __m256 hi1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        const __m256 s = _mm256_set1_ps(0.5f * e8m0(scales[b]));
        for (int j = 0; j < nx; ++j) {
            const float* x = xd[j] + b * 32;
            __m256 d0 = _mm256_mul_ps(lo0, _mm256_loadu_ps(x));
            __m256 d1 = _mm256_mul_ps(lo1, _mm256_loadu_ps(x + 8));
            d0 = _mm256_fmadd_ps(hi0, _mm256_loadu_ps(x + 16), d0);
            d1 = _mm256_fmadd_ps(hi1, _mm256_loadu_ps(x + 24), d1);
            acc[j][b & 1][0] = _mm256_fmadd_ps(d0, s, acc[j][b & 1][0]);
            acc[j][b & 1][1] = _mm256_fmadd_ps(d1, s, acc[j][b & 1][1]);
        }
    }
    for (int j = 0; j < nx; ++j) {
        const __m256 r = _mm256_add_ps(_mm256_add_ps(acc[j][0][0], acc[j][1][0]), _mm256_add_ps(acc[j][0][1], acc[j][1][1]));
        __m128 q = _mm_add_ps(_mm256_castps256_ps128(r), _mm256_extractf128_ps(r, 1));
        q = _mm_add_ps(q, _mm_movehl_ps(q, q));
        out[j] = _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1)));
    }
}

__attribute__((target("avx2,fma"))) float row_dot_avx2(const uint8_t* packed, const uint8_t* scales, const float* xd, int k) {
    float out;
    dot_avx2(packed, scales, &xd, 1, &out, k);
    return out;
}

__attribute__((target("avx2,fma"))) void row_dot_multi_avx2(const uint8_t* packed, const uint8_t* scales, const float* const* xd,
                                                            int nx, float* out, int k) {
    dot_avx2(packed, scales, xd, nx, out, k);
}

using RowDot = float (*)(const uint8_t*, const uint8_t*, const float*, int);
using RowDotMulti = void (*)(const uint8_t*, const uint8_t*, const float* const*, int, float*, int);
RowDot row_dot_fn() { return isa() == Isa::Avx512 ? row_dot_avx512 : row_dot_avx2; }
RowDotMulti row_dot_multi_fn() { return isa() == Isa::Avx512 ? row_dot_multi_avx512 : row_dot_multi_avx2; }

}  // namespace

void experts_forward(ThreadPool& pool, const uint8_t* const* slots, const float* gate, int n_experts, const float* z,
                     float* y, float* scratch) {
    const RowDot row_dot = row_dot_fn();
    alignas(64) float zd[kLatent];
    deinterleave(z, zd, kLatent);

    // Stage 1: 64-row tasks per expert.
    constexpr int kUpTile = 64;
    const int up_tasks_per_e = kHidden / kUpTile;
    pool.parallel_for(n_experts * up_tasks_per_e, [&](int task) {
        const int e = task / up_tasks_per_e;
        const int r0 = (task % up_tasks_per_e) * kUpTile;
        const uint8_t* slot = slots[e];
        float* h = scratch + size_t(e) * kHidden;
        for (int r = r0; r < r0 + kUpTile; ++r)
            h[r] = clamped_relu2(row_dot(slot + kW1 + size_t(r) * (kLatent / 2), slot + kW1S + size_t(r) * (kLatent / 32), zd, kLatent));
    });

    // Deinterleave hidden activations in place per expert (cheap: 40K floats).
    std::vector<float> hd(size_t(n_experts) * kHidden);
    for (int e = 0; e < n_experts; ++e) deinterleave(scratch + size_t(e) * kHidden, hd.data() + size_t(e) * kHidden, kHidden);

    // Stage 2: 32-row tasks, all experts per row (gate-weighted sum in registers).
    constexpr int kDownTile = 32;
    pool.parallel_for(kLatent / kDownTile, [&](int task) {
        const int r0 = task * kDownTile;
        for (int r = r0; r < r0 + kDownTile; ++r) {
            float acc = 0.f;
            for (int e = 0; e < n_experts; ++e) {
                const uint8_t* slot = slots[e];
                acc += gate[e] * row_dot(slot + kW2 + size_t(r) * (kHidden / 2), slot + kW2S + size_t(r) * (kHidden / 32),
                                                hd.data() + size_t(e) * kHidden, kHidden);
            }
            y[r] = acc;
        }
    });
}

// Batched rows: nu unique experts (sorted), expert u used by pairs [off[u], off[u+1]) with
// (row, gate). Weight rows are decoded once for all pairs of their expert (up to 8 at a time).
void experts_forward_rows(ThreadPool& pool, const uint8_t* const* uslots, int nu, const int* off, const int* prow,
                          const float* pgate, const float* z, int ld_z, int nrows, float* y, int ld_y, std::vector<float>& scratch) {
    const int npair = off[nu];
    if (npair == 0) return;
    const RowDotMulti row_dot_multi = row_dot_multi_fn();
    scratch.resize(size_t(nrows) * kLatent + size_t(npair) * kHidden * 2);
    float* zd = scratch.data();
    float* h = zd + size_t(nrows) * kLatent;
    float* hd = h + size_t(npair) * kHidden;
    for (int r = 0; r < nrows; ++r) deinterleave(z + size_t(r) * ld_z, zd + size_t(r) * kLatent, kLatent);
    constexpr int kUpTile = 64;
    const int up_tasks_per_e = kHidden / kUpTile;
    pool.parallel_for(nu * up_tasks_per_e, [&](int task) {
        const int u = task / up_tasks_per_e;
        const int r0 = (task % up_tasks_per_e) * kUpTile;
        const uint8_t* slot = uslots[u];
        for (int p0 = off[u]; p0 < off[u + 1]; p0 += 8) {
            const int nx = std::min(8, off[u + 1] - p0);
            const float* xs[8];
            for (int j = 0; j < nx; ++j) xs[j] = zd + size_t(prow[p0 + j]) * kLatent;
            float o[8];
            for (int r = r0; r < r0 + kUpTile; ++r) {
                row_dot_multi(slot + kW1 + size_t(r) * (kLatent / 2), slot + kW1S + size_t(r) * (kLatent / 32), xs, nx, o, kLatent);
                for (int j = 0; j < nx; ++j) h[size_t(p0 + j) * kHidden + r] = clamped_relu2(o[j]);
            }
        }
    });
    pool.parallel_for(npair, [&](int p) { deinterleave(h + size_t(p) * kHidden, hd + size_t(p) * kHidden, kHidden); });
    constexpr int kDownTile = 16;
    pool.parallel_for(kLatent / kDownTile, [&](int task) {
        const int r0 = task * kDownTile;
        std::vector<float> acc(static_cast<size_t>(nrows));
        for (int r = r0; r < r0 + kDownTile; ++r) {
            std::fill(acc.begin(), acc.end(), 0.f);
            for (int u = 0; u < nu; ++u) {  // sorted experts: a row's sum order does not depend on the other rows
                const uint8_t* slot = uslots[u];
                for (int p0 = off[u]; p0 < off[u + 1]; p0 += 8) {
                    const int nx = std::min(8, off[u + 1] - p0);
                    const float* xs[8];
                    for (int j = 0; j < nx; ++j) xs[j] = hd + size_t(p0 + j) * kHidden;
                    float o[8];
                    row_dot_multi(slot + kW2 + size_t(r) * (kHidden / 2), slot + kW2S + size_t(r) * (kHidden / 32), xs, nx, o, kHidden);
                    for (int j = 0; j < nx; ++j) acc[size_t(prow[p0 + j])] += pgate[p0 + j] * o[j];
                }
            }
            for (int q = 0; q < nrows; ++q) y[size_t(q) * ld_y + r] = acc[size_t(q)];
        }
    });
}

}  // namespace nemo::cpu
