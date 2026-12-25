// CPU cold-expert path benchmark: top-10 MXFP4 experts per layer from a >1 GB pool
// of real experts (defeats the 64 MB L3), checked against the FP64 reference,
// for every instruction set of this CPU. Without --model: random weights.
//   nemo_cpubench [--model DIR] [--pool N] [--iters N]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "cpu/cpu_moe.hpp"
#include "model/catalog.hpp"
#include "model/config.hpp"
#include "model/safetensors.hpp"
#include "ref/ref_ops.hpp"

int main(int argc, char** argv) {
    std::string model;
    int pool_n = 400, iters = 40;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--model" && i + 1 < argc) model = argv[++i];
        else if (s == "--pool" && i + 1 < argc) pool_n = std::stoi(argv[++i]);
        else if (s == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: nemo_cpubench [--model DIR] [--pool N] [--iters N]\n");
            return 2;
        }
    }
    try {
        using nemo::cpu::Isa;
        if (nemo::cpu::isa() == Isa::None) throw std::runtime_error("AVX2 or AVX-512 required");
        const uint64_t slot = 3342336;
        std::vector<uint8_t> pool(slot * pool_n);
        std::mt19937 rng(5);
        if (model.empty()) {  // random codes, block scales 2^-9..2^-2
            std::printf("no --model: random weights\n");
            for (size_t i = 0; i + 4 <= pool.size(); i += 4) {
                const uint32_t v = uint32_t(rng());
                std::memcpy(&pool[i], &v, 4);
            }
            for (int i = 0; i < pool_n; ++i) {
                uint8_t* p = pool.data() + uint64_t(i) * slot;
                for (size_t j = 1572864; j < 1671168; ++j) p[j] = uint8_t(118 + (p[j] & 7));
                for (size_t j = 3244032; j < slot; ++j) p[j] = uint8_t(118 + (p[j] & 7));
            }
        } else {
            const auto cfg = nemo::load_model_config(model + "/params.json");
            const auto ck = nemo::open_checkpoint(model);
            const auto cat = nemo::build_catalog(cfg, ck);
            if (cat.expert_bytes != slot) throw std::runtime_error("unexpected expert size");
            for (int i = 0; i < pool_n; ++i) {
                const auto& ref = cat.experts[i % cat.experts.size()][rng() % 512];
                nemo::TensorInfo span = ck.tensors[ref.tensors[0]];
                span.file_offset = ref.file_offset;
                span.nbytes = ref.bytes;
                nemo::read_tensor(ck, span, pool.data() + uint64_t(i) * slot);
            }
        }
        constexpr int E = 10;
        std::vector<float> z(768), gate(E), y(768), scratch(E * 4096);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : z) v = nd(rng);
        for (auto& v : gate) v = 0.316f;

        // Correctness vs FP64 reference on the first 10 experts.
        std::vector<const uint8_t*> slots(E);
        for (int e = 0; e < E; ++e) slots[e] = pool.data() + uint64_t(e) * slot;
        std::vector<float> ref(768, 0.f), h(4096), t(768);
        for (int e = 0; e < E; ++e) {
            nemo::ref::gemv_mxfp4(slots[e] + 0, slots[e] + 1572864, z.data(), h.data(), 4096, 768);
            for (auto& v : h) v = nemo::ref::clamped_relu2(v);
            nemo::ref::gemv_mxfp4(slots[e] + 1671168, slots[e] + 3244032, h.data(), t.data(), 768, 4096);
            for (int i = 0; i < 768; ++i) ref[i] += gate[e] * t[i];
        }

        // Batched rows: 9 rows (> 8 per expert, so both group sizes run) sharing the 10 experts.
        constexpr int R = 9;
        std::vector<float> zr(R * 768), yr(R * 768), pg(E * R, 0.316f), rs;
        for (auto& v : zr) v = nd(rng);
        std::vector<int> off(E + 1), prow(E * R);
        for (int e = 0; e <= E; ++e) off[e] = e * R;
        for (int p = 0; p < E * R; ++p) prow[p] = p % R;

        std::vector<float> y0, yr0;  // results of the first instruction set
        bool same = true;
        const Isa top = nemo::cpu::isa();
        for (Isa isa : {Isa::Avx512, Isa::Avx2}) {
        if (isa > top || !nemo::cpu::isa_supported(isa)) continue;
        nemo::cpu::set_isa(isa);
        for (int threads : {1, 2, 4, 6, 8, 12, 24}) {
            nemo::cpu::ThreadPool tp(threads);
            for (int e = 0; e < E; ++e) slots[e] = pool.data() + uint64_t(e) * slot;  // reference experts
            nemo::cpu::experts_forward(tp, slots.data(), gate.data(), E, z.data(), y.data(), scratch.data());
            double num = 0, den = 0;
            for (int i = 0; i < 768; ++i) {
                num += (y[i] - ref[i]) * double(y[i] - ref[i]);
                den += double(ref[i]) * ref[i];
            }
            nemo::cpu::experts_forward_rows(tp, slots.data(), E, off.data(), prow.data(), pg.data(), zr.data(), 768, R, yr.data(), 768, rs);
            if (y0.empty()) y0 = y, yr0 = yr;
            same = same && !std::memcmp(y0.data(), y.data(), y.size() * 4) && !std::memcmp(yr0.data(), yr.data(), yr.size() * 4);
            std::vector<double> ts;
            for (int it = 0; it < iters; ++it) {
                for (int e = 0; e < E; ++e) slots[e] = pool.data() + uint64_t(rng() % pool_n) * slot;
                const auto t0 = std::chrono::steady_clock::now();
                nemo::cpu::experts_forward(tp, slots.data(), gate.data(), E, z.data(), y.data(), scratch.data());
                ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(ts.begin(), ts.end());
            const double s = ts[ts.size() / 2];
            std::printf("%-7s %2d threads: %7.1f us/layer (top-10) = %5.1f GB/s, x28 = %5.1f ms/token full-miss, rms_rel %.2e\n",
                        nemo::cpu::isa_name(isa), threads, s * 1e6, E * slot / 1e9 / s, 28 * s * 1e3, std::sqrt(num / den));
        }
        }
        std::printf("results across instruction sets and thread counts: %s\n", same ? "bit-identical" : "DIFFERENT");
        return same ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
