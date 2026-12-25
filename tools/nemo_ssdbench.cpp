// SSD expert-read benchmark: O_DIRECT reads of whole routed experts (3.34 MB) from the checkpoint,
// in the pattern of SSD-backed decode: n random experts per layer, the next layer only after the
// previous one has landed. Also sequential full-queue throughput (prefill streaming).
//   nemo_ssdbench --model DIR [--threads 16] [--seconds 2] [--split-kb 1024]
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu/cpu_moe.hpp"
#include "model/catalog.hpp"
#include "model/config.hpp"
#include "model/safetensors.hpp"

int main(int argc, char** argv) {
    std::string model;
    int threads = 16;
    double seconds = 2;
    uint64_t split = 1024 << 10;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s == "--model" && i + 1 < argc) model = argv[++i];
        else if (s == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (s == "--seconds" && i + 1 < argc) seconds = std::stod(argv[++i]);
        else if (s == "--split-kb" && i + 1 < argc) split = std::stoull(argv[++i]) << 10;
        else model.clear(), i = argc;
    }
    if (model.empty()) {
        std::fprintf(stderr, "usage: nemo_ssdbench --model DIR [--threads N] [--seconds S] [--split-kb K]\n");
        return 2;
    }
    try {
        const auto cfg = nemo::load_model_config(model + "/params.json");
        const auto ck = nemo::open_checkpoint(model);
        const auto cat = nemo::build_catalog(cfg, ck);
        std::vector<int> fds;
        for (const auto& p : ck.shards) {
            const int fd = ::open(p.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (fd < 0) throw std::runtime_error("cannot open with O_DIRECT: " + p);
            fds.push_back(fd);
        }
        constexpr uint64_t A = 4096;
        const uint64_t buf_bytes = (cat.expert_bytes + 2 * A + A - 1) / A * A;
        constexpr int kMax = 64;
        auto* buf = static_cast<uint8_t*>(std::aligned_alloc(A, buf_bytes * kMax));
        nemo::cpu::ThreadPool pool(threads);
        pool.set_spin_us(200);
        struct Part { int fd; uint64_t off, len; uint8_t* dst; };
        std::vector<Part> parts;
        std::atomic<bool> bad{false};
        auto read_batch = [&](const std::vector<const nemo::ExpertRef*>& es) {
            parts.clear();
            for (size_t i = 0; i < es.size(); ++i) {
                const uint64_t a = es[i]->file_offset / A * A, b = (es[i]->file_offset + es[i]->bytes + A - 1) / A * A;
                for (uint64_t o = a; o < b; o += split)
                    parts.push_back({fds[size_t(es[i]->shard)], o, std::min(split, b - o), buf + i * buf_bytes + (o - a)});
            }
            pool.parallel_for(int(parts.size()), [&](int i) {
                const Part& p = parts[size_t(i)];
                if (::pread(p.fd, p.dst, p.len, off_t(p.off)) < ssize_t(p.len) - ssize_t(A)) bad = true;
            });
        };
        std::mt19937 rng(std::random_device{}());
        using Clock = std::chrono::steady_clock;
        std::printf("%d reader threads, %llu KiB requests\n", threads, (unsigned long long)(split >> 10));
        for (int n : {1, 2, 3, 5, 10, 64}) {
            std::vector<double> ms;
            const auto t0 = Clock::now();
            size_t layer = 0;
            while (std::chrono::duration<double>(Clock::now() - t0).count() < seconds) {
                std::vector<const nemo::ExpertRef*> es;
                const auto& L = cat.experts[layer++ % cat.experts.size()];
                if (n == 64) {  // consecutive experts
                    const size_t s = rng() % (512 - 64);
                    for (int i = 0; i < n; ++i) es.push_back(&L[s + size_t(i)]);
                } else {
                    for (int i = 0; i < n; ++i) es.push_back(&L[rng() % 512]);
                }
                const auto a = Clock::now();
                read_batch(es);
                ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - a).count());
            }
            std::sort(ms.begin(), ms.end());
            double sum = 0;
            for (double v : ms) sum += v;
            std::printf("  %2d experts %s: median %7.2f ms, p95 %7.2f ms, %6.2f GB/s, x28 layers %7.1f ms/token\n", n,
                        n == 64 ? "sequential" : "random    ", ms[ms.size() / 2], ms[ms.size() * 95 / 100],
                        double(n) * double(cat.expert_bytes) * double(ms.size()) / 1e6 / sum, 28 * sum / double(ms.size()));
        }
        if (bad) throw std::runtime_error("short or failed read");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
