// Phase 1 device probe + bandwidth benchmarks.
//
//   nemo_probe [--size-mib N] [--host-gib N] [--iters N] [--skip-host]
//
// Measures, per GPU: VRAM read bandwidth (kernel), D2D copy, H2D/D2H memcpy from
// pinned host memory at several transfer sizes (incl. one routed expert, 3.19 MiB),
// zero-copy kernel reads of malloc_host memory, kernel submit round-trip latency,
// concurrent H2D on all GPUs, and host DRAM read bandwidth (AVX-512 or AVX2, all threads).
#include <immintrin.h>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "device/devices.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Args {
    size_t size_mib = 1024;
    size_t host_gib = 4;
    int iters = 10;
    bool skip_host = false;
};

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", s.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (s == "--size-mib") a.size_mib = std::stoul(next());
        else if (s == "--host-gib") a.host_gib = std::stoul(next());
        else if (s == "--iters") a.iters = std::stoi(next());
        else if (s == "--skip-host") a.skip_host = true;
        else {
            std::fprintf(stderr, "usage: nemo_probe [--size-mib N] [--host-gib N] [--iters N] [--skip-host]\n");
            std::exit(2);
        }
    }
    return a;
}

double event_seconds(const sycl::event& e) {
    const auto t0 = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto t1 = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return double(t1 - t0) * 1e-9;
}

// Median of device-timed runs.
template <typename F>
double median_seconds(int iters, F&& submit) {
    std::vector<double> t;
    submit().wait();  // warm-up
    for (int i = 0; i < iters; ++i) {
        sycl::event e = submit();
        e.wait();
        t.push_back(event_seconds(e));
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

class ReadKernel;

// Streams `bytes` from `src` (device or host USM) with 16-byte loads in a grid-stride loop.
sycl::event read_kernel(sycl::queue& q, const sycl::uint4* src, size_t bytes, uint32_t* sink, size_t global) {
    const size_t n = bytes / sizeof(sycl::uint4);
    return q.parallel_for<ReadKernel>(
        sycl::nd_range<1>(global, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t gid = it.get_global_id(0);
            const size_t stride = it.get_global_range(0);
            sycl::uint4 acc{0, 0, 0, 0};
            for (size_t i = gid; i < n; i += stride) acc ^= src[i];
            const uint32_t r = acc.x() ^ acc.y() ^ acc.z() ^ acc.w();
            if (r == 0x9e3779b9u) sink[gid] = r;  // practically never true; defeats DCE
        });
}

void bench_gpu(nemo::GpuInfo& g, const Args& a) {
    sycl::queue q(g.dev, sycl::property_list{sycl::property::queue::enable_profiling{}, sycl::property::queue::in_order{}});
    const size_t bytes = a.size_mib << 20;
    std::printf("\n== GPU%d benchmarks (%zu MiB buffers, median of %d) ==\n", g.index, a.size_mib, a.iters);

    auto* dev_a = sycl::malloc_device<sycl::uint4>(bytes / 16, q);
    auto* dev_b = sycl::malloc_device<sycl::uint4>(bytes / 16, q);
    auto* host = static_cast<sycl::uint4*>(sycl::malloc_host(bytes, q));
    const size_t global = size_t(std::max<uint32_t>(g.eu_count, 64)) * 8 * 16 * 4;  // ~4 waves per thread slot
    auto* sink = sycl::malloc_device<uint32_t>(global, q);
    if (!dev_a || !dev_b || !host || !sink) {
        std::printf("allocation failed\n");
        return;
    }
    std::memset(host, 1, bytes);
    q.memset(dev_a, 2, bytes).wait();
    q.memset(dev_b, 3, bytes).wait();

    const double gbv = double(bytes) / 1e9;
    double t = median_seconds(a.iters, [&] { return read_kernel(q, dev_a, bytes, sink, global); });
    std::printf("  VRAM read (kernel, 16B loads)      %7.1f GB/s\n", gbv / t);
    t = median_seconds(a.iters, [&] { return q.memcpy(dev_b, dev_a, bytes); });
    std::printf("  D2D memcpy (read+write)           %7.1f GB/s  (%.1f GB/s moved)\n", gbv / t, 2 * gbv / t);
    t = median_seconds(a.iters, [&] { return read_kernel(q, host, bytes, sink, global); });
    std::printf("  zero-copy kernel read of host USM  %7.2f GB/s\n", gbv / t);

    const size_t sizes[] = {64ull << 10, 3342336, 16ull << 20, 64ull << 20, bytes};
    for (size_t s : sizes) {
        if (s > bytes) continue;
        const int it = s < (16u << 20) ? a.iters * 20 : a.iters;
        double h2d = median_seconds(it, [&] { return q.memcpy(dev_a, host, s); });
        double d2h = median_seconds(it, [&] { return q.memcpy(host, dev_a, s); });
        std::printf("  memcpy %9zu B  H2D %6.2f GB/s (%7.1f us)  D2H %6.2f GB/s (%7.1f us)%s\n", s, double(s) / 1e9 / h2d,
                    h2d * 1e6, double(s) / 1e9 / d2h, d2h * 1e6, s == 3342336 ? "  <- one routed expert" : "");
    }

    // Host-observed latency of a tiny kernel (submit -> complete), relevant for per-layer syncs.
    {
        std::vector<double> lat;
        for (int i = 0; i < 200; ++i) {
            auto t0 = Clock::now();
            q.single_task([=] { sink[0] = 0; }).wait();
            lat.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        }
        std::sort(lat.begin(), lat.end());
        std::printf("  empty kernel round trip (host)     p50 %.1f us, p90 %.1f us\n", lat[100], lat[180]);
    }
    // Host-observed latency of one expert-sized H2D copy including submission.
    {
        std::vector<double> lat;
        for (int i = 0; i < 100; ++i) {
            auto t0 = Clock::now();
            q.memcpy(dev_a, host, 3342336).wait();
            lat.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        }
        std::sort(lat.begin(), lat.end());
        std::printf("  expert H2D incl. submit (host)     p50 %.1f us, p90 %.1f us\n", lat[50], lat[90]);
    }

    sycl::free(dev_a, q);
    sycl::free(dev_b, q);
    sycl::free(host, q);
    sycl::free(sink, q);
}

void bench_concurrent_h2d(std::vector<nemo::GpuInfo>& gpus, const Args& a) {
    if (gpus.size() < 2) return;
    const size_t bytes = a.size_mib << 20;
    std::vector<sycl::queue> qs;
    std::vector<void*> dev, host;
    for (auto& g : gpus) {
        qs.emplace_back(g.dev, sycl::property_list{sycl::property::queue::in_order{}});
        dev.push_back(sycl::malloc_device(bytes, qs.back()));
        host.push_back(sycl::malloc_host(bytes, qs.back()));
        std::memset(host.back(), 1, bytes);
    }
    for (int dir = 0; dir < 2; ++dir) {
        double best = 0;
        for (int rep = 0; rep < 3; ++rep) {
            auto t0 = Clock::now();
            std::vector<sycl::event> ev;
            for (int r = 0; r < 4; ++r)
                for (size_t i = 0; i < qs.size(); ++i)
                    ev.push_back(dir == 0 ? qs[i].memcpy(dev[i], host[i], bytes) : qs[i].memcpy(host[i], dev[i], bytes));
            for (auto& e : ev) e.wait();
            double s = std::chrono::duration<double>(Clock::now() - t0).count();
            best = std::max(best, 4.0 * double(bytes) * double(qs.size()) / 1e9 / s);
        }
        std::printf("  concurrent %s on %zu GPUs       %7.2f GB/s aggregate\n", dir == 0 ? "H2D" : "D2H", qs.size(), best);
    }
    for (size_t i = 0; i < qs.size(); ++i) {
        sycl::free(dev[i], qs[i]);
        sycl::free(host[i], qs[i]);
    }
}

__attribute__((target("avx512f"))) uint64_t read_avx512(const uint8_t* p, size_t n) {
    __m512i acc = _mm512_setzero_si512();
    for (size_t i = 0; i + 256 <= n; i += 256) {
        __m512i a0 = _mm512_load_si512(p + i);
        __m512i a1 = _mm512_load_si512(p + i + 64);
        __m512i a2 = _mm512_load_si512(p + i + 128);
        __m512i a3 = _mm512_load_si512(p + i + 192);
        acc = _mm512_xor_si512(acc, _mm512_xor_si512(_mm512_xor_si512(a0, a1), _mm512_xor_si512(a2, a3)));
    }
    return uint64_t(_mm512_reduce_add_epi64(acc));
}

__attribute__((target("avx2"))) uint64_t read_avx2(const uint8_t* p, size_t n) {
    __m256i acc = _mm256_setzero_si256();
    for (size_t i = 0; i + 128 <= n; i += 128) {
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i));
        const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i + 32));
        const __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i + 64));
        const __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i + 96));
        acc = _mm256_xor_si256(acc, _mm256_xor_si256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(a2, a3)));
    }
    alignas(32) uint64_t v[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(v), acc);
    return v[0] + v[1] + v[2] + v[3];
}

void bench_host_dram(const Args& a) {
    const bool v512 = __builtin_cpu_supports("avx512f");
    if (!v512 && !__builtin_cpu_supports("avx2")) {
        std::printf("\n== Host DRAM read: skipped (needs AVX2 or AVX-512) ==\n");
        return;
    }
    const size_t bytes = a.host_gib << 30;
    auto* buf = static_cast<uint8_t*>(std::aligned_alloc(4096, bytes));
    if (!buf) {
        std::printf("host DRAM bench: allocation failed\n");
        return;
    }
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    // First touch in parallel.
    {
        std::vector<std::thread> th;
        for (unsigned t = 0; t < hw; ++t)
            th.emplace_back([=] {
                const size_t chunk = bytes / hw;
                std::memset(buf + t * chunk, int(t), chunk);
            });
        for (auto& x : th) x.join();
    }
    std::printf("\n== Host DRAM read (%s, %zu GiB) ==\n", v512 ? "AVX-512" : "AVX2", a.host_gib);
    for (unsigned nt : {1u, hw / 4, hw / 2, hw}) {
        if (nt == 0) continue;
        double best = 0;
        std::atomic<uint64_t> sink{0};
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<std::thread> th;
            auto t0 = Clock::now();
            for (unsigned t = 0; t < nt; ++t)
                th.emplace_back([&, t] {
                    const size_t chunk = (bytes / nt) & ~size_t(255);
                    sink += v512 ? read_avx512(buf + t * chunk, chunk) : read_avx2(buf + t * chunk, chunk);
                });
            for (auto& x : th) x.join();
            double s = std::chrono::duration<double>(Clock::now() - t0).count();
            best = std::max(best, double(bytes) / 1e9 / s);
        }
        std::printf("  %2u threads                         %7.1f GB/s%s\n", nt, best, sink == 42 ? " " : "");
    }
    std::free(buf);
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    auto gpus = nemo::enumerate_gpus();
    std::printf("Host: %.1f GiB total, %.1f GiB available, %u hardware threads\n",
                double(nemo::host_mem_total()) / (1ull << 30), double(nemo::host_mem_available()) / (1ull << 30),
                std::thread::hardware_concurrency());
    if (gpus.empty()) {
        std::printf("No Level Zero GPUs found (check /dev/dri and ONEAPI_DEVICE_SELECTOR).\n");
        return 1;
    }
    for (const auto& g : gpus) std::printf("%s", nemo::describe(g).c_str());
    for (auto& g : gpus) bench_gpu(g, a);
    if (gpus.size() > 1) {
        std::printf("\n== Multi-GPU ==\n");
        bench_concurrent_h2d(gpus, a);
    }
    if (!a.skip_host) bench_host_dram(a);
    return 0;
}
