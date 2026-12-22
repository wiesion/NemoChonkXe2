#include "runtime/expert_store.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace nemo {
namespace {

ExpertLayout layout_of(const Checkpoint& ck, const ExpertRef& e) {
    if (!e.contiguous) throw std::runtime_error("expert store: expert tensors are not contiguous on disk");
    ExpertLayout l;
    l.bytes = e.bytes;
    uint64_t* dst[4] = {&l.w1, &l.w1_scale, &l.w2, &l.w2_scale};
    for (int i = 0; i < 4; ++i) *dst[i] = ck.tensors[e.tensors[i]].file_offset - e.file_offset;
    return l;
}

bool pread_all(int fd, uint8_t* dst, uint64_t n, uint64_t offset) {
    for (uint64_t done = 0; done < n;) {
        const ssize_t r = ::pread(fd, dst + done, n - done, off_t(offset + done));
        if (r <= 0) return false;
        done += uint64_t(r);
    }
    return true;
}

}  // namespace

ExpertStore::ExpertStore(sycl::context ctx, const Catalog& cat, const Checkpoint& ck, bool include_mtp, bool pinned)
    : ctx_(std::move(ctx)), cat_(cat), ck_(ck), include_mtp_(include_mtp && !cat.mtp_experts.empty()), pinned_(pinned) {
    experts_per_layer_ = int(cat.experts.at(0).size());
    layout_ = layout_of(ck, cat.experts[0][0]);
    // Every expert must share the in-slot layout so kernels can use fixed offsets.
    auto check = [&](const ExpertRef& e) {
        const ExpertLayout l = layout_of(ck, e);
        if (l.w1 != layout_.w1 || l.w1_scale != layout_.w1_scale || l.w2 != layout_.w2 || l.w2_scale != layout_.w2_scale)
            throw std::runtime_error("expert store: experts have different in-slot layouts");
    };
    for (const auto& layer : cat.experts)
        for (const auto& e : layer) check(e);
    for (const auto& e : cat.mtp_experts) check(e);

    if (!pinned_) return;
    const int n_layers = layers();
    const uint64_t layer_bytes = uint64_t(experts_per_layer_) * layout_.bytes;
    const auto t0 = std::chrono::steady_clock::now();
    for (int l = 0; l < n_layers; ++l) {
        auto* p = static_cast<uint8_t*>(sycl::malloc_host(layer_bytes, ctx_));
        if (!p) {
            for (auto* q : layer_ptrs_) sycl::free(q, ctx_);
            layer_ptrs_.clear();
            throw std::runtime_error("expert store: malloc_host failed for layer " + std::to_string(l) + " (" +
                                     std::to_string(layer_bytes >> 20) + " MiB); check memlock / host RAM");
        }
        layer_ptrs_.push_back(p);
    }
    alloc_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

ExpertStore::~ExpertStore() {
    for (auto* p : layer_ptrs_) sycl::free(p, ctx_);
}

std::vector<int> ExpertStore::open_shards() const {
    std::vector<int> fds;
    for (const auto& path : ck_.shards) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            for (int f : fds) ::close(f);
            throw std::runtime_error("expert store: cannot open " + path);
        }
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        fds.push_back(fd);
    }
    return fds;
}

LoadStats ExpertStore::load(int threads) {
    if (!pinned_) throw std::logic_error("expert store: load() needs the pinned host copy");
    struct Job {
        int shard;
        uint64_t offset;
        uint8_t* dst;
    };
    std::vector<Job> jobs;
    for (int l = 0; l < layers(); ++l)
        for (int e = 0; e < experts_per_layer_; ++e) jobs.push_back({ref(l, e).shard, ref(l, e).file_offset, expert(l, e)});
    const std::vector<int> fds = open_shards();

    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    const uint64_t n = layout_.bytes;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (size_t i = next++; i < jobs.size() && !failed; i = next++) {
                const Job& j = jobs[i];
                if (!pread_all(fds[j.shard], j.dst, n, j.offset)) failed = true;
                // Drop the page-cache copy: the data now lives in pinned memory.
                ::posix_fadvise(fds[j.shard], off_t(j.offset), off_t(n), POSIX_FADV_DONTNEED);
            }
        });
    for (auto& th : pool) th.join();
    for (int fd : fds) ::close(fd);
    if (failed) throw std::runtime_error("expert store: read failed");

    LoadStats s;
    s.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    s.bytes = uint64_t(jobs.size()) * n;
    s.alloc_seconds = alloc_seconds_;
    return s;
}

LoadStats ExpertStore::load_direct(const std::vector<DirectLoad>& jobs, int threads) {
    threads = std::max(1, threads);
    const uint64_t n = layout_.bytes;
    auto* staging = static_cast<uint8_t*>(sycl::malloc_host(uint64_t(threads) * n, ctx_));
    if (!staging) throw std::runtime_error("expert store: malloc_host failed for the staging buffers");
    std::vector<int> fds;
    try {
        fds = open_shards();
    } catch (...) {
        sycl::free(staging, ctx_);
        throw;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string err;
    auto fail = [&](const std::string& what) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!failed.exchange(true)) err = what;
    };
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, buf = staging + uint64_t(t) * n] {
            try {
                for (size_t i = next++; i < jobs.size() && !failed; i = next++) {
                    const DirectLoad& j = jobs[i];
                    const ExpertRef& r = ref(j.layer, j.expert);
                    if (!pread_all(fds[size_t(r.shard)], buf, n, r.file_offset)) return fail("read failed");
                    j.q->memcpy(j.dst, buf, n).wait_and_throw();
                    ::posix_fadvise(fds[size_t(r.shard)], off_t(r.file_offset), off_t(n), POSIX_FADV_DONTNEED);
                }
            } catch (const std::exception& e) {
                fail(e.what());
            }
        });
    for (auto& th : pool) th.join();
    for (int fd : fds) ::close(fd);
    sycl::free(staging, ctx_);
    if (failed) throw std::runtime_error("expert store: direct load to VRAM failed: " + err);

    LoadStats s;
    s.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    s.bytes = uint64_t(jobs.size()) * n;
    return s;
}

}  // namespace nemo
