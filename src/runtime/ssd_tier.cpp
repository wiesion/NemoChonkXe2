#include "runtime/ssd_tier.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <chrono>
#include <stdexcept>
#include <string>

namespace nemo {

SsdTier::SsdTier(sycl::context ctx, const Catalog& cat, const Checkpoint& ck, double ram_gb, int io_threads)
    : ctx_(std::move(ctx)), io_(std::max(1, io_threads)) {
    E_ = int(cat.experts.at(0).size());
    bytes_ = cat.expert_bytes;
    for (const auto& layer : cat.experts)
        for (const auto& e : layer) {
            if (!e.contiguous || e.bytes != bytes_) throw std::runtime_error("SSD tier: expert tensors are not contiguous on disk");
            refs_.push_back(e);
            head_.push_back(uint16_t(e.file_offset % kAlign));
        }
    stride_ = (bytes_ + kAlign - 1 + kAlign - 1) / kAlign * kAlign;
    where_.assign(refs_.size(), -1);
    const int n = int(std::min<double>(ram_gb * 1e9 / double(stride_), double(refs_.size())));
    if (n < 64) throw std::runtime_error("--ssd-ram-gb is too small");
    reserve_ = uint64_t(refs_.size()) * bytes_;
    void* r = ::mmap(nullptr, reserve_, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (r == MAP_FAILED) throw std::runtime_error("SSD tier: cannot reserve the expert address range");
    base_ = static_cast<uint8_t*>(r);
    try {
        for (int i = 0; i < n; i += kPerAlloc) {
            const uint64_t b = uint64_t(std::min(kPerAlloc, n - i)) * stride_;
            // Not malloc_host: O_DIRECT into the driver's own host allocations fails with EFAULT (BMG,
            // compute-runtime 26.44). Imported anonymous memory takes direct reads and full-speed DMA.
            void* p = ::mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) throw std::runtime_error("SSD tier: RAM cache allocation failed; lower --ssd-ram-gb");
            ::madvise(p, b, MADV_HUGEPAGE);
            sycl::ext::oneapi::experimental::prepare_for_device_copy(p, b, ctx_);
            mem_.emplace_back(static_cast<uint8_t*>(p), b);
        }
        for (const auto& path : ck.shards) {
            int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (fd < 0) {  // file system without O_DIRECT
                direct_ = false;
                fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            }
            if (fd < 0) throw std::runtime_error("SSD tier: cannot open " + path);
            fds_.push_back(fd);
        }
    } catch (...) {
        for (int fd : fds_) ::close(fd);
    for (auto& [p, b] : mem_) {
        sycl::ext::oneapi::experimental::release_from_device_copy(p, ctx_);
        ::munmap(p, b);
    }
        ::munmap(base_, reserve_);
        throw;
    }
    slot_.resize(size_t(n));
}

SsdTier::~SsdTier() {
    for (int fd : fds_) ::close(fd);
    for (auto& [p, b] : mem_) {
        sycl::ext::oneapi::experimental::release_from_device_copy(p, ctx_);
        ::munmap(p, b);
    }
    ::munmap(base_, reserve_);
}

int SsdTier::victim() const {
    int best = -1;
    for (int s = 0; s < int(slot_.size()); ++s) {
        const Slot& a = slot_[size_t(s)];
        if (a.pins || a.loading) continue;
        if (a.id < 0) return s;
        if (best < 0 || a.score < slot_[size_t(best)].score || (a.score == slot_[size_t(best)].score && a.stamp < slot_[size_t(best)].stamp))
            best = s;
    }
    return best;
}

// Reads the experts assigned to `slots` (marked loading). Called without mu_.
void SsdTier::read(const std::vector<int>& slots) {
    struct Part {
        int fd;
        uint64_t off, len, need;
        uint8_t* dst;
    };
    std::vector<Part> parts;
    for (int s : slots) {
        const ExpertRef& r = refs_[size_t(slot_[size_t(s)].id)];
        const uint64_t a = r.file_offset / kAlign * kAlign, end = r.file_offset + r.bytes, b = (end + kAlign - 1) / kAlign * kAlign;
        for (uint64_t o = a; o < b; o += kSplit)
            parts.push_back({fds_[size_t(r.shard)], o, std::min(kSplit, b - o), std::min(o + kSplit, end) - o, data(s) + (o - a)});
    }
    std::atomic<bool> bad{false};
    std::atomic<int> err{0};
    std::lock_guard<std::mutex> lk(io_mu_);
    const auto t0 = std::chrono::steady_clock::now();
    io_.parallel_for(int(parts.size()), [&](int i) {
        const Part& p = parts[size_t(i)];
        // The last block of a file may be short, so only the expert's own bytes are required.
        const ssize_t r = ::pread(p.fd, p.dst, p.len, off_t(p.off));
        if (r < ssize_t(p.need)) {
            err = r < 0 ? errno : EIO;
            bad = true;
        }
    });
    st_.read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (bad) {  // never compute with a partly read expert
        std::fprintf(stderr, "[ssd] FATAL: reading experts from disk failed: %s\n", std::strerror(err));
        std::abort();
    }
}

void SsdTier::acquire(const int* ids, int n, const uint8_t** out, bool prefill) {
    std::vector<int> mine;
    {
        std::unique_lock<std::mutex> lk(mu_);
        if (!prefill) {
            inc_ *= 1.002;  // aging: one step per layer visit
            if (inc_ > 1e100) {
                for (auto& s : slot_) s.score /= inc_;
                inc_ = 1.0;
            }
        }
        // Pin what is here first, so that the misses below can't evict it.
        for (int i = 0; i < n; ++i)
            if (const int s = where_[size_t(ids[i])]; s >= 0) ++slot_[size_t(s)].pins;
        std::vector<int> miss;
        for (int i = 0; i < n; ++i) {
            const int s = where_[size_t(ids[i])];
            if (s < 0) {
                miss.push_back(ids[i]);
                continue;
            }
            slot_[size_t(s)].stamp = ++clock_;
            if (!prefill) slot_[size_t(s)].score += inc_;
        }
        for (int id : miss) {
            int s = where_[size_t(id)];  // another worker may have brought it in while we waited
            if (s < 0) {
                while ((s = victim()) < 0) {
                    cv_.wait(lk);
                    if (where_[size_t(id)] >= 0) break;
                }
                if (where_[size_t(id)] >= 0) {
                    ++slot_[size_t(where_[size_t(id)])].pins;
                    continue;
                }
                Slot& a = slot_[size_t(s)];
                if (a.id >= 0) where_[size_t(a.id)] = -1;
                a = Slot{id, 1, true, prefill ? 0.0 : inc_, ++clock_};
                where_[size_t(id)] = s;
                mine.push_back(s);
            } else {
                ++slot_[size_t(s)].pins;
            }
        }
        (prefill ? st_.pf_hits : st_.hits) += uint64_t(n) - miss.size();
        (prefill ? st_.pf_misses : st_.misses) += miss.size();
    }
    if (!mine.empty()) {
        read(mine);
        std::lock_guard<std::mutex> lk(mu_);
        for (int s : mine) slot_[size_t(s)].loading = false;
        cv_.notify_all();
    }
    std::unique_lock<std::mutex> lk(mu_);
    for (int i = 0; i < n; ++i) {
        const int s = where_[size_t(ids[i])];
        cv_.wait(lk, [&] { return !slot_[size_t(s)].loading; });  // read by another worker
        out[i] = expert_ptr(s);
    }
}

void SsdTier::release(const int* ids, int n) {
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < n; ++i) --slot_[size_t(where_[size_t(ids[i])])].pins;
    cv_.notify_all();
}

const uint8_t* SsdTier::try_acquire(int id) {
    std::lock_guard<std::mutex> lk(mu_);
    const int s = where_[size_t(id)];
    if (s < 0 || slot_[size_t(s)].loading) return nullptr;
    ++slot_[size_t(s)].pins;
    return expert_ptr(s);
}

void SsdTier::demote(int id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (const int s = where_[size_t(id)]; s >= 0) slot_[size_t(s)].score = 0;
}

void SsdTier::warm(const std::vector<int>& ids) {
    std::vector<const uint8_t*> p(64);
    const size_t n = std::min(ids.size(), slot_.size());
    for (size_t i = 0; i < n; i += 64) {
        const int k = int(std::min<size_t>(64, n - i));
        acquire(&ids[i], k, p.data(), true);
        release(&ids[i], k);
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < n; ++i)  // small prior in the given order
        if (const int s = where_[size_t(ids[i])]; s >= 0) slot_[size_t(s)].score = 1.0 - 0.5 * double(i) / double(n);
    st_ = {};
}

SsdTier::Stats SsdTier::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

}  // namespace nemo
