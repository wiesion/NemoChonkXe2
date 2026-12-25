// SSD-backed routed experts (--ssd-ram-gb G): for hosts whose RAM can't hold all 47.9 GB.
//
// The checkpoint on disk is the full expert set; a pinned RAM cache of G GB holds the most used
// ones (LFU with aging). Every expert keeps a unique *address* in a reserved, inaccessible range,
// so the engine's pointer tables, the router's tagged slots and the sort order of the CPU workers
// work as in the all-in-RAM mode. Nothing may dereference such an address: the CPU workers resolve
// it with acquire() (reading missing experts with O_DIRECT) and release() it after use. The GPU
// never reads the RAM cache zero-copy; prefill copies experts through a VRAM slab.
#pragma once

#include <sycl/sycl.hpp>

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <vector>

#include "cpu/cpu_moe.hpp"
#include "model/catalog.hpp"
#include "model/safetensors.hpp"

namespace nemo {

class SsdTier {
public:
    struct Stats {
        uint64_t hits = 0, misses = 0;  // experts asked for by the CPU workers (decode)
        uint64_t pf_hits = 0, pf_misses = 0;
        double read_ms = 0;             // time inside read batches
    };

    SsdTier(sycl::context ctx, const Catalog& cat, const Checkpoint& ck, double ram_gb, int io_threads);
    ~SsdTier();
    SsdTier(const SsdTier&) = delete;
    SsdTier& operator=(const SsdTier&) = delete;

    const uint8_t* address(int layer, int e) const { return base_ + (uint64_t(layer) * E_ + uint64_t(e)) * bytes_; }
    int id_of(const uint8_t* address) const { return int(uint64_t(address - base_) / bytes_); }
    int id(int layer, int e) const { return layer * E_ + e; }
    int slots() const { return int(slot_.size()); }
    bool direct() const { return direct_; }

    // Resolves n distinct expert ids to pinned RAM, reading the missing ones; each stays put until
    // release(). prefill = true: missing experts don't displace the decode working set for long.
    void acquire(const int* ids, int n, const uint8_t** out, bool prefill = false);
    void release(const int* ids, int n);
    // Pins an expert only if it is in RAM already (nullptr otherwise); no I/O.
    const uint8_t* try_acquire(int id);
    // Now also cached in VRAM: first in line for eviction.
    void demote(int id);
    // Reads the given experts into the free slots (most important first).
    void warm(const std::vector<int>& ids);

    Stats stats() const;

private:
    struct Slot {
        int id = -1;
        int pins = 0;
        bool loading = false;
        double score = 0;
        uint64_t stamp = 0;
    };
    uint8_t* data(int s) const { return mem_[size_t(s / kPerAlloc)].first + uint64_t(s % kPerAlloc) * stride_; }
    const uint8_t* expert_ptr(int s) const { return data(s) + head_[size_t(slot_[size_t(s)].id)]; }
    int victim() const;
    void read(const std::vector<int>& slots);

    static constexpr int kPerAlloc = 256;
    static constexpr uint64_t kAlign = 4096, kSplit = 512 << 10;
    sycl::context ctx_;
    int E_ = 0;
    uint64_t bytes_ = 0, stride_ = 0, reserve_ = 0;
    uint8_t* base_ = nullptr;       // PROT_NONE
    std::vector<std::pair<uint8_t*, uint64_t>> mem_;  // imported for device copies
    std::vector<ExpertRef> refs_;   // by id
    std::vector<uint16_t> head_;    // file_offset % kAlign: where the expert starts in its slot
    std::vector<Slot> slot_;
    std::vector<int> where_;        // id -> slot or -1
    std::vector<int> fds_;
    bool direct_ = true;
    double inc_ = 1.0;
    uint64_t clock_ = 0;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::mutex io_mu_;
    cpu::ThreadPool io_;
    Stats st_;
};

}  // namespace nemo
