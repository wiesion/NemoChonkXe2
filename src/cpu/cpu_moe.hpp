// CPU cold-expert path: AVX-512 or AVX2 MXFP4 expert FFN over pinned host memory.
//
// Same math and slot layout as kernels/mxfp4_expert_esimd.hpp (FP32 accumulation,
// exact E2M1 lookup), so it doubles as a fast CPU reference. The GPU sends the
// 768-float latent (3 KB) instead of pulling 3.34 MB of weights over PCIe.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nemo::cpu {

// Persistent worker pool with a blocking parallel_for (work stealing via an atomic counter).
class ThreadPool {
public:
    explicit ThreadPool(int threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Runs fn(i) for i in [0, n) across the pool (caller thread participates).
    void parallel_for(int n, const std::function<void(int)>& fn);
    int size() const { return int(workers_.size()) + 1; }
    // Workers busy-wait this long for the next job before sleeping (low-latency hot loops).
    void set_spin_us(int us) { spin_us_.store(us); }

private:
    void worker_loop();
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    const std::function<void(int)>* job_ = nullptr;
    std::atomic<int> next_{0};
    int n_ = 0;
    std::atomic<int> active_{0};
    std::atomic<uint64_t> generation_{0};
    std::atomic<int> spin_us_{0};
    bool stop_ = false;
};

// Instruction set of the expert kernels: the best one the CPU has (NEMO_CPU_ISA=avx512|avx2|none
// lowers it, for tests). AVX2 and AVX-512 give bit-identical results. Isa::None: no CPU path.
enum class Isa { None = 0, Avx2 = 1, Avx512 = 2 };
Isa isa();
bool isa_supported(Isa i);
const char* isa_name(Isa i);
void set_isa(Isa i);  // benchmarks/tests; throws if the CPU lacks it

// y[768] = sum_e gate[e] * W2_e act(W1_e z) for n_experts slots (on-disk layout).
// scratch must hold n_experts * 4096 floats.
void experts_forward(ThreadPool& pool, const uint8_t* const* slots, const float* gate, int n_experts, const float* z,
                     float* y, float* scratch);

// Batched rows (multi-session decode): nu unique experts uslots (sorted), expert u used by
// pairs [off[u], off[u+1]) of (row prow[p], gate pgate[p]); z rows ld_z apart; writes all nrows
// rows of y (ld_y apart; rows without CPU experts get 0). Each expert is read once for all rows.
void experts_forward_rows(ThreadPool& pool, const uint8_t* const* uslots, int nu, const int* off, const int* prow,
                          const float* pgate, const float* z, int ld_z, int nrows, float* y, int ld_y, std::vector<float>& scratch);

}  // namespace nemo::cpu
