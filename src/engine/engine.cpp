#include "engine/engine.hpp"
#include "engine/layout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <numeric>
#include <stdexcept>

#include <atomic>
#include <immintrin.h>

#include "cpu/cpu_moe.hpp"
#include "runtime/ssd_tier.hpp"
#include "kernels/gdp_decode.hpp"
#include "kernels/gdp_prefill.hpp"
#include "kernels/gemv_bf16_esimd.hpp"
#include "kernels/gemv_w8_esimd.hpp"
#include "kernels/gemm_w8a8_esimd.hpp"
#include "kernels/gemm_bf16_esimd.hpp"
#include "kernels/gemv_mt_esimd.hpp"
#include "kernels/moe_prefill.hpp"
#include "model/fp8.hpp"
#include "model/q8.hpp"
#include "kernels/mxfp4_expert_esimd.hpp"
#include "kernels/small_ops.hpp"
#include "kernels/sparse_mqa_decode.hpp"
#include "kernels/vision_ops.hpp"
#include "engine/mat.hpp"
#include "engine/tp_engine.hpp"
#include "runtime/kv_pool.hpp"
#include "kernels/sampling.hpp"
#include "model/gdp_layout.hpp"

namespace nemo {

namespace k = nemo::kernels;

namespace {
float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }
float bf16f(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
constexpr int D = 3072;
constexpr int QKVI = 4096 + 256 + 256 + 128 + 4;
}  // namespace

// Per-GPU state: queue, allocations, activation buffers.
struct Engine::Dev {
    sycl::queue* q = nullptr;
    int index = 0;
    // Prefill expert staging (GPUs whose cache misses experts): each MoE layer's uncached experts
    // are DMA-copied into one of 2 VRAM slabs on qc while the GPU computes (ring over stage_order).
    std::unique_ptr<sycl::queue> qc;
    std::unique_ptr<sycl::queue> q2;  // decode side queue (routed experts concurrent with the mixer)
    sycl::event join;
    std::vector<Block*> stage_order;
    uint8_t* slab[2] = {};
    int slab_slots = 0;  // experts per slab; a layer's uncached experts beyond it are read zero-copy
    sycl::event stage_copy[2], stage_done[2];
    sycl::event dyn_copies;  // dynamic-cache update in flight
    std::vector<Block*> dyn_touched;
    bool dyn_pending = false;
    long stage_issued = 0, stage_consumed = 0;
    std::vector<void*> allocs;
    uint64_t vram = 0;

    float *S = nullptr, *x = nullptr, *r = nullptr, *h = nullptr, *proj = nullptr, *mix = nullptr, *u = nullptr, *u2 = nullptr,
          *t = nullptr, *gz = nullptr, *y768 = nullptr, *yn768 = nullptr, *logits = nullptr, *xn = nullptr, *qi = nullptr,
          *wi = nullptr, *xq = nullptr;
    // prefill (batched) buffers, P = prefill chunk tokens
    float *pS = nullptr, *pX = nullptr, *pR = nullptr, *pProj = nullptr, *pMix = nullptr, *pU = nullptr, *pU2 = nullptr,
          *pT = nullptr, *pGz = nullptr, *pY768 = nullptr, *pYn768 = nullptr, *pGw = nullptr;
    int32_t* pIds = nullptr;
    const uint8_t** pSlots = nullptr;
    k::ActQ8 act;
    k::ActBF16 actf;  // FP16 activations for small batched GEMMs (M <= 16)
    std::unique_ptr<k::MoeScratch> moe;
    std::unique_ptr<k::MqaScratch> mqs_pf;  // attention scratch for prefill chunks
    std::unique_ptr<k::GdpScratch> gdp_pf;  // GDP phase buffers for prefill chunks
    float *pXn = nullptr, *pQi = nullptr, *pWi = nullptr;
    // last GPU: readout rows (post-norm hidden per chunk token), MTP buffers, verify logits
    const uint8_t** uSlots = nullptr;  // multi-token unique-expert path
    float* uG = nullptr;
    int32_t* uN = nullptr;
    sycl::half* uH = nullptr;
    float *pH = nullptr, *pHm = nullptr, *mtpH = nullptr, *mCat = nullptr, *mtp_h = nullptr, *mtp_hpre = nullptr, *vLog = nullptr,
          *bLog = nullptr;
    float* mtpC = nullptr;                          // MTP carry per session [sessions][D]
    float* specH[2] = {nullptr, nullptr};           // verify rows' hidden per micro-batch (pipelined MTP)
    int32_t *mrown = nullptr, *mrsess = nullptr;    // MTP fill rows (multi-session batch)
    sycl::half* eh = nullptr;
    int32_t *ids = nullptr, *tok = nullptr;
    float* gw = nullptr;
    const uint8_t** slots = nullptr;
    int32_t* host_ids = nullptr;
    float* host_w = nullptr;
    int32_t *seq = nullptr, *nmiss = nullptr;  // CPU cold-expert path: token seq copy, misses this layer
    int32_t* bseq[2] = {nullptr, nullptr};     // batched CPU miss path: job seq per micro-batch
    float *sampT = nullptr, *sampF = nullptr;  // last GPU: per-row sampling temperature / probability floor
    int32_t* bnmiss = nullptr;                 // [rows][16]
    uint64_t* argmax_part = nullptr;
    std::unique_ptr<k::MqaScratch> mqs;
    KvPool kv;      // paged FP8 KV of this GPU's attention layers (+ MTP on the last GPU)
    std::vector<std::unique_ptr<KvSeq>> kvs;  // per session
    int32_t* kv_tables = nullptr;              // device [sessions][cap_pages] (slices owned by kvs)
    int cap_pages = 0;
    int kv_layers = 0;
    int32_t *rown = nullptr, *rsess = nullptr;  // multi-session batch: per-row n and session (device [P])

    template <class T>
    T* dev(size_t n) {
        T* p = sycl::malloc_device<T>(n, *q);
        if (!p) throw std::runtime_error("device OOM on GPU" + std::to_string(index));
        allocs.push_back(p);
        vram += n * sizeof(T);
        return p;
    }
    template <class T>
    T* host(size_t n) {
        T* p = sycl::malloc_host<T>(n, *q);
        if (!p) throw std::runtime_error("host OOM");
        allocs.push_back(p);
        return p;
    }
    float* upload(const std::vector<float>& v) {
        float* d = dev<float>(v.size());
        q->memcpy(d, v.data(), v.size() * 4).wait();
        return d;
    }
    uint16_t* upload(const std::vector<uint16_t>& v) {
        uint16_t* d = dev<uint16_t>(v.size());
        q->memcpy(d, v.data(), v.size() * 2).wait();
        return d;
    }
    Mat mat(const std::vector<uint16_t>& v, int N, int K, bool w8) {
        Mat m;
        m.N = N;
        m.K = K;
        if (!w8) {
            m.bf16 = upload(v);
            return m;
        }
        const auto qm = q8::quantize_bf16(v.data(), N, K);
        // qs is padded to whole 32-row tiles with zero rows: the batched GEMM's 2D block loads
        // read full tiles, and out-of-bounds rows are NOT reliably zero-filled on BMG (page fault).
        const size_t padded = size_t(k::scales_pad(N)) * size_t(K);
        int8_t* dq = dev<int8_t>(padded);
        uint16_t* dd = dev<uint16_t>(qm.d.size());
        q->memset(dq + qm.qs.size(), 0, padded - qm.qs.size());
        q->memcpy(dq, qm.qs.data(), qm.qs.size());
        q->memcpy(dd, qm.d.data(), qm.d.size() * 2).wait();
        m.qs = dq;
        m.d = dd;
        m.dT = upload(k::transpose_scales(qm.d.data(), N, K));
        return m;
    }
    ~Dev() {
        if (!q) return;
        q->wait();
        if (mqs) mqs->free(*q);
        if (mqs_pf) mqs_pf->free(*q);
        if (gdp_pf) gdp_pf->free(*q);
        act.free(*q);
        actf.free(*q);
        if (moe) moe->free(*q);
        for (void* p : allocs) sycl::free(p, *q);
    }
};

struct Engine::Block {
    BlockSpec spec;
    int dev = 0;
    k::ReadCoef attn_read{}, ffn_read{}, moe_read{};
    k::WriteCoef attn_write{}, ffn_write{};
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* moe_pre_norm = nullptr;
    Mat gdp_proj;  // [18528][3072]
    Mat gdp_wo;    // [3072][1536]
    gdp::SmallParams gdp_small{};
    float* gdp_state = nullptr;  // [sessions][kStateFloats] (one slot per session)
    float* gdp_conv = nullptr;   // [sessions][kConvStateFloats]
    float* gst(int s) const { return gdp_state + size_t(s) * gdp::kStateFloats; }
    float* gcv(int s) const { return gdp_conv + size_t(s) * gdp::kConvStateFloats; }
    Mat attn_qkvi;  // [4740][3072]; with fp8_ref only q|k|v [4608] and attn_idx holds the indexer rows
    Mat attn_idx;   // [132][3072] (fp8_ref only)
    Mat attn_wo;    // [3072][4096]
    Mat idx_wq_b;   // [512][3072]
    float *idx_qn_w = nullptr, *idx_qn_b = nullptr, *idx_kn_w = nullptr, *idx_kn_b = nullptr;
    int kv_layer = -1;  // index of this attention layer in its GPU's KV page layout
    Mat ffn_w1, ffn_w2;
    int ffn_hidden = 0;
    int moe_ordinal = -1;
    Mat gate_down;  // [512 + 768][3072], always BF16
    float* router_bias = nullptr;
    Mat sh_w1, sh_w2;
    float* routed_norm = nullptr;
    Mat latent_up;  // [3072][768], always BF16
    Mat gate_down_q, latent_up_q;  // W8 copies for the batched prefill path
    const uint8_t** slot_table = nullptr;  // device [512]
    const uint8_t** stage_table[2] = {};    // device [512]: uncached experts point into staging slab 0/1
    std::vector<int> uncached;              // expert ids not in the VRAM cache
    // Dynamic cache (decode): VRAM slot per expert (-1 = host), uncached index, decayed usage score.
    uint8_t* cache_vram = nullptr;
    std::vector<int> slot_of, unc_idx;
    std::vector<float> score;
    std::vector<uint32_t> last_counts;
    const uint8_t** cpu_table = nullptr;    // device [512]: slot_table with uncached entries tagged (bit 0) for the CPU path
    const uint8_t** tbl_host = nullptr;     // pinned [2 phases][4 tables][512] for uploads (slot, stage 0/1, cpu)
    uint32_t* use_counts = nullptr;         // device [512] router usage tally
    float *snap_state = nullptr, *snap_conv = nullptr;  // GDP: per-token snapshots for speculative rollback
};

std::vector<float> Engine::tensor_f32(const std::string& name) const {
    const auto& t = ck_.at(name);
    const auto raw = read_tensor(ck_, name);
    std::vector<float> out(size_t(t.numel()));
    if (t.dtype == DType::BF16) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = bf16f(uint16_t(raw[2 * i] | (raw[2 * i + 1] << 8)));
    } else if (t.dtype == DType::F32) {
        std::memcpy(out.data(), raw.data(), out.size() * 4);
    } else {
        throw std::runtime_error("tensor_f32: unsupported dtype for " + name);
    }
    return out;
}

std::vector<uint16_t> Engine::tensor_bf16(const std::string& name) const {
    const auto& t = ck_.at(name);
    if (t.dtype != DType::BF16) throw std::runtime_error("expected BF16: " + name);
    std::vector<uint16_t> out(size_t(t.numel()));
    read_tensor(ck_, t, out.data());
    return out;
}

std::vector<uint16_t> Engine::tensor_q(const std::string& name) const {
    auto w = tensor_bf16(name);
    if (!opt_.fp8_ref) return w;
    const std::string sn = name.substr(0, name.size() - 6) + "qscale_weight";  // "...weight" -> "...qscale_weight"
    if (!ck_.find(sn)) throw std::runtime_error("fp8_ref: no qscale for " + name);
    const auto sc = tensor_f32(sn);
    const auto& t = ck_.at(name);
    const size_t K = size_t(t.shape[1]);
    if (sc.size() * 32 != w.size()) throw std::runtime_error("fp8_ref: unexpected qscale shape for " + name);
    for (size_t i = 0; i < w.size(); ++i) {
        const float s = sc[(i / K) * (K / 32) + (i % K) / 32];
        const float v = fp8::e4m3_round(bf16f(w[i]) / s) * s;  // exact in BF16 (3 mantissa bits)
        w[i] = uint16_t(fp8::f2u(v) >> 16);
    }
    return w;
}

std::vector<uint16_t> Engine::concat_rows(const std::vector<std::string>& names, int K, bool q) const {
    std::vector<uint16_t> out;
    for (const auto& n : names) {
        const auto& t = ck_.at(n);
        if (t.shape.size() != 2 || t.shape[1] != K) throw std::runtime_error("concat_rows: bad shape " + n);
        auto v = q ? tensor_q(n) : tensor_bf16(n);
        out.insert(out.end(), v.begin(), v.end());
    }
    return out;
}

Engine::Engine(const std::vector<sycl::queue*>& queues, const std::string& model_dir, const EngineOptions& opt)
    : dir_(model_dir), opt_(opt) {
    if (queues.empty()) throw std::runtime_error("Engine: no queues");
    if (opt_.ssd_ram_gb > 0) {
        if (opt_.full_vram || opt_.tp || opt_.alias_cache) throw std::runtime_error("--ssd-ram-gb can't be combined with --full-vram, --tp or --alias-cache");
        if (cpu::isa() == cpu::Isa::None) throw std::runtime_error("--ssd-ram-gb needs a CPU with AVX2 or AVX-512");
        if (opt_.sessions > 1 && opt_.ssd_ram_gb < 5) throw std::runtime_error("--ssd-ram-gb must be at least 5 with several sessions");
        opt_.mtp = 0;  // verify rows would multiply the SSD reads
    }
    if (opt_.full_vram) {
        if (opt_.alias_cache) throw std::runtime_error("--full-vram and --alias-cache are exclusive");
        opt_.mtp_cache_frac = 1.0;  // the MTP layer's experts are resident too
    }
    if (opt_.tp) {
        if (opt_.mtp > 0) throw std::runtime_error("--tp does not support MTP yet");
        if (opt_.vision) throw std::runtime_error("--tp does not support image input yet");
        cfg_ = load_model_config(model_dir + "/params.json");
        tp_ = std::make_unique<TpEngine>(queues, model_dir, opt_);
        cache_coverage_ = tp_->coverage();
        return;
    }
    for (size_t i = 0; i < queues.size(); ++i) {
        if (!queues[i]->is_in_order()) throw std::runtime_error("Engine requires in-order queues");
        if (queues[i]->get_context() != queues[0]->get_context()) throw std::runtime_error("Engine queues must share a context");
        auto d = std::make_unique<Dev>();
        d->q = queues[i];
        d->index = int(i);
        devs_.push_back(std::move(d));
    }
    cfg_ = load_model_config(model_dir + "/params.json");
    ck_ = open_checkpoint(model_dir);
    cat_ = build_catalog(cfg_, ck_);
    plan_split();
    const auto t0 = std::chrono::steady_clock::now();
    load_weights();
    const auto t1 = std::chrono::steady_clock::now();
    if (opt_.verbose) {
        std::fprintf(stderr, "[engine] dense weights loaded in %.1f s:", std::chrono::duration<double>(t1 - t0).count());
        for (auto& d : devs_) std::fprintf(stderr, " GPU%d %.2f GB", d->index, d->vram / 1e9);
        std::fprintf(stderr, "\n");
    }
    if (opt_.verbose && plan_fixed_.size() == devs_.size()) {
        std::fprintf(stderr, "[engine] layout check (GB, planned / allocated before the expert cache):");
        for (auto& d : devs_) std::fprintf(stderr, " GPU%d %.2f / %.2f", d->index, plan_fixed_[size_t(d->index)] / 1e9, d->vram / 1e9);
        std::fprintf(stderr, "\n");
    }
    store_ = std::make_unique<ExpertStore>(devs_[0]->q->get_context(), cat_, ck_, opt_.mtp > 0, !opt_.full_vram && opt_.ssd_ram_gb <= 0);
    if (opt_.ssd_ram_gb > 0) {
        ssd_ = std::make_unique<SsdTier>(devs_[0]->q->get_context(), cat_, ck_, opt_.ssd_ram_gb, opt_.ssd_threads);
        if (opt_.verbose)
            std::fprintf(stderr, "[engine] experts on SSD (%s), pinned RAM cache %.2f GB (%d experts, %.1f%%)\n",
                         ssd_->direct() ? "O_DIRECT" : "buffered reads", opt_.ssd_ram_gb, ssd_->slots(), 100.0 * ssd_->slots() / (cat_.experts.size() * 512.0));
    } else if (!opt_.full_vram) {
        const auto ls = store_->load(opt_.load_threads);
        if (opt_.verbose) std::fprintf(stderr, "[engine] experts in pinned host memory: %.2f GB in %.1f s\n", ls.bytes / 1e9, ls.seconds);
    }
    build_expert_tables();
    fork_ = std::getenv("NEMO_FORK") != nullptr;  // measured: no gain (decode is bandwidth-bound)
    if (fork_)
        for (auto& dp : devs_) {
            sycl::property_list props = dp->q->has_property<sycl::property::queue::enable_profiling>()
                                            ? sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}
                                            : sycl::property_list{sycl::property::queue::in_order()};
            dp->q2 = std::make_unique<sycl::queue>(dp->q->get_context(), dp->q->get_device(), props);
        }
    build_segments();
    cpu_miss_ = cache_coverage_ < 1.0 && !opt_.alias_cache && !fork_ && !std::getenv("NEMO_NO_CPU_MISS") && cpu::isa() != cpu::Isa::None;
    if (cache_coverage_ < 1.0 && cpu::isa() == cpu::Isa::None)
        std::fprintf(stderr, "[engine] no AVX-512 or AVX2: uncached experts are read by the GPU over PCIe (slower decode)\n");
    if (cpu_miss_) {
        Dev& d0 = *devs_[0];
        for (auto& b : blocks_)
            if (b->moe_ordinal >= 0) n_moe_ = std::max(n_moe_, b->moe_ordinal + 1);
        seq_host_ = d0.host<int32_t>(1);
        miss_ready_ = d0.host<int32_t>(size_t(n_moe_) * 16);  // one 64 B line per layer
        miss_done_ = d0.host<int32_t>(size_t(n_moe_) * 16);
        miss_err_ = d0.host<int32_t>(16);
        miss_slots_ = d0.host<uint64_t>(size_t(n_moe_) * 16);
        miss_w_ = d0.host<float>(size_t(n_moe_) * 16);
        miss_z_ = d0.host<float>(size_t(n_moe_) * 768);
        miss_y_ = d0.host<float>(size_t(n_moe_) * 768);
        *seq_host_ = 0;
        *miss_err_ = 0;
        std::fill(miss_ready_, miss_ready_ + n_moe_ * 16, 0);
        std::fill(miss_done_, miss_done_ + n_moe_ * 16, 0);
        for (auto& dp : devs_) {
            dp->seq = dp->dev<int32_t>(16);  // read as 16 ints by rmsnorm_join
            dp->nmiss = dp->dev<int32_t>(16);
            dp->q->memset(dp->seq, 0, 64);
            dp->q->memset(dp->nmiss, 0, 64).wait();
        }
        int threads = 6;
        if (cpu::isa() == cpu::Isa::Avx2)  // half the vector width: more cores to reach the DRAM limit
            threads = std::clamp(int(std::thread::hardware_concurrency()) / 2, 2, 8);
        if (const char* v = std::getenv("NEMO_CPU_THREADS")) threads = std::max(1, std::atoi(v));
        miss_pool_ = std::make_unique<cpu::ThreadPool>(threads);
        miss_pool_->set_spin_us(3000);
        miss_scratch_.resize(16 * 4096);
        miss_thread_ = std::thread([this] { cpu_miss_worker(); });
        if (opt_.verbose) std::fprintf(stderr, "[engine] decode cache misses computed on the CPU (%s, %d threads)\n", cpu::isa_name(cpu::isa()), threads);
        if (opt_.sessions > 1) {
            const int R = std::min(opt_.sessions + kCpuPfRows, opt_.prefill_chunk);
            for (int mb = 0; mb < 2; ++mb) {
                auto bm = std::make_unique<BatchMiss>();
                bm->rows = R;
                const size_t lines = size_t(n_moe_) * R * 16;
                bm->ready = d0.host<int32_t>(lines);
                bm->done = d0.host<int32_t>(size_t(n_moe_) * 16);
                bm->seq_host = d0.host<int32_t>(16);
                bm->slots = d0.host<uint64_t>(lines);
                bm->w = d0.host<float>(lines);
                bm->z = d0.host<float>(size_t(n_moe_) * R * 768);
                bm->y = d0.host<float>(size_t(n_moe_) * R * 768);
                std::fill(bm->ready, bm->ready + lines, 0);
                std::fill(bm->done, bm->done + size_t(n_moe_) * 16, 0);
                std::fill(bm->seq_host, bm->seq_host + 16, 0);
                bm->pool = std::make_unique<cpu::ThreadPool>(threads);
                bm->pool->set_spin_us(3000);
                bmiss_[mb] = std::move(bm);
                bmiss_[mb]->th = std::thread([this, mb] { batch_miss_worker(mb); });
            }
            for (auto& dp : devs_) {
                for (int mb = 0; mb < 2; ++mb) {
                    dp->bseq[mb] = dp->dev<int32_t>(16);
                    dp->q->memset(dp->bseq[mb], 0, 64);
                }
                dp->bnmiss = dp->dev<int32_t>(size_t(R) * 16);
                dp->q->memset(dp->bnmiss, 0, size_t(R) * 64).wait();
            }
        }
    }
    pf_sync_debug_ = std::getenv("NEMO_PF_SYNC") != nullptr;
    pf_pertoken_experts_ = std::getenv("NEMO_PF_PERTOKEN_EXPERTS") != nullptr;
    reset();
}

Engine::~Engine() {
    tp_.reset();
    for (auto& bm : bmiss_)
        if (bm && bm->th.joinable()) {
            {
                std::lock_guard<std::mutex> lk(bm->mu);
                bm->stop = true;
            }
            bm->cv.notify_all();
            bm->th.join();
        }
    if (miss_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(miss_mu_);
            miss_stop_ = true;
        }
        miss_cv_.notify_all();
        miss_thread_.join();
    }
    for (auto& d : devs_) d->q->wait();
    graphs_.clear();
    blocks_.clear();
    devs_.clear();
}

namespace {
// VRAM bandwidth by card (bytes/s; only ratios matter): datasheet values, measured 600 GB/s on a B70.
double card_bandwidth(const sycl::device& d) {
    const std::string n = d.get_info<sycl::info::device::name>();
    if (n.find("B50") != std::string::npos) return 224e9;
    if (n.find("B60") != std::string::npos) return 456e9;
    if (n.find("B65") != std::string::npos || n.find("B70") != std::string::npos) return 608e9;
    if (n.find("B580") != std::string::npos) return 456e9;
    if (n.find("B570") != std::string::npos) return 380e9;
    return 456e9;
}
// n row copies of D floats; codes (pinned host) [n][2] = (dst, src): >= 0 a row of dA (dst) /
// sA (src), < 0 the row -code-1 of C.
sycl::event rows_copy(sycl::queue& q, int n, const int32_t* codes, float* dA, const float* sA, float* C, int D) {
    return q.parallel_for(sycl::nd_range<1>(size_t(n) * 256, 256), [=](sycl::nd_item<1> it) {
        const int j = int(it.get_group(0)), t = int(it.get_local_id(0));
        const int dc = codes[2 * j], sc = codes[2 * j + 1];
        float* dst = dc >= 0 ? dA + size_t(dc) * D : C + size_t(-dc - 1) * D;
        const float* src = sc >= 0 ? sA + size_t(sc) * D : C + size_t(-sc - 1) * D;
        for (int i = t; i < D; i += 256) dst[i] = src[i];
    });
}
}  // namespace

int64_t Engine::kv_pool_pages() const {
    const int cap = (opt_.ctx + k::KvView::kPage - 1) / k::KvView::kPage;
    int64_t pages = int64_t(cap) * opt_.sessions;
    if (opt_.kv_gb > 0) {  // one page = 64 tokens of every attention layer (+ the MTP layer)
        const int layers = cfg_.count_blocks(MixerKind::Attention) + (opt_.mtp > 0 ? 1 : 0);
        pages = std::min<int64_t>(pages, int64_t(opt_.kv_gb * 1e9 / double(uint64_t(layers) * k::KvView::kLayerBytes)));
    }
    return pages;
}

// Prefill/batch buffers, scratch and allocator slack per GPU (calibrated against the allocations).
double Engine::layout_workspace_bytes() const { return 1.1e9; }

// Layout over the GPUs (layout::plan): contiguous block ranges, LM head (+ MTP) on the last GPU,
// vision tower where it costs the least, chosen for equal expert coverage, then a balanced pipeline.
void Engine::plan_split() {
    const int nb = int(cfg_.blocks.size());
    const int N = int(devs_.size());
    block_dev_.assign(nb, 0);
    if (N > 4) throw std::runtime_error("at most 4 GPUs are supported");
    layout::Input in;
    for (auto& d : devs_) {
        double total = double(d->q->get_device().get_info<sycl::info::device::global_mem_size>());
        if (opt_.vram_gb > 0) total = std::min(total, opt_.vram_gb * 1e9);
        in.gpus.push_back({total - opt_.reserve_gb * 1e9, card_bandwidth(d->q->get_device())});
    }
    // resident bytes: W8 repack = int8 + FP16 scale per 32 (1.0625 B/weight vs 2); router/latent
    // matrices keep BF16 and get a W8 twin
    const double w8f = opt_.w8 ? 1.0625 / 2.0 : 1.0;
    std::vector<char> is_moe(size_t(nb), 0);
    for (int b : cat_.moe_blocks) is_moe[size_t(b)] = 1;
    const double gdp_state = double(gdp::kStateFloats + gdp::kConvStateFloats) * 4.0 * opt_.sessions;
    for (int b = 0; b < nb; ++b) {
        const auto& bb = cat_.block_bytes[size_t(b)];
        layout::Block B;
        const double elig = double(bb.w8_eligible);
        B.dense = double(bb.total()) - elig + elig * w8f + (opt_.w8 ? double(bb.routing) * w8f : 0.0);
        B.read = double(bb.total()) - elig + elig * w8f + (is_moe[size_t(b)] ? 10.0 * double(cat_.expert_bytes) : 0.0);
        B.moe = is_moe[size_t(b)];
        B.kv_layers = cfg_.blocks[size_t(b)].mixer == MixerKind::Attention ? 1 : 0;
        B.state = cfg_.blocks[size_t(b)].mixer == MixerKind::GDP ? gdp_state : 0.0;
        in.blocks.push_back(B);
    }
    const double lm = double(ck_.at("output.weight").nbytes) * w8f;
    in.last_fixed = lm + double(opt_.sessions) * cfg_.vocab * 4.0;
    in.last_read = lm;
    if (opt_.mtp > 0) {
        in.last_fixed += double(cat_.bytes(Group::MTPDense));
        in.last_read += double(cat_.bytes(Group::MTPDense)) + 10.0 * double(cat_.expert_bytes);
        in.last_kv_layers = 1;
        in.last_fixed += std::clamp(opt_.mtp_cache_frac, 0.0, 1.0) * 512.0 * double(cat_.expert_bytes);  // MTP expert share
    }
    in.vision = opt_.vision ? (opt_.vision_w8 ? 1.88e9 : 3.34e9) : 0.0;
    in.kv_layer_page = double(k::KvView::kLayerBytes);
    in.pool_pages = kv_pool_pages();
    in.workspace = layout_workspace_bytes();
    in.slot = double(cat_.expert_bytes);
    in.forced_split = opt_.split;
    const layout::Plan p = layout::plan(in);
    if (!p.ok) throw std::runtime_error("layout: the model does not fit these GPUs (" + p.why + "); try a smaller --kv-gb / --ctx / --sessions, --no-vision or more GPUs");
    vision_dev_ = p.vision_gpu;
    plan_fixed_.clear();
    for (int g = 0; g < N; ++g) {
        for (int b = p.gpus[size_t(g)].b0; b < p.gpus[size_t(g)].b1; ++b) block_dev_[size_t(b)] = g;
        plan_fixed_.push_back(p.gpus[size_t(g)].fixed);
    }
    if (opt_.verbose) {
        std::fprintf(stderr, "[engine] layout:");
        for (int g = 0; g < N; ++g) {
            const auto& gp = p.gpus[size_t(g)];
            std::fprintf(stderr, " GPU%d blocks %d-%d%s%s (%d MoE, planned coverage %.1f%%);", g, gp.b0, gp.b1 - 1, g + 1 == N ? " + LM head" : "",
                         gp.vision ? " + vision" : "", gp.moe_layers, 100.0 * gp.coverage);
        }
        std::fprintf(stderr, "\n");
    }
}

void Engine::load_weights() {
    const auto L = [](int i, const std::string& rest) { return "layers." + std::to_string(i) + "." + rest; };
    auto read_coef = [&](const std::string& prefix) {
        const auto v = tensor_f32(prefix + ".read_logit");
        k::ReadCoef c{};
        for (int j = 0; j < 3; ++j) c.w[j] = sigm(v[j]);
        return c;
    };
    auto write_coef = [&](const std::string& prefix) {
        const auto w = tensor_f32(prefix + ".writer.write_logit");
        const auto r = tensor_f32(prefix + ".writer.discount.retention_logit");
        k::WriteCoef c{};
        for (int j = 0; j < 3; ++j) {
            c.w[j] = 2.f * sigm(w[j]);
            c.gamma[j] = 1.f - cfg_.retention_max_forget * sigm(-r[j]);
        }
        return c;
    };
    int moe_ord = 0;
    const bool w8 = opt_.w8;
    if (opt_.fp8_ref && w8) throw std::runtime_error("fp8_ref and w8 are exclusive");
    // attention mixer weights + KV cache; pre = "layers.N." or "mtp_layers.0."
    auto load_attn = [&](Block& bk, Dev& d, const std::string& pre) {
        auto N = [&](const char* rest) { return pre + rest; };
        if (opt_.fp8_ref) {
            bk.attn_qkvi = d.mat(concat_rows({N("attention.wq.weight"), N("attention.wk.weight"), N("attention.wv.weight")}, D, true),
                                 4608, D, false);
            bk.attn_idx = d.mat(concat_rows({N("attention.indexer.wk.weight"), N("attention.indexer.weights_proj.weight")}, D),
                                QKVI - 4608, D, false);
        } else {
            bk.attn_qkvi = d.mat(concat_rows({N("attention.wq.weight"), N("attention.wk.weight"), N("attention.wv.weight"),
                                              N("attention.indexer.wk.weight"), N("attention.indexer.weights_proj.weight")},
                                             D),
                                 QKVI, D, w8);
        }
        bk.attn_wo = d.mat(tensor_q(N("attention.wo.weight")), D, 4096, w8);
        bk.idx_wq_b = d.mat(tensor_q(N("attention.indexer.wq_b.weight")), 512, D, w8);
        bk.idx_qn_w = d.upload(tensor_f32(N("attention.indexer.q_input_norm.weight")));
        bk.idx_qn_b = d.upload(tensor_f32(N("attention.indexer.q_input_norm.bias")));
        bk.idx_kn_w = d.upload(tensor_f32(N("attention.indexer.k_norm.weight")));
        bk.idx_kn_b = d.upload(tensor_f32(N("attention.indexer.k_norm.bias")));
        bk.kv_layer = d.kv_layers++;
    };
    // shortcut MoE weights (router, latent projections, shared expert); ffn_norm is loaded by the caller
    auto load_moe = [&](Block& bk, Dev& d, const std::string& pre) {
        auto N = [&](const char* rest) { return pre + rest; };
        bk.moe_pre_norm = d.upload(tensor_f32(N("shortcut_moe_pre_norm.weight")));
        bk.gate_down = d.mat(concat_rows({N("gate.weight"), N("routed_expert_down_proj.weight")}, D), 512 + 768, D, false);
        bk.router_bias = d.upload(tensor_f32(N("router_biases")));
        bk.sh_w1 = d.mat(tensor_q(N("shared_experts.w1.weight")), 4096, D, w8);
        bk.sh_w2 = d.mat(tensor_q(N("shared_experts.w2.weight")), D, 4096, w8);
        bk.routed_norm = d.upload(tensor_f32(N("routed_expert_norm.weight")));
        bk.latent_up = d.mat(tensor_bf16(N("routed_expert_up_proj.weight")), D, 768, false);
        if (prefill_enabled()) {
            bk.gate_down_q = d.mat(concat_rows({N("gate.weight"), N("routed_expert_down_proj.weight")}, D), 512 + 768, D, true);
            bk.latent_up_q = d.mat(tensor_bf16(N("routed_expert_up_proj.weight")), D, 768, true);
        }
    };
    if (opt_.mtp > 0 && !prefill_enabled()) throw std::runtime_error("--mtp needs W8 and batched prefill");
    if (opt_.mtp > 3) throw std::runtime_error("--mtp depth is 1..3");
    for (const auto& spec : cfg_.blocks) {
        auto b = std::make_unique<Block>();
        b->spec = spec;
        b->dev = block_dev_[spec.index];
        Dev& d = *devs_[b->dev];
        const int mi = spec.mixer_sublayer;
        b->attn_read = read_coef(L(mi, "attention_connection.reader"));
        b->attn_write = write_coef(L(mi, "attention_connection"));
        b->attn_norm = d.upload(tensor_f32(L(mi, "attention_norm.weight")));
        if (spec.mixer == MixerKind::GDP) {
            b->gdp_proj = d.mat(concat_rows({L(mi, "attention.wq.weight"), L(mi, "attention.wk.weight"),
                                             L(mi, "attention.wv.weight"), L(mi, "attention.w_beta.weight"),
                                             L(mi, "attention.w_decay.weight"), L(mi, "attention.wo_gate.weight")},
                                            D),
                                gdp::kProjRows, D, w8);
            b->gdp_wo = d.mat(tensor_bf16(L(mi, "attention.wo.weight")), D, gdp::kGate, w8);
            std::vector<float> conv;
            for (const char* n : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
                auto w = tensor_f32(L(mi, std::string("attention.") + n + ".weight"));
                conv.insert(conv.end(), w.begin(), w.end());
            }
            b->gdp_small.conv_w = d.upload(conv);
            b->gdp_small.a_log = d.upload(tensor_f32(L(mi, "attention.decay.A_log")));
            b->gdp_small.dt_bias = d.upload(tensor_f32(L(mi, "attention.decay.dt_bias")));
            b->gdp_small.o_norm = d.upload(tensor_f32(L(mi, "attention.o_norm.weight")));
            b->gdp_state = d.dev<float>(size_t(opt_.sessions) * gdp::kStateFloats);
            b->gdp_conv = d.dev<float>(size_t(opt_.sessions) * gdp::kConvStateFloats);
            if (opt_.mtp > 0) {
                const int nb = opt_.sessions > 1 ? 2 : 1;  // per micro-batch (pipelined MTP for two sessions)
                b->snap_state = d.dev<float>(size_t(nb * opt_.mtp) * gdp::kStateFloats);
                b->snap_conv = d.dev<float>(size_t(nb * opt_.mtp) * gdp::kConvStateFloats);
            }
        } else {
            load_attn(*b, d, L(mi, ""));
        }
        if (spec.ffn != FfnKind::None) {
            const int fi = spec.ffn == FfnKind::Dense ? spec.ffn_sublayer : mi;
            b->ffn_read = read_coef(L(fi, "ffn_connection.reader"));
            b->ffn_write = write_coef(L(fi, "ffn_connection"));
            b->ffn_norm = d.upload(tensor_f32(L(fi, "ffn_norm.weight")));
            if (spec.ffn == FfnKind::Dense) {
                b->ffn_hidden = int(ck_.at(L(fi, "ffn.ffn.w1.weight")).shape[0]);
                b->ffn_w1 = d.mat(tensor_q(L(fi, "ffn.ffn.w1.weight")), b->ffn_hidden, D, w8);
                b->ffn_w2 = d.mat(tensor_q(L(fi, "ffn.ffn.w2.weight")), D, b->ffn_hidden, w8);
            } else {
                b->moe_ordinal = moe_ord++;
                b->moe_read = read_coef(L(mi, "shortcut_moe_reader"));
                load_moe(*b, d, L(mi, ""));
            }
        }
        blocks_.push_back(std::move(b));
    }
    {
        const auto v = tensor_f32("wide_residual_readout.read_logit");
        for (int j = 0; j < 3; ++j) readout_[j] = sigm(v[j]);
    }
    Dev& d0 = *devs_.front();
    Dev& dl = *devs_.back();
    {
        const auto& t = ck_.at("tok_embeddings.weight");
        embed_host_ = d0.host<uint16_t>(size_t(t.numel()));
        read_tensor(ck_, t, embed_host_);
    }
    const int P = std::max(1, prefill_enabled() ? opt_.prefill_chunk : 1);
    handoff_host_ = d0.host<float>(3 * D);
    for (int i = 0; i < 2; ++i) {  // double-buffered so chunks pipeline across the GPUs
        pf_handoff_[i] = d0.host<float>(size_t(P) * 3 * D);
        ptok_host_[i] = d0.host<int32_t>(size_t(P));
        img_row_host_[i] = d0.host<int32_t>(size_t(P));
        pn_host_[i] = d0.host<int32_t>(size_t(P));
    }
    tok_host_ = d0.host<int32_t>(1);
    n_host_ = d0.host<int32_t>(1);
    next_host_ = d0.host<int32_t>(1);
    for (auto& dp : devs_) {
        Dev& d = *dp;
        d.S = d.dev<float>(3 * D);
        d.x = d.dev<float>(D);
        d.r = d.dev<float>(D);
        d.h = d.dev<float>(D);
        d.proj = d.dev<float>(gdp::kProjRows);
        d.mix = d.dev<float>(4096);
        d.u = d.dev<float>(D);
        d.u2 = d.dev<float>(D);
        d.t = d.dev<float>(16384);
        d.gz = d.dev<float>(512 + 768);
        d.y768 = d.dev<float>(768);
        d.yn768 = d.dev<float>(768);
        d.xn = d.dev<float>(D);
        d.qi = d.dev<float>(512);
        d.wi = d.dev<float>(4);
        d.xq = d.dev<float>(D);
        d.eh = d.dev<sycl::half>(10 * 4096);
        d.ids = d.dev<int32_t>(16);
        d.tok = d.dev<int32_t>(1);
        d.gw = d.dev<float>(16);
        d.slots = d.dev<const uint8_t*>(16);
        d.argmax_part = d.dev<uint64_t>(256);
        d.host_ids = d.host<int32_t>(16);
        d.host_w = d.host<float>(16);
        d.mqs = std::make_unique<k::MqaScratch>(k::MqaScratch::alloc(*d.q, opt_.ctx));
        if (prefill_enabled()) {
            const int hid = std::max(4096, cfg_.dense_hidden);
            d.pS = d.dev<float>(size_t(P) * 3 * D);
            d.pX = d.dev<float>(size_t(P) * D);
            d.pR = d.dev<float>(size_t(P) * D);
            d.pProj = d.dev<float>(size_t(P) * gdp::kProjRows);
            d.pMix = d.dev<float>(size_t(P) * 4096);
            d.pU = d.dev<float>(size_t(P) * D);
            d.pU2 = d.dev<float>(size_t(P) * D);
            d.pT = d.dev<float>(size_t(P) * hid);
            d.pGz = d.dev<float>(size_t(P) * 1280);
            d.pY768 = d.dev<float>(size_t(P) * 768);
            d.pYn768 = d.dev<float>(size_t(P) * 768);
            d.pGw = d.dev<float>(size_t(P) * 16);
            d.pIds = d.dev<int32_t>(size_t(P) * 16);
            d.pSlots = d.dev<const uint8_t*>(size_t(P) * 16);
            d.act = k::ActQ8::alloc(*d.q, P, hid);
            d.actf = k::ActBF16::alloc(*d.q, 16, std::max(hid, 2 * D));
            d.vram += size_t(k::ActQ8::pad(P)) * hid * 5 / 4;
            d.pXn = d.dev<float>(size_t(P) * D);
            d.pQi = d.dev<float>(size_t(P) * 512);
            d.pWi = d.dev<float>(size_t(P) * 4);
            d.mqs_pf = std::make_unique<k::MqaScratch>(
                k::MqaScratch::alloc(*d.q, opt_.ctx, P, std::min<size_t>(size_t(P) * opt_.ctx, size_t(16) << 20)));
            d.vram += d.mqs_pf->bytes();
            d.gdp_pf = std::make_unique<k::GdpScratch>(k::GdpScratch::alloc(*d.q, P));
            d.vram += d.gdp_pf->bytes();
            d.moe = std::make_unique<k::MoeScratch>(k::MoeScratch::alloc(*d.q, P, cfg_.experts_per_tok));
            d.uSlots = d.dev<const uint8_t*>(k::kMtMaxU);
            d.uG = d.dev<float>(k::kMtMaxU * k::kMtTok);
            d.uN = d.dev<int32_t>(1);
            d.uH = d.dev<sycl::half>(size_t(k::kMtMaxU) * k::kMtTok * 4096);
            d.rown = d.dev<int32_t>(size_t(P));
            d.rsess = d.dev<int32_t>(size_t(P));
            d.vram += d.moe->bytes();
        }
    }
    dl.logits = dl.dev<float>(size_t(cfg_.vocab));
    if (prefill_enabled()) dl.pH = dl.dev<float>(size_t(P) * D);
    if (opt_.mtp > 0) {
        if (P < opt_.mtp + 1) throw std::runtime_error("--mtp needs prefill chunk > depth");
        mtp_ = std::make_unique<Block>();
        Block& m = *mtp_;
        m.dev = dl.index;
        const std::string pre = "mtp_layers.0.";
        m.attn_norm = dl.upload(tensor_f32(pre + "attention_norm.weight"));
        m.ffn_norm = dl.upload(tensor_f32(pre + "ffn_norm.weight"));
        load_attn(m, dl, pre);
        load_moe(m, dl, pre);
        m.moe_ordinal = int(cat_.experts.size());  // the expert store's extra layer
        mtp_norm_e_ = dl.upload(tensor_f32("mtp_norm_e.weight"));
        mtp_norm_h_ = dl.upload(tensor_f32("mtp_norm_h.weight"));
        mtp_norm_ = dl.upload(tensor_f32("mtp_norm.weight"));
        mtp_linear_ = std::make_unique<Mat>(dl.mat(tensor_bf16("mtp_linear.weight"), D, 2 * D, true));
        dl.mtpH = dl.dev<float>(size_t(P) * D);
        dl.mCat = dl.dev<float>(size_t(P) * 2 * D);
        dl.mtp_h = dl.dev<float>(D);
        dl.mtp_hpre = dl.dev<float>(D);
        dl.mtpC = dl.dev<float>(size_t(opt_.sessions) * D);
        mtp_dummy_ = dl.dev<uint8_t>(size_t(cat_.expert_bytes));
        dl.q->memset(mtp_dummy_, 0, size_t(cat_.expert_bytes)).wait();
        dl.mrown = dl.dev<int32_t>(size_t(P));
        dl.mrsess = dl.dev<int32_t>(size_t(P));
        for (int i = 0; i < 2; ++i) {
            mfill_host_[i] = d0.host<int32_t>(size_t(8 * P + 64));
            cfill_host_[i] = d0.host<int32_t>(64);
            dl.specH[i] = dl.dev<float>(size_t(opt_.mtp + 1) * D);
        }
        mtp_hidden_unit_ = std::getenv("NEMO_MTP_H_UNIT") != nullptr;
        mtp_chain_pre_ = std::getenv("NEMO_MTP_CHAIN_PRE") != nullptr;
        if (mtp_hidden_unit_) {
            dl.pHm = dl.dev<float>(size_t(P) * D);
            mtp_ones_ = dl.upload(std::vector<float>(D, 1.f));
        } else {
            dl.pHm = dl.pH;
        }
        dl.vLog = dl.dev<float>(size_t(opt_.mtp + 1) * cfg_.vocab);
        mtp_tok_host_ = d0.host<int32_t>(size_t(P));
        mtp_pn_host_ = d0.host<int32_t>(size_t(2 * P));  // double-buffered like the chunk token buffers
        mtp_next_host_ = d0.host<int32_t>(1);
        vfy_host_ = d0.host<int32_t>(8);
        if (std::max(4096, cfg_.dense_hidden) < 2 * D) throw std::runtime_error("internal: act buffer too small for mtp_linear");
    }
    // KV pools are reserved before the expert cache is sized (build_expert_tables reads d.vram).
    const int pool_pages = int(kv_pool_pages());
    {
        const int cap = (opt_.ctx + k::KvView::kPage - 1) / k::KvView::kPage;
        if (opt_.kv_gb > 0 && pool_pages < cap / 8 + 1) throw std::runtime_error("--kv-gb too small");
    }
    for (auto& dp : devs_) {
        Dev& d = *dp;
        if (!d.kv_layers) continue;
        d.cap_pages = (opt_.ctx + k::KvView::kPage - 1) / k::KvView::kPage;
        d.kv.init(*d.q, d.kv_layers, pool_pages);
        d.vram += d.kv.bytes();
        d.kv_tables = d.dev<int32_t>(size_t(d.cap_pages) * opt_.sessions);
        for (int si = 0; si < opt_.sessions; ++si) {
            d.kvs.push_back(std::make_unique<KvSeq>());
            d.kvs.back()->init(*d.q, opt_.ctx, d.kv_tables + size_t(si) * d.cap_pages);
        }
    }
    if (opt_.sessions > 1) {
        if (!prefill_enabled()) throw std::runtime_error("--sessions needs W8 and batched prefill");
        const int bm = std::min(opt_.sessions, P);
        dl.bLog = dl.dev<float>(size_t(std::max(bm, opt_.mtp + 1)) * cfg_.vocab);
        for (int i = 0; i < 2; ++i) {
            rown_host_[i] = d0.host<int32_t>(size_t(P));
            rsess_host_[i] = d0.host<int32_t>(size_t(P));
        }
        bnext_host_ = d0.host<int32_t>(size_t(2 * P));  // per micro-batch buffer
        samp_rows_ = std::max(bm + 1, opt_.mtp + 1);
        dl.sampT = dl.dev<float>(size_t(samp_rows_));
        dl.sampF = dl.dev<float>(size_t(samp_rows_));
        for (int i = 0; i < 2; ++i) {
            samp_host_[i] = d0.host<float>(size_t(2 * samp_rows_));
            cand_idx_[i] = d0.host<int32_t>(size_t(samp_rows_) * kSampleCap);
            cand_val_[i] = d0.host<float>(size_t(samp_rows_) * kSampleCap);
            cand_n_[i] = d0.host<int32_t>(size_t(samp_rows_));
            std::fill(cand_n_[i], cand_n_[i] + samp_rows_, 0);
        }
        sess_pos_.assign(size_t(opt_.sessions), 0);
    }
    final_norm_dev_ = dl.upload(tensor_f32("norm.weight"));
    lm_head_ = std::make_unique<Mat>(dl.mat(tensor_bf16("output.weight"), cfg_.vocab, D, opt_.w8));
    if (opt_.vision) load_vision();
}

void Engine::build_segments() {
    segments_.clear();
    for (int bi = 0; bi < int(blocks_.size()); ++bi) {
        const int dv = blocks_[size_t(bi)]->dev;
        if (segments_.empty() || segments_.back().dev != dv) segments_.push_back({dv, bi, bi});
        segments_.back().b1 = bi + 1;
    }
    if (segments_.back().dev != devs_.back()->index) throw std::runtime_error("internal: LM head GPU mismatch");
}

// Expert placement profile: per MoE ordinal (trunk 0..27, MTP 28) 512 usage counts.
static constexpr char kProfMagic[8] = {'N', 'E', 'M', 'O', 'E', 'X', 'P', '1'};

void Engine::load_expert_profile() {
    prof_counts_.assign(size_t(cat_.experts.size() + 1) * 512, 0);
    if (opt_.expert_profile.empty()) return;
    FILE* f = std::fopen(opt_.expert_profile.c_str(), "rb");
    if (!f) return;
    char magic[8];
    uint32_t n = 0;
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, kProfMagic, 8) == 0 && std::fread(&n, 4, 1, f) == 1;
    if (ok) {
        std::vector<uint64_t> c(size_t(n) * 512);
        ok = std::fread(c.data(), 8, c.size(), f) == c.size();
        if (ok)
            for (size_t i = 0; i < std::min(c.size(), prof_counts_.size()); ++i) prof_counts_[i] = c[i];
    }
    std::fclose(f);
    if (!ok) {
        std::fprintf(stderr, "[engine] ignoring unreadable expert profile %s\n", opt_.expert_profile.c_str());
        std::fill(prof_counts_.begin(), prof_counts_.end(), 0);
    }
}

// Adds this run's router tallies to the profile, writes it, and returns this run's hit rate.
double Engine::save_expert_profile() {
    if (tp_) return 0.0;  // not tracked in tensor-parallel mode
    std::vector<Block*> all;
    for (auto& b : blocks_)
        if (b->moe_ordinal >= 0) all.push_back(b.get());
    if (mtp_) all.push_back(mtp_.get());
    uint64_t hit = 0, tot = 0;
    std::vector<uint32_t> c(512);
    for (Block* b : all) {
        if (!b->use_counts) continue;
        sycl::queue& q = *devs_[b->dev]->q;
        q.memcpy(c.data(), b->use_counts, 512 * 4).wait();
        q.memset(b->use_counts, 0, 512 * 4).wait();
        for (int e = 0; e < 512; ++e) {
            const uint32_t dl = c[size_t(e)] - (b->last_counts.empty() ? 0u : b->last_counts[size_t(e)]);
            if (b != mtp_.get()) {
                tot += dl;
                if (b->slot_of.empty() || b->slot_of[size_t(e)] >= 0) hit += dl;
            }
            prof_counts_[size_t(b->moe_ordinal) * 512 + e] += c[size_t(e)];
        }
        std::fill(b->last_counts.begin(), b->last_counts.end(), 0u);
    }
    if (!opt_.expert_profile.empty()) {
        const std::string tmp = opt_.expert_profile + ".tmp";
        if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
            const uint32_t n = uint32_t(prof_counts_.size() / 512);
            bool ok = std::fwrite(kProfMagic, 1, 8, f) == 8 && std::fwrite(&n, 4, 1, f) == 1 &&
                      std::fwrite(prof_counts_.data(), 8, prof_counts_.size(), f) == prof_counts_.size();
            ok = (std::fclose(f) == 0) && ok;
            if (ok) std::rename(tmp.c_str(), opt_.expert_profile.c_str());
        }
    }
    hit += dyn_hit_;
    tot += dyn_tot_;
    dyn_hit_ = dyn_tot_ = 0;
    return tot ? double(hit) / double(tot) : 1.0;
}

void Engine::build_expert_tables() {
    load_expert_profile();
    const uint64_t slot = store_->slot_bytes();
    uint64_t cached_total = 0, layers_total = 0;
    std::vector<const uint8_t*> table(512);
    auto cache_budget = [&](Dev& d) {
        if (opt_.cache_gb >= 0) return opt_.cache_gb * 1e9;
        double total = double(d.q->get_device().get_info<sycl::info::device::global_mem_size>());
        if (opt_.vram_gb > 0) total = std::min(total, opt_.vram_gb * 1e9);
        return total - double(d.vram) - opt_.reserve_gb * 1e9;
    };
    std::vector<DirectLoad> direct;  // --full-vram: streamed from disk into the slots below
    if (opt_.full_vram) {  // check every GPU before loading anything
        std::string why;
        for (auto& dp : devs_) {
            int n = mtp_ && mtp_->dev == dp->index;
            for (auto& b : blocks_) n += b->moe_ordinal >= 0 && b->dev == dp->index;
            const double need = double(n) * 512 * double(slot), have = std::max(0.0, cache_budget(*dp));
            char buf[200];
            std::snprintf(buf, sizeof buf, "\n  GPU%d: %d MoE layers need %.2f GB, %.2f GB free%s", dp->index, n, need / 1e9, have / 1e9,
                          n * 512L > long(have / double(slot)) ? "  <-- does not fit" : "");
            if (n * 512L > long(have / double(slot))) why.insert(0, " ");
            why += buf;
        }
        if (why[0] == ' ')
            throw std::runtime_error("--full-vram: the routed experts do not fit in VRAM:" + why.substr(why.find('\n')) +
                                     "\nReduce --kv-gb / --sessions / --ctx, use --no-mtp or --no-vision, or drop --full-vram.");
    }
    for (auto& dp : devs_) {
        Dev& d = *dp;
        std::vector<Block*> moe_blocks;
        for (auto& b : blocks_)
            if (b->moe_ordinal >= 0 && b->dev == d.index) moe_blocks.push_back(b.get());
        if (mtp_ && mtp_->dev == d.index) moe_blocks.push_back(mtp_.get());
        const int n_layers = int(moe_blocks.size());
        if (n_layers == 0) continue;
        int n_layers_trunk = n_layers;
        for (Block* b : moe_blocks) {
            b->use_counts = d.dev<uint32_t>(512);
            d.q->memset(b->use_counts, 0, 512 * 4).wait();
        }
        const long slots_all = std::max(0L, long(cache_budget(d) / double(slot)));
        // Profile: does every layer on this GPU have counts? Then place by usage frequency.
        bool use_prof = !opt_.alias_cache;
        std::vector<std::vector<double>> pfreq(size_t(n_layers), std::vector<double>(512, 0.0));
        for (int l = 0; l < n_layers && use_prof; ++l) {
            const uint64_t* c = &prof_counts_[size_t(moe_blocks[size_t(l)]->moe_ordinal) * 512];
            const double sum = double(std::accumulate(c, c + 512, uint64_t(0)));
            if (sum < 512) use_prof = false;  // too little data for this layer
            for (int e = 0; e < 512 && use_prof; ++e) pfreq[size_t(l)][size_t(e)] = (double(c[e]) + 0.5) / (sum + 256.0);
        }
        // keep[l][e]: chosen for the VRAM cache. Without a profile: experts 0..per_layer-1 per layer.
        std::vector<std::vector<char>> keep(size_t(n_layers), std::vector<char>(512, 0));
        auto place = [&](long slots) {
            for (auto& k : keep) std::fill(k.begin(), k.end(), 0);
            if (slots >= long(n_layers) * 512) {
                for (auto& k : keep) std::fill(k.begin(), k.end(), 1);
                return;
            }
            if (!use_prof) {
                const int per_layer = std::clamp(int(slots / n_layers), 0, 512);
                for (auto& k : keep) std::fill(k.begin(), k.begin() + per_layer, 1);
                return;
            }
            // the MTP layer (drafts skip its uncached experts) gets a fixed share of its hottest experts
            int lm = -1, mk = 0;
            for (int l = 0; l < n_layers; ++l)
                if (moe_blocks[size_t(l)] == mtp_.get()) lm = l;
            if (lm >= 0) {
                mk = int(std::clamp(opt_.mtp_cache_frac, 0.0, 1.0) * 512 + 0.5);
                mk = int(std::max<long>(mk, slots - long(n_layers - 1) * 512));  // leftovers once the trunk is complete
                mk = int(std::min<long>(std::min(mk, 512), slots));
                std::vector<std::pair<double, int>> me;
                for (int e = 0; e < 512; ++e) me.emplace_back(pfreq[size_t(lm)][size_t(e)], e);
                std::stable_sort(me.begin(), me.end(), [](auto& a, auto& b) { return a.first > b.first; });
                for (int i = 0; i < mk; ++i) keep[size_t(lm)][size_t(me[size_t(i)].second)] = 1;
            }
            std::vector<std::pair<double, int>> all;
            all.reserve(size_t(n_layers) * 512);
            for (int l = 0; l < n_layers; ++l)
                if (l != lm)
                    for (int e = 0; e < 512; ++e) all.emplace_back(pfreq[size_t(l)][size_t(e)], l * 512 + e);
            const long rest = std::min<long>(slots - mk, long(all.size()));
            std::partial_sort(all.begin(), all.begin() + rest, all.end(), [](auto& a, auto& b) { return a.first > b.first; });
            for (long i = 0; i < rest; ++i) keep[size_t(all[size_t(i)].second / 512)][size_t(all[size_t(i)].second % 512)] = 1;
        };
        auto max_uncached = [&]() {
            int m = 0;
            for (int l = 0; l < n_layers; ++l) {
                if (moe_blocks[size_t(l)] == mtp_.get()) continue;
                m = std::max(m, int(std::count(keep[size_t(l)].begin(), keep[size_t(l)].end(), 0)));
            }
            return m;
        };
        place(slots_all);
        // Staging slabs for batched prefill: 2 x (max uncached experts per layer), carved from the cache.
        // Small cards: the slabs shrink to what the budget holds (the rest of a layer stays zero-copy).
        bool stage = max_uncached() > 0 && prefill_enabled() && !opt_.alias_cache && !std::getenv("NEMO_NO_STAGE");
        int nunc = 0;
        if (stage) {
            for (int it = 0; it < 8; ++it) {
                const int need = max_uncached();
                if (need <= nunc) break;
                if (ssd_) {  // one slab of any size: only the experts a chunk uses are read into it
                    // A slab smaller than a chunk's experts re-reads them per row group (3-4x slower prompts),
                    // while the RAM cache makes up for VRAM slots: the slab goes first.
                    nunc = int(std::min<long>(need, slots_all * 5 / 6));
                    if (const char* v = std::getenv("NEMO_SSD_SLAB")) nunc = std::min(nunc, std::max(16, std::atoi(v)));  // tests
                    place(std::max(0L, slots_all - nunc));
                    break;
                }
                nunc = need;
                place(std::max(0L, slots_all - 2L * nunc));
            }
            if (!ssd_) nunc = int(std::min<long>(nunc, slots_all / 2));
            if (ssd_ && nunc < 16) throw std::runtime_error("--ssd-ram-gb: not enough free VRAM for prefill (reduce --kv-gb / --ctx, or use --no-vision)");
            if (nunc < 8) {  // no room worth staging into: everything stays on the host
                stage = false;
                place(0);
            }
        }
        if (stage) {
            d.slab_slots = nunc;
            d.slab[0] = d.dev<uint8_t>(size_t(nunc) * slot);
            if (!ssd_) d.slab[1] = d.dev<uint8_t>(size_t(nunc) * slot);
            d.qc = std::make_unique<sycl::queue>(d.q->get_context(), d.q->get_device(), sycl::property::queue::in_order());
            d.stage_order.clear();
        }
        int cached = 0, min_c = 512, max_c = 0;
        for (int l = 0; l < n_layers; ++l) {
            Block* b = moe_blocks[size_t(l)];
            const int nc = int(std::count(keep[size_t(l)].begin(), keep[size_t(l)].end(), 1));
            min_c = std::min(min_c, nc);
            max_c = std::max(max_c, nc);
            uint8_t* vram = nc > 0 ? d.dev<uint8_t>(size_t(nc) * slot) : nullptr;
            b->cache_vram = vram;
            b->uncached.clear();
            int vi = 0;
            for (int e = 0; e < 512; ++e) {
                const uint8_t* host = ssd_ ? ssd_->address(b->moe_ordinal, e) : store_->pinned() ? store_->expert(b->moe_ordinal, e) : nullptr;
                if (keep[size_t(l)][size_t(e)]) {
                    if (host && !ssd_) d.q->memcpy(vram + size_t(vi) * slot, host, slot);
                    else direct.push_back({b->moe_ordinal, e, vram + size_t(vi) * slot, d.q});
                    table[size_t(e)] = vram + size_t(vi) * slot;
                    ++vi;
                    ++cached;
                } else {
                    b->uncached.push_back(e);
                    table[size_t(e)] = (opt_.alias_cache && nc > 0) ? vram + size_t(e % nc) * slot : host;
                }
            }
            b->slot_table = d.dev<const uint8_t*>(512);
            d.q->memcpy(b->slot_table, table.data(), 512 * sizeof(void*)).wait();
            {  // (the MTP layer's tagged table only marks experts that drafts skip)
                std::vector<const uint8_t*> ct(table);
                for (int e : b->uncached) ct[size_t(e)] = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(ct[size_t(e)]) | 1u);
                b->cpu_table = d.dev<const uint8_t*>(512);
                d.q->memcpy(b->cpu_table, ct.data(), 512 * sizeof(void*)).wait();
            }
            if (stage && b != mtp_.get()) {
                for (int sl = 0; sl < (ssd_ ? 1 : 2); ++sl) {
                    std::vector<const uint8_t*> st(table);
                    for (size_t i = 0; i < std::min(b->uncached.size(), size_t(d.slab_slots)); ++i) st[size_t(b->uncached[i])] = d.slab[sl] + i * slot;
                    b->stage_table[sl] = d.dev<const uint8_t*>(512);
                    d.q->memcpy(b->stage_table[sl], st.data(), 512 * sizeof(void*)).wait();
                }
                if (!ssd_) d.stage_order.push_back(b);
            }
        }
        // dynamic-cache bookkeeping
        for (int l = 0; l < n_layers; ++l) {
            Block* b = moe_blocks[size_t(l)];
            b->slot_of.assign(512, -1);
            b->unc_idx.assign(512, -1);
            b->last_counts.assign(512, 0);
            b->score.assign(512, 0.f);
            int vi = 0;
            for (int e = 0; e < 512; ++e)
                if (keep[size_t(l)][size_t(e)]) b->slot_of[size_t(e)] = vi++;
            for (size_t i = 0; i < b->uncached.size(); ++i) b->unc_idx[size_t(b->uncached[i])] = int(i);
            const uint64_t* c = &prof_counts_[size_t(b->moe_ordinal) * 512];
            const double sum = double(std::accumulate(c, c + 512, uint64_t(0)));
            for (int e = 0; e < 512; ++e)  // prior: one cache window's expected picks
                b->score[size_t(e)] = float(sum > 0 ? double(c[e]) / sum * 160.0 : 0.0);
            b->tbl_host = d.host<const uint8_t*>(2 * 4 * 512);
        }
        for (int l = 0; l < n_layers; ++l)  // coverage counts the trunk (drafts skip uncached MTP experts)
            if (moe_blocks[size_t(l)] == mtp_.get()) {
                cached -= int(std::count(keep[size_t(l)].begin(), keep[size_t(l)].end(), 1));
                --n_layers_trunk;
            }
        cached_total += cached;
        layers_total += n_layers_trunk;
        if (opt_.verbose)
            std::fprintf(stderr,
                         "[engine] GPU%d: %d MoE layers, expert cache %d/%d slots (%.1f%%; per layer %d..%d, %s), VRAM used %.2f GB%s\n",
                         d.index, n_layers_trunk, cached, n_layers_trunk * 512, 100.0 * cached / std::max(1, n_layers_trunk * 512), min_c, max_c,
                         use_prof ? "by usage profile" : "no profile", d.vram / 1e9, stage ? " (incl. prefill staging)" : "");
    }
    if (opt_.full_vram || ssd_) {
        const auto ls = store_->load_direct(direct, opt_.load_threads);
        if (opt_.verbose)
            std::fprintf(stderr, "[engine] %.2f GB of experts streamed from disk to VRAM in %.1f s, no host copy\n", ls.bytes / 1e9, ls.seconds);
    }
    if (ssd_) {  // fill the RAM cache with the hottest experts that are not in VRAM
        std::vector<std::pair<uint64_t, int>> hot;
        for (auto& b : blocks_)
            if (b->moe_ordinal >= 0)
                for (int e : b->uncached) hot.emplace_back(prof_counts_[size_t(b->moe_ordinal) * 512 + size_t(e)], ssd_->id(b->moe_ordinal, e));
        std::stable_sort(hot.begin(), hot.end(), [](auto& a, auto& b) { return a.first > b.first; });
        std::vector<int> ids;
        for (auto& h : hot) ids.push_back(h.second);
        const auto t0 = std::chrono::steady_clock::now();
        ssd_->warm(ids);
        if (opt_.verbose)
            std::fprintf(stderr, "[engine] RAM cache warmed in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    cache_coverage_ = layers_total ? double(cached_total) / (512.0 * layers_total) : 0.0;
    dyn_cache_ = cache_coverage_ < 1.0 && !opt_.alias_cache && !opt_.static_cache && !std::getenv("NEMO_NO_DYNCACHE");
    if (const char* v = std::getenv("NEMO_DYN_WINDOW")) kDynWindow = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("NEMO_DYN_SWAPS")) kDynMaxSwaps = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("NEMO_DYN_PROMPT")) kDynPromptWindows = float(std::atof(v));
    if (dyn_cache_)
        for (auto& dp : devs_)
            if (!dp->qc) dp->qc = std::make_unique<sycl::queue>(dp->q->get_context(), dp->q->get_device(), sycl::property::queue::in_order());
}

void Engine::reset() {
    pos_ = 0;
    if (tp_) {
        tp_->reset();
        return;
    }
    for (auto& d : devs_) {
        d->q->wait();
        for (auto& ks : d->kvs) ks->release(d->kv);
    }
    std::fill(sess_pos_.begin(), sess_pos_.end(), 0);
    cur_ = 0;
    dyn_last_pos_ = 0;
    for (auto& b : blocks_) {
        if (b->gdp_state) {
            sycl::queue& q = *devs_[b->dev]->q;
            q.memset(b->gdp_state, 0, size_t(opt_.sessions) * gdp::kStateFloats * 4);
            q.memset(b->gdp_conv, 0, size_t(opt_.sessions) * gdp::kConvStateFloats * 4);
        }
    }
    for (auto& d : devs_) d->q->wait();
}

// Attention grid bound for n cached tokens: one dense bucket (n <= 2048), then geometric
// sparse buckets (~1.25x, multiples of 2048) so a recorded graph is reused for many tokens.
int Engine::grid_bucket(int n) const {
    if (n <= k::mqa::kTopK) return std::min(k::mqa::kTopK, opt_.ctx);
    int b = k::mqa::kTopK;
    while (b < n) b = std::max(b + 2048, (b * 5 / 4 + 2047) / 2048 * 2048);
    return std::min(b, opt_.ctx);
}

struct Engine::GraphSet {
    std::vector<sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>> seg;
};

// Submits one GPU segment of the forward for the token in *tok_host_ at n = *n_host_:
// device n update, embed (first) or handoff in (later), the segment's blocks, then the LM
// head (last) or handoff out. Identical in eager mode and under graph recording; ngrid is
// the attention grid bound (sparse path iff ngrid > 2048). Cross-GPU ordering is the caller's.
void Engine::submit_segment(int si, int ngrid, std::vector<std::pair<const char*, sycl::event>>* evs) {
    auto P = [&](const char* cat, sycl::event e) {
        if (evs) evs->emplace_back(cat, std::move(e));
    };
    const Segment& sg = segments_[size_t(si)];
    Dev& d = *devs_[sg.dev];
    sycl::queue& q = *d.q;
    const float eps = cfg_.norm_eps;
    const bool sparse = ngrid > k::mqa::kTopK;
    q.memcpy(d.mqs->n, n_host_, sizeof(int32_t));
    if (cpu_miss_) q.memcpy(d.seq, seq_host_, sizeof(int32_t));
    if (si == 0) P("misc", k::embed_wide(q, embed_host_, tok_host_, d.S));
    else q.memcpy(d.S, handoff_host_, 3 * D * sizeof(float));
    // Residual writes are fused with the reads that follow them (the next block's moe/attn
    // reads, the FFN read, or the final readout); only a segment's first block reads alone.
    const bool last_seg = si + 1 == int(segments_.size());
    const k::ReadCoef readout{{readout_[0], readout_[1], readout_[2]}};
    // write `wc` (u, u2) then produce the reads needed next after block bi's last write
    auto write_then_next = [&](const k::WriteCoef& wc, const float* u2, int bi) {
        if (bi + 1 < sg.b1) {
            Block& nb = *blocks_[size_t(bi + 1)];
            if (nb.moe_ordinal >= 0)
                P("residual", k::wide_write_read(q, d.S, wc, d.u, u2, nb.attn_read, nb.attn_norm, d.x, true, nb.moe_read,
                                                 nb.moe_pre_norm, d.r, D, eps));
            else
                P("residual", k::wide_write_read(q, d.S, wc, d.u, u2, nb.attn_read, nb.attn_norm, d.x, false, {}, nullptr, nullptr, D,
                                                 eps));
        } else if (last_seg) {
            P("residual", k::wide_write_read(q, d.S, wc, d.u, u2, readout, final_norm_dev_, d.x, false, {}, nullptr, nullptr, D, eps));
        } else {
            P("residual", k::wide_write(q, d.S, wc, d.u, D, {}, u2));
        }
    };
    for (int bi = sg.b0; bi < sg.b1; ++bi) {
        Block& b = *blocks_[size_t(bi)];
        const bool moe = b.moe_ordinal >= 0;
        if (bi == sg.b0) {
            if (moe) P("residual", k::wide_read_norm(q, d.S, b.moe_read, b.moe_pre_norm, d.r, D, eps));
            P("residual", k::wide_read_norm(q, d.S, b.attn_read, b.attn_norm, d.x, D, eps));
        }
        if (moe) {
            P("router", b.gate_down.gemv(q, d.r, d.gz));
            const bool cpu = cpu_miss_ && b.cpu_table;
            k::CpuMiss cm;
            if (cpu) {
                const int o = b.moe_ordinal;
                cm = {d.seq, miss_ready_ + size_t(o) * 16, miss_slots_ + size_t(o) * 16, miss_w_ + size_t(o) * 16, miss_z_ + size_t(o) * 768, d.gz + 512, d.nmiss};
            }
            P("router", k::router_topk(q, d.gz, b.router_bias, cfg_.routed_scale, d.ids, d.gw, d.host_ids, d.host_w, {},
                                       cpu ? b.cpu_table : b.slot_table, d.slots, 1, 512, b.use_counts, cm));
            if (fork_) {
                // Shortcut MoE: the routed path depends only on the router, so it runs on the side
                // queue concurrently with the mixer and the shared expert (joined before the write).
                sycl::queue& q2 = *d.q2;
                q2.ext_oneapi_submit_barrier({q.ext_oneapi_submit_barrier()});
                P("routed experts", k::expert_up_mxfp4_v3<16, 3>(q2, d.slots, cfg_.experts_per_tok, d.gz + 512, d.eh));
                P("routed experts", k::expert_down_mxfp4_v2<4>(q2, d.slots, cfg_.experts_per_tok, d.eh, d.gw, d.y768));
                P("routed experts", k::rmsnorm(q2, d.y768, b.routed_norm, d.yn768, 768, eps));
                P("routed experts", b.latent_up.gemv(q2, d.yn768, d.u2));
                d.join = q2.ext_oneapi_submit_barrier();
            }
        }
        if (b.spec.mixer == MixerKind::GDP) {
            P("gdp gemv", b.gdp_proj.gemv(q, d.x, d.proj));
            P("gdp core", k::gdp_decode(q, d.proj, b.gst(cur_), b.gcv(cur_), b.gdp_small, d.mix));
            P("gdp gemv", b.gdp_wo.gemv(q, d.mix, d.u));
        } else {
            if (opt_.fp8_ref) {
                P("fp8 emu", k::fake_quant_fp8_act(q, d.x, d.xq, D));
                P("attn gemv", b.attn_qkvi.gemv(q, d.xq, d.proj));
                P("attn gemv", b.attn_idx.gemv(q, d.x, d.proj + 4608));
            } else {
                P("attn gemv", b.attn_qkvi.gemv(q, d.x, d.proj));
            }
            const k::KvView kvv = d.kv.view(d.kvs[size_t(cur_)]->table(), b.kv_layer);
            P("attn core", k::attn_store_kv(q, d.proj, b.idx_kn_w, b.idx_kn_b, cfg_.dsa_norm_eps, kvv, d.mqs->n, d.wi));
            if (sparse) {
                P("attn core", k::layernorm(q, d.x, b.idx_qn_w, b.idx_qn_b, d.xn, D, cfg_.dsa_norm_eps));
                if (opt_.fp8_ref) P("fp8 emu", k::fake_quant_fp8_act(q, d.xn, d.xn, D));
                P("attn gemv", b.idx_wq_b.gemv(q, d.xn, d.qi));
            }
            P("attn core", k::sparse_mqa_decode(q, d.proj, d.qi, d.wi, kvv, ngrid, *d.mqs, d.mix));
            if (opt_.fp8_ref) P("fp8 emu", k::fake_quant_fp8_act(q, d.mix, d.mix, 4096));
            P("attn gemv", b.attn_wo.gemv(q, d.mix, d.u));
        }
        if (b.spec.ffn == FfnKind::None) {
            write_then_next(b.attn_write, nullptr, bi);
            continue;
        }
        P("residual", k::wide_write_read(q, d.S, b.attn_write, d.u, nullptr, b.ffn_read, b.ffn_norm, d.h, false, {}, nullptr, nullptr, D,
                                         eps));
        if (opt_.fp8_ref) P("fp8 emu", k::fake_quant_fp8_act(q, d.h, d.h, D));  // h feeds only w1 (dense/shared)
        if (b.spec.ffn == FfnKind::Dense) {
            P("dense ffn", b.ffn_w1.gemv(q, d.h, d.t));
            P("act", k::clamped_relu2_inplace(q, d.t, b.ffn_hidden, cfg_.act_clamp));
            if (opt_.fp8_ref) P("fp8 emu", k::fake_quant_fp8_act(q, d.t, d.t, b.ffn_hidden));
            P("dense ffn", b.ffn_w2.gemv(q, d.t, d.u));
            write_then_next(b.ffn_write, nullptr, bi);
        } else {
            P("shared expert", b.sh_w1.gemv(q, d.h, d.t));
            P("act", k::clamped_relu2_inplace(q, d.t, 4096, cfg_.act_clamp));
            if (opt_.fp8_ref) P("fp8 emu", k::fake_quant_fp8_act(q, d.t, d.t, 4096));
            P("shared expert", b.sh_w2.gemv(q, d.t, d.u));
            if (fork_) {
                q.ext_oneapi_submit_barrier({d.join});
            } else {
                P("routed experts", k::expert_up_mxfp4_v3<16, 3>(q, d.slots, cfg_.experts_per_tok, d.gz + 512, d.eh));
                P("routed experts", k::expert_down_mxfp4_v2<4>(q, d.slots, cfg_.experts_per_tok, d.eh, d.gw, d.y768));
                if (cpu_miss_ && b.cpu_table) {
                    const int o = b.moe_ordinal;
                    P("routed experts", k::rmsnorm_join(q, d.y768, miss_y_ + size_t(o) * 768, miss_done_ + size_t(o) * 16, d.seq, d.nmiss, miss_err_,
                                                        b.routed_norm, d.yn768, eps));
                } else {
                    P("routed experts", k::rmsnorm(q, d.y768, b.routed_norm, d.yn768, 768, eps));
                }
                P("routed experts", b.latent_up.gemv(q, d.yn768, d.u2));
            }
            write_then_next(b.ffn_write, d.u2, bi);
        }
    }
    if (!last_seg) {
        q.memcpy(handoff_host_, d.S, 3 * D * sizeof(float));
        return;
    }
    P("lm head", lm_head_->gemv(q, d.x, d.logits));
    P("lm head", k::argmax(q, d.logits, cfg_.vocab, d.argmax_part, d.tok, next_host_));
}

Engine::GraphSet& Engine::graphs_for(int ngrid) {
    const int gkey = ngrid * 64 + cur_;  // recorded pointers depend on the session (GDP slot, page table)
    auto it = graphs_.find(gkey);
    if (it != graphs_.end()) return *it->second;
    namespace sexp = sycl::ext::oneapi::experimental;
    const auto t0 = std::chrono::steady_clock::now();
    auto gs = std::make_unique<GraphSet>();
    for (int si = 0; si < int(segments_.size()); ++si) {
        sycl::queue& q = *devs_[segments_[size_t(si)].dev]->q;
        sexp::command_graph<sexp::graph_state::modifiable> g(q.get_context(), q.get_device());
        Dev& dd = *devs_[segments_[size_t(si)].dev];
        if (fork_) g.begin_recording({q, *dd.q2});
        else g.begin_recording(q);
        submit_segment(si, ngrid, nullptr);
        if (fork_) g.end_recording({q, *dd.q2});
        else g.end_recording(q);
        gs->seg.push_back(g.finalize());
    }
    if (opt_.verbose)
        std::fprintf(stderr, "[engine] recorded token graph for attention grid %d in %.1f ms\n", ngrid,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return *graphs_.emplace(gkey, std::move(gs)).first->second;
}

// Dynamic expert cache (decode): every kDynWindow tokens, fold the router tallies into decayed
// scores and swap the hottest uncached experts of each layer into the VRAM slots of its coldest
// cached ones. Order: (1) tables point the victims at host memory (compute queue, after all work
// that may still read them), (2) the copy queue overwrites the victims' slots, (3) the tables point
// the new experts at VRAM once their copies are done. Prefill staging prefetches are dropped.
void Engine::cache_maintain(bool count_hits, bool force) {
    if (!dyn_cache_) return;
    cache_poll(force);
    if (!force && pos_ - dyn_last_pos_ < kDynWindow) return;
    for (auto& dp : devs_)
        if (dp->dyn_pending) return;  // previous update still copying
    dyn_last_pos_ = pos_;
    const uint64_t slot = store_->slot_bytes();
    std::vector<uint32_t> c(512);
    for (auto& dp : devs_) {
        Dev& d = *dp;
        std::vector<Block*> bl;
        for (auto& b : blocks_)
            if (b->moe_ordinal >= 0 && b->dev == d.index) bl.push_back(b.get());
        if (mtp_ && mtp_->dev == d.index) bl.push_back(mtp_.get());
        struct Swap { Block* b; int e, v, s; };
        std::vector<Swap> swaps;
        std::vector<std::pair<float, Swap>> cand;
        for (Block* b : bl) {
            if (b->uncached.empty() || !b->cache_vram) continue;
            d.q->memcpy(c.data(), b->use_counts, 512 * 4).wait();
            // A long prompt brings far more picks than a decode window: weigh it like kDynPromptWindows windows.
            double total = 0;
            for (int e = 0; e < 512; ++e) total += double(c[size_t(e)] - b->last_counts[size_t(e)]);
            const double cap = double(kDynPromptWindows) * kDynWindow * cfg_.experts_per_tok;
            const float wscale = total > cap ? float(cap / total) : 1.f;
            for (int e = 0; e < 512; ++e) {
                const uint32_t dl = c[size_t(e)] - b->last_counts[size_t(e)];
                b->last_counts[size_t(e)] = c[size_t(e)];
                if (b != mtp_.get() && count_hits) {
                    dyn_tot_ += dl;
                    if (b->slot_of[size_t(e)] >= 0) dyn_hit_ += dl;
                }
                b->score[size_t(e)] = b->score[size_t(e)] * kDynDecay + wscale * float(dl);
            }
            // hottest uncached vs coldest cached
            std::vector<int> unc(b->uncached), cac;
            for (int e = 0; e < 512; ++e)
                if (b->slot_of[size_t(e)] >= 0) cac.push_back(e);
            if (ssd_)  // only experts already in RAM move to VRAM (no reads here)
                unc.erase(std::remove_if(unc.begin(), unc.end(), [&](int e) {
                    const int id = ssd_->id(b->moe_ordinal, e);
                    if (!ssd_->try_acquire(id)) return true;
                    ssd_->release(&id, 1);
                    return false;
                }), unc.end());
            std::sort(unc.begin(), unc.end(), [&](int a, int x) { return b->score[size_t(a)] > b->score[size_t(x)]; });
            std::sort(cac.begin(), cac.end(), [&](int a, int x) { return b->score[size_t(a)] < b->score[size_t(x)]; });
            for (size_t i = 0; i < std::min(unc.size(), cac.size()); ++i) {
                const float gain = b->score[size_t(unc[i])] - b->score[size_t(cac[i])];
                if (gain < kDynHysteresis) break;
                cand.push_back({gain, Swap{b, unc[i], cac[i], b->slot_of[size_t(cac[i])]}});
            }
        }
        if (cand.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& x) { return a.first > x.first; });
        for (size_t i = 0; i < std::min(cand.size(), size_t(kDynMaxSwaps)); ++i) swaps.push_back(cand[i].second);
        std::vector<const uint8_t*> src;
        if (ssd_) {
            std::vector<Swap> ok;
            for (auto& sw : swaps) {
                const int id = ssd_->id(sw.b->moe_ordinal, sw.e);
                if (const uint8_t* p = ssd_->try_acquire(id)) {  // pinned until the copy has landed (cache_poll)
                    ok.push_back(sw);
                    src.push_back(p);
                    dyn_pins_.push_back(id);
                }
            }
            swaps.swap(ok);
            if (swaps.empty()) continue;
        } else {
            for (auto& sw : swaps) src.push_back(store_->expert(sw.b->moe_ordinal, sw.e));
        }
        dyn_swaps_ += long(swaps.size());
        d.q->wait();
        d.qc->wait();
        d.stage_issued = d.stage_consumed;  // prefetched slabs follow the old uncached lists
        std::vector<Block*> touched;
        for (auto& sw : swaps) {
            Block* b = sw.b;
            // victim v becomes uncached at e's uncached index; e gets v's VRAM slot
            const int ui = b->unc_idx[size_t(sw.e)];
            b->uncached[size_t(ui)] = sw.v;
            b->unc_idx[size_t(sw.v)] = ui;
            b->unc_idx[size_t(sw.e)] = -1;
            b->slot_of[size_t(sw.v)] = -1;
            b->slot_of[size_t(sw.e)] = sw.s;
            if (std::find(touched.begin(), touched.end(), b) == touched.end()) touched.push_back(b);
        }
        // tables: phase 1 = nobody points at a victim slot; phase 2 (final) once the copies landed
        auto fill = [&](Block* b, bool final_) {
            const uint8_t** t = b->tbl_host + (final_ ? 4 * 512 : 0);
            for (int e = 0; e < 512; ++e) {
                const int s2 = b->slot_of[size_t(e)];
                bool vram = s2 >= 0;
                if (!final_ && vram)  // newly cached experts stay on host until their copy lands
                    for (auto& sw : swaps)
                        if (sw.b == b && sw.e == e) vram = false;
                const uint8_t* p = vram ? b->cache_vram + size_t(s2) * slot : ssd_ ? ssd_->address(b->moe_ordinal, e) : store_->expert(b->moe_ordinal, e);
                t[e] = p;
                t[3 * 512 + e] = vram ? p : reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(p) | 1u);
                for (int sl = 0; sl < 2; ++sl) {
                    const int ui = b->unc_idx[size_t(e)];
                    t[512 * (1 + sl) + e] = (ui >= 0 && ui < d.slab_slots) ? d.slab[sl] + size_t(ui) * slot : p;
                }
            }
        };
        for (Block* b : touched) {
            fill(b, false);
            fill(b, true);
            upload_tables(d, *b, false);
        }
        sycl::event e1 = d.q->ext_oneapi_submit_barrier();
        d.qc->ext_oneapi_submit_barrier({e1});
        for (size_t i = 0; i < swaps.size(); ++i) d.qc->memcpy(swaps[i].b->cache_vram + size_t(swaps[i].s) * slot, src[i], slot);
        d.dyn_copies = d.qc->ext_oneapi_submit_barrier();
        d.dyn_touched = touched;
        d.dyn_pending = true;
    }
}

void Engine::upload_tables(Dev& d, Block& b, bool final_) {
    const uint8_t** t = b.tbl_host + (final_ ? 4 * 512 : 0);
    d.q->memcpy(b.slot_table, t, 512 * sizeof(void*));
    if (b.cpu_table) d.q->memcpy(b.cpu_table, t + 3 * 512, 512 * sizeof(void*));
    for (int sl = 0; sl < 2; ++sl)
        if (b.stage_table[sl]) d.q->memcpy(b.stage_table[sl], t + 512 * (1 + sl), 512 * sizeof(void*));
}

// Final table uploads of a dynamic-cache update once its copies have finished (non-blocking check).
void Engine::cache_poll(bool block) {
    for (auto& dp : devs_) {
        Dev& d = *dp;
        if (!d.dyn_pending) continue;
        if (!block && d.dyn_copies.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete)
            continue;
        d.dyn_copies.wait();
        for (Block* b : d.dyn_touched) upload_tables(d, *b, true);
        d.dyn_touched.clear();
        d.dyn_pending = false;
    }
    if (!dyn_pins_.empty() && std::none_of(devs_.begin(), devs_.end(), [](auto& d) { return d->dyn_pending; })) {
        ssd_->release(dyn_pins_.data(), int(dyn_pins_.size()));
        for (int id : dyn_pins_) ssd_->demote(id);
        dyn_pins_.clear();
    }
}

void Engine::kv_ensure(int rows) {
    rows = std::min(rows, opt_.ctx);
    for (auto& d : devs_)
        if (d->kv_layers) d->kvs[size_t(cur_)]->ensure(d->kv, rows);
}

int32_t Engine::step(int32_t token, std::vector<float>* logits_out) {
    if (tp_) {
        const int32_t r = tp_->step(token, logits_out);
        pos_ = tp_->pos();
        return r;
    }
    cache_maintain();
    if (pos_ >= opt_.ctx) throw std::runtime_error("context full");
    const int n = pos_ + 1;
    kv_ensure(n);
    *tok_host_ = token;
    *n_host_ = n;
    if (cpu_miss_) {
        {
            std::lock_guard<std::mutex> lk(miss_mu_);
            miss_job_ = ++*seq_host_;
        }
        miss_cv_.notify_all();
    }
    const bool use_graph = opt_.graphs && !opt_.profile;
    const int ngrid = use_graph ? grid_bucket(n) : n;
    std::vector<std::pair<const char*, sycl::event>> evs;
    GraphSet* gs = use_graph ? &graphs_for(ngrid) : nullptr;
    sycl::event prev;
    for (int si = 0; si < int(segments_.size()); ++si) {
        sycl::queue& q = *devs_[segments_[size_t(si)].dev]->q;
        if (gs) {
            prev = q.submit([&](sycl::handler& h) {
                if (si > 0) h.depends_on(prev);
                h.ext_oneapi_graph(gs->seg[size_t(si)]);
            });
        } else {
            if (si > 0) {
                if (opt_.profile) prev.wait();  // cross-device barrier on profiling queues faults (see prefill)
                else q.ext_oneapi_submit_barrier({prev});
            }
            submit_segment(si, ngrid, opt_.profile ? &evs : nullptr);
            prev = q.ext_oneapi_submit_barrier();
        }
    }
    prev.wait();
    if (cpu_miss_) {
        std::unique_lock<std::mutex> lk(miss_mu_);
        miss_cv_.wait(lk, [&] { return miss_fin_ == miss_job_; });
        if (*miss_err_) {
            *miss_err_ = 0;
            if (++miss_timeouts_ <= 3) std::fprintf(stderr, "[engine] WARNING: GPU timed out waiting for CPU experts (token %d)\n", pos_);
        }
    }
    Dev& dl = *devs_.back();
    if (logits_out) {
        logits_out->resize(size_t(cfg_.vocab));
        dl.q->memcpy(logits_out->data(), dl.logits, size_t(cfg_.vocab) * 4).wait();
    }
    if (opt_.profile) {
        for (auto& [cat, e] : evs) {
            const double us = double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                     e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
            auto& slot = prof_[cat];
            slot.first += us;
            slot.second += 1;
        }
        ++prof_steps_;
    }
    ++pos_;
    return *next_host_;
}

// ---- batched prefill ----------------------------------------------------------------
// Chunk of M tokens at positions pos_..pos_+M-1, layer by layer: batched W8A8 GEMMs for all
// projections, batched residual/router/norm ops; the GDP recurrence, attention and routed
// experts still run token by token inside the chunk (to be replaced by batched kernels).
void Engine::prefill_segment(int si, int M, int base_pos, int buf, std::vector<std::pair<const char*, sycl::event>>* evs) {
    auto P = [&](const char* cat, sycl::event e) {
        if (evs) evs->emplace_back(cat, std::move(e));
    };
    const Segment& sg = segments_[size_t(si)];
    Dev& d = *devs_[sg.dev];
    sycl::queue& q = *d.q;
    const float eps = cfg_.norm_eps;
    float* handoff = pf_handoff_[buf];
    const int32_t* pn = pn_host_[buf];
    if (chunk_mode_ == 2) {  // multi-session batch: per-row n and session
        q.memcpy(d.rown, rown_host_[buf], size_t(M) * 4);
        q.memcpy(d.rsess, rsess_host_[buf], size_t(M) * 4);
        mix_buf_ = buf;
        if (bmiss_job_[buf]) q.memcpy(d.bseq[buf], bmiss_[buf]->seq_host, 4);
    } else if (batch_numerics_) {  // multi-session MTP verify: session slot for the batched GDP kernel
        q.memcpy(d.rsess, rsess_host_[buf], 4);
        if (vmiss_) {  // all rows on the batched CPU miss path
            mix_buf_ = buf;
            q.memcpy(d.bseq[buf], bmiss_[buf]->seq_host, 4);
        }
    }
    const int sb0 = pf_b0_ >= 0 ? pf_b0_ : sg.b0, sb1 = pf_b1_ >= 0 ? pf_b1_ : sg.b1;
    if (sb0 != sg.b0) P("pf misc", k::copy_f32(q, handoff, d.pS, size_t(M) * 3 * D));  // piece boundary
    else if (si == 0 && img_emb_) P("pf misc", k::embed_wide_img(q, embed_host_, ptok_host_[buf], img_row_host_[buf], img_emb_, d.pS, D, M));
    else if (si == 0) P("pf misc", k::embed_wide(q, embed_host_, ptok_host_[buf], d.pS, D, M));
    else P("pf misc", k::copy_f32(q, handoff, d.pS, size_t(M) * 3 * D));  // kernel, not memcpy: see copy_f32
    auto dbg = [&](const char* what, int bi) {
        if (pf_sync_debug_) { q.wait(); std::fprintf(stderr, "[pf-debug] block %d %s ok\n", bi, what); }
    };
    dbg("segment start", sg.b0);
    // Mixed batch (chunk_mode_ 2 with a prefill part): rows [0, Md) decode, [Md, M) one prefill chunk.
    const int Md = chunk_mode_ == 2 ? mix_md_ : M, Mp = M - Md;
    auto MM = [&](const Mat& m, const Mat* alt, const float* x, float* y, int ldy, const char* cat) { mm(d, m, alt, x, M, y, ldy, cat, evs); };
    for (int bi = sb0; bi < sb1; ++bi) {
        Block& b = *blocks_[size_t(bi)];
        const bool moe = b.moe_ordinal >= 0;
        if (moe) {
            P("pf residual", k::wide_read_norm(q, d.pS, b.moe_read, b.moe_pre_norm, d.pR, D, eps, {}, M));
            dbg("moe read", bi);
            MM(b.gate_down_q, &b.gate_down, d.pR, d.pGz, 1280, "pf router");
            dbg("gate gemm", bi);
            if ((chunk_mode_ == 2 || vmiss_) && bmiss_job_[buf] && b.cpu_table) {
                const int Mc = exp_rows_, Mr = M - exp_rows_;
                // decode rows: uncached experts go to the batch CPU worker; prefill rows: plain table
                BatchMiss& bm = *bmiss_[buf];
                const size_t o = size_t(b.moe_ordinal), R = size_t(bm.rows);
                const k::CpuMiss cm{d.bseq[buf], bm.ready + o * R * 16, bm.slots + o * R * 16, bm.w + o * R * 16, bm.z + o * R * 768,
                                    d.pGz + 512, d.bnmiss, 1280};
                P("pf router", k::router_topk(q, d.pGz, b.router_bias, cfg_.routed_scale, d.pIds, d.pGw, nullptr, nullptr, {}, b.cpu_table,
                                              d.pSlots, Mc, 1280, b.use_counts, cm));
                if (Mr > 0)
                    P("pf router", k::router_topk(q, d.pGz + size_t(Mc) * 1280, b.router_bias, cfg_.routed_scale, d.pIds + size_t(Mc) * 16,
                                                  d.pGw + size_t(Mc) * 16, nullptr, nullptr, {}, b.slot_table, d.pSlots + size_t(Mc) * 16, Mr,
                                                  1280, b.use_counts));
            } else {
                P("pf router", k::router_topk(q, d.pGz, b.router_bias, cfg_.routed_scale, d.pIds, d.pGw, nullptr, nullptr, {}, b.slot_table,
                                              d.pSlots, M, 1280, b.use_counts));
            }
            dbg("router", bi);
        }
        P("pf residual", k::wide_read_norm(q, d.pS, b.attn_read, b.attn_norm, d.pX, D, eps, {}, M));
        if (b.spec.mixer == MixerKind::GDP) {
            MM(b.gdp_proj, nullptr, d.pX, d.pProj, gdp::kProjRows, "pf gdp gemm");
            dbg("gdp proj gemm", bi);
            if (chunk_mode_ == 2 && mix_spec_) {  // verify rows of one session: token by token, snapshots per micro-batch
                const int s = rsess_host_[buf][0];
                for (int t = 0; t < Md; ++t) {
                    P("pf gdp core", k::gdp_decode_batch(q, d.pProj + size_t(t) * gdp::kProjRows, b.gdp_state, b.gdp_conv, b.gdp_small,
                                                         d.pMix + size_t(t) * gdp::kGate, 1, d.rsess + t));
                    if (b.snap_state && t < std::min(Md, opt_.mtp)) {
                        const size_t si = size_t(buf) * opt_.mtp + t;
                        q.memcpy(b.snap_state + si * gdp::kStateFloats, b.gst(s), gdp::kStateFloats * 4);
                        q.memcpy(b.snap_conv + si * gdp::kConvStateFloats, b.gcv(s), gdp::kConvStateFloats * 4);
                    }
                }
            } else if (chunk_mode_ == 2) {
                if (Md > 0) P("pf gdp core", k::gdp_decode_batch(q, d.pProj, b.gdp_state, b.gdp_conv, b.gdp_small, d.pMix, Md, d.rsess));
                int r0 = Md;
                size_t ord = 0;  // this layer's index among the GDP layers (checkpoint layout of gdp_save)
                for (int bj = 0; bj < bi; ++bj) ord += blocks_[size_t(bj)]->gdp_state ? 1 : 0;
                const size_t per = gdp::kStateFloats + gdp::kConvStateFloats;
                for (const MixPart& part : mix_pf_) {  // each prefill part: chunked recurrence on its own slot
                    const int s = part.sess;
                    // sub-ranges end at the part's checkpoints: the state after each is copied out
                    int a = 0;
                    size_t si2 = 0;
                    while (a < part.rows) {
                        const int e = si2 < part.saves.size() ? std::min(part.saves[si2].first, part.rows) : part.rows;
                        const int n = e - a;
                        if (n > 0) {
                            const float* pr = d.pProj + size_t(r0 + a) * gdp::kProjRows;
                            float* mo = d.pMix + size_t(r0 + a) * gdp::kGate;
                            k::GdpScratch& gs = *d.gdp_pf;
                            P("pf gdp prep", k::gdp_prep(q, pr, b.gcv(s), b.gdp_small, n, gdp::kProjRows, gs));
                            P("pf gdp prep", k::gdp_conv_tail(q, pr, b.gcv(s), n, gdp::kProjRows));
                            if (n >= 64) {
                                P("pf gdp chunk", k::gdp_chunk_a(q, n, gs));
                                P("pf gdp scan", k::gdp_chunk_b(q, b.gst(s), n, gs));
                            } else {
                                P("pf gdp scan", k::gdp_scan(q, b.gst(s), n, gs, {}, nullptr, 0));
                            }
                            P("pf gdp post", k::gdp_post(q, pr, b.gdp_small, n, gdp::kProjRows, gs, mo, gdp::kGate));
                        }
                        while (si2 < part.saves.size() && part.saves[si2].first <= e) {
                            float* h = part.saves[si2++].second + ord * per;
                            q.memcpy(h, b.gst(s), gdp::kStateFloats * 4);
                            q.memcpy(h + gdp::kStateFloats, b.gcv(s), gdp::kConvStateFloats * 4);
                        }
                        a = e;
                    }
                    r0 += part.rows;
                }
            } else if (batch_numerics_) {
                // multi-session MTP verify: token by token with the batched decode kernel (the same
                // numerics as a decode row), snapshots of state + conv after each token
                for (int t = 0; t < M; ++t) {
                    P("pf gdp core", k::gdp_decode_batch(q, d.pProj + size_t(t) * gdp::kProjRows, b.gdp_state, b.gdp_conv, b.gdp_small,
                                                         d.pMix + size_t(t) * gdp::kGate, 1, d.rsess));
                    if (chunk_mode_ == 1 && b.snap_state && t < std::min(M, opt_.mtp)) {
                        q.memcpy(b.snap_state + size_t(t) * gdp::kStateFloats, b.gst(cur_), gdp::kStateFloats * 4);
                        q.memcpy(b.snap_conv + size_t(t) * gdp::kConvStateFloats, b.gcv(cur_), gdp::kConvStateFloats * 4);
                    }
                }
            } else if (std::getenv("NEMO_PF_GDP_SEQ")) {
                P("pf gdp core", k::gdp_decode(q, d.pProj, b.gst(cur_), b.gcv(cur_), b.gdp_small, d.pMix, {}, M));
            } else {
                k::GdpScratch& gs = *d.gdp_pf;
                P("pf gdp prep", k::gdp_prep(q, d.pProj, b.gcv(cur_), b.gdp_small, M, gdp::kProjRows, gs));
                const bool snap = chunk_mode_ == 1 && b.snap_state;
                if (snap) P("pf gdp prep", k::gdp_conv_snap(q, d.pProj, b.gcv(cur_), b.snap_conv, std::min(M, opt_.mtp), gdp::kProjRows));
                P("pf gdp prep", k::gdp_conv_tail(q, d.pProj, b.gcv(cur_), M, gdp::kProjRows));
                if (M >= 64 && !snap && !std::getenv("NEMO_PF_GDP_SCAN")) {  // chunked WY form
                    P("pf gdp chunk", k::gdp_chunk_a(q, M, gs));
                    P("pf gdp scan", k::gdp_chunk_b(q, b.gst(cur_), M, gs));
                } else {
                    P("pf gdp scan", k::gdp_scan(q, b.gst(cur_), M, gs, {}, snap ? b.snap_state : nullptr, snap ? std::min(M, opt_.mtp) : 0));
                }
                P("pf gdp post", k::gdp_post(q, d.pProj, b.gdp_small, M, gdp::kProjRows, gs, d.pMix, gdp::kGate));
            }
            MM(b.gdp_wo, nullptr, d.pMix, d.pU, D, "pf gdp gemm");
        } else {
            attn_chunk(b, d, M, base_pos, pn, evs);
            MM(b.attn_wo, nullptr, d.pMix, d.pU, D, "pf attn gemm");
        }
        P("pf residual", k::wide_write(q, d.pS, b.attn_write, d.pU, D, {}, nullptr, M));
        if (pf_sync_debug_) { q.wait(); std::fprintf(stderr, "[pf-debug] block %d mixer ok\n", bi); }
        if (b.spec.ffn == FfnKind::None) continue;
        P("pf residual", k::wide_read_norm(q, d.pS, b.ffn_read, b.ffn_norm, d.pX, D, eps, {}, M));
        if (b.spec.ffn == FfnKind::Dense) {
            MM(b.ffn_w1, nullptr, d.pX, d.pT, b.ffn_hidden, "pf dense ffn");
            P("pf act", k::clamped_relu2_inplace(q, d.pT, M * b.ffn_hidden, cfg_.act_clamp));
            MM(b.ffn_w2, nullptr, d.pT, d.pU, D, "pf dense ffn");
            P("pf residual", k::wide_write(q, d.pS, b.ffn_write, d.pU, D, {}, nullptr, M));
        } else {
            MM(b.sh_w1, nullptr, d.pX, d.pT, 4096, "pf shared");
            P("pf act", k::clamped_relu2_inplace(q, d.pT, M * 4096, cfg_.act_clamp));
            MM(b.sh_w2, nullptr, d.pT, d.pU, D, "pf shared");
            moe_chunk(b, d, M, evs);
            P("pf residual", k::wide_write(q, d.pS, b.ffn_write, d.pU, D, {}, d.pU2, M));
        }
        if (pf_sync_debug_) { q.wait(); std::fprintf(stderr, "[pf-debug] block %d ffn ok\n", bi); }
    }
    if (si + 1 < int(segments_.size()) || sb1 != sg.b1) {
        P("pf misc", k::copy_f32(q, d.pS, handoff, size_t(M) * 3 * D));
        return;
    }
    const k::ReadCoef readout{{readout_[0], readout_[1], readout_[2]}};
    // post-norm hidden of every chunk token (LM head input; MTP input)
    P("pf lm head", k::wide_read_norm(q, d.pS, readout, final_norm_dev_, d.pH, D, eps, {}, M));
    if (mtp_ && mtp_hidden_unit_) P("mtp", k::wide_read_norm(q, d.pS, readout, mtp_ones_, d.pHm, D, eps, {}, M));
    if (chunk_mode_ == 2 && mix_spec_) P("mtp", k::copy_f32(q, d.pHm, d.specH[buf], size_t(M) * D));  // for spec_commit_mb
    if (chunk_mode_ == 2 && mtp_ && !mix_spec_ && !std::getenv("NEMO_MTP_NOFILL")) {
        // MTP KV: decode row j (session s at position p) fills p-1 with (carry_s, its token); a
        // prefill part at base.. fills base-1.. with [carry_s, h_base..] and its tokens. Then
        // carry_s = hidden of the session's last row; checkpoints inside parts store their carry.
        int32_t* fh = mfill_host_[buf];
        const int P2 = opt_.prefill_chunk;
        int32_t *frn = fh, *frs = fh + P2, *ftok = fh + 2 * P2, *gcode = fh + 3 * P2, *ccode = fh + 5 * P2;
        int nf = 0, nc = 0;
        for (int j = 0; j < Md; ++j) {
            const int s = rsess_host_[buf][j], n = rown_host_[buf][j];
            frn[nf] = n - 1;
            frs[nf] = s;
            ftok[nf] = ptok_host_[buf][j];
            gcode[2 * nf] = nf, gcode[2 * nf + 1] = -s - 1;
            ++nf;
            ccode[2 * nc] = -s - 1, ccode[2 * nc + 1] = j;
            ++nc;
        }
        int r0 = Md;
        for (const MixPart& part : mix_pf_) {
            const int s = part.sess, base = rown_host_[buf][r0] - 1;
            for (const auto& sv : part.saves) {  // carry at the checkpoint = hidden of the row before it
                float* h = sv.second + gdp_state_floats() - D;
                if (sv.first > 0) q.memcpy(h, d.pHm + size_t(r0 + sv.first - 1) * D, D * 4);
                else q.memcpy(h, mtp_carry(s), D * 4);
            }
            for (int j = base > 0 ? 0 : 1; j < part.rows; ++j) {
                frn[nf] = base + j;
                frs[nf] = s;
                ftok[nf] = ptok_host_[buf][r0 + j];
                gcode[2 * nf] = nf, gcode[2 * nf + 1] = j == 0 ? -s - 1 : r0 + j - 1;
                ++nf;
            }
            ccode[2 * nc] = -s - 1, ccode[2 * nc + 1] = r0 + part.rows - 1;
            ++nc;
            r0 += part.rows;
        }
        if (nf > 0) {
            P("mtp", rows_copy(q, nf, gcode, d.mtpH, d.pHm, d.mtpC, D));
            P("mtp", rows_copy(q, nc, ccode, d.mtpH, d.pHm, d.mtpC, D));
            q.memcpy(d.mrown, frn, size_t(nf) * 4);
            q.memcpy(d.mrsess, frs, size_t(nf) * 4);
            mtp_fill(d, nf, d.mtpH, ftok, d.mrown, d.mrsess, nullptr, evs);
        } else if (nc > 0) {
            P("mtp", rows_copy(q, nc, ccode, d.mtpH, d.pHm, d.mtpC, D));
        }
    }
    if (chunk_mode_ == 2) {  // multi-session batch: logits + argmax for every decode row (+ each prefill part's last row)
        int rows = Md, last = Md - 1;
        for (const auto& pp : mix_pf_) {  // compact the parts' last rows to Md, Md+1, ... (sources lie at or after them)
            last += pp.rows;
            if (last != rows) P("pf lm head", k::copy_f32(q, d.pH + size_t(last) * D, d.pH + size_t(rows) * D, D));
            ++rows;
        }
        (void)Mp;
        mm(d, *lm_head_, nullptr, d.pH, rows, d.bLog, cfg_.vocab, "pf lm head", evs);
        for (int t = 0; t < rows; ++t)
            P("pf lm head", k::argmax(q, d.bLog + size_t(t) * cfg_.vocab, cfg_.vocab, d.argmax_part, d.tok, bnext_host_ + size_t(buf) * opt_.prefill_chunk + t));
        if (mb_samp_[buf]) {
            q.memcpy(d.sampT, samp_host_[buf], size_t(rows) * 4);
            q.memcpy(d.sampF, samp_host_[buf] + samp_rows_, size_t(rows) * 4);
            P("pf lm head", k::logit_candidates(q, d.bLog, cfg_.vocab, rows, d.sampT, d.sampF, cand_idx_[buf], cand_val_[buf], cand_n_[buf], kSampleCap));
        }
        return;
    }
    if (chunk_mode_ == 1) {  // verify: logits + argmax for every row
        mm(d, *lm_head_, nullptr, d.pH, M, d.vLog, cfg_.vocab, "pf lm head", evs);
        for (int t = 0; t < M; ++t)
            P("pf lm head", k::argmax(q, d.vLog + size_t(t) * cfg_.vocab, cfg_.vocab, d.argmax_part, d.tok, vfy_host_ + t));
        return;
    }
    // logits only for the chunk's last token
    P("pf lm head", lm_head_->gemv(q, d.pH + size_t(M - 1) * D, d.logits));
    P("pf lm head", k::argmax(q, d.logits, cfg_.vocab, d.argmax_part, d.tok, next_host_));
    if (mtp_) {
        // MTP cache fill: position p takes (h_p, token p+1). The chunk covers tokens base..base+M-1, so
        // rows are positions base-1 .. base+M-2 with hidden [carry, h_base..h_{base+M-2}] and the
        // chunk's own tokens. The last hidden becomes the carry (pending row for the next chunk/round).
        float* carry = mtp_carry(cur_);
        if (base_pos > 0) P("mtp", k::copy_f32(q, carry, d.mtpH, D));  // carry = h_{base-1}
        if (M > 1) P("mtp", k::copy_f32(q, d.pHm, d.mtpH + D, size_t(M - 1) * D));
        const int skip = base_pos > 0 ? 0 : 1;
        const int rows = M - skip;
        if (rows > 0 && !std::getenv("NEMO_MTP_NOFILL")) {
            int32_t* pnm = mtp_pn_host_ + size_t(buf) * opt_.prefill_chunk;
            for (int t = 0; t < rows; ++t) pnm[t] = base_pos - 1 + skip + t + 1;
            mtp_fill(d, rows, d.mtpH + size_t(skip) * D, ptok_host_[buf] + skip, nullptr, nullptr, pnm, evs);
        }
        P("mtp", k::copy_f32(q, d.pHm + size_t(M - 1) * D, carry, D));  // new carry
    }
}

// y[M][ldy] = m . x[M][m.K]: multi-token GEMV for M <= 4 (alt: a BF16 twin used there instead,
// e.g. the router/latent matrices so expert choices match decode), else int8 quantize + XMX GEMM.
void Engine::mm(Dev& d, const Mat& m, const Mat* alt, const float* x, int M, float* y, int ldy, const char* cat, EvList* evs) {
    // Mixed batch: the decode rows take the batch GEMM, the prefill rows the prefill GEMM.
    if (chunk_mode_ == 2 && M == mix_m_ && mix_md_ < M) {
        const int md = mix_md_;
        if (md > 0) mm_rows(d, m, alt, x, md, y, ldy, cat, evs, true);
        mm_rows(d, m, alt, x + size_t(md) * m.K, M - md, y + size_t(md) * ldy, ldy, cat, evs, false);
        return;
    }
    mm_rows(d, m, alt, x, M, y, ldy, cat, evs, chunk_mode_ == 2 || batch_numerics_);
}

void Engine::mm_rows(Dev& d, const Mat& m, const Mat* alt, const float* x, int M, float* y, int ldy, const char* cat, EvList* evs,
                     bool batch) {
    sycl::queue& q = *d.q;
    // Multi-session decode rows (batch) always take the W8 x FP16 GEMM below, whatever M: each
    // row's result is then independent of the batch composition (deterministic serving).
    if (M <= 4 && (!batch || !m.qs)) {
        auto e = (alt ? *alt : m).mm(q, x, M, y, ldy);
        if (evs) evs->emplace_back(cat, e);
        return;
    }
    if (M <= 16) {  // small batches (multi-session decode): FP16 activations, split-K over K
        auto e1 = k::pack_act_f16(q, x, m.K, M, m.K, d.actf);
        auto e2 = k::gemm_w8f16_sk<2, 8>(q, m.qs, m.dT, d.actf, y, ldy, m.N);
        if (evs) {
            evs->emplace_back("pf act-quant", e1);
            evs->emplace_back(cat, e2);
        }
        return;
    }
    auto e1 = k::quantize_act_q8(q, x, m.K, M, m.K, d.act);
    auto e2 = m.gemm(q, d.act, y, ldy);
    if (evs) {
        evs->emplace_back("pf act-quant", e1);
        evs->emplace_back(cat, e2);
    }
}

// Batched attention for M rows of pX (positions base_pos.., n per row in pinned pn) -> pMix.
void Engine::attn_chunk(Block& b, Dev& d, int M, int base_pos, const int32_t* pn, EvList* evs) {
    auto P = [&](const char* cat, sycl::event e) {
        if (evs) evs->emplace_back(cat, std::move(e));
    };
    sycl::queue& q = *d.q;
    mm(d, b.attn_qkvi, nullptr, d.pX, M, d.pProj, QKVI, "pf attn gemm", evs);
    k::MqaScratch& ms = *d.mqs_pf;
    if (chunk_mode_ == 2) {  // multi-session batch: row j = session rsess[j] at n = rown[j]
        k::KvView kvv = d.kv.view(d.kv_tables, b.kv_layer);
        kvv.sess = d.rsess;
        kvv.tstride = d.cap_pages;
        const int nmax = batch_nmax_;
        P("pf attn core", k::attn_store_kv(q, d.pProj, b.idx_kn_w, b.idx_kn_b, cfg_.dsa_norm_eps, kvv, k::mqa::RowN(ms.n, d.rown), d.pWi, M, QKVI));
        if (nmax > k::mqa::kTopK) {
            P("pf attn core", k::layernorm(q, d.pX, b.idx_qn_w, b.idx_qn_b, d.pXn, D, cfg_.dsa_norm_eps, M));
            mm(d, b.idx_wq_b, nullptr, d.pXn, M, d.pQi, 512, "pf attn gemm", evs);
        }
        const int Ms = nmax > k::mqa::kTopK ? std::max(1, std::min<int>(M, int(ms.scores_len / size_t(nmax)))) : M;
        for (int j0 = 0; j0 < M; j0 += Ms) {
            const int mj = std::min(Ms, M - j0);
            kvv.sess = d.rsess + j0;
            ms.nrow = d.rown + j0;
            P("pf attn core", k::sparse_mqa_decode(q, d.pProj + size_t(j0) * QKVI, d.pQi + size_t(j0) * 512, d.pWi + size_t(j0) * 4, kvv,
                                                   nmax, ms, d.pMix + size_t(j0) * 4096, {}, mj, QKVI, 512, 4096));
        }
        ms.nrow = nullptr;
        return;
    }
    const int nmax = base_pos + M;  // n of the chunk's last token
    q.memcpy(ms.n, pn, sizeof(int32_t));  // n_0 = base_pos + 1
    const k::KvView kvv = d.kv.view(d.kvs[size_t(cur_)]->table(), b.kv_layer);
    P("pf attn core", k::attn_store_kv(q, d.pProj, b.idx_kn_w, b.idx_kn_b, cfg_.dsa_norm_eps, kvv, ms.n, d.pWi, M, QKVI));
    if (nmax > k::mqa::kTopK) {  // indexer queries for the chunk (tokens with n <= 2048 ignore them)
        P("pf attn core", k::layernorm(q, d.pX, b.idx_qn_w, b.idx_qn_b, d.pXn, D, cfg_.dsa_norm_eps, M));
        mm(d, b.idx_wq_b, nullptr, d.pXn, M, d.pQi, 512, "pf attn gemm", evs);
    }
    // sub-batches so that tokens x scores fit the scratch at long context
    const int Ms = nmax > k::mqa::kTopK ? std::max(1, std::min<int>(M, int(ms.scores_len / size_t(nmax)))) : M;
    for (int j0 = 0; j0 < M; j0 += Ms) {
        const int mj = std::min(Ms, M - j0);
        if (j0 > 0) q.memcpy(ms.n, pn + j0, sizeof(int32_t));
        P("pf attn core", k::sparse_mqa_decode(q, d.pProj + size_t(j0) * QKVI, d.pQi + size_t(j0) * 512, d.pWi + size_t(j0) * 4, kvv,
                                               base_pos + j0 + mj, ms, d.pMix + size_t(j0) * 4096, {}, mj, QKVI, 512, 4096));
    }
}

// Keep two staging copies in flight (ring over the GPU's MoE layers, wrapping into the next chunk).
static void stage_issue(Engine::Dev& d, const ExpertStore& store, uint64_t slot) {
    const long n = long(d.stage_order.size());
    while (d.stage_issued - d.stage_consumed < 2) {
        const int sl = int(d.stage_issued & 1);
        const auto* b = d.stage_order[size_t(d.stage_issued % n)];
        const auto& u = b->uncached;
        d.stage_copy[sl] = d.qc->ext_oneapi_submit_barrier({d.stage_done[sl]});
        const size_t nu = std::min(u.size(), size_t(d.slab_slots));
        for (size_t i = 0; i < nu;) {  // one copy per run of consecutive expert ids
            size_t j = i + 1;
            while (j < nu && u[j] == u[j - 1] + 1) ++j;
            d.stage_copy[sl] = d.qc->memcpy(d.slab[sl] + i * slot, store.expert(b->moe_ordinal, u[i]), (j - i) * slot);
            i = j;
        }
        ++d.stage_issued;
    }
}

// SSD mode: reads the uncached experts used by rows [0, rows) into the VRAM slab and points the
// block's staging table at them. Takes as many rows as fit the slab (`taken`).
void Engine::ssd_stage(Block& b, Dev& d, const int32_t* ids, int rows, int& taken) {
    const uint64_t slot = store_->slot_bytes();
    const int K = cfg_.experts_per_tok;
    std::vector<char> seen(512, 0);
    std::vector<int> need;
    taken = 0;
    for (int r = 0; r < rows; ++r) {
        std::vector<int> add;
        for (int e = 0; e < K; ++e) {
            const int x = ids[size_t(r) * 16 + size_t(e)];
            if (!seen[size_t(x)] && b.slot_of[size_t(x)] < 0) add.push_back(x);
        }
        if (int(need.size() + add.size()) > d.slab_slots) break;
        for (int x : add) seen[size_t(x)] = 1, need.push_back(x);
        ++taken;
    }
    std::sort(need.begin(), need.end());  // disk order
    d.q->wait();                          // the slab, its table and tbl_host are free again
    if (d.dyn_pending) d.dyn_copies.wait();  // experts on their way into the VRAM cache
    const uint8_t** t = b.tbl_host + 512;
    for (int e = 0; e < 512; ++e) t[e] = b.slot_of[size_t(e)] >= 0 ? b.cache_vram + size_t(b.slot_of[size_t(e)]) * slot : nullptr;
    constexpr size_t G = 16;  // experts per read; the copies of one group overlap the next group's read
    const uint8_t* p[2][G];
    int id[2][G], cnt[2] = {0, 0};
    sycl::event done[2];
    int g = 0;
    for (size_t i = 0; i < need.size(); i += G, g ^= 1) {
        if (cnt[g]) {
            done[g].wait();
            ssd_->release(id[g], cnt[g]);
        }
        cnt[g] = int(std::min(G, need.size() - i));
        for (int j = 0; j < cnt[g]; ++j) id[g][j] = ssd_->id(b.moe_ordinal, need[i + size_t(j)]);
        ssd_->acquire(id[g], cnt[g], p[g], true);
        for (int j = 0; j < cnt[g]; ++j) {
            uint8_t* dst = d.slab[0] + (i + size_t(j)) * slot;
            t[need[i + size_t(j)]] = dst;
            done[g] = d.q->memcpy(dst, p[g][j], slot);
        }
    }
    for (int k2 = 0; k2 < 2; ++k2)
        if (cnt[k2]) {
            done[k2].wait();
            ssd_->release(id[k2], cnt[k2]);
        }
    d.q->memcpy(b.stage_table[0], t, 512 * sizeof(void*)).wait();
}

// Routed experts for M rows (router outputs in pGz/pIds/pGw) -> pU2 (latent up projection).
void Engine::moe_chunk(Block& b, Dev& d, int M, EvList* evs) {
    auto P = [&](const char* cat, sycl::event e) {
        if (evs) evs->emplace_back(cat, std::move(e));
    };
    sycl::queue& q = *d.q;
    const int E = cfg_.experts_per_tok;
    if (M <= k::kMtTok && std::getenv("NEMO_MT_DEDUP")) {
        // A/B (slower so far): each unique expert read once for all its tokens
        P("pf experts", k::expert_dedupe(q, d.pIds, d.pGw, d.pSlots, M, E, d.uSlots, d.uG, d.uN));
        P("pf experts", k::expert_up_mxfp4_mt<4>(q, d.uSlots, d.uN, M * E, d.pGz + 512, 1280, d.uG, M, d.uH));
        P("pf experts", k::expert_down_mxfp4_mt<2>(q, d.uSlots, d.uN, M * E, d.uH, d.uG, M, d.pY768, 768));
    } else {
        // Decode kernels per token for few rows (exact decode numerics), else grouped by expert (each
        // touched expert's weights read once). Multi-session decode rows always take the per-token
        // kernels (a row's result must not depend on the batch); a mixed batch's prefill rows follow
        // the prefill rule.
        auto pertoken = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                P("pf experts", k::expert_up_mxfp4_v3<16, 3>(q, d.pSlots + size_t(t) * 16, E, d.pGz + size_t(t) * 1280 + 512, d.eh));
                P("pf experts", k::expert_down_mxfp4_v2<4>(q, d.pSlots + size_t(t) * 16, E, d.eh, d.pGw + size_t(t) * 16, d.pY768 + size_t(t) * 768));
            }
        };
        auto grouped = [&](int r0, int n) {
            k::MoeScratch& ms = *d.moe;
            P("pf moe align", k::moe_align(q, d.pIds + size_t(r0) * 16, n, E, ms));
            P("pf moe align", k::quantize_act_q8(q, d.pGz + size_t(r0) * 1280 + 512, 1280, ms.Rmax, 768, ms.zq, {}, ms.rowtok));
            const bool staged = !d.stage_order.empty() && n >= kStageMinRows && &b != mtp_.get();
            const uint8_t** tbl = b.slot_table;
            int sl = 0;
            if (staged) {
                stage_issue(d, *store_, store_->slot_bytes());
                if (d.stage_order[size_t(d.stage_consumed % long(d.stage_order.size()))] != &b)
                    throw std::runtime_error("internal: staging ring out of order");
                sl = int(d.stage_consumed & 1);
                tbl = b.stage_table[sl];
                q.ext_oneapi_submit_barrier({d.stage_copy[sl]});
            }
            if (ssd_) tbl = b.stage_table[0];
            P("pf moe up", k::moe_up_mxfp4(q, tbl, ms, cfg_.act_clamp));
            P("pf moe down", k::moe_down_mxfp4(q, tbl, ms));
            if (staged) {
                d.stage_done[sl] = q.ext_oneapi_submit_barrier();
                ++d.stage_consumed;
                stage_issue(d, *store_, store_->slot_bytes());
            }
            P("pf moe align", k::moe_combine(q, ms, d.pGw + size_t(r0) * 16, n, E, d.pY768 + size_t(r0) * 768));
        };
        const int md = chunk_mode_ != 2 ? 0 : (M == mix_m_ ? exp_rows_ : M);
        pertoken(0, md);
        const int n = M - md;
        if (n > 0) {
            if (ssd_ && !b.uncached.empty()) {
                // The host has to know the picks to read them: one round trip per layer, far below the read time.
                std::vector<int32_t> ids(size_t(n) * 16);
                q.memcpy(ids.data(), d.pIds + size_t(md) * 16, ids.size() * 4).wait();
                for (int r = 0, k2 = 0; r < n; r += k2) {
                    ssd_stage(b, d, ids.data() + size_t(r) * 16, n - r, k2);
                    grouped(md + r, k2);
                }
            } else if (pf_pertoken_experts_ || n <= 8) pertoken(md, M);
            else grouped(md, n);
        }
    }
    const int mdj = (chunk_mode_ == 2 && M == mix_m_) ? exp_rows_ : (vmiss_ && &b != mtp_.get() ? M : 0);
    if (mdj > 0 && bmiss_job_[mix_buf_] && b.cpu_table && &b != mtp_.get()) {  // decode rows join the CPU worker's sums
        BatchMiss& bm = *bmiss_[mix_buf_];
        const size_t o = size_t(b.moe_ordinal), R = size_t(bm.rows);
        P("pf experts", k::rmsnorm_join(q, d.pY768, bm.y + o * R * 768, bm.done + o * 16, d.bseq[mix_buf_], d.bnmiss, miss_err_, b.routed_norm,
                                        d.pYn768, cfg_.norm_eps, mdj));
        if (M > mdj)
            P("pf experts", k::rmsnorm(q, d.pY768 + size_t(mdj) * 768, b.routed_norm, d.pYn768 + size_t(mdj) * 768, 768, cfg_.norm_eps, M - mdj));
    } else {
        P("pf experts", k::rmsnorm(q, d.pY768, b.routed_norm, d.pYn768, 768, cfg_.norm_eps, M));
    }
    mm(d, b.latent_up_q, &b.latent_up, d.pYn768, M, d.pU2, D, "pf experts", evs);
}

// MTP head for M rows at positions p0..p0+M-1 (row t: hidden H[t] = post-norm trunk (or MTP)
// hidden of position p0+t, token tok_host[t] = token at p0+t+1; attention n per row in
// mtp_pn_host_). Plain residual block. If logits: the last row's post-norm output goes to
// d.mtp_h and its greedy token to *mtp_next_host_. Uses the last GPU's prefill buffers.
float* Engine::mtp_carry(int s) const { return devs_.back()->mtpC + size_t(s) * D; }

void Engine::mtp_fill(Dev& d, int M, const float* H, const int32_t* tok_host, const int32_t* rown, const int32_t* rsess, const int32_t* pn,
                      EvList* evs) {
    auto P = [&](const char* cat, sycl::event e) {
        if (evs) evs->emplace_back(cat, std::move(e));
    };
    sycl::queue& q = *d.q;
    Block& b = *mtp_;
    const float eps = cfg_.norm_eps;
    const bool batch = chunk_mode_ == 2 || batch_numerics_;
    P("mtp", k::embed_rows(q, embed_host_, tok_host, d.pU, D, M));
    P("mtp", k::concat_norm2(q, d.pU, H, mtp_norm_e_, mtp_norm_h_, d.mCat, D, M, eps));
    mm_rows(d, *mtp_linear_, nullptr, d.mCat, M, d.pS, D, "mtp", evs, batch);
    P("mtp", k::rmsnorm(q, d.pS, b.attn_norm, d.pX, D, eps, M));
    mm_rows(d, b.attn_qkvi, nullptr, d.pX, M, d.pProj, QKVI, "mtp", evs, batch);
    k::MqaScratch& ms = *d.mqs_pf;
    if (rown) {
        k::KvView kvv = d.kv.view(d.kv_tables, b.kv_layer);
        kvv.sess = rsess;
        kvv.tstride = d.cap_pages;
        P("mtp", k::attn_store_kv(q, d.pProj, b.idx_kn_w, b.idx_kn_b, cfg_.dsa_norm_eps, kvv, k::mqa::RowN(ms.n, rown), d.pWi, M, QKVI));
    } else {
        q.memcpy(ms.n, pn, sizeof(int32_t));
        const k::KvView kvv = d.kv.view(d.kvs[size_t(cur_)]->table(), b.kv_layer);
        P("mtp", k::attn_store_kv(q, d.pProj, b.idx_kn_w, b.idx_kn_b, cfg_.dsa_norm_eps, kvv, ms.n, d.pWi, M, QKVI));
    }
}

void Engine::mtp_forward(Dev& d, int M, int p0, const float* H, const int32_t* tok_host, bool logits, EvList* evs, const int32_t* pn) {
    if (!pn) pn = mtp_pn_host_;
    auto P = [&](const char* cat, sycl::event e) {
        if (evs) evs->emplace_back(cat, std::move(e));
    };
    sycl::queue& q = *d.q;
    Block& b = *mtp_;
    const float eps = cfg_.norm_eps;
    float* X = d.pS;  // [M][D] residual
    P("mtp", k::embed_rows(q, embed_host_, tok_host, d.pU, D, M));
    P("mtp", k::concat_norm2(q, d.pU, H, mtp_norm_e_, mtp_norm_h_, d.mCat, D, M, eps));
    mm(d, *mtp_linear_, nullptr, d.mCat, M, X, D, "mtp", evs);
    // routed input from the pre-attention state
    P("mtp", k::rmsnorm(q, X, b.moe_pre_norm, d.pR, D, eps, M));
    mm(d, b.gate_down_q, &b.gate_down, d.pR, M, d.pGz, 1280, "mtp", evs);
    const bool skip = logits && b.cpu_table && mtp_dummy_ && !std::getenv("NEMO_MTP_DRAFT_ZC");
    P("mtp", k::router_topk(q, d.pGz, b.router_bias, cfg_.routed_scale, d.pIds, d.pGw, nullptr, nullptr, {}, skip ? b.cpu_table : b.slot_table,
                            d.pSlots, M, 1280, b.use_counts));
    if (skip) P("mtp", k::draft_mask(q, d.pSlots, d.pGw, M, cfg_.experts_per_tok, mtp_dummy_));
    // attention
    P("mtp", k::rmsnorm(q, X, b.attn_norm, d.pX, D, eps, M));
    attn_chunk(b, d, M, p0, pn, evs);
    mm(d, b.attn_wo, nullptr, d.pMix, M, d.pU, D, "mtp", evs);
    P("mtp", k::add_rows(q, X, d.pU, nullptr, X, size_t(M) * D));
    // shared expert on the post-attention state, routed experts on the latent of r
    P("mtp", k::rmsnorm(q, X, b.ffn_norm, d.pXn, D, eps, M));
    mm(d, b.sh_w1, nullptr, d.pXn, M, d.pT, 4096, "mtp", evs);
    P("mtp", k::clamped_relu2_inplace(q, d.pT, M * 4096, cfg_.act_clamp));
    mm(d, b.sh_w2, nullptr, d.pT, M, d.pU, D, "mtp", evs);
    moe_chunk(b, d, M, evs);
    P("mtp", k::add_rows(q, X, d.pU, d.pU2, X, size_t(M) * D));
    if (!logits) return;
    P("mtp", k::rmsnorm(q, X + size_t(M - 1) * D, mtp_norm_, d.mtp_h, D, eps));
    if (mtp_chain_pre_) P("mtp", k::copy_f32(q, X + size_t(M - 1) * D, d.mtp_hpre, D));
    P("mtp lm head", lm_head_->gemv(q, d.mtp_h, d.logits));
    P("mtp lm head", k::argmax(q, d.logits, cfg_.vocab, d.argmax_part, d.tok, mtp_next_host_));
}

// One chunk through all GPU segments (tokens in ptok_host_[buf], n in pn_host_[buf]).
void Engine::run_chunk(int M, int base, int buf, int mode) {
    chunk_mode_ = mode;
    if (mode != 2) kv_ensure(base + M);
    const int nseg = int(segments_.size());
    EvList evs;
    sycl::event prev;
    for (int si = 0; si < nseg; ++si) {
        sycl::queue& q = *devs_[segments_[size_t(si)].dev]->q;
        if (si > 0) {
            if (opt_.profile) prev.wait();
            else q.ext_oneapi_submit_barrier({prev});
        }
        prefill_segment(si, M, base, buf, opt_.profile ? &evs : nullptr);
        prev = q.ext_oneapi_submit_barrier();
    }
    prev.wait();
    chunk_mode_ = 0;
    if (opt_.profile) {
        for (auto& [cat, e] : evs) {
            const double us = double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                     e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
            auto& slot = prof_[cat];
            slot.first += us;
            slot.second += 1;
        }
        ++prof_steps_;
    }
}

int Engine::kv_pages_total() const {
    for (auto& d : devs_)
        if (d->kv_layers) return d->kv.pages();
    return 0;
}

int Engine::kv_free_pages() const {
    int f = 1 << 30;
    for (auto& d : devs_)
        if (d->kv_layers) f = std::min(f, d->kv.free_pages());
    return f;
}

int Engine::kv_session_pages(int s) const {
    for (auto& d : devs_)
        if (d->kv_layers) return d->kvs.at(size_t(s))->pages();
    return 0;
}

// Pages go back to the free list at once: later submissions on the in-order queues run after any
// in-flight work that still reads them. The GDP slot is zeroed on its GPU's queue (also in order).
void Engine::cache_update() {
    if (!dyn_cache_ || mb_M_[0] || mb_M_[1]) return;
    cache_maintain(true, true);
}

void Engine::release_session(int s) {
    if (tp_ || s < 0 || s >= opt_.sessions) throw std::runtime_error("release_session: bad session");
    for (auto& d : devs_)
        if (d->kv_layers) d->kvs[size_t(s)]->release(d->kv);
    for (auto& b : blocks_)
        if (b->gdp_state) {
            sycl::queue& q = *devs_[b->dev]->q;
            q.memset(b->gst(s), 0, gdp::kStateFloats * 4);
            q.memset(b->gcv(s), 0, gdp::kConvStateFloats * 4);
        }
    if (!sess_pos_.empty()) sess_pos_[size_t(s)] = 0;
    if (s == cur_) pos_ = 0;
}

int Engine::kv_devices() const {
    int n = 0;
    for (auto& d : devs_) n += d->kv_layers ? 1 : 0;
    return n;
}

namespace {
template <class Devs>
auto& kv_dev(Devs& devs, int dev) {
    int i = 0;
    for (auto& d : devs)
        if (d->kv_layers && i++ == dev) return *d;
    throw std::runtime_error("bad KV device index");
}
}  // namespace

std::vector<int32_t> Engine::kv_page_ids(int s, int dev) const { return kv_dev(devs_, dev).kvs.at(size_t(s))->page_ids(); }
void Engine::kv_retain(int dev, int32_t page) { kv_dev(devs_, dev).kv.retain(page); }
void Engine::kv_release(int dev, int32_t page) { kv_dev(devs_, dev).kv.release(page); }

size_t Engine::swap_bytes(int rows) const {
    size_t b = gdp_state_floats() * 4;
    const int pages = kv_pages_for(rows);
    for (auto& d : devs_)
        if (d->kv_layers) b += size_t(pages) * d->kv.page_bytes();
    return b;
}

Engine::SwapImage Engine::swap_out(int s) {
    if (tp_ || s < 0 || s >= opt_.sessions) throw std::runtime_error("swap_out: bad session");
    SwapImage im;
    im.rows = session_pos(s);
    im.bytes = swap_bytes(im.rows);
    const int pages = kv_pages_for(im.rows);
    // all buffers first: if pinned memory runs out nothing has changed (the caller recomputes)
    for (auto& d : devs_)
        if (d->kv_layers) {
            uint8_t* h = sycl::malloc_host<uint8_t>(size_t(pages) * d->kv.page_bytes() + 1, *devs_[0]->q);
            im.kv.push_back(h);
            if (!h) break;
        }
    if (!im.kv.empty() && im.kv.back()) im.gdp = alloc_pinned_floats(gdp_state_floats());
    if (im.kv.empty() || !im.kv.back() || !im.gdp) {
        for (uint8_t* h : im.kv)
            if (h) sycl::free(h, *devs_[0]->q);
        free_pinned(im.gdp);
        throw std::runtime_error("swap_out: out of pinned host memory");
    }
    size_t i = 0;
    for (auto& d : devs_) {
        if (!d->kv_layers) continue;
        const uint64_t pb = d->kv.page_bytes();
        const auto& ids = d->kvs[size_t(s)]->page_ids();
        for (int p = 0; p < pages; ++p) d->kv.to_host(ids[size_t(p)], im.kv[i] + uint64_t(p) * pb);
        ++i;
    }
    gdp_save(s, im.gdp);
    release_session(s);  // frees the pages; the GDP slot is cleared after the copies (in-order queues)
    return im;
}

void Engine::swap_in(int s, SwapImage& im) {
    if (tp_ || s < 0 || s >= opt_.sessions) throw std::runtime_error("swap_in: bad session");
    if (session_pos(s) != 0) throw std::runtime_error("swap_in: session not empty");
    const int pages = kv_pages_for(im.rows);
    size_t i = 0;
    for (auto& d : devs_) {
        if (!d->kv_layers) continue;
        KvSeq& sq = *d->kvs[size_t(s)];
        sq.ensure(d->kv, im.rows);
        const uint64_t pb = d->kv.page_bytes();
        for (int p = 0; p < pages; ++p) d->kv.from_host(sq.page_ids()[size_t(p)], im.kv[i] + uint64_t(p) * pb);
        ++i;
    }
    gdp_load(s, im.gdp);
    if (!sess_pos_.empty()) sess_pos_[size_t(s)] = im.rows;
    if (s == cur_) pos_ = im.rows;
    for (auto& d : devs_) d->q->wait();
    swap_free(im);
}

void Engine::swap_free(SwapImage& im) {
    for (auto& d : devs_) d->q->wait();
    for (uint8_t* h : im.kv) sycl::free(h, *devs_[0]->q);
    im.kv.clear();
    free_pinned(im.gdp);
    im.gdp = nullptr;
}

void Engine::kv_fork(int s, const std::vector<std::vector<int32_t>>& pages, int rows, const std::vector<int32_t>* partial) {
    if (tp_ || s < 0 || s >= opt_.sessions) throw std::runtime_error("kv_fork: bad session");
    if (int(pages.size()) != kv_devices()) throw std::runtime_error("kv_fork: page lists per KV GPU expected");
    const bool part = rows % 64 != 0;
    if (part && (!partial || int(partial->size()) != kv_devices())) throw std::runtime_error("kv_fork: partial page expected");
    int i = 0;
    for (auto& d : devs_)
        if (d->kv_layers) {
            if (int(pages[size_t(i)].size()) != rows / 64) throw std::runtime_error("kv_fork: page count");
            KvSeq& ks = *d->kvs[size_t(s)];
            ks.adopt(d->kv, pages[size_t(i)]);
            if (part) {  // copy-on-fork of the partial block: rows >= `rows` get overwritten by this session
                ks.ensure(d->kv, rows);
                d->kv.copy_page(ks.last_page(), (*partial)[size_t(i)]);
            }
            ++i;
        }
    if (!sess_pos_.empty()) sess_pos_[size_t(s)] = rows;
    if (s == cur_) pos_ = rows;
}

size_t Engine::gdp_state_floats() const {
    size_t per = 0;
    for (auto& b : blocks_)
        if (b->gdp_state) per += gdp::kStateFloats + gdp::kConvStateFloats;
    return per + (mtp_ ? size_t(D) : 0);  // + MTP carry
}

float* Engine::alloc_pinned_floats(size_t n) { return sycl::malloc_host<float>(n, *devs_[0]->q); }
void Engine::free_pinned(void* p) {
    if (p) sycl::free(p, *devs_[0]->q);
}

std::vector<sycl::event> Engine::gdp_save(int s, float* h) {
    if (s < 0 || s >= opt_.sessions) throw std::runtime_error("gdp_save: bad session");
    std::vector<sycl::event> ev;
    size_t off = 0;
    for (auto& b : blocks_)
        if (b->gdp_state) {
            sycl::queue& q = *devs_[b->dev]->q;
            q.memcpy(h + off, b->gst(s), gdp::kStateFloats * 4);
            q.memcpy(h + off + gdp::kStateFloats, b->gcv(s), gdp::kConvStateFloats * 4);
            off += gdp::kStateFloats + gdp::kConvStateFloats;
        }
    if (mtp_) devs_.back()->q->memcpy(h + off, mtp_carry(s), size_t(D) * 4);
    for (auto& d : devs_) ev.push_back(d->q->ext_oneapi_submit_barrier());
    return ev;
}

void Engine::gdp_load(int s, const float* h) {
    if (s < 0 || s >= opt_.sessions) throw std::runtime_error("gdp_load: bad session");
    size_t off = 0;
    for (auto& b : blocks_)
        if (b->gdp_state) {
            sycl::queue& q = *devs_[b->dev]->q;
            q.memcpy(b->gst(s), h + off, gdp::kStateFloats * 4);
            q.memcpy(b->gcv(s), h + off + gdp::kStateFloats, gdp::kConvStateFloats * 4);
            off += gdp::kStateFloats + gdp::kConvStateFloats;
        }
    if (mtp_) devs_.back()->q->memcpy(mtp_carry(s), h + off, size_t(D) * 4);
}

void Engine::gdp_snapshot(int s) {
    if (s < 0 || s >= opt_.sessions) throw std::runtime_error("gdp_snapshot: bad session");
    if (snap_host_.empty()) snap_host_.assign(size_t(opt_.sessions), nullptr);
    float*& h = snap_host_[size_t(s)];
    if (!h) h = devs_[0]->host<float>(gdp_state_floats());
    gdp_save(s, h);
}

void Engine::gdp_restore(int s) {
    if (snap_host_.empty() || !snap_host_.at(size_t(s))) throw std::runtime_error("gdp_restore: no snapshot");
    gdp_load(s, snap_host_[size_t(s)]);
}

void Engine::set_session_pos(int s, int n) {
    if (s < 0 || s >= opt_.sessions || n < 0) throw std::runtime_error("set_session_pos: bad argument");
    for (auto& d : devs_)
        if (d->kv_layers) d->kvs[size_t(s)]->truncate(d->kv, n);
    if (!sess_pos_.empty()) sess_pos_[size_t(s)] = n;
    if (s == cur_) pos_ = n;
}

void Engine::select_session(int s) {
    if (s < 0 || s >= opt_.sessions) throw std::runtime_error("select_session: bad session");
    if (s == cur_) return;
    if (!sess_pos_.empty()) {
        sess_pos_[size_t(cur_)] = pos_;
        pos_ = sess_pos_[size_t(s)];
    }
    cur_ = s;
}

int Engine::session_pos(int s) const { return s == cur_ ? pos_ : sess_pos_.at(size_t(s)); }

// Multi-session micro-batches (buffers mb = 0 / 1, like the prefill chunk double-buffers): mb_submit
// enqueues one decode row per listed session on every GPU segment (cross-GPU barrier between
// segments) and returns at once; mb_wait waits and returns the next token per row. With two
// micro-batches in flight on 2 GPUs, GPU0 runs one while GPU1 runs the other.
void Engine::mb_submit(int mb, const std::vector<int>& sess, const std::vector<int32_t>& toks, int pf_sess,
                       const std::vector<int32_t>* pf_toks, const std::vector<RowSampling>* samp) {
    std::vector<PrefillPart> pf;
    if (pf_toks && !pf_toks->empty()) pf.push_back({pf_sess, pf_toks});
    mb_submit(mb, sess, toks, pf, samp);
}

void Engine::mb_submit(int mb, const std::vector<int>& sess, const std::vector<int32_t>& toks, const std::vector<PrefillPart>& pf,
                       const std::vector<RowSampling>* samp) {
    if (tp_) throw std::runtime_error("multi-session decode is not supported with --tp");
    const int Md = int(sess.size());
    int Mp = 0;
    for (const auto& p : pf) {
        if (!p.toks || p.toks->empty() || p.sess < 0 || p.sess >= opt_.sessions) throw std::runtime_error("mb_submit: bad prefill part");
        Mp += int(p.toks->size());
    }
    const int M = Md + Mp, npf = int(pf.size());
    if (mb < 0 || mb > 1 || M == 0 || Md != int(toks.size()) || M > opt_.prefill_chunk || opt_.sessions < 2 ||
        (spec_req_ ? 1 : Md) + npf > std::min(opt_.sessions, opt_.prefill_chunk))
        throw std::runtime_error("mb_submit: bad batch");
    if (Mp > 0 && img_emb_) throw std::runtime_error("mb_submit: image rows need Engine::prefill");
    mb_samp_[mb] = false;
    if (samp) {
        const int rows = Md + npf;
        if (int(samp->size()) != rows) throw std::runtime_error("mb_submit: sampling rows mismatch");
        for (int j = 0; j < rows; ++j) {
            samp_host_[mb][j] = (*samp)[size_t(j)].temperature;
            samp_host_[mb][samp_rows_ + j] = (*samp)[size_t(j)].pfloor;
            mb_samp_[mb] = mb_samp_[mb] || (*samp)[size_t(j)].temperature > 0.f;
        }
    }
    if (mb_M_[mb]) throw std::runtime_error("mb_submit: micro-batch still in flight");
    sess_pos_[size_t(cur_)] = pos_;
    int nmax = 0;
    mix_spec_ = spec_req_;
    spec_req_ = false;
    if (!mix_spec_) mbspec_[mb].on = false;
    for (int j = 0; j < Md; ++j) {
        const int s = sess[size_t(j)];
        for (const auto& p : pf)
            if (p.sess == s) throw std::runtime_error("mb_submit: session both decoding and prefilling");
        const int n = sess_pos_.at(size_t(s)) + 1 + (mix_spec_ ? j : 0);
        if (n > opt_.ctx) throw std::runtime_error("context full");
        ptok_host_[mb][j] = toks[size_t(j)];
        rown_host_[mb][j] = n;
        rsess_host_[mb][j] = s;
        nmax = std::max(nmax, n);
        for (auto& d : devs_)
            if (d->kv_layers) d->kvs[size_t(s)]->ensure(d->kv, n);
    }
    int r0 = Md;
    for (size_t i = 0; i < pf.size(); ++i) {  // prefill rows: positions base.., causal (row j sees base + j + 1 rows)
        const int s = pf[i].sess, n = int(pf[i].toks->size());
        for (size_t i2 = 0; i2 < i; ++i2)
            if (pf[i2].sess == s) throw std::runtime_error("mb_submit: two prefill parts of one session");
        const int base = sess_pos_.at(size_t(s)) + mb_pf_pending(s, mb);
        if (base + n > opt_.ctx) throw std::runtime_error("context full");
        for (int j = 0; j < n; ++j) {
            ptok_host_[mb][r0 + j] = (*pf[i].toks)[size_t(j)];
            rown_host_[mb][r0 + j] = base + j + 1;
            rsess_host_[mb][r0 + j] = s;
        }
        r0 += n;
        nmax = std::max(nmax, base + n);
        for (auto& d : devs_)
            if (d->kv_layers) d->kvs[size_t(s)]->ensure(d->kv, base + n);
    }
    // Rows [0, exp_rows_) take the per-token expert kernels (+ CPU misses): the decode rows, and a
    // short prefill chunk too when misses go to the CPU (grouped kernels would stream them over PCIe).
    exp_rows_ = (bmiss_[mb] && Mp <= kCpuPfRows) ? M : Md;
    bmiss_job_[mb] = bmiss_[mb] && exp_rows_ > 0;
    if (bmiss_job_[mb]) {  // the worker starts polling the layers' ready flags
        BatchMiss& bm = *bmiss_[mb];
        std::lock_guard<std::mutex> lk(bm.mu);
        bm.job = ++bm.seq_host[0];
        bm.job_rows = exp_rows_;
        bm.cv.notify_all();
    }
    mix_md_ = Md;
    mix_m_ = M;
    if (!bmiss_[mb]) exp_rows_ = Md;
    mix_pf_.clear();
    for (const auto& p : pf) mix_pf_.push_back({p.sess, int(p.toks->size()), p.saves});
    batch_nmax_ = nmax;
    chunk_mode_ = 2;
    const int npieces = pieces_req_;
    pieces_req_ = 0;
    if (npieces > 1 && Md == 0 && !mix_spec_ && !bmiss_job_[mb] && !opt_.profile) {
        MbPieces& pc = mbpc_[mb];  // ~equal MoE-layer counts per piece, never across a segment boundary
        pc.ranges.clear();
        pc.next = 0;
        int total = 0;
        for (auto& b : blocks_) total += b.get() != mtp_.get() && b->moe_ordinal >= 0;
        const int per = std::max(1, (total + npieces - 1) / npieces);
        for (int si = 0; si < int(segments_.size()); ++si) {
            const Segment& sg = segments_[size_t(si)];
            int b0 = sg.b0, cnt = 0;
            for (int bi = sg.b0; bi < sg.b1; ++bi) {
                cnt += blocks_[size_t(bi)]->moe_ordinal >= 0;
                if (cnt == per && bi + 1 < sg.b1) {
                    pc.ranges.push_back({si, b0, bi + 1});
                    b0 = bi + 1;
                    cnt = 0;
                }
            }
            pc.ranges.push_back({si, b0, sg.b1});
        }
        pc.md = Md;
        pc.m = M;
        pc.er = exp_rows_;
        pc.nmax = batch_nmax_;
        pc.pf = mix_pf_;
        pc.prev = {};
        chunk_mode_ = 0;
        mb_M_[mb] = M;
        mb_sess_[mb] = sess;
        mb_pf_[mb].clear();
        for (const auto& p : mix_pf_) mb_pf_[mb].push_back({p.sess, p.rows});
        mb_enqueue_pieces(mb, 1);
        return;
    }
    mbpc_[mb].ranges.clear();
    mbpc_[mb].next = 0;
    EvList evs;
    sycl::event prev;
    for (int si = 0; si < int(segments_.size()); ++si) {
        sycl::queue& q = *devs_[segments_[size_t(si)].dev]->q;
        if (si > 0) {
            if (opt_.profile) prev.wait();  // cross-device barrier on profiling queues faults
            else q.ext_oneapi_submit_barrier({prev});
        }
        prefill_segment(si, M, 0, mb, opt_.profile ? &evs : nullptr);
        prev = q.ext_oneapi_submit_barrier();
    }
    chunk_mode_ = 0;
    mix_spec_ = false;
    mb_done_[mb] = prev;
    mb_M_[mb] = M;
    mb_sess_[mb] = sess;
    mb_pf_[mb].clear();
    for (const auto& p : mix_pf_) mb_pf_[mb].push_back({p.sess, p.rows});
    if (opt_.profile) {
        prev.wait();
        for (auto& [cat, e] : evs) {
            const double us = double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                     e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
            auto& slot = prof_[cat];
            slot.first += us;
            slot.second += 1;
        }
        ++prof_steps_;
    }
}

int Engine::moe_layers_on(int dev) const {
    int n = 0;
    for (auto& b : blocks_)
        if (b->dev == dev && b->moe_ordinal >= 0 && b.get() != mtp_.get()) ++n;
    return n;
}

// enqueue pieces [next, upto) of a piecewise micro-batch with its own per-submit state
void Engine::mb_enqueue_pieces(int mb, int upto) {
    MbPieces& pc = mbpc_[mb];
    upto = std::min(upto, int(pc.ranges.size()));
    if (pc.next >= upto) return;
    const int smd = mix_md_, sm = mix_m_, ser = exp_rows_, snm = batch_nmax_, scm = chunk_mode_;
    const bool ssp = mix_spec_;
    std::vector<MixPart> spf;
    spf.swap(mix_pf_);
    mix_md_ = pc.md;
    mix_m_ = pc.m;
    exp_rows_ = pc.er;
    batch_nmax_ = pc.nmax;
    mix_pf_ = pc.pf;
    mix_spec_ = false;
    chunk_mode_ = 2;
    for (; pc.next < upto; ++pc.next) {
        const auto [si, b0, b1] = pc.ranges[size_t(pc.next)];
        sycl::queue& q = *devs_[segments_[size_t(si)].dev]->q;
        if (pc.next > 0 && pc.ranges[size_t(pc.next - 1)][0] != si) q.ext_oneapi_submit_barrier({pc.prev});
        pf_b0_ = b0;
        pf_b1_ = b1;
        prefill_segment(si, pc.m, 0, mb, nullptr);
        pf_b0_ = pf_b1_ = -1;
        pc.prev = q.ext_oneapi_submit_barrier();
    }
    if (pc.next == int(pc.ranges.size())) mb_done_[mb] = pc.prev;
    mix_md_ = smd;
    mix_m_ = sm;
    exp_rows_ = ser;
    batch_nmax_ = snm;
    mix_pf_.swap(spf);
    mix_spec_ = ssp;
    chunk_mode_ = scm;
}

void Engine::mb_continue(int mb) {
    if (!mb_M_[mb]) throw std::runtime_error("mb_continue: nothing in flight");
    mb_enqueue_pieces(mb, mbpc_[mb].next + 1);
}

std::vector<int32_t> Engine::mb_wait(int mb) {
    const int M = mb_M_[mb];
    if (!M) throw std::runtime_error("mb_wait: nothing in flight");
    mb_enqueue_pieces(mb, int(mbpc_[mb].ranges.size()));  // (piecewise: the rest at once)
    mb_done_[mb].wait();
    if (bmiss_job_[mb]) {
        BatchMiss& bm = *bmiss_[mb];
        std::unique_lock<std::mutex> lk(bm.mu);
        bm.cv.wait(lk, [&] { return bm.fin == bm.job; });
        bmiss_job_[mb] = false;
        if (*miss_err_) {
            *miss_err_ = 0;
            if (++miss_timeouts_ <= 3) std::fprintf(stderr, "[engine] WARNING: GPU timed out waiting for batched CPU experts\n");
        }
    }
    const int rows = int(mb_sess_[mb].size()) + int(mb_pf_[mb].size());
    std::vector<int32_t> out(bnext_host_ + size_t(mb) * opt_.prefill_chunk, bnext_host_ + size_t(mb) * opt_.prefill_chunk + rows);
    for (int s : mb_sess_[mb]) ++sess_pos_[size_t(s)];
    for (const auto& [s, n] : mb_pf_[mb]) sess_pos_[size_t(s)] += n;
    mb_pf_[mb].clear();
    pos_ = sess_pos_[size_t(cur_)];
    mb_M_[mb] = 0;
    return out;
}

int Engine::mb_candidates(int mb, int row, const int32_t*& idx, const float*& val) const {
    if (!mb_samp_[mb] || row < 0 || row >= samp_rows_) return 0;
    idx = cand_idx_[mb] + size_t(row) * kSampleCap;
    val = cand_val_[mb] + size_t(row) * kSampleCap;
    return cand_n_[mb][row];
}

// Prefill rows of `s` submitted with the other micro-batch and not yet waited for (their
// positions come before a new chunk of the same session).
int Engine::mb_pf_pending(int s, int mb) const {
    const int o = mb ^ 1;
    if (!mb_M_[o]) return 0;
    for (const auto& [ps, n] : mb_pf_[o])
        if (ps == s) return n;
    return 0;
}

std::vector<int32_t> Engine::decode_batch(const std::vector<int>& sess, const std::vector<int32_t>& toks) {
    mb_submit(0, sess, toks);
    return mb_wait(0);
}

void Engine::batch_logits(int row, std::vector<float>& out) const {
    Dev& dl = *devs_.back();
    out.resize(size_t(cfg_.vocab));
    dl.q->memcpy(out.data(), dl.bLog + size_t(row) * cfg_.vocab, size_t(cfg_.vocab) * 4).wait();
}

void Engine::clear_profile() {
    prof_.clear();
    prof_steps_ = 0;
    pf_prof_.clear();
    pf_prof_tokens_ = 0;
}

int Engine::spec_depth(const double* sp, long rounds, const double* cost) {
    int Dd = opt_.mtp;
    if (!std::getenv("NEMO_MTP_FIXED")) {
        double best = 0, e = 1, pr = 1;
        for (int dd = 1; dd <= opt_.mtp; ++dd) {
            pr *= sp[dd - 1];
            e += pr;
            // multi-session rounds use a fixed cost model (measured 2x B70: verify ~10.5 ms + ~1.8 ms
            // per depth step), so the depth sequence and a seeded sampling stream don't depend on timing
            const double c = cost && cost[dd - 1] > 0 ? cost[dd - 1] : (cost ? 12.0 + 3.5 * dd : 10.5 + 1.8 * dd);
            if (e / c > best) {
                best = e / c;
                Dd = dd;
            }
        }
        if (rounds % 8 == 7 && Dd < opt_.mtp) ++Dd;  // explore one deeper now and then (keeps p and cost fresh)
    }
    return Dd;
}

static double now_ms_engine() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

Engine::SpecProposal Engine::spec_propose(int s, int32_t tn, const RowSampling* samp) {
    if (!mtp_) throw std::runtime_error("spec_propose: MTP disabled");
    if (opt_.sessions < 2) throw std::runtime_error("spec_propose: multi-session engines only (use spec_round)");
    if (mb_M_[0] || mb_M_[1]) throw std::runtime_error("spec_propose: micro-batch in flight");
    select_session(s);
    if (sess_spec_.size() != size_t(opt_.sessions)) sess_spec_.assign(size_t(opt_.sessions), SessSpec{});
    const int Dd = spec_depth(sess_spec_[size_t(s)].p, sess_spec_[size_t(s)].rounds, spec_cost_);
    const int n = pos_;
    if (n < 1) throw std::runtime_error("spec_propose: empty session");
    if (n + Dd + 1 > opt_.ctx) throw std::runtime_error("context full");
    kv_ensure(n + Dd + 1);
    Dev& dl = *devs_.back();
    sycl::queue& q = *dl.q;
    spec_t0_ = now_ms_engine();
    // 1) MTP at position n-1: (carry = h_{n-1}, tn) -> first draft
    q.memcpy(dl.mtpH, mtp_carry(s), size_t(D) * 4);
    mtp_tok_host_[0] = tn;
    mtp_pn_host_[0] = n;
    mtp_forward(dl, 1, n - 1, dl.mtpH, mtp_tok_host_, true, nullptr);
    q.wait();
    SpecProposal r;
    r.drafts.push_back(*mtp_next_host_);
    for (int j = 1; j < Dd; ++j) {  // 2) chained depth steps on the MTP's own hidden
        const int p = n - 1 + j;
        mtp_tok_host_[0] = r.drafts.back();
        mtp_pn_host_[0] = p + 1;
        mtp_forward(dl, 1, p, mtp_chain_pre_ ? dl.mtp_hpre : dl.mtp_h, mtp_tok_host_, true, nullptr);
        q.wait();
        r.drafts.push_back(*mtp_next_host_);
    }
    spec_t1_ = now_ms_engine();
    // 3) verify [tn, drafts] at n..n+Dd with batch-row numerics
    const int M = Dd + 1;
    ptok_host_[0][0] = tn;
    for (int j = 0; j < Dd; ++j) ptok_host_[0][j + 1] = r.drafts[size_t(j)];
    for (int t = 0; t < M; ++t) pn_host_[0][t] = n + t + 1;
    rsess_host_[0][0] = s;
    batch_numerics_ = true;
    vmiss_ = bmiss_[0] != nullptr && !std::getenv("NEMO_NO_CPU_MISS_VERIFY");
    if (vmiss_) {  // uncached experts of the verify rows go to the batch CPU worker (as decode rows do)
        exp_rows_ = M;
        bmiss_job_[0] = true;
        BatchMiss& bm = *bmiss_[0];
        std::lock_guard<std::mutex> lk(bm.mu);
        bm.job = ++bm.seq_host[0];
        bm.job_rows = M;
        bm.cv.notify_all();
    }
    run_chunk(M, n, 0, 1);
    batch_numerics_ = false;
    if (vmiss_) {
        vmiss_ = false;
        for (auto& dp : devs_) dp->q->wait();
        BatchMiss& bm = *bmiss_[0];
        std::unique_lock<std::mutex> lk(bm.mu);
        bm.cv.wait(lk, [&] { return bm.fin == bm.job; });
        bmiss_job_[0] = false;
        if (*miss_err_) {
            *miss_err_ = 0;
            if (++miss_timeouts_ <= 3) std::fprintf(stderr, "[engine] WARNING: GPU timed out waiting for batched CPU experts (verify)\n");
        }
    }
    spec_samp_ = samp && samp->temperature > 0.f;
    if (spec_samp_) {
        for (int t = 0; t < M; ++t) {
            samp_host_[0][t] = samp->temperature;
            samp_host_[0][samp_rows_ + t] = samp->pfloor;
        }
        q.memcpy(dl.sampT, samp_host_[0], size_t(M) * 4);
        q.memcpy(dl.sampF, samp_host_[0] + samp_rows_, size_t(M) * 4);
        k::logit_candidates(q, dl.vLog, cfg_.vocab, M, dl.sampT, dl.sampF, cand_idx_[0], cand_val_[0], cand_n_[0], kSampleCap);
    }
    for (auto& dp : devs_) dp->q->wait();
    r.vfy.assign(vfy_host_, vfy_host_ + M);
    spec_n_ = n;
    spec_D_ = Dd;
    spec_drafts_ = r.drafts;
    return r;
}

std::vector<int32_t> Engine::spec_draft(int s, int32_t tn) {
    if (!mtp_ || opt_.sessions < 2) throw std::runtime_error("spec_draft: multi-session MTP engines only");
    if (sess_spec_.size() != size_t(opt_.sessions)) sess_spec_.assign(size_t(opt_.sessions), SessSpec{});
    const int Dd = spec_depth(sess_spec_[size_t(s)].p, sess_spec_[size_t(s)].rounds, spec_cost_);
    const int n = session_pos(s);
    if (n < 1 || n + Dd + 1 > opt_.ctx) throw std::runtime_error("spec_draft: bad position");
    for (auto& d : devs_)
        if (d->kv_layers) d->kvs[size_t(s)]->ensure(d->kv, n + Dd + 1);
    Dev& dl = *devs_.back();
    sycl::queue& q = *dl.q;
    const int saved = cur_;  // the MTP attention reads the selected session's KV (pos_ bookkeeping untouched)
    cur_ = s;
    q.memcpy(dl.mtpH, mtp_carry(s), size_t(D) * 4);
    mtp_tok_host_[0] = tn;
    mtp_pn_host_[0] = n;
    mtp_forward(dl, 1, n - 1, dl.mtpH, mtp_tok_host_, true, nullptr);
    q.wait();
    std::vector<int32_t> drafts{*mtp_next_host_};
    for (int j = 1; j < Dd; ++j) {
        const int p = n - 1 + j;
        mtp_tok_host_[0] = drafts.back();
        mtp_pn_host_[0] = p + 1;
        mtp_forward(dl, 1, p, mtp_chain_pre_ ? dl.mtp_hpre : dl.mtp_h, mtp_tok_host_, true, nullptr);
        q.wait();
        drafts.push_back(*mtp_next_host_);
    }
    cur_ = saved;
    return drafts;
}

void Engine::mb_submit_spec(int mb, int s, int32_t tn, const std::vector<int32_t>& drafts, const RowSampling* samp) {
    const int Dd = int(drafts.size());
    if (Dd < 1 || Dd > opt_.mtp) throw std::runtime_error("mb_submit_spec: bad draft count");
    MbSpec& m = mbspec_[mb];
    m.s = s;
    m.n = session_pos(s);
    m.D = Dd;
    m.drafts = drafts;
    std::vector<int> sess(size_t(Dd + 1), s);
    std::vector<int32_t> toks{tn};
    toks.insert(toks.end(), drafts.begin(), drafts.end());
    std::vector<RowSampling> rs;
    if (samp) rs.assign(size_t(Dd + 1), *samp);
    spec_req_ = true;
    mb_submit(mb, sess, toks, {}, samp ? &rs : nullptr);
    m.on = true;
}

void Engine::spec_commit_mb(int mb, int acc) {
    MbSpec& m = mbspec_[mb];
    if (!m.on || acc < 0 || acc > m.D) throw std::runtime_error("spec_commit_mb: no verify micro-batch");
    m.on = false;
    const int s = m.s, n = m.n, Dd = m.D;
    Dev& dl = *devs_.back();
    sycl::queue& q = *dl.q;
    constexpr double kEma = 0.1;
    SessSpec& ss = sess_spec_[size_t(s)];
    for (int j = 0; j < std::min(acc + 1, Dd); ++j) ss.p[j] += kEma * ((j < acc ? 1.0 : 0.0) - ss.p[j]);
    ++ss.rounds;
    if (acc < Dd)
        for (auto& bp : blocks_) {
            if (!bp->snap_state) continue;
            sycl::queue& bq = *devs_[bp->dev]->q;
            const size_t si = size_t(mb) * opt_.mtp + acc;
            bq.memcpy(bp->gst(s), bp->snap_state + si * gdp::kStateFloats, gdp::kStateFloats * 4);
            bq.memcpy(bp->gcv(s), bp->snap_conv + si * gdp::kConvStateFloats, gdp::kConvStateFloats * 4);
        }
    if (acc > 0) {  // MTP KV of n..n+acc-1 (session s, per-row tables)
        int32_t* h = cfill_host_[mb];
        for (int j = 0; j < acc; ++j) {
            h[j] = m.drafts[size_t(j)];      // tokens
            h[16 + j] = n + j + 1;           // n per row
            h[32 + j] = s;                   // session per row
        }
        q.memcpy(dl.mrown, h + 16, size_t(acc) * 4);
        q.memcpy(dl.mrsess, h + 32, size_t(acc) * 4);
        mtp_fill(dl, acc, dl.specH[mb], h, dl.mrown, dl.mrsess, nullptr, nullptr);
    }
    q.memcpy(mtp_carry(s), dl.specH[mb] + size_t(acc) * D, size_t(D) * 4);
    const int np = n + acc + 1;
    if (s == cur_) pos_ = np;
    else sess_pos_[size_t(s)] = np;
    spec_.rounds++;
    spec_.drafted += Dd;
    spec_.accepted += acc;
    spec_.emitted += acc + 1;
    spec_.depth_hist[Dd - 1]++;
}

void Engine::spec_reset(int s) {
    if (sess_spec_.size() != size_t(opt_.sessions)) sess_spec_.assign(size_t(opt_.sessions), SessSpec{});
    sess_spec_.at(size_t(s)) = SessSpec{};
}

int Engine::spec_candidates(int row, const int32_t*& idx, const float*& val) const {
    if (!spec_samp_ || row < 0 || row > spec_D_) return 0;
    idx = cand_idx_[0] + size_t(row) * kSampleCap;
    val = cand_val_[0] + size_t(row) * kSampleCap;
    return cand_n_[0][row];
}

void Engine::spec_commit(int acc) {
    const int Dd = spec_D_, n = spec_n_;
    if (Dd <= 0 || acc < 0 || acc > Dd) throw std::runtime_error("spec_commit: no open round");
    Dev& dl = *devs_.back();
    sycl::queue& q = *dl.q;
    constexpr double kEma = 0.1;
    SessSpec& ss = sess_spec_[size_t(cur_)];
    for (int j = 0; j < std::min(acc + 1, Dd); ++j) ss.p[j] += kEma * ((j < acc ? 1.0 : 0.0) - ss.p[j]);
    ++ss.rounds;
    if (acc < Dd)  // GDP state after token acc
        for (auto& bp : blocks_) {
            if (!bp->snap_state) continue;
            sycl::queue& bq = *devs_[bp->dev]->q;
            bq.memcpy(bp->gst(cur_), bp->snap_state + size_t(acc) * gdp::kStateFloats, gdp::kStateFloats * 4);
            bq.memcpy(bp->gcv(cur_), bp->snap_conv + size_t(acc) * gdp::kConvStateFloats, gdp::kConvStateFloats * 4);
        }
    // MTP KV of positions n..n+acc-1: (h_{n+j}, draft j); carry = h_{n+acc}
    if (acc > 0) {
        for (int j = 0; j < acc; ++j) {
            mtp_tok_host_[j] = spec_drafts_[size_t(j)];
            mtp_pn_host_[j] = n + j + 1;
        }
        batch_numerics_ = true;
        mtp_fill(dl, acc, dl.pHm, mtp_tok_host_, nullptr, nullptr, mtp_pn_host_, nullptr);
        batch_numerics_ = false;
    }
    q.memcpy(mtp_carry(cur_), dl.pHm + size_t(acc) * D, size_t(D) * 4);
    for (auto& dp : devs_) dp->q->wait();
    pos_ = n + acc + 1;
    spec_D_ = 0;
    const double t2 = now_ms_engine();
    spec_.rounds++;
    spec_.drafted += Dd;
    spec_.accepted += acc;
    spec_.emitted += acc + 1;
    spec_.ms_draft += spec_t1_ - spec_t0_;
    spec_.ms_verify += t2 - spec_t1_;
    double& cd = spec_cost_[Dd - 1];  // (tokens never depend on the depth: verify decides)
    cd = cd > 0 ? cd + 0.2 * (t2 - spec_t0_ - cd) : t2 - spec_t0_;
    spec_.depth_hist[Dd - 1]++;
}

std::vector<int32_t> Engine::spec_round(int32_t tn) {
    cache_maintain();
    if (!mtp_) throw std::runtime_error("spec_round: MTP disabled");
    // Adaptive depth: maximize expected tokens per ms, E(D) = 1 + sum_j prod_{i<=j} p_i over the
    // running conditional acceptance p_i and the running round cost per depth.
    const int Dd = spec_depth(spec_p_, spec_.rounds, spec_cost_);
    const int n = pos_;
    if (n + Dd + 1 > opt_.ctx) throw std::runtime_error("context full");
    kv_ensure(n + Dd + 1);
    Dev& dl = *devs_.back();
    sycl::queue& q = *dl.q;
    const auto t0 = std::chrono::steady_clock::now();
    // 1) MTP over the pending positions (their tokens are now all known) -> first draft
    for (int t = 0; t < pend_m_ - 1; ++t) mtp_tok_host_[t] = pend_tok_[size_t(t)];
    mtp_tok_host_[pend_m_ - 1] = tn;
    for (int t = 0; t < pend_m_; ++t) mtp_pn_host_[t] = pend_p0_ + t + 1;
    mtp_forward(dl, pend_m_, pend_p0_, dl.mtpH, mtp_tok_host_, true, nullptr);
    q.wait();
    std::vector<int32_t> drafts{*mtp_next_host_};
    // 2) chained depth steps on the MTP's own hidden
    for (int j = 1; j < Dd; ++j) {
        const int p = pend_p0_ + pend_m_ - 1 + j;
        mtp_tok_host_[0] = drafts.back();
        mtp_pn_host_[0] = p + 1;
        mtp_forward(dl, 1, p, mtp_chain_pre_ ? dl.mtp_hpre : dl.mtp_h, mtp_tok_host_, true, nullptr);
        q.wait();
        drafts.push_back(*mtp_next_host_);
    }
    const auto t1 = std::chrono::steady_clock::now();
    // 3) verify [tn, drafts] at n..n+Dd in one batched trunk pass
    const int M = Dd + 1;
    ptok_host_[0][0] = tn;
    for (int j = 0; j < Dd; ++j) ptok_host_[0][j + 1] = drafts[size_t(j)];
    for (int t = 0; t < M; ++t) pn_host_[0][t] = n + t + 1;
    run_chunk(M, n, 0, 1);
    if (std::getenv("NEMO_MTP_OVERLAP")) {  // debug: expert overlap among the verified tokens (last MoE layer)
        std::vector<int32_t> ids(size_t(M) * 16);
        q.memcpy(ids.data(), dl.pIds, ids.size() * 4).wait();
        std::vector<int> seen;
        for (int t = 0; t < M; ++t)
            for (int e = 0; e < cfg_.experts_per_tok; ++e) seen.push_back(ids[size_t(t) * 16 + e]);
        const size_t tot = seen.size();
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        std::fprintf(stderr, "[overlap] %zu unique of %zu\n", seen.size(), tot);
    }
    int acc = 0;
    while (acc < Dd && drafts[size_t(acc)] == vfy_host_[acc]) ++acc;
    constexpr double kEma = 0.1;
    for (int j = 0; j < std::min(acc + 1, Dd); ++j)  // draft j was tested iff all earlier ones were accepted
        spec_p_[j] += kEma * ((j < acc ? 1.0 : 0.0) - spec_p_[j]);
    std::vector<int32_t> out(drafts.begin(), drafts.begin() + acc);
    out.push_back(vfy_host_[acc]);
    // 4) roll the GDP state back to the last accepted token (state after token acc)
    if (acc < Dd) {
        for (auto& bp : blocks_) {
            if (!bp->snap_state) continue;
            sycl::queue& bq = *devs_[bp->dev]->q;
            bq.memcpy(bp->gst(cur_), bp->snap_state + size_t(acc) * gdp::kStateFloats, gdp::kStateFloats * 4);
            bq.memcpy(bp->gcv(cur_), bp->snap_conv + size_t(acc) * gdp::kConvStateFloats, gdp::kConvStateFloats * 4);
        }
    }
    // 5) pending MTP rows: positions n..n+acc, hidden = verified trunk rows, tokens = out
    q.memcpy(dl.mtpH, dl.pHm, size_t(acc + 1) * D * sizeof(float));
    for (auto& dp : devs_) dp->q->wait();
    pend_p0_ = n;
    pend_m_ = acc + 1;
    pend_tok_.assign(out.begin(), out.end() - 1);
    pos_ = n + acc + 1;
    const auto t2 = std::chrono::steady_clock::now();
    spec_.rounds++;
    spec_.drafted += Dd;
    spec_.accepted += acc;
    spec_.emitted += acc + 1;
    spec_.ms_draft += std::chrono::duration<double, std::milli>(t1 - t0).count();
    spec_.ms_verify += std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double cost = std::chrono::duration<double, std::milli>(t2 - t0).count();
    double& cd = spec_cost_[Dd - 1];
    cd = cd > 0 ? cd + 0.2 * (cost - cd) : cost;
    spec_.depth_hist[Dd - 1]++;
    return out;
}

int32_t Engine::prefill(const std::vector<int32_t>& toks, std::vector<float>* logits_out) {
    if (tp_) {
        const int32_t r = tp_->prefill(toks, logits_out);
        pos_ = tp_->pos();
        return r;
    }
    if (toks.empty()) throw std::runtime_error("prefill: no tokens");
    if (!prefill_enabled()) {
        if (img_emb_) throw std::runtime_error("image input needs batched prefill (W8, --prefill-chunk > 0)");
        int32_t next = 0;
        for (size_t i = 0; i < toks.size(); ++i) next = step(toks[i], i + 1 == toks.size() ? logits_out : nullptr);
        return next;
    }
    // Chunks pipeline across the GPU segments: GPU0 works on chunk c+1 while GPU1 finishes
    // chunk c (cross-GPU barriers; host waits only before reusing a double buffer). With
    // profiling, cross-GPU event waits fault the device, so segments are serialized there.
    const int P = opt_.prefill_chunk;
    const int nseg = int(segments_.size());
    std::vector<sycl::event> chunk_done;  // last segment's completion per chunk
    std::vector<std::pair<const char*, sycl::event>> evs;
    int base = pos_;
    int c = 0;
    for (size_t off = 0; off < toks.size(); off += size_t(P), ++c) {
        const int M = int(std::min<size_t>(size_t(P), toks.size() - off));
        if (base + M > opt_.ctx) throw std::runtime_error("context full");
        kv_ensure(base + M);  // table entries land on each GPU's queue before the chunk's kernels
        const int buf = c & 1;
        if (c >= 2) chunk_done[size_t(c - 2)].wait();  // buffers `buf` free again
        for (int t = 0; t < M; ++t) {
            ptok_host_[buf][t] = toks[off + size_t(t)];
            if (img_emb_) {
                const bool is_img = toks[off + size_t(t)] == cfg_.image_token_id;
                if (is_img && img_next_ >= img_rows_) throw std::runtime_error("prefill: more image tokens than encoded image rows");
                img_row_host_[buf][t] = is_img ? img_next_++ : -1;
            }
            pn_host_[buf][t] = base + t + 1;
        }
        sycl::event prev;
        for (int si = 0; si < nseg; ++si) {
            sycl::queue& q = *devs_[segments_[size_t(si)].dev]->q;
            if (si > 0) {
                if (opt_.profile) prev.wait();
                else q.ext_oneapi_submit_barrier({prev});
            }
            prefill_segment(si, M, base, buf, opt_.profile ? &evs : nullptr);
            prev = q.ext_oneapi_submit_barrier();
        }
        if (opt_.profile) prev.wait();
        chunk_done.push_back(prev);
        base += M;
        pf_prof_tokens_ += opt_.profile ? M : 0;
    }
    for (auto& d : devs_) d->q->wait();
    pos_ = base;
    if (img_emb_) {  // image rows consumed
        sycl::free(img_emb_, *devs_[0]->q);
        img_emb_ = nullptr;
        img_rows_ = img_next_ = 0;
    }
    cache_maintain(false, true);  // adapt the dynamic expert cache to the prompt before decoding
    if (mtp_) {  // pending MTP row: position pos_-1 (hidden = carry), token = the next generated one
        Dev& dl = *devs_.back();
        dl.q->memcpy(dl.mtpH, mtp_carry(cur_), D * sizeof(float)).wait();
        pend_p0_ = pos_ - 1;
        pend_m_ = 1;
        pend_tok_.clear();
    }
    if (opt_.profile) {
        for (auto& [cat, e] : evs) {
            const double us = double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                     e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
            auto& slot = pf_prof_[cat];
            slot.first += us;
            slot.second += 1;
        }
    }
    if (logits_out) {
        Dev& dl = *devs_.back();
        logits_out->resize(size_t(cfg_.vocab));
        dl.q->memcpy(logits_out->data(), dl.logits, size_t(cfg_.vocab) * 4).wait();
    }
    return *next_host_;
}

void Engine::print_profile() const {
    if (tp_) {
        tp_->print_profile();
        return;
    }
    if (pf_prof_tokens_ > 0) {
        double total = 0;
        for (auto& [cat, v] : pf_prof_) total += v.first;
        std::fprintf(stderr, "[profile] prefill device time per token over %d tokens (sum over GPUs):\n", pf_prof_tokens_);
        std::vector<std::pair<std::string, std::pair<double, size_t>>> rows(pf_prof_.begin(), pf_prof_.end());
        std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.second.first > b.second.first; });
        for (auto& [cat, v] : rows)
            std::fprintf(stderr, "  %-16s %8.1f us  (%5.1f%%, %6.1f kernels/token)\n", cat.c_str(), v.first / pf_prof_tokens_,
                         100 * v.first / total, double(v.second) / pf_prof_tokens_);
        std::fprintf(stderr, "  %-16s %8.1f us\n", "TOTAL", total / pf_prof_tokens_);
    }
    if (prof_steps_ == 0) return;
    double total = 0;
    size_t kernels = 0;
    for (auto& [cat, v] : prof_) {
        total += v.first;
        kernels += v.second;
    }
    std::fprintf(stderr, "[profile] device time per token over %d steps (sum over GPUs, %.0f kernels/token):\n", prof_steps_,
                 double(kernels) / prof_steps_);
    std::vector<std::pair<std::string, std::pair<double, size_t>>> rows(prof_.begin(), prof_.end());
    std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.second.first > b.second.first; });
    for (auto& [cat, v] : rows)
        std::fprintf(stderr, "  %-16s %8.1f us  (%5.1f%%, %4.0f kernels)\n", cat.c_str(), v.first / prof_steps_, 100 * v.first / total,
                     double(v.second) / prof_steps_);
    std::fprintf(stderr, "  %-16s %8.1f us\n", "TOTAL", total / prof_steps_);
}

// ---- vision tower (Pixtral-style ViT + patch merger + adapter), W8 on GPU0 ----------------------
// CPU cold-expert worker: for each token (seq), walk the MoE layers in execution order, wait for
// the router's ready flag, compute the tagged (uncached) experts with AVX-512/AVX2 from pinned host
// memory while the GPU runs the mixer/shared/cached experts, then publish y and the done flag.
void Engine::cpu_miss_worker() {
    const uint8_t* ptrs[16];
    float g[16];
    int32_t last = 0;
    const int K = cfg_.experts_per_tok;
    while (true) {
        int32_t want;
        {
            std::unique_lock<std::mutex> lk(miss_mu_);
            miss_cv_.wait(lk, [&] { return miss_stop_ || miss_job_ != last; });
            if (miss_stop_) return;
            want = miss_job_;
        }
        const auto t0 = std::chrono::steady_clock::now();
        bool alive = true;
        long nexp = 0;
        for (int o = 0; o < n_moe_; ++o) {
            std::atomic_ref<int32_t> rdy(miss_ready_[size_t(o) * 16]);
            const auto tl = std::chrono::steady_clock::now();
            if (alive) {
                long spins = 0;
                while (rdy.load(std::memory_order_acquire) != want) {
                    _mm_pause();
                    if ((++spins & 4095) == 0 && std::chrono::steady_clock::now() - tl > std::chrono::seconds(ssd_ ? 60 : 3)) {
                        alive = false;  // GPU stalled or errored: release the remaining layers
                        break;
                    }
                }
            }
            if (alive) {
                int n = 0;
                for (int e = 0; e < K; ++e) {
                    const uint64_t p = miss_slots_[size_t(o) * 16 + e];
                    if (p & 1u) {
                        ptrs[n] = reinterpret_cast<const uint8_t*>(p & ~uint64_t(1));
                        g[n] = miss_w_[size_t(o) * 16 + e];
                        ++n;
                    }
                }
                int ids[16];
                if (n && ssd_) {
                    for (int e = 0; e < n; ++e) ids[e] = ssd_->id_of(ptrs[e]);
                    ssd_->acquire(ids, n, ptrs);
                }
                if (n) cpu::experts_forward(*miss_pool_, ptrs, g, n, miss_z_ + size_t(o) * 768, miss_y_ + size_t(o) * 768, miss_scratch_.data());
                if (n && ssd_) ssd_->release(ids, n);
                nexp += n;
            }
            std::atomic_ref<int32_t>(miss_done_[size_t(o) * 16]).store(want, std::memory_order_release);
        }
        miss_experts_ += nexp;
        ++miss_tokens_;
        miss_cpu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> lk(miss_mu_);
            miss_fin_ = want;
            last = want;
        }
        miss_cv_.notify_all();
    }
}

void Engine::batch_miss_worker(int mb) {
    BatchMiss& bm = *bmiss_[mb];
    const int K = cfg_.experts_per_tok, R = bm.rows;
    int32_t last = 0;
    struct Pair {
        uint64_t p;
        int row;
        float g;
    };
    std::vector<Pair> pairs;
    std::vector<const uint8_t*> us;
    std::vector<int> off, prow;
    std::vector<float> pg;
    while (true) {
        int32_t want;
        int rows;
        {
            std::unique_lock<std::mutex> lk(bm.mu);
            bm.cv.wait(lk, [&] { return bm.stop || bm.job != last; });
            if (bm.stop) return;
            want = bm.job;
            rows = bm.job_rows;
        }
        const auto t0 = std::chrono::steady_clock::now();
        bool alive = true;
        long nexp = 0;
        for (int o = 0; o < n_moe_; ++o) {
            const size_t base = size_t(o) * R;
            const auto tl = std::chrono::steady_clock::now();
            for (int r = 0; r < rows && alive; ++r) {
                std::atomic_ref<int32_t> rdy(bm.ready[(base + r) * 16]);
                long spins = 0;
                while (rdy.load(std::memory_order_acquire) != want) {
                    _mm_pause();
                    if ((++spins & 4095) == 0 && std::chrono::steady_clock::now() - tl > std::chrono::seconds(ssd_ ? 60 : 3)) {
                        alive = false;
                        std::fprintf(stderr, "[miss] batch worker %d: layer %d row %d of %d not ready (job %d, flag %d)\n", mb, o, r, rows, want,
                                     rdy.load());
                        break;
                    }
                }
            }
            if (alive) {
                pairs.clear();
                for (int r = 0; r < rows; ++r)
                    for (int e = 0; e < K; ++e) {
                        const uint64_t p = bm.slots[(base + r) * 16 + e];
                        if (p & 1u) pairs.push_back({p & ~uint64_t(1), r, bm.w[(base + r) * 16 + e]});
                    }
                if (!pairs.empty()) {
                    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.p != b.p ? a.p < b.p : a.row < b.row; });
                    us.clear();
                    off.clear();
                    prow.clear();
                    pg.clear();
                    for (size_t i = 0; i < pairs.size(); ++i) {
                        if (i == 0 || pairs[i].p != pairs[i - 1].p) {
                            us.push_back(reinterpret_cast<const uint8_t*>(pairs[i].p));
                            off.push_back(int(i));
                        }
                        prow.push_back(pairs[i].row);
                        pg.push_back(pairs[i].g);
                    }
                    off.push_back(int(pairs.size()));
                    std::vector<int> ids;
                    if (ssd_) {
                        for (const uint8_t* p : us) ids.push_back(ssd_->id_of(p));
                        ssd_->acquire(ids.data(), int(ids.size()), us.data());
                    }
                    cpu::experts_forward_rows(*bm.pool, us.data(), int(us.size()), off.data(), prow.data(), pg.data(), bm.z + base * 768, 768,
                                              rows, bm.y + base * 768, 768, bm.scratch);
                    if (ssd_) ssd_->release(ids.data(), int(ids.size()));
                    nexp += long(us.size());
                }
            }
            std::atomic_ref<int32_t>(bm.done[size_t(o) * 16]).store(want, std::memory_order_release);
        }
        bm.experts += nexp;
        ++bm.steps;
        bm.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> lk(bm.mu);
            bm.fin = want;
            last = want;
        }
        bm.cv.notify_all();
    }
}

std::string Engine::cpu_miss_report() const {
    if (!cpu_miss_ || miss_tokens_ == 0) return {};
    char buf[200];
    std::snprintf(buf, sizeof buf, "[cpu-miss] %ld tokens: %.1f CPU experts/token, worker span %.2f ms/token, %ld GPU wait timeouts",
                  miss_tokens_, double(miss_experts_) / double(miss_tokens_), miss_cpu_ms_ / double(miss_tokens_), miss_timeouts_);
    std::string r = buf;
    if (ssd_) {
        const auto st = ssd_->stats();
        std::snprintf(buf, sizeof buf, "\n[ssd] decode: %.1f%% of CPU experts from RAM, %.2f SSD reads/token; prefill: %lu from RAM, %lu from SSD; %.0f ms reading",
                      100.0 * double(st.hits) / double(std::max<uint64_t>(1, st.hits + st.misses)), double(st.misses) / double(miss_tokens_),
                      (unsigned long)st.pf_hits, (unsigned long)st.pf_misses, st.read_ms);
        r += buf;
    }
    return r;
}

struct Engine::Vision {
    int layers = 0;
    Mat patch;  // [2048][608] (conv weight, K zero-padded 588 -> 608)
    float* ln_pre = nullptr;
    std::vector<Mat> qkv, wo, w13, w2;
    std::vector<float*> attn_norm, ffn_norm;
    float* pre_mm_norm = nullptr;
    Mat merge, w_in, w_out;
};

void Engine::load_vision() {
    if (!cfg_.has_vision) throw std::runtime_error("checkpoint has no vision encoder");
    namespace vit = k::vit;
    if (cfg_.vision_hidden != vit::kDim || cfg_.vision_heads != vit::kHeads || cfg_.vision_ffn != vit::kFfn ||
        cfg_.vision_patch != vit::kPatch || cfg_.vision_merge != 2)
        throw std::runtime_error("unsupported vision encoder shape");
    Dev& dv = *devs_[size_t(vision_dev_)];
    const uint64_t v0 = dv.vram;
    vis_ = std::make_unique<Vision>();
    Vision& v = *vis_;
    v.layers = cfg_.vision_layers;
    // Default BF16 (checkpoint weights unchanged, BF16 XMX GEMM): vs llama.cpp F32 mmproj, median
    // token error 0.07% (PNG input); W8A8 (opt-in) saves 1.46 GB but leaves ~3% with outlier tokens.
    const bool w8 = opt_.vision_w8;
    auto mat = [&](const std::vector<uint16_t>& wv, int N, int K) {
        if (w8) return dv.mat(wv, N, K, true);
        Mat m;  // FP16 rows (from BF16), zero padded to a multiple of 32 (2D block loads of whole tiles)
        m.N = N;
        m.K = K;
        std::vector<uint16_t> h(size_t(k::scales_pad(N)) * K, 0);
        for (size_t i = 0; i < wv.size(); ++i) {
            const uint32_t u = uint32_t(wv[i]) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            h[i] = sycl::bit_cast<uint16_t>(sycl::half(f));
        }
        uint16_t* p = dv.dev<uint16_t>(h.size());
        dv.q->memcpy(p, h.data(), h.size() * 2).wait();
        m.bf16 = nullptr;
        m.f16 = p;
        return m;
    };
    {
        const auto w = tensor_bf16("vision_encoder.patch_conv.weight");  // [2048][3][14][14]
        std::vector<uint16_t> wp(size_t(vit::kDim) * vit::kPatchKPad, 0);
        for (int n = 0; n < vit::kDim; ++n)
            std::copy_n(&w[size_t(n) * vit::kPatchK], vit::kPatchK, &wp[size_t(n) * vit::kPatchKPad]);
        v.patch = mat(wp, vit::kDim, vit::kPatchKPad);
    }
    v.ln_pre = dv.upload(tensor_f32("vision_encoder.ln_pre.weight"));
    for (int l = 0; l < v.layers; ++l) {
        const std::string L = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        v.qkv.push_back(mat(concat_rows({L + "attention.wq.weight", L + "attention.wk.weight", L + "attention.wv.weight"}, vit::kDim, false),
                               3 * vit::kDim, vit::kDim));
        v.wo.push_back(mat(tensor_bf16(L + "attention.wo.weight"), vit::kDim, vit::kDim));
        v.w13.push_back(mat(concat_rows({L + "feed_forward.w1.weight", L + "feed_forward.w3.weight"}, vit::kDim, false), 2 * vit::kFfn,
                               vit::kDim));
        v.w2.push_back(mat(tensor_bf16(L + "feed_forward.w2.weight"), vit::kDim, vit::kFfn));
        v.attn_norm.push_back(dv.upload(tensor_f32(L + "attention_norm.weight")));
        v.ffn_norm.push_back(dv.upload(tensor_f32(L + "ffn_norm.weight")));
    }
    v.pre_mm_norm = dv.upload(tensor_f32("pre_mm_projector_norm.weight"));
    v.merge = mat(tensor_bf16("patch_merger.merging_layer.weight"), vit::kDim, 4 * vit::kDim);
    v.w_in = mat(tensor_bf16("vision_language_adapter.w_in.weight"), D, vit::kDim);
    v.w_out = mat(tensor_bf16("vision_language_adapter.w_out.weight"), D, D);
    if (opt_.verbose) std::fprintf(stderr, "[engine] vision tower (%s) on GPU%d: %.2f GB\n", w8 ? "W8A8" : "FP16", vision_dev_, (dv.vram - v0) / 1e9);
}

int Engine::encode_image(const vision::ImageInput& img, double* ms) {
    if (!vis_) throw std::runtime_error("vision tower not loaded (EngineOptions::vision)");
    namespace vit = k::vit;
    Vision& v = *vis_;
    Dev& dv = *devs_[size_t(vision_dev_)];
    sycl::queue& q = *dv.q;
    const auto t0 = std::chrono::steady_clock::now();
    const int H = img.height, W = img.width, Hp = H / vit::kPatch, Wp = W / vit::kPatch, Np = Hp * Wp;
    const int Nm = (Hp / 2) * (Wp / 2);
    const int R = std::min(Np, 2048);  // FFN row chunk
    std::vector<void*> tmp;
    auto alloc = [&](size_t bytes) {
        void* p = sycl::malloc_device(bytes, q);
        if (!p) throw std::runtime_error("encode_image: out of VRAM");
        tmp.push_back(p);
        return p;
    };
    float* dimg = static_cast<float*>(alloc(img.chw.size() * 4));
    float* patches = static_cast<float*>(alloc(size_t(Np) * vit::kPatchKPad * 4));
    float* Xs = static_cast<float*>(alloc(size_t(Np) * vit::kDim * 4));
    float* Xn = static_cast<float*>(alloc(size_t(Np) * vit::kDim * 4));
    float* O = static_cast<float*>(alloc(size_t(Np) * vit::kDim * 4));
    float* QKV = static_cast<float*>(alloc(size_t(Np) * 3 * vit::kDim * 4));
    const size_t hsz = size_t(vit::pad16(Np)) * vit::kDim * 2;  // DPAS attention layouts (rows padded to 16)
    sycl::half* Qh = static_cast<sycl::half*>(alloc(hsz));
    sycl::half* Kh = static_cast<sycl::half*>(alloc(hsz));
    sycl::half* Vh = static_cast<sycl::half*>(alloc(hsz));
    float* T = static_cast<float*>(alloc(size_t(R) * 2 * vit::kFfn * 4));
    float* G = static_cast<float*>(alloc(size_t(R) * vit::kFfn * 4));
    const int max_m = std::max(Np, 3 * R) + 64;
    k::ActQ8 act = v.w2[0].qs ? k::ActQ8::alloc(q, max_m, vit::kDim) : k::ActQ8{};
    k::ActBF16 actb = v.w2[0].qs ? k::ActBF16{} : k::ActBF16::alloc(q, max_m, 4 * vit::kDim);
    float* emb = sycl::malloc_device<float>(size_t(Nm) * D, q);
    if (!emb || (!act.q && !actb.q)) throw std::runtime_error("encode_image: out of VRAM");
    // NEMO_VIT_EXACT (debug): FP32 activations through the multi-token W8 GEMV, 4 rows per call
    // (no int8 activation quantization); slow, for parity checks only.
    static const bool exact = std::getenv("NEMO_VIT_EXACT") != nullptr;
    auto gemm = [&](const Mat& m, const float* x, int M, float* y, int ldy) {
        if (exact && m.qs && m.K % 256 == 0) {
            for (int r0 = 0; r0 < M; r0 += 4) m.mm(q, x + size_t(r0) * m.K, std::min(4, M - r0), y + size_t(r0) * ldy, ldy);
            return;
        }
        if (m.f16) {
            k::pack_act_f16(q, x, m.K, M, m.K, actb);
            k::gemm_f16<4, 2>(q, m.f16, actb, y, ldy, m.N);
            return;
        }
        k::quantize_act_q8(q, x, m.K, M, m.K, act);
        m.gemm(q, act, y, ldy);
    };
    const float eps = cfg_.norm_eps;
    q.memcpy(dimg, img.chw.data(), img.chw.size() * 4);
    vit::im2col(q, dimg, H, W, patches);
    gemm(v.patch, patches, Np, Xn, vit::kDim);
    k::rmsnorm(q, Xn, v.ln_pre, Xs, vit::kDim, eps, Np);
    for (int l = 0; l < v.layers; ++l) {
        k::rmsnorm(q, Xs, v.attn_norm[size_t(l)], Xn, vit::kDim, eps, Np);
        gemm(v.qkv[size_t(l)], Xn, Np, QKV, 3 * vit::kDim);
        vit::rope2d_split_dpas(q, QKV, Np, Wp, float(cfg_.vision_rope_theta), Qh, Kh, Vh);
        vit::flash_attn_dpas(q, Qh, Kh, Vh, Np, O);
        gemm(v.wo[size_t(l)], O, Np, Xn, vit::kDim);
        vit::add_inplace(q, Xs, Xn, size_t(Np) * vit::kDim);
        k::rmsnorm(q, Xs, v.ffn_norm[size_t(l)], Xn, vit::kDim, eps, Np);
        for (int r0 = 0; r0 < Np; r0 += R) {
            const int rows = std::min(R, Np - r0);
            gemm(v.w13[size_t(l)], Xn + size_t(r0) * vit::kDim, rows, T, 2 * vit::kFfn);
            vit::swiglu(q, T, G, rows);
            gemm(v.w2[size_t(l)], G, rows, O + size_t(r0) * vit::kDim, vit::kDim);
        }
        vit::add_inplace(q, Xs, O, size_t(Np) * vit::kDim);
    }
    k::rmsnorm(q, Xs, v.pre_mm_norm, Xn, vit::kDim, eps, Np);
    vit::merge_gather(q, Xn, Hp, Wp, QKV);  // [Nm][8192] fits in QKV
    gemm(v.merge, QKV, Nm, O, vit::kDim);
    gemm(v.w_in, O, Nm, T, D);  // [Nm][3072] fits in T
    vit::gelu_tanh(q, T, size_t(Nm) * D);
    gemm(v.w_out, T, Nm, emb, D);
    q.wait();
    act.free(q);
    actb.free(q);
    for (void* p : tmp) sycl::free(p, q);
    if (const char* dump = std::getenv("NEMO_DUMP_IMG")) {  // int32 rows, int32 width, float[rows][width]
        std::vector<float> h(size_t(Nm) * D);
        q.memcpy(h.data(), emb, h.size() * 4).wait();
        if (FILE* f = std::fopen(dump, "wb")) {
            const int32_t hdr[2] = {Nm, int32_t(D)};
            std::fwrite(hdr, 4, 2, f);
            std::fwrite(h.data(), 4, h.size(), f);
            std::fclose(f);
        }
    }
    sycl::queue& q0 = *devs_[0]->q;  // image rows are embedded by the first GPU segment
    if (vision_dev_ != 0) {          // tower on another GPU: rows to GPU0 through pinned memory
        const size_t bytes = size_t(Nm) * D * 4;
        float* h = sycl::malloc_host<float>(size_t(Nm) * D, q);
        float* e0 = sycl::malloc_device<float>(size_t(Nm) * D, q0);
        if (!h || !e0) throw std::runtime_error("encode_image: out of memory");
        q.memcpy(h, emb, bytes).wait();
        q0.memcpy(e0, h, bytes).wait();
        sycl::free(h, q);
        sycl::free(emb, q);
        emb = e0;
    }
    if (img_emb_) {  // several images per prompt: rows are consumed in encode order by prefill
        float* cat = sycl::malloc_device<float>(size_t(img_rows_ + Nm) * D, q0);
        if (!cat) throw std::runtime_error("encode_image: out of VRAM");
        q0.memcpy(cat, img_emb_, size_t(img_rows_) * D * 4);
        q0.memcpy(cat + size_t(img_rows_) * D, emb, size_t(Nm) * D * 4).wait();
        sycl::free(img_emb_, q0);
        sycl::free(emb, q0);
        img_emb_ = cat;
        img_rows_ += Nm;
    } else {
        img_emb_ = emb;
        img_rows_ = Nm;
    }
    img_next_ = 0;
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return Nm;
}

}  // namespace nemo
