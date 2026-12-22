#include "engine/tp_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>

#include "engine/engine.hpp"
#include "engine/mat.hpp"
#include "kernels/gdp_decode.hpp"
#include "kernels/mxfp4_expert_esimd.hpp"
#include "kernels/small_ops.hpp"
#include "kernels/sparse_mqa_decode.hpp"
#include "kernels/tp_ops.hpp"
#include "model/catalog.hpp"
#include "model/gdp_layout.hpp"
#include "model/q8.hpp"
#include "model/safetensors.hpp"
#include "runtime/expert_store.hpp"
#include "runtime/kv_pool.hpp"

namespace nemo {

namespace {
constexpr int D = 3072;
constexpr int NHG = gdp::kHeads / 2;      // GDP heads per GPU
constexpr int NHA = k::mqa::kHeads / 2;   // attention q heads per GPU
using GL = gdp::Layout<NHG>;
constexpr int kAttnRows = NHA * k::mqa::kD + 2 * k::mqa::kD + k::mqa::kIdxD + k::mqa::kIdxHeads;  // 2692
constexpr int kRed = D + 768;             // FFN all-reduce: shared partial | routed latent partial
float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }
float bf16f(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::vector<uint16_t> rows_of(const std::vector<uint16_t>& v, int K, int r0, int nr) {
    return std::vector<uint16_t>(v.begin() + size_t(r0) * K, v.begin() + size_t(r0 + nr) * K);
}
std::vector<uint16_t> cols_of(const std::vector<uint16_t>& v, int N, int K, int c0, int nc) {
    std::vector<uint16_t> o(size_t(N) * nc);
    for (int r = 0; r < N; ++r) std::memcpy(&o[size_t(r) * nc], &v[size_t(r) * K + c0], size_t(nc) * 2);
    return o;
}
template <class T>
std::vector<T> slice(const std::vector<T>& v, size_t a, size_t n) {
    return std::vector<T>(v.begin() + a, v.begin() + a + n);
}
template <class T>
void append(std::vector<T>& a, const std::vector<T>& b) {
    a.insert(a.end(), b.begin(), b.end());
}
}  // namespace

struct TDev {
    sycl::queue* q = nullptr;
    int g = 0;
    std::vector<void*> allocs;
    uint64_t vram = 0;
    float *S = nullptr, *x = nullptr, *r = nullptr, *h = nullptr, *proj = nullptr, *mix = nullptr, *u = nullptr, *u2 = nullptr,
          *t = nullptr, *gz = nullptr, *yn768 = nullptr, *xn = nullptr, *qi = nullptr, *wi = nullptr, *logits = nullptr;
    sycl::half* eh = nullptr;
    int32_t *ids = nullptr, *epoch = nullptr, *host_ids = nullptr;
    float *gw = nullptr, *host_w = nullptr;
    const uint8_t** slots = nullptr;
    uint64_t* argmax_part = nullptr;
    std::unique_ptr<k::MqaScratch> mqs;
    KvPool kv;  // replicated KV (one KV head): both GPUs store every row
    KvSeq kvseq;
    int kv_layers = 0;
    float* red_host = nullptr;  // pinned [kMaxCalls][kMaxReduce]: this GPU's all-reduce slots
    int32_t* flag = nullptr;    // pinned 64 B
    template <class T>
    T* dev(size_t n) {
        T* p = sycl::malloc_device<T>(n, *q);
        if (!p) throw std::runtime_error("device OOM on GPU" + std::to_string(g));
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
    template <class T>
    T* upload(const std::vector<T>& v) {
        T* d = dev<T>(v.size());
        q->memcpy(d, v.data(), v.size() * sizeof(T)).wait();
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
        int8_t* dq = dev<int8_t>(qm.qs.size());
        uint16_t* dd = dev<uint16_t>(qm.d.size());
        q->memcpy(dq, qm.qs.data(), qm.qs.size());
        q->memcpy(dd, qm.d.data(), qm.d.size() * 2).wait();
        m.qs = dq;
        m.d = dd;
        return m;
    }
    ~TDev() {
        if (!q) return;
        q->wait();
        if (mqs) mqs->free(*q);
        for (void* p : allocs) sycl::free(p, *q);
    }
};

struct TBlock {
    BlockSpec spec;
    int moe_ordinal = -1;
    k::ReadCoef attn_read{}, ffn_read{}, moe_read{};
    k::WriteCoef attn_write{}, ffn_write{};
    float *attn_norm = nullptr, *ffn_norm = nullptr, *moe_pre_norm = nullptr;
    Mat gdp_proj, gdp_wo;
    gdp::SmallParams gdp_small{};
    float *gdp_state = nullptr, *gdp_conv = nullptr;
    Mat attn_qkvi, attn_wo, idx_wq_b;
    float *idx_qn_w = nullptr, *idx_qn_b = nullptr, *idx_kn_w = nullptr, *idx_kn_b = nullptr;
    int kv_layer = -1;
    Mat ffn_w1, ffn_w2;
    int ffn_hidden = 0;  // this GPU's half
    Mat gate_down, sh_w1, sh_w2, latent_up;
    float *router_bias = nullptr, *routed_norm = nullptr;
    const uint8_t** slot_table = nullptr;
    uint8_t* cache_vram = nullptr;
};

struct TpEngine::Impl {
    EngineOptions opt;
    ModelConfig cfg;
    Checkpoint ck;
    Catalog cat;
    std::unique_ptr<ExpertStore> store;
    TDev dv[2];
    std::vector<std::unique_ptr<TBlock>> blk[2];
    Mat lm[2];
    float* final_norm[2] = {};
    float readout[3] = {};
    uint16_t* embed_host = nullptr;
    int32_t *tok_host = nullptr, *n_host = nullptr, *epoch_host = nullptr, *err_host = nullptr;
    uint64_t* key_host = nullptr;  // [2][8]
    int pos = 0, epoch = 0;
    double coverage = 0;
    long timeouts = 0;
    std::map<int, std::vector<sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>>> graphs;
    std::map<std::string, std::pair<double, size_t>> prof;
    int prof_steps = 0;

    std::vector<float> f32(const std::string& name) const {
        const auto& t = ck.at(name);
        const auto raw = read_tensor(ck, name);
        std::vector<float> out(size_t(t.numel()));
        if (t.dtype == DType::BF16) {
            for (size_t i = 0; i < out.size(); ++i) out[i] = bf16f(uint16_t(raw[2 * i] | (raw[2 * i + 1] << 8)));
        } else if (t.dtype == DType::F32) {
            std::memcpy(out.data(), raw.data(), out.size() * 4);
        } else {
            throw std::runtime_error("tp: unsupported dtype for " + name);
        }
        return out;
    }
    std::vector<uint16_t> bf16(const std::string& name) const {
        const auto& t = ck.at(name);
        if (t.dtype != DType::BF16) throw std::runtime_error("expected BF16: " + name);
        std::vector<uint16_t> out(size_t(t.numel()));
        read_tensor(ck, t, out.data());
        return out;
    }
    void load();
    void build_cache();
    void submit(int g, int ngrid, std::vector<std::pair<const char*, sycl::event>>* evs);
    int grid_bucket(int n) const {
        if (n <= k::mqa::kTopK) return std::min(k::mqa::kTopK, opt.ctx);
        int b = k::mqa::kTopK;
        while (b < n) b = std::max(b + 2048, (b * 5 / 4 + 2047) / 2048 * 2048);
        return std::min(b, opt.ctx);
    }
};

void TpEngine::Impl::load() {
    const auto L = [](int i, const std::string& rest) { return "layers." + std::to_string(i) + "." + rest; };
    auto read_coef = [&](const std::string& prefix) {
        const auto v = f32(prefix + ".read_logit");
        k::ReadCoef c{};
        for (int j = 0; j < 3; ++j) c.w[j] = sigm(v[j]);
        return c;
    };
    auto write_coef = [&](const std::string& prefix) {
        const auto w = f32(prefix + ".writer.write_logit");
        const auto r = f32(prefix + ".writer.discount.retention_logit");
        k::WriteCoef c{};
        for (int j = 0; j < 3; ++j) {
            c.w[j] = 2.f * sigm(w[j]);
            c.gamma[j] = 1.f - cfg.retention_max_forget * sigm(-r[j]);
        }
        return c;
    };
    const bool w8 = opt.w8;
    int moe_ord = 0;
    for (const auto& spec : cfg.blocks) {
        const int mi = spec.mixer_sublayer;
        // host-side tensors shared by both halves
        std::vector<uint16_t> gq, gk, gv, gb, gd, gg, gwo;
        std::vector<float> cq, ck_, cv, alog, dtb, onorm;
        std::vector<uint16_t> aq, ak, av, aik, aiw, awo, aqb;
        if (spec.mixer == MixerKind::GDP) {
            gq = bf16(L(mi, "attention.wq.weight"));
            gk = bf16(L(mi, "attention.wk.weight"));
            gv = bf16(L(mi, "attention.wv.weight"));
            gb = bf16(L(mi, "attention.w_beta.weight"));
            gd = bf16(L(mi, "attention.w_decay.weight"));
            gg = bf16(L(mi, "attention.wo_gate.weight"));
            gwo = bf16(L(mi, "attention.wo.weight"));
            cq = f32(L(mi, "attention.q_conv1d.weight"));
            ck_ = f32(L(mi, "attention.k_conv1d.weight"));
            cv = f32(L(mi, "attention.v_conv1d.weight"));
            alog = f32(L(mi, "attention.decay.A_log"));
            dtb = f32(L(mi, "attention.decay.dt_bias"));
            onorm = f32(L(mi, "attention.o_norm.weight"));
        } else {
            aq = bf16(L(mi, "attention.wq.weight"));
            ak = bf16(L(mi, "attention.wk.weight"));
            av = bf16(L(mi, "attention.wv.weight"));
            aik = bf16(L(mi, "attention.indexer.wk.weight"));
            aiw = bf16(L(mi, "attention.indexer.weights_proj.weight"));
            awo = bf16(L(mi, "attention.wo.weight"));
            aqb = bf16(L(mi, "attention.indexer.wq_b.weight"));
        }
        const bool moe = spec.ffn == FfnKind::ShortcutMoE;
        const int fi = spec.ffn == FfnKind::Dense ? spec.ffn_sublayer : mi;
        std::vector<uint16_t> f1, f2, gate_down, lat_up;
        int H = 0;
        if (spec.ffn == FfnKind::Dense) {
            f1 = bf16(L(fi, "ffn.ffn.w1.weight"));
            f2 = bf16(L(fi, "ffn.ffn.w2.weight"));
            H = int(ck.at(L(fi, "ffn.ffn.w1.weight")).shape[0]);
        } else if (moe) {
            f1 = bf16(L(mi, "shared_experts.w1.weight"));
            f2 = bf16(L(mi, "shared_experts.w2.weight"));
            H = 4096;
            gate_down = bf16(L(mi, "gate.weight"));
            append(gate_down, bf16(L(mi, "routed_expert_down_proj.weight")));
            lat_up = bf16(L(mi, "routed_expert_up_proj.weight"));
        }
        const int ord = moe ? moe_ord++ : -1;
        for (int g = 0; g < 2; ++g) {
            TDev& d = dv[g];
            auto b = std::make_unique<TBlock>();
            b->spec = spec;
            b->moe_ordinal = ord;
            b->attn_read = read_coef(L(mi, "attention_connection.reader"));
            b->attn_write = write_coef(L(mi, "attention_connection"));
            b->attn_norm = d.upload(f32(L(mi, "attention_norm.weight")));
            if (spec.mixer == MixerKind::GDP) {
                const int h0 = g * NHG;
                std::vector<uint16_t> pr = rows_of(gq, D, h0 * gdp::kDk, GL::kQ);
                append(pr, rows_of(gk, D, h0 * gdp::kSteps * gdp::kDk, GL::kK));
                append(pr, rows_of(gv, D, h0 * gdp::kSteps * gdp::kDv, GL::kV));
                append(pr, rows_of(gb, D, h0 * gdp::kSteps, GL::kBeta));
                append(pr, rows_of(gd, D, h0, GL::kDecay));
                append(pr, rows_of(gg, D, h0 * gdp::kDv, GL::kGate));
                b->gdp_proj = d.mat(pr, GL::kProjRows, D, w8);
                b->gdp_wo = d.mat(cols_of(gwo, D, gdp::kGate, h0 * gdp::kDv, GL::kGate), D, GL::kGate, w8);
                std::vector<float> conv = slice(cq, size_t(h0) * gdp::kDk * gdp::kConv, size_t(GL::kQ) * gdp::kConv);
                append(conv, slice(ck_, size_t(h0) * gdp::kSteps * gdp::kDk * gdp::kConv, size_t(GL::kK) * gdp::kConv));
                append(conv, slice(cv, size_t(h0) * gdp::kSteps * gdp::kDv * gdp::kConv, size_t(GL::kV) * gdp::kConv));
                b->gdp_small.conv_w = d.upload(conv);
                b->gdp_small.a_log = d.upload(slice(alog, h0, NHG));
                b->gdp_small.dt_bias = d.upload(slice(dtb, h0, NHG));
                b->gdp_small.o_norm = d.upload(slice(onorm, size_t(h0) * gdp::kDv, GL::kGate));
                b->gdp_state = d.dev<float>(GL::kStateFloats);
                b->gdp_conv = d.dev<float>(GL::kConvStateFloats);
            } else {
                std::vector<uint16_t> pr = rows_of(aq, D, g * NHA * k::mqa::kD, NHA * k::mqa::kD);
                append(pr, ak);
                append(pr, av);
                append(pr, aik);
                append(pr, aiw);
                b->attn_qkvi = d.mat(pr, kAttnRows, D, w8);
                b->attn_wo = d.mat(cols_of(awo, D, 4096, g * NHA * k::mqa::kD, NHA * k::mqa::kD), D, NHA * k::mqa::kD, w8);
                b->idx_wq_b = d.mat(aqb, 512, D, w8);
                b->idx_qn_w = d.upload(f32(L(mi, "attention.indexer.q_input_norm.weight")));
                b->idx_qn_b = d.upload(f32(L(mi, "attention.indexer.q_input_norm.bias")));
                b->idx_kn_w = d.upload(f32(L(mi, "attention.indexer.k_norm.weight")));
                b->idx_kn_b = d.upload(f32(L(mi, "attention.indexer.k_norm.bias")));
                b->kv_layer = d.kv_layers++;
            }
            if (spec.ffn != FfnKind::None) {
                b->ffn_read = read_coef(L(fi, "ffn_connection.reader"));
                b->ffn_write = write_coef(L(fi, "ffn_connection"));
                b->ffn_norm = d.upload(f32(L(fi, "ffn_norm.weight")));
                const int hh = H / 2;
                Mat w1 = d.mat(rows_of(f1, D, g * hh, hh), hh, D, w8);
                Mat w2 = d.mat(cols_of(f2, D, H, g * hh, hh), D, hh, w8);
                if (moe) {
                    b->sh_w1 = w1;
                    b->sh_w2 = w2;
                    b->moe_read = read_coef(L(mi, "shortcut_moe_reader"));
                    b->moe_pre_norm = d.upload(f32(L(mi, "shortcut_moe_pre_norm.weight")));
                    b->gate_down = d.mat(gate_down, 512 + 768, D, false);
                    b->router_bias = d.upload(f32(L(mi, "router_biases")));
                    b->routed_norm = d.upload(f32(L(mi, "routed_expert_norm.weight")));
                    b->latent_up = d.mat(lat_up, D, 768, false);
                } else {
                    b->ffn_w1 = w1;
                    b->ffn_w2 = w2;
                }
                b->ffn_hidden = hh;
            }
            blk[g].push_back(std::move(b));
        }
    }
    {
        const auto v = f32("wide_residual_readout.read_logit");
        for (int j = 0; j < 3; ++j) readout[j] = sigm(v[j]);
    }
    const auto lmw = bf16("output.weight");
    const int vh = cfg.vocab / 2;
    for (int g = 0; g < 2; ++g) {
        TDev& d = dv[g];
        final_norm[g] = d.upload(f32("norm.weight"));
        lm[g] = d.mat(rows_of(lmw, D, g * vh, vh), vh, D, opt.w8);
        int hmax = 4096;
        for (auto& b : blk[g]) hmax = std::max(hmax, b->ffn_hidden);
        d.S = d.dev<float>(3 * D);
        d.x = d.dev<float>(D);
        d.r = d.dev<float>(D);
        d.h = d.dev<float>(D);
        d.proj = d.dev<float>(std::max(GL::kProjRows, kAttnRows));
        d.mix = d.dev<float>(4096);
        d.u = d.dev<float>(kRed);
        d.u2 = d.dev<float>(D);
        d.t = d.dev<float>(size_t(hmax));
        d.gz = d.dev<float>(512 + 768);
        d.yn768 = d.dev<float>(768);
        d.xn = d.dev<float>(D);
        d.qi = d.dev<float>(512);
        d.wi = d.dev<float>(4);
        d.eh = d.dev<sycl::half>(10 * 4096);
        d.ids = d.dev<int32_t>(16);
        d.gw = d.dev<float>(16);
        d.slots = d.dev<const uint8_t*>(16);
        d.epoch = d.dev<int32_t>(16);
        d.q->memset(d.epoch, 0, 64);
        d.argmax_part = d.dev<uint64_t>(256);
        d.logits = d.dev<float>(size_t(vh));
        d.host_ids = d.host<int32_t>(16);
        d.host_w = d.host<float>(16);
        d.mqs = std::make_unique<k::MqaScratch>(k::MqaScratch::alloc(*d.q, opt.ctx));
        d.red_host = d.host<float>(size_t(k::tp::kMaxCalls) * k::tp::kMaxReduce);
        d.flag = d.host<int32_t>(16);
        std::memset(d.flag, 0, 64);
        d.kv.init(*d.q, d.kv_layers, (opt.ctx + k::KvView::kPage - 1) / k::KvView::kPage);
        d.vram += d.kv.bytes();
        d.kvseq.init(*d.q, opt.ctx);
    }
    {
        const auto& t = ck.at("tok_embeddings.weight");
        embed_host = dv[0].host<uint16_t>(size_t(t.numel()));
        read_tensor(ck, t, embed_host);
    }
    tok_host = dv[0].host<int32_t>(16);
    n_host = dv[0].host<int32_t>(16);
    epoch_host = dv[0].host<int32_t>(16);
    err_host = dv[0].host<int32_t>(16);
    key_host = dv[0].host<uint64_t>(16);
    std::memset(err_host, 0, 64);
}

// Routed experts: GPU g owns experts e with e % 2 == g. Each GPU caches as many of its own
// experts as fit (all of them when possible; else by profile frequency, else lowest ids); the
// rest are read zero-copy from pinned host memory.
void TpEngine::Impl::build_cache() {
    const int nl = int(cat.experts.size());
    std::vector<uint64_t> prof(size_t(nl + 1) * 512, 0);
    if (!opt.expert_profile.empty()) {
        if (FILE* f = std::fopen(opt.expert_profile.c_str(), "rb")) {
            char magic[8];
            uint32_t n = 0;
            if (std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "NEMOEXP1", 8) == 0 && std::fread(&n, 4, 1, f) == 1) {
                std::vector<uint64_t> c(size_t(n) * 512);
                if (std::fread(c.data(), 8, c.size(), f) == c.size())
                    for (size_t i = 0; i < std::min(c.size(), prof.size()); ++i) prof[i] = c[i];
            }
            std::fclose(f);
        }
    }
    const uint64_t slot = store->slot_bytes();
    uint64_t cached = 0;
    std::vector<DirectLoad> direct;  // --full-vram: streamed from disk into the slots below
    std::vector<const uint8_t*> table(512);
    for (int g = 0; g < 2; ++g) {
        TDev& d = dv[g];
        double budget;
        if (opt.cache_gb >= 0) {
            budget = opt.cache_gb * 1e9;
        } else {
            const double total = double(d.q->get_device().get_info<sycl::info::device::global_mem_size>());
            budget = total - double(d.vram) - opt.reserve_gb * 1e9;
        }
        long slots = std::max(0L, long(budget / double(slot)));
        if (opt.full_vram && slots < long(nl) * 256) {
            char buf[200];
            std::snprintf(buf, sizeof buf, "--full-vram: GPU%d needs %.2f GB for its routed experts, only %.2f GB free (reduce --ctx)", g,
                          nl * 256.0 * double(slot) / 1e9, std::max(0.0, budget) / 1e9);
            throw std::runtime_error(buf);
        }
        // candidates: (frequency, layer, expert) over this GPU's experts, hottest first
        struct C {
            double f;
            int l, e;
        };
        std::vector<C> cand;
        for (int l = 0; l < nl; ++l) {
            const uint64_t* c = &prof[size_t(l) * 512];
            const double sum = double(std::accumulate(c, c + 512, uint64_t(0)));
            for (int e = g; e < 512; e += 2) cand.push_back({sum > 0 ? double(c[e]) / sum : 1.0 / (1 + e), l, e});
        }
        std::stable_sort(cand.begin(), cand.end(), [](const C& a, const C& b) { return a.f > b.f; });
        std::vector<std::vector<char>> keep(size_t(nl), std::vector<char>(512, 0));
        for (size_t i = 0; i < cand.size() && long(i) < slots; ++i) keep[size_t(cand[i].l)][size_t(cand[i].e)] = 1;
        for (auto& bp : blk[g]) {
            TBlock& b = *bp;
            if (b.moe_ordinal < 0) continue;
            const int l = b.moe_ordinal;
            int nk = 0;
            for (int e = 0; e < 512; ++e) nk += keep[size_t(l)][size_t(e)];
            if (nk) b.cache_vram = d.dev<uint8_t>(size_t(nk) * slot);
            int i = 0;
            for (int e = 0; e < 512; ++e) {
                if ((e & 1) != g) {
                    table[size_t(e)] = nullptr;
                } else if (keep[size_t(l)][size_t(e)]) {
                    uint8_t* dst = b.cache_vram + size_t(i++) * slot;
                    if (store->pinned()) d.q->memcpy(dst, store->expert(l, e), slot);
                    else direct.push_back({l, e, dst, d.q});
                    table[size_t(e)] = dst;
                    ++cached;
                } else {
                    table[size_t(e)] = store->expert(l, e);
                }
            }
            b.slot_table = d.dev<const uint8_t*>(512);
            d.q->memcpy(b.slot_table, table.data(), 512 * sizeof(void*)).wait();
        }
    }
    dv[0].q->wait();
    dv[1].q->wait();
    if (opt.full_vram) {
        const auto ls = store->load_direct(direct, opt.load_threads);
        if (opt.verbose)
            std::fprintf(stderr, "[tp] full VRAM: %.2f GB of experts streamed from disk in %.1f s, no host copy\n", ls.bytes / 1e9, ls.seconds);
    }
    coverage = double(cached) / (double(nl) * 512);
    if (opt.verbose)
        std::fprintf(stderr, "[tp] expert VRAM cache: %.1f%% of trunk experts (GPU0 %.2f GB, GPU1 %.2f GB used)\n", 100 * coverage,
                     dv[0].vram / 1e9, dv[1].vram / 1e9);
}

TpEngine::TpEngine(const std::vector<sycl::queue*>& queues, const std::string& model_dir, const EngineOptions& opt)
    : p_(std::make_unique<Impl>()) {
    Impl& m = *p_;
    if (queues.size() != 2) throw std::runtime_error("--tp needs exactly 2 GPUs");
    for (int g = 0; g < 2; ++g) {
        if (!queues[size_t(g)]->is_in_order()) throw std::runtime_error("TpEngine requires in-order queues");
        m.dv[g].q = queues[size_t(g)];
        m.dv[g].g = g;
    }
    m.opt = opt;
    if (opt.fp8_ref) throw std::runtime_error("--tp does not support --fp8-ref");
    m.cfg = load_model_config(model_dir + "/params.json");
    m.ck = open_checkpoint(model_dir);
    m.cat = build_catalog(m.cfg, m.ck);
    if (m.cfg.vocab % 2) throw std::runtime_error("tp: odd vocab");
    const auto t0 = std::chrono::steady_clock::now();
    m.load();
    if (opt.verbose)
        std::fprintf(stderr, "[tp] tensor-parallel dense weights loaded in %.1f s: GPU0 %.2f GB, GPU1 %.2f GB\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m.dv[0].vram / 1e9,
                     m.dv[1].vram / 1e9);
    m.store = std::make_unique<ExpertStore>(queues[0]->get_context(), m.cat, m.ck, false, !opt.full_vram);
    if (!opt.full_vram) {
        const auto ls = m.store->load(opt.load_threads);
        if (opt.verbose) std::fprintf(stderr, "[tp] experts in pinned host memory: %.2f GB in %.1f s\n", ls.bytes / 1e9, ls.seconds);
    }
    m.build_cache();
    reset();
}

TpEngine::~TpEngine() {
    if (!p_) return;
    p_->dv[0].q->wait();
    p_->dv[1].q->wait();
    p_->graphs.clear();
}

int TpEngine::pos() const { return p_->pos; }
double TpEngine::coverage() const { return p_->coverage; }

void TpEngine::reset() {
    Impl& m = *p_;
    m.pos = 0;
    for (int g = 0; g < 2; ++g) {
        m.dv[g].q->wait();
        m.dv[g].kvseq.release(m.dv[g].kv);
        for (auto& b : m.blk[g])
            if (b->gdp_state) {
                m.dv[g].q->memset(b->gdp_state, 0, GL::kStateFloats * 4);
                m.dv[g].q->memset(b->gdp_conv, 0, GL::kConvStateFloats * 4);
            }
        m.dv[g].q->wait();
    }
}

// One GPU's half of the token forward (same structure as Engine::submit_segment for a single
// segment, with an all-reduce before every residual write).
void TpEngine::Impl::submit(int g, int ngrid, std::vector<std::pair<const char*, sycl::event>>* evs) {
    auto P = [&](const char* cat, sycl::event e) {
        if (evs) evs->emplace_back(cat, std::move(e));
    };
    TDev& d = dv[g];
    TDev& peer = dv[1 - g];
    sycl::queue& q = *d.q;
    auto& bl = blk[g];
    const float eps = cfg.norm_eps;
    const bool sparse = ngrid > k::mqa::kTopK;
    q.memcpy(d.mqs->n, n_host, sizeof(int32_t));
    q.memcpy(d.epoch, epoch_host, sizeof(int32_t));
    P("misc", k::embed_wide(q, embed_host, tok_host, d.S));
    int red = 0;
    auto AR = [&](float* x, int n) {
        const size_t o = size_t(red) * k::tp::kMaxReduce;
        P("allreduce", k::allreduce2(q, x, n, d.red_host + o, peer.red_host + o, d.flag, peer.flag, d.epoch, red, err_host));
        ++red;
    };
    const k::ReadCoef ro{{readout[0], readout[1], readout[2]}};
    const int nb = int(bl.size());
    auto write_then_next = [&](const k::WriteCoef& wc, const float* u2, int bi) {
        if (bi + 1 < nb) {
            TBlock& n = *bl[size_t(bi + 1)];
            if (n.moe_ordinal >= 0)
                P("residual", k::wide_write_read(q, d.S, wc, d.u, u2, n.attn_read, n.attn_norm, d.x, true, n.moe_read, n.moe_pre_norm, d.r,
                                                 D, eps));
            else
                P("residual", k::wide_write_read(q, d.S, wc, d.u, u2, n.attn_read, n.attn_norm, d.x, false, {}, nullptr, nullptr, D, eps));
        } else {
            P("residual", k::wide_write_read(q, d.S, wc, d.u, u2, ro, final_norm[g], d.x, false, {}, nullptr, nullptr, D, eps));
        }
    };
    for (int bi = 0; bi < nb; ++bi) {
        TBlock& b = *bl[size_t(bi)];
        const bool moe = b.moe_ordinal >= 0;
        if (bi == 0) {
            if (moe) P("residual", k::wide_read_norm(q, d.S, b.moe_read, b.moe_pre_norm, d.r, D, eps));
            P("residual", k::wide_read_norm(q, d.S, b.attn_read, b.attn_norm, d.x, D, eps));
        }
        if (moe) {
            P("router", b.gate_down.gemv(q, d.r, d.gz));
            P("router", k::router_topk(q, d.gz, b.router_bias, cfg.routed_scale, d.ids, d.gw, d.host_ids, d.host_w, {}, b.slot_table, d.slots));
        }
        if (b.spec.mixer == MixerKind::GDP) {
            P("gdp gemv", b.gdp_proj.gemv(q, d.x, d.proj));
            P("gdp core", k::gdp_decode<NHG>(q, d.proj, b.gdp_state, b.gdp_conv, b.gdp_small, d.mix));
            P("gdp gemv", b.gdp_wo.gemv(q, d.mix, d.u));
        } else {
            P("attn gemv", b.attn_qkvi.gemv(q, d.x, d.proj));
            const k::KvView kvv = d.kv.view(d.kvseq.table(), b.kv_layer);
            P("attn core", k::attn_store_kv<NHA>(q, d.proj, b.idx_kn_w, b.idx_kn_b, cfg.dsa_norm_eps, kvv, d.mqs->n, d.wi));
            if (sparse) {
                P("attn core", k::layernorm(q, d.x, b.idx_qn_w, b.idx_qn_b, d.xn, D, cfg.dsa_norm_eps));
                P("attn gemv", b.idx_wq_b.gemv(q, d.xn, d.qi));
            }
            P("attn core", k::sparse_mqa_decode<NHA>(q, d.proj, d.qi, d.wi, kvv, ngrid, *d.mqs, d.mix));
            P("attn gemv", b.attn_wo.gemv(q, d.mix, d.u));
        }
        AR(d.u, D);
        if (b.spec.ffn == FfnKind::None) {
            write_then_next(b.attn_write, nullptr, bi);
            continue;
        }
        P("residual", k::wide_write_read(q, d.S, b.attn_write, d.u, nullptr, b.ffn_read, b.ffn_norm, d.h, false, {}, nullptr, nullptr, D, eps));
        if (b.spec.ffn == FfnKind::Dense) {
            P("dense ffn", b.ffn_w1.gemv(q, d.h, d.t));
            P("act", k::clamped_relu2_inplace(q, d.t, b.ffn_hidden, cfg.act_clamp));
            P("dense ffn", b.ffn_w2.gemv(q, d.t, d.u));
            AR(d.u, D);
            write_then_next(b.ffn_write, nullptr, bi);
        } else {
            P("shared expert", b.sh_w1.gemv(q, d.h, d.t));
            P("act", k::clamped_relu2_inplace(q, d.t, b.ffn_hidden, cfg.act_clamp));
            P("shared expert", b.sh_w2.gemv(q, d.t, d.u));
            P("routed experts", k::expert_up_mxfp4_v3<16, 3>(q, d.slots, cfg.experts_per_tok, d.gz + 512, d.eh));
            P("routed experts", k::expert_down_mxfp4_v2<4>(q, d.slots, cfg.experts_per_tok, d.eh, d.gw, d.u + D));
            AR(d.u, kRed);
            P("routed experts", k::rmsnorm(q, d.u + D, b.routed_norm, d.yn768, 768, eps));
            P("routed experts", b.latent_up.gemv(q, d.yn768, d.u2));
            write_then_next(b.ffn_write, d.u2, bi);
        }
    }
    if (red > k::tp::kMaxCalls) throw std::runtime_error("tp: too many all-reduces per token");
    P("lm head", lm[g].gemv(q, d.x, d.logits));
    P("lm head", k::argmax_key(q, d.logits, cfg.vocab / 2, g * (cfg.vocab / 2), d.argmax_part, key_host + g * 8));
}

int32_t TpEngine::step(int32_t token, std::vector<float>* logits_out) {
    Impl& m = *p_;
    namespace sexp = sycl::ext::oneapi::experimental;
    if (m.pos >= m.opt.ctx) throw std::runtime_error("context full");
    const int n = m.pos + 1;
    for (int g = 0; g < 2; ++g) m.dv[g].kvseq.ensure(m.dv[g].kv, n);
    *m.tok_host = token;
    *m.n_host = n;
    *m.epoch_host = ++m.epoch;
    const bool use_graph = m.opt.graphs && !m.opt.profile;
    const int ngrid = use_graph ? m.grid_bucket(n) : n;
    std::vector<std::pair<const char*, sycl::event>> evs;
    sycl::event done[2];
    if (use_graph) {
        auto it = m.graphs.find(ngrid);
        if (it == m.graphs.end()) {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<sexp::command_graph<sexp::graph_state::executable>> arr;
            for (int g = 0; g < 2; ++g) {
                sycl::queue& q = *m.dv[g].q;
                sexp::command_graph<sexp::graph_state::modifiable> gr(q.get_context(), q.get_device());
                gr.begin_recording(q);
                m.submit(g, ngrid, nullptr);
                gr.end_recording(q);
                arr.push_back(gr.finalize());
            }
            if (m.opt.verbose)
                std::fprintf(stderr, "[tp] recorded token graphs for attention grid %d in %.1f ms\n", ngrid,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            it = m.graphs.emplace(ngrid, std::move(arr)).first;
        }
        for (int g = 0; g < 2; ++g) done[g] = m.dv[g].q->ext_oneapi_graph(it->second[size_t(g)]);
    } else {
        for (int g = 0; g < 2; ++g) {
            m.submit(g, ngrid, m.opt.profile ? &evs : nullptr);
            done[g] = m.dv[g].q->ext_oneapi_submit_barrier();
        }
    }
    done[0].wait();
    done[1].wait();
    if (*m.err_host) {
        *m.err_host = 0;
        if (++m.timeouts <= 3) std::fprintf(stderr, "[tp] WARNING: all-reduce timed out (token %d)\n", m.pos);
    }
    const uint64_t key = std::max(m.key_host[0], m.key_host[8]);
    if (logits_out) {
        const size_t vh = size_t(m.cfg.vocab / 2);
        logits_out->resize(2 * vh);
        m.dv[0].q->memcpy(logits_out->data(), m.dv[0].logits, vh * 4);
        m.dv[1].q->memcpy(logits_out->data() + vh, m.dv[1].logits, vh * 4);
        m.dv[0].q->wait();
        m.dv[1].q->wait();
    }
    if (m.opt.profile) {
        for (auto& [cat, e] : evs) {
            const double us = double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                     e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
            auto& s = m.prof[cat];
            s.first += us;
            s.second += 1;
        }
        ++m.prof_steps;
    }
    ++m.pos;
    return k::argmax_key_index(key);
}

int32_t TpEngine::prefill(const std::vector<int32_t>& toks, std::vector<float>* logits_out) {
    int32_t next = 0;
    for (size_t i = 0; i < toks.size(); ++i) next = step(toks[i], i + 1 == toks.size() ? logits_out : nullptr);
    return next;
}

void TpEngine::print_profile() const {
    const Impl& m = *p_;
    if (!m.prof_steps) return;
    double tot = 0;
    for (auto& [c, s] : m.prof) tot += s.first;
    std::fprintf(stderr, "[tp profile] %d tokens, device time per token summed over both GPUs (spin time in allreduce):\n", m.prof_steps);
    for (auto& [c, s] : m.prof)
        std::fprintf(stderr, "  %-16s %8.1f us  (%5.1f launches)\n", c.c_str(), s.first / m.prof_steps, double(s.second) / m.prof_steps);
    std::fprintf(stderr, "  %-16s %8.1f us\n", "total", tot / m.prof_steps);
}

}  // namespace nemo
