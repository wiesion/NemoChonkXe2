// Decode engine (Phases 3-4): BF16 dense weights, 1..N GPUs with a layer split,
// routed experts in pinned host memory with a per-GPU static VRAM expert cache.
// Batch 1, one token per forward; the prompt is fed token by token.
//
// Multi-GPU: blocks are split into contiguous ranges (byte-balanced, counting each
// GPU's own experts at full coverage); the LM head lives on the last GPU. The wide
// residual (3 x 3072 FP32) is handed over through pinned host memory once per GPU
// boundary per token. All queues must be in-order and share one context.
#pragma once

#include <sycl/sycl.hpp>

#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "vision/image.hpp"
#include <vector>

#include "model/catalog.hpp"
#include "model/config.hpp"
#include "model/safetensors.hpp"
#include "runtime/expert_store.hpp"

namespace nemo {

namespace cpu {
class ThreadPool;
}
struct Mat;
class TpEngine;
class SsdTier;

struct EngineOptions {
    int ctx = 8192;             // KV capacity (tokens)
    double cache_gb = -1.0;     // per-GPU VRAM expert cache; < 0 = auto (fill free VRAM minus reserve)
    double reserve_gb = 1.0;
    double vram_gb = 0;         // > 0: treat every GPU as having at most this much VRAM (simulate smaller cards)
    std::string expert_profile;
    bool vision = false;         // load the vision tower (on GPU0) for image input
    bool vision_w8 = false;      // vision weights W8 + int8 activations (1.88 GB; ~3% token error) instead of BF16 (3.34 GB)  // usage profile file: read for cache placement, updated by save_expert_profile()    // per-GPU VRAM kept free in auto mode
    int split = -1;             // first block on GPU1 (2 GPUs); < 0 = auto
    int load_threads = 8;
    bool w8 = true;             // W8 repack (int8 + FP16 scale per 32) of GDP/attention/shared/dense/LM head; --bf16 turns it off
    bool fp8_ref = false;       // CALIBRATION: emulate the reference FP8 path (E4M3 weights with checkpoint qscale +
                                //   dynamic per-32 E4M3 activations on attention/indexer-q/shared/dense), else BF16
    bool alias_cache = false;   // BENCHMARK ONLY: misses read a cached VRAM slot (wrong output, 100%-hit timing)
    bool verbose = true;
    int prefill_chunk = 1024;   // batched prefill chunk (tokens); 0 = feed the prompt token by token. Needs w8.
    bool graphs = true;         // record each token's forward as SYCL graphs (one per GPU segment, per attention bucket)
    bool profile = false;       // collect per-kernel device times (queues need enable_profiling)
    int mtp = 0;                // MTP speculative decoding depth (0 = off, 1..3); needs w8 + batched prefill
    bool tp = false;            // 2 GPUs: tensor-parallel decode (TpEngine) instead of the layer split
    double kv_gb = 0;           // sessions > 1: KV pool budget over all GPUs (GB); 0 = sessions x ctx (single: ctx)
    double mtp_cache_frac = 0.25; // below full coverage: share of the MTP layer's 512 experts kept in VRAM (drafts skip the rest)
    bool static_cache = false;  // no dynamic expert-cache swaps (reproducible numerics below 100% coverage)
    bool full_vram = false;     // every routed expert in VRAM, no pinned host copy; throws if they don't fit
    double ssd_ram_gb = 0;      // > 0: experts stay on the SSD, with a pinned RAM cache of this size (hosts with little RAM); no MTP / --tp
    int ssd_threads = 16;       // concurrent SSD reads (512 KiB each)
    int sessions = 1;           // concurrent sessions (GDP state slots, KV page tables); > 1 needs W8 + batched prefill, no MTP
};

struct SpecStats {
    long rounds = 0, drafted = 0, accepted = 0, emitted = 0;
    double ms_draft = 0, ms_verify = 0;
    long depth_hist[3] = {0, 0, 0};
};

// Per-row sampling request for multi-session batches: rows with temperature > 0 get their
// candidate tokens (p >= pfloor x p_max, at most kSampleCap) for host-side sampling.
struct RowSampling {
    float temperature = 0.f;
    float pfloor = 1e-4f;
};

class Engine {
public:
    static constexpr int kSampleCap = 2048;
    Engine(const std::vector<sycl::queue*>& queues, const std::string& model_dir, const EngineOptions& opt);
    ~Engine();

    // Runs one token at position pos() and returns the greedy next token.
    int32_t step(int32_t token, std::vector<float>* logits_out = nullptr);
    // Feeds tokens at pos().. (batched chunks if enabled) and returns the greedy next token
    // after the last one; logits_out (if given) receives the last token's logits.
    int32_t prefill(const std::vector<int32_t>& toks, std::vector<float>* logits_out = nullptr);
    // Vision: encodes one preprocessed image into rows of image-token embeddings (kept on GPU0).
    // The next prefill() feeds them, in order, in place of the image-token embeddings.
    // Returns the number of rows (= image tokens) and the device time in ms via *ms.
    int encode_image(const vision::ImageInput& img, double* ms = nullptr);
    // MTP speculative round (opt.mtp > 0, after prefill): tn is the token at pos() not yet run
    // through the trunk (the last token returned by prefill or by the previous round). Drafts
    // opt.mtp tokens with the MTP head, verifies [tn, drafts] in one batched trunk pass, and
    // returns the newly decided tokens (accepted drafts + the trunk's next token; the last
    // element is the next round's tn). Greedy acceptance.
    std::vector<int32_t> spec_round(int32_t tn);
    // Multi-session MTP (sessions > 1): one speculative round for session s, which must not be in
    // a micro-batch in flight. Every session keeps the batch convention between rounds: MTP KV
    // filled up to pos-2, carry = trunk hidden of pos-1 (filled by every forward, saved in GDP
    // checkpoints). spec_propose drafts with the MTP head (adaptive depth) and verifies [tn,
    // drafts] with batch-row numerics (the same tokens as batched decode); samp (optional) asks
    // for per-row candidates (spec_candidates). spec_commit(acc, next) keeps tn + acc drafts:
    // GDP rollback, MTP KV fill, carry, position.
    bool mtp_enabled() const { return mtp_ != nullptr; }
    struct SpecProposal {
        std::vector<int32_t> drafts;  // D tokens
        std::vector<int32_t> vfy;     // D + 1 greedy trunk tokens (after tn, after each draft)
    };
    SpecProposal spec_propose(int s, int32_t tn, const RowSampling* samp = nullptr);
    int spec_candidates(int row, const int32_t*& idx, const float*& val) const;
    // Pipelined MTP for two sessions: each micro-batch carries one session's verify rows [tn,
    // drafts] (batch-row numerics, GDP snapshots per micro-batch). spec_draft runs the MTP chain
    // for session s (blocks until the last GPU is done with earlier work); mb_submit_spec enqueues
    // the verify; after mb_wait(mb) (greedy token per row, candidates via mb_candidates),
    // spec_commit_mb keeps tn + acc drafts without waiting.
    std::vector<int32_t> spec_draft(int s, int32_t tn);
    void mb_submit_spec(int mb, int s, int32_t tn, const std::vector<int32_t>& drafts, const RowSampling* samp = nullptr);
    void spec_commit_mb(int mb, int acc);
    bool mb_is_spec(int mb) const { return mbspec_[mb].on; }
    // Piecewise prefill-only micro-batch: set_mb_pieces(n) before mb_submit splits the next one
    // into ~n layer ranges; mb_submit enqueues the first, mb_continue the next one (a decode
    // micro-batch can be enqueued in between, so it does not wait for the whole prefill).
    void set_mb_pieces(int n) { pieces_req_ = n; }
    int mb_pieces_left(int mb) const { return mb_M_[mb] ? int(mbpc_[mb].ranges.size()) - mbpc_[mb].next : 0; }
    void mb_continue(int mb);
    int moe_layers_on(int dev) const;
    void spec_commit(int acc);
    void spec_reset(int s);  // a new request on session s: fresh adaptive-depth state (reproducible per request)
    // Multi-session: step/prefill/spec_round act on the selected session (default 0).
    void select_session(int s);
    int session_pos(int s) const;
    // One batched forward that decodes one token for each listed session (distinct sessions);
    // returns the greedy next token per row.
    std::vector<int32_t> decode_batch(const std::vector<int>& sess, const std::vector<int32_t>& toks);
    // Asynchronous micro-batches (mb 0/1; two in flight pipeline across the 2-GPU layer split).
    int kv_pages_total() const;  // pool size in 64-token pages (same on every GPU)
    int kv_free_pages() const;
    int kv_session_pages(int s) const;
    static int kv_pages_for(int rows) { return (rows + 63) / 64; }
    void release_session(int s);  // frees the session's KV pages, zeroes its GDP slot, position 0
    // Prefix caching: GDP state snapshots (one pinned host buffer per session, allocated on first
    // use, 28 MB each) and rewinding a session to an earlier position (KV pages beyond it freed;
    // the GDP state must be restored to that position by the caller, from a snapshot).
    // Prefix cache: KV page sharing and GDP checkpoints in caller-owned pinned buffers.
    int kv_devices() const;                                          // GPUs holding KV pages
    std::vector<int32_t> kv_page_ids(int s, int dev) const;          // the session's pages on KV GPU `dev`
    void kv_retain(int dev, int32_t page);
    void kv_release(int dev, int32_t page);
    // Empty session -> shared full pages (rows / 64 per KV GPU) plus, when rows is not a multiple of
    // 64, a private copy of `partial` (one page per KV GPU) for the last block; position = rows.
    void kv_fork(int s, const std::vector<std::vector<int32_t>>& pages, int rows, const std::vector<int32_t>* partial = nullptr);
    // Swap-to-host preemption: the session's KV pages (rows of position 0..pos) and GDP state (+ MTP
    // carry) go to pinned host memory, the session is released; swap_in restores it exactly into an
    // empty session (any slot). Copies are ordered on the GPU queues; swap_in waits and frees.
    struct SwapImage {
        int rows = 0;
        std::vector<uint8_t*> kv;  // per KV GPU: pages back to back
        float* gdp = nullptr;
        size_t bytes = 0;
    };
    SwapImage swap_out(int s);
    void swap_in(int s, SwapImage& im);
    void swap_free(SwapImage& im);
    size_t swap_bytes(int rows) const;
    size_t gdp_state_floats() const;                                 // one checkpoint (all GDP layers)
    float* alloc_pinned_floats(size_t n);
    void free_pinned(void* p);
    std::vector<sycl::event> gdp_save(int s, float* host);           // enqueued after the session's queued work
    void gdp_load(int s, const float* host);
    void gdp_snapshot(int s);
    void gdp_restore(int s);
    void set_session_pos(int s, int n);
    // A micro-batch may carry prefill chunks of several sessions (rows after the decode rows, one
    // part per session; positions continue after any chunk of it still in flight in the other
    // micro-batch). mb_wait returns one token per decode row, then per part the token after its last row.
    struct PrefillPart {
        int sess = -1;
        const std::vector<int32_t>* toks = nullptr;
        // GDP checkpoints inside the part: (rows r, pinned buffer): the session's GDP state after
        // its first r rows (r ascending, 1..size) is copied into the buffer during the forward
        // (layout as gdp_save); complete when mb_event(mb) is.
        std::vector<std::pair<int, float*>> saves;
    };
    sycl::event mb_event(int mb) const { return mb_done_[mb]; }
    void mb_submit(int mb, const std::vector<int>& sess, const std::vector<int32_t>& toks, const std::vector<PrefillPart>& pf,
                   const std::vector<RowSampling>* samp = nullptr);
    void mb_submit(int mb, const std::vector<int>& sess, const std::vector<int32_t>& toks, int pf_sess = -1,
                   const std::vector<int32_t>* pf_toks = nullptr, const std::vector<RowSampling>* samp = nullptr);
    // After mb_wait(mb): sampling candidates of result row `row` (token ids, logits); valid until the
    // next mb_submit(mb). Returns the count (0 for greedy rows).
    int mb_candidates(int mb, int row, const int32_t*& idx, const float*& val) const;
    std::vector<int32_t> mb_wait(int mb);
    void batch_logits(int row, std::vector<float>& out) const;  // logits of the last decode_batch (micro-batch 0)  // logits of row `row` of the last decode_batch
    void clear_profile();
    const SpecStats& spec_stats() const { return spec_; }
    int pos() const { return pos_; }
    void reset();
    void print_profile() const;

    const ModelConfig& config() const { return cfg_; }
    const EngineOptions& options() const { return opt_; }
    int gpus() const { return int(devs_.size()); }
    // Multi-session: dynamic expert-cache update from the router tallies of all sessions. Call with
    // no micro-batch in flight, every cache_window() batched steps.
    bool dynamic_cache() const { return dyn_cache_; }
    // prefill rows per micro-batch that still take the per-token expert kernels + CPU misses (0: no CPU path)
    int cpu_prefill_rows() const { return bmiss_[0] ? kCpuPfRows : 0; }
    int cache_window() const { return kDynWindow; }
    void cache_update();
    double expert_cache_coverage() const { return cache_coverage_; }
    // Adds this run's router usage to the expert profile, writes it (if opt.expert_profile is set)
    // and returns this run's trunk expert-cache hit rate.
    double save_expert_profile();
    long cache_swaps() const { return dyn_swaps_; }
    std::string cpu_miss_report() const;  // empty when the CPU cold-expert path is off

    struct Block;  // public so file-local helpers can take them
    struct Dev;
    static constexpr int kStageMinRows = 256;  // stage uncached experts only for chunks this big (else zero-copy)

private:
    struct GraphSet;
    struct Segment {
        int dev, b0, b1;  // blocks [b0, b1) on GPU dev
    };
    void plan_split();
    void load_weights();
    void build_expert_tables();
    void load_expert_profile();
    void cache_maintain(bool count_hits = true, bool force = false);
    void cache_poll(bool block);
    void upload_tables(Dev& d, Block& b, bool final_);
    int kDynWindow = 16, kDynMaxSwaps = 256;  // tokens between cache updates, swaps per update per GPU (env NEMO_DYN_WINDOW/SWAPS)
    static constexpr float kDynDecay = 0.9f, kDynHysteresis = 1.5f;
    float kDynPromptWindows = 4;  // env NEMO_DYN_PROMPT
    bool dyn_cache_ = false;
    bool fork_ = false;  // decode: routed experts on a side queue (NEMO_FORK=1; no gain measured)
    int dyn_last_pos_ = 0;
    uint64_t dyn_hit_ = 0, dyn_tot_ = 0;
    long dyn_swaps_ = 0;
    std::vector<uint64_t> prof_counts_;  // [moe ordinal][512] accumulated router usage
    void build_segments();
    void kv_ensure(int rows);  // pages for rows [0, rows) of the session on every GPU
    int grid_bucket(int n) const;
    GraphSet& graphs_for(int ngrid);
    void submit_segment(int si, int ngrid, std::vector<std::pair<const char*, sycl::event>>* evs);
    void prefill_segment(int si, int M, int base_pos, int buf, std::vector<std::pair<const char*, sycl::event>>* evs);
    bool prefill_enabled() const { return opt_.prefill_chunk > 0 && opt_.w8 && !opt_.fp8_ref; }
    using EvList = std::vector<std::pair<const char*, sycl::event>>;
    void mm(Dev& d, const Mat& m, const Mat* alt, const float* x, int M, float* y, int ldy, const char* cat, EvList* evs);
    void mm_rows(Dev& d, const Mat& m, const Mat* alt, const float* x, int M, float* y, int ldy, const char* cat, EvList* evs, bool batch);
    void attn_chunk(Block& b, Dev& d, int M, int base_pos, const int32_t* pn, EvList* evs);  // pX -> pMix (all M rows)
    void moe_chunk(Block& b, Dev& d, int M, EvList* evs);                                   // pGz/pIds/pGw -> pU2
    // MTP KV rows only (embed + concat norm + mtp_linear + attention K/V/indexer-K store): row j
    // = hidden H[j] and token tok_host[j]; positions either per row (rown/rsess device arrays, n
    // = position + 1) or p0.. of the selected session (n from pn, pinned).
    void mtp_fill(Dev& d, int M, const float* H, const int32_t* tok_host, const int32_t* rown, const int32_t* rsess, const int32_t* pn,
                  EvList* evs);
    float* mtp_carry(int s) const;  // trunk hidden of the session's position pos-1 (last GPU)
    int spec_depth(const double* p, long rounds, const double* cost);
    void mtp_forward(Dev& d, int M, int p0, const float* H, const int32_t* tok_host, bool logits, EvList* evs,
                     const int32_t* pn = nullptr);
    void run_chunk(int M, int base, int buf, int mode);  // all segments for one chunk (mode: 0 prefill, 1 verify)
    std::vector<float> tensor_f32(const std::string& name) const;
    std::vector<uint16_t> tensor_bf16(const std::string& name) const;
    std::vector<uint16_t> tensor_q(const std::string& name) const;  // tensor_bf16, FP8-rounded with its qscale if fp8_ref
    std::vector<uint16_t> concat_rows(const std::vector<std::string>& names, int K, bool q = false) const;

    std::unique_ptr<TpEngine> tp_;  // opt.tp: all calls are forwarded
    std::vector<std::unique_ptr<Dev>> devs_;
    std::string dir_;
    EngineOptions opt_;
    ModelConfig cfg_;
    Checkpoint ck_;
    Catalog cat_;
    std::unique_ptr<ExpertStore> store_;
    std::unique_ptr<SsdTier> ssd_;  // --ssd-ram-gb: expert addresses are ids into this cache, never dereferenced
    void ssd_stage(Block& b, Dev& d, const int32_t* ids, int rows, int& taken);
    std::vector<int> dyn_pins_;     // experts pinned in the RAM cache while a dynamic-cache update copies them
    std::vector<std::unique_ptr<Block>> blocks_;
    std::vector<int> block_dev_;
    int vision_dev_ = 0;          // GPU of the vision tower (layout planner)
    std::vector<double> plan_fixed_;  // planned bytes per GPU before the expert cache (for the calibration log)
    int64_t kv_pool_pages() const;
    double layout_workspace_bytes() const;  // per-GPU buffers outside weights/KV/state (planner estimate)
    double cache_coverage_ = 0;

    uint16_t* embed_host_ = nullptr;  // pinned host, shared context
    float* handoff_host_ = nullptr;   // pinned host [3][3072] (decode handoff)
    int32_t* tok_host_ = nullptr;
    int32_t* next_host_ = nullptr;
    int32_t* n_host_ = nullptr;       // pinned: cached rows incl. the current token, copied to each GPU per token
    std::vector<Segment> segments_;
    std::map<int, std::unique_ptr<GraphSet>> graphs_;  // by attention grid bound
    int32_t* ptok_host_[2] = {};      // pinned [prefill_chunk] tokens per chunk (double-buffered)
    int32_t* pn_host_[2] = {};        // pinned [prefill_chunk] n (= pos + 1) per chunk token
    float* pf_handoff_[2] = {};       // pinned [prefill_chunk][3][3072] prefill handoff
    std::map<std::string, std::pair<double, size_t>> pf_prof_;
    int pf_prof_tokens_ = 0;
    bool pf_sync_debug_ = false;
    bool pf_pertoken_experts_ = false;  // NEMO_PF_PERTOKEN_EXPERTS: old per-token expert loop (A/B)  // NEMO_PF_SYNC: wait + print after every prefill block
    float readout_[3] = {};
    float* final_norm_dev_ = nullptr;   // on the last GPU
    std::unique_ptr<Mat> lm_head_;  // on the last GPU
    struct Vision;
    std::unique_ptr<Vision> vis_;
    float* img_emb_ = nullptr;     // GPU0 [rows][3072] from encode_image
    int img_rows_ = 0, img_next_ = 0;
    int32_t* img_row_host_[2] = {};  // pinned [prefill_chunk]: image row per chunk token (-1 = text)
    void load_vision();
    int pos_ = 0;
    int cur_ = 0;                         // selected session
    std::vector<int> sess_pos_;           // positions of all sessions (sessions > 1; cur_'s entry is stale, pos_ is live)
 int mb_M_[2] = {0, 0};
    float* samp_host_[2] = {nullptr, nullptr};  // pinned [2][rows]: temperature, pfloor
    int32_t *cand_idx_[2] = {nullptr, nullptr}, *cand_n_[2] = {nullptr, nullptr};
    float* cand_val_[2] = {nullptr, nullptr};
    int samp_rows_ = 0;
    bool mb_samp_[2] = {false, false};
    std::vector<std::pair<int, int>> mb_pf_[2];  // in-flight prefill parts per micro-batch: (session, rows)
    int mix_md_ = 0, mix_m_ = 0;
    struct MixPart {
        int sess, rows;
        std::vector<std::pair<int, float*>> saves;
    };
    std::vector<MixPart> mix_pf_;  // prefill parts of the batch being enqueued
    int mb_pf_pending(int s, int mb) const;
    sycl::event mb_done_[2];
    std::vector<int> mb_sess_[2];
    struct MbPieces {
        std::vector<std::array<int, 3>> ranges;  // (segment, b0, b1)
        int next = 0;
        int md = 0, m = 0, er = 0, nmax = 0;
        std::vector<MixPart> pf;
        sycl::event prev;
    };
    MbPieces mbpc_[2];
    int pieces_req_ = 0;
    int pf_b0_ = -1, pf_b1_ = -1;         // prefill_segment block range override (piecewise micro-batch)
    void mb_enqueue_pieces(int mb, int upto);
    int batch_nmax_ = 0;                  // decode_batch: largest n of the rows
    int32_t *rown_host_[2] = {}, *rsess_host_[2] = {}, *bnext_host_ = nullptr;  // pinned batch metadata / results
    // MTP
    std::unique_ptr<Block> mtp_;                 // on the last GPU
    std::unique_ptr<Mat> mtp_linear_;
    float *mtp_norm_e_ = nullptr, *mtp_norm_h_ = nullptr, *mtp_norm_ = nullptr;
    int chunk_mode_ = 0;                         // 1 = verify pass (all-row logits, GDP snapshots, no MTP fill)
    int32_t* mtp_tok_host_ = nullptr;            // pinned [P] MTP input tokens
    int32_t* mtp_pn_host_ = nullptr;             // pinned [P] MTP attention n per row
    int32_t* mtp_next_host_ = nullptr;           // pinned [1]
    int32_t* vfy_host_ = nullptr;                // pinned [8] verify argmax per row
    std::vector<int32_t> pend_tok_;              // MTP pending positions: tokens except the last (= next tn)
    int pend_p0_ = 0, pend_m_ = 0;               // first pending position, pending rows (hidden in mtpH)
    SpecStats spec_;
    struct SessSpec {
        double p[3] = {0.7, 0.6, 0.6};
        long rounds = 0;
    };
    std::vector<SessSpec> sess_spec_;            // multi-session MTP: adaptive depth per session (no timing)
    int spec_n_ = 0, spec_D_ = 0;                 // open multi-session round: position of tn, depth
    std::vector<int32_t> spec_drafts_;
    double spec_t0_ = 0, spec_t1_ = 0;
    bool spec_samp_ = false;
    struct MbSpec {
        bool on = false;
        int s = 0, n = 0, D = 0;
        std::vector<int32_t> drafts;
    };
    MbSpec mbspec_[2];
    bool spec_req_ = false;                       // mb_submit call made by mb_submit_spec
    bool mix_spec_ = false;                       // the batch being enqueued is a verify micro-batch
    int32_t* cfill_host_[2] = {nullptr, nullptr}; // pinned per micro-batch: MTP fill rows of spec_commit_mb
    uint8_t* mtp_dummy_ = nullptr;                // zero expert (VRAM) for skipped draft experts
    bool vmiss_ = false;                          // verify pass on the batched CPU miss path
    bool batch_numerics_ = false;                 // verify rows take the batch-row GEMMs (multi-session MTP)
    int32_t* mfill_host_[2] = {nullptr, nullptr}; // pinned per micro-batch: MTP fill rows (n, session, tokens, gather codes)
    double spec_p_[3] = {0.7, 0.6, 0.6};  // running conditional acceptance per draft depth
    double spec_cost_[3] = {0, 0, 0};     // running round cost (ms) per depth
    bool mtp_hidden_unit_ = false, mtp_chain_pre_ = false;  // A/B: NEMO_MTP_H_UNIT, NEMO_MTP_CHAIN_PRE
    float* mtp_ones_ = nullptr;
    std::map<std::string, std::pair<double, size_t>> prof_;
    int prof_steps_ = 0;
    // CPU cold-expert path (decode with < 100% VRAM coverage): the router hands each layer's
    // uncached experts (tagged slot-table entries) to cpu_miss_worker through pinned memory; the
    // GPU joins the CPU result in rmsnorm_join. NEMO_NO_CPU_MISS turns it off (zero-copy misses).
    bool cpu_miss_ = false;
    int n_moe_ = 0;
    int32_t* seq_host_ = nullptr;     // pinned: token sequence number, copied to each GPU per token
    int32_t *miss_ready_ = nullptr, *miss_done_ = nullptr, *miss_err_ = nullptr;  // pinned [L], [L], [1]
    uint64_t* miss_slots_ = nullptr;  // pinned [L][16] tagged slot pointers
    float *miss_w_ = nullptr, *miss_z_ = nullptr, *miss_y_ = nullptr;  // pinned [L][16], [L][768], [L][768]
    std::unique_ptr<cpu::ThreadPool> miss_pool_;
    std::thread miss_thread_;
    std::mutex miss_mu_;
    std::condition_variable miss_cv_;
    int32_t miss_job_ = 0, miss_fin_ = 0;
    bool miss_stop_ = false;
    std::vector<float> miss_scratch_;
    long miss_experts_ = 0, miss_tokens_ = 0, miss_timeouts_ = 0;
    double miss_cpu_ms_ = 0;
    void cpu_miss_worker();
    // Batched CPU miss path (multi-session decode rows), one per micro-batch buffer: the router
    // mirrors each row's tagged experts; the worker reads every missed expert once for all its rows.
    struct BatchMiss {
        int rows = 0;
        int32_t *ready = nullptr, *done = nullptr, *seq_host = nullptr;  // pinned: [moe][rows][16], [moe][16], [16]
        uint64_t* slots = nullptr;                                       // pinned [moe][rows][16]
        float *w = nullptr, *z = nullptr, *y = nullptr;                  // pinned [moe][rows][16], [moe][rows][768] x2
        std::unique_ptr<cpu::ThreadPool> pool;
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        int32_t job = 0, fin = 0;
        int job_rows = 0;
        bool stop = false;
        std::vector<float> scratch;
        long experts = 0, steps = 0;
        double ms = 0;
    };
    std::unique_ptr<BatchMiss> bmiss_[2];
    bool bmiss_job_[2] = {false, false};
    int mix_buf_ = 0;
    std::vector<float*> snap_host_;  // per session: pinned GDP snapshot (all GDP layers: state | conv)
    int exp_rows_ = 0;                    // mixed batch: rows on the per-token expert kernels
    static constexpr int kCpuPfRows = 64;  // prefill rows that may join the CPU miss path
    void batch_miss_worker(int mb);
};

}  // namespace nemo
