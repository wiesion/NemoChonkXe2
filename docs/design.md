# Engine design

The engine is C++20 + SYCL (Intel oneAPI `icpx`, Level Zero backend) with ESIMD kernels compiled
ahead of time for Battlemage (`bmg-g21`, `bmg-g31`). There is no Python, PyTorch, oneDNN or OpenCL
on the runtime path. Model math is in [architecture.md](architecture.md); measurements are in
[benchmarks.md](benchmarks.md).

## Memory policy

The model has 47.9 GB of routed MXFP4 experts plus ~4.6 GB of dense weights (W8). No single Arc
card holds it, so the default is **hybrid offload on any GPU count**:

- All routed experts live in **pinned host RAM** (`malloc_host`, loaded with `pread`, no
  mmap-then-copy). 64 GB of host RAM is the minimum, 96–128 GB recommended; with less, see
  [Experts on the SSD](#experts-on-the-ssd).
- VRAM holds the dense trunk (W8), the vision tower, the MTP dense part, the KV pool, GDP state and
  workspaces.
- **The KV pool is reserved before the expert cache** (default: 1/8 of all VRAM, `--kv-gb`), so long
  context is never squeezed out by experts. Whatever VRAM remains becomes the **expert cache**.
- `--full-vram` (opt-in) places every expert (trunk + MTP) in VRAM across the GPUs and aborts with a
  budget report if that doesn't fit. Experts are streamed from disk into VRAM through one small
  pinned staging buffer per reader thread, so there is no host copy, not even while loading.

### Uncached experts

Three ways to serve an expert that is not in VRAM:

1. **GPU zero-copy** read of pinned host memory (~13 GB/s on a Gen4 x8 link).
2. **PCIe DMA** into VRAM staging slabs.
3. **CPU compute** (AVX-512 or AVX2 MXFP4 kernels): only the 768-float latent goes to the host.

All three read the same host DRAM, so their combined bandwidth is capped by it. The CPU path alone
saturates it, so it is the default for decode misses. The router writes tagged expert IDs to
pinned memory; a host worker computes the missed experts and the GPU joins the results with
uncached polling loads (SYCL atomics on host memory are not coherent on BMG; see
`tools/nemo_hostsync.cpp`). Because of the shortcut MoE, the CPU work starts before the mixer runs.

Prefill (many rows per expert) stages each layer's uncached experts into two VRAM slabs by bulk DMA,
double-buffered against compute. On small cards the slabs shrink to the VRAM budget and the rest of a
layer is read zero-copy.

The AVX2 kernels follow the operation order of the AVX-512 ones, so both give bit-identical results
(`nemo_cpubench` checks this). `NEMO_CPU_ISA=avx2|none` forces a lower level for tests.

### Experts on the SSD

`--ssd-ram-gb G` (opt-in, `src/runtime/ssd_tier.*`) is for hosts that can't pin 47.9 GB. The model files
are the full expert set and a RAM cache of G GB (LFU with aging, warmed from the usage profile) holds
the most used experts.

- Each expert keeps a unique address in a reserved, inaccessible range, so pointer tables and the
  router's tagged IDs work unchanged. Only the CPU workers resolve these addresses.
- **Decode:** the worker takes the missed experts from the RAM cache, or reads them with `O_DIRECT`
  (512 KiB requests, 16 threads), then computes them as usual.
- **Prefill:** after a layer's router, the host reads back the picks and streams just the uncached
  experts the chunk uses into one VRAM slab. If they don't fit, the chunk is split into row groups,
  which re-reads experts, so the slab gets most of the free VRAM.
- The dynamic VRAM cache only promotes experts that are already in RAM.
- Not available with `--tp` or `--full-vram`; MTP is off. Token embeddings (1.6 GB) are still pinned.

### Expert cache

- Placement by a persisted usage profile (`build/expert-profile.bin`, written during runs).
- A dynamic decayed-LFU cache swaps up to 256 experts per 16 tokens asynchronously; router tallies
  aggregate over all sessions. `--static-cache` freezes it (exact seed reproducibility below 100%
  coverage: cached experts use FP16 products, the CPU path FP32).
- The MTP layer keeps only its hottest experts (`--mtp-cache-frac`, default 0.25 below full
  coverage); MTP drafts skip its uncached experts (the verify step decides every token, so outputs
  are unchanged).

## Multi-GPU layout

`src/engine/layout.hpp` (a pure function, tested in `tests/test_layout.cpp`) plans a layer split
over 1–4 GPUs, possibly of different models:

- contiguous block ranges, LM head on the last GPU, vision tower on whichever GPU it costs least;
- the plan must fit; then minimize the largest number of uncached experts on any GPU; then balance
  per-token time (bytes / card bandwidth);
- each GPU caches experts only for its own layers; one residual handoff per GPU boundary per token,
  through pinned host memory.

`--split B` overrides the boundary for two GPUs. `--vram-gb N` caps the VRAM used per GPU
(useful to simulate a smaller card on a bigger one).

`--tp` (two GPUs, experimental) is tensor-parallel decode for a single session: lower latency,
but no MTP, vision or batched prefill, and the KV is replicated.

## Kernels

All in `src/kernels/`, each checked against an FP64 reference on real weights
(`nemo_kbench`, `nemo_cpubench`), 0 bytes of register spills (`nemo_run --spills`).

| Kernel | Notes |
|---|---|
| W8 GEMV (`gemv_w8_esimd.hpp`) | int8 + FP16 scale per 32; 570–600 GB/s on a B70 (95–99% of peak) |
| BF16 GEMV | parity baseline (`--bf16`) |
| Multi-row GEMV (`gemv_mt_esimd.hpp`) | weights read once for up to 4–16 FP32 rows (MTP verify, small batches) |
| W8A8 GEMM (`gemm_w8a8_esimd.hpp`) | XMX int8 DPAS, 2D block loads; prefill and batched decode |
| MXFP4 expert FFN | fused dequant + up + activation + down, per-expert pointer table (VRAM slot or host pointer) |
| Grouped MoE (`moe_prefill.hpp`) | align rows by expert, int8 DPAS on exact 2·E2M1 values, deterministic combine |
| Router | sigmoid + biased top-10 + normalized weights; writes the CPU-miss queue |
| GDP decode / prefill | fused conv + SiLU + L2norm + decay + 3 delta steps + gated RMSNorm; prefill as a chunked WY form |
| Sparse MQA | indexer scan (FP8 keys), exact radix top-2048 (deterministic ties), split-K flash decode over paged FP8 KV |
| Vision | FP16 GEMM, XMX flash attention |

Decode is bandwidth-bound and uses XVE FMAs with wide block loads; DPAS (XMX) is used where rows ≥ 4.

### Dense W8 repack

The default repacks dense BF16 weights to W8 at load time. It halves dense reads per token and is
lossy, so it is gated on parity. Against BF16: top-1 agreement 98.8%, KL 1.5e-3. The reference's own
FP8 path (emulated with `--fp8-ref`) deviates by KL 8.6e-3, about 6x more.

## Decode path

- An in-order queue and per-token SYCL graphs (one per GPU segment and attention-length bucket).
  Launch overhead measured on BMG: 15.9 µs per kernel with out-of-order queues and events, 1.5 µs
  in order, 0.6 µs with graph replay.
- The residual write is fused with the next read; GDP projections that share an input are fused
  into one GEMV.
- **MTP speculative decoding** (depth 1–3, adaptive): drafts from the MTP head, verify with
  multi-row kernels, GDP state snapshots per verified token, rollback on rejection. On by default when
  the GPUs cache nearly all experts (≥ 56 GB total VRAM); it doesn't pay on one card.

## Prefill

Chunks of up to 1024 tokens: W8A8 XMX GEMMs, grouped MoE kernels (one weight load serves up to 4
row tiles of an expert), batched sparse attention (a chunk may straddle the 2048 dense/sparse
boundary), and a 3-phase GDP prefill (parallel prep, recurrence, parallel gated norm). On two GPUs,
GPU0 runs chunk c+1 while GPU1 runs chunk c.

## Multi-session serving

`nemo_serve` is a single process serving many sessions (an agent plus subagents) with continuous
batching.

### KV and state

- **Paged FP8 KV:** 64-row pages per GPU (each GPU holds the pages of its own attention layers),
  per-row E4M3 scales, ~5.2 KB per token for the trunk. Per-session device page tables; pages are
  refcounted for prefix sharing.
- **GDP state slots:** 28 MB per session, fixed size regardless of context length.

### Scheduler

`src/serve/scheduler.*`, one thread owns the engine.

- Each step is one micro-batch: one decode row per decoding session plus prefill parts of waiting
  prompts in the same forward, filling a token budget (as vLLM's chunked prefill does).
- Decode rows keep their own numerics, so a session's tokens don't depend on its batch
  neighbours (verified bit-identical).
- On two GPUs, two micro-batches are in flight: GPU0 runs one while GPU1 runs the other.
- **Admission** checks free KV pages. When pages run out, a long session (≥ 4096 tokens) is
  **swapped** to pinned host memory and resumes exactly; a short one is dropped and recomputed.
- **Below full expert coverage**, prefill steps are PCIe-bound (every chunk restages the uncached
  experts). Short prompts get a fast lane on the CPU-miss path. On one GPU, long prompts run as a
  piecewise prefill (one ~2-layer slice per decode step), so decoding sessions keep going. On two
  GPUs `--pcie-share` limits these steps' share of wall time.
- A session decoding alone runs MTP rounds.

### Prefix cache

- **Session-sticky:** a finished session stays resident (LRU); the next turn of an agent prefills
  only its new tokens.
- **Shared:** a tree of 64-token KV pages plus GDP checkpoints in pinned host memory
  (`--prefix-cache-gb`, default 4 GB). GDP is recurrent and can't be paged, so checkpoints are
  taken at prompt ends, at the end of a system prompt + tools, at divergence points and at the end of
  each response. A new request forks from the deepest matching checkpoint (copy-on-write pages plus a
  copied GDP state). Images are keyed by pixel hash.
- `GET /stats` reports hit counts.

### API

`/v1/chat/completions` (SSE streaming, `tools`/`tool_calls`, `reasoning_effort` low/high/max with
reasoning returned as `reasoning_content`, `response_format` json_schema, base64 `image_url`),
`/v1/completions`, `/v1/models`. The chat template is implemented in C++ (`src/serve/chat.cpp`) and
checked against the Jinja reference (`tests/chat/check_template.py`). Sampling: temperature, top_p,
min_p, top_k, seed (defaults T = 1.0, min_p = 0.005 as on the model card).

## Lessons from BMG / compute-runtime 26.44

- On **profiling** queues, a cross-device event dependency (`ext_oneapi_submit_barrier` with an
  event from the other GPU) faults the GPU (`Engine memory CAT error`, engine reset). The engine
  waits on the host between GPU segments when profiling.
- Don't rely on the 2D block-load surface clamp for out-of-bounds rows: pad weight allocations to
  whole tiles.
- Avoid plain `sycl::range` launches for ESIMD kernels (runtime range rounding); use `nd_range` with
  an explicit bounds check.
- SYCL atomics on host USM are not coherent between GPU and CPU; use uncached LSC loads/stores and
  system-scope fences (`tools/nemo_hostsync.cpp`).
- `O_DIRECT` reads into `malloc_host` memory fail with `EFAULT`. Anonymous memory imported with
  `prepare_for_device_copy` takes direct reads and copies to the GPU at full PCIe speed.
- SLM does not persist across launches; recurrent state lives in VRAM.
- Total cold-expert bandwidth equals host DRAM bandwidth, whichever path serves the misses.
