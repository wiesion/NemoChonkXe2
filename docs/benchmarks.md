# Benchmarks

## Test system

- 2× Intel Arc Pro B70 (BMG-G31, 32 GB, 608 GB/s). Measured 600 GB/s VRAM read.
- PCIe: each card on its own CPU root port, x8. The links train at **16 GT/s x8 (Gen4)**:
  14.3 GB/s host↔device per card.
- AMD Ryzen 9 9900X (Zen 5, AVX-512), 118 GiB DDR5 at ~48 GB/s measured read bandwidth.
- Ubuntu 26.04, kernel 7.0, `xe` driver, compute-runtime 26.44, oneAPI 2026.3.
- Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview`, W8 dense weights (default), MXFP4 experts,
  FP8 paged KV.

Host DRAM bandwidth and PCIe speed set the cost of uncached experts. A machine with faster memory
or a Gen5 link will do better wherever expert coverage is below 100%.

Reproduce with `nemo_run`, `nemo_loadtest` and `tests/serve/*.py` as shown below. `nemo_run
--profile` prints a per-kernel-category breakdown.

## Two B70s (layer split, default)

With the default KV pool (1/8 of VRAM) the planner caches 97–100% of the trunk experts in VRAM.

| | |
|---|---|
| Decode, single session | 80–82 tok/s (12.1–12.4 ms/token) |
| Decode, single session with MTP (default) | 100–117 tok/s |
| Decode, single session, `--tp` (experimental) | 127 tok/s (7.9 ms/token) |
| Prefill, 4.5K-token prompt | 4,100 tok/s |
| Prefill, 18K-token prompt | 4,530 tok/s |

Batched decode (`nemo_run --sessions N`), aggregate / per session:

| Sessions | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| aggregate | 146 | 255 | 405 | 583 tok/s |
| per session | 73 | 64 | 51 | 36 tok/s |

Server (`nemo_serve`, `tests/serve/bench.py`): main agent with a 4.6K-token document plus 15
subagents, **516 tok/s aggregate**, subagent time to first token 0.5–1.0 s. The main agent's
second turn reuses 4,592 cached tokens: time to first token 0.10 s.

## One B70, and smaller cards simulated

`--vram-gb` limits the VRAM the engine uses on one B70. This simulates the **capacity** of a
B60 (24 GB) or B50 (16 GB) but keeps the B70's bandwidth and PCIe link, so real B60/B50 cards will be
slower where dense-weight reads dominate (B60 456 GB/s, B50 224 GB/s) and faster where their PCIe
link is (Gen5).

`nemo_loadtest`, text only, dynamic expert cache:

| | 32 GB | 24 GB | 16 GB |
|---|---|---|---|
| Experts cached in VRAM | 40% | 23% | 5% |
| Decode, single session | 67 tok/s | 53 tok/s | 36 tok/s |
| 4.6K-token prompt: time to first token | 10.4 s | 13.5 s | 16.5 s |
| 8 subagents + a 4.6K-token prompt: aggregate | 70 tok/s | 46 tok/s | 29 tok/s |
| ... time to first token of subagents | 0.2–1.1 s | 0.3–1.8 s | 0.5–3.3 s |
| ... longest pause between two tokens | 0.49 s | 0.62 s | 0.97 s |

`nemo_serve` (vision tower loaded, so less room for experts), `tests/serve/bench.py` with 8 subagents:

| | 32 GB | 24 GB | 16 GB |
|---|---|---|---|
| KV pool | 767K tokens | 575K tokens | 383K tokens |
| Experts cached | 30% | 15% | 0% |
| Aggregate | 58 tok/s | 43 tok/s | 28 tok/s |
| Agent turn 2 (4.6K tokens cached): time to first token | 0.38 s | 0.61 s | 1.0 s |

At low coverage, decode is bound by host DRAM (uncached experts are computed on the CPU) and
prefill by PCIe (every chunk restages the uncached experts: ~45 GB per 1K-token chunk at 16 GB).

## CPU expert kernels: AVX-512 and AVX2

`nemo_cpubench`, 10 experts per layer, both on the Ryzen 9 9900X (AVX2-only CPUs will differ):

| Threads | 1 | 2 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|
| AVX-512 | 16 | 28 | 43 | 41 | 42 | 43 GB/s |
| AVX2 | 10 | 19 | 33 | 41 | 42 | 43 GB/s |

One B70 limited to 12 GB of VRAM (1% of experts cached), single session: AVX-512 46 tok/s, AVX2 45 tok/s,
no CPU path (GPU reads over PCIe) 15 tok/s.

## Experts on the SSD

Expert reads with `O_DIRECT` (`nemo_ssdbench`, 16 threads):

| Drive | 1 expert | 10 random experts | 64 consecutive |
|---|---|---|---|
| Crucial T500 2 TB, PCIe 4.0 (1 MiB requests) | 4.4 GB/s | 6.0 GB/s | 6.6 GB/s |
| XPG Mars 980 Blade 2 TB, PCIe 5.0 (512 KiB requests) | 8.1 GB/s | 12.9 GB/s | 14.3 GB/s |

`nemo_run --vram-gb 10 --ssd-ram-gb 10` on one B70, text only, single session:

| Drive | Decode, short prompt | Prefill, 4.6K-token prompt | Decode after it |
|---|---|---|---|
| PCIe 4.0 | 17 tok/s | 251 tok/s | 13 tok/s |
| PCIe 5.0 | 22 tok/s | 387 tok/s | 19 tok/s |

`nemo_serve` with `--vram-gb 10.7`, `--vision-w8` and a 10 GB RAM cache on the PCIe 5.0 drive: 8 concurrent
requests at 24 tok/s aggregate, 13 GB of host RAM in total.

## Quality

Teacher-forced comparisons over 64–200 generated tokens:

| Comparison | KL (mean) | top-1 agreement |
|---|---|---|
| Engine BF16 vs llama.cpp PR #35028 (CPU, BF16 GGUF) | 1.5e-4 – 1.1e-3 | 97–100% |
| Engine W8 (default) vs engine BF16 | 1.0e-3 – 1.6e-3 | 98.8% |
| Engine W8 + FP8 KV vs engine BF16 | 1.1e-3 – 2.3e-3 | – |
| Reference FP8 path (emulated, `--fp8-ref`) vs BF16 | 7.4e-3 – 8.6e-3 | – |

Vision embeddings vs llama.cpp mtmd (F32 mmproj): median token error 2.1e-3.

`scripts/parity.sh` reruns the W8-vs-BF16 check (the first run writes the BF16 references).

## Commands

```bash
# single-session decode
scripts/dev.sh bash -c './build/nemo_run --model $NEMO_MODEL --gpus 2 --n 256 --prompt "Explain DPAS."'
# batched decode
scripts/dev.sh bash -c './build/nemo_run --model $NEMO_MODEL --gpus 2 --sessions 8 --n 128'
# scheduler load test: 8 subagents, then a long prompt arrives
scripts/dev.sh bash -c './build/nemo_loadtest --model $NEMO_MODEL --gpus 1 --main-file tests/prompts/long.txt \
    --subagents 8 --sub-gen 300 --main-gen 100 --stagger-ms 50 --main-last'
# experts on the SSD, 10 GB card, 10 GB RAM cache
scripts/dev.sh bash -c './build/nemo_run --model $NEMO_MODEL --gpus 1 --vram-gb 10 --ssd-ram-gb 10 --n 300 --prompt "Explain DPAS."'
# simulate a 16 GB card on a bigger one
scripts/dev.sh bash -c './build/nemo_loadtest --model $NEMO_MODEL --gpus 1 --vram-gb 16 --main-file tests/prompts/short.txt --subagents 0'
# server benchmarks (server running on 127.0.0.1:8000)
python3 tests/serve/bench.py tests/prompts/long.txt 8
python3 tests/serve/prefix.py
```
