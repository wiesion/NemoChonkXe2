# NemoChonkXe2

A purpose-built inference engine and OpenAI-compatible server for
**[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)**
on **Intel Arc Battlemage (Xe2) GPUs**: Arc Pro B50, B60, B65, B70, 1–4 cards.

It is deliberately narrow: one model, one GPU family. In exchange it runs a 95B-parameter MoE
at interactive speed on hardware that general engines serve poorly:

- **One 32 GB card:** ~67 tok/s decode with 60% of the experts in system RAM (computed on the CPU).
- **Two B70s:** 80 tok/s decode, 100–117 tok/s with MTP speculative decoding, ~4,500 tok/s prefill,
  up to ~580 tok/s aggregate across 16 concurrent sessions.
- **Multi-session serving** built for agent workloads: continuous batching, paged FP8 KV, and a
  prefix cache that lets an agent's next turn and its subagents' shared system prompt skip prefill.
- Full model: text, **vision** (image input) and **MTP** (depth-3 speculative decoding).

Numbers, hardware and methodology: [docs/benchmarks.md](docs/benchmarks.md).

> Unofficial project, not affiliated with Mistral AI or Intel. Model weights are not included.
> The model is a preview release; a final release may need engine changes.

## How it fits a 95B model

The routed experts (47.9 GB of MXFP4) stay in **pinned system RAM**. VRAM holds the dense weights
(repacked to 8-bit, ~4.6 GB), the KV cache (reserved first, so context is never traded away) and,
with whatever is left, a cache of the most-used experts. Experts that aren't cached are computed
on the CPU (AVX-512 or AVX2) while the GPU runs the layer's mixer: the model's "shortcut MoE" decides
a layer's experts before its mixer runs, which gives the CPU a head start. With several GPUs, a
planner splits the layers so each card caches the experts of its own layers.

Details: [docs/design.md](docs/design.md). Model internals: [docs/architecture.md](docs/architecture.md).

## Requirements

- 1–4 Intel Arc Battlemage GPUs (B50 16 GB, B60 24 GB, B65/B70 32 GB). The consumer cards B580 (12 GB)
  and B570 (10 GB) use the same chip as the B50/B60 and are **experimental**: only simulated so far, on a B70
  limited to that much VRAM. Other GPUs are not supported.
- **System RAM: 64 GB minimum, 96–128 GB recommended** (47.9 GB of experts are pinned).
  On a 64 GB host start the server with `--swap-gb 0 --prefix-cache-gb 1`. With less RAM, use the
  [SSD mode](#little-ram-experts-on-the-ssd).
  With `--full-vram` there is no pinned copy, but every expert has to fit in VRAM (e.g. 2× 32 GB with
  `--no-mtp --kv-gb 7`).
- An x86-64 CPU. **AVX-512 or AVX2** (with FMA) runs the CPU expert path, with identical results; without
  either, uncached experts are read by the GPU over PCIe, which is slower at low expert coverage. Host
  memory bandwidth matters at low coverage.
- Linux with the `xe` kernel driver (kernel 6.17 or newer) and a current Intel compute runtime;
  Docker.
- The model snapshot (~63 GB): `hf download mistralai/NemoChonk-Nano-95B-A7B-Preview`.

Rough expectations by VRAM (see the benchmarks for measurements on a B70 limited to each size):

| Setup | Experts in VRAM | Decode, 1 session |
|---|---|---|
| 1× 16 GB | ~5% | ~35 tok/s (host RAM bound) |
| 1× 24 GB | ~20% | ~50 tok/s |
| 1× 32 GB | ~40% | ~65 tok/s |
| 2× 32 GB | ~97–100% | 80, with MTP 100+ tok/s |

## Quick start

```bash
git clone https://github.com/wiesion/NemoChonkXe2 && cd NemoChonkXe2
docker build -t nemochonk-dev:2026.3 docker/        # oneAPI 2026.3 + ocloc for AOT
scripts/dev.sh build                                 # builds into build/

# the model is found in the Hugging Face cache, or set NEMO_MODEL=/path/to/snapshot
scripts/dev.sh ./build/nemo_probe                    # GPUs, VRAM, PCIe link, bandwidths
scripts/dev.sh bash -c './build/nemo_plan --model $NEMO_MODEL'   # placement for your hardware
scripts/dev.sh bash -c './build/nemo_run --model $NEMO_MODEL --prompt "Write a haiku about GPUs."'
```

The container gets a hard memory cap (`NEMO_MEM`, default 100g) and unlimited `memlock`.

### Server

```bash
NEMO_PUBLISH=8000 scripts/dev.sh bash -c './build/nemo_serve --model $NEMO_MODEL --host 0.0.0.0 --port 8000'
```

The server is then reachable at `http://127.0.0.1:8000/v1` from the host. Any OpenAI client works:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "NemoChonk-Nano-95B-A7B-Preview",
  "messages": [{"role": "user", "content": "Hello!"}],
  "reasoning_effort": "low", "stream": true }'
```

Supported: streaming, `tools`/`tool_calls`, `reasoning_effort` (low/high/max, returned as
`reasoning_content`), `response_format` with JSON schema, images as base64 `image_url`,
`/v1/completions`, `/v1/models`, `GET /stats`.

Useful options:

| Option | Default | |
|---|---|---|
| `--gpus N` | all (up to 4) | number of GPUs |
| `--sessions N` | 16 | concurrent session slots |
| `--ctx N` | 131072 | max context per session (capped to the KV pool) |
| `--kv-gb G` | 1/8 of VRAM | KV pool; reserved before the expert cache |
| `--no-vision` | | skip the vision tower (3.3 GB more for experts) |
| `--mtp D` / `--no-mtp` | auto | MTP speculative decoding (on at ≥ 56 GB VRAM) |
| `--mtp-cache-frac F` | 0.25 | VRAM share of the MTP layer's experts below full coverage |
| `--prefix-cache-gb G` | 4 | host memory for shared-prefix GDP checkpoints |
| `--swap-gb G` | 8 | host memory for preempted long sessions |
| `--static-cache` | | freeze the expert cache (exact seed reproducibility below 100% coverage) |
| `--full-vram` | | load every expert straight into VRAM, no host RAM copy; stops with a budget report if they don't fit |
| `--ssd-ram-gb G` | | keep the experts on the SSD, with a RAM cache of G GB (hosts with less than 64 GB RAM) |
| `--vision-w8` | | 8-bit vision tower (1.9 instead of 3.3 GB, slightly less accurate) |
| `--vram-gb G` | | use at most G GB per GPU (simulate a smaller card) |
| `--split B` | planner | first block on GPU 1 (2 GPUs) |

### Little RAM: experts on the SSD

`--ssd-ram-gb G` reads experts from the model files on demand and keeps the most used ones in a RAM
cache of G GB. The math is the same as with everything in RAM (identical output for the same experts in
VRAM). Put the model on a fast NVMe drive connected to the CPU; `nemo_ssdbench --model DIR` measures it.
A starting point for 10–12 GB of VRAM and 16 GB of RAM (tight: the server needs 2–3 GB on top of the cache):

```bash
NEMO_PUBLISH=8000 scripts/dev.sh bash -c './build/nemo_serve --model $NEMO_MODEL --host 0.0.0.0 --port 8000 \
    --ssd-ram-gb 9 --vision-w8 --sessions 4 --kv-gb 0.5 --prefix-cache-gb 0.5 --swap-gb 0'
```

Measured on one B70 limited to 10 GB of VRAM (Ryzen 9 9900X, text only, one session):

| SSD | RAM cache | Decode | 4.6K-token prompt |
|---|---|---|---|
| PCIe 4.0 (Crucial T500) | 10 GB | 17 tok/s | 251 tok/s |
| PCIe 5.0 (XPG Mars 980 Blade) | 10 GB | 22 tok/s | 387 tok/s |

More numbers: [docs/benchmarks.md](docs/benchmarks.md#experts-on-the-ssd). MTP is off in this mode, and several sessions share the drive's bandwidth.

## Tools

| Tool | Purpose |
|---|---|
| `nemo_probe` | devices, PCIe links, VRAM/PCIe/host bandwidth |
| `nemo_plan` | VRAM/host placement for the detected GPUs and flags |
| `nemo_run` | generation, benchmarks (`--sessions`, `--profile`), parity checks (`--parity-ref`, `--bf16`) |
| `nemo_serve` | OpenAI-compatible server |
| `nemo_loadtest` | scheduler scenarios (agent + subagents) without HTTP |
| `nemo_ssdbench` | expert read speed of the SSD that holds the model |
| `nemo_kbench`, `nemo_cpubench` | kernel benchmarks and correctness checks against FP64 |
| `test_core`, `test_layout` | unit tests (no GPU / model needed for `test_layout`) |

Tests: `tests/serve/smoke.py`, `bench.py`, `prefix.py` (against a running server),
`scripts/parity.sh` (W8 vs BF16), `scripts/tokenizer_parity.sh` (vs mistral-common),
`tests/chat/check_template.py` (chat template vs the Jinja reference).

## Troubleshooting

- **Only one of several GPUs is visible in the container:** check that every `/dev/dri/renderD*`
  belongs to the `render` group (`ls -l /dev/dri`). On some hosts a card's node comes up
  `root:root`; `sudo udevadm trigger -s drm` or a udev rule with `GROUP="render"` fixes it. As a
  workaround, `NEMO_ROOT=1 scripts/dev.sh ...` runs the container as root.
- **Pinned allocation fails:** raise `memlock` on the host (the container uses `--ulimit memlock=-1`)
  and make sure enough RAM is free (see Requirements).
- **Host RAM fills up beyond the pinned experts (several GPUs):** some compute-runtime / kernel
  combinations back VRAM allocations with host memory
  ([compute-runtime #953](https://github.com/intel/compute-runtime/issues/953)). `scripts/dev.sh`
  sets `NEOReadDebugKeys=1 EnableDeferBacking=0`, which avoids it; set both yourself when running
  outside the container.
- **PCIe slower than expected:** `nemo_probe` prints the negotiated link of each card.
- **Profiling:** `nemo_run --profile` separates GPU time per kernel category; `nemo_run --spills`
  lists kernels that spill registers.

## Status and limitations

- Tested on 2× Arc Pro B70 and on one B70 with limited VRAM. B50/B60/B65 are expected to work
  (budgets derive from detected VRAM) but haven't been measured on real cards.
- `--tp` (tensor-parallel decode) is experimental: single session, no MTP/vision/batched prefill.
- MTP doesn't help on a single card (verify rows multiply the CPU work for uncached experts).
- Prompt processing below full expert coverage is limited by PCIe and host RAM bandwidth.
- The AVX2 expert path gives the same results as AVX-512, but its speed on CPUs without AVX-512 hasn't been measured.
- SSD mode (`--ssd-ram-gb`) is new: tested on one B70 limited to 10–13 GB of VRAM, not yet on a machine
  that really has little RAM.

## Acknowledgements

The model math was checked against llama.cpp PR #35028 (ngxson), which also served as an independent
numerical reference, and Mistral's vLLM fork. Intel's `llm-scaler` and `vllm-xpu-kernels` were
useful references for Battlemage ESIMD patterns.

This engine was developed with substantial help from an AI coding assistant (Claude Code). Every
kernel and path is checked against FP64/BF16 references; see [docs/benchmarks.md](docs/benchmarks.md).

## License

Apache License 2.0, see [LICENSE](LICENSE). Bundled third-party code: see [NOTICE](NOTICE).
