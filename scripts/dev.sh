#!/usr/bin/env bash
# Run a command inside the oneAPI dev container with all Intel GPUs, the project
# mounted at /work and the model snapshot mounted read-only.
#
#   docker build -t nemochonk-dev:2026.3 docker/      # once
#   scripts/dev.sh build                              # configure + build into build/
#   scripts/dev.sh ./build/nemo_probe
#   scripts/dev.sh bash                               # interactive shell
#   NEMO_PUBLISH=8000 scripts/dev.sh bash -c './build/nemo_serve --model $NEMO_MODEL --host 0.0.0.0'
#                                                     # server reachable from the host at 127.0.0.1:8000
#
# Environment:
#   NEMO_MODEL   model snapshot directory (params.json, consolidated-*.safetensors, tekken.json).
#                Default: the newest snapshot of mistralai/NemoChonk-Nano-95B-A7B-Preview in the
#                Hugging Face cache ($HF_HOME/hub or ~/.cache/huggingface/hub).
#   NEMO_HF_HUB  Hugging Face hub directory (snapshot files are symlinks into its blob store).
#   NEMO_MEM     container memory cap (default 100g): a runaway allocation kills the container, not the host.
#   NEMO_CPUS    CPU limit (default: all).
#   NEMO_IMAGE   image name (default nemochonk-dev:2026.3).
#   NEMO_ROOT=1  run as root inside the container (only needed if a GPU render node is not accessible
#                to the render group on your host; see README "Troubleshooting").
set -euo pipefail

IMAGE="${NEMO_IMAGE:-nemochonk-dev:2026.3}"
MEM="${NEMO_MEM:-100g}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

HF_HUB="${NEMO_HF_HUB:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
if [[ -z "${NEMO_MODEL:-}" ]]; then
  snaps="$HF_HUB/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
  if [[ -d "$snaps" ]]; then
    NEMO_MODEL="$(ls -td "$snaps"/*/ 2>/dev/null | head -1)"
    NEMO_MODEL="${NEMO_MODEL%/}"
  fi
fi
MODEL="${NEMO_MODEL:-}"
MOUNTS=(-v "$ROOT":/work)
if [[ -n "$MODEL" ]]; then
  # HF snapshot files are symlinks into a hub-wide blob store (../../blobs/...):
  # mount the whole hub read-only at its host path so every link resolves unchanged.
  if [[ "$MODEL" == "$HF_HUB"/* ]]; then
    MOUNTS+=(-v "$HF_HUB":"$HF_HUB":ro)
  else
    MOUNTS+=(-v "$MODEL":"$MODEL":ro)
  fi
else
  echo "dev.sh: NEMO_MODEL not set and no snapshot found in $HF_HUB (commands that load the model will fail)" >&2
fi

if [[ "${1:-}" == "build" ]]; then
  shift
  set -- bash -c "cmake -S /work -B /work/build -G Ninja -DCMAKE_CXX_COMPILER=icpx $* && cmake --build /work/build"
fi

TTY=()
[[ -t 0 && -t 1 ]] && TTY=(-it)
PUB=()
[[ -n "${NEMO_PUBLISH:-}" ]] && PUB=(-p "127.0.0.1:${NEMO_PUBLISH}:${NEMO_PUBLISH}")
CPUS=()
[[ -n "${NEMO_CPUS:-}" ]] && CPUS=(--cpus "$NEMO_CPUS")

USER_ARGS=()
CHOWN=""
if [[ "${NEMO_ROOT:-0}" == "1" ]]; then
  USER_ARGS=(-e NEMO_UID="$(id -u)" -e NEMO_GID="$(id -g)")
  CHOWN='chown -R "$NEMO_UID:$NEMO_GID" /work/build 2>/dev/null;'  # files written as root go back to the caller
else
  USER_ARGS=(--user "$(id -u):$(id -g)")
  for g in render video; do
    gid="$(getent group "$g" | cut -d: -f3 || true)"
    [[ -n "$gid" ]] && USER_ARGS+=(--group-add "$gid")
  done
fi

exec docker run --rm "${TTY[@]}" "${PUB[@]}" "${CPUS[@]}" "${USER_ARGS[@]}" \
  --name "nemo-dev-$$" \
  --device /dev/dri \
  --ulimit memlock=-1:-1 \
  --memory "$MEM" --memory-swap "$MEM" \
  -e HOME=/tmp \
  -e ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:*}" \
  -e ZES_ENABLE_SYSMAN=1 \
  -e NEOReadDebugKeys="${NEOReadDebugKeys:-1}" \
  -e EnableDeferBacking="${EnableDeferBacking:-0}" \
  -e NEMO_MODEL="$MODEL" \
  "${MOUNTS[@]}" \
  -w /work \
  "$IMAGE" bash -c "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; \"\$@\"; rc=\$?; $CHOWN exit \$rc" nemo "$@"
