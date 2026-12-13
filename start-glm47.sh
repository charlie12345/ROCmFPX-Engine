#!/usr/bin/env bash
# Launch GLM-4.7-Flash (30B-A3B, 47L MLA + 64E/4A MoE + built-in blk.47 MTP, 202,752 native ctx)
# in ROCmFPX-Engine (single self-contained pre-swizzled .safetensors file).
# Usage:
#   ./start-glm47.sh                # Default: 1x GPU, Q4_0_ROCMI4 (16.64 GiB), full 202,752 native ctx, Hybrid MTP+N-gram
#   ./start-glm47.sh --q6           # Lossless Q6_0_ROCMFPX (24.02 GiB, PPL 12.13 vs Q8_0 12.16)
#   ./start-glm47.sh --dual         # Use 2-GPU TP (0,1)
#   ./start-glm47.sh --mtp          # Pure built-in blk.47 MLA MTP (K=1)
#   ./start-glm47.sh --none         # Plain autoregressive decode
#   ./start-glm47.sh --lan          # Bind 0.0.0.0 (LAN + Tailscale only by default)
#   ./start-glm47.sh --no-webui     # Disable alpha Web Dashboard (headless OpenAI /v1 API only)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ROCMFPX_BIN:-}" ]]; then
    BIN="${ROCMFPX_BIN}"
elif [[ -x "${SCRIPT_DIR}/build/rocmfpx-engine" ]]; then
    BIN="${SCRIPT_DIR}/build/rocmfpx-engine"
elif [[ -x "/mnt/storage/tmp/build-rocmfpx-engine/rocmfpx-engine" ]]; then
    BIN="/mnt/storage/tmp/build-rocmfpx-engine/rocmfpx-engine"
else
    BIN="/run/media/${USER:-$(id -un)}/Storage/tmp/build-rocmfpx-engine/rocmfpx-engine"
fi

if [[ -n "${ROCMFPX_GLM47_DIR:-}" ]]; then
    BASE_DIR="${ROCMFPX_GLM47_DIR}"
elif [[ -d "/mnt/storage/glm-4.7-flash" ]]; then
    BASE_DIR="/mnt/storage/glm-4.7-flash"
else
    BASE_DIR="/run/media/${USER:-$(id -un)}/Storage/glm-4.7-flash"
fi

MODEL_DIR="${ROCMFPX_MODEL_DIR:-${BASE_DIR}/safetensors}"
MODEL="${ROCMFPX_MODEL:-${MODEL_DIR}/GLM-4.7-Flash-Q4_0_ROCMI4.safetensors}"
DEVICES="${ROCMFPX_DEVICES:-0}"
HOST="${ROCMFPX_HOST:-127.0.0.1}"
PORT="${ROCMFPX_PORT:-8095}"
CTX="${ROCMFPX_CTX:-202752}"
BATCH="${ROCMFPX_BATCH:-2048}"
SPEC="hybrid"
SPEC_EXTRA=(--draft-len 1)
EXTRA_SERVER_ARGS=()
CTX_EXPLICIT=0
Q6_MODE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --q4|--rocmi4)
            MODEL="${MODEL_DIR}/GLM-4.7-Flash-Q4_0_ROCMI4.safetensors"; Q6_MODE=0; shift ;;
        --q6|--rocmfp6)
            MODEL="${MODEL_DIR}/GLM-4.7-Flash-Q6_0_ROCMFPX.safetensors"; Q6_MODE=1; shift ;;
        --dual)
            DEVICES="0,1"; shift ;;
        --hybrid)
            SPEC="hybrid"; SPEC_EXTRA=(--draft-len 1); shift ;;
        --mtp)
            SPEC="mtp-greedy"; SPEC_EXTRA=(--draft-len 1); shift ;;
        --none)
            SPEC="none"; SPEC_EXTRA=(); shift ;;
        --lan)
            HOST="0.0.0.0"; shift ;;
        --no-webui|--no-dashboard)
            EXTRA_SERVER_ARGS+=(--no-webui); shift ;;
        --host)
            HOST="$2"; shift 2 ;;
        --port)
            PORT="$2"; shift 2 ;;
        --devices)
            DEVICES="$2"; shift 2 ;;
        --ctx)
            CTX="$2"; CTX_EXPLICIT=1; shift 2 ;;
        --batch)
            BATCH="$2"; shift 2 ;;
        --draft-len)
            SPEC_EXTRA=(--draft-len "$2"); shift 2 ;;
        *)
            echo "Usage: $0 [--q4|--q6] [--dual] [--hybrid|--mtp|--none] [--lan] [--no-webui] [--devices 0] [--ctx 202752] [--port 8095]" >&2
            exit 1 ;;
    esac
done

# On single 32 GiB GPU with Q6_0_ROCMFPX (24.02 GiB), cap default ctx to 65536 unless user set --ctx or --dual.
if [[ "${Q6_MODE}" -eq 1 && "${CTX_EXPLICIT}" -eq 0 && "${DEVICES}" != *,* ]]; then
    CTX=65536
fi

exec "${BIN}" \
    -m "${MODEL}" \
    --devices "${DEVICES}" \
    --ctx "${CTX}" \
    --batch "${BATCH}" \
    --spec "${SPEC}" \
    "${SPEC_EXTRA[@]}" \
    --server \
    "${EXTRA_SERVER_ARGS[@]}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --model-dir "${MODEL_DIR}" \
    --alias glm-4.7-flash-rocmfpx
