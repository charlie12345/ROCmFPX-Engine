#!/usr/bin/env bash
# Launch Gemma-4-26B-A4B-it (26B / 4B active, 30L Dual-Path Dense+128E/8A GeGLU MoE,
# 25 SWA D=256 + 5 Global D=512 K=V PropRoPE, full 262,144 native ctx on 1x 32 GiB GPU!)
# in ROCmFPX-Engine (single self-contained pre-swizzled .safetensors file).
# Usage:
#   ./start-gemma4.sh                # Default: 1x GPU, Q4_0_ROCMI4 (13.43 GiB disk, 19.6 GiB VRAM @ 262K ctx)
#   ./start-gemma4.sh --q6           # Lossless Q6_0_ROCMFPX (19.55 GiB disk, 25.7 GiB VRAM @ 262K ctx)
#   ./start-gemma4.sh --dual         # Use 2-GPU TP (0,1) for up to 4,616 tok/s prefill
#   ./start-gemma4.sh --ngram        # Enable N-gram speculative bursts (K<=15 HIP-Graph INT8 WMMA verify)
#   ./start-gemma4.sh --none         # Plain autoregressive decode (default)
#   ./start-gemma4.sh --lan          # Bind 0.0.0.0 (LAN + Tailscale only by default)
#   ./start-gemma4.sh --no-webui     # Disable alpha Web Dashboard (headless OpenAI /v1 API only)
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

if [[ -n "${ROCMFPX_GEMMA4_DIR:-}" ]]; then
    BASE_DIR="${ROCMFPX_GEMMA4_DIR}"
elif [[ -d "/mnt/storage/gemma-4-26b-a4b-it" ]]; then
    BASE_DIR="/mnt/storage/gemma-4-26b-a4b-it"
else
    BASE_DIR="/run/media/${USER:-$(id -un)}/Storage/gemma-4-26b-a4b-it"
fi

MODEL_DIR="${ROCMFPX_MODEL_DIR:-${BASE_DIR}/safetensors}"
MODEL="${ROCMFPX_MODEL:-${MODEL_DIR}/Gemma-4-26B-A4B-it-Q4_0_ROCMI4.safetensors}"
DEVICES="${ROCMFPX_DEVICES:-0}"
HOST="${ROCMFPX_HOST:-127.0.0.1}"
PORT="${ROCMFPX_PORT:-8095}"
CTX="${ROCMFPX_CTX:-262144}"
BATCH="${ROCMFPX_BATCH:-2048}"
SPEC="none"
SPEC_EXTRA=()
EXTRA_SERVER_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --q4|--rocmi4)
            MODEL="${MODEL_DIR}/Gemma-4-26B-A4B-it-Q4_0_ROCMI4.safetensors"; shift ;;
        --q6|--rocmfp6)
            MODEL="${MODEL_DIR}/Gemma-4-26B-A4B-it-Q6_0_ROCMFPX.safetensors"; shift ;;
        --dual)
            DEVICES="0,1"; shift ;;
        --ngram)
            SPEC="ngram"; SPEC_EXTRA=(--ngram-m 15); shift ;;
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
            CTX="$2"; shift 2 ;;
        --batch)
            BATCH="$2"; shift 2 ;;
        *)
            echo "Usage: $0 [--q4|--q6] [--dual] [--none|--ngram] [--lan] [--no-webui] [--devices 0] [--ctx 262144] [--port 8095]" >&2
            exit 1 ;;
    esac
done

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
    --alias gemma-4-26b-a4b-it-rocmfpx
