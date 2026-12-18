#!/usr/bin/env bash
# Desktop-safe launcher for DeepSeek-V4.1-Flash-1214 (544B MoE + Engram + DSpark)
# on Dual AMD Radeon AI PRO R9700 (gfx1201, 2x32 GiB VRAM) + 128 GiB Host DDR5.
#
# GPU[0] automatically reserves ~5.8 GiB free VRAM headroom so Linux KDE/Wayland/X11
# and desktop monitors stay responsive (zero mlock, zero desktop freeze).
#
# Usage:
#   DS41_MODEL_DIR=/path/to/deepseek-v4.1-flash-1214 ./scripts/run_ds41_2x_r9700.sh [options] [-- extra engine args]
#
# Options:
#   --quant fpx-1.8|ud-iq1s Model quant to load (default: fpx-1.8; aliases: t172)
#   --model-dir <dir>      Directory holding ROCmFPX-T172/, UD-IQ1_S/, UD-Q2_K_XL/, dspark-*.gguf
#   --devices <list>       HIP device list (default: 0,1)
#   --ctx <N>              Context length (default: 131072)
#   --batch <N>            Prefill chunk size (default: 8192)
#   --port <N>             OpenAI API / WebUI port when using --serve (default: 8095)
#   --host <addr>          Server bind address (default: 127.0.0.1)
#   --conf <F>             DSpark confidence threshold (default: 0.25)
#   --no-dspark            Disable DSpark speculative decoding
#   --no-think-guard       Disable ThinkLoopGuard (enabled by default in --serve)
#   --serve                Launch OpenAI-compatible HTTP/SSE server + WebUI
#   -h, --help             Show this help
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENGINE_BIN="${ROCMFPX_ENGINE_BIN:-${REPO_DIR}/build/rocmfpx-engine}"

MODEL_DIR="${DS41_MODEL_DIR:-}"
QUANT="t172"
DEVICES="0,1"
CTX="131072"
BATCH="8192"
PORT="8095"
HOST="127.0.0.1"
DSPARK_CONF="${ROCMFPX_DSPARK_CONF:-0.25}"
USE_DSPARK=1
USE_TLG=1
SERVE=0
EXTRA_ARGS=()

usage() {
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --quant)      QUANT="$2"; shift 2 ;;
        --model-dir)  MODEL_DIR="$2"; shift 2 ;;
        --devices)    DEVICES="$2"; shift 2 ;;
        --ctx)        CTX="$2"; shift 2 ;;
        --batch)      BATCH="$2"; shift 2 ;;
        --port)       PORT="$2"; shift 2 ;;
        --host)       HOST="$2"; shift 2 ;;
        --conf)       DSPARK_CONF="$2"; shift 2 ;;
        --no-dspark)      USE_DSPARK=0; shift ;;
        --no-think-guard) USE_TLG=0; shift ;;
        --serve)          SERVE=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        --)           shift; EXTRA_ARGS+=("$@"); break ;;
        *)            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ ! -x "${ENGINE_BIN}" ]]; then
    echo "Error: rocmfpx-engine binary not found at '${ENGINE_BIN}'." >&2
    echo "Build it first with: cmake -B build -G Ninja && cmake --build build -j" >&2
    exit 1
fi

if [[ -z "${MODEL_DIR}" || ! -d "${MODEL_DIR}" ]]; then
    echo "Error: set DS41_MODEL_DIR or pass --model-dir <path-to-deepseek-v4.1-flash-1214>." >&2
    exit 1
fi

case "${QUANT}" in
    fpx-1.8|FPX-1.8|fpx18|t172|rocmfpx|ROCmFPX-T172)
        if [[ -d "${MODEL_DIR}/FPX-1.8" ]]; then
            MODEL_PATH="${MODEL_DIR}/FPX-1.8"
        elif [[ -f "${MODEL_DIR}/ROCmFPX-T172/DeepSeek-V4.1-Flash-1214-ROCmFPX-T172.safetensors" ]]; then
            MODEL_PATH="${MODEL_DIR}/ROCmFPX-T172/DeepSeek-V4.1-Flash-1214-ROCmFPX-T172.safetensors"
        else
            MODEL_PATH="${MODEL_DIR}/ROCmFPX-T172"
        fi
        ALIAS="deepseek-v4.1-flash-rocmfpx-t172"
        ;;
    ud-iq1s|iq1s|UD-IQ1_S)
        MODEL_PATH="${MODEL_DIR}/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"
        ALIAS="deepseek-v4.1-flash-ud-iq1s"
        ;;
    *)
        echo "Error: unknown --quant '${QUANT}' (expected 'fpx-1.8', 't172', or 'ud-iq1s')." >&2
        exit 1
        ;;
esac

PLE_PATH="${MODEL_DIR}/UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00007-of-00007.gguf"
DSPARK_PATH="${MODEL_DIR}/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"

if [[ ! -e "${MODEL_PATH}" ]]; then
    echo "Error: model path not found: ${MODEL_PATH}" >&2
    exit 1
fi
if [[ ! -f "${PLE_PATH}" ]]; then
    echo "Error: Q5_K Engram shard (--ple) not found: ${PLE_PATH}" >&2
    exit 1
fi

CMD=(
    "${ENGINE_BIN}"
    -m "${MODEL_PATH}"
    --ple "${PLE_PATH}"
    --devices "${DEVICES}"
    --ctx "${CTX}"
)

if [[ -n "${BATCH}" ]]; then
    CMD+=(--batch "${BATCH}")
fi

if [[ "${USE_DSPARK}" -eq 1 ]]; then
    if [[ ! -f "${DSPARK_PATH}" ]]; then
        echo "Error: DSpark draft model not found: ${DSPARK_PATH} (pass --no-dspark to skip)" >&2
        exit 1
    fi
    CMD+=(-md "${DSPARK_PATH}" --spec dspark)
    export ROCMFPX_DSPARK_CONF="${DSPARK_CONF}"
else
    CMD+=(--spec none)
fi

if [[ "${SERVE}" -eq 1 ]]; then
    CMD+=(--server --host "${HOST}" --port "${PORT}" --alias "${ALIAS}")
    if [[ "${USE_TLG}" -eq 1 ]]; then
        CMD+=(--think-loop-guard --answer-tail 8192)
    fi
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

echo "Launching ROCmFPX DeepSeek-V4.1-Flash-1214 (${QUANT}, devices=${DEVICES}, ctx=${CTX}, dspark=${USE_DSPARK}, conf=${DSPARK_CONF})..."
exec "${CMD[@]}"
