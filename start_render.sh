#!/usr/bin/env bash
# ==============================================================================
# Zyro AI — Render 8 vCPU / 32 GB RAM Entrypoint
# Runs Qwen3-8B-Abliterated (Q4_K_M ~5.0 GB) via llama-server + Zyro API Server
# Tuned for snappy personal Chat & Voice Assistant performance
# ==============================================================================
set -euo pipefail

DATA_DIR="${DATA_DIR:-/data}"
MODELS_DIR="${DATA_DIR}/models"
WORKSPACE_DIR="${DATA_DIR}/workspace"
MODEL_REPO="${MODEL_REPO:-bartowski/mlabonne_Qwen3-8B-abliterated-GGUF}"
MODEL_FILE="${MODEL_FILE:-mlabonne_Qwen3-8B-abliterated-Q4_K_M.gguf}"
FALLBACK_REPO="${FALLBACK_REPO:-mradermacher/Qwen3-8B-abliterated-GGUF}"
FALLBACK_FILE="${FALLBACK_FILE:-Qwen3-8B-abliterated.Q4_K_M.gguf}"
MODEL_ALIAS="${MODEL_ALIAS:-Qwen3-8B-Abliterated}"
CTX_SIZE="${CTX_SIZE:-16384}"
THREADS="${THREADS:-$(nproc)}"
PORT="${PORT:-10000}"
LLAMA_PORT="8081"

mkdir -p "${MODELS_DIR}" "${WORKSPACE_DIR}"
MODEL_PATH="${MODELS_DIR}/${MODEL_FILE}"

# Launch Zyro HTTP Server immediately so Render health check (/health) stays green
# while the 5.0 GB model downloads on first boot (~30-60 seconds once, then cached!)
python3 /app/server.py \
  --port "${PORT}" \
  --upstream "http://127.0.0.1:${LLAMA_PORT}" \
  --workspace "${WORKSPACE_DIR}" \
  --model "${MODEL_ALIAS}" &
SERVER_PID=$!

# Download Qwen3-8B-Abliterated GGUF into persistent /data/models if not cached
if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "[Zyro Render] Downloading ${MODEL_REPO}/${MODEL_FILE} (~5.0 GB)..."
  PRIMARY_URL="https://huggingface.co/${MODEL_REPO}/resolve/main/${MODEL_FILE}"
  FALLBACK_URL="https://huggingface.co/${FALLBACK_REPO}/resolve/main/${FALLBACK_FILE}"
  if ! curl -fL -C - --retry 4 --retry-delay 4 -o "${MODEL_PATH}.part" "${PRIMARY_URL}"; then
    echo "[Zyro Render] Primary mirror failed, trying fallback ${FALLBACK_REPO}..."
    rm -f "${MODEL_PATH}.part"
    curl -fL -C - --retry 4 --retry-delay 4 -o "${MODEL_PATH}.part" "${FALLBACK_URL}"
  fi
  mv "${MODEL_PATH}.part" "${MODEL_PATH}"
  echo "[Zyro Render] Model cached at ${MODEL_PATH}"
else
  echo "[Zyro Render] Using cached model: ${MODEL_PATH}"
fi

echo "[Zyro Render] Starting llama-server (${THREADS} threads, ctx=${CTX_SIZE}, model=${MODEL_ALIAS})..."
/opt/llama.cpp/build/bin/llama-server \
  --model "${MODEL_PATH}" \
  --alias "${MODEL_ALIAS}" \
  --host 127.0.0.1 \
  --port "${LLAMA_PORT}" \
  --threads "${THREADS}" \
  --threads-batch "${THREADS}" \
  --ctx-size "${CTX_SIZE}" \
  --batch-size 512 \
  --ubatch-size 256 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --flash-attn \
  --jinja \
  --reasoning-format deepseek \
  --cont-batching \
  --metrics &
LLAMA_PID=$!

trap 'kill ${LLAMA_PID} ${SERVER_PID} 2>/dev/null || true' EXIT
wait -n "${SERVER_PID}" "${LLAMA_PID}"
