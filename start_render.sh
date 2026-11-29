#!/usr/bin/env bash
# ==============================================================================
# Zyro AI — Render Scale Entrypoint
# Runs Qwen3-8B-Abliterated (Q4_K_M ~5.0 GB) + Paradee 35MB Neural TTS + Live Render Shell
# ==============================================================================
set -uo pipefail

DATA_DIR="${DATA_DIR:-/data}"
MODELS_DIR="${DATA_DIR}/models"
WORKSPACE_DIR="${DATA_DIR}/workspace"
MODEL_REPO="${MODEL_REPO:-bartowski/mlabonne_Qwen3-8B-abliterated-GGUF}"
MODEL_FILE="${MODEL_FILE:-mlabonne_Qwen3-8B-abliterated-Q4_K_M.gguf}"
FALLBACK_REPO="${FALLBACK_REPO:-mradermacher/Qwen3-8B-abliterated-GGUF}"
FALLBACK_FILE="${FALLBACK_FILE:-Qwen3-8B-abliterated.Q4_K_M.gguf}"
MODEL_ALIAS="${MODEL_ALIAS:-Qwen3-8B-Abliterated}"
CTX_SIZE="${CTX_SIZE:-16384}"
THREADS="${THREADS:-8}"
THREADS_BATCH="${THREADS_BATCH:-12}"
PORT="${PORT:-10000}"
LLAMA_PORT="8081"
STATUS_FILE="/tmp/zyro_status.txt"

if ! mkdir -p "${MODELS_DIR}" "${WORKSPACE_DIR}" "${DATA_DIR}/hf_cache" 2>/dev/null; then
  echo "[Zyro Render] /data not writable, falling back to /tmp/zyro-data"
  DATA_DIR="/tmp/zyro-data"
  MODELS_DIR="${DATA_DIR}/models"
  WORKSPACE_DIR="${DATA_DIR}/workspace"
  mkdir -p "${MODELS_DIR}" "${WORKSPACE_DIR}" "${DATA_DIR}/hf_cache"
fi
export HF_HOME="${DATA_DIR}/hf_cache"

MODEL_PATH="${MODELS_DIR}/${MODEL_FILE}"
echo "starting_api" > "${STATUS_FILE}"

# 1) Start Zyro HTTP API + Paradee Neural TTS + Persistent Render Shell immediately
python3 /app/server.py \
  --port "${PORT}" \
  --upstream "http://127.0.0.1:${LLAMA_PORT}" \
  --workspace "${WORKSPACE_DIR}" \
  --shell-cwd "${DATA_DIR}" \
  --model "${MODEL_ALIAS}" &
SERVER_PID=$!

# 2) Background model downloader + llama-server supervisor
(
  if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "downloading_model" > "${STATUS_FILE}"
    echo "[Zyro Render] Downloading ${MODEL_REPO}/${MODEL_FILE}..."
    PRIMARY_URL="https://huggingface.co/${MODEL_REPO}/resolve/main/${MODEL_FILE}"
    FALLBACK_URL="https://huggingface.co/${FALLBACK_REPO}/resolve/main/${FALLBACK_FILE}"
    if ! curl -fL -C - --retry 4 --retry-delay 4 -o "${MODEL_PATH}.part" "${PRIMARY_URL}"; then
      echo "[Zyro Render] Primary mirror failed, trying fallback ${FALLBACK_REPO}..."
      rm -f "${MODEL_PATH}.part"
      curl -fL -C - --retry 4 --retry-delay 4 -o "${MODEL_PATH}.part" "${FALLBACK_URL}"
    fi
    if [[ -f "${MODEL_PATH}.part" ]]; then
      mv "${MODEL_PATH}.part" "${MODEL_PATH}"
      echo "[Zyro Render] Model cached at ${MODEL_PATH}"
    else
      echo "download_failed" > "${STATUS_FILE}"
      exit 1
    fi
  else
    echo "[Zyro Render] Using cached model: ${MODEL_PATH}"
  fi

  echo "loading_model" > "${STATUS_FILE}"
  echo "[Zyro Render] Starting llama-server (threads=${THREADS}, batch_threads=${THREADS_BATCH}, ctx=${CTX_SIZE}, model=${MODEL_ALIAS})..."
  while true; do
    llama-server \
      --model "${MODEL_PATH}" \
      --alias "${MODEL_ALIAS}" \
      --host 127.0.0.1 \
      --port "${LLAMA_PORT}" \
      --threads "${THREADS}" \
      --threads-batch "${THREADS_BATCH}" \
      --ctx-size "${CTX_SIZE}" \
      --batch-size 1024 \
      --ubatch-size 512 \
      --no-mmap \
      --flash-attn auto \
      --jinja \
      --reasoning-format deepseek \
      --cont-batching \
      --metrics 2>&1 | tee /tmp/llama.log

    echo "llama_restarting" > "${STATUS_FILE}"
    echo "[Zyro Render] llama-server exited; retrying in 5s..."
    sleep 5
  done
) &
SUPERVISOR_PID=$!

trap 'kill ${SUPERVISOR_PID} ${SERVER_PID} 2>/dev/null || true' EXIT
wait "${SERVER_PID}"
