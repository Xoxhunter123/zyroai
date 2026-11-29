FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV PORT=10000
ENV MODEL_REPO="bartowski/mlabonne_Qwen3-8B-abliterated-GGUF"
ENV MODEL_FILE="mlabonne_Qwen3-8B-abliterated-Q4_K_M.gguf"
ENV FALLBACK_REPO="mradermacher/Qwen3-8B-abliterated-GGUF"
ENV FALLBACK_FILE="Qwen3-8B-abliterated.Q4_K_M.gguf"
ENV MODEL_ALIAS="Qwen3-8B-Abliterated"
ENV CTX_SIZE=16384
ENV THREADS=8
ENV THREADS_BATCH=12
ENV DATA_DIR="/data"
ENV HF_HOME="/data/hf_cache"
ENV PARADEE_VERSION="1.3"
ENV PARADEE_QUANTIZED="false"
ENV PARADEE_THREADS="4"
ENV LLAMA_RELEASE="b12845"

# Lightweight runtime packages only — zero C++ build in Render's 8GB build container!
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libcurl4 \
    libgomp1 \
    python3 \
    python3-pip \
    git \
    jq \
    sqlite3 \
    procps \
    && rm -rf /var/lib/apt/lists/*

# Install Paradee Neural TTS (ONNXRuntime CPU — zero PyTorch, full 35MB FP32 studio voices!)
RUN pip3 install --no-cache-dir --break-system-packages \
    git+https://github.com/sahilmahendrakar/paradee && \
    python3 -m spacy download en_core_web_sm

# Download official prebuilt Ubuntu x64 llama.cpp binaries (~40 MB, ~20s build!)
RUN mkdir -p /opt/llama && \
    curl -fL --retry 3 "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_RELEASE}/llama-${LLAMA_RELEASE}-bin-ubuntu-x64.tar.gz" \
      -o /tmp/llama.tar.gz && \
    tar -xzf /tmp/llama.tar.gz -C /opt/llama && \
    rm -f /tmp/llama.tar.gz && \
    SERVER_BIN="$(find /opt/llama -type f -name 'llama-server' | head -n 1)" && \
    BIN_DIR="$(dirname "${SERVER_BIN}")" && \
    ln -sf "${SERVER_BIN}" /usr/local/bin/llama-server && \
    echo "${BIN_DIR}" > /etc/ld.so.conf.d/llama.conf && \
    ldconfig && \
    llama-server --version

WORKDIR /app
COPY server.py start_render.sh /app/
RUN sed -i 's/\r$//' /app/start_render.sh && chmod +x /app/start_render.sh

EXPOSE 10000

CMD ["/app/start_render.sh"]
