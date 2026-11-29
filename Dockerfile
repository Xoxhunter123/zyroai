FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PORT=10000
ENV MODEL_REPO="bartowski/mlabonne_Qwen3-8B-abliterated-GGUF"
ENV MODEL_FILE="mlabonne_Qwen3-8B-abliterated-Q4_K_M.gguf"
ENV FALLBACK_REPO="mradermacher/Qwen3-8B-abliterated-GGUF"
ENV FALLBACK_FILE="Qwen3-8B-abliterated.Q4_K_M.gguf"
ENV MODEL_ALIAS="Qwen3-8B-Abliterated"
ENV CTX_SIZE=16384
ENV THREADS=8
ENV DATA_DIR="/data"

# Install runtime & build tools (+ Python/Node/Git for optional agentic tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    ca-certificates \
    libcurl4-openssl-dev \
    python3 \
    python3-pip \
    nodejs \
    npm \
    jq \
    sqlite3 \
    && rm -rf /var/lib/apt/lists/*

# Build llama.cpp (llama-server) with AVX2/FMA optimization for 8-vCPU Render runtime
WORKDIR /opt
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp && \
    cmake -S /opt/llama.cpp -B /opt/llama.cpp/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_AVX2=ON \
      -DGGML_FMA=ON \
      -DGGML_F16C=ON \
      -DLLAMA_BUILD_SERVER=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF && \
    cmake --build /opt/llama.cpp/build --target llama-server -j "$(nproc)"

WORKDIR /app
COPY server.py start_render.sh /app/
RUN sed -i 's/\r$//' /app/start_render.sh && chmod +x /app/start_render.sh

EXPOSE 10000

CMD ["/app/start_render.sh"]
