# Zyro AI — Personal Chat & Voice Assistant (Render 8 vCPU / 32 GB RAM)

Push **this `render/` folder** directly to a new GitHub repository, connect it to Render, and run **`Qwen3-8B-Abliterated` (`Q4_K_M`, ~5.0 GB)** 24/7 as your private uncensored **Chat + Voice Assistant** (with optional Agent Workspace & Terminal support too!).

## Why 8 vCPU / 32 GB RAM + Qwen3-8B-Abliterated Works Great
- **Model**: `bartowski/mlabonne_Qwen3-8B-abliterated-GGUF` (`mlabonne_Qwen3-8B-abliterated-Q4_K_M.gguf`, ~5.03 GB)
- **RAM Usage**: ~6–8 GB total with 16K context (`q8_0` KV cache), leaving 24+ GB RAM free for rock-solid 24/7 uptime.
- **Fast Voice & Chat**: Automatically disables slow `<think>` preamble in Voice Mode so Zyro speaks back smoothly and naturally, with an optional **Deep Think** switch in Settings when you want full chain-of-thought reasoning.
- **Fast First Boot**: Downloads ~5 GB once into `/data/models` (~30–60s) and stays cached across restarts.

## Push to GitHub
```bash
cd render
git init
git add .
git commit -m "Zyro AI Qwen3-8B Abliterated Render Server"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/zyro-ai-render.git
git push -u origin main
```

## Exact Render Dashboard Settings
- **Service Type**: Web Service → **Runtime**: `Docker`
- **Dockerfile Path**: `./Dockerfile`
- **Instance Type**: **8 vCPU / 32 GB RAM**
- **Health Check Path**: `/health`
- **Persistent Disk**: Name `zyro-data`, Mount Path `/data`, Size `20 GB`
- **Environment Variables**:
  - `PORT` = `10000`
  - `DATA_DIR` = `/data`
  - `MODEL_REPO` = `bartowski/mlabonne_Qwen3-8B-abliterated-GGUF`
  - `MODEL_FILE` = `mlabonne_Qwen3-8B-abliterated-Q4_K_M.gguf`
  - `MODEL_ALIAS` = `Qwen3-8B-Abliterated`
  - `CTX_SIZE` = `16384`
  - `THREADS` = `8`
  - `ZYRO_API_KEY` = *(any strong secret password you choose)*
