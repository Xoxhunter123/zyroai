#!/usr/bin/env python3
"""
Zyro AI — Render Scale Backend
Includes:
  1. High-Speed LLM Streaming (/v1/chat/completions & /v1/agent/run) via llama-server
  2. Paradee Neural TTS Engine (/v1/tts, /v1/tts/voices) — Full 35MB FP32 ONNX, multi-thread CPU!
     Voices: af_heart, am_puck, bf_isabella, bm_fable (+ hf_alpha, hm_omega in v1.3)
  3. Real Persistent Render Shell (/v1/shell/exec, /v1/shell/state, /v1/shell/reset)
     Behaves just like opening Render's native Linux Shell inside the Zyro AI Android app!
  4. Workspace File Browser (/v1/workspace/*) & Health Monitor (/health)
"""

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import argparse
import getpass
import io
import json
import os
import platform
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path


DEFAULT_MODEL = "Qwen3-8B-Abliterated"

VOICE_CATALOG = [
    {"id": "af_heart", "name": "Heart", "accent": "US Female", "tag": "Warm & Natural"},
    {"id": "am_puck", "name": "Puck", "accent": "US Male", "tag": "Crisp & Clear"},
    {"id": "bf_isabella", "name": "Isabella", "accent": "UK Female", "tag": "Refined & Calm"},
    {"id": "bm_fable", "name": "Fable", "accent": "UK Male", "tag": "Deep & Smooth"},
    {"id": "hf_alpha", "name": "Alpha", "accent": "Hindi Female", "tag": "Natural Hindi"},
    {"id": "hm_omega", "name": "Omega", "accent": "Hindi Male", "tag": "Warm Hindi"},
]


class ParadeeTtsEngine:
    """Thread-safe Paradee Neural TTS wrapper (full 35MB FP32 ONNX, multi-thread CPU)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._model = None
        self._sample_rate = 24000
        self._error: str | None = None
        self._loading = False
        self._ready = False
        self.version = os.environ.get("PARADEE_VERSION", "1.3")
        self.quantized = os.environ.get("PARADEE_QUANTIZED", "false").lower() == "true"
        self.threads = int(os.environ.get("PARADEE_THREADS", "4"))

    def start_background_warmup(self):
        threading.Thread(target=self._ensure_loaded, daemon=True).start()

    def status(self) -> dict:
        return {
            "ready": self._ready,
            "loading": self._loading,
            "engine": f"Paradee v{self.version} ({'8.5MB INT8' if self.quantized else '35MB FP32'})",
            "threads": self.threads,
            "error": self._error,
            "voices": VOICE_CATALOG[:4] if self.version == "1.2" else VOICE_CATALOG,
        }

    def _ensure_loaded(self) -> bool:
        if self._ready and self._model is not None:
            return True
        with self._lock:
            if self._ready and self._model is not None:
                return True
            self._loading = True
            self._error = None
            try:
                from paradee import Paradee, SAMPLE_RATE
                print(f"[Zyro TTS] Loading Paradee v{self.version} (quantized={self.quantized}, threads={self.threads})...")
                try:
                    self._model = Paradee(version=self.version, quantized=self.quantized, threads=self.threads)
                except TypeError:
                    # Fallback if installed Paradee version has simpler constructor
                    self._model = Paradee(version=self.version)
                self._sample_rate = int(SAMPLE_RATE)
                self._ready = True
                print(f"[Zyro TTS] Paradee ready! Voices: {getattr(self._model, 'voices', [])}")
                return True
            except Exception as e:
                self._error = str(e)
                print(f"[Zyro TTS] Unavailable: {e}")
                return False
            finally:
                self._loading = False

    def synthesize_wav(self, text: str, voice: str = "af_heart", speed: float = 1.0) -> bytes:
        clean = self._clean_text(text)
        if not clean:
            raise ValueError("Text is empty")
        if not self._ensure_loaded():
            raise RuntimeError(self._error or "Paradee TTS not installed on server")

        import numpy as np
        with self._lock:
            avail = getattr(self._model, "voices", ["af_heart", "bf_isabella", "am_puck", "bm_fable"])
            selected_voice = voice if voice in avail else avail[0]
            clamped_speed = max(0.65, min(1.6, float(speed)))
            audio = self._model(clean, speed=clamped_speed, voice=selected_voice)

        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            arr = np.zeros(int(self._sample_rate * 0.1), dtype=np.float32)
        pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self._sample_rate)
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()

    @staticmethod
    def _clean_text(text: str) -> str:
        t = re.sub(r"<think>[\s\S]*?</think>", " ", text)
        t = re.sub(r"</?think>", " ", t)
        t = re.sub(r"```[\s\S]*?```", " I've put the code snippet on your screen. ", t)
        t = t.replace("**", "").replace("__", "").replace("`", "").replace("###", "").replace("##", "").replace("#", "")
        t = re.sub(r"\s+", " ", t).strip()
        return t[:1800]


class PersistentRenderShell:
    """
    Real persistent shell connected directly to the Render Linux container.
    Maintains working directory (cd) across commands just like Render's native Shell tab!
    """

    def __init__(self, initial_cwd: str):
        self._lock = threading.Lock()
        self.initial_cwd = str(Path(initial_cwd).resolve()) if Path(initial_cwd).exists() else os.getcwd()
        self.cwd = self.initial_cwd
        self.hostname = socket.gethostname()
        try:
            self.user = getpass.getuser()
        except Exception:
            self.user = "render"

    def state(self) -> dict:
        return {
            "cwd": self.cwd,
            "user": self.user,
            "hostname": self.hostname,
            "os": platform.system(),
        }

    def reset(self) -> dict:
        with self._lock:
            self.cwd = self.initial_cwd
        return self.state()

    def execute(self, command: str, timeout: int = 45) -> dict:
        cmd = command.strip()
        if not cmd:
            return {"ok": True, "cwd": self.cwd, "output": "", "exit_code": 0, "duration_ms": 0}

        start = time.time()
        with self._lock:
            # Handle pure `cd` cleanly on both Linux & Windows
            if cmd == "cd" or cmd.startswith("cd "):
                target_arg = cmd[2:].strip() or self.initial_cwd
                target_arg = os.path.expandvars(os.path.expanduser(target_arg))
                candidate = Path(target_arg) if Path(target_arg).is_absolute() else (Path(self.cwd) / target_arg)
                try:
                    resolved = candidate.resolve()
                    if resolved.exists() and resolved.is_dir():
                        self.cwd = str(resolved)
                        return {
                            "ok": True,
                            "cwd": self.cwd,
                            "output": self.cwd,
                            "exit_code": 0,
                            "duration_ms": int((time.time() - start) * 1000),
                        }
                    return {
                        "ok": False,
                        "cwd": self.cwd,
                        "output": f"cd: no such directory: {target_arg}",
                        "exit_code": 1,
                        "duration_ms": int((time.time() - start) * 1000),
                    }
                except Exception as e:
                    return {
                        "ok": False,
                        "cwd": self.cwd,
                        "output": f"cd error: {e}",
                        "exit_code": 1,
                        "duration_ms": int((time.time() - start) * 1000),
                    }

            try:
                is_posix = platform.system() != "Windows"
                if is_posix:
                    # Run via bash and capture final pwd so chained commands like `cd /app && ls` persist cwd!
                    marker = "__ZYRO_PWD_MARKER__"
                    wrapped = f"{cmd}\n__ec=$?\necho '{marker}'\npwd\nexit $__ec"
                    proc = subprocess.run(
                        ["bash", "-lc", wrapped],
                        cwd=self.cwd,
                        capture_output=True,
                        text=True,
                        timeout=min(120, max(5, timeout)),
                    )
                    stdout = proc.stdout or ""
                    if marker in stdout:
                        out_part, pwd_part = stdout.rsplit(marker, 1)
                        new_cwd = pwd_part.strip().splitlines()[-1].strip() if pwd_part.strip() else self.cwd
                        if new_cwd and os.path.isdir(new_cwd):
                            self.cwd = new_cwd
                        stdout = out_part
                else:
                    proc = subprocess.run(
                        cmd,
                        cwd=self.cwd,
                        shell=True,
                        capture_output=True,
                        text=True,
                        timeout=min(120, max(5, timeout)),
                    )
                    stdout = proc.stdout or ""

                combined = stdout.rstrip()
                if proc.stderr and proc.stderr.strip():
                    combined = (combined + "\n" if combined else "") + proc.stderr.rstrip()
                if not combined:
                    combined = "(completed with no output)"
                if len(combined) > 16000:
                    combined = combined[:16000] + "\n... [output truncated]"

                return {
                    "ok": proc.returncode == 0,
                    "cwd": self.cwd,
                    "user": self.user,
                    "hostname": self.hostname,
                    "output": combined,
                    "exit_code": proc.returncode,
                    "duration_ms": int((time.time() - start) * 1000),
                }
            except subprocess.TimeoutExpired:
                return {
                    "ok": False,
                    "cwd": self.cwd,
                    "output": f"Command timed out after {timeout}s",
                    "exit_code": 124,
                    "duration_ms": int((time.time() - start) * 1000),
                }
            except Exception as e:
                return {
                    "ok": False,
                    "cwd": self.cwd,
                    "output": str(e),
                    "exit_code": 1,
                    "duration_ms": int((time.time() - start) * 1000),
                }


class WorkspaceExecutor:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, rel_path: str) -> Path:
        clean = (rel_path or ".").strip().lstrip("/\\")
        target = (self.root / clean).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return target

    def list_all_files(self) -> list[dict]:
        items = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file():
                rel = p.relative_to(self.root).as_posix()
                if rel.startswith(".git/"):
                    continue
                stat = p.stat()
                items.append({"path": rel, "size": stat.st_size, "modified": int(stat.st_mtime * 1000)})
        return items


class ZyroServerHandler(BaseHTTPRequestHandler):
    upstream: str | None = None
    api_key: str = ""
    model_name: str = DEFAULT_MODEL
    workspace: WorkspaceExecutor = WorkspaceExecutor(Path("./workspace"))
    shell: PersistentRenderShell = PersistentRenderShell(".")
    tts_engine: ParadeeTtsEngine = ParadeeTtsEngine()
    demo_mode: bool = False
    demo_tps: float = 24.0

    def log_message(self, format: str, *args):
        print(f"[Zyro] {self.address_string()} - {format % args}")

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, code: int, content_type: str, data: bytes):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _start_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

    def _sse_event(self, payload: dict):
        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _check_auth(self) -> bool:
        if not self.api_key:
            return True
        return self.headers.get("Authorization", "") == f"Bearer {self.api_key}"

    def _upstream_ready(self) -> bool:
        if self.demo_mode or not self.upstream:
            return True
        try:
            with urllib.request.urlopen(f"{self.upstream.rstrip('/')}/health", timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/health":
            ready = self._upstream_ready()
            boot_stage = "ready" if ready else "starting"
            try:
                if not ready and Path("/tmp/zyro_status.txt").exists():
                    boot_stage = Path("/tmp/zyro_status.txt").read_text(encoding="utf-8").strip() or "starting"
            except Exception:
                pass
            last_llama_line = ""
            try:
                if not ready and Path("/tmp/llama.log").exists():
                    lines = Path("/tmp/llama.log").read_text(encoding="utf-8", errors="ignore").splitlines()
                    if lines:
                        last_llama_line = lines[-1][-240:]
            except Exception:
                pass
            tts_info = self.tts_engine.status()
            self._send_json(200, {
                "status": "ok",
                "model_ready": ready,
                "stage": boot_stage,
                "mode": "demo" if self.demo_mode else "render-scale",
                "model": self.model_name,
                "cpus": os.cpu_count() or 8,
                "tts_ready": tts_info["ready"],
                "tts_engine": tts_info["engine"],
                "shell_cwd": self.shell.cwd,
                "workspace_files": len(self.workspace.list_all_files()),
                "detail": last_llama_line,
            })
            return

        if not self._check_auth():
            self._send_json(401, {"error": "Invalid API key"})
            return

        if path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{"id": self.model_name, "object": "model", "owned_by": "zyro-render"}],
            })
            return

        if path == "/v1/tts/voices":
            self._send_json(200, self.tts_engine.status())
            return

        if path == "/v1/shell/state":
            self._send_json(200, self.shell.state())
            return

        if path == "/v1/workspace/files":
            self._send_json(200, {"files": self.workspace.list_all_files()})
            return

        if path == "/v1/workspace/file":
            rel = parse_qs(parsed.query).get("path", [""])[0]
            try:
                target = self.workspace._resolve(rel)
                if not target.exists() or not target.is_file():
                    self._send_json(404, {"error": "File not found"})
                    return
                self._send_json(200, {"path": rel, "content": target.read_text(encoding="utf-8", errors="replace"), "size": target.stat().st_size})
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        self._send_json(404, {"error": "Not found"})

    def do_DELETE(self):
        if not self._check_auth():
            self._send_json(401, {"error": "Invalid API key"})
            return
        parsed = urlparse(self.path)
        if parsed.path == "/v1/workspace/file":
            rel = parse_qs(parsed.query).get("path", [""])[0]
            try:
                target = self.workspace._resolve(rel)
                if target.exists() and target.is_file():
                    target.unlink()
                    self._send_json(200, {"ok": True})
                    return
                self._send_json(404, {"ok": False, "error": "Not found"})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if not self._check_auth():
            self._send_json(401, {"error": "Invalid API key"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        try:
            req = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        path = urlparse(self.path).path

        # 1) Paradee Neural TTS synthesis -> 24kHz PCM WAV
        if path == "/v1/tts":
            text = str(req.get("text", "")).strip()
            voice = str(req.get("voice", "af_heart")).strip() or "af_heart"
            speed = float(req.get("speed", 1.0))
            try:
                wav_bytes = self.tts_engine.synthesize_wav(text=text, voice=voice, speed=speed)
                self._send_bytes(200, "audio/wav", wav_bytes)
            except Exception as e:
                self._send_json(503, {"error": f"Paradee TTS error: {e}"})
            return

        # 2) Persistent Render Shell
        if path in ("/v1/shell/exec", "/v1/workspace/exec"):
            cmd = str(req.get("command", "")).strip()
            timeout = int(req.get("timeout", 45))
            res = self.shell.execute(cmd, timeout=timeout)
            self._send_json(200, res)
            return

        if path == "/v1/shell/reset":
            self._send_json(200, self.shell.reset())
            return

        # 3) Chat & Voice LLM Streaming
        if path == "/v1/chat/completions":
            self._handle_chat_completions(req)
            return

        self._send_json(404, {"error": "Endpoint not found"})

    def _handle_chat_completions(self, req: dict):
        if not self.demo_mode and self.upstream:
            if not self._upstream_ready():
                self._send_json(503, {"error": f"{self.model_name} is still loading on Render. Check /health and retry shortly."})
                return
            if "chat_template_kwargs" not in req:
                req["chat_template_kwargs"] = {"enable_thinking": False}
            self._proxy_chat_stream(json.dumps(req).encode("utf-8"))
            return

        messages = req.get("messages", [])
        last_user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
        reply = (
            f"Hey! I'm **Zyro AI** running on **`{self.model_name}`** (~24 tok/s) with **Paradee 35MB Neural Voices** and a live **Render Shell**.\n\n"
            f"You said: _{last_user}_\n\n"
            "Try switching voices in the **Voice** tab or running real Linux commands in the **Terminal** tab!"
        )
        self._start_sse()
        delay = 1.0 / max(1.0, self.demo_tps)
        cid = f"chatcmpl-{int(time.time())}"
        chunks, buf = [], ""
        for ch in reply:
            buf += ch
            if ch in (" ", "\n") or len(buf) >= 5:
                chunks.append(buf)
                buf = ""
        if buf:
            chunks.append(buf)
        try:
            for tok in chunks:
                self._sse_event({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "model": self.model_name,
                    "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                })
                time.sleep(delay)
            self._sse_event({
                "id": cid,
                "object": "chat.completion.chunk",
                "model": self.model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            })
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _proxy_chat_stream(self, raw_body: bytes):
        target = f"{self.upstream.rstrip('/')}/v1/chat/completions"
        r = urllib.request.Request(target, data=raw_body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(r, timeout=240) as resp:
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() in ("content-type", "cache-control"):
                        self.send_header(k, v)
                self.send_header("Connection", "close")
                self.close_connection = True
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                while True:
                    chunk = resp.read(256)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except Exception as e:
            self._send_json(502, {"error": f"LLM server error: {e}"})


def main():
    parser = argparse.ArgumentParser(description="Zyro AI Render Scale Backend")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "10000")))
    parser.add_argument("--upstream", type=str, default=os.environ.get("LLAMA_UPSTREAM", ""))
    parser.add_argument("--workspace", type=str, default=os.environ.get("WORKSPACE_DIR", "./workspace"))
    parser.add_argument("--shell-cwd", type=str, default=os.environ.get("DATA_DIR", "."))
    parser.add_argument("--model", type=str, default=os.environ.get("MODEL_ALIAS", DEFAULT_MODEL))
    parser.add_argument("--api-key", type=str, default=os.environ.get("ZYRO_API_KEY", ""))
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    ZyroServerHandler.upstream = args.upstream or None
    ZyroServerHandler.api_key = args.api_key
    ZyroServerHandler.model_name = args.model
    ZyroServerHandler.workspace = WorkspaceExecutor(Path(args.workspace))
    ZyroServerHandler.shell = PersistentRenderShell(args.shell_cwd)
    ZyroServerHandler.demo_mode = args.demo or (not args.upstream)
    ZyroServerHandler.tts_engine = ParadeeTtsEngine()
    ZyroServerHandler.tts_engine.start_background_warmup()

    server = ThreadingHTTPServer(("0.0.0.0", args.port), ZyroServerHandler)
    print("=" * 64)
    print(f"  ZYRO AI — Render Scale Server | Model: {args.model}")
    print(f"  Shell CWD : {ZyroServerHandler.shell.cwd}")
    print(f"  TTS       : {ZyroServerHandler.tts_engine.status()['engine']}")
    print(f"  Port      : {args.port}")
    print("=" * 64)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
