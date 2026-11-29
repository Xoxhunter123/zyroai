#!/usr/bin/env python3
"""
Zyro AI — Cloud Core Backend
Features:
  1. High-Speed LLM Streaming (/v1/chat/completions) with auto-injected server memory
  2. Paradee Neural TTS Engine (/v1/tts, /v1/tts/voices) — 35MB FP32 ONNX, 6 studio voices
  3. Live Streaming Termux-Style Shell (/v1/shell/stream, /v1/shell/kill, /v1/shell/state, /v1/shell/reset)
     Streams stdout/stderr line-by-line in real time with persistent cd/cwd & Ctrl+C support!
  4. Persistent Server-Side Memory & Chat History Sync (/data/zyro_memory.db)
     (/v1/memory/facts, /v1/memory/conversations)
"""

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import argparse
import io
import json
import os
import platform
import re
import signal
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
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


class ServerMemoryStore:
    """Persistent SQLite memory & chat history stored inside /data/zyro_memory.db."""

    def __init__(self, db_path: Path):
        self._lock = threading.Lock()
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_facts (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS synced_conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    is_pinned INTEGER NOT NULL DEFAULT 0,
                    messages_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def list_facts(self) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT id, content, created_at FROM memory_facts ORDER BY created_at DESC").fetchall()
            return [{"id": r["id"], "content": r["content"], "created_at": r["created_at"]} for r in rows]

    def add_fact(self, content: str) -> dict:
        item = {"id": str(uuid.uuid4()), "content": content.strip(), "created_at": int(time.time() * 1000)}
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO memory_facts (id, content, created_at) VALUES (?, ?, ?)",
                (item["id"], item["content"], item["created_at"]),
            )
            conn.commit()
        return item

    def delete_fact(self, fact_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM memory_facts WHERE id = ?", (fact_id,))
            conn.commit()
            return cur.rowcount > 0

    def list_conversations(self) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at, is_pinned, messages_json FROM synced_conversations ORDER BY is_pinned DESC, updated_at DESC"
            ).fetchall()
            out = []
            for r in rows:
                try:
                    msgs = json.loads(r["messages_json"])
                except Exception:
                    msgs = []
                out.append({
                    "id": r["id"],
                    "title": r["title"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                    "is_pinned": bool(r["is_pinned"]),
                    "messages": msgs,
                })
            return out

    def upsert_conversation(self, payload: dict):
        cid = str(payload.get("id") or uuid.uuid4())
        title = str(payload.get("title") or "Chat")
        now = int(time.time() * 1000)
        created_at = int(payload.get("created_at") or now)
        updated_at = int(payload.get("updated_at") or now)
        is_pinned = 1 if payload.get("is_pinned") else 0
        messages_json = json.dumps(payload.get("messages") or [])
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO synced_conversations (id, title, created_at, updated_at, is_pinned, messages_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    updated_at = excluded.updated_at,
                    is_pinned = excluded.is_pinned,
                    messages_json = excluded.messages_json
                """,
                (cid, title, created_at, updated_at, is_pinned, messages_json),
            )
            conn.commit()

    def delete_conversation(self, cid: str):
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM synced_conversations WHERE id = ?", (cid,))
            conn.commit()

    def memory_prompt_block(self) -> str:
        facts = self.list_facts()
        if not facts:
            return ""
        lines = "\n".join(f"- {f['content']}" for f in facts[:30])
        return f"\n\n[Saved Personal Memory About Owner]\n{lines}"


class ParadeeTtsEngine:
    """Thread-safe Paradee Neural TTS wrapper (35MB FP32 ONNX, multi-thread CPU)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._model = None
        self._sample_rate = 24000
        self._error: str | None = None
        self._loading = False
        self._ready = False
        self.version = os.environ.get("PARADEE_VERSION", "1.3")
        self.quantized = os.environ.get("PARADEE_QUANTIZED", "false").lower() == "true"
        self.threads = int(os.environ.get("PARADEE_THREADS", "2"))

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
                try:
                    self._model = Paradee(version=self.version, quantized=self.quantized, threads=self.threads)
                except TypeError:
                    self._model = Paradee(version=self.version)
                self._sample_rate = int(SAMPLE_RATE)
                self._ready = True
                return True
            except Exception as e:
                self._error = str(e)
                return False
            finally:
                self._loading = False

    def synthesize_wav(self, text: str, voice: str = "af_heart", speed: float = 1.0) -> bytes:
        clean = self._clean_text(text)
        if not clean:
            raise ValueError("Text is empty")
        if not self._ensure_loaded():
            raise RuntimeError(self._error or "Paradee TTS unavailable")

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
        t = re.sub(r"```[\s\S]*?```", " I put the code on screen. ", t)
        t = t.replace("**", "").replace("__", "").replace("`", "").replace("###", "").replace("##", "").replace("#", "")
        t = re.sub(r"\s+", " ", t).strip()
        return t[:1800]


class LiveLinuxShell:
    """
    Real persistent streaming shell (Termux-style line-by-line output + Ctrl+C kill + persistent cwd).
    Neutral prompt identity (zyro@core).
    """

    def __init__(self, initial_cwd: str):
        self._lock = threading.Lock()
        self.initial_cwd = str(Path(initial_cwd).resolve()) if Path(initial_cwd).exists() else os.getcwd()
        self.cwd = self.initial_cwd
        self.user = "zyro"
        self.hostname = "core"
        self._active_proc: subprocess.Popen | None = None

    def state(self) -> dict:
        return {"cwd": self.cwd, "user": self.user, "hostname": self.hostname}

    def reset(self) -> dict:
        self.kill_running()
        with self._lock:
            self.cwd = self.initial_cwd
        return self.state()

    def kill_running(self) -> bool:
        proc = self._active_proc
        if proc is None or proc.poll() is not None:
            return False
        try:
            if platform.system() != "Windows":
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            else:
                proc.terminate()
            return True
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            return True

    def stream_execute(self, command: str, emit_fn):
        cmd = command.strip()
        if not cmd:
            emit_fn({"type": "done", "cwd": self.cwd, "exit_code": 0, "duration_ms": 0})
            return

        start = time.time()

        # Fast path for pure `cd`
        if cmd == "cd" or cmd.startswith("cd "):
            target_arg = cmd[2:].strip() or self.initial_cwd
            target_arg = os.path.expandvars(os.path.expanduser(target_arg))
            candidate = Path(target_arg) if Path(target_arg).is_absolute() else (Path(self.cwd) / target_arg)
            try:
                resolved = candidate.resolve()
                if resolved.exists() and resolved.is_dir():
                    self.cwd = str(resolved)
                    emit_fn({"type": "done", "cwd": self.cwd, "exit_code": 0, "duration_ms": int((time.time() - start) * 1000)})
                    return
                emit_fn({"type": "line", "text": f"bash: cd: {target_arg}: No such file or directory"})
                emit_fn({"type": "done", "cwd": self.cwd, "exit_code": 1, "duration_ms": int((time.time() - start) * 1000)})
                return
            except Exception as e:
                emit_fn({"type": "line", "text": f"cd error: {e}"})
                emit_fn({"type": "done", "cwd": self.cwd, "exit_code": 1, "duration_ms": int((time.time() - start) * 1000)})
                return

        is_posix = platform.system() != "Windows"
        marker = "__ZYRO_PWD_MARKER__"
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["DEBIAN_FRONTEND"] = "noninteractive"
        env["TERM"] = "dumb"
        env["NO_COLOR"] = "1"
        if is_posix:
            home = os.path.expanduser("~")
            extra_paths = [
                f"{home}/.opencode/bin",
                f"{home}/.local/bin",
                f"{home}/.bun/bin",
                f"{home}/.cargo/bin",
                "/data/bin",
                "/usr/local/bin",
                "/usr/bin",
                "/bin",
            ]
            env["PATH"] = ":".join(extra_paths) + ":" + env.get("PATH", "")

        ansi_re = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

        try:
            if is_posix:
                wrapped = f"{cmd}\n__ec=$?\nprintf '\\n{marker}%s\\n' \"$PWD\"\nexit $__ec"
                proc = subprocess.Popen(
                    ["bash", "-lc", wrapped],
                    cwd=self.cwd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                    start_new_session=True,
                )
            else:
                proc = subprocess.Popen(
                    cmd,
                    cwd=self.cwd,
                    shell=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )

            self._active_proc = proc
            assert proc.stdout is not None
            for raw_line in iter(proc.stdout.readline, ""):
                line = ansi_re.sub("", raw_line.rstrip("\r\n"))
                if marker in line:
                    after = line.split(marker, 1)[1].strip()
                    if after and os.path.isdir(after):
                        self.cwd = after
                    continue
                emit_fn({"type": "line", "text": line})

            proc.wait()
            rc = proc.returncode if proc.returncode is not None else 0
            emit_fn({
                "type": "done",
                "cwd": self.cwd,
                "exit_code": rc,
                "duration_ms": int((time.time() - start) * 1000),
            })
        except Exception as e:
            emit_fn({"type": "line", "text": f"Shell error: {e}"})
            emit_fn({"type": "done", "cwd": self.cwd, "exit_code": 1, "duration_ms": int((time.time() - start) * 1000)})
        finally:
            self._active_proc = None

    def execute_sync(self, command: str) -> dict:
        lines = []
        meta = {"cwd": self.cwd, "exit_code": 0, "duration_ms": 0}

        def collector(ev: dict):
            if ev["type"] == "line":
                lines.append(ev["text"])
            elif ev["type"] == "done":
                meta["cwd"] = ev["cwd"]
                meta["exit_code"] = ev["exit_code"]
                meta["duration_ms"] = ev["duration_ms"]

        self.stream_execute(command, collector)
        return {
            "ok": meta["exit_code"] == 0,
            "cwd": meta["cwd"],
            "user": self.user,
            "hostname": self.hostname,
            "output": "\n".join(lines) if lines else "(no output)",
            "exit_code": meta["exit_code"],
            "duration_ms": meta["duration_ms"],
        }


class ZyroServerHandler(BaseHTTPRequestHandler):
    upstream: str | None = None
    api_key: str = ""
    model_name: str = DEFAULT_MODEL
    shell: LiveLinuxShell = LiveLinuxShell(".")
    tts_engine: ParadeeTtsEngine = ParadeeTtsEngine()
    memory: ServerMemoryStore = ServerMemoryStore(Path("./zyro_memory.db"))
    demo_mode: bool = False
    demo_tps: float = 22.0
    _ready_cache_val: bool = False
    _ready_cache_ts: float = 0.0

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
        self.send_header("X-Accel-Buffering", "no")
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

    def _upstream_ready(self, allow_cache: bool = False) -> bool:
        if self.demo_mode or not self.upstream:
            return True
        now = time.monotonic()
        if allow_cache and (now - ZyroServerHandler._ready_cache_ts) < 5.0:
            return ZyroServerHandler._ready_cache_val
        try:
            with urllib.request.urlopen(f"{self.upstream.rstrip('/')}/health", timeout=1.5) as r:
                ok = r.status == 200
        except Exception:
            ok = False
        ZyroServerHandler._ready_cache_val = ok
        ZyroServerHandler._ready_cache_ts = now
        return ok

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
            ready = self._upstream_ready(allow_cache=True)
            boot_stage = "ready" if ready else "starting"
            try:
                if not ready and Path("/tmp/zyro_status.txt").exists():
                    boot_stage = Path("/tmp/zyro_status.txt").read_text(encoding="utf-8").strip() or "starting"
            except Exception:
                pass
            last_log = ""
            try:
                if not ready and Path("/tmp/llama.log").exists():
                    lines = Path("/tmp/llama.log").read_text(encoding="utf-8", errors="ignore").splitlines()
                    if lines:
                        last_log = lines[-1][-240:]
            except Exception:
                pass
            tts_info = self.tts_engine.status()
            self._send_json(200, {
                "status": "ok",
                "model_ready": ready,
                "stage": boot_stage,
                "mode": "demo" if self.demo_mode else "cloud-core",
                "model": self.model_name,
                "cpus": os.cpu_count() or 8,
                "tts_ready": tts_info["ready"],
                "tts_engine": tts_info["engine"],
                "shell_cwd": self.shell.cwd,
                "memory_facts": len(self.memory.list_facts()),
                "detail": last_log,
            })
            return

        if not self._check_auth():
            self._send_json(401, {"error": "Invalid API key"})
            return

        if path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{"id": self.model_name, "object": "model"}]})
            return

        if path == "/v1/tts/voices":
            self._send_json(200, self.tts_engine.status())
            return

        if path == "/v1/shell/state":
            self._send_json(200, self.shell.state())
            return

        if path == "/v1/memory/facts":
            self._send_json(200, {"facts": self.memory.list_facts()})
            return

        if path == "/v1/memory/conversations":
            self._send_json(200, {"conversations": self.memory.list_conversations()})
            return

        self._send_json(404, {"error": "Not found"})

    def do_DELETE(self):
        if not self._check_auth():
            self._send_json(401, {"error": "Invalid API key"})
            return
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        if parsed.path == "/v1/memory/facts":
            fid = qs.get("id", [""])[0]
            ok = self.memory.delete_fact(fid)
            self._send_json(200, {"ok": ok})
            return
        if parsed.path == "/v1/memory/conversations":
            cid = qs.get("id", [""])[0]
            self.memory.delete_conversation(cid)
            self._send_json(200, {"ok": True})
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

        # 1) Paradee Neural TTS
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

        # 2) Live Streaming Termux Shell (instant line-by-line SSE!)
        if path == "/v1/shell/stream":
            cmd = str(req.get("command", "")).strip()
            self._start_sse()
            try:
                self.shell.stream_execute(cmd, self._sse_event)
            except (BrokenPipeError, ConnectionResetError):
                self.shell.kill_running()
            return

        if path == "/v1/shell/kill":
            killed = self.shell.kill_running()
            self._send_json(200, {"ok": killed})
            return

        if path == "/v1/shell/exec":
            cmd = str(req.get("command", "")).strip()
            self._send_json(200, self.shell.execute_sync(cmd))
            return

        if path == "/v1/shell/reset":
            self._send_json(200, self.shell.reset())
            return

        # 3) Server-Side Persistent Memory & Chat Sync
        if path == "/v1/memory/facts":
            content = str(req.get("content", "")).strip()
            if not content:
                self._send_json(400, {"error": "Memory content is empty"})
                return
            item = self.memory.add_fact(content)
            self._send_json(200, {"fact": item})
            return

        if path == "/v1/memory/conversations":
            self.memory.upsert_conversation(req)
            self._send_json(200, {"ok": True})
            return

        # 4) Chat & Voice Streaming (auto-injects saved server memory!)
        if path == "/v1/chat/completions":
            self._handle_chat_completions(req)
            return

        self._send_json(404, {"error": "Endpoint not found"})

    def _handle_chat_completions(self, req: dict):
        # Inject persistent server memory facts into system message automatically
        mem_block = self.memory.memory_prompt_block()
        if mem_block:
            msgs = list(req.get("messages") or [])
            if msgs and msgs[0].get("role") == "system":
                msgs[0] = {"role": "system", "content": str(msgs[0].get("content", "")) + mem_block}
            else:
                msgs.insert(0, {"role": "system", "content": mem_block.strip()})
            req["messages"] = msgs

        if not self.demo_mode and self.upstream:
            if not self._upstream_ready():
                self._send_json(503, {"error": f"{self.model_name} is still loading. Try again in a few seconds."})
                return
            if "chat_template_kwargs" not in req:
                req["chat_template_kwargs"] = {"enable_thinking": False}
            req["cache_prompt"] = True
            self._proxy_chat_stream_with_keepalive(json.dumps(req).encode("utf-8"))
            return

        # Local demo stream
        last_user = next((m.get("content", "") for m in reversed(req.get("messages") or []) if m.get("role") == "user"), "")
        reply = f"Got it! You asked: {last_user}. Live streaming voice, Termux shell, and persistent server memory are all active."
        self._start_sse()
        delay = 1.0 / max(1.0, self.demo_tps)
        cid = f"chatcmpl-{int(time.time())}"
        try:
            for word in reply.split(" "):
                self._sse_event({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "model": self.model_name,
                    "choices": [{"index": 0, "delta": {"content": word + " "}, "finish_reason": None}],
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

    def _proxy_chat_stream_with_keepalive(self, raw_body: bytes):
        """
        Starts SSE response immediately, flushes token lines cleanly via readline(),
        and emits ': keepalive' heartbeats during huge prompt prefills or pauses
        so cloud edge proxies never drop long 1000+ word responses.
        """
        target = f"{self.upstream.rstrip('/')}/v1/chat/completions"
        self._start_sse()

        write_lock = threading.Lock()
        done_event = threading.Event()
        last_activity = [time.monotonic()]
        got_first_line = [False]

        def heartbeat_loop():
            while not done_event.is_set():
                interval = 4.0 if not got_first_line[0] else 12.0
                if (time.monotonic() - last_activity[0]) >= interval:
                    try:
                        with write_lock:
                            if not done_event.is_set():
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                last_activity[0] = time.monotonic()
                    except Exception:
                        return
                done_event.wait(2.0)

        hb_thread = threading.Thread(target=heartbeat_loop, daemon=True)
        hb_thread.start()

        r = urllib.request.Request(target, data=raw_body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(r, timeout=600) as resp:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    got_first_line[0] = True
                    with write_lock:
                        self.wfile.write(line)
                        self.wfile.flush()
                        last_activity[0] = time.monotonic()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            try:
                err_frame = {"choices": [{"delta": {"content": f"\n\n⚠️ Core engine error: {e}"}}]}
                with write_lock:
                    self.wfile.write(f"data: {json.dumps(err_frame)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
            except Exception:
                pass
        finally:
            done_event.set()


def main():
    parser = argparse.ArgumentParser(description="Zyro Cloud Core Server")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "10000")))
    parser.add_argument("--upstream", type=str, default=os.environ.get("LLAMA_UPSTREAM", ""))
    parser.add_argument("--workspace", type=str, default=os.environ.get("WORKSPACE_DIR", "./workspace"))
    parser.add_argument("--shell-cwd", type=str, default=os.environ.get("DATA_DIR", "."))
    parser.add_argument("--memory-db", type=str, default=os.environ.get("MEMORY_DB", ""))
    parser.add_argument("--model", type=str, default=os.environ.get("MODEL_ALIAS", DEFAULT_MODEL))
    parser.add_argument("--api-key", type=str, default=os.environ.get("ZYRO_API_KEY", ""))
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    mem_path = Path(args.memory_db) if args.memory_db else (Path(args.shell_cwd) / "zyro_memory.db")
    ZyroServerHandler.upstream = args.upstream or None
    ZyroServerHandler.api_key = args.api_key
    ZyroServerHandler.model_name = args.model
    ZyroServerHandler.shell = LiveLinuxShell(args.shell_cwd)
    ZyroServerHandler.memory = ServerMemoryStore(mem_path)
    ZyroServerHandler.demo_mode = args.demo or (not args.upstream)
    ZyroServerHandler.tts_engine = ParadeeTtsEngine()
    ZyroServerHandler.tts_engine.start_background_warmup()

    server = ThreadingHTTPServer(("0.0.0.0", args.port), ZyroServerHandler)
    print(f"[Zyro Core] Live on :{args.port} | Model={args.model} | Shell={ZyroServerHandler.shell.cwd} | Memory={mem_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
