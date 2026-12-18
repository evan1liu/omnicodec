"""Local 0-CU Dev Controller & Transparent Reverse Proxy for OmniCodec Studio (`127.0.0.1:8000`).

Keeps `http://127.0.0.1:8000` ALWAYS online on your Mac (0 compute units/hr!) while controlling
a dedicated Colab NVIDIA H100 (or A100 fallback) inference VM (`omni-studio`) tunneled on `:8001`:
  - `POST /api/dev/gpu/stop`  -> Immediately stops `omni-studio` (0 CU/hr!) while Studio + Live Training Rail stay up.
  - `POST /api/dev/gpu/start` -> Spins up `omni-studio` on H100 (or A100 fallback), opens persistent SSH keepalive
                                 tunnel on `:8001`, uploads lightweight code + ALL newest local `models/omni_*.pt`,
                                 downloads base checkpoints at 10 Gbps, starts uvicorn, and syncs live!
  - All `/api/compress*`, `/api/inspect*`, `/api/job*`, `/api/decompress*`, `/api/files*`, `/api/internal/*`
    requests stream transparently to the cloud H100/A100 GPU with zero buffering overhead.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from omnicodec import __version__
from omnicodec.presets import DEFAULT_PRESETS, load_quality_presets, save_quality_presets
from omnicodec.server.app import STATIC_DIR, api_models_status

REPO_ROOT = Path(__file__).resolve().parents[2]
TUNNEL_PORT = 8001
LOCAL_STUDIO_PORT = int(os.environ.get("OMNI_LOCAL_STUDIO_PORT", "8002"))
LOCAL_STUDIO_URL = f"http://127.0.0.1:{LOCAL_STUDIO_PORT}"
DIRECT_UPSTREAM = os.environ.get("OMNI_DIRECT_UPSTREAM_URL", "").strip().rstrip("/")
UPSTREAM = DIRECT_UPSTREAM or f"http://127.0.0.1:{TUNNEL_PORT}"
SSH_KEY = Path.home() / ".ssh" / "badger_oracle"
SSH_PUB = Path.home() / ".ssh" / "badger_oracle.pub"
STUDIO_CTL = "/tmp/omni_studio_ctl"
SESSION_NAME = "omni-studio"

app = FastAPI(title="OmniCodec Local Dev GPU Controller")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def _allow_hive_workspace_embed(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
    resp.headers["Access-Control-Allow-Private-Network"] = "true"
    resp.headers["Content-Security-Policy"] = "frame-ancestors *"
    return resp

_STATE_LOCK = threading.Lock()
_USER_STOPPED = False
_CONSEC_CONN_FAILS = 0
_LAST_AUTO_REBIND = 0.0
_REBIND_LOCK = threading.Lock()
_GPU_STATE: dict[str, Any] = {
    "state": "stopped",  # online | starting | stopping | stopped
    "message": "Cloud GPU Stopped · 0 units/hr",
    "gpu_name": "",
    "error": None,
}
_TUNNEL_PROC: subprocess.Popen | None = None
_TUNNEL_STOP_EVENT = threading.Event()
_LOCAL_STUDIO_PROC: subprocess.Popen | None = None
_LOCAL_ALIVE_CACHE: tuple[float, bool] = (0.0, False)
_HTTP_CLIENTS: dict[int, httpx.AsyncClient] = {}
_LOCAL_CLIENTS: dict[int, httpx.AsyncClient] = {}
_CF_CLIENTS: dict[int, httpx.AsyncClient] = {}
_CF_URL: str | None = None
_CF_CHECKED_AT: float = 0.0
_CF_LOCK = threading.Lock()
_UPLOAD_PROGRESS: dict[str, dict[str, Any]] = {}


def _get_http_client() -> httpx.AsyncClient:
    lid = id(asyncio.get_running_loop())
    c = _HTTP_CLIENTS.get(lid)
    if c is None:
        c = httpx.AsyncClient(
            base_url=UPSTREAM,
            timeout=None,
            trust_env=False,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        _HTTP_CLIENTS[lid] = c
    return c


def _get_local_client() -> httpx.AsyncClient:
    lid = id(asyncio.get_running_loop())
    c = _LOCAL_CLIENTS.get(lid)
    if c is None:
        c = httpx.AsyncClient(
            base_url=LOCAL_STUDIO_URL,
            timeout=None,
            trust_env=False,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        _LOCAL_CLIENTS[lid] = c
    return c


def _local_studio_alive(force: bool = False) -> bool:
    """Fast check whether the 0-CU local Apple Silicon/CPU Studio backend (:8002) is serving."""
    global _LOCAL_ALIVE_CACHE
    now = time.time()
    if not force and (now - _LOCAL_ALIVE_CACHE[0]) < 3.0:
        return _LOCAL_ALIVE_CACHE[1]
    ok = False
    try:
        r = httpx.get(f"{LOCAL_STUDIO_URL}/api/health", timeout=0.6, trust_env=False)
        ok = r.status_code == 200
    except Exception:
        ok = False
    _LOCAL_ALIVE_CACHE = (now, ok)
    return ok


def _start_local_studio_fallback() -> None:
    """Spawn always-on 0-CU local Studio worker on :8002 (Apple Silicon MPS, lazy model load)."""
    global _LOCAL_STUDIO_PROC
    if _local_studio_alive(force=True):
        return
    env = dict(
        os.environ,
        PYTHONPATH=str(REPO_ROOT),
        OMNI_DISABLE_PREWARM="1",
        OMNI_DISABLE_COMPILE="1",
        OMNI_DISABLE_VLM="1",
    )
    log_f = open("/tmp/omni_local_studio_8002.log", "wb")
    _LOCAL_STUDIO_PROC = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "omnicodec.server.app:app", "--host", "127.0.0.1", "--port", str(LOCAL_STUDIO_PORT), "--log-level", "warning"],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )

    def _cleanup() -> None:
        if _LOCAL_STUDIO_PROC is not None and _LOCAL_STUDIO_PROC.poll() is None:
            try:
                _LOCAL_STUDIO_PROC.terminate()
                _LOCAL_STUDIO_PROC.wait(timeout=3)
            except Exception:
                try:
                    _LOCAL_STUDIO_PROC.kill()
                except Exception:
                    pass

    atexit.register(_cleanup)


def _get_cf_client() -> httpx.AsyncClient:
    lid = id(asyncio.get_running_loop())
    c = _CF_CLIENTS.get(lid)
    if c is None:
        c = httpx.AsyncClient(
            timeout=None,
            trust_env=False,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        _CF_CLIENTS[lid] = c
    return c


def _discover_cf_url_sync(force: bool = False) -> str | None:
    """Discover or start a direct cloudflared HTTP/2 tunnel on omni-train (15-20x faster than Colab SSH WebSocket!)."""
    global _CF_URL, _CF_CHECKED_AT
    if DIRECT_UPSTREAM.startswith("https://"):
        return DIRECT_UPSTREAM
    now = time.time()
    with _CF_LOCK:
        if not force and _CF_URL and (now - _CF_CHECKED_AT) < 120.0:
            return _CF_URL
    if not _train_ctl_alive():
        return None
    try:
        r = subprocess.run(
            [
                "ssh", "-S", TRAIN_CTL, "-o", "BatchMode=yes", f"root@{TRAIN_SESSION}",
                "python3 -c 'import re, subprocess, time, os; "
                "p1=\"/tmp/cf_h2.log\"; p2=\"/workspace/cloudflared.log\"; "
                "ps=subprocess.run([\"pgrep\",\"-f\",\"cloudflared tunnel\"],capture_output=True).returncode==0; "
                "txt=\"\".join(open(p,\"rb\").read().decode(\"utf-8\",\"ignore\") for p in (p1, p2) if ps and os.path.exists(p)); "
                "m=re.search(r\"https://[a-z0-9-]+\\.trycloudflare\\.com\", txt); "
                "print(m.group(0)) if m else print(\"NEED_START\")'",
            ],
            capture_output=True, text=True, timeout=8,
        )
        out = r.stdout.strip()
        if out.startswith("https://"):
            with _CF_LOCK:
                _CF_URL = out
                _CF_CHECKED_AT = now
            return out
        # Start cloudflared --protocol http2 if installed on VM
        r2 = subprocess.run(
            [
                "ssh", "-S", TRAIN_CTL, "-o", "BatchMode=yes", f"root@{TRAIN_SESSION}",
                "python3 -c 'import re, subprocess, time, os; "
                "binp=\"/usr/local/bin/cloudflared\"; "
                "assert os.path.exists(binp); "
                "subprocess.run([\"pkill\",\"-f\",\"cloudflared tunnel\"], stderr=subprocess.DEVNULL); "
                "time.sleep(0.3); "
                "subprocess.Popen([binp,\"tunnel\",\"--no-autoupdate\",\"--protocol\",\"http2\",\"--url\",\"http://127.0.0.1:8000\"], "
                "stdin=subprocess.DEVNULL, stdout=open(\"/tmp/cf_h2.log\",\"wb\"), stderr=subprocess.STDOUT, start_new_session=True); "
                "for _ in range(30): "
                "  txt=open(\"/tmp/cf_h2.log\",\"rb\").read().decode(\"utf-8\",\"ignore\"); "
                "  m=re.search(r\"https://[a-z0-9-]+\\.trycloudflare\\.com\", txt); "
                "  if m: print(m.group(0)); break\n"
                "  time.sleep(0.4)'",
            ],
            capture_output=True, text=True, timeout=20,
        )
        url2 = r2.stdout.strip()
        if url2.startswith("https://"):
            with _CF_LOCK:
                _CF_URL = url2
                _CF_CHECKED_AT = time.time()
            print(f"[gpu_proxy] Direct cloudflared HTTP/2 data plane active: {url2}", flush=True)
            return url2
    except Exception:
        pass
    return _CF_URL


def _set_state(state: str, message: str, gpu_name: str | None = None, error: str | None = None) -> None:
    with _STATE_LOCK:
        _GPU_STATE["state"] = state
        _GPU_STATE["message"] = message
        if gpu_name is not None:
            _GPU_STATE["gpu_name"] = gpu_name
        _GPU_STATE["error"] = error
    print(f"[gpu_proxy {time.strftime('%H:%M:%S')}] state={state} gpu={gpu_name or _GPU_STATE['gpu_name']} msg={message}" + (f" err={error}" if error else ""), flush=True)


def _probe_upstream_sync(timeout: float = 1.8) -> dict[str, Any] | None:
    try:
        r = httpx.get(f"{UPSTREAM}/api/health", timeout=timeout, trust_env=False)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def _kill_tunnel() -> None:
    global _TUNNEL_PROC
    _TUNNEL_STOP_EVENT.set()
    if _TUNNEL_PROC is not None:
        try:
            _TUNNEL_PROC.terminate()
            _TUNNEL_PROC.wait(timeout=3)
        except Exception:
            try:
                _TUNNEL_PROC.kill()
            except Exception:
                pass
        _TUNNEL_PROC = None
    # Also clean up any orphaned ControlMaster socket for omni-studio
    try:
        subprocess.run(["ssh", "-O", "exit", "-S", STUDIO_CTL, f"root@{SESSION_NAME}"], capture_output=True, timeout=4)
    except Exception:
        pass
    Path(STUDIO_CTL).unlink(missing_ok=True)


def _start_tunnel_loop() -> None:
    """Persistent auto-reconnecting SSH ControlMaster + port forward :8001 -> omni-studio:8000."""
    global _TUNNEL_PROC
    _TUNNEL_STOP_EVENT.clear()

    def _runner() -> None:
        global _TUNNEL_PROC
        while not _TUNNEL_STOP_EVENT.is_set():
            Path(STUDIO_CTL).unlink(missing_ok=True)
            # Never auto-spawn a stray CPU VM if Colab reclaimed the GPU session while offline
            try:
                sess = subprocess.run(["colab", "--auth", "adc", "sessions"], capture_output=True, text=True, timeout=15).stdout
                if not any(f"[{SESSION_NAME}]" in ln and any(g in ln for g in ("A100", "H100", "G4")) for ln in sess.splitlines()):
                    with _STATE_LOCK:
                        is_starting = _GPU_STATE["state"] == "starting"
                    if not is_starting:
                        _set_state("stopped", "Cloud GPU Stopped · 0 units/hr")
                        break
                    time.sleep(2.0)
                    continue
            except Exception:
                time.sleep(5.0)
                continue
            cmd = [
                "ssh", "-N", "-M", "-S", STUDIO_CTL, "-o", "ControlPersist=no",
                "-L", f"127.0.0.1:{TUNNEL_PORT}:127.0.0.1:8000",
                "-i", str(SSH_KEY),
                "-o", "ExitOnForwardFailure=yes",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=3",
                "-o", f"ProxyCommand=colab --auth adc ssh --proxy-mode -s {SESSION_NAME} -i {SSH_PUB}",
                f"root@{SESSION_NAME}",
            ]
            try:
                _TUNNEL_PROC = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                _TUNNEL_PROC.wait()
            except Exception:
                pass
            if _TUNNEL_STOP_EVENT.is_set():
                break
            time.sleep(2.5)

    threading.Thread(target=_runner, daemon=True).start()


def _wait_ssh_ready(timeout: float = 90.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if Path(STUDIO_CTL).exists():
            rc = subprocess.run(
                ["ssh", "-O", "check", "-S", STUDIO_CTL, f"root@{SESSION_NAME}"],
                capture_output=True,
                timeout=5,
            ).returncode
            if rc == 0:
                return True
        time.sleep(1.5)
    return False


def _make_code_tarball() -> Path:
    tmp = Path(tempfile.gettempdir()) / "omnicodec_studio_code.tar.gz"
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in ["omnicodec", "pyproject.toml"]:
            p = REPO_ROOT / rel
            if not p.exists():
                continue
            def _filt(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
                if "__pycache__" in ti.name or ti.name.endswith(".pyc") or ".DS_Store" in ti.name:
                    return None
                return ti
            tf.add(p, arcname=rel, filter=_filt)
    return tmp


TRAIN_CTL = "/tmp/omni_train_ctl"
TRAIN_SESSION = "omni-train"


def _train_ctl_alive() -> bool:
    if not Path(TRAIN_CTL).exists():
        return False
    try:
        return subprocess.run(
            ["ssh", "-O", "check", "-S", TRAIN_CTL, f"root@{TRAIN_SESSION}"],
            capture_output=True, timeout=4,
        ).returncode == 0
    except Exception:
        return False


def _rebind_train_port_forward() -> bool:
    """Attach/restore local :8001 -> omni-train:8000 port forward over active ControlMaster (<0.1s)."""
    if not _train_ctl_alive():
        return False
    subprocess.run(
        ["ssh", "-O", "cancel", "-L", f"127.0.0.1:{TUNNEL_PORT}:127.0.0.1:8000", "-S", TRAIN_CTL, f"root@{TRAIN_SESSION}"],
        capture_output=True, timeout=5,
    )
    r = subprocess.run(
        ["ssh", "-O", "forward", "-L", f"127.0.0.1:{TUNNEL_PORT}:127.0.0.1:8000", "-S", TRAIN_CTL, f"root@{TRAIN_SESSION}"],
        capture_output=True, timeout=10,
    )
    return r.returncode == 0


def _spawn_remote_studio_uvicorn(ctl: str = TRAIN_CTL, session: str = TRAIN_SESSION) -> None:
    """Spawn uvicorn cleanly detached with ALL FDs closed so ssh never hangs/times out."""
    py_launch = (
        "python3 -c 'import os, subprocess; "
        "env = dict(os.environ, PYTHONPATH=\"/content/omnicodec\", "
        "PYTORCH_CUDA_ALLOC_CONF=\"expandable_segments:True\", OMNI_DISABLE_COMPILE=\"1\"); "
        "log = open(\"/tmp/omni_studio_server.log\", \"wb\"); "
        "subprocess.Popen([\"uvicorn\", \"omnicodec.server.app:app\", \"--host\", \"127.0.0.1\", \"--port\", \"8000\"], "
        "cwd=\"/content/omnicodec\", env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, "
        "close_fds=True, start_new_session=True)'"
    )
    subprocess.run(
        ["ssh", "-n", "-S", ctl, "-o", "ControlMaster=no", f"root@{session}", py_launch],
        check=True, timeout=20,
    )


def _ensure_train_online_sync() -> dict[str, Any] | None:
    """Auto-heal local :8001 forward (and remote uvicorn if needed) whenever omni-train is alive."""
    global _LAST_AUTO_REBIND, _CONSEC_CONN_FAILS
    if _USER_STOPPED or not _train_ctl_alive():
        return None
    with _REBIND_LOCK:
        now = time.time()
        if now - _LAST_AUTO_REBIND < 8.0:
            return _probe_upstream_sync(timeout=1.5)
        _LAST_AUTO_REBIND = now
        if _rebind_train_port_forward():
            up = _probe_upstream_sync(timeout=2.0)
            if up and up.get("status") == "ok":
                _CONSEC_CONN_FAILS = 0
                gname = up.get("gpu_name") or "Cloud GPU"
                _set_state("online", f"{gname} Ready", gpu_name=gname)
                return up
        # Remote uvicorn may not be running yet — start cleanly detached and re-probe
        try:
            _spawn_remote_studio_uvicorn()
            _rebind_train_port_forward()
            for _ in range(12):
                time.sleep(1.0)
                up = _probe_upstream_sync(timeout=2.0)
                if up and up.get("status") == "ok":
                    _CONSEC_CONN_FAILS = 0
                    gname = up.get("gpu_name") or "Cloud GPU"
                    _set_state("online", f"{gname} Ready", gpu_name=gname)
                    return up
        except Exception:
            pass
    return None


def _start_on_active_a100_host() -> bool:
    """Attach Studio inference directly onto our active Blackwell/H100 `omni-train` VM (0 extra CU/hr!)."""
    if not _train_ctl_alive():
        return False
    # Fast-path: if uvicorn is already alive on omni-train, just restore the SSH forward in <0.2s!
    if _rebind_train_port_forward():
        up = _probe_upstream_sync(timeout=2.0)
        if up and up.get("status") == "ok":
            gname = up.get("gpu_name") or "Cloud GPU"
            _set_state("online", f"{gname} Ready", gpu_name=gname)
            return True
    _set_state("starting", "Attaching Studio directly to active Cloud GPU (0 extra units/hr)…", gpu_name="NVIDIA Blackwell G4 / H100")
    tar_p = _make_code_tarball()
    subprocess.run(
        ["scp", "-q", "-o", f"ControlPath={TRAIN_CTL}", str(tar_p), f"root@{TRAIN_SESSION}:/content/omnicodec_studio_code.tar.gz"],
        check=True, timeout=30,
    )
    setup_cmd = (
        "cd /content/omnicodec && tar -xzf /content/omnicodec_studio_code.tar.gz -C /content/omnicodec && "
        "python3 -c 'import fastapi, uvicorn, pillow_heif, constriction, lpips, transformers, soundfile, av, zstandard, brotli' 2>/dev/null || "
        "pip install -q fastapi uvicorn python-multipart pillow-heif constriction lpips transformers soundfile av opencv-python-headless zstandard brotli"
    )
    subprocess.run(["ssh", "-n", "-S", TRAIN_CTL, "-o", "ControlMaster=no", f"root@{TRAIN_SESSION}", setup_cmd], check=True, timeout=180)
    subprocess.run(["ssh", "-n", "-S", TRAIN_CTL, "-o", "ControlMaster=no", f"root@{TRAIN_SESSION}", "pkill -9 -f '[u]vicorn omnicodec.server.app' || true"], capture_output=True, timeout=10)
    time.sleep(0.5)
    _spawn_remote_studio_uvicorn()
    if not _rebind_train_port_forward():
        return False
    t0 = time.time()
    while time.time() - t0 < 45.0:
        up = _probe_upstream_sync(timeout=2.0)
        if up and up.get("status") == "ok":
            gname = up.get("gpu_name") or "Cloud GPU"
            _set_state("online", f"{gname} Ready", gpu_name=gname)
            return True
        time.sleep(1.2)
    return False


def _start_gpu_worker() -> None:
    try:
        # 1. Check if already alive!
        up = _probe_upstream_sync()
        if up and up.get("status") == "ok":
            _set_state("online", "Graphics Card Ready", gpu_name=up.get("gpu_name", ""))
            return

        # 2. If our active A100-80GB training VM is running (Colab limits 1 A100/H100 VM per account!),
        #    serve Studio directly on its 65 GB free A100-80GB VRAM at 0 extra CU/hr + 0-lag live weights!
        if _train_ctl_alive():
            if _start_on_active_a100_host():
                return

        _set_state("starting", "Requesting Cloud GPU on Colab (H100 / Blackwell G4 / A100)…")
        # Check if session already exists
        sess_out = subprocess.run(["colab", "--auth", "adc", "sessions"], capture_output=True, text=True, timeout=20).stdout
        has_sess = any(f"[{SESSION_NAME}]" in ln and any(g in ln for g in ("A100", "H100", "G4")) for ln in sess_out.splitlines())
        if not has_sess:
            if f"[{SESSION_NAME}]" in sess_out:
                subprocess.run(["colab", "--auth", "adc", "stop", "-s", SESSION_NAME], capture_output=True, timeout=20)
            got_gpu = False
            last_err = ""
            fast_env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES="0", COLAB_CLI_REQUEST_TIMEOUT="90")
            for label, gpu_code, t_lim in [
                ("NVIDIA H100", "H100", 50),
                ("NVIDIA G4 Blackwell", "G4", 50),
                ("NVIDIA A100", "A100", 95),
            ]:
                _set_state("starting", f"Launching {label} on Colab…")
                try:
                    res = subprocess.run(
                        ["colab", "--auth", "adc", "new", "-s", SESSION_NAME, "--gpu", gpu_code],
                        capture_output=True, text=True, timeout=t_lim, env=fast_env,
                    )
                    chk = subprocess.run(["colab", "--auth", "adc", "sessions"], capture_output=True, text=True, timeout=20).stdout
                    if any(f"[{SESSION_NAME}]" in ln and any(g in ln for g in ("A100", "H100", "G4")) for ln in chk.splitlines()):
                        got_gpu = True
                        break
                    if f"[{SESSION_NAME}]" in chk:
                        subprocess.run(["colab", "--auth", "adc", "stop", "-s", SESSION_NAME], capture_output=True, timeout=15)
                    raw_err = (res.stderr or res.stdout).strip()
                    last_err = raw_err[-300:] if raw_err else f"{label} unavailable"
                except subprocess.TimeoutExpired:
                    chk = subprocess.run(["colab", "--auth", "adc", "sessions"], capture_output=True, text=True, timeout=20).stdout
                    if any(f"[{SESSION_NAME}]" in ln and any(g in ln for g in ("A100", "H100", "G4")) for ln in chk.splitlines()):
                        got_gpu = True
                        break
                    subprocess.run(["colab", "--auth", "adc", "stop", "-s", SESSION_NAME], capture_output=True, timeout=15)
                    last_err = f"{label} timed out after {t_lim}s"
            if not got_gpu:
                low_err = last_err.lower()
                if any(k in low_err for k in ("503", "capacity", "precondition", "timed out", "unavailable")):
                    clean_err = (
                        "Google Colab H100, G4, and A100 are temporarily at capacity (HTTP 503). "
                        + (".omni Studio is active locally on Apple Silicon (0 units/hr)." if _local_studio_alive(force=True) else "Retry shortly.")
                    )
                else:
                    clean_err = last_err.splitlines()[-1][:220] if last_err else "Colab GPU allocation failed"
                _set_state("stopped", "Colab GPUs temporarily at capacity", error=clean_err)
                return

        _set_state("starting", "Opening persistent SSH tunnel to Cloud GPU…")
        _kill_tunnel()
        _start_tunnel_loop()
        if not _wait_ssh_ready(timeout=90.0):
            _set_state("stopped", "SSH tunnel timed out", error="Could not establish SSH tunnel to omni-studio")
            return

        # Check GPU name immediately
        g_out = subprocess.run(
            ["ssh", "-n", "-S", STUDIO_CTL, "-o", "ControlMaster=no", f"root@{SESSION_NAME}", "nvidia-smi --query-gpu=name --format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip()
        gpu_clean = g_out.replace("-SXM4-80GB", "").replace("-SXM4-40GB", "").replace(" 80GB HBM3", "").replace(" PCIe", "").strip() or "NVIDIA GPU"

        _set_state("starting", f"{gpu_clean} online — syncing code & dependencies…", gpu_name=gpu_clean)
        tar_p = _make_code_tarball()
        subprocess.run(
            ["ssh", "-n", "-S", STUDIO_CTL, "-o", "ControlMaster=no", f"root@{SESSION_NAME}", "mkdir -p /content/omnicodec/models /workspace"],
            check=True, timeout=20,
        )
        subprocess.run(
            ["scp", "-q", "-o", f"ControlPath={STUDIO_CTL}", str(tar_p), f"root@{SESSION_NAME}:/content/omnicodec_code.tar.gz"],
            check=True, timeout=60,
        )

        # Extract code, sparse-clone PULSE repo, & install any missing V5.4/V7 runtime packages on Colab 10Gbps network
        setup_cmd = (
            "cd /content/omnicodec && tar -xzf /content/omnicodec_code.tar.gz -C /content/omnicodec && "
            "(test -d /workspace/GenCodec/PULSE || "
            "(git clone --depth 1 --filter=blob:none --sparse https://github.com/microsoft/GenCodec.git /workspace/GenCodec && "
            "git -C /workspace/GenCodec sparse-checkout set PULSE)) && "
            "(python3 -c 'import constriction, fastapi, uvicorn, pillow_heif, pillow_avif, lpips, transformers, soundfile, av, zstandard, brotli, dac, safetensors, huggingface_hub, pybind11' 2>/dev/null || "
            "pip install -q constriction fastapi uvicorn python-multipart pillow-heif pillow-avif-plugin lpips transformers soundfile av opencv-python-headless zstandard brotli descript-audio-codec safetensors huggingface-hub pybind11) && "
            "(cd /workspace/GenCodec/PULSE && (python3 -c 'import MLCodec_extensions_cpp' 2>/dev/null || python3 setup.py build_ext --inplace -q))"
        )
        subprocess.run(["ssh", "-n", "-S", STUDIO_CTL, "-o", "ControlMaster=no", f"root@{SESSION_NAME}", setup_cmd], check=True, timeout=240)

        # Pull ALL newest V5.4 / V7 / V5.2 production weights directly on Colab's 10 Gbps network (never slow Mac upload!)
        _set_state("starting", f"Pulling latest V5.4 / V7 / V5.2 weights to {gpu_clean} (10 Gbps)…", gpu_name=gpu_clean)
        hf_pull_cmd = (
            "python3 -c 'from huggingface_hub import snapshot_download; "
            "snapshot_download(\"evan1liu/omnicodec-weights\", local_dir=\"/content/omnicodec/models\", "
            "allow_patterns=[\"omni_image_v5_pulse/*\", \"omni_audio_v7_prior.pt\", \"omni_audio_v7_flow.pt\", "
            "\"omni_video_dcvc_uf.pt\", \"omni_video_v5_refiner.pt\"])'"
        )
        subprocess.run(["ssh", "-n", "-S", STUDIO_CTL, "-o", "ControlMaster=no", f"root@{SESSION_NAME}", hf_pull_cmd], check=True, timeout=180)

        # Sync tiny local telemetry & preset overrides (<10 KB)
        local_models = REPO_ROOT / "models"
        tiny_sync = [p for p in (local_models / "training_status.json", local_models / "quality_presets.json") if p.exists()]
        if tiny_sync:
            subprocess.run(
                ["scp", "-q", "-o", f"ControlPath={STUDIO_CTL}"] + [str(p) for p in tiny_sync] + [f"root@{SESSION_NAME}:/content/omnicodec/models/"],
                check=True, timeout=30,
            )

        # Start uvicorn cleanly detached (close_fds=True, start_new_session=True -> returns in <0.3s, never hangs!)
        _set_state("starting", f"Booting Studio server on {gpu_clean}…", gpu_name=gpu_clean)
        subprocess.run(["ssh", "-n", "-S", STUDIO_CTL, "-o", "ControlMaster=no", f"root@{SESSION_NAME}", "pkill -9 -f '[u]vicorn omnicodec.server.app' || true"], capture_output=True, timeout=10)
        time.sleep(0.5)
        _spawn_remote_studio_uvicorn(ctl=STUDIO_CTL, session=SESSION_NAME)

        t0 = time.time()
        while time.time() - t0 < 60.0:
            up = _probe_upstream_sync(timeout=2.0)
            if up and up.get("status") == "ok":
                _set_state("online", f"{gpu_clean} Ready", gpu_name=up.get("gpu_name") or gpu_clean)
                return
            time.sleep(1.5)
        _set_state("stopped", "Studio server did not respond in time", error="Timed out waiting for uvicorn on omni-studio")
    except Exception as exc:
        _set_state("stopped", f"Start failed: {exc}", error=str(exc))


def _stop_gpu_worker() -> None:
    try:
        _set_state("stopping", "Stopping Studio Cloud GPU…")
        _kill_tunnel()
        if _train_ctl_alive():
            subprocess.run(
                ["ssh", "-S", TRAIN_CTL, f"root@{TRAIN_SESSION}", "pkill -9 -f 'uvicorn omnicodec.server.app' || true"],
                capture_output=True, timeout=10,
            )
            subprocess.run(
                ["ssh", "-O", "cancel", "-L", f"127.0.0.1:{TUNNEL_PORT}:127.0.0.1:8000", "-S", TRAIN_CTL, f"root@{TRAIN_SESSION}"],
                capture_output=True, timeout=5,
            )
        subprocess.run(["colab", "--auth", "adc", "stop", "-s", SESSION_NAME], capture_output=True, text=True, timeout=30)
    finally:
        _set_state("stopped", "Cloud GPU Stopped · 0 extra units/hr", gpu_name="")


@app.on_event("startup")
async def _startup() -> None:
    _get_http_client()
    _get_cf_client()
    # Check if omni-studio is already up or needs auto-attach on boot
    def _init_check() -> None:
        up = _probe_upstream_sync(timeout=1.5)
        if up and up.get("status") == "ok":
            _set_state("online", "Graphics Card Ready", gpu_name=up.get("gpu_name", ""))
            _discover_cf_url_sync()
        elif _train_ctl_alive() and _ensure_train_online_sync():
            _discover_cf_url_sync()
        else:
            sess_out = subprocess.run(["colab", "--auth", "adc", "sessions"], capture_output=True, text=True, timeout=15).stdout
            if SESSION_NAME in sess_out:
                _start_gpu_worker()
            else:
                _set_state("stopped", "Cloud GPU Stopped · 0 units/hr", gpu_name="")
    threading.Thread(target=_init_check, daemon=True).start()


@app.on_event("shutdown")
async def _shutdown() -> None:
    lid = id(asyncio.get_running_loop())
    if lid in _HTTP_CLIENTS:
        await _HTTP_CLIENTS.pop(lid).aclose()
    if lid in _LOCAL_CLIENTS:
        await _LOCAL_CLIENTS.pop(lid).aclose()
    if lid in _CF_CLIENTS:
        await _CF_CLIENTS.pop(lid).aclose()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(
        (STATIC_DIR / "index.html").read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/static/{name}")
def static_asset(name: str) -> Response:
    p = STATIC_DIR / Path(name).name
    if not p.is_file() or p.suffix not in {".js", ".css"}:
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    return Response(
        p.read_text(encoding="utf-8"),
        media_type="application/javascript" if p.suffix == ".js" else "text/css",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/health")
async def health() -> JSONResponse:
    global _CONSEC_CONN_FAILS
    with _STATE_LOCK:
        cur = dict(_GPU_STATE)
        user_stopped = _USER_STOPPED
    if cur["state"] in ("starting", "stopping"):
        return JSONResponse({
            "status": cur["state"],
            "version": __version__,
            "device": "cuda",
            "gpu_name": cur["gpu_name"],
            "gpu_state": cur["state"],
            "gpu_message": cur["message"],
            "gpu_control_available": True,
        })
    if user_stopped:
        return JSONResponse({
            "status": "stopped",
            "version": __version__,
            "device": "stopped",
            "gpu_name": "",
            "gpu_state": "stopped",
            "gpu_message": "Cloud GPU Stopped · 0 extra units/hr",
            "gpu_control_available": True,
        })
    # Live probe upstream — NEVER flip to 'stopped' on a busy timeout! Only after 5 hard ConnectErrors.
    try:
        r = await _get_http_client().get("/api/health", timeout=10.0)
        if r.status_code == 200:
            j = r.json()
            j["gpu_state"] = "online"
            j["gpu_control_available"] = True
            _CONSEC_CONN_FAILS = 0
            _set_state("online", "Graphics Card Ready", gpu_name=j.get("gpu_name", ""))
            return JSONResponse(j)
    except httpx.TimeoutException:
        # Upstream is busy running heavy inference (e.g. 24MP image / 2hr audio) -> still ONLINE!
        if cur["state"] == "online":
            return JSONResponse({
                "status": "ok",
                "version": __version__,
                "device": "cuda",
                "gpu_name": cur["gpu_name"] or "NVIDIA A100",
                "gpu_state": "online",
                "gpu_control_available": True,
            })
    except Exception:
        # Auto-heal dropped SSH forward on active omni-train before ever declaring Studio paused!
        if not user_stopped and _train_ctl_alive():
            healed = await asyncio.to_thread(_ensure_train_online_sync)
            if healed and healed.get("status") == "ok":
                healed["gpu_state"] = "online"
                healed["gpu_control_available"] = True
                return JSONResponse(healed)
        _CONSEC_CONN_FAILS += 1
        if cur["state"] == "online" and _CONSEC_CONN_FAILS < 5:
            return JSONResponse({
                "status": "ok",
                "version": __version__,
                "device": "cuda",
                "gpu_name": cur["gpu_name"] or "NVIDIA A100",
                "gpu_state": "online",
                "gpu_control_available": True,
            })
    with _STATE_LOCK:
        err = _GPU_STATE.get("error")
        msg = _GPU_STATE.get("message") or "Cloud GPU Stopped · 0 units/hr"
    local_ok = await asyncio.to_thread(_local_studio_alive)
    return JSONResponse({
        "status": "ok" if local_ok else "stopped",
        "version": __version__,
        "device": "mps" if local_ok else "stopped",
        "gpu_name": "Apple Silicon (Local)" if local_ok else "",
        "gpu_state": "stopped",
        "gpu_message": msg,
        "gpu_error": err,
        "local_studio_online": local_ok,
        "gpu_control_available": True,
    })


@app.get("/api/models_status")
async def models_status() -> dict[str, Any]:
    # Prefer live ground-truth from omni-train so "Serving Now" always matches the exact active GPU checkpoint!
    with _STATE_LOCK:
        st = _GPU_STATE["state"]
        user_stopped = _USER_STOPPED
    if not user_stopped and st == "online":
        try:
            r = await _get_http_client().get("/api/models_status", timeout=8.0)
            if r.status_code == 200:
                data = r.json()
                # Merge local live training telemetry (fed by sync daemon across BOTH Blackwell GPUs)
                local_meta = api_models_status()
                if local_meta.get("training"):
                    data["training"] = local_meta["training"]
                # An omni-train server not yet restarted on V4 still reports legacy checkpoints -> use local V4 metadata
                remote_models = json.dumps(data.get("models") or {}).lower()
                if any(tag in remote_models for tag in ("omni_image_v3", "msillm")):
                    data["models"] = local_meta["models"]
                return data
        except Exception:
            pass
    return api_models_status()


@app.post("/api/dev/gpu/start")
def dev_gpu_start() -> JSONResponse:
    global _USER_STOPPED, _CONSEC_CONN_FAILS
    with _STATE_LOCK:
        _USER_STOPPED = False
        _CONSEC_CONN_FAILS = 0
        if _GPU_STATE["state"] in ("starting", "online"):
            return JSONResponse({"ok": True, "state": _GPU_STATE["state"]})
    _set_state("starting", "Requesting NVIDIA H100 / Blackwell G4 GPU on Colab…")
    threading.Thread(target=_start_gpu_worker, daemon=True).start()
    return JSONResponse({"ok": True, "state": "starting"})


@app.post("/api/dev/gpu/stop")
def dev_gpu_stop() -> JSONResponse:
    global _USER_STOPPED
    with _STATE_LOCK:
        _USER_STOPPED = True
        if _GPU_STATE["state"] in ("stopping", "stopped"):
            return JSONResponse({"ok": True, "state": _GPU_STATE["state"]})
    threading.Thread(target=_stop_gpu_worker, daemon=True).start()
    return JSONResponse({"ok": True, "state": "stopping"})


@app.get("/api/upload_progress/{client_upload_id}")
def api_upload_progress(client_upload_id: str) -> JSONResponse:
    st = _UPLOAD_PROGRESS.get(client_upload_id)
    if not st:
        return JSONResponse({"sent": 0, "total": 0, "speed_bps": 0.0, "done": False})
    dt = max(0.05, time.perf_counter() - float(st["t0"]))
    return JSONResponse({
        "sent": int(st["sent"]),
        "total": int(st["total"]),
        "speed_bps": float(st["sent"]) / dt,
        "done": bool(st.get("done", False)),
    })


@app.get("/api/presets")
async def proxy_get_presets() -> JSONResponse:
    return JSONResponse({"presets": load_quality_presets(), "defaults": DEFAULT_PRESETS}, headers={"Cache-Control": "no-store"})


@app.post("/api/presets")
async def proxy_save_presets(request: Request) -> JSONResponse:
    body = await request.json()
    presets = save_quality_presets(body.get("presets", body), reset=bool(body.get("reset", False)))
    synced_cloud = False
    cf_url = _CF_URL or await asyncio.to_thread(_discover_cf_url_sync)
    targets = ([(_get_cf_client(), f"{cf_url}/api/presets")] if cf_url else []) + [(_get_http_client(), "/api/presets")]
    for client, target in targets:
        try:
            r = await client.post(target, json={"presets": presets}, timeout=5.0)
            if r.status_code == 200:
                synced_cloud = True
                break
        except Exception:
            pass
    return JSONResponse({"ok": True, "presets": presets, "synced_cloud": synced_cloud}, headers={"Cache-Control": "no-store"})


@app.post("/api/compress_async")
async def proxy_compress_async_fast(
    file: UploadFile = File(...),
    quality: int = Form(32),
    preset_tier: str = Form(""),
    target_kb: str | None = Form(None),
    route: str = Form("auto"),
    engine: str = Form("auto"),
    prompt: str = Form(""),
    client_upload_id: str = Form(""),
    file_size: int = Form(0),
) -> Response:
    """High-speed 8-stream parallel chunked upload over direct cloudflared HTTP/2 (bypasses 2.3 MB/s SSH WebSocket!)."""
    http_client = _get_http_client()
    cf_client = _get_cf_client()
    with _STATE_LOCK:
        user_stopped = _USER_STOPPED
        st = _GPU_STATE["state"]
    cloud_active = (not user_stopped) and st == "online"
    local_ok = False if cloud_active else await asyncio.to_thread(_local_studio_alive)
    if (user_stopped or st in ("stopping", "stopped", "starting")) and not local_ok:
        if user_stopped or st == "stopping":
            return JSONResponse(
                status_code=503,
                content={"detail": "Cloud GPU is currently stopped (saving compute units). Click 'Start Cloud GPU' on the dev dashboard to launch it!"},
            )

    cf_url = await asyncio.to_thread(_discover_cf_url_sync) if cloud_active else None
    if cf_url:
        upload_id = uuid.uuid4().hex[:16]
        chunk_size = 2 * 1024 * 1024  # 2 MB chunks across 8 parallel streams -> smooth real-time progress + ~35-55 MB/s!
        sem = asyncio.Semaphore(8)
        tasks: list[asyncio.Task[None]] = []
        offset = 0
        t0 = time.perf_counter()
        if client_upload_id:
            _UPLOAD_PROGRESS[client_upload_id] = {"sent": 0, "total": int(file_size or 0), "t0": t0, "done": False}
            if len(_UPLOAD_PROGRESS) > 64:
                _UPLOAD_PROGRESS.pop(next(iter(_UPLOAD_PROGRESS)), None)

        async def _send_chunk(off: int, data: bytes) -> None:
            async with sem:
                for attempt in range(3):
                    reported = 0
                    try:
                        async def _gen_slices():
                            nonlocal reported
                            step = 131072  # 128 KB slices for linear real-time upload progress
                            cap = int(len(data) * 0.94)
                            for pos in range(0, len(data), step):
                                sl = data[pos : pos + step]
                                yield sl
                                if client_upload_id and client_upload_id in _UPLOAD_PROGRESS:
                                    nxt = min(cap, pos + len(sl))
                                    delta = max(0, nxt - reported)
                                    if delta:
                                        _UPLOAD_PROGRESS[client_upload_id]["sent"] += delta
                                        reported += delta

                        r = await cf_client.post(
                            f"{cf_url}/api/internal/chunk_upload/{upload_id}?offset={off}",
                            content=_gen_slices(),
                            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(data))},
                            timeout=60.0,
                        )
                        if r.status_code == 200:
                            if client_upload_id and client_upload_id in _UPLOAD_PROGRESS:
                                rem = len(data) - reported
                                if rem > 0:
                                    _UPLOAD_PROGRESS[client_upload_id]["sent"] += rem
                            return
                    except Exception:
                        pass
                    if reported and client_upload_id and client_upload_id in _UPLOAD_PROGRESS:
                        _UPLOAD_PROGRESS[client_upload_id]["sent"] = max(0, _UPLOAD_PROGRESS[client_upload_id]["sent"] - reported)
                    await asyncio.sleep(0.25 * (attempt + 1))
                raise RuntimeError(f"Chunk upload failed at offset {off}")

        try:
            while True:
                buf = await file.read(chunk_size)
                if not buf:
                    break
                cur_off = offset
                offset += len(buf)
                if client_upload_id and client_upload_id in _UPLOAD_PROGRESS and offset > _UPLOAD_PROGRESS[client_upload_id]["total"]:
                    _UPLOAD_PROGRESS[client_upload_id]["total"] = offset
                tasks.append(asyncio.create_task(_send_chunk(cur_off, buf)))
            if tasks:
                await asyncio.gather(*tasks)
            if client_upload_id and client_upload_id in _UPLOAD_PROGRESS:
                _UPLOAD_PROGRESS[client_upload_id]["sent"] = offset
                _UPLOAD_PROGRESS[client_upload_id]["total"] = max(offset, _UPLOAD_PROGRESS[client_upload_id]["total"])
                _UPLOAD_PROGRESS[client_upload_id]["done"] = True
            dt_up = max(0.01, time.perf_counter() - t0)
            print(f"[gpu_proxy] Fast parallel upload {file.filename}: {offset/1e6:.1f} MB in {dt_up:.2f}s ({offset/1e6/dt_up:.1f} MB/s)", flush=True)
            r_go: httpx.Response | None = None
            for attempt in range(4):
                try:
                    r_go = await cf_client.post(
                        f"{cf_url}/api/internal/compress_uploaded",
                        json={
                            "upload_id": upload_id,
                            "filename": file.filename or "upload.bin",
                            "quality": quality,
                            "preset_tier": preset_tier,
                            "target_kb": target_kb,
                            "route": route,
                            "engine": engine,
                            "prompt": prompt,
                        },
                        timeout=30.0,
                    )
                    if r_go.status_code not in (502, 503, 504):
                        break
                except Exception:
                    r_go = None
                if attempt < 3:
                    await asyncio.sleep(0.5 * (attempt + 1))
            if r_go is not None and r_go.status_code not in (502, 503, 504):
                return Response(content=r_go.content, status_code=r_go.status_code, media_type="application/json")
            raise RuntimeError(f"compress_uploaded returned {r_go.status_code if r_go is not None else 'no response'}")
        except Exception as exc:
            print(f"[gpu_proxy] Direct cloudflared upload fallback -> SSH ({exc})", flush=True)
            await file.seek(0)

    # Fallback: stream multipart cleanly to Cloud :8001 (if online) or 0-CU Local Apple Silicon :8002
    raw = await file.read()
    files_arg = {"file": (file.filename or "upload.bin", raw, file.content_type or "application/octet-stream")}
    data_arg: dict[str, Any] = {"quality": str(quality), "preset_tier": preset_tier, "route": route, "engine": engine, "prompt": prompt}
    if target_kb is not None:
        data_arg["target_kb"] = str(target_kb)
    if cloud_active:
        try:
            r_fb = await http_client.post("/api/compress_async", files=files_arg, data=data_arg, timeout=None)
            return Response(content=r_fb.content, status_code=r_fb.status_code, media_type=r_fb.headers.get("content-type", "application/json"))
        except httpx.HTTPError:
            if not user_stopped and _train_ctl_alive():
                if await asyncio.to_thread(_ensure_train_online_sync):
                    try:
                        r_fb = await http_client.post("/api/compress_async", files=files_arg, data=data_arg, timeout=None)
                        return Response(content=r_fb.content, status_code=r_fb.status_code, media_type=r_fb.headers.get("content-type", "application/json"))
                    except httpx.HTTPError:
                        pass
    if local_ok or await asyncio.to_thread(_local_studio_alive):
        try:
            r_loc = await _get_local_client().post("/api/compress_async", files=files_arg, data=data_arg, timeout=None)
            return Response(content=r_loc.content, status_code=r_loc.status_code, media_type=r_loc.headers.get("content-type", "application/json"))
        except httpx.HTTPError:
            pass
    return JSONResponse(
        status_code=503,
        content={"detail": "Cloud GPU backend is reconnecting or offline — please wait a moment and try again."},
    )


EVAL_SUITES_DIR = REPO_ROOT / "eval_blind_suites"


@app.get("/workspace", response_class=HTMLResponse)
def unified_hive_workspace_page() -> HTMLResponse:
    p = STATIC_DIR / "workspace.html"
    return HTMLResponse(p.read_text(encoding="utf-8") if p.exists() else "<h1>Missing</h1>", status_code=200 if p.exists() else 404, headers={"Cache-Control": "no-store"})

@app.get("/hive_workspace", response_class=HTMLResponse)
def native_hive_workspace_page() -> HTMLResponse:
    from omnicodec.server.hive_workspace import render_hive_workspace_html
    return HTMLResponse(render_hive_workspace_html(), headers={"Cache-Control": "no-store"})


@app.get("/dev", response_class=HTMLResponse)
def studio_port_dev_dashboard() -> HTMLResponse:
    return dev_dashboard_index()


@app.get("/api/training_status")
async def studio_port_training_status(request: Request) -> Response:
    return await dev_training_status(request)


@app.post("/api/internal/training_status")
async def studio_port_internal_training_status(request: Request) -> JSONResponse:
    return await dev_internal_training_status(request)


@app.get("/eval", response_class=HTMLResponse)
def dev_blind_eval_page() -> HTMLResponse:
    p = STATIC_DIR / "blind_eval.html"
    if not p.exists():
        return HTMLResponse("<h1>Blind evaluation page missing</h1>", status_code=404)
    return HTMLResponse(p.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/api/eval/suites")
def dev_blind_eval_suites() -> JSONResponse:
    mp = EVAL_SUITES_DIR / "manifest.json"
    if mp.exists():
        try:
            return JSONResponse(json.loads(mp.read_text(encoding="utf-8")))
        except Exception:
            pass
    return JSONResponse({"suites": []})


@app.api_route("/api/eval/media/{rel_path:path}", methods=["GET", "HEAD"])
def dev_blind_eval_media(rel_path: str) -> Response:
    target = (EVAL_SUITES_DIR / rel_path).resolve()
    root = EVAL_SUITES_DIR.resolve()
    if not str(target).startswith(str(root)) or not target.is_file():
        return JSONResponse({"error": "Not found"}, status_code=404)
    return FileResponse(target)


@app.post("/api/eval/submit")
async def dev_blind_eval_submit(request: Request) -> JSONResponse:
    payload = await request.json()
    EVAL_SUITES_DIR.mkdir(parents=True, exist_ok=True)
    rp = EVAL_SUITES_DIR / "results.json"
    hist = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else []
    hist.append({"ts": time.time(), **payload})
    rp.write_text(json.dumps(hist, indent=2), encoding="utf-8")
    return JSONResponse({"ok": True, "saved": len(hist)})


@app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"])
async def proxy_api(path: str, request: Request) -> Response:
    http_client = _get_http_client()
    cf_client = _get_cf_client()
    # Route to Cloud GPU when online; seamlessly fall back to 0-CU Local Apple Silicon (:8002) when Cloud GPU is stopped!
    with _STATE_LOCK:
        user_stopped = _USER_STOPPED
        st = _GPU_STATE["state"]
    cloud_active = (not user_stopped) and st == "online"
    local_ok = await asyncio.to_thread(_local_studio_alive)
    if (user_stopped or st == "stopping") and not local_ok:
        return JSONResponse(
            status_code=503,
            content={"detail": "Cloud GPU is currently stopped (saving compute units). Click 'Start Cloud GPU' on the dev dashboard to launch it!"},
        )
    primary_client = http_client if cloud_active else (_get_local_client() if local_ok else http_client)
    secondary_client = _get_local_client() if (cloud_active and local_ok) else None
    url = f"/api/{path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in {"host", "content-length", "transfer-encoding", "connection"}
    }

    # Streaming file & live audio/video GOP delivery with zero buffering and full HTTP Range pass-through
    if (path.startswith("files/") or path.startswith("stream/")) and request.method in {"GET", "HEAD"}:
        cf_url = (_CF_URL or await asyncio.to_thread(_discover_cf_url_sync)) if cloud_active else None
        targets: list[tuple[httpx.AsyncClient, str]] = []
        if cf_url:
            targets.append((cf_client, f"{cf_url}{url}"))
        targets.append((primary_client, url))
        if secondary_client is not None:
            targets.append((secondary_client, url))
        last_exc: Exception | None = None
        for idx_t, (client, target_url) in enumerate(targets):
            try:
                req = client.build_request(request.method, target_url, headers=headers)
                resp = await client.send(req, stream=True)
                if (resp.status_code >= 500 or resp.status_code == 404) and idx_t < len(targets) - 1:
                    await resp.aclose()
                    continue
                resp_headers = {
                    k: v for k, v in resp.headers.items()
                    if k.lower() not in {"transfer-encoding", "connection"}
                }
                if request.method == "HEAD":
                    await resp.aclose()
                    return Response(status_code=resp.status_code, headers=resp_headers)

                async def _stream_file(r_obj: httpx.Response):
                    try:
                        async for chunk in r_obj.aiter_bytes(chunk_size=262144):
                            yield chunk
                    finally:
                        await r_obj.aclose()

                return StreamingResponse(_stream_file(resp), status_code=resp.status_code, headers=resp_headers)
            except Exception as exc:
                last_exc = exc
                continue
        return JSONResponse(status_code=502, content={"detail": f"Studio file stream interrupted: {last_exc}"})

    # Lightweight JSON GET/HEAD/DELETE + idempotent empty-body POST /api/inspect* (retry transient 502/503/504!)
    if request.method in {"GET", "HEAD", "DELETE"} or (request.method == "POST" and path.startswith("inspect")):
        last_exc = None
        last_resp: httpx.Response | None = None
        clients_to_try = [primary_client] + ([secondary_client] if secondary_client is not None else [])
        for ci, cl in enumerate(clients_to_try):
            max_tries = 5 if ci == 0 else 2
            for attempt in range(max_tries):
                try:
                    r = await cl.request(request.method, url, headers=headers)
                    if r.status_code == 404 and ci < len(clients_to_try) - 1:
                        last_resp = r
                        break
                    if r.status_code in (502, 503, 504) and attempt < max_tries - 1:
                        last_resp = r
                        await asyncio.sleep(0.45 * (attempt + 1))
                        continue
                    resp_headers = {
                        k: v for k, v in r.headers.items()
                        if k.lower() not in {"content-encoding", "transfer-encoding", "connection", "content-length"}
                    }
                    return Response(
                        content=r.content,
                        status_code=r.status_code,
                        headers=resp_headers,
                        media_type=r.headers.get("content-type"),
                    )
                except Exception as exc:
                    last_exc = exc
                    if attempt < max_tries - 1:
                        await asyncio.sleep(0.45 * (attempt + 1))
        if last_resp is not None:
            return Response(content=last_resp.content, status_code=last_resp.status_code, media_type=last_resp.headers.get("content-type"))
        return JSONResponse(status_code=503, content={"detail": "Cloud GPU backend is reconnecting or offline — please wait a moment and try again."})

    async def _req_body():
        async for chunk in request.stream():
            yield chunk

    try:
        req = primary_client.build_request(request.method, url, headers=headers, content=_req_body())
        resp = await primary_client.send(req, stream=True)
    except Exception:
        return JSONResponse(status_code=503, content={"detail": "Cloud GPU backend is reconnecting or offline — please wait a moment and try again."})

    resp_headers = {
        k: v for k, v in resp.headers.items()
        if k.lower() not in {"content-encoding", "transfer-encoding", "connection"}
    }

    async def _stream_resp():
        try:
            async for chunk in resp.aiter_bytes(chunk_size=131072):
                yield chunk
        finally:
            await resp.aclose()

    return StreamingResponse(_stream_resp(), status_code=resp.status_code, headers=resp_headers)


# ---------------------------------------------------------------------------
# Separate Dev & Training Dashboard Server (Port 8080 — completely isolated from Public Studio :8000!)
# ---------------------------------------------------------------------------
DEV_PORT = int(os.environ.get("OMNI_DEV_PORT", "8080"))
dev_app = FastAPI(title="OmniCodec Dev & Training Dashboard", version=__version__)


@dev_app.get("/", response_class=HTMLResponse)
def dev_dashboard_index() -> HTMLResponse:
    dash = STATIC_DIR / "dashboard.html"
    if not dash.exists():
        return HTMLResponse("<h1>Building .omni Dev & Training Dashboard… refresh in a few seconds.</h1>")
    return HTMLResponse(
        dash.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@dev_app.get("/api/health")
async def dev_health() -> JSONResponse:
    return await health()


@dev_app.get("/api/models_status")
async def dev_models_status() -> dict[str, Any]:
    return await models_status()


_COLAB_USAGE_CACHE: dict[str, Any] = {"ts": 0.0, "data": {}}
_COLAB_USAGE_LOCK = threading.Lock()


def _live_colab_usage() -> dict[str, Any]:
    """Fetch live Colab balance, burn rate, and active GPU count (cached 45s)."""
    now = time.time()
    with _COLAB_USAGE_LOCK:
        if now - float(_COLAB_USAGE_CACHE["ts"]) < 45.0 and _COLAB_USAGE_CACHE["data"]:
            return dict(_COLAB_USAGE_CACHE["data"])
    out: dict[str, Any] = {}
    try:
        txt = subprocess.run(["colab", "--auth", "adc", "usage"], capture_output=True, text=True, timeout=10).stdout
        bal = rate = active = None
        for ln in txt.splitlines():
            if "Current balance:" in ln:
                bal = float(ln.split("Current balance:")[1].strip().split()[0])
            elif "Usage rate:" in ln:
                rate = float(ln.split("Usage rate:")[1].strip().split("/")[0])
            elif "Active assignments:" in ln:
                active = int(ln.split("Active assignments:")[1].strip().split()[0])
        if bal is not None:
            cap = 2492.0
            spent = max(0.0, round(cap - bal, 2))
            out = {
                "compute_balance_units": round(bal, 2),
                "compute_spent_units": spent,
                "compute_budget_cap_units": cap,
                "compute_auto_stop_units": round(cap - 18.0, 2),
                "compute_budget_remaining_units": round(bal, 2),
                "compute_budget_used_pct": round(spent / cap * 100.0, 1),
                "compute_rate_per_hour": round(rate or 0.0, 2),
                "active_assignments": active or 0,
                "usage_live_ts": now,
            }
    except Exception:
        pass
    if out:
        with _COLAB_USAGE_LOCK:
            _COLAB_USAGE_CACHE["ts"] = now
            _COLAB_USAGE_CACHE["data"] = out
    return out


@dev_app.get("/api/training_status")
async def dev_training_status(request: Request) -> Response:
    local_ts = Path("models/training_status.json")
    if local_ts.exists():
        try:
            payload = json.loads(local_ts.read_text(encoding="utf-8"))
            live = await asyncio.to_thread(_live_colab_usage)
            if live:
                payload.update(live)
                if not payload.get("gpus") and live.get("active_assignments", 0) > 0:
                    payload["gpus"] = [
                        {"name": payload.get("gpu") or "NVIDIA RTX PRO 6000 Blackwell (96 GB)", "util": payload.get("gpu_util"), "vram_total_gb": 96.0}
                    ]
            return JSONResponse(payload)
        except Exception:
            pass
    return await proxy_api("training_status", request)


@dev_app.post("/api/internal/training_status")
async def dev_internal_training_status(request: Request) -> JSONResponse:
    body = await request.body()
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("models/training_status.json").write_bytes(body)
    return JSONResponse({"ok": True})


@dev_app.post("/api/dev/gpu/start")
def dev_port_gpu_start() -> JSONResponse:
    return dev_gpu_start()


@dev_app.post("/api/dev/gpu/stop")
def dev_port_gpu_stop() -> JSONResponse:
    return dev_gpu_stop()


@dev_app.get("/eval")
def dev_redirect_eval_to_studio() -> Response:
    return Response(status_code=302, headers={"Location": "http://127.0.0.1:8000/eval", "Cache-Control": "no-store"})


dev_app.add_api_route("/api/eval/suites", dev_blind_eval_suites, methods=["GET"])
dev_app.add_api_route("/api/eval/media/{rel_path:path}", dev_blind_eval_media, methods=["GET", "HEAD"])
dev_app.add_api_route("/api/eval/submit", dev_blind_eval_submit, methods=["POST"])


@dev_app.get("/static/media_player.js")
def dev_media_player_js() -> FileResponse:
    return FileResponse(STATIC_DIR / "media_player.js", media_type="application/javascript", headers={"Cache-Control": "no-store"})


@dev_app.get("/api/presets")
async def dev_get_presets() -> JSONResponse:
    return await proxy_get_presets()


@dev_app.post("/api/presets")
async def dev_save_presets(request: Request) -> JSONResponse:
    return await proxy_save_presets(request)


def main() -> None:
    os.chdir(REPO_ROOT)
    _start_local_studio_fallback()

    def _run_dev_dashboard() -> None:
        uvicorn.run(dev_app, host="127.0.0.1", port=DEV_PORT, log_level="warning")

    threading.Thread(target=_run_dev_dashboard, daemon=True).start()
    print(f">>> Public .omni Studio:          http://127.0.0.1:8000 (0-CU Local MPS fallback :{LOCAL_STUDIO_PORT})", flush=True)
    print(f">>> Dev & Training Dashboard:     http://127.0.0.1:{DEV_PORT}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
