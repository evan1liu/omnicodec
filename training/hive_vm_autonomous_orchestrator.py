"""Autonomous 24/7 Dual-Blackwell 75%-CU-Maximizing Training Orchestrator for Always-On Hive VM (`badger-vm`).

Designed to run completely unattended on `badger-vm` (`ubuntu@147.224.201.91`) even while the owner's
laptop is closed, covering every real-world cloud training failure scenario:
  1. Persistent per-session SSH keepalives (`omni-train` + `omni-train-2`) auto-restarting on socket drop.
  2. Strict Rule R189 GPU policy: acquires ONLY `G4` (96 GB Blackwell) or `H100` (80 GB) at 0 CU/hr;
     immediately terminates any stray non-G4/H100 allocation.
  3. Automatic 24-hour Colab session expiration recovery: detects vanished VMs, re-acquires `G4`/`H100`,
     pulls `origin/main` + latest checkpoints from `evan1liu/omnicodec-weights`, and resumes exact stage.
  4. Automatic OOM & transient error recovery: detects CUDA OOM in logs, halves batch size cleanly, retries.
  5. Exact 75% monthly compute-unit maximizer (`CAP_CU = 1,869.0`, `AUDIT_RESERVE_CU = 1,785.0`,
     `HARD_STOP_CU = 1,858.0`):
       - Zone 1 (`spent < 1,785 CUs`): Dual-Blackwell full-power parallel training across all 3 pure 2026 V4
         modalities (`DCVC-UF HT-L` Video R1+R2, `OmniImage-V4` R1+R2, `OmniAudio-V4` 48 kHz Stereo), plus
         high-res cosine polish bursts so neither GPU ever idles while budget remains.
       - Zone 2 (`1,785 <= spent < 1,858 CUs`): Promotes `.best.pt` -> `.pt`, uploads to HuggingFace, stops
         GPU #2 (`omni-train-2`), runs Final Stage-5 3,600+ Real-World Audit (`Qwen/Qwen4-35B-A3B` + 2025-2026
         human judges) + Calibration + Inspection Pack + Frozen V4 Runtime ONNX/CoreML/WebGPU Export, uploads
         all artifacts to `evan1liu/omnicodec-weights`, and tops up any leftover CUs cleanly right to `~1,855 CUs`.
       - Zone 3 (`spent >= 1,858 CUs` or Audit + Top-Up done): Final HF sync + `colab --auth adc stop --all`
         and verifies `Active assignments: 0` strictly under 75.0% (`<= 1,869 CUs`).
  6. Publishes live plain-English `training_status.json` to `~/omnicodec/training_status.json` and
     `evan1liu/omnicodec-weights` every 2 minutes so the local `:8080` dashboard stays 100% live.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BASELINE_CU = 2492.0
CAP_CU = 1869.0          # Exact 75.0% monthly budget cap (leaves 25.0% = 623 CUs untouched)
AUDIT_START_CU = 1785.0  # Reserve ~73-84 CUs for Stage-5 3,600+ Audit, Calibration, Export & Top-Up
TOPUP_TARGET_CU = 1852.0 # Stop top-up polish cleanly just below 75% so final shutdown never overshoots
HARD_STOP_CU = 1858.0    # Hard emergency stop ceiling (guaranteed <= 1,869.0 CUs!)

HF_REPO = "evan1liu/omnicodec-weights"
GIT_REPO_URL = "https://github.com/evan1liu/omnicodec.git"
ALLOWED_GPUS = ("G4", "H100")

STATE_DIR = Path.home() / "omnicodec"
STATE_FILE = STATE_DIR / "orchestrator_state.json"
STATUS_FILE = STATE_DIR / "training_status.json"
SSH_KEY = Path.home() / ".ssh" / "badger_oracle"
SSH_PUB = Path.home() / ".ssh" / "badger_oracle.pub"


def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[orch {_ts()}] {msg}", flush=True)


def _run(cmd: list[str], timeout: int = 30, env: dict[str, str] | None = None) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return r.returncode, (r.stdout + "\n" + r.stderr).strip()
    except Exception as exc:
        return 1, str(exc)


def get_colab_usage() -> dict[str, Any]:
    rc, out = _run(["colab", "--auth", "adc", "usage"], timeout=25)
    if rc != 0:
        return {"ok": False, "bal": 0.0, "rate": 0.0, "active": 0, "spent": 0.0}
    mb = re.search(r"Current balance:\s*([0-9.]+)", out)
    mr = re.search(r"Usage rate:\s*([0-9.]+)", out)
    ma = re.search(r"Active assignments:\s*(\d+)", out)
    bal = float(mb.group(1)) if mb else 0.0
    rate = float(mr.group(1)) if mr else 0.0
    act = int(ma.group(1)) if ma else 0
    spent = max(0.0, BASELINE_CU - bal) if bal > 0 else 0.0
    return {"ok": bal > 0, "bal": round(bal, 2), "rate": round(rate, 2), "active": act, "spent": round(spent, 2)}


def get_colab_sessions() -> dict[str, dict[str, str]]:
    """Return `{target_id: {"alias": alias, "endpoint": endpoint, "hw": hw}}` for all active Colab sessions.

    Works identically on BOTH the creator laptop (`[omni-train] gpu-g4-...`) AND remote Hive VM
    `badger-vm` where imported sessions appear as `[?] gpu-g4-... | Hardware: G4`!
    """
    rc, out = _run(["colab", "--auth", "adc", "sessions"], timeout=25)
    found: dict[str, dict[str, str]] = {}
    if rc != 0:
        return found
    for ln in out.splitlines():
        m = re.search(r"\[([^\]]+)\]\s+([A-Za-z0-9_.:-]+)\s*\|.*Hardware:\s*([A-Za-z0-9_-]+)", ln)
        if m:
            alias, endpoint, hw = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            target = endpoint if alias in ("?", "", "unknown") else alias
            found[target] = {"alias": alias, "endpoint": endpoint, "hw": hw}
            continue
        m2 = re.search(r"\[([^\]]+)\]\s+([A-Za-z0-9_.:-]+)", ln)
        if m2:
            alias, endpoint = m2.group(1).strip(), m2.group(2).strip()
            target = endpoint if alias in ("?", "", "unknown") else alias
            if target not in found:
                found[target] = {"alias": alias, "endpoint": endpoint, "hw": "UNKNOWN"}
    return found


def resolve_gpu_slots(sessions: dict[str, dict[str, str]]) -> tuple[str | None, str | None]:
    """Map active G4/H100 sessions (named OR `[?]` endpoint IDs) onto logical `(slot1, slot2)`."""
    valid = [t for t, info in sessions.items() if info.get("hw") in ALLOWED_GPUS or info.get("hw") == "UNKNOWN"]
    slot1: str | None = None
    slot2: str | None = None
    if "omni-train" in valid:
        slot1 = "omni-train"
    if "omni-train-2" in valid:
        slot2 = "omni-train-2"
    for t in valid:
        if t in (slot1, slot2):
            continue
        if slot1 is None:
            slot1 = t
        elif slot2 is None:
            slot2 = t
    return slot1, slot2


def colab_exec_py(session: str, code: str, timeout: int = 60) -> tuple[int, str]:
    tmp = Path(tempfile.gettempdir()) / f"omni_orch_{session}_{os.getpid()}.py"
    tmp.write_text(code, encoding="utf-8")
    try:
        return _run(["colab", "--auth", "adc", "exec", "-s", session, "-f", str(tmp)], timeout=timeout)
    finally:
        tmp.unlink(missing_ok=True)


def stop_session(session: str) -> None:
    log(f"Stopping Colab session '{session}'...")
    _run(["colab", "--auth", "adc", "stop", "-s", session], timeout=45)


def stop_all_sessions() -> None:
    log("Executing hard stop: `colab --auth adc stop --all`...")
    for _ in range(3):
        _run(["colab", "--auth", "adc", "stop", "--all"], timeout=45)
        time.sleep(5)
        u = get_colab_usage()
        if u["ok"] and u["active"] == 0:
            log(f"Confirmed Active assignments: 0 | Final balance={u['bal']} CUs | Spent={u['spent']}/{CAP_CU} CUs")
            return
    log("Warning: stop --all completed after 3 attempts; check usage.")


class KeepaliveManager:
    """Maintains 24/7 persistent SSH keepalive tunnels to every active Colab VM."""

    def __init__(self) -> None:
        self.procs: dict[str, subprocess.Popen[bytes]] = {}

    def ensure(self, session: str) -> None:
        p = self.procs.get(session)
        if p is not None and p.poll() is None:
            return
        # Respect any pre-existing external keepalive for this exact session/endpoint (e.g. keepalive_gpu.sh)!
        rc_ext, _ = _run(["pgrep", "-f", f"colab.*ssh.*proxy-mode.*{session}"], timeout=5)
        if rc_ext == 0:
            return
        if not SSH_KEY.exists() or not SSH_PUB.exists():
            log(f"Keepalive warning: SSH key {SSH_KEY} missing on this host!")
            return
        cmd = [
            "ssh",
            "-N",
            "-i", str(SSH_KEY),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4",
            "-o", f"ProxyCommand=colab --auth adc ssh --proxy-mode -s {session} -i {SSH_PUB}",
            f"root@{session}",
        ]
        log_path = STATE_DIR / f"keepalive_{session}.log"
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        fh = open(log_path, "ab")
        self.procs[session] = subprocess.Popen(cmd, stdout=fh, stderr=fh, start_new_session=True)
        log(f"Started persistent SSH keepalive for '{session}' (pid={self.procs[session].pid})")

    def stop(self, session: str) -> None:
        p = self.procs.pop(session, None)
        if p is not None and p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except Exception:
                p.terminate()
            log(f"Stopped SSH keepalive for '{session}'")

    def stop_all(self) -> None:
        for s in list(self.procs.keys()):
            self.stop(s)


def try_acquire_blackwell(session: str) -> str | None:
    """Try once to acquire a G4 (96GB Blackwell) or H100 (80GB) VM (strict Rule R189, 0 CU/hr if unavailable)."""
    env = dict(os.environ)
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "65"
    for gpu in ALLOWED_GPUS:
        log(f"Attempting to acquire {gpu} for session '{session}'...")
        rc, out = _run(["colab", "--auth", "adc", "start", "-s", session, "--gpu", gpu], timeout=85, env=env)
        sessions = get_colab_sessions()
        info = sessions.get(session)
        hw = info.get("hw") if info else None
        if hw in ALLOWED_GPUS:
            log(f"SUCCESS: Acquired {hw} for '{session}'!")
            return hw
        if hw is not None and hw not in ALLOWED_GPUS:
            log(f"Rule R189 guard: rejecting stray {hw} on '{session}', stopping immediately!")
            stop_session(session)
        elif rc != 0:
            short = out.splitlines()[-1][:140] if out else "no output"
            log(f"  {gpu} unavailable right now ({short})")
    return None


def _read_hf_token() -> str:
    for p in (
        Path.home() / ".cache" / "huggingface" / "token",
        Path("/root/.cache/huggingface/token"),
    ):
        if p.exists():
            t = p.read_text(encoding="utf-8").strip()
            if t:
                return t
    return os.environ.get("HF_TOKEN", "").strip()


def bootstrap_colab_vm(session: str, start_studio: bool = False) -> bool:
    """Idempotently sync repo, HF token, 2026 dependencies, latest HF weights, and hf_autosync.py on a Colab VM."""
    hf_tok = _read_hf_token()
    code = f"""
import os, subprocess, sys
from pathlib import Path

tok = {hf_tok!r}
if tok:
    tp = Path('/root/.cache/huggingface/token')
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(tok + '\\n')

repo = Path('/content/omnicodec')
if not (repo / '.git').exists():
    subprocess.run(['git', 'clone', '--depth', '1', {GIT_REPO_URL!r}, str(repo)], check=True)
else:
    subprocess.run(['git', '-C', str(repo), 'fetch', 'origin', 'main'], check=False)
    subprocess.run(['git', '-C', str(repo), 'reset', '--hard', 'origin/main'], check=False)

ws = Path('/workspace')
ws.mkdir(parents=True, exist_ok=True)
link = ws / 'omni_codec'
if not link.exists():
    try:
        link.symlink_to(repo)
    except Exception:
        pass

# Install missing 2026 dependencies cleanly ONE-BY-ONE so a single optional package can NEVER abort core deps!
needed = [
    ('constriction', 'constriction>=0.3.5'),
    ('safetensors', 'safetensors>=0.4.0'),
    ('zstandard', 'zstandard>=0.23.0'),
    ('msgpack', 'msgpack>=1.0.8'),
    ('soundfile', 'soundfile>=0.12.1'),
    ('pyiqa', 'pyiqa'),
    ('pycvvdp', 'cvvdp'),
    ('lpips', 'lpips>=0.1.4'),
    ('pillow_avif', 'pillow-avif-plugin'),
    ('pillow_heif', 'pillow-heif'),
    ('fastapi', 'fastapi>=0.115.0'),
    ('uvicorn', 'uvicorn[standard]>=0.30.0'),
    ('huggingface_hub', 'huggingface-hub>=0.25.0'),
    ('datasets', 'datasets>=3.0.0'),
    ('onnx', 'onnx'),
    ('onnxruntime', 'onnxruntime'),
    ('accelerate', 'accelerate'),
    ('skimage', 'scikit-image'),
    ('httpx', 'httpx'),
    ('typer', 'typer'),
    ('audiobox_aesthetics', 'audiobox-aesthetics'),
    ('resampy', 'resampy'),
    ('cdpam', 'cdpam'),
    ('deepgaze_pytorch', 'git+https://github.com/matthias-k/deepgaze.git'),
]
for mod, pkg in needed:
    try:
        __import__(mod)
    except Exception:
        print('Installing:', pkg, flush=True)
        r_pip = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], capture_output=True, text=True)
        if r_pip.returncode != 0:
            print(f'  [pip warn] {pkg} failed: {r_pip.stderr.splitlines()[-1] if r_pip.stderr else r_pip.returncode}', flush=True)

# Verify every core training dependency actually imports before claiming BOOTSTRAP_OK!
for core_mod in ('constriction', 'safetensors', 'zstandard', 'msgpack', 'soundfile', 'pycvvdp', 'pyiqa', 'lpips', 'huggingface_hub', 'datasets', 'transformers'):
    __import__(core_mod)

# Ensure transformers>=4.50.0 for Qwen4 Vision + MOSS-Audio-Tokenizer-v2
try:
    import transformers
    v_parts = [int(x) for x in transformers.__version__.split('.')[:2]]
    if v_parts < [4, 50]:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.50.0'], check=False)
except Exception:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.50.0'], check=False)

# Pull latest V4 weights + base weights from HuggingFace if missing locally
try:
    from huggingface_hub import hf_hub_download
    mdir = repo / 'models'
    (mdir / 'base_weights').mkdir(parents=True, exist_ok=True)
    for rem, loc in [
        ('base_weights/cvpr2026_image.pth.tar', mdir / 'base_weights/cvpr2026_image.pth.tar'),
        ('base_weights/qwen4_vision_s2.safetensors', mdir / 'base_weights/qwen4_vision_s2.safetensors'),
        ('base_weights/qwen4_vision_s2_config.json', mdir / 'base_weights/qwen4_vision_s2_config.json'),
        ('qwen4_deepgaze_teacher.pt', mdir / 'qwen4_deepgaze_teacher.pt'),
        ('omni_video_dcvc_uf.pt', mdir / 'omni_video_dcvc_uf.pt'),
        ('omni_video_dcvc_uf.metrics.json', mdir / 'omni_video_dcvc_uf.metrics.json'),
        ('omni_image_v4_dcvc.pt', mdir / 'omni_image_v4_dcvc.pt'),
        ('omni_image_v4_dcvc.metrics.json', mdir / 'omni_image_v4_dcvc.metrics.json'),
        ('base_weights/qwen3_omni_audio_s2.safetensors', mdir / 'base_weights/qwen3_omni_audio_s2.safetensors'),
        ('base_weights/qwen3_omni_audio_s2_config.json', mdir / 'base_weights/qwen3_omni_audio_s2_config.json'),
        ('omni_audio_v5_hyper.pt', mdir / 'omni_audio_v5_hyper.pt'),
        ('omni_audio_v5_hyper.metrics.json', mdir / 'omni_audio_v5_hyper.metrics.json'),
        ('omni_audio_v4_predictor.pt', mdir / 'omni_audio_v4_predictor.pt'),
        ('omni_audio_v4_predictor.metrics.json', mdir / 'omni_audio_v4_predictor.metrics.json'),
    ]:
        if not loc.exists() or loc.stat().st_size < 100:
            try:
                dl = hf_hub_download({HF_REPO!r}, rem, token=tok or None)
                import shutil
                shutil.copy2(dl, loc)
                print('Pulled HF weight:', rem, flush=True)
            except Exception:
                pass
except Exception as e:
    print('HF pull note:', e, flush=True)

# Write & ensure pure 2026 V4 hf_autosync.py daemon is running
sync_code = '''import time
from pathlib import Path
from huggingface_hub import HfApi

tok = Path("/root/.cache/huggingface/token").read_text().strip()
api = HfApi(token=tok)
repo = "{HF_REPO}"
watched = [
    ("models/omni_video_dcvc_uf.pt", "omni_video_dcvc_uf.pt"),
    ("models/omni_video_dcvc_uf.best.pt", "omni_video_dcvc_uf.best.pt"),
    ("models/omni_video_dcvc_uf.metrics.json", "omni_video_dcvc_uf.metrics.json"),
    ("models/omni_image_v4_dcvc.pt", "omni_image_v4_dcvc.pt"),
    ("models/omni_image_v4_dcvc.best.pt", "omni_image_v4_dcvc.best.pt"),
    ("models/omni_image_v4_dcvc.metrics.json", "omni_image_v4_dcvc.metrics.json"),
    ("models/omni_audio_v5_hyper.pt", "omni_audio_v5_hyper.pt"),
    ("models/omni_audio_v5_hyper.best.pt", "omni_audio_v5_hyper.best.pt"),
    ("models/omni_audio_v5_hyper.metrics.json", "omni_audio_v5_hyper.metrics.json"),
    ("models/omni_audio_v4_predictor.pt", "omni_audio_v4_predictor.pt"),
    ("models/omni_audio_v4_predictor.best.pt", "omni_audio_v4_predictor.best.pt"),
    ("models/omni_audio_v4_predictor.metrics.json", "omni_audio_v4_predictor.metrics.json"),
    ("models/qwen4_deepgaze_teacher.pt", "qwen4_deepgaze_teacher.pt"),
]
seen = {{}}
while True:
    for loc, rem in watched:
        p = Path("/content/omnicodec") / loc
        if p.exists() and p.stat().st_size > 100:
            mt = p.stat().st_mtime
            if seen.get(loc) != mt:
                try:
                    api.upload_file(path_or_fileobj=str(p), path_in_repo=rem, repo_id=repo, commit_message=f"Auto-sync {{rem}}")
                    seen[loc] = mt
                    print(f"[hf-sync {{time.strftime('%H:%M:%S')}}] Uploaded {{rem}} ({{p.stat().st_size/1e6:.1f}} MB)", flush=True)
                except Exception as e:
                    print(f"[hf-sync] err {{rem}}: {{e}}", flush=True)
    time.sleep(90)
'''
Path('/workspace/hf_autosync.py').write_text(sync_code)
if subprocess.run(['pgrep', '-f', '/workspace/hf_autosync.py'], capture_output=True).returncode != 0:
    subprocess.Popen(['setsid', 'python3', '-u', '/workspace/hf_autosync.py'], stdout=open('/workspace/hf_autosync.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)

if {start_studio!r}:
    # Restart uvicorn cleanly with pure 2026 V4 code if needed (never touches training PIDs!)
    subprocess.run(['pkill', '-f', 'uvicorn omnicodec.server.app:app'], capture_output=True)
    subprocess.Popen(
        ['setsid', 'python3', '-m', 'uvicorn', 'omnicodec.server.app:app', '--host', '0.0.0.0', '--port', '8000', '--workers', '1'],
        cwd='/content/omnicodec',
        stdout=open('/workspace/uvicorn_v4.log', 'a'),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
print('BOOTSTRAP_OK', flush=True)
"""
    rc, out = colab_exec_py(session, code, timeout=240)
    ok = rc == 0 and "BOOTSTRAP_OK" in out
    log(f"Bootstrap '{session}': {'OK' if ok else 'FAILED'} ({out.splitlines()[-1] if out else ''})")
    return ok


def probe_vm(session: str) -> dict[str, Any]:
    code = r"""
import json, pathlib, subprocess
res = {"ok": True, "gpu": subprocess.getoutput("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader").strip()}
for key, pat in [
    ("vid", "[t]rain_video_dcvc_uf"),
    ("img", "[t]rain_image_v4_dcvc"),
    ("aud", "[t]rain_audio_v5_hyper|[t]rain_audio_v4_moss"),
    ("audit", "[s]tress_audit_1000_colab|[c]alibrate_perceptual_curve|[e]xport_decoders"),
]:
    res[f"{key}_running"] = subprocess.run(["pgrep", "-f", pat], capture_output=True).returncode == 0
for key, fn in [
    ("vid", "/content/omnicodec/models/omni_video_dcvc_uf.metrics.json"),
    ("img", "/content/omnicodec/models/omni_image_v4_dcvc.metrics.json"),
    ("aud5", "/content/omnicodec/models/omni_audio_v5_hyper.metrics.json"),
    ("aud", "/content/omnicodec/models/omni_audio_v4_predictor.metrics.json"),
]:
    p = pathlib.Path(fn)
    res[f"{key}_metrics"] = json.loads(p.read_text()) if p.exists() else {}
res["vid_tail"] = subprocess.getoutput("tail -n 25 /workspace/train_master.log 2>/dev/null")
res["img_tail"] = subprocess.getoutput("tail -n 25 /workspace/train_image_v4.log 2>/dev/null")
res["aud_tail"] = subprocess.getoutput("tail -n 25 /workspace/train_audio_v5_hyper.log 2>/dev/null || tail -n 25 /workspace/train_audio_v4.log 2>/dev/null")
res["audit_tail"] = subprocess.getoutput("tail -n 20 /workspace/stage5_audit.log 2>/dev/null")
ap = pathlib.Path("/content/omnicodec/benchmark_results/stress_audit_1000.json")
res["audit_done"] = ap.exists() and ap.stat().st_size > 10000
print("PROBE_JSON:" + json.dumps(res))
"""
    rc, out = colab_exec_py(session, code, timeout=45)
    if rc == 0:
        for ln in out.splitlines():
            if ln.startswith("PROBE_JSON:"):
                try:
                    return json.loads(ln[len("PROBE_JSON:"):])
                except Exception:
                    pass
    return {}


def launch_detached_cmd(session: str, cmd: str, log_file: str) -> bool:
    # Atomic in-VM guard: never launch a second training process if ANY training.train_* process is already running!
    code = f"""
import subprocess
if subprocess.run(['pgrep', '-f', 'python3.*training\\.train_'], capture_output=True).returncode == 0:
    print('ALREADY_RUNNING')
else:
    cmd = {cmd!r}
    lf = {log_file!r}
    with open(lf, 'a') as fh:
        fh.write('\\n=== LAUNCH ' + cmd + ' ===\\n')
    subprocess.Popen(
        ['setsid', 'bash', '-lc', f'cd /content/omnicodec && git pull --ff-only origin main || true; {{cmd}} >> {{lf}} 2>&1'],
        start_new_session=True,
    )
    print('LAUNCH_OK')
"""
    rc, out = colab_exec_py(session, code, timeout=45)
    ok = rc == 0 and ("LAUNCH_OK" in out or "ALREADY_RUNNING" in out)
    log(f"Launch on '{session}': {'ALREADY_RUNNING' if 'ALREADY_RUNNING' in out else ('OK' if ok else 'FAILED')} -> {cmd}")
    return ok


def promote_and_upload_all(session: str) -> None:
    code = f"""
import shutil
from pathlib import Path
from huggingface_hub import HfApi

tok = Path('/root/.cache/huggingface/token').read_text().strip()
api = HfApi(token=tok)
mdir = Path('/content/omnicodec/models')
for stem in ('omni_video_dcvc_uf', 'omni_image_v4_dcvc', 'omni_audio_v5_hyper', 'omni_audio_v4_predictor'):
    best = mdir / f'{{stem}}.best.pt'
    cur = mdir / f'{{stem}}.pt'
    if best.exists() and best.stat().st_size > 1_000_000:
        shutil.copy2(best, cur)
    for fn in (f'{{stem}}.pt', f'{{stem}}.best.pt', f'{{stem}}.metrics.json'):
        p = mdir / fn
        if p.exists() and p.stat().st_size > 100:
            try:
                api.upload_file(path_or_fileobj=str(p), path_in_repo=fn, repo_id={HF_REPO!r}, commit_message=f'Promote & sync {{fn}}')
                print('Uploaded', fn, flush=True)
            except Exception as e:
                print('Upload err', fn, e, flush=True)
print('PROMOTE_OK')
"""
    rc, out = colab_exec_py(session, code, timeout=180)
    log(f"Promote & upload '{session}': rc={rc} ({out.splitlines()[-1] if out else ''})")


def launch_stage5_audit_and_export(session: str) -> bool:
    """Pull all 3 promoted final weights onto `session`, run 3,600+ Audit + Calibration + Export, upload ALL to HF!"""
    script = f"""
import shutil, subprocess, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

tok = Path('/root/.cache/huggingface/token').read_text().strip()
api = HfApi(token=tok)
repo = Path('/content/omnicodec')
mdir = repo / 'models'

# 0. Ensure Stage-5 packages (onnx, onnxruntime, audiobox_aesthetics) are present
for _mod, _pkg in [('onnx', 'onnx'), ('onnxruntime', 'onnxruntime'), ('audiobox_aesthetics', 'audiobox-aesthetics'), ('resampy', 'resampy'), ('cdpam', 'cdpam')]:
    try:
        __import__(_mod)
    except Exception:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', _pkg], check=False)

# 1. Sync all 3 latest V4 checkpoints from HuggingFace Hub
for fn in [
    'omni_video_dcvc_uf.pt', 'omni_video_dcvc_uf.metrics.json',
    'omni_image_v4_dcvc.pt', 'omni_image_v4_dcvc.metrics.json',
    'omni_audio_v5_hyper.pt', 'omni_audio_v5_hyper.metrics.json',
    'omni_audio_v4_predictor.pt', 'omni_audio_v4_predictor.metrics.json',
]:
    try:
        dl = hf_hub_download({HF_REPO!r}, fn, token=tok)
        shutil.copy2(dl, mdir / fn)
        print('[stage5] Synced', fn, flush=True)
    except Exception as e:
        print('[stage5] Sync note', fn, e, flush=True)

# 2. Run 3,600+ Real-World Audit with Qwen4-35B-A3B + 2025-2026 Human Judges
subprocess.run([sys.executable, '-u', 'benchmarks/stress_audit_1000_colab.py'], cwd=str(repo), check=False)

# 3. Run Perceptual Curve Calibration & mirror into benchmark_results/ for HF upload
subprocess.run([sys.executable, '-u', 'benchmarks/calibrate_perceptual_curve.py'], cwd=str(repo), check=False)
cal_p = mdir / 'omni_image_v4_calibration.json'
if cal_p.exists():
    (repo / 'benchmark_results').mkdir(parents=True, exist_ok=True)
    shutil.copy2(cal_p, repo / 'benchmark_results' / 'omni_image_v4_calibration.json')

# 4. Re-export Final Frozen V4 Production Runtime Artifacts (ONNX FP32/FP16/INT8 + WebGPU + CoreML)
subprocess.run([sys.executable, '-u', '-m', 'omnicodec.export.export_decoders', '--out-dir', 'models/exported_v4_runtime'], cwd=str(repo), check=False)

# 5. Upload ALL benchmark reports & exported runtime artifacts to HuggingFace
for folder, prefix in [(repo / 'benchmark_results', 'benchmark_results'), (mdir / 'exported_v4_runtime', 'exported_v4_runtime')]:
    if folder.exists():
        try:
            api.upload_folder(folder_path=str(folder), path_in_repo=prefix, repo_id={HF_REPO!r}, commit_message=f'Upload final {{prefix}}')
            print('[stage5] Uploaded folder:', prefix, flush=True)
        except Exception as e:
            print('[stage5] Upload folder err:', prefix, e, flush=True)
print('STAGE5_COMPLETE', flush=True)
"""
    code = f"""
import subprocess
from pathlib import Path
Path('/workspace/run_stage5_audit.py').write_text({script!r})
subprocess.Popen(['setsid', 'python3', '-u', '/workspace/run_stage5_audit.py'], stdout=open('/workspace/stage5_audit.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
print('LAUNCH_OK')
"""
    rc, out = colab_exec_py(session, code, timeout=45)
    ok = rc == 0 and "LAUNCH_OK" in out
    log(f"Launched Stage-5 Audit + Calibration + Export on '{session}': {'OK' if ok else 'FAILED'}")
    return ok


def _fmt_gpu(raw: str) -> str:
    if not raw:
        return ""
    parts = [x.strip() for x in raw.split(",")]
    if len(parts) >= 4:
        name = parts[0].replace("NVIDIA ", "")
        used_gb = float(parts[2].split()[0]) / 1024.0
        tot_gb = float(parts[3].split()[0]) / 1024.0
        return f"{name} · {parts[1].replace(' ', '')} · {used_gb:.1f}/{tot_gb:.0f}GB"
    return raw


def publish_status(usage: dict[str, Any], g1: dict[str, Any], g2: dict[str, Any], phase: str, stage5_done: bool) -> None:
    vid_m = g1.get("vid_metrics") or g2.get("vid_metrics") or {}
    img_m = g2.get("img_metrics") or g1.get("img_metrics") or {}
    aud5_m = g1.get("aud5_metrics") or g2.get("aud5_metrics") or {}
    aud_m = aud5_m or g1.get("aud_metrics") or g2.get("aud_metrics") or {}

    vid_ep = int(vid_m.get("epoch", 0))
    img_ep = int(img_m.get("epoch", 0))
    aud_ep = int(aud_m.get("epoch", 0))
    aud_tot = 30 if aud5_m else 36

    vid_run = bool(g1.get("vid_running") or g2.get("vid_running"))
    img_run = bool(g1.get("img_running") or g2.get("img_running"))
    aud_run = bool(g1.get("aud_running") or g2.get("aud_running"))
    aud5_run = bool(g1.get("audit_running") or g2.get("audit_running"))

    vid_done = (not vid_run) and vid_ep >= 32
    img_done = (not img_run) and img_ep >= 30
    aud_done = (not aud_run) and aud_ep >= 24

    vid_pct = min(100.0, (vid_ep / 56.0) * 100.0) if vid_ep > 32 else min(99.0, (vid_ep / 56.0) * 100.0)
    img_pct = min(100.0, (img_ep / 54.0) * 100.0) if img_ep > 30 else min(99.0, (img_ep / 54.0) * 100.0)
    aud_pct = min(100.0, (aud_ep / 36.0) * 100.0)

    spent = float(usage.get("spent", 0.0))
    rem_cu = max(0.0, CAP_CU - spent)
    rate = float(usage.get("rate", 0.0))
    rem_hr = (rem_cu / rate) if rate > 1.0 else (rem_cu / 24.7)
    overall = 100.0 if phase == "done" else round(min(99.5, (spent / CAP_CU) * 100.0), 1)

    gpus = [x for x in (_fmt_gpu(g1.get("gpu", "")), _fmt_gpu(g2.get("gpu", ""))) if x]
    payload = {
        "timestamp": time.time(),
        "state": "idle" if phase == "done" else "training",
        "overall_pct": overall,
        "current_stage": f"Dual-Blackwell Autonomous Training · {spent:.0f}/{CAP_CU:.0f} units (~{rem_hr:.1f} hr left)" if phase != "done" else "All 2026 Models Trained & Audited (75% Budget Complete)",
        "current_detail": f"Video: Pass {vid_ep}/56 | Images: Pass {img_ep}/54 | Audio: Pass {aud_ep}/36 | Phase: {phase}",
        "gpu": "  +  ".join(gpus) if gpus else "Stopped",
        "compute_balance_units": usage.get("bal", 0.0),
        "compute_rate_per_hour": rate,
        "compute_spent_units": spent,
        "compute_budget_remaining_units": round(rem_cu, 1),
        "compute_budget_cap_units": CAP_CU,
        "compute_budget_used_pct": round((spent / CAP_CU) * 100.0, 1) if spent > 0 else 0.0,
        "stages": [
            {
                "id": "V4-VID",
                "label": "Video — Equal Paused-Frame (56 passes, 256px → 384px)",
                "status": "running" if vid_run else ("done" if vid_done else "pending"),
                "progress": f"Pass {vid_ep} of 56",
                "est_time": "Running" if vid_run else ("Done!" if vid_done else "Queued"),
                "est_cu": f"~{max(0, 56 - vid_ep) * 5.2:.0f} units",
            },
            {
                "id": "V4-IMG",
                "label": "Images — 2026 Engine + Small Text (54 passes, 640px → 768px)",
                "status": "running" if img_run else ("done" if img_done else "pending"),
                "progress": f"Pass {img_ep} of 54",
                "est_time": "Running" if img_run else ("Done!" if img_done else "Acquiring GPU #2"),
                "est_cu": f"~{max(0, 54 - img_ep) * 6.5:.0f} units",
            },
            {
                "id": "V4-AUD",
                "label": "Audio — 48 kHz Stereo Human-JND Breakthrough (30 passes)" if aud5_m else "Audio — 48 kHz Stereo Causal Predictor (36 passes)",
                "status": "running" if aud_run else ("done" if aud_done else "pending"),
                "progress": f"Pass {aud_ep} of {aud_tot}",
                "est_time": "Running" if aud_run else ("Done!" if aud_done else "Queued after Video"),
                "est_cu": f"~{max(0, aud_tot - aud_ep) * 2.0:.0f} units",
            },
            {
                "id": "V4-AUDIT",
                "label": "Final 3,600+ Real-World Quality Audit & Device Export",
                "status": "running" if aud5_run else ("done" if stage5_done else "pending"),
                "progress": "Complete" if stage5_done else ("Running" if aud5_run else "Reserved (~75 units)"),
                "est_time": "Done!" if stage5_done else "~3 hr",
                "est_cu": "~55 units",
            },
        ],
    }
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(STATUS_FILE)

    # Sync live status JSON to HuggingFace so Mac :8080 can read it anytime!
    try:
        tok = _read_hf_token()
        if tok:
            from huggingface_hub import HfApi
            HfApi(token=tok).upload_file(
                path_or_fileobj=str(STATUS_FILE),
                path_in_repo="training_status.json",
                repo_id=HF_REPO,
                commit_message="Live dual-Blackwell status sync",
            )
    except Exception:
        pass


def fetch_hf_epochs() -> dict[str, int]:
    """Read latest committed epoch numbers from HuggingFace so 24h VM resets never lose modality progress."""
    out = {"vid": 0, "img": 0, "aud": 0}
    try:
        from huggingface_hub import hf_hub_download

        tok = _read_hf_token() or None
        for key, fn in (
            ("vid", "omni_video_dcvc_uf.metrics.json"),
            ("img", "omni_image_v4_dcvc.metrics.json"),
            ("aud", "omni_audio_v4_predictor.metrics.json"),
            ("aud5", "omni_audio_v5_hyper.metrics.json"),
        ):
            try:
                p = hf_hub_download(HF_REPO, fn, token=tok)
                out[key] = int(json.loads(Path(p).read_text(encoding="utf-8")).get("epoch", 0))
            except Exception:
                pass
    except Exception:
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Autonomous 24/7 Dual-Blackwell 75%-CU-Maximizing Orchestrator")
    ap.add_argument("--poll-seconds", type=int, default=90)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "phase": "train",
        "bootstrapped": {},
        "stage5_launched": False,
        "stage5_done": False,
        "vid_bs": 4,
        "vid_hires_bs": 2,
        "img_bs": 8,
        "img_hires_bs": 4,
        "aud_bs": 16,
        "last_hf_status_push": 0.0,
        "max_epochs": {"vid": 0, "img": 0, "aud": 0},
        "oom_sigs": {},
    }
    if STATE_FILE.exists():
        try:
            state.update(json.loads(STATE_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass

    if args.dry_run:
        u = get_colab_usage()
        s = get_colab_sessions()
        s1, s2 = resolve_gpu_slots(s)
        print(json.dumps({"usage": u, "sessions": s, "slot1": s1, "slot2": s2, "cap_cu": CAP_CU, "audit_start_cu": AUDIT_START_CU, "hard_stop_cu": HARD_STOP_CU}, indent=2))
        return

    ka = KeepaliveManager()
    log(f"Starting Autonomous Dual-Blackwell Orchestrator | cap={CAP_CU} | audit_start={AUDIT_START_CU} | hard_stop={HARD_STOP_CU}")

    try:
        while True:
            usage = get_colab_usage()
            sessions = get_colab_sessions()
            spent = float(usage.get("spent", 0.0)) if usage.get("ok") else 0.0

            log(f"Heartbeat | phase={state['phase']} | spent={spent:.1f}/{CAP_CU:.0f} CUs (bal={usage.get('bal')}, rate={usage.get('rate')}/hr) | sessions={sessions}")

            # --- HARD EMERGENCY CEILING CHECK (NEVER EXCEED 75.0%!) ---
            if usage.get("ok") and spent >= HARD_STOP_CU:
                log(f"Reached HARD_STOP_CU ({spent:.1f} >= {HARD_STOP_CU}) -> final promote + clean shutdown!")
                for s in list(sessions.keys()):
                    promote_and_upload_all(s)
                ka.stop_all()
                stop_all_sessions()
                state["phase"] = "done"
                STATE_FILE.write_text(json.dumps(state, indent=2))
                publish_status(get_colab_usage(), {}, {}, "done", bool(state.get("stage5_done")))
                log("ALL DONE cleanly within 75.0% monthly budget!")
                break

            # Keep SSH alive for every active allowed session; reject stray non-G4/H100 VMs
            for s, info in list(sessions.items()):
                hw = info.get("hw", "UNKNOWN")
                if hw not in ALLOWED_GPUS and hw != "UNKNOWN":
                    log(f"Rule R189 guard: stopping unauthorized {hw} session '{s}'")
                    stop_session(s)
                    sessions.pop(s, None)
                else:
                    ka.ensure(s)

            slot1, slot2 = resolve_gpu_slots(sessions)

            # --- PHASE 1: DUAL-BLACKWELL FULL-POWER TRAINING (spent < 1,785 CUs) ---
            if state["phase"] == "train" and spent < AUDIT_START_CU:
                # 1A. Ensure GPU #1 (`slot1`, adopting live `[?]` G4 endpoint or creating `omni-train`) is online
                if slot1 is None:
                    hw = try_acquire_blackwell("omni-train")
                    if hw:
                        sessions = get_colab_sessions()
                        slot1, slot2 = resolve_gpu_slots(sessions)
                        if slot1:
                            ka.ensure(slot1)
                            state["bootstrapped"][slot1] = False
                if slot1 and not state["bootstrapped"].get(slot1):
                    # Check if live training is already running on slot1; never interrupt running training!
                    p_check = probe_vm(slot1)
                    if p_check.get("vid_running") or p_check.get("img_running") or p_check.get("aud_running"):
                        log(f"Adopted live running training session on GPU #1 ('{slot1}') without interruption!")
                        state["bootstrapped"][slot1] = True
                    elif bootstrap_colab_vm(slot1, start_studio=True):
                        state["bootstrapped"][slot1] = True

                # 1B. Ensure GPU #2 (`slot2` -> `omni-train-2`) is online & bootstrapped
                if slot2 is None:
                    hw2 = try_acquire_blackwell("omni-train-2")
                    if hw2:
                        sessions = get_colab_sessions()
                        slot1, slot2 = resolve_gpu_slots(sessions)
                        if slot2:
                            ka.ensure(slot2)
                            state["bootstrapped"][slot2] = False
                if slot2 and not state["bootstrapped"].get(slot2):
                    if bootstrap_colab_vm(slot2, start_studio=False):
                        state["bootstrapped"][slot2] = True

                g1 = probe_vm(slot1) if slot1 else {}
                g2 = probe_vm(slot2) if slot2 else {}

                # Check OOM auto-recovery on both GPUs (at most once per unique crashed log tail!)
                oom_sigs = state.setdefault("oom_sigs", {})
                if (not g1.get("vid_running")) and "OutOfMemoryError" in (g1.get("vid_tail") or ""):
                    sig = (g1.get("vid_tail") or "")[-180:]
                    if oom_sigs.get("vid") != sig:
                        oom_sigs["vid"] = sig
                        state["vid_bs"] = max(1, state["vid_bs"] // 2)
                        state["vid_hires_bs"] = max(1, state["vid_hires_bs"] // 2)
                        log(f"OOM detected on Video -> halving batch size to vid_bs={state['vid_bs']}, hires={state['vid_hires_bs']}")
                if (not g2.get("img_running")) and "OutOfMemoryError" in (g2.get("img_tail") or ""):
                    sig = (g2.get("img_tail") or "")[-180:]
                    if oom_sigs.get("img") != sig:
                        oom_sigs["img"] = sig
                        state["img_bs"] = max(2, state["img_bs"] // 2)
                        state["img_hires_bs"] = max(1, state["img_hires_bs"] // 2)
                        log(f"OOM detected on Image -> halving batch size to img_bs={state['img_bs']}, hires={state['img_hires_bs']}")

                # Check shared progress across BOTH GPUs + HuggingFace Hub so ALL 3 modalities ALWAYS complete R1 before extra polish!
                hf_ep = fetch_hf_epochs()
                max_ep = state.setdefault("max_epochs", {"vid": 0, "img": 0, "aud": 0})
                vid_ep_global = max(
                    int(max_ep.get("vid", 0)),
                    int(hf_ep.get("vid", 0)),
                    int((g1.get("vid_metrics") or {}).get("epoch", 0)),
                    int((g2.get("vid_metrics") or {}).get("epoch", 0)),
                )
                img_ep_global = max(
                    int(max_ep.get("img", 0)),
                    int(hf_ep.get("img", 0)),
                    int((g1.get("img_metrics") or {}).get("epoch", 0)),
                    int((g2.get("img_metrics") or {}).get("epoch", 0)),
                )
                aud_ep_global = max(
                    int(max_ep.get("aud", 0)),
                    int(hf_ep.get("aud", 0)),
                    int((g1.get("aud_metrics") or {}).get("epoch", 0)),
                    int((g2.get("aud_metrics") or {}).get("epoch", 0)),
                )
                max_ep["vid"], max_ep["img"], max_ep["aud"] = vid_ep_global, img_ep_global, aud_ep_global
                img_busy_anywhere = bool(g1.get("img_running") or g2.get("img_running"))
                aud_busy_anywhere = bool(g1.get("aud_running") or g2.get("aud_running"))

                # --- GPU #1 (`slot1`) DISPATCH: Video R1 -> Fallback Images -> Audio V4 -> Video R2 High-Res -> Video Polish ---
                aud5_ep_global = max(
                    int(hf_ep.get("aud5", 0)),
                    int((g1.get("aud5_metrics") or {}).get("epoch", 0)),
                    int((g2.get("aud5_metrics") or {}).get("epoch", 0)),
                )
                if slot1 and g1.get("ok") and not (g1.get("vid_running") or g1.get("aud_running") or g1.get("img_running")):
                    vid_ep = vid_ep_global
                    if vid_ep < 32:
                        launch_detached_cmd(
                            slot1,
                            f"python3 -u -m training.train_video_dcvc_uf --model-structure htl --epochs 32 --batch-size {state['vid_bs']} --crop-size 256 --steps-per-epoch 1800 --lr 2.5e-5 --resume",
                            "/workspace/train_master.log",
                        )
                    elif img_ep_global < 30 and not img_busy_anywhere and slot2 is None:
                        launch_detached_cmd(
                            slot1,
                            f"python3 -u -m training.train_image_v4_dcvc --epochs 30 --batch-size {state['img_bs']} --grad-accum 2 --crop-size 640 --max-steps-per-epoch 4500 --lr-backbone 2.5e-5 --lr-heads 2.0e-4",
                            "/workspace/train_image_v4.log",
                        )
                    elif aud5_ep_global < 30 and not aud_busy_anywhere:
                        launch_detached_cmd(
                            slot1,
                            "python3 -u -m training.train_audio_v5_hyper --epochs 30 --batch-size 4 --grad-accum 2 --target-clips 8000 --max-steps-per-epoch 1200 --lr 2.5e-4 --target-kbps 0.95 --rate-weight 0.55",
                            "/workspace/train_audio_v5.log",
                        )
                    elif vid_ep < 56:
                        launch_detached_cmd(
                            slot1,
                            f"python3 -u -m training.train_video_dcvc_uf --model-structure htl --epochs 56 --batch-size {state['vid_hires_bs']} --crop-size 384 --steps-per-epoch 1600 --lr 1.2e-5 --rate-weight 1.45 --r2-tight-rate --resume",
                            "/workspace/train_master.log",
                        )
                    else:
                        next_ep = vid_ep + 12
                        launch_detached_cmd(
                            slot1,
                            f"python3 -u -m training.train_video_dcvc_uf --model-structure htl --epochs {next_ep} --batch-size {state['vid_hires_bs']} --crop-size 384 --steps-per-epoch 1600 --lr 6e-6 --rate-weight 1.55 --r2-tight-rate --resume",
                            "/workspace/train_master.log",
                        )

                # --- GPU #2 (`slot2`) DISPATCH: Images V4 R1 -> Fallback Audio -> Images V4 R2 High-Res Tight-Rate -> Images Polish ---
                if slot2 and g2.get("ok") and not (g2.get("img_running") or g2.get("aud_running") or g2.get("vid_running")):
                    img_ep = img_ep_global
                    if img_ep < 30:
                        launch_detached_cmd(
                            slot2,
                            f"python3 -u -m training.train_image_v4_dcvc --epochs 30 --batch-size {state['img_bs']} --grad-accum 2 --crop-size 640 --max-steps-per-epoch 4500 --lr-backbone 2.5e-5 --lr-heads 2.0e-4",
                            "/workspace/train_image_v4.log",
                        )
                    elif aud_ep_global < 36 and not aud_busy_anywhere:
                        launch_detached_cmd(
                            slot2,
                            f"python3 -u -m training.train_audio_v4_moss --epochs 36 --batch-size {state['aud_bs']} --grad-accum 2 --target-clips 24000 --max-steps-per-epoch 1800 --lr 2.0e-4",
                            "/workspace/train_audio_v4.log",
                        )
                    elif img_ep < 54:
                        launch_detached_cmd(
                            slot2,
                            f"python3 -u -m training.train_image_v4_dcvc --epochs 54 --batch-size {state['img_hires_bs']} --grad-accum 4 --crop-size 768 --max-steps-per-epoch 4000 --lambda-rate 5.20 --lr-backbone 1.2e-5 --lr-heads 8.0e-5",
                            "/workspace/train_image_v4.log",
                        )
                    else:
                        next_ep = img_ep + 12
                        launch_detached_cmd(
                            slot2,
                            f"python3 -u -m training.train_image_v4_dcvc --epochs {next_ep} --batch-size {state['img_hires_bs']} --grad-accum 4 --crop-size 768 --max-steps-per-epoch 4000 --lambda-rate 5.60 --lr-backbone 6e-6 --lr-heads 3e-5",
                            "/workspace/train_image_v4.log",
                        )

            # --- PHASE 2: RESERVE BUDGET HIT (>= 1,785 CUs) -> PROMOTE -> STOP GPU #2 -> STAGE-5 AUDIT + TOP-UP ---
            else:
                if state["phase"] == "train":
                    log(f"Reached AUDIT_START_CU ({spent:.1f} >= {AUDIT_START_CU}) -> transitioning to Stage-5 Final Audit & Export!")
                    for s in list(sessions.keys()):
                        promote_and_upload_all(s)
                    if slot2:
                        ka.stop(slot2)
                        stop_session(slot2)
                        sessions.pop(slot2, None)
                        slot2 = None
                    state["phase"] = "audit"

                if slot1 is None:
                    hw = try_acquire_blackwell("omni-train")
                    if hw:
                        sessions = get_colab_sessions()
                        slot1, _ = resolve_gpu_slots(sessions)
                        if slot1:
                            ka.ensure(slot1)
                            bootstrap_colab_vm(slot1, start_studio=True)

                g1 = probe_vm(slot1) if slot1 else {}
                g2 = {}

                if state["phase"] == "audit" and slot1:
                    if not state["stage5_launched"]:
                        # Stop lingering training cleanly only after promoting & uploading best weights to HF
                        promote_and_upload_all(slot1)
                        colab_exec_py(slot1, "import subprocess; subprocess.run(['pkill', '-f', 'training.train_'], capture_output=True)", timeout=20)
                        if launch_stage5_audit_and_export(slot1):
                            state["stage5_launched"] = True
                    elif "STAGE5_COMPLETE" in (g1.get("audit_tail") or "") or (g1.get("audit_done") and not g1.get("audit_running")):
                        state["stage5_done"] = True
                        if spent < TOPUP_TARGET_CU - 8.0:
                            log(f"Stage-5 Audit done at {spent:.1f} CUs (< {TOPUP_TARGET_CU}) -> running final polish top-up to exact 75%!")
                            state["phase"] = "topup"
                        else:
                            log(f"Stage-5 Audit done at {spent:.1f} CUs -> clean final shutdown!")
                            ka.stop_all()
                            stop_all_sessions()
                            state["phase"] = "done"
                            STATE_FILE.write_text(json.dumps(state, indent=2))
                            publish_status(get_colab_usage(), g1, g2, "done", True)
                            break

                elif state["phase"] == "topup" and slot1:
                    if spent >= TOPUP_TARGET_CU:
                        promote_and_upload_all(slot1)
                        ka.stop_all()
                        stop_all_sessions()
                        state["phase"] = "done"
                        STATE_FILE.write_text(json.dumps(state, indent=2))
                        publish_status(get_colab_usage(), g1, g2, "done", True)
                        break
                    if not (g1.get("img_running") or g1.get("vid_running") or g1.get("aud_running")):
                        img_ep = int((g1.get("img_metrics") or {}).get("epoch", 54))
                        launch_detached_cmd(
                            slot1,
                            f"python3 -u -m training.train_image_v4_dcvc --epochs {img_ep + 4} --batch-size 4 --grad-accum 4 --crop-size 768 --max-steps-per-epoch 2500 --lambda-rate 5.60 --lr-backbone 5e-6 --lr-heads 2e-5",
                            "/workspace/train_image_v4.log",
                        )

            STATE_FILE.write_text(json.dumps(state, indent=2))
            if time.time() - float(state.get("last_hf_status_push", 0.0)) >= 120.0:
                publish_status(usage, g1, g2, state["phase"], bool(state.get("stage5_done")))
                state["last_hf_status_push"] = time.time()
                STATE_FILE.write_text(json.dumps(state, indent=2))

            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        log("Orchestrator interrupted by signal; leaving active Colab jobs untouched.")


if __name__ == "__main__":
    main()
