"""Automated 0-CU/hr Colab H100 / G4 Availability Watcher & Auto-Bootstrap (Rule R189).

Polls Colab cleanly every `--interval` seconds for an H100 (80 GB, 83.7 TFLOPS/CU) or
G4 (96 GB Blackwell) GPU without ever spawning stray CPU/A100/L4 VMs.

The instant an H100 or G4 is acquired:
  1. Verifies `/tmp/omni_train_ctl` SSH ControlMaster connects cleanly.
  2. Streams a lightweight (<500 KB) code tarball to `/workspace/omni_codec` and links `/content/omnicodec`.
  3. Copies local base prior checkpoints (for fast warm-start) and installs pinned Option-B judges.
  4. Launches Studio API (`uvicorn`) + `training/colab_master_runner.py` via `setsid`.
  5. Writes `/tmp/omni_gpu_acquired.json` and exits 0 to wake up the coordinator immediately.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path("/Users/evanliu/image_compression")
CTL = Path("/tmp/omni_train_ctl")
ACQUIRED_JSON = Path("/tmp/omni_gpu_acquired.json")
LOCAL_MODELS = REPO / "models"
STUDIO_URL = "http://127.0.0.1:8000"
SESSION = "omni-train"
TARGETS = ["H100", "G4"]


def _get_sessions() -> str:
    try:
        return subprocess.check_output(["colab", "--auth", "adc", "sessions"], text=True, timeout=20, stderr=subprocess.STDOUT)
    except Exception:
        return ""


def _find_target_session(sess_txt: str, session: str = SESSION) -> str | None:
    for line in sess_txt.splitlines():
        if f"[{session}]" in line:
            m = re.search(r"Hardware:\s*([A-Za-z0-9_]+)", line)
            if m and m.group(1) in TARGETS:
                return m.group(1)
    return None


def _cleanup_non_target_session(session: str = SESSION) -> None:
    txt = _get_sessions()
    if f"[{session}]" in txt and _find_target_session(txt, session) is None:
        print(f"[{time.strftime('%H:%M:%S')}] Guard: stopping non-H100/G4 stray '{session}' session...", flush=True)
        subprocess.run(["colab", "--auth", "adc", "stop", "-s", session], capture_output=True, text=True, timeout=30)


def _post_waiting_status(attempt: int, last_msg: str) -> None:
    bal, spent = None, None
    try:
        u = subprocess.check_output(["colab", "--auth", "adc", "usage"], text=True, timeout=15)
        mb = re.search(r"Current balance:\s*([0-9.]+)", u)
        if mb:
            bal = round(float(mb.group(1)), 1)
            spent = round(max(0.0, 2492.0 - bal), 1)
    except Exception:
        pass
    cap = 1869.0
    status = {
        "timestamp": time.time(),
        "state": "idle",
        "overall_pct": 0.0,
        "current_stage": f"Hunting H100 / G4 GPU (0 CU/hr · Check #{attempt})",
        "current_detail": last_msg[:140],
        "gpu": "Waiting for H100 (80GB) or G4 (96GB) — 0.00 units/hr",
        "compute_balance_units": bal,
        "compute_rate_per_hour": 0.0,
        "compute_spent_units": spent,
        "compute_budget_remaining_units": round(max(0.0, cap - spent), 1) if spent is not None else None,
        "compute_budget_cap_units": cap,
        "compute_budget_used_pct": round(min(100.0, (spent / cap) * 100.0), 1) if spent is not None else None,
        "stages": [
            {"id": "2C", "label": "Option-B Open-World Image V3 (SigLIP-2 + Sparse 8x + ColorVideoVDP/DeepGaze/PIPAL · 512px · 24 passes)", "status": "pending", "progress": "Waiting for H100/G4", "est_time": "~10 hr (H100)", "est_cu": "~120 units"},
            {"id": "1C", "label": "Option-B Neural Audio V3 (40k studio clips + CDPAM Human JND + WavLM · 18 passes)", "status": "pending", "progress": "Queued", "est_time": "~3.5 hr (H100)", "est_cu": "~42 units"},
            {"id": "3", "label": "Option-B Neural Video N2 (27M DCVC-DC + ColorVideoVDP Flicker + SigLIP-2 · 40 passes)", "status": "pending", "progress": "Queued", "est_time": "~8 hr (H100)", "est_cu": "~95 units"},
            {"id": "5", "label": "2,500+ File Zero-Shot Multi-Modal Audit + Qwen3-VL Perceptual Critic", "status": "pending", "progress": "Queued", "est_time": "~1 hr (H100)", "est_cu": "~12 units"},
        ],
    }
    try:
        (LOCAL_MODELS / "training_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        req = urllib.request.Request(
            f"{STUDIO_URL}/api/internal/training_status",
            data=json.dumps(status).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4) as r:
            r.read()
    except Exception:
        pass


def _try_acquire(gpu: str, timeout_s: int = 75, session: str = SESSION) -> tuple[bool, str]:
    env = dict(os.environ)
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(max(45, timeout_s - 10))
    try:
        res = subprocess.run(
            ["colab", "--auth", "adc", "start", "-s", session, "--gpu", gpu],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        if res.returncode == 0:
            found = _find_target_session(_get_sessions(), session)
            if found:
                return True, f"Acquired {found}!"
        _cleanup_non_target_session(session)
        if "HTTP 503" in out or "HTTP 504" in out or "HTTP 502" in out:
            return False, f"{gpu}: HTTP 503 (temporarily out of capacity)"
        last = out.splitlines()[-1] if out.splitlines() else f"{gpu} unavailable (rc={res.returncode})"
        return False, f"{gpu}: {last[:110]}"
    except subprocess.TimeoutExpired:
        _cleanup_non_target_session(session)
        return False, f"{gpu}: timed out ({timeout_s}s)"
    except Exception as e:
        _cleanup_non_target_session(session)
        return False, f"{gpu}: {e}"


def _wait_for_ssh_ctl(ctl: Path, session: str, max_wait: int = 90) -> bool:
    t0 = time.time()
    while time.time() - t0 < max_wait:
        if ctl.exists():
            rc = subprocess.run(
                ["ssh", "-S", str(ctl), "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", f"root@{session}", "echo ok"],
                capture_output=True,
                text=True,
            ).returncode
            if rc == 0:
                return True
        time.sleep(3)
    return False


def _bootstrap_and_launch(gpu: str, session: str = SESSION, ctl: Path = CTL, runner: str = "master") -> None:
    print(f"\n>>> Waiting for persistent SSH ControlMaster ({ctl}) to connect to {gpu} ({session})...", flush=True)
    if not _wait_for_ssh_ctl(ctl, session, max_wait=120):
        print("!!! SSH ControlMaster did not connect within 120s — exiting so coordinator can inspect!", flush=True)
        sys.exit(2)

    print(">>> Streaming lightweight (<500 KB) OmniCodec code tarball to /workspace/omni_codec...", flush=True)
    subprocess.run(
        ["ssh", "-S", str(ctl), "-o", "BatchMode=yes", f"root@{session}", "mkdir -p /workspace/omni_codec/models && ln -sfn /workspace/omni_codec /content/omnicodec"],
        check=True,
    )
    tar_cmd = (
        f"COPYFILE_DISABLE=1 tar -C {REPO} "
        "--exclude='.git' --exclude='.venv' --exclude='models' --exclude='train_cache*' "
        "--exclude='x_demo_videos' --exclude='demo_stocks/viral_media' --exclude='benchmark_results' "
        "--exclude='__pycache__' --exclude='._*' "
        "-czf - omnicodec training benchmarks pyproject.toml demo_stocks/images demo_stocks/audio demo_stocks/video | "
        f"ssh -S {ctl} -o BatchMode=yes root@{session} 'tar -xzf - -C /workspace/omni_codec'"
    )
    subprocess.run(tar_cmd, shell=True, check=True)

    # Upload lightweight pretrained prior checkpoints so Stage 2C/1C start cleanly without re-training Phase 1A/2A!
    for ck in ["omni_photo_prior_msillm_0.14bpp.pt", "omni_audio_prior_dac44k.pt"]:
        p = LOCAL_MODELS / ck
        if p.exists():
            print(f">>> Uploading warm-start prior {ck} ({p.stat().st_size/1e6:.1f} MB)...", flush=True)
            subprocess.run(
                ["scp", "-q", "-o", f"ControlPath={ctl}", str(p), f"root@{session}:/workspace/omni_codec/models/{ck}"],
                check=True,
            )

    print(">>> Installing pinned Option-B perceptual judges & codec deps on remote GPU...", flush=True)
    install_script = r"""
set -e
cd /workspace/omni_codec
command -v aria2c >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq aria2 >/dev/null 2>&1 || true)
python3 - << "PY"
import torch, torchvision, torchaudio
with open("/tmp/torch_constraints.txt", "w") as f:
    for pkg, mod in [("torch", torch), ("torchvision", torchvision), ("torchaudio", torchaudio)]:
        f.write(f"{pkg}=={mod.__version__}\n")
print(open("/tmp/torch_constraints.txt").read())
PY
pip install -q -c /tmp/torch_constraints.txt \
  constriction pillow-heif pillow-avif-plugin lpips timm einops soundfile resampy \
  descript-audio-codec transformers datasets accelerate pyiqa cdpam \
  fastapi uvicorn python-multipart opencv-python-headless \
  git+https://github.com/gfxdisp/ColorVideoVDP.git \
  git+https://github.com/matthias-k/DeepGaze.git \
  git+https://github.com/openai/CLIP.git
python3 -c "import torch, pycvvdp, pyiqa, cdpam, deepgaze_pytorch, constriction, transformers; print('DEPS OK on', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1e9,1), 'GB')"
"""
    subprocess.run(
        ["ssh", "-S", str(ctl), "-o", "BatchMode=yes", f"root@{session}", "bash", "-s"],
        input=install_script,
        text=True,
        check=True,
    )

    if runner == "audio_video":
        print(">>> Launching Parallel Audio V3 -> Video N2 Runner via setsid...", flush=True)
        launch_script = r"""
set -e
cd /workspace/omni_codec
export PYTHONPATH=/workspace/omni_codec
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
setsid /usr/bin/python3 -u training/colab_audio_video_runner.py > /workspace/train_av.log 2>&1 < /dev/null &
sleep 2
ps aux | grep -E "colab_audio_video_runner" | grep -v grep
"""
    else:
        print(">>> Launching Studio API (:8000) + Master Option-B Open-World Trainer via setsid...", flush=True)
        launch_script = r"""
set -e
cd /workspace/omni_codec
export PYTHONPATH=/workspace/omni_codec
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
setsid /usr/bin/python3 /usr/local/bin/uvicorn omnicodec.server.app:app --host 127.0.0.1 --port 8000 --log-level info > /workspace/studio_uvicorn.log 2>&1 < /dev/null &
sleep 1
setsid /usr/bin/python3 -u training/colab_master_runner.py > /workspace/train_master.log 2>&1 < /dev/null &
sleep 2
ps aux | grep -E "colab_master_runner|uvicorn" | grep -v grep
"""
    subprocess.run(
        ["ssh", "-S", str(ctl), "-o", "BatchMode=yes", f"root@{session}", "bash", "-s"],
        input=launch_script,
        text=True,
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=45, help="Seconds between availability checks")
    ap.add_argument("--timeout", type=int, default=75, help="Per-GPU start timeout seconds")
    ap.add_argument("--session", type=str, default=SESSION, help="Colab session name")
    ap.add_argument("--ctl", type=str, default=str(CTL), help="SSH ControlMaster socket path")
    ap.add_argument("--runner", type=str, default="master", choices=["master", "audio_video"])
    args = ap.parse_args()
    ctl = Path(args.ctl)
    acq_file = Path(f"/tmp/omni_gpu_acquired_{args.session}.json")

    print(f">>> Starting 0-CU/hr Colab Availability Watcher for {TARGETS} (session={args.session}, runner={args.runner}, poll={args.interval}s)...", flush=True)
    attempt = 0
    while True:
        existing = _find_target_session(_get_sessions(), args.session)
        if existing:
            print(f"[{time.strftime('%H:%M:%S')}] >>> FOUND ACTIVE {existing} SESSION '{args.session}'!", flush=True)
            acq_file.write_text(json.dumps({"gpu": existing, "session": args.session, "acquired_at": time.time()}, indent=2))
            _bootstrap_and_launch(existing, session=args.session, ctl=ctl, runner=args.runner)
            print(f"[{time.strftime('%H:%M:%S')}] >>> BOOTSTRAP COMPLETE ON {existing} ({args.session})!", flush=True)
            return

        attempt += 1
        msgs = []
        for gpu in TARGETS:
            ok, msg = _try_acquire(gpu, timeout_s=args.timeout, session=args.session)
            msgs.append(msg)
            print(f"[{time.strftime('%H:%M:%S')}] Check #{attempt} ({args.session}) -> {msg}", flush=True)
            if ok:
                found = _find_target_session(_get_sessions(), args.session) or gpu
                acq_file.write_text(json.dumps({"gpu": found, "session": args.session, "acquired_at": time.time()}, indent=2))
                _bootstrap_and_launch(found, session=args.session, ctl=ctl, runner=args.runner)
                print(f"[{time.strftime('%H:%M:%S')}] >>> BOOTSTRAP COMPLETE ON {found} ({args.session})!", flush=True)
                return

        if args.session == SESSION:
            _post_waiting_status(attempt, " | ".join(msgs))
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
