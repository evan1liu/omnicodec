"""Regression tests for local_gpu_proxy auto-healing and detached remote uvicorn spawn."""

from __future__ import annotations

from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from omnicodec.server import local_gpu_proxy as lgp


def test_spawn_remote_uvicorn_uses_closed_fds_and_no_setsid_hang() -> None:
    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(list(cmd))

        class _R:
            returncode = 0

        return _R()

    with patch.object(lgp.subprocess, "run", side_effect=_fake_run):
        lgp._spawn_remote_studio_uvicorn()
    assert len(calls) == 1
    cmd = calls[0]
    assert "-n" in cmd
    assert "ControlMaster=no" in cmd
    assert "close_fds=True" in cmd[-1]
    assert "start_new_session=True" in cmd[-1]


def test_health_auto_heals_dropped_train_forward_instead_of_reporting_paused() -> None:
    orig_stopped = lgp._USER_STOPPED
    orig_state = dict(lgp._GPU_STATE)
    try:
        lgp._USER_STOPPED = False
        lgp._GPU_STATE.update({"state": "stopped", "message": "old timeout", "gpu_name": "", "error": "timeout"})
        lgp._LAST_AUTO_REBIND = 0.0

        class _FailClient:
            async def get(self, *args, **kwargs):
                raise httpx.ConnectError("tunnel dropped")

        healed = {"status": "ok", "version": "0.1.0", "device": "cuda", "gpu_name": "NVIDIA RTX PRO 6000 Blackwell"}
        with (
            patch.object(lgp, "_get_http_client", return_value=_FailClient()),
            patch.object(lgp, "_train_ctl_alive", return_value=True),
            patch.object(lgp, "_ensure_train_online_sync", return_value=dict(healed)) as m_heal,
        ):
            client = TestClient(lgp.app, raise_server_exceptions=False)
            resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["gpu_state"] == "online"
        assert "Blackwell" in body["gpu_name"]
        assert m_heal.called
    finally:
        lgp._USER_STOPPED = orig_stopped
        lgp._GPU_STATE.update(orig_state)


def test_blind_eval_option_a_modes_and_persistent_shuffle() -> None:
    html = (lgp.STATIC_DIR / "blind_eval.html").read_text(encoding="utf-8")
    js = (lgp.STATIC_DIR / "media_player.js").read_text(encoding="utf-8")
    assert "Real or Compressed?" in html
    assert "Which Is Better?" in html
    assert "data-m=\"turing\"" in html
    assert "data-m=\"pref\"" in html
    assert "omni_eval_seen_v3" in html
    assert "One is Original, one is .omni." in html
    assert "it.baseline" not in html
    assert 'data-v="TIE"' not in html
    assert "const SWITCH_PAUSE_MS = 5000;" in html
    assert "id=\"audMask\"" in html and "id=\"vidMask\"" in html and "id=\"imgMask\"" in html
    assert "onAudSwitch: switchAud" in html and "onVidSwitch: switchVid" in html
    assert "[[1, 'Fit'], [2, '2×'], [4, '4×']]" in html
    assert "id=\"studioBack\"" in html
    assert "Watch and listen closely." in html
    assert "omni_eval_active_v1" in html
    assert "onAudSwitch = null" in js
    assert "onAudSwitch ? onAudSwitch(i) : apSetActive(i)" in js
    studio_html = (lgp.STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert 'href="/eval"' in studio_html
    assert "omni_studio_last_v1" in studio_html
    assert TestClient(lgp.app).get("/eval").status_code == 200
    assert TestClient(lgp.app).get("/api/eval/suites").status_code == 200
    dev_red = TestClient(lgp.dev_app).get("/eval", follow_redirects=False)
    assert dev_red.status_code == 302 and dev_red.headers["location"] == "http://127.0.0.1:8000/eval"


def test_blind_eval_video_muxes_and_extracts_stereo_audio(tmp_path) -> None:
    import numpy as np
    from benchmarks.blind_eval_video import _extract_audio_48k_stereo, _write_mp4

    frames = [np.full((64, 64, 3), 120, dtype=np.uint8) for _ in range(24)]
    t = np.linspace(0, 1.0, 48000, endpoint=False, dtype=np.float32)
    tone = np.stack([0.25 * np.sin(2 * np.pi * 440.0 * t), 0.25 * np.sin(2 * np.pi * 660.0 * t)], axis=0)
    mp = tmp_path / "av_test.mp4"
    _write_mp4(frames, 24.0, mp, audio_48k=tone)
    ext = _extract_audio_48k_stereo(mp, 0.0, 0.9, min_rms=0.05)
    assert ext is not None and ext.shape[0] == 2 and ext.shape[1] >= 40000
    from benchmarks.blind_eval_video import _split_scene_gops

    seq = [np.full((64, 64, 3), 30, dtype=np.uint8) for _ in range(12)] + [np.full((64, 64, 3), 210, dtype=np.uint8) for _ in range(12)]
    gops = _split_scene_gops(seq)
    assert len(gops) == 2 and len(gops[0]) == 12 and len(gops[1]) == 12


def test_start_cloud_gpu_zero_hang_and_v54_bootstrap() -> None:
    """Start Cloud GPU must use close_fds detached launcher (never hanging setsid), fast-fail retries, and pull V5.4/V7 weights."""
    import inspect
    from omnicodec.server import local_gpu_proxy as lgp

    worker_src = inspect.getsource(lgp._start_gpu_worker)
    spawn_src = inspect.getsource(lgp._spawn_remote_studio_uvicorn)
    assert "setsid uvicorn" not in worker_src
    assert "_spawn_remote_studio_uvicorn(ctl=STUDIO_CTL, session=SESSION_NAME)" in worker_src
    assert 'COLAB_CLI_ASSIGN_RETRIES="0"' in worker_src
    assert 'COLAB_CLI_REQUEST_TIMEOUT="90"' in worker_src
    assert "omni_image_v5_pulse/*" in worker_src
    assert "descript-audio-codec" in worker_src
    assert "pybind11" in worker_src
    assert "close_fds=True" in spawn_src and "start_new_session=True" in spawn_src
    dash_html = (lgp.STATIC_DIR / "dashboard.html").read_text(encoding="utf-8")
    assert "scheduleHealth(" in dash_html and "1500" in dash_html
    assert "Local Apple Silicon" in dash_html


def test_local_apple_silicon_fallback_serves_when_cloud_stopped(monkeypatch) -> None:
    """When Cloud GPU is stopped (or Colab returns 503), :8000 seamlessly routes /api/compress_async to 0-CU local MPS :8002."""
    from fastapi.testclient import TestClient
    import httpx
    from omnicodec.server import local_gpu_proxy as lgp

    class _FakeLocalClient:
        async def post(self, path, *args, **kwargs):
            return httpx.Response(200, json={"job_id": "local_mps_ok", "status": "queued"})

    monkeypatch.setattr(lgp, "_local_studio_alive", lambda force=False: True)
    monkeypatch.setattr(lgp, "_get_local_client", lambda: _FakeLocalClient())
    monkeypatch.setattr(lgp, "_USER_STOPPED", False)
    with lgp._STATE_LOCK:
        lgp._GPU_STATE["state"] = "stopped"
    client = TestClient(lgp.app)
    rh = client.get("/api/health").json()
    assert rh["status"] == "ok" and rh["local_studio_online"] is True
    rc = client.post("/api/compress_async", files={"file": ("photo.jpg", b"\xff\xd8\xff\xd9", "image/jpeg")})
    assert rc.status_code == 200 and rc.json()["job_id"] == "local_mps_ok"


def test_unified_hive_workspace_hosts_studio_eval_and_dev_on_single_origin() -> None:
    """Port :8000 /workspace unifies Studio, Blind Test, and Dev & Training on one origin for Hive Workspace."""
    from fastapi.testclient import TestClient
    from omnicodec.server import local_gpu_proxy as lgp

    c = TestClient(lgp.app)
    rw = c.get("/workspace")
    assert rw.status_code == 200
    assert 'data-src="/?embed=1"' in rw.text
    assert 'data-src="/eval?embed=1"' in rw.text
    assert 'data-src="/dev?embed=1"' in rw.text
    assert "omni_workspace_tab_v1" in rw.text
    assert c.get("/dev").status_code == 200
    assert "body.embed" in c.get("/").text
    assert "body.embed" in c.get("/eval").text
    assert "body.embed" in c.get("/dev").text


def test_native_hive_workspace_self_contained_dark_and_word_budget() -> None:
    """Native /hive_workspace must render offline-CSP-safe dark HTML with all 3 tabs, CORP/PNA headers, and <=240 visible words."""
    import re
    from fastapi.testclient import TestClient
    from omnicodec.server import local_gpu_proxy as lgp

    r = TestClient(lgp.app).get("/hive_workspace")
    assert r.status_code == 200
    assert r.headers.get("cross-origin-resource-policy") == "cross-origin"
    assert r.headers.get("access-control-allow-private-network") == "true"
    assert "frame-ancestors *" in r.headers.get("content-security-policy", "")
    assert 'data-tab="studio"' in r.text and 'data-tab="eval"' in r.text and 'data-tab="dev"' in r.text
    assert "window.__OMNI_SNAP__=" in r.text
    no_sc = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", r.text, flags=re.S | re.I)
    no_det = re.sub(r"<details[^>]*>.*?</details>", " ", no_sc, flags=re.S | re.I)
    words = re.findall(r"[A-Za-z0-9.×]+", re.sub(r"<[^>]+>", " ", no_det))
    assert len(words) <= 240, f"Too many uncollapsed canvas words: {len(words)}"






