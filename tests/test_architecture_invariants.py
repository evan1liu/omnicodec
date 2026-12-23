"""Automated Bitter-Lesson, Zero-Legacy & 2026 Frontier Architecture Invariant Tests.

Verifies permanently that:
  1. Zero non-generalizable short-fix detectors/routers exist in `omnicodec/`.
  2. Zero legacy V4 neural files or silent classical AV1 / V4 fallbacks remain (`R168`).
  3. Training code contains zero cherry-picked language or synthetic edge-case patches (`R188`).
  4. Active 2026 frontier modules (`OmniImage-V5.5`, `OmniAudio-V7`, `OmniVideo-V5.4`) satisfy
     zero-drift Rust rANS and default `refiner=None` invariants.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def test_zero_short_fix_guards_in_codec_source() -> None:
    forbidden = [
        "detect_qr_and_barcode_boxes",
        "detect_exact_pixel_art",
        "detect_illusion_or_moire",
        "detect_starfield_night_sky",
        "detect_geometric_vector_image",
        "detect_tonal_or_transient_guard",
        "_detect_video_chaos_or_illusion",
        "_encode_av1_stream",
    ]
    for py_path in (REPO / "omnicodec").rglob("*.py"):
        src = py_path.read_text(encoding="utf-8", errors="ignore")
        for sym in forbidden:
            assert sym not in src, f"Forbidden symbol '{sym}' found in {py_path}"


def test_open_world_training_has_no_cherry_picked_patches() -> None:
    img_src = (REPO / "training" / "train_pulse_e2e_human.py").read_text(encoding="utf-8")
    ds_path = REPO / "training" / "datasets_open_world.py"
    combined = img_src + (ds_path.read_text(encoding="utf-8") if ds_path.exists() else "")
    assert "_build_universal_micro_stress_crops" not in combined
    assert "ml_train" not in combined
    assert "edge_hard_crops" not in combined


def test_zero_legacy_v4_files_and_no_silent_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify legacy V4 neural files are deleted and missing weights raise explicit errors (no silent fallbacks)."""
    for dead in ("image_dcvc_uf.py", "vision_qwen4.py", "entropy.py"):
        assert not (REPO / "omnicodec" / "neural" / dead).exists(), f"Dead legacy file {dead} must stay removed"

    import omnicodec.codecs.image_photo as ip_mod
    import omnicodec.codecs.video as vid_mod

    monkeypatch.setattr(ip_mod, "_load_v5_image_codec", lambda: (None, ""))
    with pytest.raises(RuntimeError, match="omni_image_v5_pulse"):
        ip_mod.encode_photo_image(Image.new("RGB", (64, 64), (10, 20, 30)))

    monkeypatch.setattr(vid_mod, "_get_video_dcvc_uf_model", lambda target_sha8=None: (None, ""))
    fake_mp4 = tmp_path / "dummy.mp4"
    fake_mp4.write_bytes(b"")
    with pytest.raises(RuntimeError, match="omni_video_dcvc_uf"):
        vid_mod.encode_video_file(fake_mp4)

    monkeypatch.delenv("OMNI_VIDEO_REFINER", raising=False)
    assert vid_mod._get_video_v5_refiner() is None, "Video refiner MUST be disabled by default to match benchmarked V5.4"


def test_omni_audio_v7_prior_and_48k_stereo_spec() -> None:
    from omnicodec.neural.audio_v7_codec import OUT_SR
    from omnicodec.neural.audio_v7_prior import BiHierAudioPriorV7, TOTAL_BOOKS, VOCAB_SIZE

    assert OUT_SR == 48000
    assert TOTAL_BOOKS == 18 and VOCAB_SIZE == 1024
    pred = BiHierAudioPriorV7(d_model=64, n_layers=1, n_heads=2).eval()
    t_len = 12
    codes = np.random.default_rng(7).integers(0, VOCAB_SIZE, size=(TOTAL_BOOKS, t_len), dtype=np.int64)
    nq_m = np.full(t_len, 4, dtype=np.int64)
    nq_s = np.full(t_len, 2, dtype=np.int64)
    blob = pred.compress_codes(codes, nq_m, nq_s, torch.device("cpu"))
    dec_codes, dec_m, dec_s = pred.decompress_codes(blob, torch.device("cpu"))
    mask = pred.build_active_mask(nq_m, nq_s)
    assert np.array_equal(dec_m, nq_m) and np.array_equal(dec_s, nq_s)
    assert np.array_equal(codes[mask], dec_codes[mask])
