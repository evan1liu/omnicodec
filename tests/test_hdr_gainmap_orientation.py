"""Regression tests ensuring Apple/ISO-21496-1 HDR Gain Maps rotate identically with EXIF orientation 1..8."""

from __future__ import annotations

import io
import struct
from pathlib import Path

import msgpack
import numpy as np
import pytest
from PIL import Image, ImageOps

from omnicodec.codecs.hdr_metadata import extract_image_hdr_gainmap, save_jpeg_with_hdr_gainmap


def _make_synthetic_hdr_jpeg(path: Path, orient: int, w: int = 320, h: int = 240) -> tuple[Image.Image, Image.Image]:
    """Create a landscape WxH primary JPEG + W/2 x H/2 HDR gain map with a bright marker at top-left, tagged EXIF=orient."""
    prim = np.full((h, w, 3), 60, dtype=np.uint8)
    prim[:60, :80] = (240, 220, 40)  # asymmetric bright top-left marker
    gm = np.full((h // 2, w // 2), 30, dtype=np.uint8)
    gm[:30, :40] = 245  # identical marker location in sensor coordinates

    p_im = Image.fromarray(prim, mode="RGB")
    ex = Image.Exif()
    ex[274] = orient
    p_buf = io.BytesIO()
    p_im.save(p_buf, format="JPEG", quality=92, exif=ex.tobytes())
    p_bytes = p_buf.getvalue()

    g_im = Image.fromarray(gm, mode="L")
    g_buf = io.BytesIO()
    g_im.save(g_buf, format="JPEG", quality=92)
    g_raw = g_buf.getvalue()
    xmp_hdr = b"http://ns.adobe.com/xap/1.0/\x00<HDRGainMap/>"
    g_bytes = g_raw[:2] + struct.pack(">BBH", 0xFF, 0xE1, len(xmp_hdr) + 2) + xmp_hdr + g_raw[2:]

    path.write_bytes(p_bytes + g_bytes)
    # Expected upright primary & gain map after EXIF transpose
    p_up = ImageOps.exif_transpose(Image.open(io.BytesIO(p_bytes)))
    g_up = ImageOps.exif_transpose(Image.open(io.BytesIO(g_raw)))
    if orient != 1:
        g_ex = Image.Exif()
        g_ex[274] = orient
        gb2 = io.BytesIO()
        g_im.save(gb2, format="JPEG", quality=95, exif=g_ex.tobytes())
        g_up = ImageOps.exif_transpose(Image.open(io.BytesIO(gb2.getvalue()))).convert("L")
    return p_up, g_up


@pytest.mark.parametrize("orient", [1, 2, 3, 4, 5, 6, 7, 8])
def test_hdr_gainmap_matches_exif_orientation_all_8_tags(tmp_path: Path, orient: int) -> None:
    src = tmp_path / f"iphone_orient_{orient}.jpg"
    p_up, g_up = _make_synthetic_hdr_jpeg(src, orient=orient)

    blob = extract_image_hdr_gainmap(src)
    assert blob is not None
    out = tmp_path / f"decoded_{orient}.jpg"
    assert save_jpeg_with_hdr_gainmap(p_up, blob, out) is True

    raw_out = out.read_bytes()
    sois = [i for i in range(len(raw_out) - 3) if raw_out[i : i + 3] == b"\xff\xd8\xff"]
    assert len(sois) >= 2
    prim_out = Image.open(io.BytesIO(raw_out[sois[0] : sois[1]]))
    gm_out = Image.open(io.BytesIO(raw_out[sois[-1] :])).convert("L")

    # 1. Primary & GainMap must share exact upright orientation (portrait vs landscape)
    assert (prim_out.width > prim_out.height) == (gm_out.width > gm_out.height)
    assert prim_out.getexif().get(274) == 1
    assert gm_out.size == g_up.size

    # 2. Bright marker centroid in saved gain map must match expected upright gain map within 2 px!
    a_exp = np.asarray(g_up, dtype=np.float32)
    a_got = np.asarray(gm_out, dtype=np.float32)
    exp_yx = np.argwhere(a_exp > 180).mean(axis=0)
    got_yx = np.argwhere(a_got > 180).mean(axis=0)
    assert float(np.linalg.norm(exp_yx - got_yx)) < 2.0


def test_legacy_unoriented_gainmap_blob_auto_heals_on_save(tmp_path: Path) -> None:
    src = tmp_path / "portrait_orient6.jpg"
    p_up, g_up = _make_synthetic_hdr_jpeg(src, orient=6)
    # Simulate a legacy v1 blob without gm_oriented=True (raw landscape gain map + orient=6 exif)
    blob_v2 = extract_image_hdr_gainmap(src)
    assert blob_v2 is not None
    rec = msgpack.unpackb(blob_v2, raw=False)
    # Undo rotation to emulate old buggy landscape gain map
    gm_bad = Image.open(io.BytesIO(rec["gm_jpeg"])).convert("L").transpose(Image.Transpose.ROTATE_90)
    buf = io.BytesIO()
    gm_bad.save(buf, format="JPEG", quality=80)
    rec["gm_jpeg"] = buf.getvalue()
    rec.pop("gm_oriented", None)
    legacy_blob = msgpack.packb(rec, use_bin_type=True)

    out = tmp_path / "healed.jpg"
    assert save_jpeg_with_hdr_gainmap(p_up, legacy_blob, out) is True
    raw_out = out.read_bytes()
    sois = [i for i in range(len(raw_out) - 3) if raw_out[i : i + 3] == b"\xff\xd8\xff"]
    gm_out = Image.open(io.BytesIO(raw_out[sois[-1] :])).convert("L")
    assert gm_out.size == g_up.size  # Portrait (120x160), NEVER sideways (160x120)!


def test_pulse_viewing_acuity_qp_scaling() -> None:
    from omnicodec.codecs.image_photo import _quality_to_pulse_qp

    # Low-MP (<0.6 MP) film scans get +2 QP viewing-acuity headroom at Maximum Compression (q=16)
    assert _quality_to_pulse_qp(16, 768, 512) == 4
    # Medium-MP (~1 MP) images get +1 QP
    assert _quality_to_pulse_qp(16, 1280, 854) == 3
    # High-MP (12 MP iPhone) stays at qp=2 for 18x-25x compression
    assert _quality_to_pulse_qp(16, 3024, 4032) == 2
    # Manual extreme floor q<=6 always exposes raw qp=0 regardless of resolution
    assert _quality_to_pulse_qp(5, 768, 512) == 0
    assert _quality_to_pulse_qp(10, 768, 512) == 1
    # Monotonic across quality knob at fixed resolution
    qps = [_quality_to_pulse_qp(q, 1280, 720) for q in (5, 10, 16, 32, 55, 70, 85, 95)]
    assert qps == sorted(qps)

