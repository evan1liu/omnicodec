"""Regression tests for container metadata, BD-Rate Pareto guard, and OmniImage-V5.5 versioning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from benchmarks.standard_rd_benchmarks import bd_rate_pchip, bd_rate_pchip_checked
from omnicodec.codecs.edge_guards import (
    load_image_with_edge_metadata,
    sniff_media_type,
)
from omnicodec.codecs.image_photo import _detect_e2e_tag, _find_image_v5_bundle, encode_photo_image
from omnicodec.engine import compress_file, decompress_file


def test_bd_rate_pchip_pareto_pruning_and_overlap_guard() -> None:
    """bd_rate_pchip prunes non-monotonic Pareto-dominated tails and rejects micro-sliver overlaps."""
    # Reference curve: 4 monotonic points spanning PQ 6.18..6.24 (span = 0.06)
    r_ref = [33.6, 40.6, 50.7, 62.4]
    q_ref = [6.181, 6.200, 6.232, 6.241]

    # Non-monotonic test curve with Pareto-dominated higher-rate tail (r72/r92 drop in quality)
    r_test = [6.1, 7.9, 8.9, 9.1, 9.2]
    q_test = [6.129, 6.197, 6.209, 6.205, 6.202]
    bdr_ok, ov_span, ov_frac = bd_rate_pchip_checked(r_ref, q_ref, r_test, q_test, min_overlap_frac=0.10)
    assert bdr_ok is not None and bdr_ok < -70.0
    assert abs(ov_span - (6.209 - 6.181)) < 1e-5
    assert ov_frac > 0.40

    # Micro-sliver overlap (<5% of ref span): rejected by checked helper, available if min_overlap_frac=0
    r_micro = [5.1, 6.9, 8.1, 8.7]
    q_micro = [6.073, 6.176, 6.182, 6.183]  # overlaps 6.181..6.183 = 0.002 (3.3% of 0.06 span)
    bdr_rej, m_span, m_frac = bd_rate_pchip_checked(r_ref, q_ref, r_micro, q_micro, min_overlap_frac=0.05)
    assert bdr_rej is None
    assert m_span > 0.0 and m_frac < 0.05
    assert bd_rate_pchip(r_ref, q_ref, r_micro, q_micro, min_overlap_frac=0.0) is not None


def test_image_v55_e2e_flag_tag_detection(tmp_path: Path) -> None:
    f55 = tmp_path / "f55.flag"
    f55.write_text("omni-image-v5.5-sweep-14of14\n", encoding="utf-8")
    assert _detect_e2e_tag(f55) == "v5.5"

    f54 = tmp_path / "f54.flag"
    f54.write_text("v54_e2e\n", encoding="utf-8")
    assert _detect_e2e_tag(f54) == "v5.4"

    f53 = tmp_path / "f53.flag"
    f53.write_text("legacy\n", encoding="utf-8")
    assert _detect_e2e_tag(f53) == "v5.3"
    assert _detect_e2e_tag(tmp_path / "missing.flag") == "v5.3"

    bdir = _find_image_v5_bundle()
    if bdir is not None and (bdir / "e2e_human.flag").exists() and _detect_e2e_tag(bdir / "e2e_human.flag") == "v5.5":
        im = Image.new("RGB", (128, 128), (40, 110, 190))
        cont, _ = encode_photo_image(im, quality=40)
        assert cont.header.model_id == "omni-image-v5.5-e2e-pulse-rans"


@pytest.mark.skipif(
    _find_image_v5_bundle() is None,
    reason="Requires local OmniImage-V5.5 bundle",
)
def test_rgba_alpha_preservation(tmp_path: Path) -> None:
    src = tmp_path / "sticker.png"
    rgba = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    arr = np.asarray(rgba).copy()
    arr[40:216, 40:216] = [52, 211, 153, 255]
    arr[90:166, 90:166] = [15, 23, 42, 180]
    Image.fromarray(arr, mode="RGBA").save(src)

    omni_p = tmp_path / "sticker.omni"
    dec_p = tmp_path / "sticker_out.png"
    res = compress_file(src, omni_p, quality=50)
    assert res.extra.get("has_alpha") is True
    decompress_file(omni_p, dec_p)
    out = Image.open(dec_p)
    assert out.mode == "RGBA"
    out_a = np.asarray(out)[:, :, 3]
    assert int(out_a[10, 10]) == 0
    assert int(out_a[50, 50]) == 255


def test_magic_byte_sniffing_and_exif_transpose(tmp_path: Path) -> None:
    im = Image.new("RGB", (128, 64), (30, 120, 200))
    spoof = tmp_path / "fake.png"
    im.save(spoof, format="WEBP", quality=85)
    assert sniff_media_type(spoof) == "image"

    rot_p = tmp_path / "rot.jpg"
    exif = Image.Exif()
    exif[274] = 6
    im.save(rot_p, format="JPEG", exif=exif.tobytes())
    loaded, _, _ = load_image_with_edge_metadata(rot_p)
    assert loaded.size == (64, 128)
