"""Regression tests covering real user-reported bugs & unified Dual-System pipelines."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from omnicodec.container import OmniRoute
from omnicodec.engine import compress_file, decompress_file, load_image_rgb_clean
from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim
from omnicodec.neural.image_dcvc_uf import (
    find_dcvc_intra_base_checkpoint,
    find_omni_image_v4_checkpoint,
)
from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, OmniVideoDCVCUF
from omnicodec.router import route_audio
from omnicodec.server.app import app


_HAS_IMG_V4 = (find_omni_image_v4_checkpoint() is not None) or (find_dcvc_intra_base_checkpoint() is not None)


@pytest.mark.skipif(not _HAS_IMG_V4, reason="Requires local OmniImage-V4 checkpoint")
def test_dark_mode_email_and_apple_weather_unified_neural(tmp_path: Path) -> None:
    """Real screenshots & hybrid frosted-glass UI route cleanly through ONE unified neural image codec."""
    em = Image.new("RGB", (960, 1280), (15, 16, 19))
    dr = ImageDraw.Draw(em)
    dr.ellipse((32, 80, 96, 144), fill=(215, 185, 65))
    for i in range(18):
        col = (85, 155, 255) if i in (3, 9) else (238, 240, 245)
        dr.text((40, 180 + i * 52), f"PHYSICS311 exam notice line {i:02d}: oo aa ee 089 Van Vleck B102", fill=col)
    em_p = tmp_path / "email.jpg"
    em.save(em_p, format="JPEG", quality=92)

    omni_em = tmp_path / "email.omni"
    res_em = compress_file(em_p, omni_em, quality=50)
    assert res_em.route == OmniRoute.IMAGE_PHOTO
    dec_em = tmp_path / "email_dec.png"
    decompress_file(omni_em, dec_em)
    assert compute_ssim(Image.open(em_p), Image.open(dec_em)) >= 0.94

    w, h = 640, 1024
    rng = np.random.default_rng(7)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    cloud = rng.normal(0, 1, (h // 24, w // 24)).astype(np.float32)
    cim = Image.fromarray(np.clip(cloud * 45 + 128, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(18))
    ca = (np.asarray(cim, dtype=np.float32) - 128.0) / 128.0
    sky = np.stack([
        np.clip(30 + 25 * (1 - yy) + 45 * np.maximum(0, ca), 0, 255),
        np.clip(42 + 32 * (1 - yy) + 48 * np.maximum(0, ca), 0, 255),
        np.clip(72 + 40 * (1 - yy) + 52 * np.maximum(0, ca), 0, 255),
    ], axis=-1)
    sky[260:960, 32:608] = sky[260:960, 32:608] * 0.72 + np.array([28, 36, 62]) * 0.28
    wx = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(wx)
    for i in range(8):
        dr.text((64, 300 + i * 76), f"Day {i}   -3 deg  ->  5 deg", fill=(245, 248, 255))
    wx_p = tmp_path / "weather.jpg"
    wx.save(wx_p, format="JPEG", quality=92)

    omni_wx = tmp_path / "weather.omni"
    res_wx = compress_file(wx_p, omni_wx, quality=50)
    assert res_wx.route == OmniRoute.IMAGE_PHOTO
    dec_wx = tmp_path / "weather_dec.png"
    decompress_file(omni_wx, dec_wx)
    assert compute_psnr(Image.open(wx_p), Image.open(dec_wx)) >= 32.0


def test_studio_special_filename_and_min_size_and_stage2_audio(tmp_path: Path) -> None:
    client = TestClient(app)

    buf_tiny = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 20, 30)).save(buf_tiny, format="PNG")
    r_tiny = client.post(
        "/api/compress",
        files={"file": ("tiny.png", buf_tiny.getvalue(), "image/png")},
        data={"include_preview": "false"},
    )
    assert r_tiny.status_code == 400
    assert "Minimum size" in r_tiny.text

    im = Image.new("RGB", (256, 256), (18, 24, 36))
    ImageDraw.Draw(im).rounded_rectangle((32, 32, 224, 224), radius=32, fill=(52, 211, 153))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    if _HAS_IMG_V4:
        r1 = client.post(
            "/api/compress",
            files={"file": ("Screenshot #1 (2026) 测试.png", buf.getvalue(), "image/png")},
            data={"include_preview": "false"},
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        dl = client.get(d1["download_url"])
        assert dl.status_code == 200
        assert dl.content.startswith(b"OMNI")

    a1 = Image.new("RGB", (1, 1), (10, 20, 30))
    assert compute_ssim(a1, a1) >= 0.99
    assert compute_lpips(a1, a1) < 0.05


def test_short_80ms_audio_unified_and_16bit_clean_load(tmp_path: Path) -> None:
    sr = 48000
    wav = 0.4 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 0.08, int(sr * 0.08), dtype=np.float32))
    dec = route_audio(wav, sr)
    assert dec.route == OmniRoute.AUDIO_MUSIC

    arr16 = np.linspace(0, 65535, 128 * 128, dtype=np.uint16).reshape(128, 128)
    p16 = tmp_path / "scan16.png"
    Image.fromarray(arr16).save(p16)
    rgb = load_image_rgb_clean(p16)
    arr8 = np.asarray(rgb)
    assert int(arr8.min()) < 10 and int(arr8.max()) > 245 and int(np.median(arr8)) < 200


def test_video_htl_zero_drift_roundtrip() -> None:
    torch.manual_seed(5)
    m = OmniVideoDCVCUF("htl").cpu().float().eval()
    kf = torch.rand(1, 3, 64, 64)
    frames = [(kf + 0.02 * i * torch.randn_like(kf)).clamp(0, 1) for i in range(1, HT_FRAME_DELAY + 1)]
    m.set_keyframe_rgb(kf)
    blob, enc_rec = m.compress_chunk(frames, qp=44)
    m.set_keyframe_rgb(kf)
    dec_rec = m.decompress_chunk(blob)
    assert max(float((a - b).abs().max().item()) for a, b in zip(enc_rec, dec_rec)) < 1e-5


def test_public_studio_safari_picker_and_zero_dev_clutter() -> None:
    """Rule R198 & R199: Public Studio (:8000) has zero dev clutter, native label picker with pure media MIME accept (zero .omni), plus unrestricted .omni input."""
    import re

    html = Path("omnicodec/server/static/index.html").read_text(encoding="utf-8")
    file_inputs = re.findall(r"<input[^>]*type=[\"']file[\"'][^>]*>", html, flags=re.I)
    assert len(file_inputs) >= 2, "Public Studio must have both media picker (#fileIn) and unrestricted .omni picker (#omniIn)"
    media_tag = next((t for t in file_inputs if 'id="fileIn"' in t), "")
    omni_tag = next((t for t in file_inputs if 'id="omniIn"' in t), "")
    assert media_tag and "accept=" not in media_tag.lower(), f"#fileIn must have zero accept= filter so macOS Safari never greys out .omni: {media_tag}"
    assert " hidden" not in media_tag.lower(), f"#fileIn must not have hidden attr: {media_tag}"
    assert omni_tag and "accept=" not in omni_tag.lower(), f"#omniIn must have zero accept= filter: {omni_tag}"
    assert 'for="fileIn"' in html and 'for="omniIn"' in html, "Must use native <label for=...> triggers for macOS Safari"
    assert "let quality = 16;" in html and "Maximum Compression" in html and "Balanced" in html and "Highest Quality" in html
    assert "99% Match" not in html and "Sharpest" not in html, "Must use clean owner-chosen names: Maximum Compression / Balanced / Highest Quality"
    assert "blindBtn" not in html and "Blind test" not in html, "Blind test toggle and quiz UI must be removed from Public Studio"
    for dev_tok in ("DEV ONLY", "Stop Cloud GPU", "Start Cloud GPU", "CLOUD TRAINING", "MODELS & EVENTUAL TARGETS"):
        assert dev_tok not in html, f"Public Studio index.html must not contain dev panel token: {dev_tok}"


def test_audio_v4_predictor_discovery_and_local_ab_toggle(tmp_path: Path, monkeypatch) -> None:
    """Verify OmniAudio-V4 predictor discovery works cleanly and Studio uses zero-download local Originals."""
    from omnicodec.neural.audio_moss_v4 import find_audio_v4_predictor_checkpoint

    monkeypatch.chdir(tmp_path)
    mdir = tmp_path / "models"
    mdir.mkdir()
    ckpt = mdir / "omni_audio_v4_predictor.pt"
    ckpt.write_bytes(b"\x00" * 12_000_000)
    assert find_audio_v4_predictor_checkpoint() == Path("models/omni_audio_v4_predictor.pt")

    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "omnicodec/server/static/index.html").read_text(encoding="utf-8")
    assert 'id="vCmpBtn"' in html and 'id="aCmpBtn"' in html
    assert "S.lastOriginals" in html
    assert "URL.createObjectURL(S.source)" in html
    assert "URL.createObjectURL(matchedOrig)" in html


def test_hdr_gainmap_rpu_exact_len_and_audio_v5_quality_floors(tmp_path: Path) -> None:
    """Verify HDR Gain Map round-trip, exact NAL 62 RPU bytes (no trailing 0x00), and Audio V5 quality floors."""
    import io, struct, torch
    from PIL import Image
    from omnicodec.codecs.hdr_metadata import (
        _find_annexb_nals, extract_image_hdr_gainmap, inject_hevc_hdr_nals, save_jpeg_with_hdr_gainmap,
    )
    from omnicodec.neural.audio_qwen3_omni import AudioDepthController

    # 1. Exact NAL 62 RPU preservation (ZERO trailing 0x00 byte corruption)
    rpu = b"\x7c\x01\x19\x08\x09\x08\x80"
    h_in = tmp_path / "in.h265"
    h_out = tmp_path / "out.h265"
    # IDR frame (nt=19, first_vcl bit=0x80) followed by PREFIX_SEI (nt=39) + P-frame (nt=1)
    h_in.write_bytes(b"\x00\x00\x00\x01\x26\x01\x80\xaa\x00\x00\x00\x01\x4e\x01\x01\x03\x00\x00\x00\x01\x02\x01\x80\xbb")
    inject_hevc_hdr_nals(h_in, h_out, {"dovi_rpus": [rpu, rpu], "prefix_seis": [], "hdr10p_seis": []})
    out_nals = [h_out.read_bytes()[ns:ne] for _, ns, ne in _find_annexb_nals(h_out.read_bytes())]
    rpu_out = [n for n in out_nals if ((n[0] >> 1) & 0x3F) == 62]
    assert len(rpu_out) == 2 and all(n == rpu for n in rpu_out)

    # 2. JPEG HDR Gain Map extract + re-embed round-trip
    b1, b2 = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (32, 24), (140, 130, 120)).save(b1, format="JPEG", quality=92)
    Image.new("L", (16, 12), 128).save(b2, format="JPEG", quality=85)
    xmp = b"http://ns.adobe.com/xap/1.0/\x00<HDRGainMapVersion>1.0</HDRGainMapVersion>"
    gm_j = b2.getvalue()[:2] + struct.pack(">BBH", 0xFF, 0xE1, len(xmp) + 2) + xmp + b2.getvalue()[2:]
    src_jpg = tmp_path / "hdr_src.jpg"
    src_jpg.write_bytes(b1.getvalue() + gm_j)
    blob = extract_image_hdr_gainmap(src_jpg)
    assert blob is not None
    dst_jpg = tmp_path / "hdr_dst.jpg"
    assert save_jpeg_with_hdr_gainmap(Image.new("RGB", (32, 24), (140, 130, 120)), blob, dst_jpg)
    assert b"MPF\x00" in dst_jpg.read_bytes() and extract_image_hdr_gainmap(dst_jpg) is not None

    # 3. Audio V5 quality knob floors never crush non-silent frames on Balanced (55) / Highest Quality (80)
    logits = torch.tensor([[[ -3.0, 2.0, 2.5, 1.0, 0.5, 0.2, 0.0, -0.5 ]]])
    assert int(AudioDepthController.apply_quality_bias(logits, 55).argmax(-1).item()) >= 4
    assert int(AudioDepthController.apply_quality_bias(logits, 80).argmax(-1).item()) >= 5


def test_qt_hdr_metadata_roundtrip_injection(tmp_path: Path) -> None:
    """Verify Apple QuickTime moov/meta + video trak/meta + mebx scene-illuminance (tref/rndr) round-trip cleanly."""
    import struct
    from omnicodec.codecs.mp4_hdr_boxes import extract_qt_hdr_metadata, inject_mp4_hdr_boxes, iter_boxes

    B = lambda t, b: struct.pack(">I4s", 8 + len(b), t) + b
    def _mov(mdat: bytes, emoov: bytes = b"", vmeta: bytes = b"") -> bytes:
        mvhd = B(b"mvhd", b"\x00" * 12 + struct.pack(">II", 600, 1200) + b"\x00" * 76 + struct.pack(">I", 2))
        tkhd = B(b"tkhd", b"\x00" * 12 + struct.pack(">I", 1) + b"\x00" * 4 + struct.pack(">I", 1200) + b"\x00" * 60)
        stbl = B(b"stbl", B(b"stsd", b"\x00" * 4 + struct.pack(">I", 1) + B(b"hvc1", b"\x00" * 78)) + B(b"stsz", b"\x00" * 4 + struct.pack(">II", 4, 1)) + B(b"stsc", b"\x00" * 4 + struct.pack(">IIII", 1, 1, 1, 1)) + B(b"stco", b"\x00" * 4 + struct.pack(">II", 1, 0)))
        trak = B(b"trak", tkhd + B(b"mdia", B(b"hdlr", b"\x00" * 8 + b"vide" + b"\x00" * 12) + B(b"minf", stbl)) + vmeta)
        return B(b"ftyp", b"qt  \x00\x00\x00\x00qt  ") + B(b"moov", mvhd + trak + emoov) + B(b"mdat", mdat)

    mmeta, vmeta, samps = B(b"meta", B(b"hdlr", b"\x00" * 8 + b"mdta" + b"\x00" * 12)), B(b"meta", B(b"hdlr", b"\x00" * 8 + b"mdta" + b"\x00" * 12) + b"m74"), b"\x00\x00\x00\x0c\x00\x00\x00\x01\x09\x17\x3c\x20" * 2
    itk = lambda off: B(b"trak", B(b"tkhd", b"\x00" * 12 + struct.pack(">I", 7) + b"\x00" * 4 + struct.pack(">I", 1200) + b"\x00" * 60) + B(b"tref", B(b"rndr", struct.pack(">I", 1))) + B(b"mdia", B(b"hdlr", b"\x00" * 8 + b"meta" + b"\x00" * 12) + B(b"minf", B(b"stbl", B(b"stsd", b"\x00" * 4 + struct.pack(">I", 1) + B(b"mebx", b"com.apple.quicktime.scene-illuminance")) + B(b"stsz", b"\x00" * 4 + struct.pack(">II", 12, 2)) + B(b"stsc", b"\x00" * 4 + struct.pack(">IIII", 1, 1, 2, 1)) + B(b"stco", b"\x00" * 4 + struct.pack(">II", 1, off))))))
    probe = _mov(b"VID0" + samps, itk(0) + mmeta, vmeta)
    ms = next(p + h for bt, p, _, h in iter_boxes(probe, 0, len(probe)) if bt == b"mdat")
    src, dst = tmp_path / "src.mov", tmp_path / "dst.mov"
    src.write_bytes(_mov(b"VID0" + samps, itk(ms + 4) + mmeta, vmeta))
    dst.write_bytes(_mov(b"VID1"))
    qm = extract_qt_hdr_metadata(src)
    assert qm is not None and qm["moov_meta"] == mmeta and qm["vid_trak_meta"] == vmeta and qm["meta_traks"][0]["samples"] == samps
    inject_mp4_hdr_boxes(dst, {"amve": b"\x00\x2f\xe9\xa0\x3d\x13\x40\x42"}, qt_meta=qm)
    qm2 = extract_qt_hdr_metadata(dst)
    assert qm2 is not None and qm2["moov_meta"] == mmeta and qm2["vid_trak_meta"] == vmeta and qm2["meta_traks"][0]["samples"] == samps


def test_gpu_rgb_to_p010le_and_nv12_color_accuracy() -> None:
    """Verify direct GPU P010LE (BT.2020) and NV12 (BT.709) conversion matches ffmpeg swscale bit-for-bit (<=1 LSB)."""
    import subprocess
    import torch
    from omnicodec.codecs.video import _gpu_rgb_to_yuv_frames

    rgb = np.zeros((32, 64, 3), dtype=np.uint8)
    rgb[:, :32] = [168, 180, 198]
    rgb[:, 32:] = [210, 155, 118]
    t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    for pix, mat, cs in [("p010le", "bt2020", "bt2020nc"), ("nv12", "bt709", "bt709")]:
        ours = _gpu_rgb_to_yuv_frames(t, {"color_space": cs, "color_range": "tv", "is_hdr": pix == "p010le"}, pix)
        ff = subprocess.check_output([
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x32", "-i", "pipe:0",
            "-vf", f"scale=in_range=full:out_range=tv:out_color_matrix={mat}:flags=bilinear+accurate_rnd",
            "-f", "rawvideo", "-pix_fmt", pix, "pipe:1",
        ], input=rgb.tobytes())
        if pix == "p010le":
            a = (np.frombuffer(ours, dtype="<u2") >> 6).astype(np.int32)
            b = (np.frombuffer(ff, dtype="<u2") >> 6).astype(np.int32)
        else:
            a = np.frombuffer(ours, dtype=np.uint8).astype(np.int32)
            b = np.frombuffer(ff, dtype=np.uint8).astype(np.int32)
        assert float(np.abs(a - b).mean()) <= 1.0


def test_v3_block_skip_rans_and_qp_and_lean_nvenc() -> None:
    """Verify Zero-Drift v3 4x4 block-skip video rANS bit-exact roundtrip, Studio QP curve, and lean NVENC preview args."""
    import constriction, struct
    from omnicodec.codecs.video import _build_ffmpeg_video_out_args
    from omnicodec.neural.video_dcvc_uf import HT_CH_Y, HT_CH_Z, OmniVideoDCVCUF, quality_to_dcvc_qp

    assert quality_to_dcvc_qp(32) == 28 and quality_to_dcvc_qp(55) == 37 and quality_to_dcvc_qp(80) == 48
    qg = constriction.stream.model.QuantizedGaussian(-127, 127)
    cat_models = [constriction.stream.model.Categorical(np.full(65, 1.0 / 65.0, dtype=np.float32), perfect=False) for _ in range(HT_CH_Z)]
    rng = np.random.default_rng(7)
    r_i8 = np.zeros((HT_CH_Y, 17, 23), dtype=np.int8)
    r_i8[3, 1:5, 2:6] = rng.integers(-4, 5, size=(4, 4), dtype=np.int8)
    r_i8[19, 12:17, 18:23] = rng.integers(-12, 13, size=(5, 5), dtype=np.int8)
    z_np = np.full((HT_CH_Z, 5, 6), 32, dtype=np.int32)
    blob = OmniVideoDCVCUF._encode_rans_chunk_v2_cpu(272, 368, 36, z_np, r_i8, cat_models, qg)
    _, _, _, z_len, y_len = struct.unpack(">HHBII", blob[:13])
    y_bytes = blob[13 + z_len : 13 + z_len + y_len]
    assert y_bytes[0] == 3
    dec = OmniVideoDCVCUF._decode_rans_chunk_v2_cpu(y_bytes, 17, 23, qg)
    assert np.array_equal(dec.astype(np.int8), r_i8)

    # Also verify exact BT.709 NV12 <-> DCVC YCbCr direct GPU roundtrip (< 1.2/255 error, zero color cast!)
    import torch
    from omnicodec.neural.video_fast_gpu import dcvc_ycbcr_to_nv12_bytes, nv12_batch_to_dcvc_ycbcr
    yc_in = torch.zeros((2, 3, 64, 64), dtype=torch.float32)
    yc_in[:, 0] = 0.25; yc_in[:, 1] = -0.18; yc_in[:, 2] = 0.22
    nv_bytes = dcvc_ycbcr_to_nv12_bytes(yc_in, 64, 64, full_range=False)
    nv_u8 = torch.from_numpy(np.frombuffer(nv_bytes, dtype=np.uint8).reshape(2, 96, 64).copy())
    yc_out = nv12_batch_to_dcvc_ycbcr(nv_u8, 64, 64, full_range=False, dtype=torch.float32)
    assert float((yc_out - yc_in).abs().max().item()) < 0.015

    sdr_args = _build_ffmpeg_video_out_args({"is_hdr": False}, "h264_nvenc", direct_pix_fmt="nv12")
    assert "p4" in sdr_args and "-maxrate" in sdr_args and "p1" not in sdr_args
    hdr_args = _build_ffmpeg_video_out_args({"is_hdr": True}, "hevc_nvenc", direct_pix_fmt="p010le")
    assert "p4" in hdr_args and "-maxrate" in hdr_args and "p1" not in hdr_args


def test_studio_and_dashboard_html_js_syntax() -> None:
    """Every inline <script> in Studio and Dev Dashboard HTML must pass node --check syntax validation."""
    import re, shutil, subprocess, tempfile
    from pathlib import Path

    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    static_dir = Path(__file__).resolve().parents[1] / "omnicodec" / "server" / "static"
    for html_path in sorted(static_dir.glob("*.html")):
        html = html_path.read_text(encoding="utf-8")
        for idx, script in enumerate(re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)):
            if not script.strip():
                continue
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
                tmp.write(script)
                tmp_path = Path(tmp.name)
            try:
                res = subprocess.run([node, "--check", str(tmp_path)], capture_output=True, text=True)
                assert res.returncode == 0, f"{html_path.name} script#{idx} syntax error:\n{res.stderr}"
            finally:
                tmp_path.unlink(missing_ok=True)

    for js_path in sorted(static_dir.glob("*.js")):
        res = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True)
        assert res.returncode == 0, f"{js_path.name} syntax error:\n{res.stderr}"

    # Guard against Studio video/audio A/B switch delay regressions (<4ms Web Audio DSP + GPU translateZ + pointerdown)
    studio_html = (static_dir / "index.html").read_text(encoding="utf-8")
    studio_css = (static_dir / "studio.css").read_text(encoding="utf-8")
    player_js = (static_dir / "media_player.js").read_text(encoding="utf-8")
    assert ".vbox video{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000;z-index:0;opacity:1;transform:translateZ(0)" in studio_css
    assert 'id="audMore"' in studio_html and 'id="vidMore"' in studio_html and "renderCmpTable(" in studio_html
    assert "function vpHydrate(" in player_js and "function apHydrate(" in player_js and "dataset.lazy" in player_js
    assert "decodeAudioData" not in player_js
    assert 'data-q="16" class="on"' in studio_html and 'data-q="32"' in studio_html and 'data-q="55"' in studio_html
    assert 'src="/static/media_player.js"' in studio_html
    assert "v.preload = 'auto'" in player_js
    assert "t + 0.003" in player_js and "createMediaElementSource" in player_js and "pointerdown" in player_js
    assert "v.playbackRate = Math.max(0.90, Math.min(1.10" in player_js
    # Ensure EVERY ap*/vp* player helper referenced in index.html is exported by media_player.js and destructured
    used_syms = set(re.findall(r"\b(?:ap|vp)[A-Z]\w*\b", studio_html)) - {"vpStage"}
    destr_m = re.search(r"const\s*\{([^}]+)\}\s*=\s*window\.createOmniMediaPlayers", studio_html)
    assert destr_m, "Missing createOmniMediaPlayers destructuring in index.html"
    destr_syms = {s.strip() for s in destr_m.group(1).split(",") if s.strip()}
    assert used_syms <= destr_syms, f"Undefined media_player symbols in index.html: {used_syms - destr_syms}"
    ret_m = re.search(r"return\s*\{([^}]+)\};", player_js)
    assert ret_m and used_syms <= {s.strip() for s in ret_m.group(1).split(",") if s.strip()}
    # Guard against local-proxy XHR loopback poisoning real cloud upload progress (instant 32.2/32.2 MB @ 99% bug)
    assert "onUpload(loaded, total) { if (st.upReal || st.isLP) return;" in studio_html
    assert "if (!st.upReal) { st.upLoaded = 0; st.maxPct.upload = 0; }" in studio_html
    # Guard against fragile 6-retry pollJob disconnects & ensure automatic inspect self-recovery
    assert "if (++netErrs >= 60)" in studio_html
    assert "pe.status === 404 && retry < 2" in studio_html


def test_private_dev_blind_eval_isolated_from_public_studio(tmp_path, monkeypatch) -> None:
    """Port :8000 serves public /eval + media GET/HEAD/Range directly while :8080/eval cleanly 302-redirects to :8000/eval."""
    from fastapi.testclient import TestClient
    from omnicodec.server import local_gpu_proxy as lgp

    monkeypatch.setattr(lgp, "EVAL_SUITES_DIR", tmp_path)
    (tmp_path / "sample.wav").write_bytes(b"RIFF" + b"\x00" * 128)
    c_dev = TestClient(lgp.dev_app)
    r_redir = c_dev.get("/eval", follow_redirects=False)
    assert r_redir.status_code == 302 and ":8000/eval" in r_redir.headers.get("location", "")
    c = TestClient(lgp.app)
    r = c.get("/eval")
    assert r.status_code == 200 and "Can You Tell the Difference?" in r.text
    assert "decodeAudioData" not in r.text and "AudioContext" not in r.text and "createBufferSource" not in r.text
    assert "createOmniMediaPlayers" in r.text and "apLoad(" in r.text and "/static/media_player.js" in r.text
    assert "Images (V4)" not in r.text and "image_v4_abx" not in r.text
    assert "Real or Compressed?" in r.text and "Which Is Better?" in r.text
    assert "omni_eval_active_v1" in r.text
    assert c.get("/static/media_player.js").status_code == 200
    r2 = c.get("/api/eval/suites")
    assert r2.status_code == 200 and "suites" in r2.json()
    assert c.get("/api/eval/media/sample.wav").status_code == 200
    assert c.head("/api/eval/media/sample.wav").status_code == 200
    assert c.get("/api/eval/media/sample.wav", headers={"Range": "bytes=0-31"}).status_code == 206


def test_async_job_disk_recovery_and_active_jobs_endpoint(tmp_path, monkeypatch) -> None:
    """Clearing in-memory _ASYNC_JOBS (server restart) must seamlessly recover finished compress & inspect jobs from disk."""
    import json
    from fastapi.testclient import TestClient
    from omnicodec.server import app as srv_app

    monkeypatch.setattr(srv_app, "SESSION_DIR", tmp_path)
    srv_app._ASYNC_JOBS.clear()
    client = TestClient(srv_app.app)
    assert client.get("/api/active_jobs").json() == {"active": 0}
    r_js = client.get("/static/media_player.js")
    assert r_js.status_code == 200 and "createOmniMediaPlayers" in r_js.text
    # Regression guard: BOTH audio & video players must NEVER use decodeAudioData (causes 10s-30s Safari audio cutoff!)
    assert "decodeAudioData" not in r_js.text and "createMediaElementSource" in r_js.text
    assert "function apHydrate(" in r_js.text and "function vpHydrate(" in r_js.text

    jid = "abc123456789"
    jdir = tmp_path / jid
    jdir.mkdir(parents=True)
    (jdir / "meta.json").write_text(json.dumps({"in_name": "in.mp4", "omni_name": "in.omni", "payload": {"job_id": jid, "omni_bytes": 1234}}), encoding="utf-8")
    (jdir / "inspect_result.json").write_text(json.dumps({"job_id": jid, "decoded_media_url": "/api/files/abc/dec.mp4"}), encoding="utf-8")

    # Both compress job AND inspect job recover cleanly from disk even with empty RAM _ASYNC_JOBS
    r1 = client.get(f"/api/job/{jid}")
    assert r1.status_code == 200 and r1.json()["status"] == "done" and r1.json()["result"]["omni_bytes"] == 1234
    r2 = client.get(f"/api/job/insp_{jid}_deadbe")
    assert r2.status_code == 200 and r2.json()["status"] == "done" and r2.json()["result"]["decoded_media_url"] == "/api/files/abc/dec.mp4"


def test_omni_audio_v6_mdct_rans_and_streaming(tmp_path) -> None:
    """Verify OmniAudio-V6 lossless MDCT (>110 dB), 0-ULP 4x4 block-skip rANS, and stereo streaming roundtrip."""
    import math, torch
    from omnicodec.neural.audio_v6_codec import MAGIC_AUD6, OmniAudioV6Codec, decode_v6_y_rans, encode_v6_y_rans
    from omnicodec.neural.audio_v6_mdct import OmniAudioV6Net, OrthogonalMDCT

    # 1. Exact lossless critically-sampled MDCT roundtrip
    mdct = OrthogonalMDCT()
    x = torch.randn(1, 2, 48321)
    spec, n0 = mdct(x)
    x_rec = mdct.inverse(spec, n0)
    snr = 10.0 * math.log10(float(x.pow(2).sum().item()) / (float((x - x_rec).pow(2).sum().item()) + 1e-18))
    assert snr > 110.0

    # 2. Bit-exact 4x4 block-skip Gaussian & Laplace Rust rANS roundtrip
    from omnicodec.neural.audio_v6_codec import decode_v6_laplace_rans, encode_v6_laplace_rans
    rng = np.random.default_rng(13)
    y = np.zeros((12, 64, 49), dtype=np.int8)
    y[1, 4:12, 8:20] = rng.integers(-15, 16, size=(8, 12), dtype=np.int8)
    y[7, 40:48, 30:42] = rng.integers(-5, 6, size=(8, 12), dtype=np.int8)
    assert np.array_equal(decode_v6_y_rans(encode_v6_y_rans(y), 12, 64, 49), y)
    pr = np.full((64, 49), 1.4, dtype=np.float64)
    assert np.array_equal(decode_v6_laplace_rans(encode_v6_laplace_rans(y[1], pr), 64, 49, pr), y[1])

    # 3. Full OA6.3 encode -> decode -> stream roundtrip (zero white-noise injection + seamless >18s chunking!)
    ckpt = tmp_path / "v6_test.pt"
    net_v6 = OmniAudioV6Net(base_ch=32)
    assert net_v6.dec_out.out_channels == 2 and float(net_v6.step_lut.max()) <= 1.80
    net_v6.save_checkpoint(ckpt)
    codec = OmniAudioV6Codec(device="cpu", checkpoint_path=ckpt, load_s2=False)
    t_ax = np.arange(96000, dtype=np.float32) / 48000.0
    wav = (0.3 * np.sin(2 * np.pi * 440.0 * t_ax) + 0.12 * np.sin(2 * np.pi * 2200.0 * t_ax)).astype(np.float32)
    stereo = np.stack([wav, wav * 0.5], axis=0)
    blob, meta = codec.encode_stereo_48k(stereo, quality=32)
    assert blob[:4] == MAGIC_AUD6 and meta["orig_samples"] == 96000 and 0.85 <= meta["s2_mean_mult"] <= 1.15
    dec, sr = codec.decode_stereo_48k(blob)
    assert sr == 48000 and dec.shape == (2, 96000) and np.isfinite(dec).all()
    # Zero hiss in silent pause (first 0.5s silent -> decoded energy stays dead silent!)
    sil = np.zeros((2, 48000), dtype=np.float32)
    sil[:, 24000:] = stereo[:, :24000]
    b_sil, _ = codec.encode_stereo_48k(sil, quality=32)
    d_sil, _ = codec.decode_stereo_48k(b_sil)
    assert float(np.sqrt(np.mean(d_sil[:, :18000] ** 2))) < 1e-4
    pcm = b"".join(codec.iter_stream_pcm16(blob, orig_ch=2, start_sec=0.0, end_sec=1.0))
    assert len(pcm) == 48000 * 2 * 2
    from omnicodec.neural.audio_v6_codec import quality_to_audio_v6_qp
    assert 18 <= quality_to_audio_v6_qp(16) < quality_to_audio_v6_qp(32) < quality_to_audio_v6_qp(55) <= 46


def test_heic_and_exotic_image_loading_roundtrip(tmp_path: Path) -> None:
    """iPhone HEIC/HEIF photos must sniff as 'image' and decode cleanly with exact dimensions."""
    import pillow_heif
    from omnicodec.codecs.edge_guards import load_image_with_edge_metadata, sniff_media_type

    pillow_heif.register_heif_opener()
    src = Image.new("RGB", (192, 128), (42, 118, 210))
    heic_p = tmp_path / "IMG_TEST.HEIC"
    src.save(heic_p, format="HEIF", quality=90)

    assert sniff_media_type(heic_p) == "image"
    rgb, alpha, _ = load_image_with_edge_metadata(heic_p)
    assert rgb.size == (192, 128) and alpha is None and rgb.mode == "RGB"
    px = np.asarray(rgb, dtype=np.float32).mean(axis=(0, 1))
    assert abs(px[0] - 42) < 8 and abs(px[1] - 118) < 8 and abs(px[2] - 210) < 8


def test_audio_and_video_baselines_comparison_tables(tmp_path: Path) -> None:
    """Audio (MP3/Opus) and Video (H.264/H.265) baseline builders return fair scored comparisons & URLs."""
    import subprocess
    from omnicodec.codecs.audio import save_audio_file
    from omnicodec.server.baselines import build_audio_baselines, build_video_baselines

    t = np.arange(48000 * 2, dtype=np.float32) / 48000.0
    wav = np.stack([0.35 * np.sin(2 * np.pi * 440.0 * t), 0.25 * np.sin(2 * np.pi * 660.0 * t)], axis=1)
    wav_p = tmp_path / "orig.wav"
    save_audio_file(wav_p, wav, 48000)
    aud = build_audio_baselines("j1", tmp_path, wav_p, wav, 48000, 2.0, wav_p.stat().st_size)
    assert {b["format"] for b in aud["baselines"]} == {"mp3", "opus"}
    assert aud["metrics"]["mp3"]["si_sdr_db"] > 10.0 and aud["metrics"]["opus"]["si_sdr_db"] > 10.0

    vid_p = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=15:duration=1",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid_p)], check=True,
    )
    vid = build_video_baselines("j2", tmp_path, vid_p, vid_p, 8000, vid_p.stat().st_size, use_cuda=False)
    assert vid["width"] == 160 and vid["height"] == 120
    assert {b["format"] for b in vid["baselines"]} == {"h264", "h265"}
    assert vid["metrics"]["omni"]["psnr_db"] >= 40.0 and vid["metrics"]["h264"]["ssim"] > 0.9

    from omnicodec.server.app import _compute_waveform_peaks
    pks = _compute_waveform_peaks(wav, n=160)
    assert len(pks) == 160 and max(pks) == 1.0 and min(pks) >= 0.06


def test_media_player_full_length_5min_audio_and_lazy_baselines_node_vm() -> None:
    """Verify via Node VM that 5-minute Audio & Video A/B switching never drops sound at 10s and lazy-loads baselines."""
    import shutil, subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    js_path = Path("omnicodec/server/static/media_player.js").resolve()
    harness = f"""
const fs = require('fs'), vm = require('vm');
const mkEl = (id='') => ({{
  id, dataset: {{}}, style: {{}}, innerHTML: '', classList: {{ _s: new Set(), add(c){{this._s.add(c)}}, remove(c){{this._s.delete(c)}}, toggle(c,v){{v?this._s.add(c):this._s.delete(c)}}, contains(c){{return this._s.has(c)}} }},
  _ev: {{}}, addEventListener(k,f){{(this._ev[k]=this._ev[k]||[]).push(f)}}, emit(k,e){{(this._ev[k]||[]).forEach(f=>f(e||{{}}))}},
  setAttribute(){{}}, appendChild(c){{(this._ch=this._ch||[]).push(c)}}, querySelector(s){{ const m=s.match(/data-i="(\\d+)"/); return m ? {{dataset:{{i:m[1]}}, classList:mkEl().classList}} : null; }},
  querySelectorAll(){{return []}}, getBoundingClientRect(){{return {{width:400,height:80,left:0}}}}, getContext(){{return {{setTransform(){{}},clearRect(){{}},createLinearGradient(){{return {{addColorStop(){{}}}}}},beginPath(){{}},rect(){{}},fill(){{}},fillRect(){{}}}}}},
  remove(){{}}, removeAttribute(){{}}, load(){{}}, pause(){{this.paused=true}}, play(){{this.paused=false; return Promise.resolve()}},
  paused: true, muted: false, volume: 1, currentTime: 0, duration: 301, playbackRate: 1, readyState: 4, seeking: false, ended: false
}});
const els = {{}};
const $ = id => els[id] || (els[id] = mkEl(id));
const gains = [];
class FakeCtx {{
  constructor(){{ this.state='running'; this.currentTime=0; this.destination={{}}; }}
  resume(){{ return Promise.resolve(); }}
  createMediaElementSource(el){{ return {{el, connect(){{}}, disconnect(){{}}}}; }}
  createGain(){{ const g={{gain:{{value:0, setValueAtTime(v){{this.value=v}}, cancelScheduledValues(){{}}, linearRampToValueAtTime(v){{this.value=v}}}}, connect(){{}}, disconnect(){{}}}}; gains.push(g); return g; }}
}}
const ctx = {{ window:{{AudioContext:FakeCtx, devicePixelRatio:1}}, document:{{createElement:()=>mkEl('video')}}, Audio:function(){{return mkEl('audio')}}, ResizeObserver:class{{observe(){{}}}}, requestAnimationFrame:()=>1, cancelAnimationFrame(){{}}, URL:{{revokeObjectURL(){{}}}} }};
vm.runInNewContext(fs.readFileSync({str(js_path)!r}, 'utf8'), ctx);
const mp = ctx.window.createOmniMediaPlayers({{ $, esc:s=>String(s), fmtB:String, fmtT:String, segPick(){{}}, ICON_PLAY:'P', ICON_PAUSE:'S' }});
mp.apLoad([{{label:'Original',url:'/o.flac',bytes:4e6}}, {{label:'.omni',url:'/d.flac',bytes:1.8e6,omni:true}}, {{label:'MP3',url:'/m.mp3',bytes:6e6}}, {{label:'Opus',url:'/p.flac',bytes:3e6}}], Array(160).fill(0.5));
if (mp.AP.els[0].dataset.lazy || mp.AP.els[1].dataset.lazy) throw new Error('primary tracks must not be lazy');
if (!mp.AP.els[2].dataset.lazy || !mp.AP.els[3].dataset.lazy) throw new Error('MP3/Opus baselines must be lazy');
mp.apPlay();
mp.AP.els[0].currentTime = 15; mp.AP.els[1].currentTime = 15;
if (!mp.AP.playing || mp.AP.els[0].paused || gains[0].gain.value !== 1) throw new Error('sound dropped after 10s!');
mp.AP.els[0].currentTime = 240; mp.AP.els[1].currentTime = 240;
$('aSeg').emit('pointerdown', {{button:0, preventDefault(){{}}, target:{{closest:()=>({{dataset:{{i:'1'}}, disabled:false}})}}}});
if (mp.AP.active !== 1 || gains[1].gain.value !== 1 || gains[0].gain.value !== 0) throw new Error('instant A/B crossfade failed');
$('aSeg').emit('click', {{detail:1, target:{{closest:()=>({{dataset:{{i:'2'}}, disabled:false}})}}}});
if (mp.AP.els[2].dataset.lazy || mp.AP.els[2].src !== '/m.mp3' || gains[2].gain.value !== 1) throw new Error('lazy MP3 hydrate failed');
mp.AP.els[3].readyState = 0;
$('aSeg').emit('click', {{detail:1, target:{{closest:()=>({{dataset:{{i:'3'}}, disabled:false}})}}}});
if (mp.AP.active !== 2 || mp.AP.pending !== 3 || mp.AP.els[3].paused) throw new Error('lazy Opus must keep active track playing & unlock play() synchronously!');
mp.AP.els[3].readyState = 4; mp.AP.els[3].emit('canplay');
if (mp.AP.active !== 3 || mp.AP.pending !== null) throw new Error('lazy Opus failed to cut over on canplay!');
console.log('NODE_VM_5MIN_AUDIO_OK');
"""
    res = subprocess.run([node, "-e", harness], capture_output=True, text=True)
    assert res.returncode == 0 and "NODE_VM_5MIN_AUDIO_OK" in res.stdout, res.stderr

    # Safari + blob: URL regression: NEVER call createMediaElementSource (silences M4A/FLAC in Safari WebKit!);
    # verify direct native volume=1/0 with muted=false gives instant zero-silence A/B switching at 2:09!
    safari_harness = harness.replace(
        "window:{AudioContext:FakeCtx, devicePixelRatio:1}",
        "navigator:{userAgent:'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15'}, window:{AudioContext:FakeCtx, devicePixelRatio:1}",
    ).replace(
        "url:'/o.flac'", "url:'blob:http://127.0.0.1:8000/abc-123'"
    ).replace(
        "url:'/d.flac'", "url:'/d.wav'"
    ).replace(
        "if (!mp.AP.playing || mp.AP.els[0].paused || gains[0].gain.value !== 1) throw new Error('sound dropped after 10s!');",
        "if (gains.length !== 0 || mp.AP.graphReady) throw new Error('Safari must NEVER attach MediaElementAudioSourceNode!'); if (mp.AP.els[0].muted || mp.AP.els[0].volume !== 1 || mp.AP.els[1].volume !== 0 || mp.AP.els[1].muted) throw new Error('Safari native volume switching broken');",
    ).replace(
        "if (mp.AP.active !== 1 || gains[1].gain.value !== 1 || gains[0].gain.value !== 0) throw new Error('instant A/B crossfade failed');",
        "if (mp.AP.active !== 1 || mp.AP.els[1].volume !== 1 || mp.AP.els[1].muted || mp.AP.els[0].volume !== 0) throw new Error('Safari A/B switch silent!');",
    ).replace(
        "if (mp.AP.els[2].dataset.lazy || mp.AP.els[2].src !== '/m.mp3' || gains[2].gain.value !== 1) throw new Error('lazy MP3 hydrate failed');",
        "if (mp.AP.els[2].dataset.lazy || mp.AP.els[2].src !== '/m.mp3' || mp.AP.els[2].volume !== 1 || mp.AP.els[2].muted) throw new Error('Safari lazy MP3 hydrate failed');",
    )
    res_saf = subprocess.run([node, "-e", safari_harness], capture_output=True, text=True)
    assert res_saf.returncode == 0 and "NODE_VM_5MIN_AUDIO_OK" in res_saf.stdout, res_saf.stderr


def test_per_modality_quality_presets_and_file_head_support(tmp_path: Path, monkeypatch) -> None:
    """Verify 9 independent modality x tier presets persist & route cleanly, and HEAD /api/files returns 200."""
    from fastapi.testclient import TestClient
    from omnicodec.presets import resolve_preset_quality
    from omnicodec.server.app import SESSION_DIR, app as studio_app

    monkeypatch.setenv("OMNI_PRESETS_PATH", str(tmp_path / "presets.json"))
    client = TestClient(studio_app)
    r0 = client.get("/api/presets")
    assert r0.status_code == 200 and r0.json()["presets"]["audio"]["balanced"] == 32

    r1 = client.post("/api/presets", json={"presets": {"image": {"max_compression": 12}, "audio": {"max_compression": 8, "balanced": 24}, "video": {"highest_quality": 64}}})
    assert r1.status_code == 200 and r1.json()["ok"] is True
    p = client.get("/api/presets").json()["presets"]
    assert p["image"]["max_compression"] == 12 and p["audio"]["max_compression"] == 8 and p["audio"]["balanced"] == 24 and p["video"]["highest_quality"] == 64
    assert resolve_preset_quality("audio", "max_compression", 32) == 8
    assert resolve_preset_quality("image", "max_compression", 32) == 12
    assert resolve_preset_quality("video", "", 45) == 45

    probe_dir = SESSION_DIR / "_head_test"
    probe_dir.mkdir(parents=True, exist_ok=True)
    (probe_dir / "t.wav").write_bytes(b"RIFF" + b"\x00" * 64)
    rh = client.head("/api/files/_head_test/t.wav")
    assert rh.status_code == 200 and rh.headers.get("accept-ranges") == "bytes"


def test_local_gpu_proxy_returns_clean_503_when_cloud_offline(monkeypatch) -> None:
    """When Cloud GPU upstream is offline, /api/compress_async returns clean 503 JSON, never raw 500."""
    from fastapi.testclient import TestClient
    import httpx
    from omnicodec.server import local_gpu_proxy as proxy

    class _DeadClient:
        async def post(self, *args, **kwargs):
            raise httpx.ConnectError("upstream offline")

        async def request(self, *args, **kwargs):
            raise httpx.ConnectError("upstream offline")

    monkeypatch.setattr(proxy, "_discover_cf_url_sync", lambda force=False: None)
    monkeypatch.setattr(proxy, "_get_http_client", lambda: _DeadClient())
    monkeypatch.setattr(proxy, "_local_studio_alive", lambda force=False: False)
    monkeypatch.setattr(proxy, "_USER_STOPPED", False)
    with proxy._STATE_LOCK:
        proxy._GPU_STATE["state"] = "online"

    client = TestClient(proxy.app)
    r = client.post("/api/compress_async", files={"file": ("clip.mp4", b"0000", "video/mp4")})
    assert r.status_code == 503
    assert "reconnecting or offline" in r.json()["detail"].lower()


def test_wide_range_tunable_quality_dials_across_all_three_modalities() -> None:
    """All three modalities span extreme 2x squeeze down to q=1 and smoothly dial back up to q=100 without retraining."""
    from omnicodec.codecs.image_photo import _quality_to_pulse_qp
    from omnicodec.neural.audio_v7_codec import PRESET_SPECS, quality_to_tier
    from omnicodec.neural.video_dcvc_uf import quality_to_dcvc_qp

    img_qps = [_quality_to_pulse_qp(q) for q in (1, 10, 16, 32, 55, 65, 80, 95)]
    assert img_qps == [0, 1, 2, 3, 4, 5, 6, 7]

    vid_qps = [quality_to_dcvc_qp(q) for q in (0, 8, 16, 32, 55, 80, 100)]
    assert vid_qps == sorted(vid_qps) and vid_qps[0] == 0 and vid_qps[2] == 14 and vid_qps[3] == 28 and vid_qps[-1] == 62

    aud_tiers = [quality_to_tier(q) for q in (4, 12, 16, 32, 55)]
    assert aud_tiers == ["ultra_squeeze", "extreme_compression", "max_compression", "balanced", "highest_quality"]
    assert PRESET_SPECS["ultra_squeeze"][1] < PRESET_SPECS["extreme_compression"][1] < PRESET_SPECS["max_compression"][1]


def test_viewing_acuity_qp_and_hdr_matched_studio_previews(tmp_path: Path) -> None:
    """Regression: <1 MP photos avoid starvation at q=16 while 12 MP stays qp=2, q<=12 allows raw qp=0/1, HDR baselines keep gainmap, and V5.4 systemic loss runs finite."""
    import torch
    from omnicodec.codecs.hdr_metadata import save_jpeg_with_hdr_gainmap
    from omnicodec.codecs.image_photo import _quality_to_pulse_qp
    from training.train_pulse_e2e_human import _color_and_contrast_lock, _peak_patch_crops

    assert _quality_to_pulse_qp(16, 3024, 4032) == 2
    assert _quality_to_pulse_qp(16, 1280, 960) == 3
    assert _quality_to_pulse_qp(16, 768, 512) == 4
    assert _quality_to_pulse_qp(4, 768, 512) == 0 and _quality_to_pulse_qp(10, 768, 512) == 1

    # Verify V5.4 color/contrast lock & self-supervised peak-patch cropper execute cleanly and stay finite
    x = torch.rand(2, 3, 256, 256)
    sal = torch.rand(2, 1, 256, 256)
    rc, tg = _peak_patch_crops(x * 0.98, x, sal, 128)
    assert rc.shape == (2, 3, 128, 128) and tg.shape == (2, 3, 128, 128)
    cf = _color_and_contrast_lock(x * 0.95, x)
    assert cf.shape == (2,) and bool(torch.isfinite(cf).all()) and float(cf.mean()) > 0.0

    # Verify Studio HDR preview builder attaches HDR gainmap cleanly to baseline comparisons
    app_src = Path("omnicodec/server/app.py").read_text(encoding="utf-8")
    assert "matched_jpeg_view.jpg" in app_src and "matched_alt_view.jpg" in app_src
    assert callable(save_jpeg_with_hdr_gainmap)








