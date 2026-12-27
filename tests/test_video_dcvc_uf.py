"""Unit tests for OmniVideo-V4 (Microsoft CVPR 2026 DCVC-UF HT-L + pure-PyTorch + Universal Zero-Drift Rust rANS)."""

from __future__ import annotations

import torch

from omnicodec.neural.video_dcvc_uf import (
    HT_FRAME_DELAY,
    OmniVideoDCVCUF,
    pad_to_multiple_replicate,
    quality_to_dcvc_qp,
    rgb_to_ycbcr,
    ycbcr_to_rgb,
)


def test_quality_to_dcvc_qp_monotonic() -> None:
    qps = [quality_to_dcvc_qp(q) for q in (0, 15, 30, 50, 80, 100)]
    assert all(0 <= qp <= 63 for qp in qps)
    assert qps == sorted(qps)
    assert qps[2] < qps[3] < qps[4] < qps[5]


def test_ycbcr_rgb_roundtrip_and_replicate_padding() -> None:
    torch.manual_seed(7)
    x = torch.rand(1, 3, 73, 115)
    xp, oh, ow = pad_to_multiple_replicate(x, 64)
    assert (oh, ow) == (73, 115)
    assert xp.shape == (1, 3, 128, 128)
    y = rgb_to_ycbcr(x)
    x_rec = ycbcr_to_rgb(y)
    assert float((x - x_rec).abs().max()) < 1e-5


def test_dcvc_uf_htl_rust_rans_bit_exact_roundtrip() -> None:
    torch.manual_seed(123)
    model = OmniVideoDCVCUF("htl").eval()
    # Non-multiple-of-64 dimensions to verify mode="replicate" padding + cropping
    kf = torch.rand(1, 3, 70, 90)
    frames = [torch.clamp(kf + 0.02 * i * torch.randn_like(kf), 0.0, 1.0) for i in range(1, HT_FRAME_DELAY + 1)]
    qp = quality_to_dcvc_qp(50)

    model.set_keyframe_rgb(kf)
    blob, enc_recon = model.compress_chunk(frames, qp=qp, reset_feature_memory=False)
    assert len(blob) > 32
    assert len(enc_recon) == HT_FRAME_DELAY
    assert all(f.shape == (1, 3, 70, 90) for f in enc_recon)

    model.set_keyframe_rgb(kf)
    dec_recon = model.decompress_chunk(blob, reset_feature_memory=False)
    assert len(dec_recon) == HT_FRAME_DELAY
    max_diff = max(float((a - b).abs().max()) for a, b in zip(enc_recon, dec_recon))
    assert max_diff < 1e-5, f"Rust rANS roundtrip drift: {max_diff}"


def test_dcvc_uf_load_checkpoint_infers_htl_without_config(tmp_path) -> None:
    model = OmniVideoDCVCUF("htl").eval()
    ckpt = tmp_path / "omni_video_v53_like.pt"
    torch.save({"model_structure": "htl", "state_dict": {k: v.half() for k, v in model.state_dict().items()}}, ckpt)
    loaded = OmniVideoDCVCUF.load_checkpoint(ckpt, device="cpu")
    assert loaded.model_structure == "htl"


def test_sanitize_ffmpeg_color_tags_rejects_reserved() -> None:
    from omnicodec.codecs.hdr_metadata import sanitize_ffmpeg_color_tags

    assert sanitize_ffmpeg_color_tags({"color_space": "reserved", "color_primaries": "reserved", "color_transfer": "reserved", "is_hdr": False}) == ("bt709", "bt709", "bt709")
    assert sanitize_ffmpeg_color_tags({"color_space": "unspecified", "color_primaries": "unknown", "color_transfer": "reserved", "is_hdr": True}) == ("bt2020nc", "bt2020", "arib-std-b67")
    assert sanitize_ffmpeg_color_tags({"color_space": "bt2020nc", "color_primaries": "bt2020", "color_transfer": "smpte2084", "is_hdr": True}) == ("bt2020nc", "bt2020", "smpte2084")


def test_pgv5_v5_rans_zero_drift_overrides_and_js_numpy_parity() -> None:
    """Verify PGV5 (`OVY5`) 0-mismatch zero-drift under perturbed scales, forced overrides, Python->NumPy->JS parity, and v4 backwards compat."""
    import base64, json, math, shutil, subprocess, sys
    from pathlib import Path
    import constriction, numpy as np
    from omnicodec.neural.video_dcvc_uf import DCVC_MAX_Y_SYM, DCVC_SCALE_MAX, DCVC_SCALE_MIN, HT_CH_Y
    from omnicodec.neural.video_rans import (
        MAGIC_OVY5, VideoV5YDecoder, decode_zd_video_y, decode_zd_video_y_v5,
        encode_zd_video_y_v4, encode_zd_video_y_v5, is_video_y_v5, pgv5_scales_to_u,
    )

    repo = Path(__file__).resolve().parents[1]
    if str(repo / "adapters/native_player") not in sys.path:
        sys.path.insert(0, str(repo / "adapters/native_player"))
    from audio_video_numpy import decode_video_v4_y, decode_video_v5_y, is_video_v5_y

    rng = np.random.default_rng(202612)
    # 1. All-zero fast path
    z_blob = encode_zd_video_y_v5(np.zeros(1024, np.int8), np.full(1024, 0.11, np.float32))
    assert is_video_y_v5(z_blob) and is_video_v5_y(z_blob) and len(z_blob) == 26
    assert np.array_equal(decode_zd_video_y_v5(z_blob, np.full(1024, 0.11, np.float32)), np.zeros(1024, np.float32))

    # 2. 4-step causal roundtrip + extreme +-127 tails + perturbed scales_k (±0.0005 & ±0.0019 in u_64, ±1e-5 additive in s)
    n_step = 4096
    scales_steps = [np.where(rng.random(n_step) < 0.65, 0.08, np.exp(rng.uniform(math.log(0.11), math.log(16.0), n_step))).astype(np.float32) for _ in range(4)]
    syms_steps = [np.clip(np.round(rng.normal(0.0, np.clip(s, 0.11, 16.0))), -DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM).astype(np.int8) for s in scales_steps]
    syms_steps[0][:255] = np.arange(-127, 128, dtype=np.int8)
    blob_v5 = encode_zd_video_y_v5(syms_steps, scales_steps)
    assert blob_v5[:4] == MAGIC_OVY5

    lm, ls = math.log(DCVC_SCALE_MIN), math.log(DCVC_SCALE_MAX) - math.log(DCVC_SCALE_MIN)
    for du_max in (0.0005, 0.0019):  # 4.2x and 16x observed CPU-vs-CUDA FP32 drift (0.000118)
        dec = VideoV5YDecoder(blob_v5)
        for si in range(4):
            u = pgv5_scales_to_u(scales_steps[si])
            u_noisy = np.clip(u + rng.uniform(-du_max, du_max, size=u.shape), 0.0, 63.0)
            s_noisy = np.exp(lm + (u_noisy / 63.0) * ls).astype(np.float32)
            assert np.array_equal(dec.decode_step(s_noisy).astype(np.int8), syms_steps[si])
    # Linear additive noise (±1e-5 -> max |Δu_64| = 0.00115 at s=0.11, still 10x CPU-vs-CUDA drift!)
    s_lin_noisy = [s + rng.uniform(-1e-5, 1e-5, size=s.shape).astype(np.float32) for s in scales_steps]
    assert np.array_equal(decode_zd_video_y_v5(blob_v5, s_lin_noisy).astype(np.int8), np.concatenate(syms_steps))
    assert np.array_equal(decode_video_v5_y(blob_v5, s_lin_noisy).astype(np.int8), np.concatenate(syms_steps))

    # 3. Forced fallback overrides test (each 64-elem group tiles all of [0, 1) uniformly with margin=0.05 -> forces overrides!)
    u_dense = np.tile(np.linspace(0.0, 1.0, 64, endpoint=False, dtype=np.float64), 4) + rng.integers(1, 50, size=256)
    s_ov = np.exp(lm + (u_dense / 63.0) * ls).astype(np.float32)
    y_ov = rng.integers(-20, 21, size=256, dtype=np.int8)
    blob_ov = encode_zd_video_y_v5(y_ov, s_ov, group_size=64, margin=0.05)
    assert VideoV5YDecoder(blob_ov).ov_idx.size > 0
    assert np.array_equal(decode_zd_video_y_v5(blob_ov, s_ov).astype(np.int8), y_ov)
    assert np.array_equal(decode_video_v5_y(blob_ov, s_ov).astype(np.int8), y_ov)

    # 4. Backwards compat v4 (tag=3) in Python, NumPy, AND Pure-JS
    r4 = np.zeros((HT_CH_Y, 12, 20), dtype=np.int8)
    r4[:12] = rng.integers(-8, 9, size=(12, 12, 20), dtype=np.int8)
    blob_v4 = encode_zd_video_y_v4(r4)
    assert blob_v4[0] == 3 and not is_video_y_v5(blob_v4)
    qg = constriction.stream.model.QuantizedGaussian(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM)
    assert np.array_equal(decode_zd_video_y(blob_v4, 12, 20, qg).astype(np.int8), r4)
    assert np.array_equal(decode_video_v4_y(blob_v4, 12, 20).astype(np.int8), r4)

    # 5. Pure-JS Node.js parity (v5 4-step perturbed, v5 overrides, v4 legacy, AND buildDcvcMasks4x vs PyTorch!)
    if shutil.which("node"):
        m_ref = OmniVideoDCVCUF("htl").eval()._get_masks_4x(1, HT_CH_Y, 8, 12, torch.device("cpu"))
        py_masks = [np.flatnonzero(mk[0].numpy().ravel()).astype(np.int32) for mk in m_ref]
        rans_uri = (repo / "web_player/constriction_rans.js").resolve().as_uri()
        payload = {
            "v5_b": base64.b64encode(blob_v5).decode(), "v5_s": base64.b64encode(np.concatenate(s_lin_noisy).astype("<f4").tobytes()).decode(),
            "ov_b": base64.b64encode(blob_ov).decode(), "ov_s": base64.b64encode(s_ov.astype("<f4").tobytes()).decode(),
            "v4_b": base64.b64encode(blob_v4).decode(),
        }
        js = f"""
import {{ decodeVideoV5Y, decodeVideoV4Y, buildDcvcMasks4x }} from {json.dumps(rans_uri)};
const p = {json.dumps(payload)};
const b64 = (s) => {{ const b = Buffer.from(s, "base64"); return new Uint8Array(b.buffer, b.byteOffset, b.byteLength); }};
const f32 = (s) => {{ const b = Buffer.from(s, "base64"); return new Float32Array(b.buffer, b.byteOffset, b.byteLength >>> 2); }};
const y5 = decodeVideoV5Y(b64(p.v5_b), f32(p.v5_s));
const yov = decodeVideoV5Y(b64(p.ov_b), f32(p.ov_s));
const y4 = decodeVideoV4Y(b64(p.v4_b), 12, 20);
const ms = buildDcvcMasks4x(8, 12).map((a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString("base64"));
process.stdout.write(JSON.stringify({{
  y5: Buffer.from(Int8Array.from(y5).buffer).toString("base64"),
  yov: Buffer.from(Int8Array.from(yov).buffer).toString("base64"),
  y4: Buffer.from(Int8Array.from(y4).buffer).toString("base64"),
  ms,
}}));
"""
        out = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js], text=True))
        assert np.array_equal(np.frombuffer(base64.b64decode(out["y5"]), np.int8), np.concatenate(syms_steps))
        assert np.array_equal(np.frombuffer(base64.b64decode(out["yov"]), np.int8), y_ov)
        assert np.array_equal(np.frombuffer(base64.b64decode(out["y4"]), np.int8), r4.ravel())
        for si in range(4):
            assert np.array_equal(np.frombuffer(base64.b64decode(out["ms"][si]), "<i4"), py_masks[si])


def test_dcvc_uf_v5_default_v4_compat_and_real_video_bitrate_savings() -> None:
    """Verify v5 default == v4 bit-exact pixels, mixed v5/v4 batch decode, v5 ONNX prior wrapper parity, & real >=15% P-chunk savings."""
    import base64, json, shutil, struct, subprocess
    from pathlib import Path
    import numpy as np
    from omnicodec.export.export_decoders import (
        OmniVideoDCVCUFPriorV5AdaptorWrapper, OmniVideoDCVCUFPriorV5CommonWrapper, OmniVideoDCVCUFPriorV5SpatialWrapper,
    )
    from omnicodec.neural.video_dcvc_uf import HT_CH_Y, find_video_dcvc_uf_checkpoint
    from omnicodec.neural.video_rans import VideoV5YDecoder, is_video_y_v5

    # 1. Mixed v5/v4 batch + v5 ONNX prior wrapper parity on lightweight synthetic chunk
    torch.manual_seed(17)
    m = OmniVideoDCVCUF("htl").eval()
    kf = torch.rand(1, 3, 64, 64)
    frames = [torch.clamp(kf + 0.02 * i * torch.randn_like(kf), 0.0, 1.0) for i in range(1, HT_FRAME_DELAY + 1)]
    m.set_keyframe_rgb(kf); b_v5, rec_v5 = m.compress_chunk(frames, qp=36, rans_version="v5")
    m.set_keyframe_rgb(kf); b_v4, rec_v4 = m.compress_chunk(frames, qp=36, rans_version="v4")
    _, _, _, zl5, yl5 = struct.unpack(">HHBII", b_v5[:13])
    _, _, _, zl4, yl4 = struct.unpack(">HHBII", b_v4[:13])
    assert is_video_y_v5(b_v5[13 + zl5 : 13 + zl5 + yl5]) and not is_video_y_v5(b_v4[13 + zl4 : 13 + zl4 + yl4])
    assert max(float((a - b).abs().max()) for a, b in zip(rec_v5, rec_v4)) == 0.0
    # Mixed batch decode [v5, v4] with prefetch!
    m.set_keyframe_rgb(torch.cat([kf, kf], dim=0))
    pf = m.prefetch_rans_chunk_batch([b_v5, b_v4])
    dec_mix = m.decompress_chunk_batch([b_v5, b_v4], prefetched_zy=pf)
    for bi, ref_r in enumerate((rec_v5, rec_v4)):
        assert max(float((a - b).abs().max()) for a, b in zip(ref_r, dec_mix[bi])) < 1e-5

    # Verify v5 ONNX prior wrappers match OmniVideoDCVCUF 4-step causal decode exactly
    w_com = OmniVideoDCVCUFPriorV5CommonWrapper(m).eval()
    w_ads = [OmniVideoDCVCUFPriorV5AdaptorWrapper(m, si).eval() for si in (1, 2, 3)]
    w_sp = OmniVideoDCVCUFPriorV5SpatialWrapper(m).eval()
    m.set_keyframe_rgb(kf)
    with torch.no_grad():
        mem = m.feature_adaptor_i(m.ref_feature)
        oh, ow, qp_f, zl, yl = struct.unpack(">HHBII", b_v5[:13])
        qp = qp_f & 0x7F
        import constriction
        dz = constriction.stream.stack.AnsCoder(np.frombuffer(b_v5[13 : 13 + zl], np.uint32).copy())
        cats = m._get_cat_models(qp)
        z_hat = torch.from_numpy(np.stack([dz.decode(cats[c], 1) - 32 for c in range(128)], 0).reshape(1, 128, 1, 1).astype(np.float32))
        q_dec, sc0, mn0, cp_red, ctx = w_com(z_hat, mem, torch.tensor([qp], dtype=torch.long))
        masks = m._get_masks_4x(1, HT_CH_Y, 4, 4, torch.device("cpu"))
        v5d = VideoV5YDecoder(b_v5[13 + zl : 13 + zl + yl])
        r0 = torch.zeros_like(sc0); r0[masks[0]] = torch.from_numpy(v5d.decode_step(sc0[masks[0]].numpy()))
        ysf = (r0 + mn0) * masks[0]
        for si in (1, 2, 3):
            sc_k, mn_k = w_sp(w_ads[si - 1](ysf, cp_red))
            rk = torch.zeros_like(sc_k); rk[masks[si]] = torch.from_numpy(v5d.decode_step(sc_k[masks[si]].numpy()))
            ysf = ysf + (rk + mn_k) * masks[si]
        feat = m.decoder(ysf * q_dec, ctx, m._idx_qp(m.q_decoder, qp).float())
        wr_rgb = [ycbcr_to_rgb(xf.float() + 0.5, clamp=True)[:, :, :oh, :ow] for xf in m.recon_head(feat)]
    assert max(float((a - b).abs().max()) for a, b in zip(rec_v5, wr_rgb)) < 1e-5

    # 2. Real OmniVideo-V5.4 checkpoint + real clip (320x192, 17 frames): v5 vs v4 bitrate savings + MPS->CPU cross-hardware!
    ckpt = find_video_dcvc_uf_checkpoint()
    clip = Path(__file__).resolve().parents[1] / "demo_stocks/video/02_nature_action.mp4"
    if ckpt is None or not clip.exists() or shutil.which("ffmpeg") is None:
        return
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(clip), "-frames:v", "17", "-vf", "scale=320:192", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ])
    fr = np.frombuffer(raw, dtype=np.uint8).reshape(17, 192, 320, 3)
    kf_t = torch.from_numpy(fr[0].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    chunks_t = [[torch.from_numpy(fr[1 + ci * 8 + i].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) for i in range(8)] for ci in range(2)]

    real_m = OmniVideoDCVCUF.load_checkpoint(ckpt, device="cpu")
    real_m.set_keyframe_rgb(kf_t)
    b5_list, r5_list = zip(*(real_m.compress_chunk(ct, qp=36, rans_version="v5") for ct in chunks_t))
    real_m.set_keyframe_rgb(kf_t)
    b4_list, r4_list = zip(*(real_m.compress_chunk(ct, qp=36, rans_version="v4") for ct in chunks_t))
    tot_v5, tot_v4 = sum(len(b) for b in b5_list), sum(len(b) for b in b4_list)
    save_pct = (1.0 - tot_v5 / float(tot_v4)) * 100.0
    assert save_pct >= 15.0, f"Expected >=15% real P-chunk savings, got {save_pct:.2f}% (v5={tot_v5}B vs v4={tot_v4}B)"
    # Exact 0.0 latent/pixel diff between v5 and v4 + exact decode parity
    real_m.set_keyframe_rgb(kf_t)
    d5_list = [real_m.decompress_chunk(b) for b in b5_list]
    real_m.set_keyframe_rgb(kf_t)
    d4_list = [real_m.decompress_chunk(b) for b in b4_list]
    for ci in range(2):
        assert max(float((a - b).abs().max()) for a, b in zip(r5_list[ci], r4_list[ci])) == 0.0
        assert max(float((a - b).abs().max()) for a, b in zip(d5_list[ci], d4_list[ci])) == 0.0

    # Cross-hardware MPS FP32 encode -> CPU FP32 decode (0 rANS mismatches!)
    if torch.backends.mps.is_available():
        mps_m = OmniVideoDCVCUF.load_checkpoint(ckpt, device="mps")
        mps_m.set_keyframe_rgb(kf_t.to("mps"))
        mps_b5, mps_r5 = zip(*(mps_m.compress_chunk([f.to("mps") for f in ct], qp=36, rans_version="v5") for ct in chunks_t))
        real_m.set_keyframe_rgb(kf_t)
        cpu_dec = [real_m.decompress_chunk(b) for b in mps_b5]
        for ci in range(2):
            drift = max(float((a.cpu() - b).abs().max()) for a, b in zip(mps_r5[ci], cpu_dec[ci]))
            assert drift < 5e-4, f"MPS->CPU cross-hardware drift too high (possible rANS mismatch!): {drift}"


def test_ovy5_end_to_end_pytorch_to_standalone_ort_parity(tmp_path) -> None:
    """End-to-end OVY5 container test: PyTorch compress_file -> zero-PyTorch Standalone ORT FP32 decode <= 2/255."""
    import json, math, shutil, struct, subprocess, sys
    from pathlib import Path
    import msgpack, numpy as np
    from PIL import Image
    from omnicodec.codecs.image_photo import decode_video_keyframes_batch
    from omnicodec.codecs.video import _get_video_dcvc_uf_model
    from omnicodec.container import ChunkType, OmniContainer
    from omnicodec.engine import compress_file
    from omnicodec.neural.video_dcvc_uf import find_video_dcvc_uf_checkpoint
    from omnicodec.neural.video_rans import is_video_y_v5

    repo = Path(__file__).resolve().parents[1]
    clip = repo / "demo_stocks/video/02_nature_action.mp4"
    models_dir = repo / "models/exported_decoders"
    v5_common = models_dir / "video_dcvc_uf_prior_v5_common/video_dcvc_uf_prior_v5_common.fp32.onnx"
    if not (find_video_dcvc_uf_checkpoint() and (repo / "models/omni_image_v5_pulse/model.pt").exists()
            and v5_common.exists() and clip.exists() and shutil.which("ffmpeg")):
        return

    src_mp4 = tmp_path / "clip17.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(clip), "-vf", "scale=320:192:flags=lanczos",
        "-frames:v", "17", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-an", str(src_mp4),
    ], check=True)
    omni_p = tmp_path / "clip17_v5.omni"
    compress_file(src_mp4, omni_p, quality=52)

    c = OmniContainer.load(omni_p)
    rec = msgpack.unpackb(c.get_chunk(ChunkType.VIDEO_BASE_STREAM), raw=False)
    chunks = [bl for g in rec["gops"] for bl in (g.get("chunks") or [])]
    assert len(chunks) == 2
    for bl in chunks:
        _, _, _, zl, yl = struct.unpack(">HHBII", bl[:13])
        assert is_video_y_v5(bl[13 + zl : 13 + zl + yl]), "Expected OVY5 video chunk"

    # Reference PyTorch decoded frames (unquantized FP32 keyframe -> temporal memory)
    model, _ = _get_video_dcvc_uf_model(target_sha8=c.header.extra.get("model_sha8"))
    assert model is not None
    dev = next(model.parameters()).device
    pt_frames: list[np.ndarray] = []
    for g in rec["gops"]:
        kf = decode_video_keyframes_batch([g["i_frame"]], quantize_u8=False).to(dev)
        pt_frames.append(kf[0].detach().float().mul(255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy())
        model.set_keyframe_rgb(kf)
        for bl, rst, val in zip(g["chunks"], g["resets"], g["valids"]):
            for fr in model.decompress_chunk(bl, reset_feature_memory=bool(rst))[: int(val)]:
                pt_frames.append(fr[0].detach().float().mul(255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy())

    st_dir = tmp_path / "st_frames"
    out = subprocess.check_output([
        sys.executable, str(repo / "adapters/native_player/decode_standalone.py"), "decode",
        str(omni_p), "-o", str(tmp_path / "st.mp4"), "--frames-dir", str(st_dir),
        "--models-dir", str(models_dir), "--precision", "fp32", "--provider", "cpu",
    ], text=True)
    meta = json.loads(out)
    assert meta["ok"] is True and meta["torch_imported"] is False and meta["frames_decoded"] == 17

    pt_arr = np.stack(pt_frames, axis=0).astype(np.int32)
    st_arr = np.stack([np.asarray(Image.open(st_dir / f"frame_{i:05d}.png"), dtype=np.int32) for i in range(17)], axis=0)
    diff = np.abs(pt_arr - st_arr)
    max_abs = int(diff.max())
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
    assert max_abs <= 2, f"OVY5 PyTorch->Standalone ORT max_abs_diff={max_abs}/255 (PSNR={psnr:.2f} dB)"
    assert psnr >= 70.0, f"OVY5 PyTorch->Standalone ORT PSNR too low: {psnr:.2f} dB"


def test_speedup_invariants_pg_fast_p010_and_preview_recon() -> None:
    """Verify C++ _pg_fast 0-ULP parity, GPU p010le converter (even+odd H), return_recon_ycbcr, & same_device."""
    import numpy as np
    from omnicodec.neural._pg_fast import get_pg_fast_lib, same_device
    from omnicodec.neural.audio_v7_prior import BiHierAudioPriorV7
    from omnicodec.neural.video_fast_gpu import p010le_batch_to_dcvc_ycbcr
    from omnicodec.neural.video_rans import VideoV5YDecoder, encode_zd_video_y_v5, pgv5_quantize_encode

    assert get_pg_fast_lib() is not None, "Expected native C++ _pg_fast library to compile"
    assert same_device(torch.device("cuda:0"), torch.device("cuda"))
    assert not same_device(torch.device("cuda:0"), torch.device("cpu"))

    # 1. C++ PGV5 (float32) vs pure-NumPy PGV5 (float64 input bypasses C++ path) 0-ULP parity
    rng = np.random.default_rng(7)
    s32 = np.exp(rng.uniform(-2.0, 2.0, size=2048)).astype(np.float32)
    b_cpp, p_cpp, ovi_cpp, ovb_cpp = pgv5_quantize_encode(s32)
    b_np, p_np, ovi_np, ovb_np = pgv5_quantize_encode(s32.astype(np.float64))
    assert np.array_equal(b_cpp, b_np) and np.array_equal(p_cpp, p_np)
    assert np.array_equal(ovi_cpp, ovi_np) and np.array_equal(ovb_cpp, ovb_np)
    syms = rng.integers(-20, 21, size=2048, dtype=np.int8)
    blob = encode_zd_video_y_v5(syms, s32)
    assert np.array_equal(VideoV5YDecoder(blob).decode_step(s32).astype(np.int8), syms)
    assert np.array_equal(VideoV5YDecoder(blob).decode_step(s32.astype(np.float64)).astype(np.int8), syms)

    # 2. C++ PG01 vs pure-NumPy PG01 exact parity
    logits = rng.standard_normal((16, 1024)).astype(np.float32)
    ph_cpp, pmf_cpp = BiHierAudioPriorV7._encode_pg_pmfs(logits)
    pmf_dec = BiHierAudioPriorV7._logits_to_pg_pmfs(logits, ph_cpp)
    p64 = BiHierAudioPriorV7._softmax64(logits)
    ph_np = BiHierAudioPriorV7._find_guard_phases(p64)
    pmf_np = BiHierAudioPriorV7._pg_pmfs_from_probs(p64, ph_np)
    assert np.array_equal(ph_cpp, ph_np) and np.array_equal(pmf_cpp, pmf_dec) and np.array_equal(pmf_cpp, pmf_np)

    # 3. GPU p010le converter: even 16x16 & odd-height 17x16 neutral gray + saturated BT.2020 color
    for oh in (16, 17):
        ch = (oh + 1) // 2
        p010 = np.full((2, oh + ch, 16), 502 << 6, dtype=np.uint16)
        p010[:, oh:, :] = 512 << 6
        ycbcr = p010le_batch_to_dcvc_ycbcr(torch.from_numpy(p010.view(np.int16)), oh, 16, full_range=False, matrix="bt2020")
        assert ycbcr.shape == (2, 3, 64, 64)
        assert float(ycbcr[:, 0, :oh, :16].abs().max()) < 2e-3 and float(ycbcr[:, 1:, :oh, :16].abs().max()) < 1e-3

    # 4. return_recon_ycbcr parity with decompress_chunk_batch
    torch.manual_seed(23)
    m = OmniVideoDCVCUF("htl").eval()
    kf = torch.rand(1, 3, 64, 64)
    frs = torch.stack([torch.clamp(kf[0] + 0.01 * i, 0.0, 1.0) for i in range(1, HT_FRAME_DELAY + 1)], dim=0).unsqueeze(0)
    m.set_keyframe_rgb(kf)
    blobs, recons = m.compress_chunk_batch(frs, qp=36, return_recon_ycbcr=True)
    m.set_keyframe_rgb(kf)
    decs = m.decompress_chunk_batch(blobs)
    assert recons.shape == (1, HT_FRAME_DELAY, 3, 64, 64)
    assert max(float((ycbcr_to_rgb(recons[0:1, i] + 0.5, clamp=True)[:, :, :64, :64] - decs[0][i]).abs().max()) for i in range(HT_FRAME_DELAY)) < 1e-5
