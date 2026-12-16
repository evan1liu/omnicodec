"""Pure 2026 V4 Production Cross-Device Runtime & OS Adapters End-to-End Test Suite.

Verifies:
  1. Bit-exact `.omni` container binary parser & chunk/GOP seeker parity across
     Python (`OmniContainer`), JavaScript (`adapters/webgpu_player/omni_container.js`),
     and native Rust (`runtime/rust_decoder/target/release/omni_decode`) across all
     3 Pure 2026 V4 modalities (`OMV4` DCVC-UF-Intra, `OA4\x01` 48 kHz Stereo MOSS-v2,
     and `DCVC-UF HT-L` v2 zero-drift multi-GOP video).
  2. Bit-exact `constriction` Universal Zero-Drift rANS symbol parity between Python
     and native Rust for OmniImage-V4 (`gain_map`, 4-group `y` residual tensor),
     OmniVideo-V4 (`v2` zero-drift 8-frame chunk residuals), and `QuantizedGaussian`.
  3. Real Pure 2026 V4 ONNX export (`image_base_decoder`, `image_res8_decoder`,
     `image_res8_prior`, `audio_v4_predictor`, `video_dcvc_uf_decoder`) across FP32,
     FP16, WebGPU, INT8 dynamic, INT8 static QDQ, CoreML MLProgram validation,
     manifest SHA-256 integrity, and live Rust ONNX Runtime (`ort`) C-API inference
     parity (both float32 and int64 inputs).
  4. All cross-device production adapters:
     - macOS QuickLook (`Info.plist`, `ThumbnailInfo.plist`, Swift typecheck, installer)
     - Windows Shell (`CMakeLists.txt`, C++ COM + DirectML handler, PowerShell registrar)
     - WebGPU Browser Extension (`manifest.json`, Node.js test suite)
     - Linux Desktop (`omnicodec-mime.xml`, `omni.thumbnailer`, `omni-thumbnailer`,
       `omni-viewer.desktop`, `install_linux.sh`)
     - Mobile iOS (`Package.swift`, `OmniMobileDecoder.swift` CoreML/Metal + 48 kHz
       stereo `AVAudioEngine` + `AVSampleBufferDisplayLayer`, Swift typecheck)
     - Mobile Android (`build.gradle.kts`, `OmniMobileDecoder.kt` ONNX NNAPI/QNN/XNNPACK
       + 48 kHz stereo `AudioTrack` + `MediaCodec`/`Surface`)
  5. Strict Pure 2026 V4 purity invariants (ZERO legacy references anywhere inside
     `runtime/` and `adapters/`, zero forbidden labels, zero reflect-mode padding).
"""

from __future__ import annotations

import hashlib
import json
import os
import plistlib
import platform
import re
import shutil
import struct
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import constriction
import msgpack
import numpy as np
import onnxruntime as ort
import pytest
import torch
from PIL import Image

from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.export.export_decoders import export_all_decoders, verify_runtime_manifest
from omnicodec.neural.audio_moss_v4 import (
    AUDIO_V4_CHANNELS,
    AUDIO_V4_SAMPLE_RATE,
    MAGIC_AUD4,
    _pack_10bit_codes,
)
from omnicodec.neural.image_dcvc_uf import (
    DMCI_CH_Y,
    INTRA_MAX_Y_SYM,
    MAGIC_V4,
    OmniImageV4Codec,
    _QG_Y_MODEL,
    _decode_zd_tensor_rans,
)
from omnicodec.neural.video_dcvc_uf import (
    DCVC_MAX_Y_SYM,
    DCVC_SCALE_TABLE,
    HT_CH_Y,
    OmniVideoDCVCUF,
)
from omnicodec.neural.vision_qwen4 import decode_gain_map_rans, encode_gain_map_rans

REPO = Path(__file__).resolve().parents[1]
RUST_DIR = REPO / "runtime" / "rust_decoder"
MACOS_QL_DIR = REPO / "adapters" / "macos_quicklook"
WIN_SHELL_DIR = REPO / "adapters" / "windows_shell"
WEBGPU_DIR = REPO / "adapters" / "webgpu_player"
LINUX_DIR = REPO / "adapters" / "linux_desktop"
IOS_DIR = REPO / "adapters" / "mobile" / "ios"
ANDROID_DIR = REPO / "adapters" / "mobile" / "android"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _ensure_rust_binary() -> Path | None:
    if shutil.which("cargo") is None:
        return None
    for cand in [
        RUST_DIR / "target" / "release" / "omni_decode",
        RUST_DIR / "target" / "debug" / "omni_decode",
    ]:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    subprocess.run(["cargo", "build", "--release"], cwd=str(RUST_DIR), check=True)
    return RUST_DIR / "target" / "release" / "omni_decode"


def _run_node_parse(omni_path: Path, seek_times_ms: list[int]) -> dict[str, Any]:
    script = f"""
import fs from "node:fs";
import crypto from "node:crypto";
import {{ parseOmniContainer }} from {json.dumps((WEBGPU_DIR / "omni_container.js").as_uri())};

const raw = fs.readFileSync({json.dumps(str(omni_path))});
const c = parseOmniContainer(raw);
const chunks = c.chunks.map((entry) => {{
  const data = c.readChunk(entry.index);
  return {{
    index: entry.index,
    chunk_type: entry.chunkType,
    chunk_type_name: entry.chunkTypeName,
    compressed: entry.compressed,
    decoded_len: data.length,
    decoded_sha256: crypto.createHash("sha256").update(data).digest("hex"),
  }};
}});
const seeks = {json.dumps(seek_times_ms)}.map((ms) => c.seekMs(ms));
console.log(JSON.stringify({{
  format_version: c.version,
  header: c.header,
  compression_ratio: c.compressionRatio,
  image_v4: c.imageV4,
  audio_v4: c.audioV4,
  audio_chunks_count: c.audioChunks.length,
  video_gops_count: c.videoGops.length,
  video_gops_v2_counts: c.videoGops.map((g) => g.v2ZeroDriftChunks),
  video_encoded_size: c.videoEncodedSize,
  chunks,
  seeks,
}}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _build_v2_video_chunk(oh: int, ow: int, qp: int, seed: int) -> bytes:
    """Create a real DCVC-UF HT-L v2 zero-drift 8-frame chunk blob via Python encoder."""
    rng = np.random.default_rng(seed)
    ph = ((oh + 63) // 64) * 64
    pw = ((ow + 63) // 64) * 64
    yh, yw = ph // 16, pw // 16
    zh, zw = ph // 64, pw // 64
    z_np = rng.integers(24, 41, size=(128, zh, zw), dtype=np.int32)
    r_i8 = np.zeros((HT_CH_Y, yh, yw), dtype=np.int8)
    r_i8[:16] = rng.integers(-12, 13, size=(16, yh, yw), dtype=np.int8)
    pmf = np.full(65, 1.0 / 65.0, dtype=np.float64)
    cat_models = [constriction.stream.model.Categorical(pmf, perfect=False) for _ in range(128)]
    qg_model = constriction.stream.model.QuantizedGaussian(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM)
    return OmniVideoDCVCUF._encode_rans_chunk_v2_cpu(oh, ow, qp, z_np, r_i8, cat_models, qg_model)


def _build_three_modality_v4_omni_files(tmp_path: Path) -> dict[str, tuple[Path, OmniContainer, list[int]]]:
    """Create real Python-serialized Pure 2026 V4 `.omni` containers for Image, Audio, and Video."""
    # 1. OmniImage-V4 (.omni with real OMV4 DCVC-UF-Intra bitstream + Zstd ICC_PROFILE + ALPHA_MASK)
    v4_codec = OmniImageV4Codec(load_encoder_vlm=False).eval()
    rng = np.random.default_rng(202604)
    pil_img = Image.fromarray(rng.integers(0, 255, size=(77, 109, 3), dtype=np.uint8), mode="RGB")
    v4_bitstream, v4_meta = v4_codec.compress_pil(pil_img, quality=50)
    assert v4_bitstream[:4] == MAGIC_V4

    icc_blob = (b"DisplayP3-ICC-Profile-Header-" + bytes(range(64))) * 48
    alpha_blob = bytes([255] * 2048 + [128] * 1024 + [0] * 1024)

    img_c = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.IMAGE_PHOTO,
            quality=50,
            width=109,
            height=77,
            original_size_bytes=109 * 77 * 3,
            original_format=".png",
            model_id="omni-image-v4-dcvc-uf-qwen4-rans",
            extra={"pure_neural_v4": True, "engine": "omni-image-v4", **v4_meta},
        )
    )
    img_c.add_chunk(ChunkType.BASE_SCAFFOLD, v4_bitstream, compress=False)
    img_c.add_chunk(ChunkType.ICC_PROFILE, icc_blob, compress=True)
    img_c.add_chunk(ChunkType.ALPHA_MASK, alpha_blob, compress=True)
    img_path = tmp_path / "sample_image_v4.omni"
    img_c.save(img_path)

    # 2. OmniAudio-V4 (OA4\x01, 48 kHz Native Stereo, 12.5 Hz, 32-layer RLFQ, 4 seekable 128-frame windows)
    win_frames = 128  # 128 * 80 ms = 10,240 ms per independent rANS window
    total_frames = 480  # 38.4s -> 4 windows: [0..10240), [10240..20480), [20480..30720), [30720..38400)
    orig_samples = total_frames * 3840
    oa4_payload = bytearray(struct.pack(">H", 4))
    for ci in range(4):
        chunk_bytes = bytes([(ci * 23 + k) & 0xFF for k in range(48)])
        oa4_payload.extend(struct.pack(">I", len(chunk_bytes)))
        oa4_payload.extend(chunk_bytes)
    oa4_blob = (
        struct.pack(">4sBBHIfI", MAGIC_AUD4, 32, 1, win_frames, total_frames, 1.0, orig_samples)
        + bytes(oa4_payload)
    )
    aud_c = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.AUDIO_MUSIC,
            quality=55,
            sample_rate=AUDIO_V4_SAMPLE_RATE,
            channels=AUDIO_V4_CHANNELS,
            duration_ms=38400,
            original_size_bytes=orig_samples * 4,
            original_format=".wav",
            model_id="omni-audio-v4-moss-v2-predictor-rans",
            extra={
                "codec": "omni_audio_v4_moss_v2",
                "sample_rate": AUDIO_V4_SAMPLE_RATE,
                "channels": AUDIO_V4_CHANNELS,
                "n_q": 32,
                "coded_with_predictor": True,
                "frames_12_5hz": total_frames,
            },
        )
    )
    aud_c.add_chunk(ChunkType.AUDIO_TOKENS, oa4_blob, compress=False)
    aud_path = tmp_path / "sample_audio_v4_stereo.omni"
    aud_c.save(aud_path)

    # 3. OmniVideo-V4 (DCVC-UF HT-L multi-GOP with real v2 zero-drift 0x80 chunks + embedded OA4 audio)
    gops = []
    for gi in range(3):
        gops.append(
            {
                "i_frame": img_path.read_bytes(),
                "chunks": [_build_v2_video_chunk(192, 320, 46, seed=100 + gi * 10 + k) for k in range(3)],
                "resets": [False, False, False],
                "valids": [8, 8, 8],
            }
        )
    vid_payload = msgpack.packb({"ew": 320, "eh": 192, "qp": 46, "num_frames": 75, "gops": gops}, use_bin_type=True)
    vid_c = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.VIDEO_GENERAL,
            quality=50,
            width=320,
            height=192,
            fps=25.0,
            duration_ms=3000,
            original_size_bytes=1_500_000,
            original_format=".mp4",
            model_id="omni-video-dcvc-uf-htl+omni-image-v4+omni-audio-v4",
            extra={"codec": "omni_video_dcvc_uf", "model_structure": "htl", "gop_frames": 25},
        )
    )
    vid_c.add_chunk(ChunkType.VIDEO_BASE_STREAM, vid_payload, compress=False)
    vid_c.add_chunk(ChunkType.VIDEO_AUDIO_STREAM, aud_path.read_bytes(), compress=False)
    vid_path = tmp_path / "sample_video_v4_htl.omni"
    vid_c.save(vid_path)

    return {
        "image": (img_path, img_c, [0]),
        "audio": (aud_path, aud_c, [0, 12500, 22000, 35000]),
        "video": (vid_path, vid_c, [0, 400, 1050, 2200]),
    }


def test_binary_container_parity_python_js_rust_all_v4_modalities(tmp_path: Path) -> None:
    """Verify 100% binary parity across Python, Node.js (pure-JS Zstd+MsgPack), and native Rust."""
    assert shutil.which("node") is not None, "Node.js is required for JS container parity test"
    rust_bin = _ensure_rust_binary()
    samples = _build_three_modality_v4_omni_files(tmp_path)

    for modality, (omni_path, py_c, seek_times) in samples.items():
        py_loaded = OmniContainer.load(omni_path)
        assert py_loaded.header.route == py_c.header.route
        assert len(py_loaded.chunks) == len(py_c.chunks)

        # Parse in pure-JS (Node.js)
        js_res = _run_node_parse(omni_path, seek_times)
        jh = js_res["header"]
        assert jh["route"] == int(py_loaded.header.route)
        assert jh["route_name"] == py_loaded.header.route.name
        assert jh["media_type"] == py_loaded.header.route.media_type
        assert jh["quality"] == py_loaded.header.quality
        assert jh["width"] == py_loaded.header.width
        assert jh["height"] == py_loaded.header.height
        assert jh["fps"] == pytest.approx(py_loaded.header.fps)
        assert jh["sample_rate"] == py_loaded.header.sample_rate
        assert jh["channels"] == py_loaded.header.channels
        assert jh["duration_ms"] == py_loaded.header.duration_ms
        assert jh["original_size_bytes"] == py_loaded.header.original_size_bytes
        assert jh["original_format"] == py_loaded.header.original_format
        assert jh["model_id"] == py_loaded.header.model_id
        assert len(js_res["chunks"]) == len(py_loaded.chunks)

        for idx, py_ch in enumerate(py_loaded.chunks):
            j_ch = js_res["chunks"][idx]
            assert j_ch["chunk_type"] == int(py_ch.chunk_type)
            assert j_ch["chunk_type_name"] == py_ch.chunk_type.name
            assert j_ch["decoded_len"] == len(py_ch.data)
            assert j_ch["decoded_sha256"] == _sha256_bytes(py_ch.data)

        if modality == "image":
            assert js_res["image_v4"]["origW"] == 109
            assert js_res["image_v4"]["origH"] == 77
            assert js_res["image_v4"]["formatV4"] == 1
        elif modality == "audio":
            assert js_res["audio_v4"]["sampleRate"] == 48000
            assert js_res["audio_v4"]["channels"] == 2
            assert js_res["audio_v4"]["nCodebooks"] == 32
            assert js_res["audio_chunks_count"] == 4
            assert [s["subIndex"] for s in js_res["seeks"]] == [0, 1, 2, 3]
        elif modality == "video":
            assert js_res["video_gops_count"] == 3
            assert js_res["video_gops_v2_counts"] == [3, 3, 3]
            assert js_res["video_encoded_size"] == [320, 192]
            assert [s["subIndex"] for s in js_res["seeks"]] == [0, 0, 1, 2]
            assert [s["frameIndex"] for s in js_res["seeks"]] == [0, 0, 25, 50]

        # Parse & seek in native Rust CLI
        if rust_bin is not None:
            r_proc = subprocess.run(
                [str(rust_bin), "inspect", str(omni_path), "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            r_res = json.loads(r_proc.stdout)
            rh = r_res["header"]
            assert rh["route"] == int(py_loaded.header.route)
            assert rh["route_name"] == py_loaded.header.route.name
            assert rh["media_type"] == py_loaded.header.route.media_type
            assert rh["width"] == py_loaded.header.width
            assert rh["height"] == py_loaded.header.height
            assert rh["sample_rate"] == py_loaded.header.sample_rate
            assert rh["duration_ms"] == py_loaded.header.duration_ms
            assert rh["model_id"] == py_loaded.header.model_id
            assert len(r_res["index"]["chunks"]) == len(py_loaded.chunks)
            if modality == "image":
                assert r_res["index"]["image_v4"]["orig_w"] == 109
                assert r_res["index"]["image_v4"]["orig_h"] == 77
            elif modality == "audio":
                assert r_res["index"]["audio_v4"]["sample_rate"] == 48000
                assert r_res["index"]["audio_v4"]["channels"] == 2
                assert r_res["index"]["audio_v4"]["n_codebooks"] == 32
            elif modality == "video":
                assert [g["v2_zero_drift_chunks"] for g in r_res["index"]["video_gops"]] == [3, 3, 3]

            for idx, py_ch in enumerate(py_loaded.chunks):
                out_chunk = tmp_path / f"rust_{modality}_chunk_{idx}.bin"
                subprocess.run(
                    [str(rust_bin), "extract-chunk", str(omni_path), "--index", str(idx), "-o", str(out_chunk)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert _sha256_bytes(out_chunk.read_bytes()) == _sha256_bytes(py_ch.data)

            for ms, js_seek in zip(seek_times, js_res["seeks"]):
                rs_proc = subprocess.run(
                    [str(rust_bin), "seek", str(omni_path), "--ms", str(ms), "--json"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                rs = json.loads(rs_proc.stdout)
                assert rs["found"] is True
                assert rs["chunk_index"] == js_seek["chunkIndex"]
                assert rs["sub_index"] == js_seek["subIndex"]
                assert rs["start_ms"] == js_seek["startMs"]
                assert rs["end_ms"] == js_seek["endMs"]
                assert rs["frame_index"] == js_seek["frameIndex"]

        # Verify CRC-32 corruption rejection in Python, JS, and Rust
        corrupted = bytearray(omni_path.read_bytes())
        corrupted[14] ^= 0x55
        bad_path = tmp_path / f"corrupted_{modality}.omni"
        bad_path.write_bytes(bytes(corrupted))

        with pytest.raises(ValueError, match="CRC32"):
            OmniContainer.load(bad_path)

        js_bad = subprocess.run(
            [
                "node",
                "--input-type=module",
                "-e",
                f'import fs from "node:fs"; import {{ parseOmniContainer }} from {json.dumps((WEBGPU_DIR / "omni_container.js").as_uri())}; parseOmniContainer(fs.readFileSync({json.dumps(str(bad_path))}));',
            ],
            capture_output=True,
            text=True,
        )
        assert js_bad.returncode != 0 and "CRC32" in js_bad.stderr

        if rust_bin is not None:
            r_bad = subprocess.run([str(rust_bin), "inspect", str(bad_path), "--json"], capture_output=True, text=True)
            assert r_bad.returncode != 0 and "CRC32" in r_bad.stderr


def test_bit_exact_rust_universal_zero_drift_v4_rans_parity(tmp_path: Path) -> None:
    """Verify Python `constriction` V4 Universal Zero-Drift rANS bitstreams decode with 0-symbol error in Rust."""
    rust_bin = _ensure_rust_binary()
    if rust_bin is None:
        pytest.skip("cargo not installed")

    rng = np.random.default_rng(202699)

    # 1. Real OmniImage-V4 ('OMV4') gain map + Universal Zero-Drift 4-group Gaussian rANS tensor parity
    v4_codec = OmniImageV4Codec(load_encoder_vlm=False).eval()
    pil_img = Image.fromarray(rng.integers(0, 255, size=(77, 109, 3), dtype=np.uint8), mode="RGB")
    v4_blob, _ = v4_codec.compress_pil(pil_img, quality=50)
    magic, ver, oh, ow, qp, flags, g_len, z_len, y_len, r8_len = struct.unpack(">4sBHHBBIIII", v4_blob[:27])
    assert magic == MAGIC_V4 and ver == 1

    # Also inject a rich non-uniform gain map to test V4 gain-map rANS endianness bit-exactness
    ph = ((oh + 63) // 64) * 64
    pw = ((ow + 63) // 64) * 64
    h16, w16 = ph // 16, pw // 16
    gain_idx = rng.integers(0, 8, size=(h16, w16), dtype=np.int64)
    g_bytes = encode_gain_map_rans(gain_idx)
    assert np.array_equal(decode_gain_map_rans(g_bytes, h16, w16), gain_idx)

    z_bytes = v4_blob[27 + g_len : 27 + g_len + z_len]
    y_bytes = v4_blob[27 + g_len + z_len : 27 + g_len + z_len + y_len]
    r8_bytes = v4_blob[27 + g_len + z_len + y_len : 27 + g_len + z_len + y_len + r8_len]
    py_y_np = _decode_zd_tensor_rans(y_bytes, DMCI_CH_Y, h16, w16, _QG_Y_MODEL).astype(np.int32)

    patched_flags = flags & (~0x02)  # clear uniform_gain flag so g_bytes is decoded
    omv4_test = (
        struct.pack(">4sBHHBBIIII", MAGIC_V4, 1, oh, ow, qp, patched_flags, len(g_bytes), len(z_bytes), len(y_bytes), len(r8_bytes))
        + g_bytes + z_bytes + y_bytes + r8_bytes
    )
    c = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.IMAGE_PHOTO,
            quality=50,
            width=ow,
            height=oh,
            model_id="omni-image-v4-dcvc-uf-qwen4-rans",
        )
    )
    c.add_chunk(ChunkType.BASE_SCAFFOLD, omv4_test, compress=False)
    omni_p = tmp_path / "v4_rans_parity.omni"
    c.save(omni_p)

    proc = subprocess.run(
        [str(rust_bin), "decode-v4-image", str(omni_p), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    dec = json.loads(proc.stdout)
    assert dec["gain_idx"] == gain_idx.ravel().tolist()
    assert dec["y_total"] == py_y_np.size
    assert dec["y_nonzero"] == int(np.count_nonzero(py_y_np))
    assert dec["y_sample"] == py_y_np.ravel()[:32].tolist()

    # 2. OmniVideo-V4 DCVC-UF HT-L v2 zero-drift chunk residual parity
    v2_chunk = _build_v2_video_chunk(128, 128, qp=44, seed=777)
    v2_path = tmp_path / "v4_video_v2.chunk"
    v2_path.write_bytes(v2_chunk)
    _, _, _, z_l, y_l = struct.unpack(">HHBII", v2_chunk[:13])
    py_vid_y = OmniVideoDCVCUF._decode_rans_chunk_v2_cpu(
        v2_chunk[13 + z_l : 13 + z_l + y_l],
        yh=8,
        yw=8,
        qg_model=constriction.stream.model.QuantizedGaussian(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM),
    ).astype(np.int32)
    vp = subprocess.run(
        [str(rust_bin), "decode-v4-video-chunk", "--blob", str(v2_path), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    v_out = json.loads(vp.stdout)
    assert v_out["is_v2_zero_drift"] is True
    assert v_out["qp"] == 44
    assert v_out["y_nonzero"] == int(np.count_nonzero(py_vid_y))
    assert v_out["y_sample"] == py_vid_y.ravel()[:32].tolist()

    # 3. QuantizedGaussian(-127, 127) bit-exact rANS parity using DCVC-UF 128-level scale table
    syms = rng.integers(-127, 128, size=512, dtype=np.int32)
    means = (rng.integers(-32, 33, size=512) / 16.0).astype(np.float64)
    stds = DCVC_SCALE_TABLE[rng.integers(0, len(DCVC_SCALE_TABLE), size=512)]

    coder = constriction.stream.stack.AnsCoder()
    model = constriction.stream.model.QuantizedGaussian(-127, 127)
    coder.encode_reverse(syms, model, means, stds)
    blob_path = tmp_path / "qg.rans"
    blob_path.write_bytes(coder.get_compressed().tobytes())
    params_path = tmp_path / "qg_params.json"
    params_path.write_text(json.dumps({"means": means.tolist(), "stds": stds.tolist()}), encoding="utf-8")

    g_proc = subprocess.run(
        [
            str(rust_bin),
            "rans-decode-gaussian",
            "--blob",
            str(blob_path),
            "--min",
            "-127",
            "--max",
            "127",
            "--params-json",
            str(params_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(g_proc.stdout)["symbols"] == syms.tolist()

    # 4. Also verify OA4 10-bit packing parses cleanly across JS & Rust
    codes_10b = rng.integers(0, 1024, size=(32, 16), dtype=np.int32)
    packed_10b = _pack_10bit_codes(codes_10b)
    oa4_10b = struct.pack(">4sBBHIfI", MAGIC_AUD4, 32, 0, 8, 16, 1.0, 16 * 3840) + packed_10b
    c_10b = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.AUDIO_MUSIC,
            quality=55,
            sample_rate=48000,
            channels=2,
            duration_ms=1280,
            model_id="omni-audio-v4-moss-v2-raw10bit",
        )
    )
    c_10b.add_chunk(ChunkType.AUDIO_TOKENS, oa4_10b, compress=False)
    p_10b = tmp_path / "oa4_10bit.omni"
    c_10b.save(p_10b)
    r_10b = json.loads(
        subprocess.check_output([str(rust_bin), "inspect", str(p_10b), "--json"], text=True)
    )
    assert r_10b["index"]["audio_v4"]["coded_with_predictor"] is False
    assert len(r_10b["index"]["audio_chunks"]) == 2


def test_onnx_export_v4_fp16_int8_webgpu_coreml_and_rust_ort_inference(tmp_path: Path) -> None:
    """Export all Pure 2026 V4 System-1 decoders, validate parity & INT8, and run Rust ORT inference."""
    export_dir = tmp_path / "exported_runtime_v4"
    manifest_path = export_all_decoders(
        export_dir,
        modalities=("image", "audio", "video"),
        lightweight=True,
        frozen_tag="omni-runtime-v4-test-v2.0.0",
    )
    assert manifest_path.exists()

    summary = verify_runtime_manifest(manifest_path)
    assert summary["valid"] is True
    assert summary["frozen_release_tag"] == "omni-runtime-v4-test-v2.0.0"
    assert summary["models_count"] == 11
    assert summary["artifacts_verified"] == 66

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["zero_vlm_decode_verified"] is True

    expected_models = {
        "image_base_decoder": "DCVC-UF-Intra-DMCI",
        "image_res8_decoder": "Sparse8xDetailResidual.dec",
        "image_res8_prior": "Sparse8xDetailResidual.prior_net",
        "image_v5_refiner": "OmniImageV5-PerceptualRefiner",
        "audio_v4_predictor": "OmniAudioPredictorV4-MOSSv2",
        "audio_v5_decoder_adapter": "OmniAudioV5-Rank128WeightAdapter",
        "audio_v5_temporal_predictor": "OmniAudioV5-FastVariableDepthPredictor",
        "audio_v6_mdct_restorer": "OmniAudioV6-ResidualMDCT-48kStereo",
        "audio_v7_stereo_flow": "OmniAudioV7-StereoFlow2Step",
        "video_dcvc_uf_decoder": "OmniVideoDCVCUF-HTL",
        "video_v5_static_refiner": "OmniVideoV5-TemporalStaticLockRefiner",
    }
    expected_formats = {
        "onnx_fp32",
        "onnx_fp16",
        "onnx_webgpu",
        "onnx_int8_dynamic",
        "onnx_int8_static",
    }
    for name, arch in expected_models.items():
        entry = manifest["models"][name]
        assert entry["requires_vlm_on_decode"] is False
        assert entry["extra"]["architecture"] == arch
        by_fmt = {a["format"]: a for a in entry["artifacts"]}
        assert expected_formats.issubset(by_fmt.keys())
        assert ("coreml_mlpackage" in by_fmt) or ("coreml_mlprogram_spec" in by_fmt)

        assert by_fmt["onnx_fp32"]["parity"]["max_abs_diff"] < 1e-3
        assert by_fmt["onnx_fp32"]["parity"]["psnr_db"] >= 80.0
        assert by_fmt["onnx_fp16"]["parity"]["psnr_db"] >= 35.0
        assert by_fmt["onnx_fp16"]["size_bytes"] < by_fmt["onnx_fp32"]["size_bytes"]
        assert by_fmt["onnx_int8_dynamic"]["size_bytes"] < by_fmt["onnx_fp32"]["size_bytes"]

    assert manifest["models"]["audio_v4_predictor"]["extra"]["sample_rate"] == 48000

    # Live Rust -> ONNX Runtime C-API dynamic inference parity against Python ORT (float32 AND int64!)
    rust_bin = _ensure_rust_binary()
    if rust_bin is not None:
        # 1) Float32 image_res8_decoder parity
        res8_onnx = export_dir / "image_res8_decoder" / "image_res8_decoder.fp32.onnx"
        py_sess = ort.InferenceSession(str(res8_onnx), providers=["CPUExecutionProvider"])
        inp = np.full((1, 32, 4, 4), 0.25, dtype=np.float32)
        py_out = py_sess.run(None, {"y8_hat": inp})[0]

        r_ort = subprocess.run(
            [
                str(rust_bin),
                "ort-infer",
                "--model",
                str(res8_onnx),
                "--shape",
                "1,32,4,4",
                "--input-name",
                "y8_hat",
                "--fill",
                "0.25",
            ],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=True,
        )
        r_data = json.loads(r_ort.stdout)
        assert r_data["output_shape"] == [1, 3, 32, 32]
        assert r_data["output_len"] == 3 * 32 * 32
        py_sample = py_out.ravel()[:16].astype(np.float64)
        rust_sample = np.array(r_data["output_sample"], dtype=np.float64)
        assert float(np.max(np.abs(py_sample - rust_sample))) < 1e-5

        # 2) Int64 audio_v4_predictor parity (MOSS-Audio-Tokenizer-v2 48 kHz Stereo)
        aud_onnx = export_dir / "audio_v4_predictor" / "audio_v4_predictor.fp32.onnx"
        py_asess = ort.InferenceSession(str(aud_onnx), providers=["CPUExecutionProvider"])
        a_inp = np.full((1, 4, 8), 3, dtype=np.int64)
        py_aout = py_asess.run(None, {"audio_codes": a_inp})[0]

        r_aort = subprocess.run(
            [
                str(rust_bin),
                "ort-infer",
                "--model",
                str(aud_onnx),
                "--shape",
                "1,4,8",
                "--dtype",
                "i64",
                "--input-name",
                "audio_codes",
                "--fill",
                "3",
            ],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=True,
        )
        ra_data = json.loads(r_aort.stdout)
        assert ra_data["output_shape"] == [1, 8, 4, 64]
        py_asample = py_aout.ravel()[:16].astype(np.float64)
        rust_asample = np.array(ra_data["output_sample"], dtype=np.float64)
        assert float(np.max(np.abs(py_asample - rust_asample))) < 1e-5

    # Verify manifest catches tampered artifact SHA-256
    tamper_target = export_dir / "audio_v4_predictor" / "audio_v4_predictor.fp32.onnx"
    orig_bytes = tamper_target.read_bytes()
    tamper_target.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_runtime_manifest(manifest_path)


def test_rust_cargo_unit_tests_and_c_header_compile() -> None:
    """Verify Rust crate unit tests, release CLI models listing, and C11/C++17 header compilation."""
    if shutil.which("cargo") is not None:
        subprocess.run(["cargo", "test"], cwd=str(RUST_DIR), check=True)
        rust_bin = _ensure_rust_binary()
        assert rust_bin is not None
        models = json.loads(subprocess.check_output([str(rust_bin), "models", "--json"], text=True))
        assert [m["name"] for m in models] == [
            "image_base_decoder",
            "image_res8_decoder",
            "image_res8_prior",
            "audio_v4_predictor",
            "audio_v5_decoder_adapter",
            "audio_v5_temporal",
            "audio_v6_mdct_restorer",
            "video_dcvc_uf_decoder",
        ]
        assert all(m["requires_vlm_on_decode"] is False for m in models)

    header = RUST_DIR / "include" / "omni_runtime.h"
    assert header.exists()
    hdr_txt = header.read_text(encoding="utf-8")
    assert "omni_parse_v4_image_header" in hdr_txt
    assert "omni_parse_v4_audio_header" in hdr_txt
    assert "OMNI_AUDIO_V4_SAMPLE_RATE" in hdr_txt
    if shutil.which("clang") is not None:
        subprocess.run(
            ["clang", "-x", "c", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(header)],
            check=True,
        )
    if shutil.which("clang++") is not None:
        subprocess.run(
            ["clang++", "-x", "c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(header)],
            check=True,
        )


def test_all_cross_device_production_adapters() -> None:
    """Validate macOS QuickLook, Windows Shell, WebGPU Extension, Linux Desktop, and iOS/Android Mobile adapters."""
    # 1. macOS QuickLook (Info.plist, ThumbnailInfo.plist, Swift typecheck, shell installer)
    info_plist = plistlib.loads((MACOS_QL_DIR / "Info.plist").read_bytes())
    ut_decls = info_plist["UTExportedTypeDeclarations"]
    assert any(d["UTTypeIdentifier"] == "dev.omnicodec.omni" for d in ut_decls)
    omni_ut = next(d for d in ut_decls if d["UTTypeIdentifier"] == "dev.omnicodec.omni")
    assert "omni" in omni_ut["UTTypeTagSpecification"]["public.filename-extension"]
    assert info_plist["NSExtension"]["NSExtensionPointIdentifier"] == "com.apple.quicklook.preview"
    assert "dev.omnicodec.omni" in info_plist["NSExtension"]["NSExtensionAttributes"]["QLSupportedContentTypes"]

    thumb_plist = plistlib.loads((MACOS_QL_DIR / "ThumbnailInfo.plist").read_bytes())
    assert thumb_plist["NSExtension"]["NSExtensionPointIdentifier"] == "com.apple.quicklook.thumbnail"
    assert "dev.omnicodec.omni" in thumb_plist["NSExtension"]["NSExtensionAttributes"]["QLSupportedContentTypes"]

    ql_swift = (MACOS_QL_DIR / "OmniQuickLookExtension.swift").read_text(encoding="utf-8")
    assert "audio_v4_predictor" in ql_swift and "48_000" in ql_swift and "DCVC-UF-Intra" in ql_swift

    if platform.system() == "Darwin":
        if shutil.which("plutil") is not None:
            subprocess.run(["plutil", "-lint", str(MACOS_QL_DIR / "Info.plist")], check=True)
            subprocess.run(["plutil", "-lint", str(MACOS_QL_DIR / "ThumbnailInfo.plist")], check=True)
        if shutil.which("swiftc") is not None:
            sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
            arch = platform.machine()
            subprocess.run(
                [
                    "swiftc",
                    "-typecheck",
                    "-sdk",
                    sdk,
                    "-target",
                    f"{arch}-apple-macosx14.0",
                    "-application-extension",
                    str(MACOS_QL_DIR / "OmniQuickLookExtension.swift"),
                ],
                check=True,
            )
    subprocess.run(["bash", "-n", str(MACOS_QL_DIR / "build_and_install.sh")], check=True)

    # 2. Windows Shell Handler (CMakeLists.txt, C++ COM/DirectML, .def, PowerShell registrar)
    cmake_txt = (WIN_SHELL_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "project(OmniShellHandler" in cmake_txt
    assert "OMNI_ENABLE_DIRECTML" in cmake_txt
    assert "OmniShellHandler.cpp" in cmake_txt

    cpp_path = WIN_SHELL_DIR / "OmniShellHandler.cpp"
    cpp_txt = cpp_path.read_text(encoding="utf-8")
    ps1_txt = (WIN_SHELL_DIR / "register_omni.ps1").read_text(encoding="utf-8")
    assert "IThumbnailProvider" in cpp_txt and "IPreviewHandler" in cpp_txt
    assert "OrtSessionOptionsAppendExecutionProvider_DML" in cpp_txt
    assert "omni_parse_v4_image_header" in cpp_txt and "omni_parse_v4_audio_header" in cpp_txt
    assert "OMNI_MODEL_AUDIO_V4_PREDICTOR" in cpp_txt
    assert "{7D9F2A14-4C3B-4E12-9B81-5A2E8C01D401}" in ps1_txt
    assert "{7D9F2A14-4C3B-4E12-9B81-5A2E8C01D402}" in ps1_txt
    assert "{E357FCCD-A995-4576-B01F-234630154E96}" in ps1_txt
    assert "{8895B1C6-B41F-4C1C-A562-0D564250836F}" in ps1_txt
    assert (WIN_SHELL_DIR / "OmniShellHandler.def").exists()

    if shutil.which("clang++") is not None:
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsyntax-only",
                f"-I{RUST_DIR / 'include'}",
                str(cpp_path),
            ],
            check=True,
        )

    # 3. WebGPU Browser Player & MV3 Extension
    manifest = json.loads((WEBGPU_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert "wasm-unsafe-eval" in manifest["content_security_policy"]["extension_pages"]
    for rel in (
        "player.html",
        "omni_container.js",
        "omni_webgpu_player.js",
        "background.js",
        "content_script.js",
    ):
        assert (WEBGPU_DIR / rel).exists(), f"Missing extension asset: {rel}"

    assert shutil.which("node") is not None
    subprocess.run(["node", "--test", str(WEBGPU_DIR / "test_omni_container.mjs")], check=True)

    # 4. Linux Desktop Adapter (freedesktop MIME XML, thumbnailer, desktop entry, installer)
    mime_xml = LINUX_DIR / "omnicodec-mime.xml"
    assert mime_xml.exists()
    root = ET.fromstring(mime_xml.read_text(encoding="utf-8"))
    ns = {"m": "http://www.freedesktop.org/standards/shared-mime-info"}
    mime_node = root.find("m:mime-type", ns)
    assert mime_node is not None and mime_node.attrib["type"] == "application/vnd.omnicodec.omni"
    glob_node = mime_node.find("m:glob", ns)
    assert glob_node is not None and glob_node.attrib["pattern"] == "*.omni"
    magic_match = mime_node.find("m:magic/m:match", ns)
    assert magic_match is not None and magic_match.attrib["value"] == "OMNI"

    thumb_entry = (LINUX_DIR / "omni.thumbnailer").read_text(encoding="utf-8")
    assert "[Thumbnailer Entry]" in thumb_entry and "application/vnd.omnicodec.omni;" in thumb_entry
    desktop_entry = (LINUX_DIR / "omni-viewer.desktop").read_text(encoding="utf-8")
    assert "[Desktop Entry]" in desktop_entry and "MimeType=application/vnd.omnicodec.omni;" in desktop_entry
    assert (LINUX_DIR / "README.md").exists()
    subprocess.run(["bash", "-n", str(LINUX_DIR / "install_linux.sh")], check=True)
    subprocess.run(["bash", "-n", str(LINUX_DIR / "omni-thumbnailer")], check=True)

    # 5. Mobile iOS Swift CoreML/Metal Package
    ios_pkg = IOS_DIR / "Package.swift"
    ios_src = IOS_DIR / "Sources" / "OmniMobileDecoder" / "OmniMobileDecoder.swift"
    assert ios_pkg.exists() and ios_src.exists() and (IOS_DIR / "README.md").exists()
    ios_txt = ios_src.read_text(encoding="utf-8")
    for token in (
        "MLModel",
        "AVAudioEngine",
        "AVSampleBufferDisplayLayer",
        "48_000",
        "image_base_decoder",
        "audio_v4_predictor",
        "video_dcvc_uf_decoder",
    ):
        assert token in ios_txt, f"Missing '{token}' in iOS Swift adapter"

    if platform.system() == "Darwin" and shutil.which("swiftc") is not None:
        mac_sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
        arch = platform.machine()
        subprocess.run(
            ["swiftc", "-typecheck", "-sdk", mac_sdk, "-target", f"{arch}-apple-macosx14.0", str(ios_src)],
            check=True,
        )
        ios_sdk_probe = subprocess.run(
            ["xcrun", "--sdk", "iphoneos", "--show-sdk-path"], capture_output=True, text=True
        )
        if ios_sdk_probe.returncode == 0 and ios_sdk_probe.stdout.strip():
            subprocess.run(
                [
                    "swiftc",
                    "-typecheck",
                    "-sdk",
                    ios_sdk_probe.stdout.strip(),
                    "-target",
                    "arm64-apple-ios17.0",
                    str(ios_src),
                ],
                check=True,
            )

    # 6. Mobile Android Kotlin ONNX/NNAPI/QNN/XNNPACK Module
    android_gradle = ANDROID_DIR / "build.gradle.kts"
    android_kt = ANDROID_DIR / "src" / "main" / "kotlin" / "com" / "omnicodec" / "mobile" / "OmniMobileDecoder.kt"
    assert android_gradle.exists() and android_kt.exists() and (ANDROID_DIR / "README.md").exists()
    gradle_txt = android_gradle.read_text(encoding="utf-8")
    assert "com.microsoft.onnxruntime:onnxruntime-android" in gradle_txt
    kt_txt = android_kt.read_text(encoding="utf-8")
    for token in (
        "OrtEnvironment",
        "addNnapi",
        "addQnn",
        "addXnnpack",
        "AudioTrack",
        "48_000",
        "CHANNEL_OUT_STEREO",
        "MediaCodec",
        "Surface",
        "image_base_decoder",
        "audio_v4_predictor",
        "video_dcvc_uf_decoder",
    ):
        assert token in kt_txt, f"Missing '{token}' in Android Kotlin adapter"


def test_pure_2026_v4_zero_legacy_and_policy_invariants() -> None:
    """Enforce ZERO legacy references across `runtime/` & `adapters/`, plus Rule R206 and zero reflect padding."""
    forbidden_phrase_space = ("option" + " b").lower()
    forbidden_phrase_dash = ("option" + "-b").lower()
    reflect_dq = 'mode="re' + 'flect"'
    reflect_sq = "mode='re" + "flect'"

    legacy_pattern = re.compile(
        r"(msillm|ms-illm|hific|siglip|\bdescript\b|dac_44|audio_dac|\bdac\b|\bmimi\b|kyutai|"
        r"ht-s|\bhts\b|video_n1|44100|44\.1|omni-image-v3|image_v3|imagev3|omni_v3|omniv3|"
        r"magic_v3|omni-audio-v2|omni_audio_v2|omni-audio-v3)",
        re.IGNORECASE,
    )

    runtime_and_adapter_roots = [
        RUST_DIR / "src",
        RUST_DIR / "include",
        RUST_DIR / "Cargo.toml",
        MACOS_QL_DIR,
        WIN_SHELL_DIR,
        WEBGPU_DIR,
        LINUX_DIR,
        IOS_DIR,
        ANDROID_DIR,
    ]

    files_checked = 0
    for root in runtime_and_adapter_roots:
        paths = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
        for p in paths:
            if "target" in p.parts or "__pycache__" in p.parts or ".build" in p.parts:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            low = txt.lower()
            assert forbidden_phrase_space not in low, f"Forbidden phrase in {p}"
            assert forbidden_phrase_dash not in low, f"Forbidden hyphenated phrase in {p}"
            assert reflect_dq not in txt and reflect_sq not in txt, f"Forbidden reflect padding in {p}"
            m = legacy_pattern.search(txt)
            assert m is None, f"Legacy reference {m.group(0)!r} found in {p}"
            files_checked += 1

    assert files_checked >= 25
