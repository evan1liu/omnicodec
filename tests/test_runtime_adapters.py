"""Phase 2 Production Cross-Device Runtime & OS Adapters End-to-End Test Suite.

Verifies:
  1. Bit-exact `.omni` container binary parser & chunk/GOP seeker parity across
     Python (`OmniContainer`), JavaScript (`adapters/webgpu_player/omni_container.js`),
     and native Rust (`runtime/rust_decoder/target/release/omni_decode`).
  2. Bit-exact `constriction` rANS symbol parity between Python and native Rust
     across OmniImage-V3 spatial gain maps, binary significance masks, and QuantizedGaussian.
  3. Real ONNX export (FP32, FP16, WebGPU, INT8 dynamic, INT8 static QDQ), CoreML MLProgram
     validation, numerical parity (`max_abs_diff` & `psnr_db`), manifest SHA-256 integrity,
     and live Rust ONNX Runtime (`ort`) C-API inference matching Python ORT.
  4. macOS QuickLook (`Info.plist`, `ThumbnailInfo.plist`, Swift typecheck, shell installer),
     Windows Shell (`CMakeLists.txt`, C++ COM + DirectML handler, PowerShell registrar),
     and WebGPU Browser Extension (`manifest.json`, Node.js test suite).
  5. Policy invariants (Rule R206 zero forbidden labels, zero reflect-mode padding).
"""

from __future__ import annotations

import hashlib
import json
import os
import plistlib
import platform
import shutil
import struct
import subprocess
import sys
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
from omnicodec.neural.entropy import quantize_scales_deterministic
from omnicodec.neural.msillm import OmniMSILLMCodec
from omnicodec.neural.omni_image_v3 import (
    OmniImageV3Codec,
    _encode_binary_mask_rans,
    _encode_gain_map_rans,
)
from omnicodec.neural.photo_prior_msillm import OmniPhotoPriorMSILLM

REPO = Path(__file__).resolve().parents[1]
RUST_DIR = REPO / "runtime" / "rust_decoder"
MACOS_QL_DIR = REPO / "adapters" / "macos_quicklook"
WIN_SHELL_DIR = REPO / "adapters" / "windows_shell"
WEBGPU_DIR = REPO / "adapters" / "webgpu_player"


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
    subprocess.run(["cargo", "build"], cwd=str(RUST_DIR), check=True)
    return RUST_DIR / "target" / "debug" / "omni_decode"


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
  image_v3: c.imageV3,
  audio_chunks_count: c.audioChunks.length,
  video_gops_count: c.videoGops.length,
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


def _build_three_modality_omni_files(tmp_path: Path) -> dict[str, tuple[Path, OmniContainer, list[int]]]:
    """Create real Python-serialized `.omni` containers for Image V3, Audio rANS, and Video DCVC-UF."""
    # 1. Image V3 (.omni with real O3 bitstream + Zstd-compressed ICC_PROFILE + ALPHA_MASK)
    ms = OmniMSILLMCodec()
    pr = OmniPhotoPriorMSILLM(ctx_dim=32, hidden=32)
    v3_codec = OmniImageV3Codec(msillm=ms, photo_prior=pr, use_siglip2=False).eval()
    rng = np.random.default_rng(1234)
    pil_img = Image.fromarray(rng.integers(0, 255, size=(77, 109, 3), dtype=np.uint8), mode="RGB")
    v3_bitstream, v3_meta = v3_codec.compress_pil(pil_img, quality=50)

    icc_blob = (b"DisplayP3-ICC-Profile-Header-" + bytes(range(64))) * 48  # compressible Zstd chunk
    alpha_blob = bytes([255] * 2048 + [128] * 1024 + [0] * 1024)

    img_c = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.IMAGE_PHOTO,
            quality=50,
            width=109,
            height=77,
            original_size_bytes=109 * 77 * 3,
            original_format=".png",
            model_id="omni-image-v3-dual-system-rans",
            extra={"pure_neural_v3": True, "engine": "omni-image-v3", **v3_meta},
        )
    )
    img_c.add_chunk(ChunkType.BASE_SCAFFOLD, v3_bitstream, compress=False)
    img_c.add_chunk(ChunkType.ICC_PROFILE, icc_blob, compress=True)
    img_c.add_chunk(ChunkType.ALPHA_MASK, alpha_blob, compress=True)
    img_path = tmp_path / "sample_image_v3.omni"
    img_c.save(img_path)

    # 2. Audio Stereo chunked rANS (.omni with 4 seekable chunks per stereo channel)
    def _make_channel_chunks(n_chunks: int, t_per_chunk: int) -> bytes:
        out = bytearray(struct.pack(">I", n_chunks))
        for ci in range(n_chunks):
            sub = struct.pack(">BII", 18, t_per_chunk, 512) + bytes([(ci * 17 + k) & 0xFF for k in range(40)])
            out.extend(struct.pack(">I", len(sub)))
            out.extend(sub)
        return bytes(out)

    left_blob = _make_channel_chunks(4, 861)   # ~10s per chunk at 44100 Hz, hop=512
    right_blob = _make_channel_chunks(4, 861)
    audio_blob = left_blob + right_blob
    aud_c = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.AUDIO_MUSIC,
            quality=55,
            sample_rate=44100,
            channels=2,
            duration_ms=40000,
            original_size_bytes=44100 * 40 * 4,
            original_format=".wav",
            model_id="descript/dac_44khz+OmniAudioPrior-rANS",
            extra={
                "codec": "dac_44khz_16k",
                "stereo": True,
                "stereo_layout": "lr",
                "mid_bytes": len(left_blob),
                "entropy_coder": "omni_audio_v2_rans",
                "num_quantizers": 18,
            },
        )
    )
    aud_c.add_chunk(ChunkType.AUDIO_TOKENS, audio_blob, compress=False)
    aud_path = tmp_path / "sample_audio_stereo.omni"
    aud_c.save(aud_path)

    # 3. Video DCVC-UF multi-GOP (.omni with 3 GOPs @ 25 fps, 1s/GOP + embedded audio stream)
    gops = []
    for gi in range(3):
        gops.append(
            {
                "i_frame": img_path.read_bytes(),
                "chunks": [bytes([gi + 1] * (48 + k * 8)) for k in range(3)],
                "resets": [False, False, False],
                "valids": [8, 8, 8],
            }
        )
    vid_payload = msgpack.packb({"ew": 320, "eh": 192, "gops": gops}, use_bin_type=True)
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
            model_id="omni-video-dcvc-uf+omniaudio-v2",
            extra={"codec": "omni_video_dcvc_uf", "gop_size": 25},
        )
    )
    vid_c.add_chunk(ChunkType.VIDEO_BASE_STREAM, vid_payload, compress=False)
    vid_c.add_chunk(ChunkType.VIDEO_AUDIO_STREAM, aud_path.read_bytes(), compress=False)
    vid_path = tmp_path / "sample_video_dcvc.omni"
    vid_c.save(vid_path)

    return {
        "image": (img_path, img_c, [0]),
        "audio": (aud_path, aud_c, [0, 12500, 22000, 35000]),
        "video": (vid_path, vid_c, [0, 400, 1050, 2200]),
    }


def test_binary_container_parity_python_js_rust_all_modalities(tmp_path: Path) -> None:
    """Verify 100% binary parity across Python, Node.js (pure-JS Zstd+MsgPack), and native Rust."""
    assert shutil.which("node") is not None, "Node.js is required for JS container parity test"
    rust_bin = _ensure_rust_binary()
    samples = _build_three_modality_omni_files(tmp_path)

    for modality, (omni_path, py_c, seek_times) in samples.items():
        # Round-trip Python reference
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
            assert js_res["image_v3"]["origW"] == 109
            assert js_res["image_v3"]["origH"] == 77
        elif modality == "audio":
            assert js_res["audio_chunks_count"] == 8  # 4 left + 4 right
            assert [s["subIndex"] for s in js_res["seeks"]] == [0, 1, 2, 3]
        elif modality == "video":
            assert js_res["video_gops_count"] == 3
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

            # Extract every chunk via Rust and verify SHA-256 against Python
            for idx, py_ch in enumerate(py_loaded.chunks):
                out_chunk = tmp_path / f"rust_{modality}_chunk_{idx}.bin"
                subprocess.run(
                    [str(rust_bin), "extract-chunk", str(omni_path), "--index", str(idx), "-o", str(out_chunk)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert _sha256_bytes(out_chunk.read_bytes()) == _sha256_bytes(py_ch.data)

            # Verify identical seek results between JS and Rust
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


def test_bit_exact_rust_constriction_rans_parity_with_python(tmp_path: Path) -> None:
    """Verify Python `constriction` rANS bitstreams decode with 0-symbol error in native Rust."""
    rust_bin = _ensure_rust_binary()
    if rust_bin is None:
        pytest.skip("cargo not installed")

    rng = np.random.default_rng(999)

    # 1. OmniImage-V3 gain_map + binary significance mask inside real .omni container
    oh, ow = 113, 67
    ph = oh + (64 - (oh % 64)) % 64
    pw = ow + (64 - (ow % 64)) % 64
    h16, w16 = ph // 16, pw // 16
    h8, w8 = ph // 8, pw // 8

    gain_idx = rng.integers(0, 8, size=(h16, w16), dtype=np.int64)
    mask_np = rng.random(size=(h8, w8)) < 0.28
    g_bytes = _encode_gain_map_rans(gain_idx)
    m_bytes = _encode_binary_mask_rans(mask_np)

    v3_blob = b"O3" + struct.pack(">HHIIIII", oh, ow, len(g_bytes), 0, 0, len(m_bytes), 0) + g_bytes + m_bytes
    c = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.IMAGE_PHOTO,
            quality=50,
            width=ow,
            height=oh,
            model_id="omni-image-v3-dual-system-rans",
        )
    )
    c.add_chunk(ChunkType.BASE_SCAFFOLD, v3_blob, compress=False)
    omni_p = tmp_path / "v3_rans_parity.omni"
    c.save(omni_p)

    proc = subprocess.run(
        [str(rust_bin), "decode-v3-masks", str(omni_p), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    dec = json.loads(proc.stdout)
    assert dec["gain_idx"] == gain_idx.ravel().tolist()
    assert dec["res8_mask"] == mask_np.ravel().tolist()

    # 2. QuantizedGaussian(-63, 63) bit-exact rANS parity
    syms = rng.integers(-63, 64, size=512, dtype=np.int32)
    means = (rng.integers(-32, 33, size=512) / 16.0).astype(np.float64)
    raw_scales = torch.from_numpy(rng.uniform(0.15, 18.0, size=(1, 512)).astype(np.float32))
    stds = quantize_scales_deterministic(raw_scales)

    coder = constriction.stream.stack.AnsCoder()
    model = constriction.stream.model.QuantizedGaussian(-63, 63)
    coder.encode_reverse(syms, model, means, stds)
    blob_path = tmp_path / "qg.rans"
    blob_path.write_bytes(coder.get_compressed().tobytes())
    params_path = tmp_path / "qg_params.json"
    params_path.write_text(
        json.dumps({"means": means.tolist(), "stds": stds.tolist()}),
        encoding="utf-8",
    )

    g_proc = subprocess.run(
        [
            str(rust_bin),
            "rans-decode-gaussian",
            "--blob",
            str(blob_path),
            "--min",
            "-63",
            "--max",
            "63",
            "--params-json",
            str(params_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    g_out = json.loads(g_proc.stdout)
    assert g_out["symbols"] == syms.tolist()


def test_onnx_export_fp16_int8_webgpu_coreml_and_rust_ort_inference(tmp_path: Path) -> None:
    """Export all 3 modality decoders, validate parity & INT8 quantization, and run Rust ORT inference."""
    export_dir = tmp_path / "exported_runtime"
    manifest_path = export_all_decoders(
        export_dir,
        modalities=("image", "audio", "video"),
        lightweight=True,
        frozen_tag="omni-runtime-test-v2.0.0",
    )
    assert manifest_path.exists()

    summary = verify_runtime_manifest(manifest_path)
    assert summary["valid"] is True
    assert summary["frozen_release_tag"] == "omni-runtime-test-v2.0.0"
    assert summary["models_count"] == 5
    assert summary["artifacts_verified"] == 30

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["zero_vlm_decode_verified"] is True

    expected_formats = {
        "onnx_fp32",
        "onnx_fp16",
        "onnx_webgpu",
        "onnx_int8_dynamic",
        "onnx_int8_static",
    }
    for name in (
        "image_base_decoder",
        "image_res8_decoder",
        "image_res8_prior",
        "audio_dac_decoder",
        "video_dcvc_uf_decoder",
    ):
        entry = manifest["models"][name]
        assert entry["requires_vlm_on_decode"] is False
        by_fmt = {a["format"]: a for a in entry["artifacts"]}
        assert expected_formats.issubset(by_fmt.keys())
        assert ("coreml_mlpackage" in by_fmt) or ("coreml_mlprogram_spec" in by_fmt)

        # Strict FP32 & FP16 numerical parity bounds
        assert by_fmt["onnx_fp32"]["parity"]["max_abs_diff"] < 1e-4
        assert by_fmt["onnx_fp32"]["parity"]["psnr_db"] >= 90.0
        assert by_fmt["onnx_fp16"]["parity"]["psnr_db"] >= 50.0
        # Real size reduction on FP16 & INT8 relative to FP32
        assert by_fmt["onnx_fp16"]["size_bytes"] < by_fmt["onnx_fp32"]["size_bytes"]
        assert by_fmt["onnx_int8_dynamic"]["size_bytes"] < by_fmt["onnx_fp32"]["size_bytes"]

    # Live Rust -> ONNX Runtime C-API dynamic inference parity against Python ORT!
    rust_bin = _ensure_rust_binary()
    if rust_bin is not None:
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

    # Verify manifest catches tampered artifact SHA-256
    tamper_target = export_dir / "audio_dac_decoder" / "audio_dac_decoder.fp32.onnx"
    orig_bytes = tamper_target.read_bytes()
    tamper_target.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_runtime_manifest(manifest_path)


def test_rust_cargo_unit_tests_and_c_header_compile() -> None:
    """Verify Rust crate unit tests pass and C-ABI header compiles cleanly under C11 & C++17."""
    if shutil.which("cargo") is not None:
        subprocess.run(["cargo", "test"], cwd=str(RUST_DIR), check=True)
    header = RUST_DIR / "include" / "omni_runtime.h"
    assert header.exists()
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


def test_macos_quicklook_windows_shell_and_webgpu_adapters() -> None:
    """Validate Info.plist, Swift QuickLook extension, Windows CMake/COM/PS1, and WebGPU MV3 extension."""
    # 1. macOS QuickLook Info.plist & ThumbnailInfo.plist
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


def test_phase2_policy_invariants() -> None:
    """Enforce Rule R206 (zero forbidden option labels) and zero reflect padding across all Phase 2 files."""
    forbidden_phrase_space = ("option" + " b").lower()
    forbidden_phrase_dash = ("option" + "-b").lower()
    reflect_dq = 'mode="re' + 'flect"'
    reflect_sq = "mode='re" + "flect'"

    scan_roots = [
        REPO / "omnicodec" / "export",
        RUST_DIR / "src",
        RUST_DIR / "include",
        RUST_DIR / "Cargo.toml",
        MACOS_QL_DIR,
        WIN_SHELL_DIR,
        WEBGPU_DIR,
        Path(__file__),
    ]

    files_checked = 0
    for root in scan_roots:
        paths = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
        for p in paths:
            if "target" in p.parts or "__pycache__" in p.parts:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            low = txt.lower()
            assert forbidden_phrase_space not in low, f"Forbidden phrase in {p}"
            assert forbidden_phrase_dash not in low, f"Forbidden hyphenated phrase in {p}"
            assert reflect_dq not in txt and reflect_sq not in txt, f"Forbidden reflect padding in {p}"
            files_checked += 1

    assert files_checked >= 20
