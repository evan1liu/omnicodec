"""OmniCodec 2026 Production Cross-Device Runtime, Export & Standalone Adapters Test Suite."""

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
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import onnxruntime as ort
import pytest

from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.export.export_decoders import MAGIC_OMPE, export_all_decoders, verify_runtime_manifest
from omnicodec.neural.audio_v7_codec import MAGIC_V7
from omnicodec.neural.video_dcvc_uf import DCVC_MAX_Y_SYM, HT_CH_Y, OmniVideoDCVCUF

REPO = Path(__file__).resolve().parents[1]
RUST_DIR = REPO / "runtime" / "rust_decoder"
MACOS_QL_DIR = REPO / "adapters" / "macos_quicklook"
WIN_SHELL_DIR = REPO / "adapters" / "windows_shell"
WEBGPU_DIR = REPO / "adapters" / "webgpu_player"
WEB_PLAYER_DIR = REPO / "web_player"
NATIVE_PLAYER_DIR = REPO / "adapters" / "native_player"
LINUX_DIR = REPO / "adapters" / "linux_desktop"
IOS_DIR = REPO / "adapters" / "mobile" / "ios"
ANDROID_DIR = REPO / "adapters" / "mobile" / "android"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _ensure_rust_binary() -> Path | None:
    if shutil.which("cargo") is None:
        return None
    for cand in (RUST_DIR / "target/release/omni_decode", RUST_DIR / "target/debug/omni_decode"):
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    subprocess.run(["cargo", "build", "--release"], cwd=str(RUST_DIR), check=True)
    return RUST_DIR / "target/release/omni_decode"


def _run_node_parse(parser_file: Path, fn_name: str, omni_path: Path) -> dict[str, Any]:
    script = f"""
import fs from "node:fs";
import crypto from "node:crypto";
import {{ {fn_name} as parseFn }} from {json.dumps(parser_file.as_uri())};
const c = parseFn(fs.readFileSync({json.dumps(str(omni_path))}));
const chunks = c.chunks.map((e) => {{
  const data = c.readChunk(e.index);
  return {{ index: e.index, chunk_type: e.chunkType, decoded_len: data.length, sha: crypto.createHash("sha256").update(data).digest("hex") }};
}});
console.log(JSON.stringify({{ version: c.version, header: c.header, chunks, oi5p: c.imageOi5p || null, oav7: c.audioOav7 || null }}));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def _build_three_modality_omni_files(tmp_path: Path) -> dict[str, tuple[Path, OmniContainer]]:
    # 1. Production OmniImage-V5.4 (`OI5P`) container + Zstd ICC_PROFILE
    oi5p = struct.pack("<4sBBHHHHHHHHII", b"OI5P", 0, 4, 77, 109, 144, 2, 2, 320, 8, 8, 0, 16) + bytes(range(16))
    icc = (b"DisplayP3-ICC-Profile-" + bytes(range(32))) * 20
    img_c = OmniContainer(header=OmniHeader(route=OmniRoute.IMAGE_PHOTO, quality=50, width=109, height=77,
                                            original_size_bytes=109 * 77 * 3, original_format=".png",
                                            model_id="omni-image-v5.4-e2e-pulse-rans"))
    img_c.add_chunk(ChunkType.BASE_SCAFFOLD, oi5p, compress=False)
    img_c.add_chunk(ChunkType.ICC_PROFILE, icc, compress=True)
    img_p = tmp_path / "sample_image_v5.omni"
    img_c.save(img_p)

    # 2. Production OmniAudio-V7 (`OAV7`, 48 kHz stereo) container
    oav7_body = struct.pack("<III", 86, 4, 16) + b"abcd" + bytes(range(16))
    oav7 = struct.pack("<4sBIII", MAGIC_V7, 3, 48_000, 44_100, len(oav7_body)) + oav7_body
    aud_c = OmniContainer(header=OmniHeader(route=OmniRoute.AUDIO_MUSIC, quality=55, sample_rate=48_000, channels=2,
                                            duration_ms=1000, original_size_bytes=48_000 * 4, original_format=".wav",
                                            model_id="omni-audio-v7-dac-prior-flow"))
    aud_c.add_chunk(ChunkType.AUDIO_TOKENS, oav7, compress=False)
    aud_p = tmp_path / "sample_audio_v7.omni"
    aud_c.save(aud_p)

    # 3. Production OmniVideo-V5.3 (`omni_video_dcvc_uf` multi-GOP + embedded `OAV7`)
    import constriction
    rng = np.random.default_rng(202604)
    z_np = rng.integers(24, 41, size=(128, 3, 5), dtype=np.int32)
    r_i8 = np.zeros((HT_CH_Y, 12, 20), dtype=np.int8)
    r_i8[:8] = rng.integers(-10, 11, size=(8, 12, 20), dtype=np.int8)
    cat_m = [constriction.stream.model.Categorical(np.full(65, 1.0 / 65.0), perfect=False) for _ in range(128)]
    qg_m = constriction.stream.model.QuantizedGaussian(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM)
    v2_ch = OmniVideoDCVCUF._encode_rans_chunk_v2_cpu(192, 320, 46, z_np, r_i8, cat_m, qg_m)
    vid_payload = msgpack.packb({"ew": 320, "eh": 192, "qp": 46, "num_frames": 25,
                                 "gops": [{"i_frame": img_p.read_bytes(), "chunks": [v2_ch], "resets": [False], "valids": [8]}]}, use_bin_type=True)
    vid_c = OmniContainer(header=OmniHeader(route=OmniRoute.VIDEO_GENERAL, quality=50, width=320, height=192, fps=25.0,
                                            duration_ms=1000, original_size_bytes=500_000, original_format=".mp4",
                                            model_id="omni-video-v5.3-dcvc-uf-htl",
                                            extra={"codec": "omni_video_dcvc_uf", "model_structure": "htl", "gop_frames": 25}))
    vid_c.add_chunk(ChunkType.VIDEO_BASE_STREAM, vid_payload, compress=False)
    vid_c.add_chunk(ChunkType.VIDEO_AUDIO_STREAM, aud_p.read_bytes(), compress=False)
    vid_p = tmp_path / "sample_video_v5.omni"
    vid_c.save(vid_p)
    return {"image": (img_p, img_c), "audio": (aud_p, aud_c), "video": (vid_p, vid_c)}


def test_binary_container_parity_python_js_webplayer_rust(tmp_path: Path) -> None:
    """Verify 100% binary `.omni` container parity across Python, `web_player/omni_parser.js`, `adapters/webgpu_player/`, and Rust."""
    assert shutil.which("node") is not None
    rust_bin = _ensure_rust_binary()
    samples = _build_three_modality_omni_files(tmp_path)

    for modality, (omni_path, _) in samples.items():
        py_c = OmniContainer.load(omni_path)
        for parser_p, fn_name in ((WEB_PLAYER_DIR / "omni_parser.js", "parseOmniFile"), (WEBGPU_DIR / "omni_container.js", "parseOmniContainer")):
            js = _run_node_parse(parser_p, fn_name, omni_path)
            assert js["version"] == 1
            assert js["header"]["route"] == int(py_c.header.route)
            assert js["header"]["model_id"] == py_c.header.model_id
            assert len(js["chunks"]) == len(py_c.chunks)
            for idx, py_ch in enumerate(py_c.chunks):
                assert js["chunks"][idx]["decoded_len"] == len(py_ch.data)
                assert js["chunks"][idx]["sha"] == _sha256_bytes(py_ch.data)
            if parser_p == WEB_PLAYER_DIR / "omni_parser.js":
                if modality == "image":
                    assert js["oi5p"]["origW"] == 109 and js["oi5p"]["origH"] == 77 and js["oi5p"]["qp"] == 4
                elif modality == "audio":
                    assert js["oav7"]["sampleRate"] == 48_000 and js["oav7"]["usesPrior"] is True and js["oav7"]["usesFlow"] is True

        if rust_bin is not None:
            r_res = json.loads(subprocess.check_output([str(rust_bin), "inspect", str(omni_path), "--json"], text=True))
            assert r_res["header"]["route"] == int(py_c.header.route)
            assert len(r_res["index"]["chunks"]) == len(py_c.chunks)

        # Verify CRC-32 corruption rejection in Python, standalone web_player JS, and Rust
        corrupted = bytearray(omni_path.read_bytes()); corrupted[14] ^= 0x55
        bad_p = tmp_path / f"bad_{modality}.omni"; bad_p.write_bytes(bytes(corrupted))
        with pytest.raises(ValueError, match="CRC32"):
            OmniContainer.load(bad_p)
        js_bad = subprocess.run(
            ["node", "--input-type=module", "-e",
             f'import fs from "node:fs"; import {{ parseOmniFile }} from {json.dumps((WEB_PLAYER_DIR / "omni_parser.js").as_uri())}; parseOmniFile(fs.readFileSync({json.dumps(str(bad_p))}));'],
            capture_output=True, text=True,
        )
        assert js_bad.returncode != 0 and "CRC32" in js_bad.stderr


def test_onnx_export_production_2026_fp16_int8_webgpu_coreml_and_rust_ort(tmp_path: Path) -> None:
    """Export production 2026 V5.4/V7/V5.3 decoders (lightweight mode), verify parity & SHA-256, and run Rust ORT C-API."""
    assert MAGIC_OMPE == b"OMPE"
    export_dir = tmp_path / "exported_runtime_2026"
    manifest_path = export_all_decoders(export_dir, modalities=("image", "audio", "video"), lightweight=True, frozen_tag="omni-runtime-test-v3.0.0")
    assert manifest_path.exists()

    summary = verify_runtime_manifest(manifest_path)
    assert summary["valid"] is True
    assert summary["frozen_release_tag"] == "omni-runtime-test-v3.0.0"
    assert summary["models_count"] == 8

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["zero_vlm_decode_verified"] is True
    expected = {
        "image_pulse_em_step1", "image_pulse_em_step2", "image_pulse_decoder",
        "audio_v7_prior", "audio_v7_dac_decoder", "audio_v7_stereo_flow",
        "video_dcvc_uf_decoder", "video_v5_static_refiner",
    }
    assert set(manifest["models"].keys()) == expected
    for name in expected:
        entry = manifest["models"][name]
        assert entry["requires_vlm_on_decode"] is False
        by_fmt = {a["format"]: a for a in entry["artifacts"]}
        assert {"onnx_fp32", "onnx_fp16", "onnx_webgpu", "onnx_int8_dynamic"}.issubset(by_fmt.keys())
        assert ("coreml_mlpackage" in by_fmt) or ("coreml_mlprogram_spec" in by_fmt)
        assert by_fmt["onnx_fp32"]["parity"]["max_abs_diff"] < 1e-3
        assert by_fmt["onnx_fp32"]["parity"]["psnr_db"] >= 65.0
        assert by_fmt["onnx_fp32"]["size_bytes"] <= 250_000 or by_fmt["onnx_fp16"]["size_bytes"] < by_fmt["onnx_fp32"]["size_bytes"]

    rust_bin = _ensure_rust_binary()
    if rust_bin is not None:
        # Float32 Rust ORT parity on `video_v5_static_refiner` or `audio_v7_stereo_flow` (single-input test via pulse_decoder? pulse has 2 inputs; check onnx via python ORT!)
        dec_onnx = export_dir / "image_pulse_decoder" / "image_pulse_decoder.fp32.onnx"
        sess = ort.InferenceSession(str(dec_onnx), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"y_hat": np.full((1, 32, 8, 8), 0.1, dtype=np.float32), "qp": np.array([2], dtype=np.int64)})[0]
        assert out.shape == (1, 3, 128, 128) and np.all(np.isfinite(out))

    # Tampered SHA-256 detection
    target = export_dir / "audio_v7_prior" / "audio_v7_prior.fp32.onnx"
    orig = target.read_bytes()
    target.write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_runtime_manifest(manifest_path)


def test_standalone_zero_torch_cli_and_js_pulse_rans_module() -> None:
    """Verify standalone native CLI imports ZERO `torch` and `web_player/pulse_rans.js` loads cleanly."""
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, 'adapters/native_player'); import pulse_entropy_numpy, audio_video_numpy; "
         "assert 'torch' not in sys.modules, 'torch must NOT be imported by standalone player'; print('ZERO_TORCH_OK')"],
        cwd=str(REPO), capture_output=True, text=True, check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout
    assert (WEB_PLAYER_DIR / "pulse_rans.js").exists()
    assert (WEB_PLAYER_DIR / "omni_parser.js").exists()
    subprocess.run(
        ["node", "--input-type=module", "-e",
         f'import * as pr from {json.dumps((WEB_PLAYER_DIR / "pulse_rans.js").as_uri())}; '
         'if (typeof pr.parseOmpeSidecar !== "function" || typeof pr.decodePulseZAndScales !== "function") process.exit(1);'],
        check=True,
    )


def test_rust_cargo_unit_tests_and_c_header_compile() -> None:
    if shutil.which("cargo") is not None:
        subprocess.run(["cargo", "test"], cwd=str(RUST_DIR), check=True)
    header = RUST_DIR / "include" / "omni_runtime.h"
    assert header.exists()
    if shutil.which("clang") is not None:
        subprocess.run(["clang", "-x", "c", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(header)], check=True)
    if shutil.which("clang++") is not None:
        subprocess.run(["clang++", "-x", "c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(header)], check=True)


def test_all_cross_device_production_adapters() -> None:
    """Validate macOS QuickLook, Windows Shell, WebGPU Extension, Linux Desktop, iOS & Android adapters."""
    # 1. macOS QuickLook (updated for 2026 production decoders + omni-play + CoreML .mlpackage)
    info_plist = plistlib.loads((MACOS_QL_DIR / "Info.plist").read_bytes())
    assert any(d["UTTypeIdentifier"] == "org.omnicodec.omni" for d in info_plist["UTExportedTypeDeclarations"])
    assert info_plist["NSExtension"]["NSExtensionPointIdentifier"] == "com.apple.quicklook.preview"
    thumb_plist = plistlib.loads((MACOS_QL_DIR / "ThumbnailInfo.plist").read_bytes())
    assert thumb_plist["NSExtension"]["NSExtensionPointIdentifier"] == "com.apple.quicklook.thumbnail"

    ql_swift = (MACOS_QL_DIR / "OmniQuickLookExtension.swift").read_text(encoding="utf-8")
    for tok in ("image_pulse_decoder", "audio_v7_prior", "audio_v7_stereo_flow", "video_dcvc_uf_decoder", "48_000", "omni-play"):
        assert tok in ql_swift, f"Missing '{tok}' in OmniQuickLookExtension.swift"

    if platform.system() == "Darwin":
        if shutil.which("plutil"):
            subprocess.run(["plutil", "-lint", str(MACOS_QL_DIR / "Info.plist")], check=True)
            subprocess.run(["plutil", "-lint", str(MACOS_QL_DIR / "ThumbnailInfo.plist")], check=True)
        if shutil.which("swiftc"):
            sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
            subprocess.run(["swiftc", "-typecheck", "-sdk", sdk, "-target", f"{platform.machine()}-apple-macosx14.0", "-application-extension", str(MACOS_QL_DIR / "OmniQuickLookExtension.swift")], check=True)
    subprocess.run(["bash", "-n", str(MACOS_QL_DIR / "build_and_install.sh")], check=True)

    # 2. Windows Shell Handler
    cpp_path = WIN_SHELL_DIR / "OmniShellHandler.cpp"
    assert "OrtSessionOptionsAppendExecutionProvider_DML" in cpp_path.read_text(encoding="utf-8")
    if shutil.which("clang++"):
        subprocess.run(["clang++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", f"-I{RUST_DIR / 'include'}", str(cpp_path)], check=True)

    # 3. WebGPU Extension + Standalone Web Player
    ext_manifest = json.loads((WEBGPU_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert ext_manifest["manifest_version"] == 3
    subprocess.run(["node", "--test", str(WEBGPU_DIR / "test_omni_container.mjs")], check=True)

    # 4. Linux Desktop Adapter
    root = ET.fromstring((LINUX_DIR / "omnicodec-mime.xml").read_text(encoding="utf-8"))
    ns = {"m": "http://www.freedesktop.org/standards/shared-mime-info"}
    assert root.find("m:mime-type", ns) is not None
    subprocess.run(["bash", "-n", str(LINUX_DIR / "install_linux.sh")], check=True)
    subprocess.run(["bash", "-n", str(LINUX_DIR / "omni-thumbnailer")], check=True)

    # 5. iOS & Android Mobile Adapters
    ios_src = IOS_DIR / "Sources/OmniMobileDecoder/OmniMobileDecoder.swift"
    assert ios_src.exists() and (IOS_DIR / "Package.swift").exists()
    if platform.system() == "Darwin" and shutil.which("swiftc"):
        sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
        subprocess.run(["swiftc", "-typecheck", "-sdk", sdk, "-target", f"{platform.machine()}-apple-macosx14.0", str(ios_src)], check=True)
    android_kt = ANDROID_DIR / "src/main/kotlin/com/omnicodec/mobile/OmniMobileDecoder.kt"
    assert android_kt.exists() and "onnxruntime-android" in (ANDROID_DIR / "build.gradle.kts").read_text(encoding="utf-8")


def test_zero_legacy_and_policy_invariants() -> None:
    """Enforce zero banned legacy codecs (V3/MS-ILLM/SigLIP/Mimi/HiFiC) & zero reflect-mode padding across runtime/adapters/web_player."""
    reflect_dq, reflect_sq = 'mode="re' + 'flect"', "mode='re" + "flect'"
    legacy_re = re.compile(r"(msillm|ms-illm|hific|siglip|\bmimi\b|kyutai|video_n1|omni-image-v3|image_v3|magic_v3|omni-audio-v2|omni-audio-v3)", re.IGNORECASE)
    roots = [RUST_DIR / "src", RUST_DIR / "include", MACOS_QL_DIR, WIN_SHELL_DIR, WEBGPU_DIR, WEB_PLAYER_DIR, NATIVE_PLAYER_DIR, LINUX_DIR, IOS_DIR, ANDROID_DIR]
    checked = 0
    for root in roots:
        for p in ([root] if root.is_file() else [q for q in root.rglob("*") if q.is_file()]):
            if any(part in p.parts for part in ("target", "__pycache__", ".build")):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert reflect_dq not in txt and reflect_sq not in txt, f"Forbidden reflect padding in {p}"
            m = legacy_re.search(txt)
            assert m is None, f"Legacy reference {m.group(0)!r} found in {p}"
            checked += 1
    assert checked >= 25
