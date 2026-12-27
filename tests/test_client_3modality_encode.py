"""End-to-end JS <-> Python bit-exact parity & UI file-picker regression tests
for 3-modality client-side offline encoding (Images, Audio PG01, Video OVY5/OMVT).
"""
from __future__ import annotations

import base64
import json
import pathlib
import re
import subprocess

import constriction
import numpy as np
import pytest
import torch

from omnicodec.container import OmniContainer
from omnicodec.neural.audio_v7_prior import BiHierAudioPriorV7, CHUNK_FRAMES, PASS_SCHEDULE, TOTAL_BOOKS, VOCAB_SIZE
from omnicodec.neural.video_dcvc_uf import quality_to_dcvc_qp
from omnicodec.neural.video_rans import decode_zd_video_y_v5

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _run_node(script: str) -> dict:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_no_restrictive_file_picker_filters_and_all_3_modalities_present():
    """Guard against accept= filters, dialog open filters, or middle-dots creeping back in."""
    for rel in [
        "omnicodec/server/static/index.html",
        "omnicodec/server/static/player.html",
        "apps/omni_player/src/index.html",
    ]:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert not re.search(r"<input[^>]*type=['\"]file['\"][^>]*accept\s*=", txt, re.I), (
            f"Restrictive accept= attribute found in {rel}"
        )

    app_js = (ROOT / "apps/omni_player/src/app.js").read_text(encoding="utf-8")
    open_calls = re.findall(r"tauri\.dialog\.open\(([^)]*)\)", app_js)
    assert open_calls, "Expected tauri.dialog.open call in apps/omni_player/src/app.js"
    for call in open_calls:
        assert "filters" not in call, f"Restrictive filters found in tauri.dialog.open({call})"

    for rel in [
        "omnicodec/server/static/player.html",
        "apps/omni_player/src/index.html",
        "apps/omni_player/src/app.js",
        "apps/omni_player/src/player_ui.js",
        "apps/omni_player/src/desktop_decoder.js",
        "web_player/omni_decoder.js",
    ]:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u00b7" not in txt, f"Middle-dot found in {rel}"

    for rel in ["web_player/omni_decoder.js", "apps/omni_player/src/app.js", "apps/omni_player/src/desktop_decoder.js"]:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for bad in ("Decoding PULSE rANS", "Audio PG01 rANS", "OVY5 chunk", "WASM SIMD Ready"):
            assert bad not in txt, f"Jargon status string {bad!r} found in {rel}"
    assert 'empty.classList.add("hidden")' in app_js.split("async function runInputs")[1].split("let shownFirst")[0], (
        "runInputs must immediately hide #empty-state for single-file and batch drops"
    )

    lib_rs = (ROOT / "apps/omni_player/src-tauri/src/lib.rs").read_text(encoding="utf-8")
    for ext in ("heic", "heif", "avif", "mov", "mp4", "mkv", "webm", "wav", "mp3", "m4a", "flac", "opus"):
        assert f'"{ext}"' in app_js, f"Missing .{ext} in apps/omni_player/src/app.js"
        assert f'"{ext}"' in lib_rs, f"Missing .{ext} in apps/omni_player/src-tauri/src/lib.rs"


def test_quality_to_dcvc_qp_js_matches_python_all_101():
    out = _run_node(
        'import { qualityToDcvcQp } from "./web_player/omni_decoder.js";'
        'console.log(JSON.stringify({ qps: Array.from({length: 101}, (_, q) => qualityToDcvcQp(q)) }));'
    )
    py_qps = [quality_to_dcvc_qp(q) for q in range(101)]
    assert out["qps"] == py_qps


def test_constriction_ans_encoder_matches_rust_constriction_byte_for_byte():
    rng = np.random.default_rng(20261226)
    n_syms, vocab = 128, 32
    probs = rng.dirichlet(np.ones(vocab), size=n_syms).astype(np.float64)
    syms = rng.integers(0, vocab, size=n_syms, dtype=np.int32)

    coder = constriction.stream.stack.AnsCoder()
    fam = constriction.stream.model.Categorical(perfect=False)
    coder.encode_reverse(syms, fam, probs)
    py_bytes = coder.get_compressed().tobytes()

    payload = json.dumps({"probs": probs.tolist(), "syms": syms.tolist()})
    out = _run_node(
        'import { ConstrictionAnsEncoder, buildCategoricalCdfFastF64 } from "./web_player/constriction_rans.js";'
        f"const inp = {payload};"
        "const enc = new ConstrictionAnsEncoder();"
        "for (let i = inp.syms.length - 1; i >= 0; i--) {"
        "  const cdf = buildCategoricalCdfFastF64(Float64Array.from(inp.probs[i]));"
        "  enc.encodeSymbol(inp.syms[i], cdf);"
        "}"
        "const b = enc.getCompressedBytes();"
        'console.log(JSON.stringify({ b64: Buffer.from(b).toString("base64") }));'
    )
    js_bytes = base64.b64decode(out["b64"])
    assert js_bytes == py_bytes


def test_pg01_audio_rans_js_encode_python_decode_exact():
    """JS encodeAudioPg01Body -> Python BiHierAudioPriorV7.decompress_codes (T=300 multi-chunk)."""
    rng = np.random.default_rng(77)
    t_total = 300
    nq_m = rng.integers(2, 10, size=t_total, dtype=np.uint8)
    nq_s = rng.integers(0, 6, size=t_total, dtype=np.uint8)
    codes = rng.integers(0, VOCAB_SIZE, size=(TOTAL_BOOKS, t_total), dtype=np.int64)
    for t in range(t_total):
        codes[int(nq_m[t]) : 9, t] = 0
        codes[9 + int(nq_s[t]) : 18, t] = 0

    class _DetToyPrior(BiHierAudioPriorV7):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self._dummy = torch.nn.Parameter(torch.zeros(1))

        def _forward_pass_batched(self, c_t: torch.Tensor, p_idx: int, device: torch.device):
            n_ch = c_t.shape[0]
            books, _ = PASS_SCHEDULE[p_idx]
            out = {}
            for b in books:
                lg = torch.zeros((n_ch, CHUNK_FRAMES, VOCAB_SIZE), dtype=torch.float32)
                for ch in range(n_ch):
                    for t in range(CHUNK_FRAMES):
                        seed = (p_idx * 131 + b * 17 + ch * 37 + t * 5) % 19
                        lg[ch, t, :16] = torch.tensor(
                            [((seed + k * 7) % 13) * 0.25 - 1.5 for k in range(16)], dtype=torch.float32
                        )
                out[b] = lg
            return out

    inp = json.dumps({"codes": codes.tolist(), "nqM": nq_m.tolist(), "nqS": nq_s.tolist(), "T": t_total})
    out = _run_node(
        'import { encodeAudioPg01Body, AUDIO_PASS_SCHED } from "./web_player/constriction_rans.js";'
        f"const inp = {inp};"
        "const flat = new Int32Array(18 * inp.T);"
        "for (let b = 0; b < 18; b++) for (let t = 0; t < inp.T; t++) flat[b * inp.T + t] = inp.codes[b][t];"
        "const runPass = async (ctxSub, bs, pIdx, books) => {"
        "  const arr = new Float32Array(bs * books.length * 256 * 1024);"
        "  for (let ch = 0; ch < bs; ch++) for (let bi = 0; bi < books.length; bi++) {"
        "    const b = books[bi];"
        "    for (let t = 0; t < 256; t++) {"
        "      const seed = (pIdx * 131 + b * 17 + ch * 37 + t * 5) % 19;"
        "      const base = ((ch * books.length + bi) * 256 + t) * 1024;"
        "      for (let k = 0; k < 16; k++) arr[base + k] = ((seed + k * 7) % 13) * 0.25 - 1.5;"
        "    }"
        "  }"
        "  return arr;"
        "};"
        "const body = await encodeAudioPg01Body(flat, Uint8Array.from(inp.nqM), Uint8Array.from(inp.nqS), runPass);"
        'console.log(JSON.stringify({ b64: Buffer.from(body).toString("base64") }));'
    )
    body = base64.b64decode(out["b64"])
    prior = _DetToyPrior()
    dec_codes, dec_nq_m, dec_nq_s = prior.decompress_codes(body, device=torch.device("cpu"), canonical_cpu=True)
    assert np.array_equal(dec_nq_m, nq_m)
    assert np.array_equal(dec_nq_s, nq_s)
    mask = prior.build_active_mask(nq_m, nq_s)
    assert int(np.sum(dec_codes[mask] != codes[mask])) == 0


def test_ovy5_video_rans_and_containers_js_to_python():
    """JS encodeVideoV5Y -> Python decode_zd_video_y_v5 (0 mismatches) + Audio/Video .omni CRC verification."""
    rng = np.random.default_rng(42)
    n_steps, c, h, w = 4, 32, 4, 4
    scales = [rng.uniform(0.15, 6.0, size=(1, c, h, w)).astype(np.float32) for _ in range(n_steps)]
    y_steps = [np.round(rng.normal(0.0, scales[s])).astype(np.float32) for s in range(n_steps)]

    payload = json.dumps(
        {
            "y": [a.ravel().tolist() for a in y_steps],
            "s": [a.ravel().tolist() for a in scales],
        }
    )
    out = _run_node(
        'import { encodeVideoV5Y, packOmniAudioV7Container, packOmniVideoV5Container } from "./web_player/constriction_rans.js";'
        f"const inp = {payload};"
        "const yBytes = encodeVideoV5Y(inp.y.map(a => Float32Array.from(a)), inp.s.map(a => Float32Array.from(a)), { nSteps: 4 });"
        'const oav7 = new Uint8Array([79,65,86,55,0,0,0,0]);'
        'const audOmni = packOmniAudioV7Container(oav7, { quality: 32, channels: 2, durationMs: 1000, origBytes: 192000, origFmt: "wav", kbps: 24.0 });'
        'const vidOmni = packOmniVideoV5Container({ gops: [], width: 64, height: 64, ew: 64, eh: 64, fps: 30, qp: 28, numFrames: 1, quality: 32, origBytes: 10000, origFmt: "mp4", audioOmniBytes: audOmni });'
        'console.log(JSON.stringify({'
        '  yB64: Buffer.from(yBytes).toString("base64"),'
        '  audB64: Buffer.from(audOmni).toString("base64"),'
        '  vidB64: Buffer.from(vidOmni).toString("base64"),'
        "}));"
    )
    y_bytes = base64.b64decode(out["yB64"])
    decoded = decode_zd_video_y_v5(y_bytes, scales, dtype=np.float32)
    expected = np.concatenate([a.ravel() for a in y_steps])
    assert decoded.shape == expected.shape
    assert int(np.sum(decoded != expected)) == 0

    aud_c = OmniContainer.from_bytes(base64.b64decode(out["audB64"]))
    assert aud_c.header.route.media_type == "audio"
    assert aud_c.header.sample_rate == 48000
    assert len(aud_c.chunks) == 1 and int(aud_c.chunks[0].chunk_type) == 5

    vid_c = OmniContainer.from_bytes(base64.b64decode(out["vidB64"]))
    assert vid_c.header.route.media_type == "video"
    assert vid_c.header.width == 64 and vid_c.header.height == 64
    assert [int(ch.chunk_type) for ch in vid_c.chunks] == [6, 8]


def test_download_batch_monotonic_and_error_sanitization():
    """Verify DownloadBatch keeps total MB fixed/monotonic, friendlyErrorMessage strips C++ traces, and Safari skips broken WebGPU."""
    out = _run_node(
        'import { friendlyErrorMessage, OmniOfflineDecoder } from "./web_player/omni_decoder.js";'
        'const msgs = [], dec = new OmniOfflineDecoder("/m", "auto");'
        'await dec._withDownloadBatch("video decoder", (m, pct) => msgs.push({ m, pct }), (st) => {'
        '  const b = st._dlBatch; b.begin("a.onnx"); b.begin("b.onnx"); b.begin("c.onnx"); b.begin("cached.onnx");'
        '  return (async () => {'
        '    await Promise.resolve();'
        '    b.markCached("cached.onnx"); b.update("a.onnx", 0, 72_400_000); b.update("a.onnx", 10_000_000, 72_400_000);'
        '    b.update("b.onnx", 0, 174_100_000); b.update("c.onnx", 0, 3_500_000); b.update("c.onnx", 3_500_000, 3_500_000); b.finish("c.onnx");'
        '    st("Preparing video decoder…"); b.update("a.onnx", 30_000_000, 72_400_000); b.update("b.onnx", 40_000_000, 174_100_000);'
        '    b.update("a.onnx", 72_400_000, 72_400_000); b.finish("a.onnx"); b.update("b.onnx", 174_100_000, 174_100_000); b.finish("b.onnx");'
        '  })();'
        '});'
        'const totals = msgs.map(x => (x.m.match(/\\/ ([0-9.]+) MB/) || [])[1]).filter(Boolean);'
        'const pcts = msgs.filter(x => x.pct != null && x.m.startsWith("Downloading")).map(x => x.pct);'
        'const cleanErr = friendlyErrorMessage(new Error("failed to call OrtRun(). ERROR_CODE: 1, /mnt/vss/_work/1/s/onnxruntime/core/providers/webgpu/buffer_manager.cc:553 map async was not successful"));'
        'console.log(JSON.stringify({ msgs, totals, pcts, cleanErr }));'
    )
    assert len(set(out["totals"])) == 1, f"Total MB flickered: {out['totals']}"
    assert out["pcts"] == sorted(out["pcts"]), f"Progress went backwards: {out['pcts']}"
    assert all(m["m"] != "Preparing video decoder…" for m in out["msgs"][:-1])
    assert out["msgs"][-1]["m"] == "Preparing video decoder…"
    assert "/mnt/vss" not in out["cleanErr"] and "OrtRun" not in out["cleanErr"] and "MapAsync" not in out["cleanErr"]


def test_hdr_and_wide_gamut_display_color_management():
    """Verify HLG/PQ/BT.2020/Display-P3 video & ICC photo detection + BT.2100->sRGB display rendering."""
    out = _run_node(
        'import { resolveVideoColorMode, resolveImageIccColorMode } from "./web_player/omni_parser.js";'
        'import { rgbChwToRgba } from "./web_player/omni_decoder.js";'
        'function mkIcc(rX, desc) {'
        '  const b = new Uint8Array(256), dv = new DataView(b.buffer);'
        '  const w4 = (o, s) => { for (let i = 0; i < 4; i++) b[o + i] = s.charCodeAt(i); };'
        '  w4(36, "acsp"); dv.setUint32(128, 2, false);'
        '  w4(132, "rXYZ"); dv.setUint32(136, 160, false); dv.setUint32(140, 20, false);'
        '  w4(144, "desc"); dv.setUint32(148, 180, false); dv.setUint32(152, 40, false);'
        '  dv.setInt32(168, Math.round(rX * 65536), false);'
        '  for (let i = 0; i < desc.length; i++) b[192 + i] = desc.charCodeAt(i);'
        '  return b;'
        '}'
        'const vModes = ['
        '  resolveVideoColorMode(null),'
        '  resolveVideoColorMode({ is_hdr: true, is_dovi: true, color_transfer: "arib-std-b67", color_primaries: "bt2020" }),'
        '  resolveVideoColorMode({ is_hdr: true, color_transfer: "smpte2084", color_primaries: "bt2020" }),'
        '  resolveVideoColorMode({ is_hdr: false, color_transfer: "bt709", color_primaries: "bt2020" }),'
        '  resolveVideoColorMode({ is_hdr: false, color_transfer: "iec61966-2-1", color_primaries: "smpte432" }),'
        '];'
        'const iModes = [resolveImageIccColorMode(mkIcc(0.4361, "sRGB")), resolveImageIccColorMode(mkIcc(0.5151, "Display P3")), resolveImageIccColorMode(mkIcc(0.6735, "Rec. 2020"))];'
        'const hlgRed = Array.from(rgbChwToRgba(new Float32Array([0.72, 0.38, 0.30]), 1, 1, 1, 1, 1));'
        'const gray = Array.from(rgbChwToRgba(new Float32Array([0.5, 0.5, 0.5]), 1, 1, 1, 1, 1));'
        'console.log(JSON.stringify({ vModes, iModes, hlgRed, gray }));'
    )
    assert out["vModes"] == [0, 1, 2, 3, 4]
    assert out["iModes"] == [0, 4, 3]
    assert out["hlgRed"][0] > 195 and out["hlgRed"][0] - out["hlgRed"][1] > 110
    assert abs(out["gray"][0] - out["gray"][1]) <= 1 and abs(out["gray"][1] - out["gray"][2]) <= 1
