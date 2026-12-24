#!/usr/bin/env python3
"""Standalone Zero-PyTorch `.omni` CLI Decoder (ONNX Runtime + CoreML EP + NumPy).

Decodes real 2026 production `.omni` files with ZERO `torch` dependency:
  - Images (`OI5P` OmniImage-V5.5 PULSE-L) -> PNG (preserving ICC Profile)
  - Audio  (`OAV7` OmniAudio-V7 DAC-44k + BiHierPrior + 0-6kHz Stereo Flow) -> 48 kHz Stereo WAV
  - Video  (`omni_video_dcvc_uf` OmniVideo-V5.4 DCVC-UF HT-L, opt-in StaticLockRefiner) -> PNG frames / MP4
"""

from __future__ import annotations

import argparse, io, json
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
import zlib
from pathlib import Path
from typing import Any

import constriction
import msgpack
import numpy as np
import onnxruntime as ort
import zstandard as zstd
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from audio_video_numpy import (
    HT_CH_Y,
    HT_CH_Z,
    VideoV5YDecoderNumpy,
    build_dcvc_masks_4x_np,
    decode_audio_v7_ort,
    decode_video_v4_y,
    is_video_v5_y,
    load_omvt_sidecar,
    rgb_to_ycbcr_unshuffle8,
)
from pulse_entropy_numpy import (
    decode_y_part_symbols,
    decode_z_and_scales,
    load_ompe_sidecar,
    parse_oi5p_bitstream,
    unpack_roi_gain,
)

ROUTE_NAMES = {10: "IMAGE_VECTOR", 11: "IMAGE_DOCUMENT_UI", 12: "IMAGE_PHOTO", 13: "IMAGE_ILLUSTRATION", 20: "AUDIO_SPEECH", 21: "AUDIO_MUSIC", 22: "AUDIO_AMBIENT_SFX", 30: "VIDEO_TALKING_HEAD", 31: "VIDEO_SCREEN", 32: "VIDEO_GENERAL", 33: "VIDEO_STATIC_CAM"}
MAX_HEADER_BYTES, MAX_CHUNK_BYTES = 16 * 1024 * 1024, 512 * 1024 * 1024


def _unz_bounded(zdec: zstd.ZstdDecompressor, payload: bytes, max_bytes: int, label: str) -> bytes:
    try: cs = int(getattr(zstd.get_frame_parameters(payload), "content_size", -1))
    except Exception as exc: raise ValueError(f"Invalid Zstd {label}: {exc}") from exc
    if 0 < cs < (1 << 63) and cs > max_bytes: raise ValueError(f"Zstd {label} exceeds max size ({cs} > {max_bytes})")
    out = bytearray()
    try:
        with zdec.stream_reader(payload) as r:
            while chunk := r.read(min(1024 * 1024, max_bytes - len(out) + 1)):
                if len(out) + len(chunk) > max_bytes: raise ValueError(f"Zstd {label} exceeds max size ({max_bytes})")
                out.extend(chunk)
    except zstd.ZstdError as exc: raise ValueError(f"Zstd {label} error: {exc}") from exc
    return bytes(out)


def parse_omni_bytes(raw: bytes) -> dict[str, Any]:
    if len(raw) < 17 or raw[:4] != b"OMNI": raise ValueError("Invalid .omni magic")
    payload_end = len(raw) - 4
    exp_crc, got_crc = struct.unpack(">I", raw[-4:])[0], zlib.crc32(raw[:-4]) & 0xFFFFFFFF
    if exp_crc != got_crc: raise ValueError(f"CRC32 mismatch: expected {exp_crc:#010x}, got {got_crc:#010x}")
    ver, _flags, route, hdr_len = struct.unpack(">BBBI", raw[4:11])
    if ver != 1: raise ValueError(f"Unsupported .omni version {ver}")
    if hdr_len > MAX_HEADER_BYTES or 11 + hdr_len + 2 > payload_end: raise ValueError(f"Invalid or truncated .omni header length ({hdr_len})")
    zdec = zstd.ZstdDecompressor()
    hdr_raw = _unz_bounded(zdec, raw[11 : 11 + hdr_len], MAX_HEADER_BYTES, "header")
    try: header = msgpack.unpackb(hdr_raw, raw=False, max_str_len=MAX_HEADER_BYTES, max_bin_len=MAX_HEADER_BYTES, max_array_len=65536, max_map_len=65536)
    except Exception as exc: raise ValueError(f"Malformed MessagePack header: {exc}") from exc
    if not isinstance(header, dict): raise ValueError("Invalid .omni header: expected map")
    pos = 11 + hdr_len
    (n_chunks,) = struct.unpack(">H", raw[pos : pos + 2]); pos += 2
    if pos + n_chunks * 6 > payload_end: raise ValueError(f"Invalid .omni chunk count ({n_chunks})")
    chunks: dict[int, bytes] = {}; chunk_meta: list[dict[str, Any]] = []
    for idx in range(n_chunks):
        if pos + 6 > payload_end: raise ValueError(f"Truncated chunk #{idx} header")
        ctype, cflag, clen = struct.unpack(">BBI", raw[pos : pos + 6]); pos += 6
        if clen > MAX_CHUNK_BYTES or pos + clen > payload_end or cflag not in (0, 1): raise ValueError(f"Invalid chunk #{idx} length/flag ({clen}, {cflag})")
        blob = raw[pos : pos + clen]; pos += clen
        data = _unz_bounded(zdec, blob, MAX_CHUNK_BYTES, f"chunk #{idx}") if cflag == 1 else blob
        chunks[ctype] = data
        chunk_meta.append({"index": idx, "chunk_type": ctype, "compressed": cflag == 1, "stored_bytes": clen, "decoded_bytes": len(data)})
    media = "image" if 10 <= route < 20 else ("audio" if 20 <= route < 30 else ("video" if 30 <= route < 40 else "unknown"))
    return {"version": ver, "route": route, "route_name": ROUTE_NAMES.get(route, f"ROUTE_{route}"), "media_type": media,
            "crc32": f"{got_crc:08x}", "file_bytes": len(raw), "header": header, "chunks": chunks, "chunk_meta": chunk_meta}


class StandaloneORT:
    def __init__(self, models_dir: Path, precision: str = "fp32", provider: str = "auto") -> None:
        self.root = models_dir.resolve()
        self.precision = precision
        avail = ort.get_available_providers()
        if provider == "coreml": self.providers = [p for p in ("CoreMLExecutionProvider", "CPUExecutionProvider") if p in avail]
        else: self.providers = ["CPUExecutionProvider"]
        self._sess: dict[str, ort.InferenceSession] = {}
        self._ompe: Any = None
        self._omvt: Any = None

    def model_path(self, name: str, precision_override: str | None = None) -> Path:
        prec = precision_override or self.precision
        suffix = "int8_dynamic.onnx" if prec == "int8" else f"{prec}.onnx"
        cand = self.root / name / f"{name}.{suffix}"
        if not cand.exists(): cand = self.root / name / f"{name}.fp32.onnx"
        if not cand.exists(): raise FileNotFoundError(f"Missing exported ONNX decoder: {cand}")
        return cand

    def session(self, name: str, precision_override: str | None = None, cpu_only: bool = False) -> ort.InferenceSession:
        key = f"{name}:{precision_override or self.precision}:{cpu_only}"
        if key not in self._sess:
            p = self.model_path(name, precision_override)
            opts = ort.SessionOptions(); opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if cpu_only: opts.intra_op_num_threads = 1
            provs = ["CPUExecutionProvider"] if cpu_only else self.providers
            self._sess[key] = ort.InferenceSession(str(p), sess_options=opts, providers=provs)
        return self._sess[key]

    def ompe(self) -> Any:
        if self._ompe is None: self._ompe = load_ompe_sidecar(self.root / "pulse_entropy_tables.bin.zst")
        return self._ompe

    def omvt(self) -> tuple[np.ndarray, int]:
        if self._omvt is None: self._omvt = load_omvt_sidecar(self.root / "video_dcvc_uf_tables.bin.zst")
        return self._omvt


def decode_image_oi5p_float01(
    bitstream: bytes, rt: StandaloneORT, *, precision_override: str | None = None, cpu_only: bool = False,
) -> np.ndarray:
    info = parse_oi5p_bitstream(bitstream)
    qp, cz, zh, zw = int(info["qp"]), int(info["cz"]), int(info["zh"]), int(info["zw"])
    yh, yw, oh, ow = int(info["yh"]), int(info["yw"]), int(info["orig_h"]), int(info["orig_w"])
    tables = rt.ompe()
    z_hat, part0, part1, dec = decode_z_and_scales(bytes(info["stream"]), qp, cz, zh, zw, tables)
    qp_arr = np.array([qp], dtype=np.int64)
    common, q_dec, means_0 = rt.session("image_pulse_em_step1", precision_override, cpu_only=cpu_only).run(None, {"z_hat": z_hat, "qp": qp_arr})
    y_sym_0, mask_0 = decode_y_part_symbols(dec, part0, 0, tables)
    y_hat_0 = (y_sym_0 + means_0) * mask_0
    means_1 = rt.session("image_pulse_em_step2", precision_override, cpu_only=cpu_only).run(None, {"y_hat_0": y_hat_0, "common": common, "qp": qp_arr})[0]
    y_sym_1, mask_1 = decode_y_part_symbols(dec, part1, 1, tables)
    y_hat = (y_hat_0 + (y_sym_1 + means_1) * mask_1) * q_dec
    if (int(info["flags"]) & 1) and info["roi_blob"]:
        y_hat = y_hat / unpack_roi_gain(bytes(info["roi_blob"]), yh, yw)
    rgb01 = rt.session("image_pulse_decoder", precision_override, cpu_only=cpu_only).run(None, {"y_hat": y_hat.astype(np.float32), "qp": qp_arr})[0][0, :, :oh, :ow]
    return np.clip(rgb01.transpose(1, 2, 0), 0.0, 1.0).astype(np.float32, copy=False)


def decode_image_oi5p(bitstream: bytes, rt: StandaloneORT) -> np.ndarray:
    rgb01 = decode_image_oi5p_float01(bitstream, rt)
    return np.clip(np.round(rgb01 * 255.0), 0, 255).astype(np.uint8)


def write_wav_16bit(path: Path, wav_2xN: np.ndarray, sr: int, channels: int = 2) -> None:
    ch = 1 if int(channels) == 1 else 2
    arr = (np.mean(wav_2xN, axis=0) if wav_2xN.ndim == 2 else wav_2xN) if ch == 1 else wav_2xN.T
    pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())


def write_wav_stereo_16bit(path: Path, wav_2xN: np.ndarray, sr: int) -> None:
    write_wav_16bit(path, wav_2xN, sr, channels=2)


def _audio_out_channels(header: dict[str, Any]) -> int:
    ex = header.get("extra") if isinstance(header.get("extra"), dict) else {}
    try: return 1 if int(ex.get("orig_channels", header.get("ch", 2)) or 2) == 1 else 2
    except Exception: return 2


def restore_alpha_image(im: Image.Image, alpha_blob: bytes | None) -> Image.Image:
    if not alpha_blob: return im
    alpha = Image.open(io.BytesIO(alpha_blob)).convert("L")
    if alpha.size != im.size: alpha = alpha.resize(im.size, Image.Resampling.LANCZOS)
    rgba = im.convert("RGBA"); rgba.putalpha(alpha); return rgba


def decode_video_standalone(parsed: dict[str, Any], rt: StandaloneORT, out_path: Path | None, frames_dir: Path | None, use_refiner: bool = False) -> dict[str, Any]:
    rec = msgpack.unpackb(parsed["chunks"][6], raw=False)
    ew, eh = int(rec["ew"]), int(rec["eh"])
    fps = float(parsed["header"].get("fps") or 30.0)
    pmfs_all, max_z = rt.omvt()
    cat_cache: dict[int, list[Any]] = {}
    ref_sess = rt.session("video_v5_static_refiner") if (use_refiner and (rt.root / "video_v5_static_refiner").exists()) else None
    qp_norm = np.array([float(parsed["header"].get("extra", {}).get("dcvc_qp", rec.get("qp", 32))) / 63.0], dtype=np.float32)
    has_v5 = any(
        len(blob) >= 13 and is_video_v5_y(blob[13 + struct.unpack(">II", blob[5:13])[0] : 13 + struct.unpack(">II", blob[5:13])[0] + struct.unpack(">II", blob[5:13])[1]])
        for gop in rec["gops"] for blob in (gop.get("chunks") or [])
    )
    v_prec, v_cpu = ("fp32" if has_v5 else None), bool(has_v5)
    if has_v5 and (rt.precision != "fp32" or any(p != "CPUExecutionProvider" for p in rt.providers)):
        print(f"[omni-play] Notice: OVY5 video requires FP32 CPU for zero-drift rANS; overriding precision={rt.precision} providers={rt.providers} -> fp32 CPU.", file=sys.stderr)
    frames_u8: list[np.ndarray] = []
    for gop in rec["gops"]:
        kf_parsed = parse_omni_bytes(gop["i_frame"])
        if has_v5:
            kf_f = decode_image_oi5p_float01(kf_parsed["chunks"][1], rt, precision_override="fp32", cpu_only=True)
            kf_u8 = np.clip(np.round(kf_f * 255.0), 0, 255).astype(np.uint8)
            if kf_u8.shape[:2] != (eh, ew):
                kf_u8 = np.asarray(Image.fromarray(kf_u8, "RGB").resize((ew, eh), Image.Resampling.BILINEAR), dtype=np.uint8)
                kf_f = kf_u8.astype(np.float32) / 255.0
        else:
            kf_u8 = decode_image_oi5p(kf_parsed["chunks"][1], rt)
            if kf_u8.shape[:2] != (eh, ew):
                kf_u8 = np.asarray(Image.fromarray(kf_u8, "RGB").resize((ew, eh), Image.Resampling.BILINEAR), dtype=np.uint8)
            kf_f = kf_u8.astype(np.float32) / 255.0
        frames_u8.append(kf_u8)
        prev_dec = prev_enh = kf_f.transpose(2, 0, 1)[None, :, :, :]
        chunks = gop.get("chunks") or []
        if not chunks: continue
        mem = rt.session("video_dcvc_uf_mem_init", v_prec, cpu_only=v_cpu).run(None, {"ref_feature": rgb_to_ycbcr_unshuffle8(kf_f)})[0]
        for blob, reset_mem, valid in zip(chunks, gop["resets"], gop["valids"]):
            oh, ow, qp_flag, z_len, y_len = struct.unpack(">HHBII", blob[:13])
            qp = int(qp_flag & 0x7F)
            ph, pw = ((oh + 63) // 64) * 64, ((ow + 63) // 64) * 64
            yh, yw, zh, zw = ph // 16, pw // 16, ph // 64, pw // 64
            if qp not in cat_cache:
                cat_cache[qp] = [constriction.stream.model.Categorical(pmfs_all[qp, c], perfect=False) for c in range(HT_CH_Z)]
            dec_z = constriction.stream.stack.AnsCoder(np.frombuffer(blob[13 : 13 + z_len], dtype=np.uint32).copy())
            z_arr = np.empty((HT_CH_Z, zh * zw), dtype=np.int32)
            for c in range(HT_CH_Z): z_arr[c] = dec_z.decode(cat_cache[qp][c], zh * zw) - max_z
            z_hat = z_arr.reshape(1, HT_CH_Z, zh, zw).astype(np.float32)
            y_bytes = blob[13 + z_len : 13 + z_len + y_len]
            qp_a = np.array([qp], dtype=np.int64)
            if is_video_v5_y(y_bytes):
                v5_dec = VideoV5YDecoderNumpy(y_bytes)
                masks = build_dcvc_masks_4x_np(yh, yw)
                q_dec, sc_0, mn_0, cp_red, ctx = rt.session("video_dcvc_uf_prior_v5_common", "fp32", cpu_only=True).run(None, {"z_hat": z_hat, "memory": mem, "qp": qp_a})
                ysf = np.zeros((1, HT_CH_Y, yh, yw), dtype=np.float32)
                m0 = masks[0]
                ysf[m0] = v5_dec.decode_step(sc_0[m0]) + mn_0[m0]
                s_sp = rt.session("video_dcvc_uf_prior_v5_spatial", "fp32", cpu_only=True)
                for si in (1, 2, 3):
                    h = rt.session(f"video_dcvc_uf_prior_v5_adaptor_{si}", "fp32", cpu_only=True).run(None, {"y_so_far": ysf, "cp_red": cp_red})[0]
                    sc_k, mn_k = s_sp.run(None, {"h": h})
                    mk = masks[si]
                    ysf[mk] = v5_dec.decode_step(sc_k[mk]) + mn_k[mk]
                y_hat = ysf * q_dec
            else:
                r_tot = decode_video_v4_y(y_bytes, yh, yw)[None, :, :, :]
                y_hat, ctx = rt.session("video_dcvc_uf_prior", "fp32", cpu_only=True).run(None, {"z_hat": z_hat, "r_tot": r_tot, "memory": mem, "qp": qp_a})
            fr_rgb, next_feat, reset_feat = rt.session("video_dcvc_uf_decoder", v_prec, cpu_only=v_cpu).run(None, {"y_hat": y_hat, "ctx": ctx, "qp": qp_a})
            mem = rt.session("video_dcvc_uf_mem_init", v_prec, cpu_only=v_cpu).run(None, {"ref_feature": reset_feat})[0] if reset_mem else rt.session("video_dcvc_uf_mem_step", v_prec, cpu_only=v_cpu).run(None, {"memory": mem, "ref_feature": next_feat})[0]
            for fi in range(min(int(valid), fr_rgb.shape[1])):
                cur = np.clip(fr_rgb[:, fi, :, :oh, :ow], 0.0, 1.0).astype(np.float32)
                if ref_sess is not None:
                    ph4, pw4 = (4 - oh % 4) % 4, (4 - ow % 4) % 4
                    p4 = lambda a: np.pad(a, ((0, 0), (0, 0), (0, ph4), (0, pw4)), mode="edge") if (ph4 or pw4) else a
                    enh = np.clip(ref_sess.run(None, {"x_dec_t": p4(cur), "x_dec_prev": p4(prev_dec), "x_prev_enh": p4(prev_enh), "qp_norm": qp_norm})[0][:, :, :oh, :ow], 0.0, 1.0)
                    prev_dec, prev_enh = cur, enh; cur = enh
                frames_u8.append(np.clip(np.round(cur[0].transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8))

    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i, fr in enumerate(frames_u8): Image.fromarray(fr, "RGB").save(frames_dir / f"frame_{i:05d}.png")
    if out_path is not None and out_path.suffix.lower() in {".mp4", ".mov"} and shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as td:
            wav_p = None
            if 8 in parsed["chunks"]:
                aud_p = parse_omni_bytes(parsed["chunks"][8])
                w_arr, sr = decode_audio_v7_ort(aud_p["chunks"][5], rt.session("audio_v7_prior", "fp32", cpu_only=True), rt.session("audio_v7_dac_decoder"), rt.session("audio_v7_stereo_flow") if (rt.root / "audio_v7_stereo_flow").exists() else None)
                wav_p = Path(td) / "audio.wav"; write_wav_16bit(wav_p, w_arr, sr, channels=_audio_out_channels(aud_p["header"]))
            cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ew}x{eh}", "-r", f"{fps:.6f}", "-i", "pipe:0"]
            if wav_p: cmd += ["-i", str(wav_p), "-c:a", "aac", "-b:a", "256k"]
            cmd += ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE); assert proc.stdin is not None
            for fr in frames_u8: proc.stdin.write(fr.tobytes())
            proc.stdin.close(); proc.wait()
    return {"frames_decoded": len(frames_u8), "width": ew, "height": eh, "fps": fps}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Standalone zero-PyTorch .omni decoder (ONNX Runtime / CoreML EP).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ins = sub.add_parser("inspect"); p_ins.add_argument("input", type=Path); p_ins.add_argument("--json", action="store_true")
    p_dec = sub.add_parser("decode"); p_dec.add_argument("input", type=Path); p_dec.add_argument("-o", "--output", type=Path, required=True)
    p_dec.add_argument("--models-dir", type=Path, default=_THIS_DIR.parents[1] / "models" / "exported_decoders")
    p_dec.add_argument("--precision", choices=("fp32", "fp16", "int8"), default="fp32")
    p_dec.add_argument("--provider", choices=("auto", "coreml", "cpu"), default="auto")
    p_dec.add_argument("--frames-dir", type=Path, default=None); p_dec.add_argument("--use-refiner", action="store_true"); p_dec.add_argument("--no-refiner", action="store_true")
    args = ap.parse_args(argv)
    parsed = parse_omni_bytes(args.input.read_bytes())
    if args.cmd == "inspect":
        out = {k: v for k, v in parsed.items() if k != "chunks"}
        print(json.dumps(out, indent=2, default=str)); return 0
    t0 = time.perf_counter()
    rt = StandaloneORT(args.models_dir, precision=args.precision, provider=args.provider)
    media = parsed["media_type"]
    if media == "image":
        rgb = decode_image_oi5p(parsed["chunks"][1], rt)
        im = restore_alpha_image(Image.fromarray(rgb, mode="RGB"), parsed["chunks"].get(11))
        if args.output.suffix.lower() in {".jpg", ".jpeg"} and im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.split()[3]); im = bg
        save_kw: dict[str, Any] = {"icc_profile": parsed["chunks"][13]} if 13 in parsed["chunks"] else {}
        args.output.parent.mkdir(parents=True, exist_ok=True); im.save(args.output, **save_kw)
        info: dict[str, Any] = {"width": rgb.shape[1], "height": rgb.shape[0], "has_alpha": bool(parsed["chunks"].get(11))}
    elif media == "audio":
        prior_s = rt.session("audio_v7_prior", "fp32", cpu_only=True) if (parsed["chunks"][5][4] & 1) else None
        flow_s = rt.session("audio_v7_stereo_flow") if ((parsed["chunks"][5][4] & 2) and (rt.root / "audio_v7_stereo_flow").exists()) else None
        wav, sr = decode_audio_v7_ort(parsed["chunks"][5], prior_s, rt.session("audio_v7_dac_decoder"), flow_s)
        out_ch = _audio_out_channels(parsed["header"])
        args.output.parent.mkdir(parents=True, exist_ok=True); write_wav_16bit(args.output, wav, sr, channels=out_ch)
        info = {"sample_rate": sr, "channels": out_ch, "samples": int(wav.shape[1]), "duration_sec": round(wav.shape[1] / sr, 3)}
    else:
        info = decode_video_standalone(parsed, rt, args.output, args.frames_dir, use_refiner=bool(args.use_refiner and not args.no_refiner))
    ms = (time.perf_counter() - t0) * 1000.0
    print(json.dumps({"ok": True, "media_type": media, "output": str(args.output), "precision": args.precision, "providers": rt.providers, "torch_imported": "torch" in sys.modules, "decode_ms": round(ms, 2), **info}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
