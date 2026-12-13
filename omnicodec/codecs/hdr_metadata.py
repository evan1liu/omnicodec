"""Systemic Video Color-Space, Range, HDR10/HDR10+, HLG, AMVE & Dolby Vision 8.4 Metadata Helpers."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import msgpack

from omnicodec.codecs.mp4_hdr_boxes import (
    extract_mp4_hdr_boxes,
    extract_mp4_hevc_display_order_hdr,
    inject_mp4_hdr_boxes,
    is_hdr10plus_sei,
    is_static_hdr_prefix_sei,
)


def ffmpeg_swscale_matrix(color_space: str) -> str:
    cs = (color_space or "").lower().strip()
    if "2020" in cs:
        return "bt2020"
    if cs in {"smpte170m", "bt470bg", "fcc", "bt601"}:
        return "bt601"
    return "smpte240m" if cs == "smpte240m" else "bt709"


def ffmpeg_swscale_range(color_range: str) -> str:
    return "full" if (color_range or "").lower().strip() in {"pc", "full", "jpeg"} else "tv"


def ffmpeg_mux_range(color_range: str) -> str:
    return "pc" if ffmpeg_swscale_range(color_range) == "full" else "tv"


def probe_video_color_info(video_path: Path) -> dict[str, Any]:
    """Probe complete SDR/HDR color metadata (matrix, primaries, transfer, range, Dolby Vision/HDR10/AMVE)."""
    info: dict[str, Any] = {
        "pix_fmt": "yuv420p", "codec_name": "", "color_range": "tv",
        "color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709",
        "is_hdr": False, "is_dovi": False,
    }
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,width,height,pix_fmt,color_range,color_space,color_primaries,color_transfer:stream_side_data",
                "-of", "json", str(video_path),
            ],
            text=True, timeout=10,
        )
        st = (json.loads(out).get("streams") or [{}])[0]
        pf, codec = str(st.get("pix_fmt") or "yuv420p"), str(st.get("codec_name") or "").lower()
        cr, cs = str(st.get("color_range") or "").lower(), str(st.get("color_space") or "").lower()
        cp, ct = str(st.get("color_primaries") or "").lower(), str(st.get("color_transfer") or "").lower()
        w, h = int(st.get("width") or 0), int(st.get("height") or 0)
        has_dovi = any("DOVI" in str(sd.get("side_data_type") or "") for sd in (st.get("side_data_list") or []))
        is_hdr = ("10" in pf or "12" in pf) or ct in {"arib-std-b67", "smpte2084"} or cp == "bt2020" or cs.startswith("bt2020") or has_dovi
        info.update({"pix_fmt": pf, "codec_name": codec, "color_range": cr if cr in {"tv", "pc"} else "tv"})
        if is_hdr:
            info["color_space"] = cs if cs and cs != "unknown" else "bt2020nc"
            info["color_primaries"] = cp if cp and cp != "unknown" else "bt2020"
            info["color_transfer"] = ct if ct and ct != "unknown" else "arib-std-b67"
        else:
            def_cs = "bt709" if max(w, h) >= 720 or max(w, h) == 0 else "smpte170m"
            info["color_space"] = cs if cs and cs != "unknown" else def_cs
            info["color_primaries"] = cp if cp and cp != "unknown" else ("bt709" if "709" in info["color_space"] else "smpte170m")
            info["color_transfer"] = ct if ct and ct != "unknown" else "bt709"
        info["is_hdr"], info["is_dovi"] = bool(is_hdr), bool(has_dovi)
    except Exception:
        pass
    boxes, _, _ = extract_mp4_hdr_boxes(video_path)
    if "dvvC" in boxes or "dvcC" in boxes:
        info["is_hdr"] = info["is_dovi"] = True
    if boxes:
        info["hdr_box_names"] = sorted(boxes.keys())
    return info


def _find_annexb_nals(data: bytes) -> list[tuple[int, int, int]]:
    starts, pos, n = [], 0, len(data)
    while (idx := data.find(b"\x00\x00\x01", pos)) >= 0:
        starts.append((idx - 1 if idx > 0 and data[idx - 1] == 0 else idx, idx + 3))
        pos = idx + 3
    return [(s, ns, ne) for k, (s, ns) in enumerate(starts) if ns < (ne := starts[k + 1][0] if k + 1 < len(starts) else n)]


def _extract_annexb_fallback_hdr(video_path: Path) -> tuple[list[bytes], list[bytes | None], list[bytes | None]]:
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(video_path), "-c:v", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    data = proc.stdout.read()
    proc.stdout.close()
    proc.wait()
    prefix_by_t: dict[int, bytes] = {}
    rpus, h10ps, in_vcl, cur_rpu, cur_h = [], [], False, None, None
    for _, ns, ne in _find_annexb_nals(data):
        nal, nt = data[ns:ne], (data[ns] >> 1) & 0x3F
        if nt == 62:
            cur_rpu = nal
        elif nt == 39:
            if is_static_hdr_prefix_sei(nal) and nal[2] not in prefix_by_t:
                prefix_by_t[nal[2]] = nal
            elif is_hdr10plus_sei(nal):
                cur_h = nal
        elif nt <= 21 and len(nal) > 2 and (nal[2] & 0x80):
            if in_vcl:
                rpus.append(cur_rpu)
                h10ps.append(cur_h)
                cur_rpu = cur_h = None
            in_vcl = True
    if in_vcl:
        rpus.append(cur_rpu)
        h10ps.append(cur_h)
    return [prefix_by_t[k] for k in sorted(prefix_by_t)], rpus, h10ps


def extract_video_hdr_payload(video_path: Path, color_meta: dict[str, Any]) -> bytes | None:
    if not color_meta.get("is_hdr"):
        return None
    stsd_boxes, nal_len_size, hvcc_seis = extract_mp4_hdr_boxes(video_path)
    prefix_seis, dovi_rpus, hdr10p_seis = list(hvcc_seis), [], []
    if str(color_meta.get("codec_name") or "").lower() in {"hevc", "h265"}:
        try:
            mp4_seis, dovi_rpus, hdr10p_seis = extract_mp4_hevc_display_order_hdr(video_path, nal_len_size)
            seen = {s[2] for s in prefix_seis if len(s) > 2}
            prefix_seis.extend(s for s in mp4_seis if len(s) > 2 and s[2] not in seen)
        except Exception:
            pass
        if not any(dovi_rpus) and not any(hdr10p_seis) and not prefix_seis:
            try:
                prefix_seis, dovi_rpus, hdr10p_seis = _extract_annexb_fallback_hdr(video_path)
            except Exception:
                pass
    has_rpu, has_h10p = any(dovi_rpus), any(hdr10p_seis)
    if not stsd_boxes and not prefix_seis and not has_rpu and not has_h10p:
        return None
    return msgpack.packb(
        {"v": 1, "stsd_boxes": stsd_boxes, "prefix_seis": prefix_seis, "dovi_rpus": [x or b"" for x in dovi_rpus] if has_rpu else [], "hdr10p_seis": [x or b"" for x in hdr10p_seis] if has_h10p else []},
        use_bin_type=True,
    )


def unpack_video_hdr_payload(blob: bytes | None) -> dict[str, Any] | None:
    try:
        rec = msgpack.unpackb(blob, raw=False) if blob else None
        return rec if isinstance(rec, dict) else None
    except Exception:
        return None


def needs_hevc_nal_injection(hdr_payload: dict[str, Any] | None) -> bool:
    return bool(hdr_payload and (hdr_payload.get("prefix_seis") or hdr_payload.get("dovi_rpus") or hdr_payload.get("hdr10p_seis")))


def inject_hevc_hdr_nals(h265_in: Path, h265_out: Path, hdr_payload: dict[str, Any], frame_offset: int = 0) -> None:
    raw = h265_in.read_bytes()
    p_seis, rpus, h10ps = list(hdr_payload.get("prefix_seis") or []), list(hdr_payload.get("dovi_rpus") or []), list(hdr_payload.get("hdr10p_seis") or [])
    out, fidx, pend = bytearray(), -1, None
    for sc_s, ns, ne in _find_annexb_nals(raw):
        nal, nt = raw[ns:ne], (raw[ns] >> 1) & 0x3F
        first_vcl = nt <= 21 and len(nal) > 2 and (nal[2] & 0x80) != 0
        if (nt in (32, 33, 34, 35, 39) or first_vcl) and pend:
            out.extend(b"\x00\x00\x00\x01" + pend)
            pend = None
        if first_vcl:
            fidx += 1
            si = frame_offset + fidx
            if nt in (19, 20, 21):
                for s in p_seis:
                    out.extend(b"\x00\x00\x00\x01" + s)
            if h10ps and (hs := h10ps[min(max(0, si), len(h10ps) - 1)]):
                out.extend(b"\x00\x00\x00\x01" + hs)
            if rpus and (rp := rpus[min(max(0, si), len(rpus) - 1)]):
                pend = rp
        out.extend(raw[sc_s:ne])
    if pend:
        out.extend(b"\x00\x00\x00\x01" + pend)
    h265_out.write_bytes(out)


def apply_mp4_hdr_boxes(mp4_path: Path, hdr_payload: dict[str, Any] | None) -> None:
    if hdr_payload and hdr_payload.get("stsd_boxes"):
        inject_mp4_hdr_boxes(mp4_path, hdr_payload["stsd_boxes"])
