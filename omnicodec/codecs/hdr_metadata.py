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
    extract_qt_hdr_metadata,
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


_VALID_FFMPEG_CS = {
    "rgb", "bt709", "fcc", "bt470bg", "smpte170m", "smpte240m", "ycgco",
    "bt2020nc", "bt2020c", "smpte2085", "chroma-derived-nc", "chroma-derived-c", "ictcp",
}
_VALID_FFMPEG_CP = {
    "bt709", "bt470m", "bt470bg", "smpte170m", "smpte240m", "film",
    "bt2020", "smpte428", "smpte431", "smpte432", "jedec-p22",
}
_VALID_FFMPEG_CT = {
    "bt709", "gamma22", "gamma28", "smpte170m", "smpte240m", "linear",
    "log100", "log316", "iec61966-2-4", "bt1361e", "iec61966-2-1",
    "bt2020-10", "bt2020-12", "smpte2084", "smpte428", "arib-std-b67",
}


def sanitize_ffmpeg_color_tags(cm: dict[str, Any] | None) -> tuple[str, str, str]:
    """Return valid ffmpeg (colorspace, color_primaries, color_trc), rejecting 'reserved'/'unknown'."""
    d = cm or {}
    is_hdr = bool(d.get("is_hdr"))
    cs = str(d.get("color_space") or "").lower().strip()
    cp = str(d.get("color_primaries") or "").lower().strip()
    ct = str(d.get("color_transfer") or "").lower().strip()
    if cs not in _VALID_FFMPEG_CS:
        cs = "bt2020nc" if is_hdr else "bt709"
    if cp not in _VALID_FFMPEG_CP:
        cp = "bt2020" if is_hdr else ("bt709" if "709" in cs else "smpte170m")
    if ct not in _VALID_FFMPEG_CT:
        ct = "arib-std-b67" if is_hdr else "bt709"
    return cs, cp, ct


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
            info["color_space"] = cs if cs in _VALID_FFMPEG_CS else "bt2020nc"
            info["color_primaries"] = cp if cp in _VALID_FFMPEG_CP else "bt2020"
            info["color_transfer"] = ct if ct in _VALID_FFMPEG_CT else "arib-std-b67"
        else:
            def_cs = "bt709" if max(w, h) >= 720 or max(w, h) == 0 else "smpte170m"
            info["color_space"] = cs if cs in _VALID_FFMPEG_CS else def_cs
            info["color_primaries"] = cp if cp in _VALID_FFMPEG_CP else ("bt709" if "709" in info["color_space"] else "smpte170m")
            info["color_transfer"] = ct if ct in _VALID_FFMPEG_CT else "bt709"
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
    has_rpu, has_h10p, qt_meta = any(dovi_rpus), any(hdr10p_seis), extract_qt_hdr_metadata(video_path)
    if not stsd_boxes and not prefix_seis and not has_rpu and not has_h10p and not qt_meta:
        return None
    rec: dict[str, Any] = {"v": 1, "stsd_boxes": stsd_boxes, "prefix_seis": prefix_seis, "dovi_rpus": [x or b"" for x in dovi_rpus] if has_rpu else [], "hdr10p_seis": [x or b"" for x in hdr10p_seis] if has_h10p else []}
    if qt_meta:
        rec["qt_meta"] = qt_meta
    return msgpack.packb(rec, use_bin_type=True)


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
        flushed_rpu = False
        if (nt in (32, 33, 34, 35, 39) or first_vcl) and pend:
            out.extend(b"\x00\x00\x00\x01" + pend)
            pend = None
            flushed_rpu = True
        if first_vcl:
            fidx += 1
            si = frame_offset + fidx
            if nt in (19, 20, 21):
                for s in p_seis:
                    out.extend((b"\x00\x00\x01" if flushed_rpu else b"\x00\x00\x00\x01") + s)
                    flushed_rpu = False
            if h10ps and (hs := h10ps[min(max(0, si), len(h10ps) - 1)]):
                out.extend((b"\x00\x00\x01" if flushed_rpu else b"\x00\x00\x00\x01") + hs)
                flushed_rpu = False
            if rpus and (rp := rpus[min(max(0, si), len(rpus) - 1)]):
                pend = rp
        out.extend((b"\x00\x00\x01" + raw[ns:ne]) if flushed_rpu else raw[sc_s:ne])
    if pend:
        out.extend(b"\x00\x00\x00\x01" + pend)
    h265_out.write_bytes(out)


def needs_qt_mov_container(hdr_payload: dict[str, Any] | None) -> bool:
    return bool(hdr_payload and hdr_payload.get("qt_meta"))


def apply_mp4_hdr_boxes(mp4_path: Path, hdr_payload: dict[str, Any] | None) -> None:
    if hdr_payload and (hdr_payload.get("stsd_boxes") or hdr_payload.get("qt_meta")):
        inject_mp4_hdr_boxes(mp4_path, hdr_payload.get("stsd_boxes") or {}, qt_meta=hdr_payload.get("qt_meta"))


def _transpose_by_exif_orient(im: Any, orient: int) -> Any:
    """Apply exact PIL ImageOps.exif_transpose transform for EXIF orientation tags 1..8."""
    from PIL import Image

    ops = {
        2: (Image.Transpose.FLIP_LEFT_RIGHT,),
        3: (Image.Transpose.ROTATE_180,),
        4: (Image.Transpose.FLIP_TOP_BOTTOM,),
        5: (Image.Transpose.TRANSPOSE,),
        6: (Image.Transpose.ROTATE_270,),
        7: (Image.Transpose.TRANSVERSE,),
        8: (Image.Transpose.ROTATE_90,),
    }
    for op in ops.get(int(orient), ()):
        im = im.transpose(op)
    return im


def _read_exif_orientation(exif_seg: bytes) -> int:
    from PIL import Image

    if not exif_seg:
        return 1
    try:
        ex = Image.Exif()
        ex.load(exif_seg)
        return int(ex.get(274, 1) or 1)
    except Exception:
        return 1


def extract_image_hdr_gainmap(path: str | Path) -> bytes | None:
    """Extract Apple/Android/ISO-21496-1 JPEG HDR Gain Map oriented upright to match exif_transpose()."""
    import io, struct
    from PIL import Image
    p = Path(path)
    if not p.exists() or p.suffix.lower() not in {".jpg", ".jpeg"}:
        return None
    raw = p.read_bytes()
    if not raw.startswith(b"\xff\xd8"):
        return None
    pos, eoi, exif_seg, iso_seg, xmp_seg = 2, -1, b"", b"", b""
    while pos + 4 <= len(raw) and raw[pos] == 0xFF:
        m = raw[pos + 1]
        if m == 0xDA:
            eoi = raw.find(b"\xff\xd9\xff\xd8", pos)
            break
        if m in (0xD8, 0xD9, 0x01) or (0xD0 <= m <= 0xD7):
            pos += 2
            continue
        sz = struct.unpack(">H", raw[pos + 2 : pos + 4])[0]
        body = raw[pos + 4 : pos + 2 + sz]
        if m == 0xE1 and body.startswith(b"Exif\x00\x00") and not exif_seg:
            exif_seg = body
        elif m == 0xE1 and b"http://ns.adobe.com/xap" in body[:40] and (b"HDRGainMap" in body or b"hdrgm" in body):
            xmp_seg = body
        elif m == 0xE2 and body.startswith(b"urn:iso:std:iso:ts:21496:-1\x00"):
            iso_seg = body
        pos += 2 + sz
    if eoi < 0:
        return None
    tail = raw[eoi + 2 :]
    if not tail.startswith(b"\xff\xd8") or not any(k in tail[:65536] for k in (b"HDRGainMap", b"hdrgm", b"urn:iso:std:iso:ts:21496:-1")):
        return None
    gm_meta, p2 = [], 2
    while p2 + 4 <= len(tail) and tail[p2] == 0xFF:
        m2 = tail[p2 + 1]
        if m2 == 0xDA:
            break
        if m2 in (0xD8, 0xD9, 0x01) or (0xD0 <= m2 <= 0xD7):
            p2 += 2
            continue
        s2 = struct.unpack(">H", tail[p2 + 2 : p2 + 4])[0]
        b2 = tail[p2 + 4 : p2 + 2 + s2]
        if m2 in (0xE1, 0xE2) and any(k in b2[:64] for k in (b"http://ns.adobe.com/xap", b"urn:iso:std:iso:ts:21496:-1")):
            gm_meta.append((m2, b2))
        p2 += 2 + s2
    src_orient = _read_exif_orientation(exif_seg)
    try:
        gm_im = Image.open(io.BytesIO(tail)).convert("L")
        # Critical: primary RGB pixels are rotated upright by ImageOps.exif_transpose(), so the
        # auxiliary HDR Gain Map MUST undergo the exact same EXIF transform (tags 1..8) to stay aligned!
        if src_orient != 1:
            gm_im = _transpose_by_exif_orient(gm_im, src_orient)
        if max(gm_im.size) > 512:
            sc = 512.0 / float(max(gm_im.size))
            gm_im = gm_im.resize((max(16, int(round(gm_im.width * sc))), max(16, int(round(gm_im.height * sc)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        gm_im.save(buf, format="JPEG", quality=78, optimize=True)
        gm_small = buf.getvalue()
        hdr_ins = b"".join(struct.pack(">BBH", 0xFF, m2, len(b2) + 2) + b2 for m2, b2 in gm_meta)
        gm_final = gm_small[:2] + hdr_ins + gm_small[2:]
    except Exception:
        return None
    return msgpack.packb(
        {"v": 2, "kind": "jpeg_hdr_gainmap", "exif": exif_seg, "xmp": xmp_seg, "iso": iso_seg, "gm_jpeg": gm_final, "gm_oriented": True, "src_orient": src_orient},
        use_bin_type=True,
    )


def save_jpeg_with_hdr_gainmap(img: Any, gm_blob: bytes, out_path: Path, quality: int = 96) -> bool:
    """Save RGB image as JPEG with orientation-verified Apple/ISO-21496-1 MPF HDR Gain Map + ICC profile."""
    import io, struct
    from PIL import Image
    try:
        rec = msgpack.unpackb(gm_blob, raw=False)
        if not isinstance(rec, dict) or rec.get("kind") != "jpeg_hdr_gainmap" or not rec.get("gm_jpeg"):
            return False
        gm_jpeg = rec["gm_jpeg"]
        # Backward-compat & hard orientation invariant: NEVER attach a sideways gainmap!
        gm_check = Image.open(io.BytesIO(gm_jpeg)).convert("L")
        if not rec.get("gm_oriented"):
            src_o = _read_exif_orientation(rec.get("exif") or b"")
            if src_o != 1:
                gm_fixed = _transpose_by_exif_orient(gm_check, src_o)
                # Preserve gainmap XMP/ISO APP headers from original gm_jpeg
                gm_hdrs, p2 = bytearray(), 2
                while p2 + 4 <= len(gm_jpeg) and gm_jpeg[p2] == 0xFF:
                    m2 = gm_jpeg[p2 + 1]
                    if m2 == 0xDA:
                        break
                    if m2 in (0xD8, 0xD9, 0x01) or (0xD0 <= m2 <= 0xD7):
                        p2 += 2
                        continue
                    s2 = struct.unpack(">H", gm_jpeg[p2 + 2 : p2 + 4])[0]
                    b2 = gm_jpeg[p2 + 4 : p2 + 2 + s2]
                    if m2 in (0xE1, 0xE2) and any(k in b2[:64] for k in (b"http://ns.adobe.com/xap", b"urn:iso:std:iso:ts:21496:-1")):
                        gm_hdrs += struct.pack(">BBH", 0xFF, m2, len(b2) + 2) + b2
                    p2 += 2 + s2
                b_fix = io.BytesIO()
                gm_fixed.save(b_fix, format="JPEG", quality=78, optimize=True)
                gf_raw = b_fix.getvalue()
                gm_jpeg = gf_raw[:2] + bytes(gm_hdrs) + gf_raw[2:]
                gm_check = gm_fixed
        if img.width != img.height and gm_check.width != gm_check.height:
            if (img.width > img.height) != (gm_check.width > gm_check.height):
                return False
        buf = io.BytesIO()
        kw: dict[str, Any] = {"format": "JPEG", "quality": quality, "subsampling": 0}
        if img.info.get("icc_profile"):
            kw["icc_profile"] = img.info["icc_profile"]
        img.convert("RGB").save(buf, **kw)
        base = buf.getvalue()
        segs = bytearray()
        if rec.get("exif"):
            ex_b = rec["exif"]
            try:
                ex_obj = Image.Exif()
                ex_obj.load(ex_b)
                if 274 in ex_obj:
                    ex_obj[274] = 1
                nb = ex_obj.tobytes()
                if nb.startswith(b"Exif\x00\x00"):
                    ex_b = nb
            except Exception:
                pass
            segs += struct.pack(">BBH", 0xFF, 0xE1, len(ex_b) + 2) + ex_b
        if rec.get("xmp"):
            segs += struct.pack(">BBH", 0xFF, 0xE1, len(rec["xmp"]) + 2) + rec["xmp"]
        if rec.get("iso"):
            segs += struct.pack(">BBH", 0xFF, 0xE2, len(rec["iso"]) + 2) + rec["iso"]

        def _mpf(p_sz: int, g_sz: int, g_off: int) -> bytes:
            t = bytearray(b"MM\x00\x2a\x00\x00\x00\x08") + struct.pack(">H", 3)
            t += struct.pack(">HHII", 0xB000, 7, 4, 0x30313030) + struct.pack(">HHII", 0xB001, 4, 1, 2) + struct.pack(">HHII", 0xB002, 7, 32, 50) + struct.pack(">I", 0)
            t += struct.pack(">IIII", 0x00030000, p_sz, 0, 0) + struct.pack(">IIII", 0, g_sz, g_off, 0)
            body = b"MPF\x00" + bytes(t)
            return struct.pack(">BBH", 0xFF, 0xE2, len(body) + 2) + body

        mpf_len = len(_mpf(0, len(gm_jpeg), 0))
        prim_sz = len(base) + len(segs) + mpf_len
        mpf = _mpf(prim_sz, len(gm_jpeg), prim_sz - (2 + len(segs) + 8))
        out_path.write_bytes(base[:2] + bytes(segs) + mpf + base[2:] + gm_jpeg)
        return True
    except Exception:
        return False
