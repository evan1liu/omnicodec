"""Pure-Python MP4/MOV HDR Atom & Display-Order HEVC NAL Parser / Injector."""

from __future__ import annotations

import os
import struct
from pathlib import Path

HDR_STSD_ATOMS = (b"dvvC", b"dvcC", b"amve", b"mdcv", b"clli")
VIDEO_SAMPLE_ENTRIES = (b"hvc1", b"hev1", b"dvh1", b"dvhe", b"avc1", b"av01")
MP4_CONTAINERS = (b"moov", b"trak", b"mdia", b"minf", b"stbl")


def is_hdr10plus_sei(nal: bytes) -> bool:
    return len(nal) >= 10 and nal[2] == 0x04 and nal[4:7] == b"\xb5\x00\x31"


def is_static_hdr_prefix_sei(nal: bytes) -> bool:
    return len(nal) >= 6 and nal[2] in (0x94, 0x89, 0x90)


def iter_boxes(buf: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        sz, bt = struct.unpack(">I4s", buf[pos : pos + 8])
        hdr = 8
        if sz == 1 and pos + 16 <= end:
            sz, hdr = struct.unpack(">Q", buf[pos + 8 : pos + 16])[0], 16
        elif sz == 0:
            sz = end - pos
        if sz < hdr or pos + sz > end:
            break
        yield bt, pos, sz, hdr
        pos += sz


def read_top_moov(path: Path) -> bytes | None:
    try:
        total = path.stat().st_size
        with path.open("rb") as f:
            pos = 0
            while pos + 8 <= total:
                f.seek(pos)
                hdr = f.read(16)
                if len(hdr) < 8:
                    break
                sz, bt = struct.unpack(">I4s", hdr[:8])
                hl = 8
                if sz == 1 and len(hdr) >= 16:
                    sz, hl = struct.unpack(">Q", hdr[8:16])[0], 16
                elif sz == 0:
                    sz = total - pos
                if sz < hl or pos + sz > total:
                    break
                if bt == b"moov":
                    if sz - hl > 64 * 1024 * 1024:
                        return None
                    f.seek(pos + hl)
                    return f.read(sz - hl)
                pos += sz
    except Exception:
        return None
    return None


def find_video_stbl(moov: bytes) -> bytes | None:
    for bt, pos, sz, hdr in iter_boxes(moov, 0, len(moov)):
        if bt != b"trak":
            continue
        trak, is_vid, stbl = moov[pos + hdr : pos + sz], False, None
        for b2, p2, s2, h2 in iter_boxes(trak, 0, len(trak)):
            if b2 != b"mdia":
                continue
            mdia = trak[p2 + h2 : p2 + s2]
            for b3, p3, s3, h3 in iter_boxes(mdia, 0, len(mdia)):
                if b3 == b"hdlr" and mdia[p3 + h3 + 8 : p3 + h3 + 12] == b"vide":
                    is_vid = True
                elif b3 == b"minf":
                    minf = mdia[p3 + h3 : p3 + s3]
                    for b4, p4, s4, h4 in iter_boxes(minf, 0, len(minf)):
                        if b4 == b"stbl":
                            stbl = minf[p4 + h4 : p4 + s4]
        if is_vid and stbl is not None:
            return stbl
    return None


def _extract_hvcc_prefix_seis(hvcc: bytes) -> list[bytes]:
    seis: list[bytes] = []
    if len(hvcc) < 23:
        return seis
    pos, n_arr = 23, hvcc[22]
    for _ in range(n_arr):
        if pos + 3 > len(hvcc):
            break
        nt, cnt = hvcc[pos] & 0x3F, struct.unpack(">H", hvcc[pos + 1 : pos + 3])[0]
        pos += 3
        for _ in range(cnt):
            if pos + 2 > len(hvcc):
                break
            nlen = struct.unpack(">H", hvcc[pos : pos + 2])[0]
            pos += 2
            nal = hvcc[pos : pos + nlen]
            pos += nlen
            if nt == 39 and is_static_hdr_prefix_sei(nal):
                seis.append(nal)
    return seis


def extract_mp4_hdr_boxes(video_path: Path) -> tuple[dict[str, bytes], int, list[bytes]]:
    """Extract raw dvvC/dvcC/amve/mdcv/clli atoms, hvcC NAL length size, and hvcC static HDR SEIs."""
    boxes, nal_len_size, hvcc_seis = {}, 4, []
    moov = read_top_moov(video_path)
    stbl = find_video_stbl(moov) if moov else None
    if not stbl:
        return boxes, nal_len_size, hvcc_seis
    for bt, pos, sz, hdr in iter_boxes(stbl, 0, len(stbl)):
        if bt != b"stsd":
            continue
        body = stbl[pos + hdr : pos + sz]
        if len(body) < 16 or struct.unpack(">I", body[4:8])[0] < 1:
            break
        esz, ety = struct.unpack(">I4s", body[8:16])
        if ety not in VIDEO_SAMPLE_ENTRIES or 8 + esz > len(body):
            break
        for sbt, spos, ssz, shdr in iter_boxes(body, 94, 8 + esz):
            pl = body[spos + shdr : spos + ssz]
            if sbt in HDR_STSD_ATOMS:
                boxes[sbt.decode("ascii")] = pl
            elif sbt == b"hvcC" and len(pl) >= 22:
                nal_len_size = (pl[21] & 0x03) + 1
                hvcc_seis = _extract_hvcc_prefix_seis(pl)
        break
    return boxes, nal_len_size, hvcc_seis


def _sample_offsets_and_sizes(stbl: bytes) -> tuple[dict[bytes, bytes], list[int], list[int]]:
    tbl = {bt: stbl[p + h : p + s] for bt, p, s, h in iter_boxes(stbl, 0, len(stbl))}
    if b"stsz" not in tbl or b"stsc" not in tbl or (b"stco" not in tbl and b"co64" not in tbl):
        return tbl, [], []
    fixed_sz, n_samp = struct.unpack(">II", tbl[b"stsz"][4:12])
    if n_samp <= 0:
        return tbl, [], []
    sizes = [fixed_sz] * n_samp if fixed_sz > 0 else list(struct.unpack(f">{n_samp}I", tbl[b"stsz"][12 : 12 + 4 * n_samp]))
    ck, cf, cs = (b"stco", "I", 4) if b"stco" in tbl else (b"co64", "Q", 8)
    ch_cnt = struct.unpack(">I", tbl[ck][4:8])[0]
    ch_offs = struct.unpack(f">{ch_cnt}{cf}", tbl[ck][8 : 8 + cs * ch_cnt])
    stsc = [struct.unpack(">III", tbl[b"stsc"][8 + i * 12 : 20 + i * 12]) for i in range(struct.unpack(">I", tbl[b"stsc"][4:8])[0])]
    offs, si = [], 0
    for ei, (fch, spc, _) in enumerate(stsc):
        nxt = stsc[ei + 1][0] if ei + 1 < len(stsc) else ch_cnt + 1
        for ch1 in range(fch, nxt):
            if ch1 - 1 >= len(ch_offs) or si >= n_samp:
                break
            off = ch_offs[ch1 - 1]
            for _ in range(min(spc, n_samp - si)):
                offs.append(off)
                off += sizes[si]
                si += 1
    return (tbl, offs, sizes) if len(offs) == n_samp else (tbl, [], [])


def extract_mp4_hevc_display_order_hdr(
    video_path: Path, nal_len_size: int
) -> tuple[list[bytes], list[bytes | None], list[bytes | None]]:
    """Read MP4 sample tables directly (~50ms) and extract HEVC dynamic HDR NALs sorted by display PTS."""
    moov = read_top_moov(video_path)
    stbl = find_video_stbl(moov) if moov else None
    if not stbl:
        return [], [], []
    tbl, sample_offs, sizes = _sample_offsets_and_sizes(stbl)
    n_samp = len(sample_offs)
    if n_samp == 0:
        return [], [], []
    dts, cur = [], 0
    if b"stts" in tbl:
        for i in range(struct.unpack(">I", tbl[b"stts"][4:8])[0]):
            cnt, delta = struct.unpack(">II", tbl[b"stts"][8 + i * 8 : 16 + i * 8])
            dts.extend(cur + k * delta for k in range(cnt))
            cur += cnt * delta
    dts.extend(range(len(dts), n_samp))
    ctts = [0] * n_samp
    if b"ctts" in tbl:
        ver, ci = tbl[b"ctts"][0], 0
        fmt = ">Ii" if ver == 1 else ">II"
        for i in range(struct.unpack(">I", tbl[b"ctts"][4:8])[0]):
            cnt, coff = struct.unpack(fmt, tbl[b"ctts"][8 + i * 8 : 16 + i * 8])
            coff = coff - 0x100000000 if (ver == 0 and coff >= 0x80000000) else coff
            for _ in range(min(cnt, n_samp - ci)):
                ctts[ci], ci = coff, ci + 1
    prefix_by_t: dict[int, bytes] = {}
    recs: list[tuple[int, int, bytes | None, bytes | None]] = []
    with video_path.open("rb") as f:
        for i in range(n_samp):
            f.seek(sample_offs[i])
            samp = f.read(sizes[i])
            rpu, h10p, p, slen = None, None, 0, len(samp)
            while p + nal_len_size <= slen:
                nlen = struct.unpack(">I", samp[p : p + 4])[0] if nal_len_size == 4 else int.from_bytes(samp[p : p + nal_len_size], "big")
                p += nal_len_size
                if nlen <= 0 or p + nlen > slen:
                    break
                nal, p = samp[p : p + nlen], p + nlen
                nt = (nal[0] >> 1) & 0x3F
                if nt == 62:
                    rpu = nal
                elif nt == 39:
                    if is_static_hdr_prefix_sei(nal) and nal[2] not in prefix_by_t:
                        prefix_by_t[nal[2]] = nal
                    elif is_hdr10plus_sei(nal):
                        h10p = nal
            recs.append((dts[i] + ctts[i], i, rpu, h10p))
    recs.sort(key=lambda r: (r[0], r[1]))
    return [prefix_by_t[k] for k in sorted(prefix_by_t)], [r[2] for r in recs], [r[3] for r in recs]


def _trak_info(trak_body: bytes) -> tuple[bytes | None, int, bytes, bytes | None, bool]:
    hdlr, tid, sub_meta, stbl, has_rndr = None, 0, b"", None, False
    for b2, p2, s2, h2 in iter_boxes(trak_body, 0, len(trak_body)):
        if b2 == b"tkhd" and s2 - h2 >= 24:
            tb = trak_body[p2 + h2 : p2 + s2]
            tid = struct.unpack(">I", tb[12:16] if tb[0] == 0 else tb[20:24])[0]
        elif b2 == b"meta":
            sub_meta = trak_body[p2 : p2 + s2]
        elif b2 == b"tref" and b"rndr" in trak_body[p2 + h2 : p2 + s2]:
            has_rndr = True
        elif b2 == b"mdia":
            md = trak_body[p2 + h2 : p2 + s2]
            for b3, p3, s3, h3 in iter_boxes(md, 0, len(md)):
                if b3 == b"hdlr":
                    hdlr = md[p3 + h3 + 8 : p3 + h3 + 12]
                elif b3 == b"minf":
                    mn = md[p3 + h3 : p3 + s3]
                    for b4, p4, s4, h4 in iter_boxes(mn, 0, len(mn)):
                        if b4 == b"stbl":
                            stbl = mn[p4 + h4 : p4 + s4]
    return hdlr, tid, sub_meta, stbl, has_rndr


def extract_qt_hdr_metadata(video_path: Path) -> dict | None:
    """Extract Apple QuickTime Adaptive HDR metadata (moov/meta, video trak/meta, and render/scene-illuminance mebx tracks)."""
    moov = read_top_moov(video_path)
    if not moov:
        return None
    moov_meta, vid_trak_meta, meta_traks, mvhd_ts = b"", b"", [], 600
    for bt, pos, sz, hdr in iter_boxes(moov, 0, len(moov)):
        if bt == b"mvhd" and sz - hdr >= 24:
            mv = moov[pos + hdr : pos + sz]
            mvhd_ts = struct.unpack(">I", mv[12:16] if mv[0] == 0 else mv[20:24])[0]
        elif bt == b"meta" and b"mdta" in moov[pos : pos + min(sz, 64)]:
            moov_meta = moov[pos : pos + sz]
        elif bt == b"trak":
            hdlr, _, sub_meta, stbl, has_rndr = _trak_info(moov[pos + hdr : pos + sz])
            if hdlr == b"vide" and sub_meta:
                vid_trak_meta = sub_meta
            elif hdlr == b"meta" and stbl is not None and (has_rndr or b"scene-illuminance" in stbl):
                _, offs, sizes = _sample_offsets_and_sizes(stbl)
                if offs and sum(sizes) <= 4 * 1024 * 1024:
                    raw = bytearray()
                    with video_path.open("rb") as f:
                        for o, s in zip(offs, sizes):
                            f.seek(o)
                            raw.extend(f.read(s))
                    meta_traks.append({"trak": moov[pos : pos + sz], "n_samples": len(offs), "samples": bytes(raw)})
    return {"mvhd_ts": mvhd_ts, "moov_meta": moov_meta, "vid_trak_meta": vid_trak_meta, "meta_traks": meta_traks} if (moov_meta or vid_trak_meta or meta_traks) else None


def _rebuild_meta_trak(trak_box: bytes, new_tid: int, vid_tid: int, out_ts: int, out_dur: int, src_ts: int, n_samp: int, off: int) -> bytes:
    def _rw(data: bytes) -> bytes:
        out = bytearray()
        for bt, pos, sz, hdr in iter_boxes(data, 0, len(data)):
            if hdr != 8:
                out.extend(data[pos : pos + sz])
                continue
            body = bytearray(data[pos + 8 : pos + sz])
            if bt in (b"trak", b"mdia", b"minf", b"stbl"):
                nb = _rw(bytes(body))
                out.extend(struct.pack(">I4s", 8 + len(nb), bt) + nb)
            elif bt == b"tkhd" and len(body) >= 36:
                v0 = body[0] == 0
                struct.pack_into(">I", body, 12 if v0 else 20, new_tid)
                if out_dur > 0:
                    struct.pack_into(">I" if v0 else ">Q", body, 20 if v0 else 28, out_dur)
                out.extend(struct.pack(">I4s", 8 + len(body), bt) + bytes(body))
            elif bt == b"tref":
                tb = b"".join(struct.pack(">I4sI", 12, b"rndr", vid_tid) if rt == b"rndr" else body[rp : rp + rs] for rt, rp, rs, _ in iter_boxes(bytes(body), 0, len(body)))
                out.extend(struct.pack(">I4s", 8 + len(tb), bt) + tb)
            elif bt == b"edts" and out_dur > 0 and src_ts > 0:
                eb = bytearray()
                for et, ep, es, eh in iter_boxes(bytes(body), 0, len(body)):
                    if et == b"elst" and es - eh >= 20 and body[ep + eh] == 0:
                        el = bytearray(body[ep + eh : ep + es])
                        for ci in range(struct.unpack(">I", el[4:8])[0]):
                            sd = struct.unpack(">I", el[8 + ci * 12 : 12 + ci * 12])[0]
                            struct.pack_into(">I", el, 8 + ci * 12, max(1, min(out_dur, int(round(sd * out_ts / float(src_ts))))))
                        eb.extend(struct.pack(">I4s", 8 + len(el), et) + bytes(el))
                    else:
                        eb.extend(body[ep : ep + es])
                out.extend(struct.pack(">I4s", 8 + len(eb), bt) + bytes(eb))
            elif bt == b"stsc":
                out.extend(struct.pack(">I4sIIIII", 28, b"stsc", 0, 1, 1, n_samp, 1))
            elif bt in (b"stco", b"co64"):
                out.extend(struct.pack(">I4sIII", 20, b"stco", 0, 1, off) if off <= 0xFFFFFFFF else struct.pack(">I4sIIQ", 24, b"co64", 0, 1, off))
            else:
                out.extend(data[pos : pos + sz])
        return bytes(out)
    return _rw(trak_box)


def inject_mp4_hdr_boxes(mp4_path: Path, stsd_boxes: dict[str, bytes], qt_meta: dict | None = None) -> None:
    """Append preserved dvvC/dvcC/amve/mdcv/clli boxes AND Apple QuickTime HDR metadata tracks atomically."""
    extra = [(k.encode("ascii"), v) for k, v in (stsd_boxes or {}).items() if len(k) == 4 and v]
    qm = qt_meta if isinstance(qt_meta, dict) else {}
    moov_meta, vid_trak_meta, meta_traks, src_ts = qm.get("moov_meta") or b"", qm.get("vid_trak_meta") or b"", list(qm.get("meta_traks") or []), int(qm.get("mvhd_ts") or 600)
    if not extra and not moov_meta and not vid_trak_meta and not meta_traks:
        return
    buf = mp4_path.read_bytes()
    top = list(iter_boxes(buf, 0, len(buf)))
    moov_i = next((i for i, x in enumerate(top) if x[0] == b"moov"), None)
    mdat_i = next((i for i, x in enumerate(top) if x[0] == b"mdat"), None)
    if moov_i is None:
        return
    shift_mdat, (_, m_pos, m_sz, m_hdr) = (mdat_i is not None and moov_i < mdat_i), top[moov_i]
    moov_body = buf[m_pos + m_hdr : m_pos + m_sz]

    out_ts, out_dur, max_tid, vid_tid, has_mmeta = 1000, 0, 0, 1, False
    for bt, pos, sz, hdr in iter_boxes(moov_body, 0, len(moov_body)):
        if bt == b"mvhd" and sz - hdr >= 24:
            mv = moov_body[pos + hdr : pos + sz]
            v0 = mv[0] == 0
            out_ts = struct.unpack(">I", mv[12:16] if v0 else mv[20:24])[0]
            out_dur = struct.unpack(">I" if v0 else ">Q", mv[16:20] if v0 else mv[24:32])[0]
        elif bt == b"meta":
            has_mmeta = True
        elif bt == b"trak":
            hdlr, tid, _, _, _ = _trak_info(moov_body[pos + hdr : pos + sz])
            max_tid, vid_tid = max(max_tid, tid), (tid if hdlr == b"vide" and tid > 0 else vid_tid)

    app_samples, rel_offs = bytearray(), []
    if mdat_i is not None and meta_traks:
        total_meta_b = sum(len(mt["samples"]) for mt in meta_traks)
        _, _, mdat_orig_sz, mdat_orig_hdr = top[mdat_i]
        if mdat_orig_hdr == 16 or (mdat_orig_sz + total_meta_b) <= 0xFFFFFFFF:
            for mt in meta_traks:
                rel_offs.append(len(app_samples))
                app_samples.extend(mt["samples"])
        else:
            meta_traks = []
    else:
        meta_traks = []

    def _build_moov(delta: int, do_shift: bool, base_off: int) -> tuple[bytes, int]:
        def _patch(data: bytes) -> bytes:
            out = bytearray()
            for bt, pos, sz, hdr in iter_boxes(data, 0, len(data)):
                if hdr != 8:
                    out.extend(data[pos : pos + sz])
                    continue
                body = data[pos + 8 : pos + sz]
                if bt == b"mvhd" and meta_traks and len(body) >= 100:
                    mb = bytearray(body)
                    off_nt = 96 if mb[0] == 0 else 108
                    if off_nt + 4 <= len(mb):
                        struct.pack_into(">I", mb, off_nt, max_tid + len(meta_traks) + 1)
                    out.extend(struct.pack(">I4s", 8 + len(mb), bt) + bytes(mb))
                elif bt == b"trak":
                    nb = _patch(body)
                    hdlr, _, sm, _, _ = _trak_info(body)
                    if vid_trak_meta and hdlr == b"vide" and not sm:
                        nb += vid_trak_meta
                    out.extend(struct.pack(">I4s", 8 + len(nb), bt) + nb)
                elif bt in MP4_CONTAINERS:
                    nb = _patch(body)
                    out.extend(struct.pack(">I4s", 8 + len(nb), bt) + nb)
                elif bt == b"stsd" and extra and len(body) >= 16:
                    esz, ety = struct.unpack(">I4s", body[8:16])
                    if struct.unpack(">I", body[4:8])[0] >= 1 and ety in VIDEO_SAMPLE_ENTRIES and 8 + esz <= len(body):
                        have = {sbt for sbt, _, _, _ in iter_boxes(body, 94, 8 + esz)}
                        is_hevc_entry = ety in (b"hvc1", b"hev1", b"dvh1", b"dvhe")
                        add_b = b"".join(
                            struct.pack(">I4s", 8 + len(pl), t) + pl
                            for t, pl in extra
                            if t not in have and (is_hevc_entry or t not in (b"dvvC", b"dvcC"))
                        )
                        if add_b:
                            nb = body[:8] + struct.pack(">I4s", esz + len(add_b), ety) + body[16 : 8 + esz] + add_b + body[8 + esz :]
                            out.extend(struct.pack(">I4s", 8 + len(nb), bt) + nb)
                            continue
                    out.extend(data[pos : pos + sz])
                elif do_shift and delta and bt in (b"stco", b"co64") and len(body) >= 8:
                    cnt, (fmt, step) = struct.unpack(">I", body[4:8])[0], ((">I", 4) if bt == b"stco" else (">Q", 8))
                    nb = bytearray(body[:8])
                    for ci in range(cnt):
                        nb.extend(struct.pack(fmt, struct.unpack(fmt, body[8 + ci * step : 8 + (ci + 1) * step])[0] + delta))
                    out.extend(struct.pack(">I4s", 8 + len(nb), bt) + nb)
                else:
                    out.extend(data[pos : pos + sz])
            return bytes(out)

        inner = bytearray(_patch(moov_body))
        for ti, mt in enumerate(meta_traks):
            inner.extend(_rebuild_meta_trak(mt["trak"], max_tid + 1 + ti, vid_tid, out_ts, out_dur, src_ts, int(mt["n_samples"]), base_off + rel_offs[ti]))
        if moov_meta and not has_mmeta:
            inner.extend(moov_meta)
        built = struct.pack(">I4s", 8 + len(inner), b"moov") + bytes(inner)
        return built, len(built) - m_sz

    _, mdat_pos, mdat_sz, _ = top[mdat_i] if mdat_i is not None else (b"", 0, 0, 8)
    _, added = _build_moov(0, False, mdat_pos + mdat_sz)
    if added == 0 and not app_samples:
        return
    base_off = (mdat_pos + mdat_sz + added) if shift_mdat else (mdat_pos + mdat_sz)
    new_moov, added2 = _build_moov(added if shift_mdat else 0, shift_mdat, base_off)
    if added2 != added:
        new_moov, _ = _build_moov(added2 if shift_mdat else 0, shift_mdat, (mdat_pos + mdat_sz + added2) if shift_mdat else (mdat_pos + mdat_sz))

    out_buf = bytearray()
    for idx, (bt, pos, sz, hdr) in enumerate(top):
        if idx == moov_i:
            out_buf.extend(new_moov)
        elif idx == mdat_i and app_samples:
            nmsz = sz + len(app_samples)
            if hdr == 8 and nmsz <= 0xFFFFFFFF:
                out_buf.extend(struct.pack(">I4s", nmsz, b"mdat") + buf[pos + 8 : pos + sz] + app_samples)
            elif hdr == 16:
                out_buf.extend(struct.pack(">I4sQ", 1, b"mdat", nmsz) + buf[pos + 16 : pos + sz] + app_samples)
            else:
                out_buf.extend(buf[pos : pos + sz])
        else:
            out_buf.extend(buf[pos : pos + sz])
    tmp = mp4_path.with_suffix(mp4_path.suffix + ".hdrtmp")
    tmp.write_bytes(bytes(out_buf))
    os.replace(tmp, mp4_path)
