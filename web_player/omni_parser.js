/**
 * omni_parser.js — Zero-Dependency Pure-JS `.omni` v1 Container & Payload Parser.
 */
import { decodeMsgPack, decompressZstd } from "../adapters/webgpu_player/zstd_msgpack.js";

const CRC32_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) { let c = i; for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1); t[i] = c >>> 0; }
  return t;
})();

export function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export const ROUTE_NAMES = {
  10: "IMAGE_VECTOR", 11: "IMAGE_DOCUMENT_UI", 12: "IMAGE_PHOTO", 13: "IMAGE_ILLUSTRATION",
  20: "AUDIO_SPEECH", 21: "AUDIO_MUSIC", 22: "AUDIO_AMBIENT_SFX",
  30: "VIDEO_TALKING_HEAD", 31: "VIDEO_SCREEN", 32: "VIDEO_GENERAL", 33: "VIDEO_STATIC_CAM",
};
export const CHUNK_NAMES = {
  1: "BASE_SCAFFOLD", 2: "SEMANTIC_HINT", 3: "ROI_PATCHES", 4: "VECTOR_SVG", 5: "AUDIO_TOKENS",
  6: "VIDEO_BASE_STREAM", 7: "VIDEO_BG_IMAGE", 8: "VIDEO_AUDIO_STREAM", 9: "VIDEO_MASK_STREAM",
  10: "EXTRA_BLOB", 11: "ALPHA_MASK", 12: "LOSSLESS_PATCHES", 13: "ICC_PROFILE", 14: "VIDEO_HDR_METADATA",
};
export const routeMediaType = (r) => (r >= 10 && r < 20 ? "image" : r >= 20 && r < 30 ? "audio" : r >= 30 && r < 40 ? "video" : "unknown");
const readAscii = (b, o, n) => { let s = ""; for (let i = 0; i < n; i++) s += String.fromCharCode(b[o + i]); return s; };

export function parseOi5pHeader(blob) {
  if (!blob || blob.length < 30 || readAscii(blob, 0, 4) !== "OI5P") return null;
  const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength), flags = dv.getUint8(4), roiLen = dv.getUint32(22, true), streamLen = dv.getUint32(26, true);
  return {
    magic: "OI5P", flags, hasRoi: Boolean(flags & 1), qp: dv.getUint8(5),
    origH: dv.getUint16(6, true), origW: dv.getUint16(8, true),
    cz: dv.getUint16(10, true), zh: dv.getUint16(12, true), zw: dv.getUint16(14, true),
    cy: dv.getUint16(16, true), yh: dv.getUint16(18, true), yw: dv.getUint16(20, true),
    roiLen, streamLen, roiBlob: blob.subarray(30, 30 + roiLen), stream: blob.subarray(30 + roiLen, 30 + roiLen + streamLen),
  };
}

export function parseOav7Header(blob) {
  if (!blob || blob.length < 17 || readAscii(blob, 0, 4) !== "OAV7") return null;
  const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength), flags = dv.getUint8(4);
  const nSamples48k = dv.getUint32(5, true), nSamples44k = dv.getUint32(9, true), bodyLen = dv.getUint32(13, true);
  return {
    magic: "OAV7", flags, usesPrior: Boolean(flags & 1), usesFlow: Boolean(flags & 2),
    sampleRate: 48000, channels: 2, nSamples48k, nSamples44k, durationSec: nSamples48k / 48000,
    bodyLen, body: blob.subarray(17, 17 + bodyLen),
  };
}

export function resolveVideoColorMode(cm) {
  if (!cm || typeof cm !== "object") return 0;
  const tr = String(cm.color_transfer || "").toLowerCase(), pr = String(cm.color_primaries || "").toLowerCase(), cs = String(cm.color_space || "").toLowerCase();
  if (tr === "smpte2084") return 2;
  if (tr === "arib-std-b67" || cm.is_hdr || cm.is_dovi) return 1;
  if (pr === "bt2020" || cs.startsWith("bt2020")) return 3;
  if (pr === "smpte432" || pr === "smpte431" || pr.includes("p3")) return 4;
  return 0;
}

export function resolveImageIccColorMode(icc) {
  if (!icc || icc.byteLength < 132) return 0;
  const dv = new DataView(icc.buffer, icc.byteOffset, icc.byteLength);
  if (readAscii(icc, 36, 4) !== "acsp") return 0;
  const nTags = Math.min(128, dv.getUint32(128, false));
  let rX = 0, desc = "";
  for (let i = 0; i < nTags && 132 + (i + 1) * 12 <= icc.byteLength; i++) {
    const o = 132 + i * 12, sig = readAscii(icc, o, 4), off = dv.getUint32(o + 4, false), sz = dv.getUint32(o + 8, false);
    if (off + sz > icc.byteLength) continue;
    if (sig === "rXYZ" && sz >= 20) rX = dv.getInt32(off + 8, false) / 65536;
    else if (sig === "desc" && sz >= 12) {
      for (let k = off, end = Math.min(icc.byteLength, off + Math.min(sz, 256)); k < end; k++) { const c = icc[k]; if (c >= 32 && c <= 126) desc += String.fromCharCode(c); }
    }
  }
  const d = desc.toLowerCase();
  if (d.includes("2084") || d.includes("pq")) return 2;
  if (d.includes("hlg") || d.includes("std-b67")) return 1;
  if (rX > 0.60 || d.includes("2020")) return 3;
  if ((rX > 0.48 && rX < 0.56) || d.includes("display p3") || d.includes("dci-p3")) return 4;
  return 0;
}

export function parseOmniFile(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.length < 17) throw new Error("File too small to be a valid .omni container");
  if (readAscii(bytes, 0, 4) !== "OMNI") throw new Error("Invalid .omni magic header");
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const expectedCrc = dv.getUint32(bytes.length - 4, false), actualCrc = crc32(bytes.subarray(0, bytes.length - 4));
  if (expectedCrc !== actualCrc) throw new Error(`CRC32 mismatch (expected 0x${expectedCrc.toString(16)}, got 0x${actualCrc.toString(16)})`);
  const version = dv.getUint8(4), flags = dv.getUint8(5), route = dv.getUint8(6), hdrLen = dv.getUint32(7, false), hdrEnd = 11 + hdrLen;
  if (version !== 1) throw new Error(`Unsupported .omni container version ${version}`);
  if (hdrLen > 16 * 1024 * 1024 || hdrEnd + 2 > bytes.length - 4) throw new Error("Invalid or truncated .omni header");
  const rawHdr = decodeMsgPack(decompressZstd(bytes.subarray(11, hdrEnd), 16 * 1024 * 1024));
  const header = {
    ...rawHdr, route: Number(rawHdr.route ?? route), routeName: rawHdr.route_name || ROUTE_NAMES[route] || `ROUTE_${route}`,
    mediaType: rawHdr.media_type || routeMediaType(route), width: Number(rawHdr.w ?? rawHdr.width ?? 0), height: Number(rawHdr.h ?? rawHdr.height ?? 0),
    sample_rate: Number(rawHdr.sr ?? rawHdr.sample_rate ?? 0), channels: Number(rawHdr.ch ?? rawHdr.channels ?? 0),
    duration_ms: Number(rawHdr.dur ?? rawHdr.duration_ms ?? 0), original_size_bytes: Number(rawHdr.orig_sz ?? rawHdr.original_size_bytes ?? 0),
    original_format: String(rawHdr.orig_fmt ?? rawHdr.original_format ?? ""), model_id: String(rawHdr.model ?? rawHdr.model_id ?? ""),
  };
  const nChunks = dv.getUint16(hdrEnd, false), chunks = [], cache = new Map();
  let pos = hdrEnd + 2;
  for (let i = 0; i < nChunks; i++) {
    if (pos + 6 > bytes.length - 4) throw new Error(`Truncated chunk #${i} header`);
    const chunkType = bytes[pos], compFlag = bytes[pos + 1], length = dv.getUint32(pos + 2, false); pos += 6;
    if (pos + length > bytes.length - 4) throw new Error(`Truncated chunk #${i} payload`);
    chunks.push({ index: i, chunkType, chunkTypeName: CHUNK_NAMES[chunkType] || `CHUNK_${chunkType}`, compressed: compFlag === 1, offset: pos, storedLength: length });
    pos += length;
  }
  const readChunk = (idx) => {
    if (cache.has(idx)) return cache.get(idx);
    const ch = chunks[idx]; if (!ch) throw new Error(`Chunk index out of range: ${idx}`);
    const sl = bytes.subarray(ch.offset, ch.offset + ch.storedLength), data = ch.compressed ? decompressZstd(sl) : sl;
    cache.set(idx, data); return data;
  };
  const getChunkByType = (t) => { const e = chunks.find((c) => c.chunkType === t); return e ? readChunk(e.index) : null; };
  const baseChunk = getChunkByType(1), audChunk = getChunkByType(5), vidChunk = getChunkByType(6), iccProfile = getChunkByType(13);
  const imageOi5p = baseChunk && readAscii(baseChunk, 0, 4) === "OI5P" ? parseOi5pHeader(baseChunk) : null;
  const audioOav7 = audChunk && readAscii(audChunk, 0, 4) === "OAV7" ? parseOav7Header(audChunk) : null;
  let videoSummary = null, videoData = null;
  if (vidChunk && header.extra?.codec === "omni_video_dcvc_uf") {
    const rec = decodeMsgPack(vidChunk), gops = Array.isArray(rec.gops) ? rec.gops : [], audioOmniBytes = getChunkByType(8);
    const colorMeta = header.extra?.color_meta || null;
    videoData = { ew: rec.ew || header.width, eh: rec.eh || header.height, qp: rec.qp ?? header.extra.dcvc_qp ?? 32, numFrames: rec.num_frames || 0, fps: Number(header.fps || 30), gops, audioOmniBytes, colorMeta };
    videoSummary = { encodedWidth: videoData.ew, encodedHeight: videoData.eh, qp: videoData.qp, numFrames: videoData.numFrames, gopCount: gops.length, hasAudioTrack: Boolean(audioOmniBytes), isHdr: Boolean(colorMeta?.is_hdr), firstKeyframeOmni: gops[0]?.i_frame || null };
  }
  const origBytes = header.original_size_bytes;
  return {
    version, flags, fileBytes: bytes.length, crc32Hex: actualCrc.toString(16).padStart(8, "0"), crcVerified: true,
    header, chunks, readChunk, getChunkByType, iccProfile, imageOi5p, audioOav7, videoSummary, videoData,
    compressionRatio: origBytes > 0 ? origBytes / bytes.length : null,
  };
}
