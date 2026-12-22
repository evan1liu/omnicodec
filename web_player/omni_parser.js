/**
 * omni_parser.js — Zero-Dependency Pure-JS `.omni` v1 Container & Payload Parser.
 *
 * Parses ANY `.omni` v1 binary file 100% locally in the browser or Node.js:
 *   - Magic `OMNI` + version check + IEEE CRC-32 integrity verification
 *   - Zstd + MessagePack header & chunk decompression (via `zstd_msgpack.js`)
 *   - Payload header inspection for 2026 production codecs:
 *       * OmniImage-V5.4 (`OI5P` PULSE-L)
 *       * OmniAudio-V7   (`OAV7` DAC-44k + BiHierAudioPriorV7 + Stereo Flow)
 *       * OmniVideo-V5.3 (`omni_video_dcvc_uf` multi-GOP + embedded `OAV7`)
 */

import { decodeMsgPack, decompressZstd } from "../adapters/webgpu_player/zstd_msgpack.js";

const CRC32_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c >>> 0;
  }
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
  1: "BASE_SCAFFOLD", 2: "SEMANTIC_HINT", 3: "ROI_PATCHES", 4: "VECTOR_SVG",
  5: "AUDIO_TOKENS", 6: "VIDEO_BASE_STREAM", 7: "VIDEO_BG_IMAGE", 8: "VIDEO_AUDIO_STREAM",
  9: "VIDEO_MASK_STREAM", 10: "EXTRA_BLOB", 11: "ALPHA_MASK", 12: "LOSSLESS_PATCHES",
  13: "ICC_PROFILE", 14: "VIDEO_HDR_METADATA",
};

export function routeMediaType(route) {
  if (route >= 10 && route < 20) return "image";
  if (route >= 20 && route < 30) return "audio";
  if (route >= 30 && route < 40) return "video";
  return "unknown";
}

function readAscii(bytes, off, len) {
  let s = "";
  for (let i = 0; i < len; i++) s += String.fromCharCode(bytes[off + i]);
  return s;
}

export function parseOi5pHeader(blob) {
  if (!blob || blob.length < 30 || readAscii(blob, 0, 4) !== "OI5P") return null;
  const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
  const flags = dv.getUint8(4), qp = dv.getUint8(5);
  const origH = dv.getUint16(6, true), origW = dv.getUint16(8, true);
  const cz = dv.getUint16(10, true), zh = dv.getUint16(12, true), zw = dv.getUint16(14, true);
  const cy = dv.getUint16(16, true), yh = dv.getUint16(18, true), yw = dv.getUint16(20, true);
  const roiLen = dv.getUint32(22, true), streamLen = dv.getUint32(26, true);
  return {
    magic: "OI5P", flags, hasRoi: Boolean(flags & 1), qp, origH, origW,
    cz, zh, zw, cy, yh, yw, roiLen, streamLen,
    roiBlob: blob.subarray(30, 30 + roiLen),
    stream: blob.subarray(30 + roiLen, 30 + roiLen + streamLen),
  };
}

export function parseOav7Header(blob) {
  if (!blob || blob.length < 17 || readAscii(blob, 0, 4) !== "OAV7") return null;
  const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
  const flags = dv.getUint8(4);
  const nSamples48k = dv.getUint32(5, true);
  const nSamples44k = dv.getUint32(9, true);
  const bodyLen = dv.getUint32(13, true);
  return {
    magic: "OAV7", flags, usesPrior: Boolean(flags & 1), usesFlow: Boolean(flags & 2),
    sampleRate: 48000, channels: 2, nSamples48k, nSamples44k,
    durationSec: nSamples48k / 48000, bodyLen,
    body: blob.subarray(17, 17 + bodyLen),
  };
}

export function parseOmniFile(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.length < 17) throw new Error("File too small to be a valid .omni container");
  if (readAscii(bytes, 0, 4) !== "OMNI") throw new Error("Invalid .omni magic header");
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  const expectedCrc = dv.getUint32(bytes.length - 4, false);
  const actualCrc = crc32(bytes.subarray(0, bytes.length - 4));
  if (expectedCrc !== actualCrc) {
    throw new Error(`CRC32 mismatch (expected 0x${expectedCrc.toString(16)}, got 0x${actualCrc.toString(16)})`);
  }

  const version = dv.getUint8(4);
  if (version !== 1) throw new Error(`Unsupported .omni container version ${version}`);
  const flags = dv.getUint8(5);
  const route = dv.getUint8(6);
  const hdrLen = dv.getUint32(7, false);
  const hdrEnd = 11 + hdrLen;
  if (hdrEnd + 2 > bytes.length - 4) throw new Error("Truncated .omni header");
  const rawHdr = decodeMsgPack(decompressZstd(bytes.subarray(11, hdrEnd)));
  const header = {
    ...rawHdr,
    route: Number(rawHdr.route ?? route),
    routeName: rawHdr.route_name || ROUTE_NAMES[route] || `ROUTE_${route}`,
    mediaType: rawHdr.media_type || routeMediaType(route),
    width: Number(rawHdr.w ?? rawHdr.width ?? 0),
    height: Number(rawHdr.h ?? rawHdr.height ?? 0),
    sample_rate: Number(rawHdr.sr ?? rawHdr.sample_rate ?? 0),
    channels: Number(rawHdr.ch ?? rawHdr.channels ?? 0),
    duration_ms: Number(rawHdr.dur ?? rawHdr.duration_ms ?? 0),
    original_size_bytes: Number(rawHdr.orig_sz ?? rawHdr.original_size_bytes ?? 0),
    original_format: String(rawHdr.orig_fmt ?? rawHdr.original_format ?? ""),
    model_id: String(rawHdr.model ?? rawHdr.model_id ?? ""),
  };

  const nChunks = dv.getUint16(hdrEnd, false);
  let pos = hdrEnd + 2;
  const chunks = [];
  for (let i = 0; i < nChunks; i++) {
    if (pos + 6 > bytes.length - 4) throw new Error(`Truncated chunk #${i} header`);
    const chunkType = bytes[pos];
    const compFlag = bytes[pos + 1];
    const length = dv.getUint32(pos + 2, false);
    pos += 6;
    if (pos + length > bytes.length - 4) throw new Error(`Truncated chunk #${i} payload`);
    chunks.push({
      index: i, chunkType, chunkTypeName: CHUNK_NAMES[chunkType] || `CHUNK_${chunkType}`,
      compressed: compFlag === 1, offset: pos, storedLength: length,
    });
    pos += length;
  }

  const cache = new Map();
  const readChunk = (idx) => {
    if (cache.has(idx)) return cache.get(idx);
    const ch = chunks[idx];
    if (!ch) throw new Error(`Chunk index out of range: ${idx}`);
    const slice = bytes.subarray(ch.offset, ch.offset + ch.storedLength);
    const data = ch.compressed ? decompressZstd(slice) : slice;
    cache.set(idx, data);
    return data;
  };
  const getChunkByType = (chunkType) => {
    const entry = chunks.find((c) => c.chunkType === chunkType);
    return entry ? readChunk(entry.index) : null;
  };

  let imageOi5p = null, audioOav7 = null, videoSummary = null;
  const baseChunk = getChunkByType(1);
  if (baseChunk && readAscii(baseChunk, 0, 4) === "OI5P") imageOi5p = parseOi5pHeader(baseChunk);
  const audChunk = getChunkByType(5);
  if (audChunk && readAscii(audChunk, 0, 4) === "OAV7") audioOav7 = parseOav7Header(audChunk);
  const vidChunk = getChunkByType(6);
  if (vidChunk && header.extra && header.extra.codec === "omni_video_dcvc_uf") {
    const rec = decodeMsgPack(vidChunk);
    const gops = Array.isArray(rec.gops) ? rec.gops : [];
    videoSummary = {
      encodedWidth: rec.ew || header.width, encodedHeight: rec.eh || header.height,
      qp: rec.qp, numFrames: rec.num_frames, gopCount: gops.length,
      hasAudioTrack: Boolean(chunks.some((c) => c.chunkType === 8)),
      firstKeyframeOmni: gops[0] && gops[0].i_frame ? gops[0].i_frame : null,
    };
  }

  const origBytes = header.original_size_bytes;
  return {
    version, flags, fileBytes: bytes.length, crc32Hex: actualCrc.toString(16).padStart(8, "0"),
    crcVerified: true, header, chunks, readChunk, getChunkByType,
    imageOi5p, audioOav7, videoSummary,
    compressionRatio: origBytes > 0 ? origBytes / bytes.length : null,
  };
}
