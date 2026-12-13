/**
 * omni_container.js — Pure-JS `.omni` Binary Container Parser, IEEE CRC-32 Validator,
 * Pure 2026 V4 Header Parsers (`OMV4`, `OA4\x01`, `DCVC-UF HT-L` v2 zero-drift chunks),
 * and Audio/Video GOP Streaming Seeker.
 * Matches `omnicodec/container.py` and `runtime/rust_decoder/src/container.rs` byte-for-byte.
 */

import { decodeMsgPack, decompressZstd } from "./zstd_msgpack.js";

export { decodeMsgPack, decompressZstd };
export const OMNI_MAGIC = "OMNI";
export const OMNI_FORMAT_VERSION = 1;
export const MAGIC_V4 = "OMV4";
export const FORMAT_V4 = 1;
export const MAGIC_AUD4 = Object.freeze([0x4f, 0x41, 0x34, 0x01]);
export const MAGIC_AUD5 = Object.freeze([0x4f, 0x41, 0x35, 0x01]);
export const AUDIO_V5_ADAPTER_PREFIX_BYTES = 128;
export const AUDIO_V4_SAMPLE_RATE = 48000;
export const AUDIO_V4_CHANNELS = 2;
export const AUDIO_V4_DOWNSAMPLE = 3840; // 48000 / 3840 = 12.5 Hz (80 ms per frame)
export const AUDIO_V4_FRAME_MS = 80;
export const AUDIO_V4_DEFAULT_WINDOW_FRAMES = 128;
export const VIDEO_V2_ZERO_DRIFT_FLAG = 0x80;
export const VIDEO_HTL_FRAME_DELAY = 8;

export const OmniRoute = Object.freeze({
  IMAGE_VECTOR: 10, IMAGE_DOCUMENT_UI: 11, IMAGE_PHOTO: 12, IMAGE_ILLUSTRATION: 13,
  AUDIO_SPEECH: 20, AUDIO_MUSIC: 21, AUDIO_AMBIENT_SFX: 22,
  VIDEO_TALKING_HEAD: 30, VIDEO_SCREEN: 31, VIDEO_GENERAL: 32, VIDEO_STATIC_CAM: 33,
});
export const ROUTE_NAMES = Object.freeze(Object.fromEntries(Object.entries(OmniRoute).map(([k, v]) => [v, k])));

export const ChunkType = Object.freeze({
  BASE_SCAFFOLD: 1, SEMANTIC_HINT: 2, ROI_PATCHES: 3, VECTOR_SVG: 4, AUDIO_TOKENS: 5,
  VIDEO_BASE_STREAM: 6, VIDEO_BG_IMAGE: 7, VIDEO_AUDIO_STREAM: 8, VIDEO_MASK_STREAM: 9,
  EXTRA_BLOB: 10, ALPHA_MASK: 11, LOSSLESS_PATCHES: 12, ICC_PROFILE: 13, VIDEO_HDR_METADATA: 14,
});
export const CHUNK_TYPE_NAMES = Object.freeze(Object.fromEntries(Object.entries(ChunkType).map(([k, v]) => [v, k])));
export const ChunkCompression = Object.freeze({ RAW: 0, ZSTD: 1 });

export const routeMediaType = (id) => (id >= 10 && id < 20 ? "image" : id >= 20 && id < 30 ? "audio" : id >= 30 && id < 40 ? "video" : "unknown");

const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) !== 0 ? (0xedb88320 ^ (c >>> 1)) >>> 0 : c >>> 1;
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

export function crc32(bytes, start = 0, end = bytes.length) {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** Parse OmniImage-V4 (`OMV4`) 27-byte header (`>4sBHHBBIIII`) for Microsoft CVPR 2026 DCVC-UF-Intra. */
export function parseV4BitstreamHeader(blob) {
  if (!blob || blob.length < 27) return null;
  if (blob[0] !== 0x4f || blob[1] !== 0x4d || blob[2] !== 0x56 || blob[3] !== 0x34) return null;
  const formatV4 = blob[4];
  if (formatV4 !== FORMAT_V4) return null;
  const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
  const origH = dv.getUint16(5, false), origW = dv.getUint16(7, false);
  const qp = blob[9], flags = blob[10];
  const [gainBytes, zBytes, yBytes, res8Bytes] = [11, 15, 19, 23].map((o) => dv.getUint32(o, false));
  const gainOffset = 27, zOffset = gainOffset + gainBytes, yOffset = zOffset + zBytes, res8Offset = yOffset + yBytes;
  if (res8Offset + res8Bytes > blob.length) return null;
  return {
    formatV4, origH, origW,
    paddedH: Math.ceil(origH / 64) * 64, paddedW: Math.ceil(origW / 64) * 64,
    qp, flags, hasRes8: (flags & 0x01) !== 0, uniformGain: (flags & 0x02) !== 0,
    gainBytes, zBytes, yBytes, res8Bytes,
    gainOffset, zOffset, yOffset, res8Offset,
  };
}

function _indexAudioWindows(blob, dv, tokOff, codedFlag, nCodebooks, windowFrames, totalFrames12_5Hz, channelStream) {
  const chunks = [];
  if (codedFlag === 1) {
    if (tokOff + 2 > blob.length) return null;
    const ransChunksCount = dv.getUint16(tokOff, false);
    let off = tokOff + 2;
    for (let ci = 0; ci < ransChunksCount; ci++) {
      if (off + 4 > blob.length) return null;
      const clen = dv.getUint32(off, false); off += 4;
      if (off + clen > blob.length) return null;
      const startFrame = ci * windowFrames;
      const tFrames = Math.min(windowFrames, Math.max(0, totalFrames12_5Hz - startFrame));
      chunks.push({
        subIndex: ci, channelStream, numCodebooks: nCodebooks, tFrames, windowFrames, codedWithPredictor: true,
        startFrame, startMs: startFrame * AUDIO_V4_FRAME_MS, endMs: (startFrame + tFrames) * AUDIO_V4_FRAME_MS, byteOffset: off, byteLen: clen,
      });
      off += clen;
    }
    return { ransChunksCount, chunks };
  }
  const nWindows = totalFrames12_5Hz === 0 ? 0 : Math.ceil(totalFrames12_5Hz / windowFrames);
  const payloadLen = Math.max(0, blob.length - tokOff);
  for (let wi = 0; wi < nWindows; wi++) {
    const startFrame = wi * windowFrames;
    const tFrames = Math.min(windowFrames, Math.max(0, totalFrames12_5Hz - startFrame));
    chunks.push({
      subIndex: wi, channelStream, numCodebooks: nCodebooks, tFrames, windowFrames, codedWithPredictor: false,
      startFrame, startMs: startFrame * AUDIO_V4_FRAME_MS, endMs: (startFrame + tFrames) * AUDIO_V4_FRAME_MS, byteOffset: tokOff, byteLen: payloadLen,
    });
  }
  return { ransChunksCount: 0, chunks };
}

/** Parse OmniAudio-V4 (`OA4\x01`) 20-byte header (`>4sBBHIfI`) and index seekable 12.5 Hz stereo windows. */
export function parseAudioV4Stream(blob) {
  if (!blob || blob.length < 20 || MAGIC_AUD4.some((b, i) => blob[i] !== b)) return null;
  const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
  const nCodebooks = blob[4], codedFlag = blob[5];
  const rawWin = dv.getUint16(6, false), windowFrames = rawWin === 0 ? AUDIO_V4_DEFAULT_WINDOW_FRAMES : rawWin;
  const totalFrames12_5Hz = dv.getUint32(8, false), headroomScale = dv.getFloat32(12, false), origSamples48k = dv.getUint32(16, false);
  const durationMs = Math.floor((origSamples48k * 1000 + AUDIO_V4_SAMPLE_RATE / 2) / AUDIO_V4_SAMPLE_RATE);
  const indexed = _indexAudioWindows(blob, dv, 20, codedFlag, nCodebooks, windowFrames, totalFrames12_5Hz, "stereo_48k");
  if (!indexed) return null;
  return {
    header: {
      nCodebooks, codedWithPredictor: codedFlag === 1, windowFrames, totalFrames12_5Hz, headroomScale, origSamples48k,
      sampleRate: AUDIO_V4_SAMPLE_RATE, channels: AUDIO_V4_CHANNELS, durationMs, ransChunksCount: indexed.ransChunksCount,
    },
    chunks: indexed.chunks,
  };
}

/** Parse OmniAudio-V5 (`OA5\x01`) 26-byte header (`>4sBBHHIfIHH`) and index seekable 12.5 Hz stereo windows. */
export function parseAudioV5Stream(blob) {
  if (!blob || blob.length < 26 || MAGIC_AUD5.some((b, i) => blob[i] !== b)) return null;
  const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
  const codedFlag = blob[4], depthLutLen = blob[5];
  const rawWin = dv.getUint16(6, false), windowFrames = rawWin === 0 ? AUDIO_V4_DEFAULT_WINDOW_FRAMES : rawWin;
  const nDriftChunks = dv.getUint16(8, false), totalFrames12_5Hz = dv.getUint32(10, false);
  const headroomScale = dv.getFloat32(14, false), origSamples48k = dv.getUint32(18, false);
  const depthsZlibLen = dv.getUint16(22, false), driftBytesLen = dv.getUint16(24, false);
  const tokOff = 26 + AUDIO_V5_ADAPTER_PREFIX_BYTES + driftBytesLen + depthsZlibLen;
  if (tokOff > blob.length) return null;
  const durationMs = Math.floor((origSamples48k * 1000 + AUDIO_V4_SAMPLE_RATE / 2) / AUDIO_V4_SAMPLE_RATE);
  const indexed = _indexAudioWindows(blob, dv, tokOff, codedFlag, 28, windowFrames, totalFrames12_5Hz, "stereo_48k_v5");
  if (!indexed) return null;
  return {
    header: {
      codedWithPredictor: codedFlag === 1, depthLutLen, windowFrames, nDriftChunks, totalFrames12_5Hz, headroomScale,
      origSamples48k, depthsZlibLen, driftBytesLen, sampleRate: AUDIO_V4_SAMPLE_RATE, channels: AUDIO_V4_CHANNELS,
      durationMs, ransChunksCount: indexed.ransChunksCount,
    },
    chunks: indexed.chunks,
  };
}

/** Parse 13-byte header (`>HHBII`) of an OmniVideo-V4 DCVC-UF HT-L 8-frame v2 zero-drift chunk. */
export function parseVideoChunkV2Header(blob) {
  if (!blob || blob.length < 13) return null;
  const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
  const origH = dv.getUint16(0, false), origW = dv.getUint16(2, false);
  const qpFlag = blob[4];
  const isV2ZeroDrift = (qpFlag & VIDEO_V2_ZERO_DRIFT_FLAG) !== 0;
  const qp = qpFlag & 0x7f;
  const zBytes = dv.getUint32(5, false), yBytes = dv.getUint32(9, false);
  const zOffset = 13, yOffset = zOffset + zBytes;
  if (yOffset + yBytes > blob.length) return null;
  return {
    origH, origW, paddedH: Math.ceil(origH / 64) * 64, paddedW: Math.ceil(origW / 64) * 64,
    qp, isV2ZeroDrift, zBytes, yBytes, zOffset, yOffset,
  };
}

function indexVideoDcvcGops(blob, fps) {
  let rec;
  try { rec = decodeMsgPack(blob); } catch { return { encodedSize: null, gops: [] }; }
  const ew = Number(rec?.ew || 0), eh = Number(rec?.eh || 0);
  const encodedSize = ew > 0 && eh > 0 ? [ew, eh] : null;
  const streamQp = Number.isFinite(rec?.qp) ? Number(rec.qp) : null;
  const rawGops = Array.isArray(rec?.gops) ? rec.gops : [], fpsSafe = fps > 0 ? fps : 30.0;
  let curFrame = 0;
  const gops = rawGops.map((g, gi) => {
    const chunkList = Array.isArray(g?.chunks) ? g.chunks : [];
    let v2ZeroDriftChunks = 0;
    let gopQp = streamQp;
    const dcvcChunkBytes = chunkList.map((c) => {
      if (!(c instanceof Uint8Array)) return 0;
      const ch = parseVideoChunkV2Header(c);
      if (ch) {
        if (ch.isV2ZeroDrift) v2ZeroDriftChunks++;
        if (gopQp === null) gopQp = ch.qp;
      }
      return c.length;
    });
    const pFrames = Array.isArray(g?.valids)
      ? g.valids.reduce((a, v) => a + Number(v || 0), 0)
      : dcvcChunkBytes.length * VIDEO_HTL_FRAME_DELAY;
    const frameCount = 1 + pFrames;
    const entry = {
      gopIndex: gi, startFrame: curFrame, frameCount,
      startMs: Math.round((curFrame * 1000) / fpsSafe),
      endMs: Math.round(((curFrame + frameCount) * 1000) / fpsSafe),
      iFrameBytes: g?.i_frame instanceof Uint8Array ? g.i_frame.length : 0,
      dcvcChunkCount: dcvcChunkBytes.length, dcvcChunkBytes,
      v2ZeroDriftChunks, qp: gopQp,
      iFrameBlob: g?.i_frame instanceof Uint8Array ? g.i_frame : null,
      chunkBlobs: chunkList, resets: Array.isArray(g?.resets) ? g.resets : [], valids: Array.isArray(g?.valids) ? g.valids : [],
    };
    curFrame += frameCount;
    return entry;
  });
  return { encodedSize, gops };
}

export class OmniContainer {
  constructor(raw, version, flags, header, chunks, headerBytes, storedChunkSizes) {
    Object.assign(this, {
      raw, version, flags, header, chunks, headerBytes, storedChunkSizes,
      totalBytes: raw.length, imageV4: null, audioV4: null, audioV5: null, audioChunks: [], videoGops: [], videoEncodedSize: null,
    });
    this._buildModalityIndex();
  }

  get compressionRatio() {
    return this.header.original_size_bytes > 0 && this.totalBytes > 0
      ? Math.round((this.header.original_size_bytes / this.totalBytes) * 100) / 100
      : 0;
  }

  findChunkIndex(typeId) { return this.chunks.findIndex((c) => c.chunkType === typeId); }

  readChunk(index) {
    const e = this.chunks[index];
    if (!e) throw new RangeError(`Chunk index ${index} out of bounds (len=${this.chunks.length})`);
    const slice = this.raw.subarray(e.payloadOffset, e.payloadOffset + e.payloadLen);
    return e.compressed ? decompressZstd(slice) : slice;
  }

  getChunk(typeId) { const i = this.findChunkIndex(typeId); return i >= 0 ? this.readChunk(i) : null; }

  _buildModalityIndex() {
    const base = this.getChunk(ChunkType.BASE_SCAFFOLD);
    if (base) this.imageV4 = parseV4BitstreamHeader(base);
    const audBlob = this.getChunk(ChunkType.AUDIO_TOKENS);
    if (audBlob) {
      const parsedAudio = parseAudioV4Stream(audBlob);
      if (parsedAudio) {
        this.audioV4 = parsedAudio.header;
        this.audioChunks = parsedAudio.chunks;
      } else {
        const parsedV5 = parseAudioV5Stream(audBlob);
        if (parsedV5) {
          this.audioV5 = parsedV5.header;
          this.audioChunks = parsedV5.chunks;
        }
      }
    }
    if (this.header.media_type === "video" && this.header.extra?.codec === "omni_video_dcvc_uf") {
      const blob = this.getChunk(ChunkType.VIDEO_BASE_STREAM);
      if (blob) {
        const { encodedSize, gops } = indexVideoDcvcGops(blob, this.header.fps);
        this.videoEncodedSize = encodedSize; this.videoGops = gops;
      }
    }
  }

  seekMs(targetMs) {
    const t = Math.max(0, Math.floor(targetMs));
    if (this.header.media_type === "video" && this.videoGops.length > 0) {
      let chosen = this.videoGops[0];
      for (const g of this.videoGops) if (t >= g.startMs) chosen = g; else break;
      return {
        found: true, mediaType: "video", chunkIndex: Math.max(0, this.findChunkIndex(ChunkType.VIDEO_BASE_STREAM)),
        subIndex: chosen.gopIndex, startMs: chosen.startMs, endMs: chosen.endMs, frameIndex: chosen.startFrame,
        byteOffset: 0, byteLength: chosen.iFrameBytes + chosen.dcvcChunkBytes.reduce((a, b) => a + b, 0),
      };
    }
    if (this.header.media_type === "audio" && this.audioChunks.length > 0) {
      let chosen = this.audioChunks[0];
      for (const c of this.audioChunks) if (t >= c.startMs) chosen = c; else break;
      return {
        found: true, mediaType: "audio", chunkIndex: Math.max(0, this.findChunkIndex(ChunkType.AUDIO_TOKENS)),
        subIndex: chosen.subIndex, startMs: chosen.startMs, endMs: chosen.endMs, frameIndex: chosen.startFrame,
        byteOffset: chosen.byteOffset, byteLength: chosen.byteLen,
      };
    }
    const f = this.chunks[0];
    return f
      ? { found: true, mediaType: this.header.media_type, chunkIndex: 0, subIndex: 0, startMs: 0, endMs: Math.max(0, this.header.duration_ms || 0), frameIndex: 0, byteOffset: f.payloadOffset, byteLength: f.payloadLen }
      : { found: false, mediaType: this.header.media_type, chunkIndex: 0, subIndex: 0, startMs: 0, endMs: 0, frameIndex: 0, byteOffset: 0, byteLength: 0 };
  }
}

export function parseOmniContainer(buffer) {
  const raw = buffer instanceof Uint8Array ? buffer : ArrayBuffer.isView(buffer) ? new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength) : new Uint8Array(buffer);
  if (raw.length < 17) throw new Error("Invalid .omni file: too short (< 17 bytes)");
  const magic = String.fromCharCode(raw[0], raw[1], raw[2], raw[3]);
  if (magic !== OMNI_MAGIC) throw new Error(`Invalid .omni magic bytes: ${JSON.stringify(magic)}`);

  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const payloadEnd = raw.length - 4, expectedCrc = dv.getUint32(payloadEnd, false), actualCrc = crc32(raw, 0, payloadEnd);
  if (actualCrc !== expectedCrc) throw new Error(`Corrupted .omni file: CRC32 mismatch (0x${actualCrc.toString(16)} != 0x${expectedCrc.toString(16)})`);

  const version = raw[4], flags = raw[5], routeByte = raw[6];
  if (version !== OMNI_FORMAT_VERSION) throw new Error(`Unsupported .omni format version: ${version}`);
  const headerLen = dv.getUint32(7, false);
  let offset = 11;
  if (offset + headerLen + 2 > payloadEnd) throw new Error("Invalid .omni file: header exceeds bounds");
  const hDict = decodeMsgPack(decompressZstd(raw.subarray(offset, offset + headerLen)));
  offset += headerLen;

  const routeId = Number(hDict.route ?? routeByte);
  const header = {
    route: routeId, route_name: String(hDict.route_name ?? ROUTE_NAMES[routeId] ?? "UNKNOWN"),
    media_type: String(hDict.media_type ?? routeMediaType(routeId)),
    quality: Number(hDict.quality ?? 50), width: Number(hDict.w ?? 0), height: Number(hDict.h ?? 0),
    fps: Number(hDict.fps ?? 0), sample_rate: Number(hDict.sr ?? 0), channels: Number(hDict.ch ?? 0),
    duration_ms: Number(hDict.dur ?? 0), original_size_bytes: Number(hDict.orig_sz ?? 0),
    original_format: String(hDict.orig_fmt ?? ""), model_id: String(hDict.model ?? ""), extra: hDict.extra ?? {},
  };

  const numChunks = dv.getUint16(offset, false); offset += 2;
  const headerBytes = offset, storedChunkSizes = { HEADER: headerBytes }, chunks = [];
  for (let i = 0; i < numChunks; i++) {
    if (offset + 6 > payloadEnd) throw new Error(`Truncated chunk ${i} header`);
    const chunkType = raw[offset], compFlag = raw[offset + 1], payloadLen = dv.getUint32(offset + 2, false);
    offset += 6;
    if (offset + payloadLen > payloadEnd) throw new Error(`Chunk ${i} payload exceeds bounds`);
    const chunkTypeName = CHUNK_TYPE_NAMES[chunkType] ?? `CHUNK_${chunkType}`;
    chunks.push({ index: i, chunkType, chunkTypeName, compressed: compFlag === ChunkCompression.ZSTD, payloadOffset: offset, payloadLen });
    storedChunkSizes[chunkTypeName] = (storedChunkSizes[chunkTypeName] || 0) + payloadLen + 6;
    offset += payloadLen;
  }
  return new OmniContainer(raw, version, flags, header, chunks, headerBytes, storedChunkSizes);
}
