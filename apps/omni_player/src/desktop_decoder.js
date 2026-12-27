/**
 * desktop_decoder.js — Tauri offline wrapper around synced `web_player/omni_decoder.js`.
 * Routes model assets through Rust disk cache and decodes all image, audio, and video inputs locally.
 */
import { OmniOfflineDecoder, PRESET_QUALITIES, friendlyAssetLabel, friendlyErrorMessage } from "./decoder/omni_decoder.js";
import { parseOmniFile } from "./decoder/omni_parser.js";
import { decodeMetaPriorPrefix, PulseRansDecoder } from "./decoder/pulse_rans.js";

export { PRESET_QUALITIES, friendlyErrorMessage };
export const HF_MODELS_BASE = "https://huggingface.co/evan1liu/omnicodec-weights/resolve/main/exported_decoders";
export const getTauri = () => (typeof window !== "undefined" && window.__TAURI__ ? window.__TAURI__ : null);

const IMG_MIMES = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp", heic: "image/heic", heif: "image/heif", avif: "image/avif", bmp: "image/bmp", gif: "image/gif", tif: "image/tiff", tiff: "image/tiff" };
const VID_MIMES = { mp4: "video/mp4", mov: "video/quicktime", m4v: "video/mp4", webm: "video/webm", mkv: "video/x-matroska", avi: "video/x-msvideo", ts: "video/mp2t", mts: "video/mp2t" };
const extOf = (n = "") => (n.includes(".") ? n.split(".").pop().toLowerCase() : "");
const toBuf = (raw) => (raw instanceof ArrayBuffer ? raw : raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
const readPathBytes = async (path) => new Uint8Array(toBuf(await getTauri().core.invoke("read_local_file", { path })));

export function configureOnnxRuntime() {
  const ort = globalThis.ort;
  if (!ort?.env) return;
  ort.env.logLevel = "error";
  if (ort.env.wasm) { ort.env.wasm.wasmPaths = new URL("./ort/", window.location.href).href; if (!globalThis.crossOriginIsolated) ort.env.wasm.numThreads = 1; }
}

export async function decodeImageBytesToRgba(bytes, fileName = "", path = null) {
  const ext = extOf(fileName) || "png", tauri = getTauri();
  if (path && tauri?.core?.invoke) {
    try {
      const buf = toBuf(await tauri.core.invoke("decode_image_to_rgba", { path })), dv = new DataView(buf), width = dv.getUint32(0, true), height = dv.getUint32(4, true);
      return { rgba: new Uint8ClampedArray(buf, 8, width * height * 4), width, height, fmt: ext };
    } catch (err) {
      if (!bytes) { try { bytes = await readPathBytes(path); } catch {} }
      if (!bytes) throw err;
    }
  }
  const blob = new Blob([bytes], { type: IMG_MIMES[ext] || "image/png" });
  let width, height, drawSrc, cleanup = () => {};
  if (typeof createImageBitmap === "function") {
    const bmp = await createImageBitmap(blob); width = bmp.width; height = bmp.height; drawSrc = bmp; cleanup = () => bmp.close();
  } else {
    const url = URL.createObjectURL(blob);
    const img = await new Promise((res, rej) => { const el = new Image(); el.onload = () => res(el); el.onerror = () => rej(new Error("Unsupported image format")); el.src = url; });
    width = img.naturalWidth; height = img.naturalHeight; drawSrc = img; cleanup = () => URL.revokeObjectURL(url);
  }
  try {
    const cv = document.createElement("canvas"); cv.width = width; cv.height = height;
    const ctx = cv.getContext("2d", { willReadFrequently: true }); ctx.drawImage(drawSrc, 0, 0);
    return { rgba: ctx.getImageData(0, 0, width, height).data, width, height, fmt: ext };
  } finally { cleanup(); }
}

async function decodeAudioWebAudio(bytes) {
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) throw new Error("Web Audio API unavailable");
  let ctx; try { ctx = new AC({ sampleRate: 48000 }); } catch { ctx = new AC(); }
  try {
    const dec = await ctx.decodeAudioData(toBuf(bytes).slice(0)), left = dec.getChannelData(0).slice();
    return { left, right: (dec.numberOfChannels > 1 ? dec.getChannelData(1) : left).slice(), sampleRate: dec.sampleRate };
  } finally { ctx.close().catch(() => {}); }
}

async function decodeAudioSource({ path, bytes, name }) {
  const tauri = getTauri();
  if (path && tauri?.core?.invoke) {
    try {
      const buf = toBuf(await tauri.core.invoke("decode_audio_to_pcm48k", { path })), dv = new DataView(buf), sampleRate = dv.getUint32(0, true), n = dv.getUint32(4, true);
      return { left: new Float32Array(buf, 8, n), right: new Float32Array(buf, 8 + n * 4, n), sampleRate };
    } catch (err) {
      try { return await decodeAudioWebAudio(bytes || await readPathBytes(path)); } catch { throw err; }
    }
  }
  if (!bytes) throw new Error(`Missing audio bytes for ${name || "file"}`);
  return decodeAudioWebAudio(bytes);
}

async function extractVideoFramesBrowser(blob, onStatus = () => {}, maxFrames = 600) {
  const url = URL.createObjectURL(blob), v = document.createElement("video");
  v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = url;
  try {
    await new Promise((res, rej) => {
      const fin = (fn) => { v.onloadeddata = v.oncanplay = v.onerror = null; fn(); };
      v.onloadeddata = v.oncanplay = () => { if (v.readyState >= 2) fin(res); };
      v.onerror = () => fin(() => rej(new Error("Browser could not decode this video format (install ffmpeg for MKV/AVI/HEVC)")));
      if (v.readyState >= 2) fin(res);
    });
    const width = v.videoWidth & ~1, height = v.videoHeight & ~1, dur = v.duration;
    if (width < 2 || height < 2 || !Number.isFinite(dur) || dur <= 0) throw new Error("Invalid video metadata");
    const cv = document.createElement("canvas"); cv.width = width; cv.height = height;
    const ctx = cv.getContext("2d", { willReadFrequently: true }), framesRgba = [];
    if (typeof v.requestVideoFrameCallback === "function") {
      try {
        await new Promise((res, rej) => {
          let done = false; const fin = (fn) => { if (done) return; done = true; v.onended = v.onerror = null; fn(); };
          const onFr = (_, meta) => {
            if (done) return;
            ctx.drawImage(v, 0, 0, width, height); framesRgba.push(ctx.getImageData(0, 0, width, height).data);
            if (framesRgba.length % 4 === 1) onStatus(`Reading video (${framesRgba.length} frames)…`, 6 + Math.min(14, Math.round((meta.mediaTime / dur) * 14)));
            if (framesRgba.length >= (maxFrames || 600) || v.ended) { v.pause(); fin(res); } else v.requestVideoFrameCallback(onFr);
          };
          v.onended = () => fin(res); v.onerror = () => fin(() => rej(new Error("Video playback failed")));
          v.currentTime = 0; v.requestVideoFrameCallback(onFr); v.play().catch(rej);
        });
        if (framesRgba.length > 0) return { framesRgba, width, height, fps: Math.max(1, Math.min(60, Math.round(framesRgba.length / Math.max(0.1, dur)))) };
      } catch { framesRgba.length = 0; v.pause(); }
    }
    const fps = 30, total = Math.min(maxFrames || 600, Math.max(1, Math.round(dur * fps)));
    for (let i = 0; i < total; i++) {
      const t = Math.min(Math.max(0, dur - 0.002), i / fps);
      if (Math.abs(v.currentTime - t) >= 1e-4 || v.readyState < 2) {
        await new Promise((res, rej) => {
          let done = false; const fin = (fn) => { if (done) return; done = true; clearTimeout(tm); v.onseeked = v.onerror = null; fn(); };
          const tm = setTimeout(() => fin(res), 4000); v.onseeked = () => fin(res); v.onerror = () => fin(() => rej(new Error("Video seek failed"))); v.currentTime = t;
        });
      }
      ctx.drawImage(v, 0, 0, width, height);
      framesRgba.push(ctx.getImageData(0, 0, width, height).data);
      if (i % 4 === 0 || i + 1 === total) onStatus(`Reading video (${i + 1}/${total} frames)…`, 6 + Math.round(((i + 1) / total) * 14));
    }
    return { framesRgba, width, height, fps };
  } finally { v.pause(); v.removeAttribute("src"); v.load(); URL.revokeObjectURL(url); }
}

const colorMetaFromMode = (m) => m === 1 ? { is_hdr: true, color_transfer: "arib-std-b67", color_primaries: "bt2020", color_space: "bt2020nc", color_range: "tv" } : m === 2 ? { is_hdr: true, color_transfer: "smpte2084", color_primaries: "bt2020", color_space: "bt2020nc", color_range: "tv" } : m === 3 ? { is_hdr: false, color_transfer: "bt709", color_primaries: "bt2020", color_space: "bt2020nc", color_range: "tv" } : m === 4 ? { is_hdr: false, color_transfer: "iec61966-2-1", color_primaries: "smpte432", color_space: "bt709", color_range: "tv" } : null;

async function decodeVideoSource({ path, bytes, name }, onStatus = () => {}, maxFrames = null) {
  const tauri = getTauri();
  if (path && tauri?.core?.invoke) {
    try {
      const buf = toBuf(await tauri.core.invoke("decode_video_native", { path, maxFrames })), dv = new DataView(buf);
      const width = dv.getUint32(0, true), height = dv.getUint32(4, true), fps = dv.getFloat32(8, true), n = dv.getUint32(12, true), colorMode = dv.getUint32(16, true), stride = width * height * 4;
      const framesRgba = Array.from({ length: n }, (_, i) => new Uint8ClampedArray(buf, 20 + i * stride, stride));
      return { framesRgba, width, height, fps, colorMeta: colorMetaFromMode(colorMode) };
    } catch (err) {
      if (!String(err).includes("ERR_NO_FFMPEG")) throw err;
      bytes = bytes || await readPathBytes(path);
    }
  }
  if (!bytes) throw new Error(`Missing video bytes for ${name || "file"}`);
  return extractVideoFramesBrowser(new Blob([bytes], { type: VID_MIMES[extOf(name)] || "video/mp4" }), onStatus, maxFrames || 600);
}

const UTF8_ENC = new TextEncoder(), UTF8_DEC = new TextDecoder();
function packOrtReq(key, feeds) {
  const kb = UTF8_ENC.encode(key), entries = Object.entries(feeds); let sz = 8 + kb.length;
  const prep = entries.map(([name, t]) => { const nb = UTF8_ENC.encode(name), isI64 = t.type === "int64" || t.data instanceof BigInt64Array, raw = new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength); sz += 8 + nb.length + t.dims.length * 8 + raw.byteLength; return { nb, isI64, dims: t.dims, raw }; });
  const out = new Uint8Array(sz), dv = new DataView(out.buffer); let o = 0;
  dv.setUint32(o, kb.length, true); o += 4; out.set(kb, o); o += kb.length; dv.setUint32(o, prep.length, true); o += 4;
  for (const p of prep) { dv.setUint16(o, p.nb.length, true); o += 2; out.set(p.nb, o); o += p.nb.length; out[o++] = p.isI64 ? 1 : 0; out[o++] = p.dims.length; for (const d of p.dims) { dv.setBigInt64(o, BigInt(d), true); o += 8; } dv.setUint32(o, p.raw.byteLength, true); o += 4; out.set(p.raw, o); o += p.raw.byteLength; }
  return out;
}
function unpackOrtRes(buf) {
  const dv = new DataView(buf), u8 = new Uint8Array(buf), n = dv.getUint32(0, true), out = {}; let o = 4;
  for (let i = 0; i < n; i++) { const nl = dv.getUint16(o, true); o += 2; const name = UTF8_DEC.decode(u8.subarray(o, o + nl)); o += nl; const dt = u8[o++], nd = u8[o++], dims = []; for (let k = 0; k < nd; k++) { dims.push(Number(dv.getBigInt64(o, true))); o += 8; } const bl = dv.getUint32(o, true); o += 4; const sl = buf.slice(o, o + bl); o += bl; out[name] = { type: dt === 1 ? "int64" : "float32", dims, data: dt === 1 ? new BigInt64Array(sl) : new Float32Array(sl) }; }
  return out;
}

export class DesktopOmniDecoder extends OmniOfflineDecoder {
  constructor(precision = "auto") { super(HF_MODELS_BASE, precision); configureOnnxRuntime(); this.useNativeOrt = Boolean(getTauri()?.core?.invoke); }
  async init(onStatus = () => {}) {
    configureOnnxRuntime();
    if (this.useNativeOrt) { this.provider = "native"; onStatus("Ready (Native Engine)"); return { hasWebGPU: false, hasF16: false, provider: "native" }; }
    const res = await super.init(onStatus);
    onStatus(this.hasWebGPU ? "Ready (GPU accelerated)" : "Ready");
    return res;
  }
  async _withDlProgress(relPath, label, onStatus, fn) {
    const tauri = getTauri(), nice = friendlyAssetLabel(label || relPath), batch = onStatus?._dlBatch || null;
    if (batch) batch.begin(relPath);
    let unlisten = null, sawNet = false, finished = false;
    try {
      if (tauri?.event?.listen) unlisten = await tauri.event.listen("model-download-progress", ({ payload: p }) => {
        if (!p || p.relPath !== relPath) return;
        sawNet = true;
        if (batch) { batch.update(relPath, p.loaded, p.total); if (p.pct >= 100 && !finished) { finished = true; batch.finish(relPath); } }
        else onStatus(p.total > 0 ? `Downloading ${nice} (${(p.loaded / 1048576).toFixed(1)} / ${(p.total / 1048576).toFixed(1)} MB, ${Math.min(99, p.pct)}%)` : `Downloading ${nice} (${(p.loaded / 1048576).toFixed(1)} MB)…`, p.total > 0 ? Math.min(99, p.pct) : null);
      });
      if (!batch) onStatus(`Loading ${nice}…`, null);
      return await fn();
    } finally {
      if (typeof unlisten === "function") unlisten();
      if (batch && !finished) { if (sawNet) batch.finish(relPath); else batch.markCached(relPath); }
    }
  }
  async _fetchCached(relPath, onStatus = () => {}, label = relPath) {
    const tauri = getTauri();
    if (!tauri?.core?.invoke) return super._fetchCached(relPath, onStatus, label);
    return this._withDlProgress(relPath, label, onStatus, async () => new Uint8Array(toBuf(await tauri.core.invoke("fetch_model_asset", { relPath, label }))));
  }
  async loadSession(name, onStatus = () => {}, precOverride = null, forceWasm = false, dimHints = null) {
    const tauri = getTauri();
    if (this.useNativeOrt && tauri?.core?.invoke) {
      const preferGpu = name === "audio_v7_dac_decoder" || name === "audio_v7_dac_encoder" || name.startsWith("video_dcvc_uf_") || name.startsWith("image_pulse_");
      const strictFp32 = name.startsWith("video_dcvc_uf_") || name.startsWith("image_pulse_") || name === "audio_v7_prior";
      const suf = preferGpu ? "webgpu.onnx" : this._resolveSuffix(name, precOverride === "fp16" ? "fp32" : precOverride);
      const dTag = dimHints ? Object.entries(dimHints).sort(([a], [b]) => a.localeCompare(b)).map(([k, v]) => `${k}=${v}`).join(",") : "";
      const relPath = `${name}/${name}.${suf}`, cacheKey = `native:${relPath}:${preferGpu}:${strictFp32}:${dTag}`;
      if (this.sessions.has(cacheKey)) return this.sessions.get(cacheKey);
      try {
        const key = await this._withDlProgress(relPath, name, onStatus, () => tauri.core.invoke("native_ort_load", { relPath, label: friendlyAssetLabel(name), preferGpu, dimOverrides: dimHints || null, strictFp32 }));
        const sess = { _nativeKey: key, run: async (feeds) => unpackOrtRes(toBuf(await tauri.core.invoke("native_ort_run", packOrtReq(key, feeds)))) };
        if (dTag) for (const k of Array.from(this.sessions.keys())) if (k.startsWith(`native:${relPath}:`) && k !== cacheKey) this.sessions.delete(k);
        this.sessions.set(cacheKey, sess); return sess;
      } catch { this.useNativeOrt = false; }
    }
    configureOnnxRuntime();
    try { return await super.loadSession(name, onStatus, precOverride, forceWasm); }
    catch (err) {
      if (!forceWasm) { this.provider = "cpu"; return super.loadSession(name, onStatus, name.startsWith("image_pulse_") || name === "audio_v7_prior" ? "fp32" : "int8", true); }
      throw err;
    }
  }
  async _openNativeVideoGop({ sInit, sStep, sDec, v5P }, rfData, h8, w8) {
    const tauri = getTauri();
    if (!this.useNativeOrt || !tauri?.core?.invoke || !sInit?._nativeKey || !sStep?._nativeKey || !sDec?._nativeKey || !v5P?.every((s) => s?._nativeKey)) return null;
    const keys = [sInit._nativeKey, sStep._nativeKey, sDec._nativeKey, ...v5P.map((s) => s._nativeKey)].map((k) => UTF8_ENC.encode(k));
    const rfU8 = new Uint8Array(rfData.buffer, rfData.byteOffset, rfData.byteLength);
    let sz = 12 + rfU8.byteLength; for (const kb of keys) sz += 2 + kb.length;
    const req = new Uint8Array(sz), dv = new DataView(req.buffer); let o = 0;
    for (const kb of keys) { dv.setUint16(o, kb.length, true); o += 2; req.set(kb, o); o += kb.length; }
    dv.setUint32(o, h8 >>> 0, true); o += 4; dv.setUint32(o, w8 >>> 0, true); o += 4; dv.setUint32(o, rfU8.byteLength >>> 0, true); o += 4; req.set(rfU8, o);
    return await tauri.core.invoke("native_video_gop_open", req);
  }
  async _decodeNativeVideoChunk(gopId, { oh, ow, qp, valid, resetMem, skipMem = false, colorMode = 0, yh, yw, zh, zw, zHat, yBytes }) {
    const tauri = getTauri(), zU8 = new Uint8Array(zHat.buffer, zHat.byteOffset, zHat.byteLength), yU8 = yBytes instanceof Uint8Array ? yBytes : new Uint8Array(yBytes);
    const req = new Uint8Array(36 + zU8.byteLength + yU8.byteLength), dv = new DataView(req.buffer); let o = 0;
    dv.setUint32(o, gopId >>> 0, true); o += 4; dv.setUint16(o, oh, true); o += 2; dv.setUint16(o, ow, true); o += 2;
    req[o++] = qp & 0x7f; req[o++] = valid & 0xff; req[o++] = resetMem ? 1 : 0; req[o++] = (skipMem ? 1 : 0) | ((colorMode & 7) << 1);
    dv.setUint32(o, yh >>> 0, true); o += 4; dv.setUint32(o, yw >>> 0, true); o += 4; dv.setUint32(o, zh >>> 0, true); o += 4; dv.setUint32(o, zw >>> 0, true); o += 4;
    dv.setUint32(o, zU8.byteLength >>> 0, true); o += 4; req.set(zU8, o); o += zU8.byteLength;
    dv.setUint32(o, yU8.byteLength >>> 0, true); o += 4; req.set(yU8, o);
    const buf = toBuf(await tauri.core.invoke("native_video_chunk_decode", req)), rdv = new DataView(buf), nF = rdv.getUint32(0, true), stride = oh * ow * 4;
    return Array.from({ length: nF }, (_, i) => new Uint8ClampedArray(buf, 4 + i * stride, stride));
  }
  async _closeNativeVideoGop(gopId) {
    const tauri = getTauri();
    if (gopId != null && tauri?.core?.invoke) try { await tauri.core.invoke("native_video_gop_close", { gopId }); } catch {}
  }
  async _decodePulseZAndScales(stream, qp, cz, zh, zw, tables) {
    const tauri = getTauri();
    if (!tauri?.core?.invoke) return super._decodePulseZAndScales(stream, qp, cz, zh, zw, tables);
    const { metaIdx, ransBytes } = decodeMetaPriorPrefix(stream, zh, zw, qp, tables), dec = new PulseRansDecoder(ransBytes), nPos = zh * zw;
    const zNhwc = new Int16Array(nPos * cz), zNchw = new Float32Array(cz * nPos), cdfs = metaIdx ? tables.metaPriorCdfs[qp] : tables.zCdfs[qp];
    for (let p = 0; p < nPos; p++) for (let c = 0, base = metaIdx ? metaIdx[p] * cz : 0, ro = p * cz; c < cz; c++) { const s = dec.decodeOne(cdfs[base + c]); zNhwc[ro + c] = s; zNchw[c * nPos + p] = s; }
    const outCh = tables.M * tables.upFactor * tables.upFactor, bias = tables.affineBias[qp], wqT = tables.weightQT;
    const req = new Uint8Array(12 + zNhwc.byteLength + cz * 4 + wqT.byteLength + outCh * 8), dv = new DataView(req.buffer);
    [cz, zh, zw, tables.M, tables.upFactor, tables.inputClip].forEach((v, i) => dv.setUint16(i * 2, v, true));
    let o = 12;
    const put = (arr) => { const u = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength); req.set(u, o); o += u.byteLength; };
    put(zNhwc); put(tables.inputDivisor); put(wqT); put(tables.multiplier); put(bias);
    const raw = new Uint8Array(toBuf(await tauri.core.invoke("fast_pulse_scales", req))), halfSz = raw.length >>> 1;
    return { zNchw, part0: raw.subarray(0, halfSz), part1: raw.subarray(halfSz), dec };
  }
  async _encodeVideoV5Y(ySteps, sSteps) {
    const tauri = getTauri();
    if (!tauri?.core?.invoke) return super._encodeVideoV5Y(ySteps, sSteps);
    const st = ySteps.length, sl = ySteps[0]?.length || 0, req = new Uint8Array(9 + st * sl * 8), dv = new DataView(req.buffer);
    req[0] = st; dv.setUint16(1, 512, true); dv.setUint16(3, 2000, true); dv.setUint32(5, sl, true);
    let o = 9;
    for (let k = 0; k < st; k++) { const a = ySteps[k] instanceof Int32Array ? ySteps[k] : Int32Array.from(ySteps[k]); req.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), o); o += sl * 4; }
    for (let k = 0; k < st; k++) { const a = sSteps[k] instanceof Float32Array ? sSteps[k] : Float32Array.from(sSteps[k]); req.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), o); o += sl * 4; }
    return new Uint8Array(toBuf(await tauri.core.invoke("fast_ovy5_encode", req)));
  }
  async _createVideoV5Decoder(yBytes) {
    const tauri = getTauri();
    if (!tauri?.core?.invoke) return super._createVideoV5Decoder(yBytes);
    const id = await tauri.core.invoke("fast_ovy5_open", yBytes instanceof Uint8Array ? yBytes : new Uint8Array(yBytes));
    return { decodeStep: async (sk) => { const a = sk instanceof Float32Array ? sk : Float32Array.from(sk), req = new Uint8Array(4 + a.byteLength); new DataView(req.buffer).setUint32(0, id, true); req.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), 4); return new Float32Array(toBuf(await tauri.core.invoke("fast_ovy5_step", req))); } };
  }
  async encodePhotoToOmni(src, optsOrName = {}, opts = {}, onStatus = () => {}) {
    const leg = src instanceof Uint8Array, entry = leg ? { bytes: src, name: optsOrName, origBytes: src.byteLength } : src;
    const cfg = leg ? opts : optsOrName, cb = leg ? onStatus : (typeof opts === "function" ? opts : onStatus);
    const quality = cfg.quality ?? (PRESET_QUALITIES[cfg.preset || "balanced"]?.image ?? 42), origBytes = entry.origBytes || entry.bytes?.byteLength || 0;
    cb(`Reading ${entry.name}…`, 8);
    const { rgba, width, height, fmt } = await decodeImageBytesToRgba(entry.bytes, entry.name, entry.path || null);
    const enc = await this.encodeRgbaToOmni(rgba, width, height, { quality, origBytes, origFmt: fmt }, cb);
    return { kind: "image", encoded: true, omniBytes: enc.omniBytes, parsed: parseOmniFile(enc.omniBytes), origBytes, quality, image: { width, height, rgba: enc.decodedRgba, decodeMs: enc.encodeMs, psnrDb: enc.psnrDb, qp: enc.qp } };
  }
  async encodeAudioFileToOmni(entry, { preset = "balanced", quality = null } = {}, onStatus = () => {}) {
    const q = quality ?? (PRESET_QUALITIES[preset]?.audio ?? 32), origBytes = entry.origBytes || entry.bytes?.byteLength || 0;
    onStatus(`Reading audio from ${entry.name}…`, 8);
    const { left, right, sampleRate } = await decodeAudioSource(entry);
    const enc = await this.encodeAudioToOmni(left, right, sampleRate, { quality: q, origBytes, origFmt: extOf(entry.name) }, onStatus);
    return { kind: "audio", encoded: true, omniBytes: enc.omniBytes, parsed: parseOmniFile(enc.omniBytes), origBytes, quality: q, encodeMs: enc.encodeMs, kbps: enc.kbps, audio: enc.audio };
  }
  async encodeVideoFileToOmni(entry, { preset = "balanced", quality = null, maxFrames = null } = {}, onStatus = () => {}, onFrame = () => {}) {
    const q = quality ?? (PRESET_QUALITIES[preset]?.video ?? 32), origBytes = entry.origBytes || entry.bytes?.byteLength || 0;
    onStatus(`Reading video from ${entry.name}…`, 6);
    const { framesRgba, width, height, fps, colorMeta = null } = await decodeVideoSource(entry, onStatus, maxFrames);
    let audioLeft = null, audioRight = null, audioSampleRate = 48000;
    try { const a = await decodeAudioSource(entry); if (a?.left?.length) { audioLeft = a.left; audioRight = a.right; audioSampleRate = a.sampleRate; } } catch {}
    const enc = await this.encodeVideoToOmni({ framesRgba, width, height, fps, audioLeft, audioRight, audioSampleRate, colorMeta }, { quality: q, origBytes, origFmt: extOf(entry.name) }, onStatus, onFrame);
    return { kind: "video", encoded: true, omniBytes: enc.omniBytes, parsed: parseOmniFile(enc.omniBytes), origBytes, quality: q, encodeMs: enc.encodeMs, qp: enc.qp, video: enc.video };
  }
}
