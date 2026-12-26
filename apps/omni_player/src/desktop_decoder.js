/**
 * desktop_decoder.js — Tauri offline wrapper around synced `web_player/omni_decoder.js`.
 * Routes model assets through Rust disk cache and decodes all image, audio, and video inputs locally.
 */
import { OmniOfflineDecoder, PRESET_QUALITIES } from "./decoder/omni_decoder.js";
import { parseOmniFile } from "./decoder/omni_parser.js";

export { PRESET_QUALITIES };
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
    const fps = 30, total = Math.min(maxFrames || 600, Math.max(1, Math.round(dur * fps)));
    const cv = document.createElement("canvas"); cv.width = width; cv.height = height;
    const ctx = cv.getContext("2d", { willReadFrequently: true }), framesRgba = [];
    for (let i = 0; i < total; i++) {
      const t = Math.min(Math.max(0, dur - 0.002), i / fps);
      if (Math.abs(v.currentTime - t) >= 1e-4 || v.readyState < 2) {
        await new Promise((res, rej) => {
          let done = false; const fin = (fn) => { if (done) return; done = true; clearTimeout(tm); v.onseeked = v.onerror = null; fn(); };
          const tm = setTimeout(() => fin(res), 4000); v.onseeked = () => fin(res); v.onerror = () => fin(() => rej(new Error("Video seek failed"))); v.currentTime = t;
        });
      }
      ctx.drawImage(v, 0, 0, width, height);
      framesRgba.push(new Uint8ClampedArray(ctx.getImageData(0, 0, width, height).data));
      if (i % 4 === 0 || i + 1 === total) onStatus(`Extracting video frame ${i + 1}/${total}…`, 6 + Math.round(((i + 1) / total) * 14));
    }
    return { framesRgba, width, height, fps };
  } finally { v.pause(); v.removeAttribute("src"); v.load(); URL.revokeObjectURL(url); }
}

async function decodeVideoSource({ path, bytes, name }, onStatus = () => {}, maxFrames = null) {
  const tauri = getTauri();
  if (path && tauri?.core?.invoke) {
    try {
      const buf = toBuf(await tauri.core.invoke("decode_video_native", { path, maxFrames })), dv = new DataView(buf);
      const width = dv.getUint32(0, true), height = dv.getUint32(4, true), fps = dv.getFloat32(8, true), n = dv.getUint32(12, true), stride = width * height * 4;
      const framesRgba = Array.from({ length: n }, (_, i) => new Uint8ClampedArray(buf, 16 + i * stride, stride));
      return { framesRgba, width, height, fps };
    } catch (err) {
      if (!String(err).includes("ERR_NO_FFMPEG")) throw err;
      bytes = bytes || await readPathBytes(path);
    }
  }
  if (!bytes) throw new Error(`Missing video bytes for ${name || "file"}`);
  return extractVideoFramesBrowser(new Blob([bytes], { type: VID_MIMES[extOf(name)] || "video/mp4" }), onStatus, maxFrames || 600);
}

export class DesktopOmniDecoder extends OmniOfflineDecoder {
  constructor(precision = "auto") { super(HF_MODELS_BASE, precision); configureOnnxRuntime(); }
  async init(onStatus = () => {}) {
    configureOnnxRuntime(); const res = await super.init(onStatus);
    onStatus(this.hasWebGPU ? `WebGPU Ready${this.hasF16 ? " (FP16)" : ""} (Local)` : "WASM SIMD Ready (Local)");
    return res;
  }
  async _fetchCached(relPath, onStatus = () => {}, label = relPath) {
    const tauri = getTauri();
    if (!tauri?.core?.invoke) return super._fetchCached(relPath, onStatus, label);
    let unlisten = null;
    try {
      if (tauri.event?.listen) unlisten = await tauri.event.listen("model-download-progress", ({ payload: p }) => {
        if (!p || p.relPath !== relPath) return;
        onStatus(p.total > 0 ? `Downloading ${p.label || label} (${(p.loaded / 1048576).toFixed(1)} / ${(p.total / 1048576).toFixed(1)} MB, ${p.pct}%)` : `Downloading ${p.label || label} (${(p.loaded / 1048576).toFixed(1)} MB)…`, p.total > 0 ? p.pct : null);
      });
      onStatus(`Loading ${label}…`, null);
      return new Uint8Array(toBuf(await tauri.core.invoke("fetch_model_asset", { relPath, label })));
    } finally { if (typeof unlisten === "function") unlisten(); }
  }
  async loadSession(name, onStatus = () => {}, precOverride = null, forceWasm = false) {
    configureOnnxRuntime();
    try { return await super.loadSession(name, onStatus, precOverride, forceWasm); }
    catch (err) {
      if (!forceWasm) { this.provider = "wasm"; return super.loadSession(name, onStatus, name.startsWith("image_pulse_") || name === "audio_v7_prior" ? "fp32" : "int8", true); }
      throw err;
    }
  }
  async encodePhotoToOmni(src, optsOrName = {}, opts = {}, onStatus = () => {}) {
    const leg = src instanceof Uint8Array, entry = leg ? { bytes: src, name: optsOrName, origBytes: src.byteLength } : src;
    const cfg = leg ? opts : optsOrName, cb = leg ? onStatus : (typeof opts === "function" ? opts : onStatus);
    const quality = cfg.quality ?? (PRESET_QUALITIES[cfg.preset || "balanced"]?.image ?? 42), origBytes = entry.origBytes || entry.bytes?.byteLength || 0;
    cb(`Decoding ${entry.name} pixels…`, 8);
    const { rgba, width, height, fmt } = await decodeImageBytesToRgba(entry.bytes, entry.name, entry.path || null);
    const enc = await this.encodeRgbaToOmni(rgba, width, height, { quality, origBytes, origFmt: fmt }, cb);
    return { kind: "image", encoded: true, omniBytes: enc.omniBytes, parsed: parseOmniFile(enc.omniBytes), origBytes, quality, image: { width, height, rgba: enc.decodedRgba, decodeMs: enc.encodeMs, psnrDb: enc.psnrDb, qp: enc.qp } };
  }
  async encodeAudioFileToOmni(entry, { preset = "balanced", quality = null } = {}, onStatus = () => {}) {
    const q = quality ?? (PRESET_QUALITIES[preset]?.audio ?? 32), origBytes = entry.origBytes || entry.bytes?.byteLength || 0;
    onStatus(`Decoding ${entry.name} audio…`, 8);
    const { left, right, sampleRate } = await decodeAudioSource(entry);
    const enc = await this.encodeAudioToOmni(left, right, sampleRate, { quality: q, origBytes, origFmt: extOf(entry.name) }, onStatus);
    return { kind: "audio", encoded: true, omniBytes: enc.omniBytes, parsed: parseOmniFile(enc.omniBytes), origBytes, quality: q, encodeMs: enc.encodeMs, kbps: enc.kbps, audio: enc.audio };
  }
  async encodeVideoFileToOmni(entry, { preset = "balanced", quality = null, maxFrames = null } = {}, onStatus = () => {}, onFrame = () => {}) {
    const q = quality ?? (PRESET_QUALITIES[preset]?.video ?? 32), origBytes = entry.origBytes || entry.bytes?.byteLength || 0;
    onStatus(`Decoding ${entry.name} video frames…`, 6);
    const { framesRgba, width, height, fps } = await decodeVideoSource(entry, onStatus, maxFrames);
    let audioLeft = null, audioRight = null, audioSampleRate = 48000;
    try { const a = await decodeAudioSource(entry); if (a?.left?.length) { audioLeft = a.left; audioRight = a.right; audioSampleRate = a.sampleRate; } } catch {}
    const enc = await this.encodeVideoToOmni({ framesRgba, width, height, fps, audioLeft, audioRight, audioSampleRate }, { quality: q, origBytes, origFmt: extOf(entry.name) }, onStatus, onFrame);
    return { kind: "video", encoded: true, omniBytes: enc.omniBytes, parsed: parseOmniFile(enc.omniBytes), origBytes, quality: q, encodeMs: enc.encodeMs, qp: enc.qp, video: enc.video };
  }
}
