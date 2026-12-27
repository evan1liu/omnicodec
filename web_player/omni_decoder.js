/**
 * omni_decoder.js — 100% Client-Side 3-Modality WebGPU / WASM `.omni` Decoder.
 * Decodes Images (`OI5P`), Audio (`OAV7`), and Video (`omni_video_dcvc_uf` + `OAV7`)
 * locally with ZERO server decode calls, lazy-loaded & IndexedDB-cached ONNX weights.
 */
import { parseOav7Header, parseOmniFile, resolveImageIccColorMode, resolveVideoColorMode } from "./omni_parser.js";
import { decodePulseYPart, decodePulseZAndScales, encodePulseOi5p, packOmniImageV5Container, parseOmpeSidecar } from "./pulse_rans.js";
import {
  AUDIO_PASS_SCHED, ConstrictionAnsDecoder, VideoV5YDecoder, audioLogitsToPgCdf, audioLogitsToV1Cdf,
  buildDcvcMasks4x, computeAdaptiveMsDepths, decodeVideoV4Y, decodeVideoZHat, encodeAudioPg01Body,
  encodeVideoV5Y, encodeVideoZHat, inflateZlib, isVideoV5Y, packOmniAudioV7Container, packOmniVideoV5Container,
  parseOmvtSidecar, resample44100To48000, resample48000To44100, resampleLinearOrSinc,
  rgbChw01ToYcbcrUnshuffle8, rgbFramesToYcbcrUnshuffle, rgbToYcbcrUnshuffle8, roundHalfToEven,
} from "./constriction_rans.js";

const IDB_NAME = "omnicodec_offline_decoders_v5", IDB_STORE = "artifacts", ROI_GAINS = [0.74, 0.94, 1.16, 1.48], PASS_SCHED = AUDIO_PASS_SCHED;
const V5_PRIOR_NAMES = ["video_dcvc_uf_prior_v5_common", "video_dcvc_uf_prior_v5_adaptor_1", "video_dcvc_uf_prior_v5_adaptor_2", "video_dcvc_uf_prior_v5_adaptor_3", "video_dcvc_uf_prior_v5_spatial"];
const yieldUI = () => new Promise((r) => setTimeout(r, 0));
export const PRESET_QUALITIES = { max_compression: { image: 24, audio: 16, video: 16 }, balanced: { image: 42, audio: 32, video: 32 }, highest_quality: { image: 75, audio: 55, video: 65 } };
export function friendlyAssetLabel(n = "") {
  return n.includes("pulse_entropy") ? "image codec data" : n.includes("video_dcvc_uf_tables") ? "video codec data" : n.startsWith("image_pulse_encoder") ? "photo encoder" : n.startsWith("image_pulse_") ? "photo decoder" : n.startsWith("audio_v7_dac_encoder") ? "audio encoder" : n.startsWith("audio_v7_") ? "audio decoder" : n.startsWith("video_dcvc_uf_encoder") ? "video encoder" : n.startsWith("video_") ? "video decoder" : "media engine";
}
export function friendlyErrorMessage(err) {
  const raw = String(err?.message || err || "Unknown error");
  if (typeof console !== "undefined" && console.error) console.error("[OmniCodec]", err);
  if (/CRC32 mismatch/i.test(raw)) return "This .omni file appears corrupted (checksum mismatch).";
  if (/Invalid \.omni magic|too small to be a valid \.omni/i.test(raw)) return "This file is not a valid .omni file.";
  if (/Unsupported \.omni container version/i.test(raw)) return "This .omni file uses a newer format version than this player supports.";
  if (/Unsupported legacy/i.test(raw)) return raw;
  if (/Could not download|Failed downloading|HTTP \d{3}|Failed to fetch|NetworkError|Offline\/network/i.test(raw)) return "Could not download the offline decoder weights. Check your connection and try again.";
  if (/OrtRun|MapAsync|webgpu|GPUDevice|GPUBuffer|buffer_manager|onnxruntime|\/mnt\/|\/Users\//i.test(raw)) return "Playback failed on your browser's graphics driver. Reload and try again, or open this file in the OmniPlayer desktop app.";
  if (/out of memory|OOM|Array buffer/i.test(raw)) return "This media is too large for browser memory. Try opening it in the OmniPlayer desktop app.";
  return raw.length > 180 ? `${raw.slice(0, 177)}…` : raw;
}
const isSafariWebKit = () => typeof navigator !== "undefined" && /AppleWebKit/i.test(navigator.userAgent || "") && !/Chrome|Chromium|CriOS|Edg|FxiOS|Firefox|OPR/i.test(navigator.userAgent || "");
const isWebGpuRuntimeErr = (err) => /OrtRun|MapAsync|webgpu|GPUDevice|GPUBuffer|buffer_manager|out of memory|OOM|device.*lost/i.test(String(err?.message || err || ""));
const dropT = (...xs) => { for (const x of xs) try { x?.dispose?.(); } catch {} };
const dropOut = (m) => { if (m) for (const v of Object.values(m)) dropT(v); };

export class DownloadBatch {
  constructor(label, onStatus = () => {}) { this.label = label; this.onStatus = onStatus; this.files = new Map(); this.maxLoaded = 0; this.maxPct = 0; this.sealed = false; }
  begin(k) { if (!this.files.has(k)) this.files.set(k, { loaded: 0, total: 0, done: false, cached: false, hasTotal: false }); }
  markCached(k) { this.begin(k); Object.assign(this.files.get(k), { cached: true, done: true, hasTotal: true, loaded: 0, total: 0 }); this.emit(); }
  update(k, l, t) { this.begin(k); const f = this.files.get(k); if (t > 0) { f.total = t; f.hasTotal = true; } if (l >= f.loaded) f.loaded = f.total > 0 ? Math.min(l, f.total) : l; this.emit(); }
  finish(k) { const f = this.files.get(k); if (!f) return; if (f.total > 0) f.loaded = f.total; f.hasTotal = true; f.done = true; this.emit(); }
  hasActiveDownloads() { for (const f of this.files.values()) if (!f.done) return true; return false; }
  emit() {
    let sumL = 0, sumT = 0, pend = 0, noTot = false, net = false, act = false;
    for (const f of this.files.values()) { if (f.cached) continue; if (f.total > 0 || f.loaded > 0) net = true; if (!f.done) act = true; if (!f.hasTotal) pend++; else if (f.total <= 0) noTot = true; sumL += f.loaded; sumT += f.total; }
    if (!net) return;
    if (!act && sumT > 0) { this.onStatus(`Preparing ${this.label}…`, 99); return; }
    if (sumL > this.maxLoaded) this.maxLoaded = sumL;
    if (this.sealed && pend === 0 && !noTot && sumT > 0) {
      const pct = Math.min(99, Math.round((this.maxLoaded / sumT) * 100)); if (pct > this.maxPct) this.maxPct = pct;
      this.onStatus(`Downloading ${this.label} (${(this.maxLoaded / 1048576).toFixed(1)} / ${(sumT / 1048576).toFixed(1)} MB, ${this.maxPct}%)`, this.maxPct);
    } else if (this.maxLoaded > 0) this.onStatus(`Downloading ${this.label} (${(this.maxLoaded / 1048576).toFixed(1)} MB)…`, null);
  }
}

function idbOp(mode, fn) {
  if (typeof indexedDB === "undefined") return Promise.resolve(null);
  return new Promise((res) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => { if (!req.result.objectStoreNames.contains(IDB_STORE)) req.result.createObjectStore(IDB_STORE); };
    req.onsuccess = () => { const tx = req.result.transaction(IDB_STORE, mode); fn(tx.objectStore(IDB_STORE), tx, res); };
    req.onerror = () => res(null);
  });
}
const idbGet = (k) => idbOp("readonly", (s, _, r) => { const g = s.get(k); g.onsuccess = () => r(g.result || null); g.onerror = () => r(null); });
const idbPut = (k, v) => idbOp("readwrite", (s, tx, r) => { s.put(v, k); tx.oncomplete = () => r(); tx.onerror = () => r(); });

export function encodeStereoWav16(left, right, sampleRate = 48000) {
  const n = Math.min(left.length, right.length), buf = new ArrayBuffer(44 + n * 4), dv = new DataView(buf);
  const wStr = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i)); };
  wStr(0, "RIFF"); dv.setUint32(4, 36 + n * 4, true); wStr(8, "WAVE"); wStr(12, "fmt "); dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true); dv.setUint16(22, 2, true); dv.setUint32(24, sampleRate, true); dv.setUint32(28, sampleRate * 4, true);
  dv.setUint16(32, 4, true); dv.setUint16(34, 16, true); wStr(36, "data"); dv.setUint32(40, n * 4, true);
  for (let i = 0, o = 44; i < n; i++, o += 4) {
    dv.setInt16(o, Math.max(-32768, Math.min(32767, Math.round(left[i] * 32767))), true);
    dv.setInt16(o + 2, Math.max(-32768, Math.min(32767, Math.round(right[i] * 32767))), true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

let _colorLuts = null;
function getColorLuts() {
  if (_colorLuts) return _colorLuts;
  const N = 4096, hlg = new Float32Array(N), pq = new Float32Array(N), srgb = new Float32Array(N), toU8 = new Uint8Array(N);
  const a = 0.17883277, b = 0.28466892, c = 0.55991073, m1 = 0.1593017578125, m2 = 78.84375, c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
  for (let i = 0; i < N; i++) {
    const e = i / (N - 1);
    hlg[i] = e <= 0.5 ? (e * e) / 3.0 : (Math.exp((e - c) / a) + b) / 12.0;
    const p = Math.pow(e, 1 / m2); pq[i] = Math.pow(Math.max(p - c1, 0) / Math.max(c2 - c3 * p, 1e-7), 1 / m1) * (10000 / 203);
    srgb[i] = e <= 0.04045 ? e / 12.92 : Math.pow((e + 0.055) / 1.055, 2.4);
    const enc = e <= 0.0031308 ? 12.92 * e : 1.055 * Math.pow(e, 1 / 2.4) - 0.055;
    toU8[i] = Math.max(0, Math.min(255, Math.round(enc * 255)));
  }
  return (_colorLuts = { hlg, pq, srgb, toU8 });
}

export function rgbChwToRgba(rgb, padW, W, H, planeStride, colorMode = 0) {
  const rgba = new Uint8ClampedArray(W * H * 4), p2 = planeStride * 2;
  if (!colorMode) {
    for (let y = 0; y < H; y++) for (let x = 0, sR = y * padW, dR = y * W * 4; x < W; x++) {
      const s = sR + x, d = dR + (x << 2), r = rgb[s], g = rgb[planeStride + s], b = rgb[p2 + s];
      rgba[d] = r <= 0 ? 0 : r >= 1 ? 255 : (r * 255 + 0.5) | 0; rgba[d + 1] = g <= 0 ? 0 : g >= 1 ? 255 : (g * 255 + 0.5) | 0; rgba[d + 2] = b <= 0 ? 0 : b >= 1 ? 255 : (b * 255 + 0.5) | 0; rgba[d + 3] = 255;
    }
    return rgba;
  }
  const { hlg, pq, srgb, toU8 } = getColorLuts(), inLut = colorMode === 1 ? hlg : colorMode === 2 ? pq : srgb, isP3 = colorMode === 4;
  for (let y = 0; y < H; y++) for (let x = 0, sR = y * padW, dR = y * W * 4; x < W; x++) {
    const s = sR + x, d = dR + (x << 2);
    const r0 = rgb[s], g0 = rgb[planeStride + s], b0 = rgb[p2 + s];
    let lr = inLut[r0 <= 0 ? 0 : r0 >= 1 ? 4095 : (r0 * 4095 + 0.5) | 0], lg = inLut[g0 <= 0 ? 0 : g0 >= 1 ? 4095 : (g0 * 4095 + 0.5) | 0], lb = inLut[b0 <= 0 ? 0 : b0 >= 1 ? 4095 : (b0 * 4095 + 0.5) | 0];
    if (colorMode === 1) {
      const ys = Math.max(1e-7, 0.2627 * lr + 0.6780 * lg + 0.0593 * lb), sc = Math.pow(ys, 0.2) * 3.6, yd = ys * sc, tm = sc * (1 + yd / 12.96) / (1 + yd);
      lr *= tm; lg *= tm; lb *= tm;
    } else if (colorMode === 2) {
      const yd = Math.max(1e-7, 0.2627 * lr + 0.6780 * lg + 0.0593 * lb), tm = (1 + yd / 24.265) / (1 + yd);
      lr *= tm; lg *= tm; lb *= tm;
    }
    let sr, sg, sb;
    if (isP3) { sr = 1.2249401 * lr - 0.2249401 * lg; sg = -0.0420569 * lr + 1.0420569 * lg; sb = -0.0196376 * lr - 0.0786361 * lg + 1.0982737 * lb; }
    else { sr = 1.6604910 * lr - 0.5876411 * lg - 0.0728499 * lb; sg = -0.1245505 * lr + 1.1328999 * lg - 0.0083494 * lb; sb = -0.0181508 * lr - 0.1005789 * lg + 1.1187297 * lb; }
    const mn = sr < sg ? (sr < sb ? sr : sb) : (sg < sb ? sg : sb);
    if (mn < 0) { const y7 = Math.max(0, Math.min(1, 0.2126 * sr + 0.7152 * sg + 0.0722 * sb)), a = y7 / Math.max(1e-6, y7 - mn); sr = y7 + a * (sr - y7); sg = y7 + a * (sg - y7); sb = y7 + a * (sb - y7); }
    rgba[d] = toU8[sr <= 0 ? 0 : sr >= 1 ? 4095 : (sr * 4095 + 0.5) | 0]; rgba[d + 1] = toU8[sg <= 0 ? 0 : sg >= 1 ? 4095 : (sg * 4095 + 0.5) | 0]; rgba[d + 2] = toU8[sb <= 0 ? 0 : sb >= 1 ? 4095 : (sb * 4095 + 0.5) | 0]; rgba[d + 3] = 255;
  }
  return rgba;
}

function padChwEdge(src, h, w, ph, pw) {
  if (ph === h && pw === w) return src;
  const out = new Float32Array(3 * ph * pw), sPl = h * w, dPl = ph * pw;
  for (let c = 0; c < 3; c++) for (let y = 0; y < ph; y++) {
    const sy = y < h ? y : h - 1;
    for (let x = 0; x < pw; x++) out[c * dPl + y * pw + x] = src[c * sPl + sy * w + (x < w ? x : w - 1)];
  }
  return out;
}

export function qualityToPulseQp(q, w = 0, h = 0) {
  const qc = Math.max(1, Math.min(100, Math.round(q))); if (qc <= 6) return 0; if (qc <= 12) return 1;
  const base = qc <= 20 ? 2 : qc <= 38 ? 3 : qc <= 58 ? 4 : qc <= 74 ? 5 : qc <= 88 ? 6 : 7, mp = (w > 0 && h > 0) ? (w * h) / 1e6 : 4.0;
  return Math.min(7, base + (mp < 0.6 ? 2 : mp < 2.5 ? 1 : 0));
}
export function qualityToDcvcQp(quality) {
  const q = Math.max(0, Math.min(100, Math.trunc(quality)));
  return Math.max(0, Math.min(63, q <= 32 ? roundHalfToEven((q / 32) * 28) : q <= 55 ? roundHalfToEven(28 + ((q - 32) / 23) * 9) : q <= 80 ? roundHalfToEven(37 + ((q - 55) / 25) * 11) : roundHalfToEven(48 + ((q - 80) / 20) * 14)));
}
const replicatePad1d = (s, lp, rp) => { const n = s.length, o = new Float32Array(lp + n + rp); if (n) { o.fill(s[0], 0, lp); o.set(s, lp); o.fill(s[n - 1], lp + n); } return o; };
const cropRgbaEven = (rgba, w, h, ew, eh) => { if (w === ew && h === eh) return rgba; const o = new Uint8ClampedArray(ew * eh * 4); for (let y = 0; y < eh; y++) o.set(rgba.subarray(y * w * 4, y * w * 4 + ew * 4), y * ew * 4); return o; };

export class OmniOfflineDecoder {
  constructor(modelsBaseUrl = "../models/exported_decoders", precision = "auto") {
    this.modelsBaseUrl = modelsBaseUrl.replace(/\/+$/, ""); this.precision = precision;
    this.sessions = new Map(); this.ompe = null; this.omvt = null; this._ortLock = Promise.resolve();
    this.provider = "wasm"; this.hasWebGPU = false; this.hasF16 = false;
    this.gpuLimits = { maxBuffer: 268435456, maxBinding: 134217728 };
  }

  async init(onStatus = () => {}) {
    const allowWebGpu = this.precision === "webgpu-force" || (this.precision !== "wasm" && !isSafariWebKit());
    if (allowWebGpu && typeof navigator !== "undefined" && navigator.gpu) {
      try {
        const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        if (ad) {
          this.hasWebGPU = true; this.provider = "webgpu"; this.hasF16 = ad.features?.has?.("shader-f16") || false;
          this.gpuLimits = { maxBuffer: ad.limits?.maxBufferSize || 268435456, maxBinding: ad.limits?.maxStorageBufferBindingSize || 134217728 };
        }
      } catch { this.hasWebGPU = false; }
    }
    const ort = globalThis.ort;
    if (ort?.env?.wasm && typeof window !== "undefined") {
      ort.env.logLevel = "error";
      ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? Math.min(8, Math.max(2, navigator.hardwareConcurrency || 4)) : 1;
      ort.env.wasm.proxy = false;
    }
    onStatus(this.hasWebGPU ? "Ready (GPU accelerated)" : "Ready");
    return { hasWebGPU: this.hasWebGPU, hasF16: this.hasF16, provider: this.provider };
  }

  _withDownloadBatch(label, onStatus, fn) {
    if (onStatus?._dlBatch) return fn(onStatus);
    const batch = new DownloadBatch(label, onStatus), wrapped = (m, p = null) => { if (!batch.hasActiveDownloads() || !/^(Preparing |Loading )/.test(String(m || ""))) onStatus(m, p); };
    wrapped._dlBatch = batch; const p = fn(wrapped); batch.sealed = true; batch.emit(); return p;
  }

  async _fallbackToWasm() {
    this.hasWebGPU = false; this.provider = "wasm";
    const old = Array.from(this.sessions.values()); this.sessions.clear();
    for (const s of old) { try { await s?.release?.(); } catch {} }
  }

  async _fetchCached(relPath, onStatus = () => {}, label = relPath) {
    const batch = onStatus?._dlBatch || null; batch?.begin(relPath);
    const ver = relPath.startsWith("video_dcvc_uf_") && relPath.endsWith(".onnx") ? "?v=pure4d1" : "";
    const key = `${this.modelsBaseUrl}/${relPath}${ver}`, cached = await idbGet(key);
    if (cached) { batch?.markCached(relPath); return new Uint8Array(cached); }
    const nice = friendlyAssetLabel(label || relPath);
    try {
      const resp = await fetch(key);
      if (!resp.ok) throw new Error(`Could not download ${nice} (HTTP ${resp.status})`);
      const total = Number(resp.headers.get("content-length") || 0); batch?.update(relPath, 0, total);
      if (!resp.body || !total) { const ab = await resp.arrayBuffer(); await idbPut(key, ab); batch?.update(relPath, ab.byteLength, ab.byteLength); batch?.finish(relPath); return new Uint8Array(ab); }
      const reader = resp.body.getReader(), chunks = []; let loaded = 0;
      for (;;) {
        const { done, value } = await reader.read(); if (done) break;
        chunks.push(value); loaded += value.byteLength;
        if (batch) batch.update(relPath, loaded, total);
        else { const pct = Math.min(99, Math.round((loaded / total) * 100)); onStatus(`Downloading ${nice} (${(loaded / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB, ${pct}%)`, pct); }
      }
      const out = new Uint8Array(loaded); let pos = 0;
      for (const c of chunks) { out.set(c, pos); pos += c.byteLength; }
      await idbPut(key, out.buffer); batch?.finish(relPath); return out;
    } catch (e) { batch?.finish(relPath); throw e; }
  }

  async loadOmpe(onStatus = () => {}) { return this.ompe || (this.ompe = parseOmpeSidecar(await this._fetchCached("pulse_entropy_tables.bin.zst", onStatus, "pulse_entropy_tables.bin.zst"))); }
  async loadOmvt(onStatus = () => {}) { return this.omvt || (this.omvt = parseOmvtSidecar(await this._fetchCached("video_dcvc_uf_tables.bin.zst", onStatus, "video_dcvc_uf_tables.bin.zst"))); }

  _resolveSuffix(name, override) {
    if (name === "audio_v7_prior" || name === "audio_v7_dac_encoder" || name === "video_dcvc_uf_prior" || name.startsWith("video_dcvc_uf_prior_v5") || name.startsWith("image_pulse_")) return "webgpu.onnx";
    if (name === "audio_v7_dac_decoder") return (override === "fp32" || this.hasWebGPU) ? "webgpu.onnx" : (this.precision === "fp32" ? "webgpu.onnx" : "int8_dynamic.onnx");
    if (name === "video_dcvc_uf_encoder") {
      const p = override || (this.precision === "auto" ? (this.hasWebGPU && this.hasF16 ? "fp16" : "fp32") : this.precision);
      return p === "fp16" ? "fp16.onnx" : "webgpu.onnx";
    }
    const p = override || (this.precision === "auto" ? (this.hasWebGPU && this.hasF16 ? "fp16" : "int8") : this.precision);
    return p === "fp16" ? "fp16.onnx" : p === "int8" ? "int8_dynamic.onnx" : "webgpu.onnx";
  }

  async loadSession(name, onStatus = () => {}, precOverride = null, forceWasm = false, _dimHints = null) {
    const suf = this._resolveSuffix(name, precOverride), cacheKey = `${name}:${suf}:${forceWasm}`;
    if (this.sessions.has(cacheKey)) return this.sessions.get(cacheKey);
    const ort = globalThis.ort; if (!ort) throw new Error("Media runtime is not loaded");
    if (ort.env) ort.env.logLevel = "error";
    const bytes = await this._fetchCached(`${name}/${name}.${suf}`, onStatus, name);
    onStatus(`Preparing ${friendlyAssetLabel(name)}…`);
    const useGpu = this.hasWebGPU && !forceWasm && !suf.includes("int8") && (!suf.includes("fp16") || this.hasF16);
    const make = async () => {
      try { return await ort.InferenceSession.create(bytes, { executionProviders: useGpu ? ["webgpu", "wasm"] : ["wasm"] }); }
      catch { return await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }); }
    };
    const p = this._ortLock.then(make, make); this._ortLock = p.catch(() => {});
    const sess = await p;
    this.sessions.set(cacheKey, sess); return sess;
  }

  async _decodePulseZAndScales(stream, qp, cz, zh, zw, tables) { return decodePulseZAndScales(stream, qp, cz, zh, zw, tables); }
  async _encodeVideoV5Y(ySteps, sSteps) { return encodeVideoV5Y(ySteps, sSteps); }
  async _createVideoV5Decoder(yBytes) { return new VideoV5YDecoder(yBytes); }
  async _encodeAudioPg01(codes18, nqM, nqS, runPriorPass, onPass) { return encodeAudioPg01Body(codes18, nqM, nqS, runPriorPass, onPass); }
  async _openNativeVideoGop(_sessions, _rfData, _h8, _w8) { return null; }
  async _decodeNativeVideoChunk(_gopId, _chunkInfo) { return null; }
  async _closeNativeVideoGop(_gopId) {}

  async decodeOi5pToRgba(oi5p, onStatus = () => {}, { forceFp32 = false, forceWasm = false, returnRgb01 = false, colorMode = 0 } = {}) {
    const ort = globalThis.ort, t0 = performance.now();
    const imgP = forceFp32 ? "fp32" : (this.precision === "auto" ? (this.hasWebGPU && this.hasF16 ? "fp16" : "fp32") : this.precision);
    const hintH = (oi5p.origH + 63) & ~63, hintW = (oi5p.origW + 63) & ~63;
    const imgDimHints = { batch: 1, h: hintH, w: hintW, hy: oi5p.yh, wy: oi5p.yw, hz: oi5p.zh, wz: oi5p.zw };
    const [tables, s1, s2, sDec] = await this._withDownloadBatch("photo decoder", onStatus, (st) => Promise.all([this.loadOmpe(st), ...["image_pulse_em_step1", "image_pulse_em_step2", "image_pulse_decoder"].map((n) => this.loadSession(n, st, imgP, forceWasm, imgDimHints))]));
    onStatus("Decoding image…");
    const { zNchw, part0, part1, dec } = await this._decodePulseZAndScales(oi5p.stream, oi5p.qp, oi5p.cz, oi5p.zh, oi5p.zw, tables);
    const qpT = new ort.Tensor("int64", BigInt64Array.from([BigInt(oi5p.qp)]), [1]), zT = new ort.Tensor("float32", zNchw, [1, oi5p.cz, oi5p.zh, oi5p.zw]);
    const out1 = await s1.run({ z_hat: zT, qp: qpT }); dropT(zT);
    const common = out1.common, qDec = new Float32Array(out1.q_dec.data), means0 = new Float32Array(out1.means_0.data); dropT(out1.q_dec, out1.means_0);
    const p0 = decodePulseYPart(dec, part0, 0, oi5p.yh, oi5p.yw, tables), nY = p0.ySym.length, yHat0 = new Float32Array(nY);
    for (let i = 0; i < nY; i++) yHat0[i] = (p0.ySym[i] + means0[i]) * p0.mask[i];
    const yHat0T = new ort.Tensor("float32", yHat0, [1, oi5p.cy, oi5p.yh, oi5p.yw]), out2 = await s2.run({ y_hat_0: yHat0T, common, qp: qpT }); dropT(yHat0T, common);
    const means1 = new Float32Array(out2.means_1.data); dropT(out2.means_1);
    const p1 = decodePulseYPart(dec, part1, 1, oi5p.yh, oi5p.yw, tables), yHat = new Float32Array(nY);
    for (let i = 0; i < nY; i++) yHat[i] = (yHat0[i] + (p1.ySym[i] + means1[i]) * p1.mask[i]) * qDec[i];
    if (oi5p.hasRoi && oi5p.roiBlob?.length) {
      const raw = await inflateZlib(oi5p.roiBlob), hw = oi5p.yh * oi5p.yw;
      for (let i = 0; i < hw; i++) { const g = ROI_GAINS[(raw[i >>> 2] >>> ((i & 3) * 2)) & 3]; for (let c = 0; c < oi5p.cy; c++) yHat[c * hw + i] /= g; }
    }
    const yHatT = new ort.Tensor("float32", yHat, [1, oi5p.cy, oi5p.yh, oi5p.yw]), outRgb = await sDec.run({ y_hat: yHatT, qp: qpT }); dropT(yHatT, qpT);
    const padW = outRgb.rgb01.dims[3], planeStride = outRgb.rgb01.dims[2] * padW;
    const res = { width: oi5p.origW, height: oi5p.origH, rgba: rgbChwToRgba(outRgb.rgb01.data, padW, oi5p.origW, oi5p.origH, planeStride, colorMode), decodeMs: performance.now() - t0, provider: this.provider, colorMode };
    if (returnRgb01) { res.rgb01 = new Float32Array(outRgb.rgb01.data); res.rgb01PadW = padW; res.rgb01PlaneStride = planeStride; }
    dropT(outRgb.rgb01); return res;
  }

  async _runVideoV5Prior(v5P, zHat, mem, qpT, yh, yw, zh, zw, stepFn) {
    const ort = globalThis.ort, [sCom, sA1, sA2, sA3, sSp] = v5P, masks = buildDcvcMasks4x(yh, yw), nY = 256 * yh * yw;
    const zT = new ort.Tensor("float32", zHat, [1, 128, zh, zw]), com = await sCom.run({ z_hat: zT, memory: mem, qp: qpT }); dropT(zT);
    const qDec = new Float32Array(com.q_dec.data), ysf = new Float32Array(nY);
    const apply = async (si, sc, mn) => { const mk = masks[si], rk = await stepFn(si, mk, sc, mn, qDec); for (let i = 0; i < mk.length; i++) ysf[mk[i]] = rk[i] + mn[mk[i]]; };
    await apply(0, com.scales_0.data, com.means_0.data); dropT(com.q_dec, com.scales_0, com.means_0);
    for (let si = 1; si <= 3; si++) {
      const ysfT = new ort.Tensor("float32", ysf, [1, 256, yh, yw]), hOut = await [sA1, sA2, sA3][si - 1].run({ y_so_far: ysfT, cp_red: com.cp_red }); dropT(ysfT);
      const sp = await sSp.run({ h: hOut.h }); dropT(hOut.h); await apply(si, sp.scales_k.data, sp.means_k.data); dropOut(sp);
    }
    dropT(com.cp_red); for (let i = 0; i < nY; i++) ysf[i] *= qDec[i];
    return { y_hat: new ort.Tensor("float32", ysf, [1, 256, yh, yw]), ctx: com.ctx };
  }

  async encodeRgbaToOmni(rgba, width, height, { quality = 42, origBytes = 0, origFmt = "", forceFp32 = false, forceWasm = false, returnRgb01 = false, colorMode = 0 } = {}, onStatus = () => {}) {
    const ort = globalThis.ort, t0 = performance.now(), qp = qualityToPulseQp(quality, width, height);
    const imgP = forceFp32 ? "fp32" : (this.precision === "auto" ? (this.hasWebGPU && this.hasF16 ? "fp16" : "fp32") : this.precision);
    const [tables, sEnc, s1, s2, sDec] = await this._withDownloadBatch("photo encoder", onStatus, (st) => Promise.all([this.loadOmpe(st), ...["image_pulse_encoder", "image_pulse_em_step1", "image_pulse_em_step2", "image_pulse_decoder"].map((n) => this.loadSession(n, st, imgP, forceWasm))]));
    const padH = (height + 63) & ~63, padW = (width + 63) & ~63, pl = padH * padW, rgb = new Float32Array(3 * pl);
    for (let y = 0; y < padH; y++) for (let x = 0, sy = y < height ? y : height - 1; x < padW; x++) {
      const s = (sy * width + (x < width ? x : width - 1)) * 4, d = y * padW + x;
      rgb[d] = rgba[s] / 255; rgb[pl + d] = rgba[s + 1] / 255; rgb[2 * pl + d] = rgba[s + 2] / 255;
    }
    onStatus("Compressing photo…", 35);
    const qpT = new ort.Tensor("int64", BigInt64Array.from([BigInt(qp)]), [1]), rgbT = new ort.Tensor("float32", rgb, [1, 3, padH, padW]);
    const encOut = await sEnc.run({ rgb01: rgbT, qp: qpT }); dropT(rgbT);
    const [, cy, yh, yw] = encOut.y.dims, [, cz, zh, zw] = encOut.z_hat.dims, out1 = await s1.run({ z_hat: encOut.z_hat, qp: qpT });
    onStatus("Finalizing compressed photo…", 65);
    const { oi5pBytes, yHat } = await encodePulseOi5p({
      y: encOut.y.data, zHat: encOut.z_hat.data, qDec: out1.q_dec.data, means0: out1.means_0.data, qp, origW: width, origH: height, cz, zh, zw, cy, yh, yw, tables,
      runEmStep2: async (yHat0) => { const t = new ort.Tensor("float32", yHat0, [1, cy, yh, yw]), o = await s2.run({ y_hat_0: t, common: out1.common, qp: qpT }); dropT(t); const m1 = new Float32Array(o.means_1.data); dropT(o.means_1); return m1; },
    });
    dropOut(encOut); dropOut(out1);
    const encodeMs = performance.now() - t0, omniBytes = packOmniImageV5Container(oi5pBytes, { width, height, quality, pulseQp: qp, origBytes, origFmt });
    onStatus("Preparing preview…", 88);
    const td0 = performance.now(), yHatT = new ort.Tensor("float32", yHat, [1, cy, yh, yw]), outRgb = await sDec.run({ y_hat: yHatT, qp: qpT }); dropT(yHatT, qpT);
    const rgb01PadW = outRgb.rgb01.dims[3], rgb01PlaneStride = outRgb.rgb01.dims[2] * rgb01PadW;
    const rawDecoded = rgbChwToRgba(outRgb.rgb01.data, rgb01PadW, width, height, rgb01PlaneStride), decodedRgba = colorMode ? rgbChwToRgba(outRgb.rgb01.data, rgb01PadW, width, height, rgb01PlaneStride, colorMode) : rawDecoded, decodeMs = performance.now() - td0;
    let mse = 0; const nPix = width * height;
    for (let i = 0; i < nPix * 4; i += 4) for (let c = 0; c < 3; c++) { const d = rgba[i + c] - rawDecoded[i + c]; mse += d * d; }
    const psnrDb = mse > 0 ? 10 * Math.log10((255 * 255 * 3 * nPix) / mse) : 99.9;
    const res = { omniBytes, decodedRgba, width, height, qp, psnrDb, encodeMs, decodeMs, provider: this.provider, layerBreakdown: { HEADER: omniBytes.length - oi5pBytes.length - 4, BASE_SCAFFOLD: oi5pBytes.length } };
    if (returnRgb01) { res.rgb01 = new Float32Array(outRgb.rgb01.data); res.rgb01PadW = rgb01PadW; res.rgb01PlaneStride = rgb01PlaneStride; }
    dropT(outRgb.rgb01); return res;
  }

  async _synthesizeOav7FromCodes(codes18, nqM, nqS, tTotal, nSamples44k, nSamples48k, dacS, onStatus = () => {}, t0 = performance.now()) {
    const ort = globalThis.ort, hasM = nqM.some((v) => v > 0), hasS = nqS.some((v) => v > 0), fullM = new Float32Array(tTotal * 512), fullS = new Float32Array(tTotal * 512), chunkF = 256, ctxF = 16;
    if (hasM || hasS) {
      for (let f0 = 0; f0 < tTotal; f0 += chunkF) {
        const f1 = Math.min(tTotal, f0 + chunkF), c0 = Math.max(0, f0 - ctxF), c1 = Math.min(tTotal, f1 + ctxF), tw = c1 - c0;
        const mAct = hasM && nqM.subarray(c0, c1).some((v) => v > 0), sAct = hasS && nqS.subarray(c0, c1).some((v) => v > 0);
        if (!mAct && !sAct) continue;
        onStatus("Rendering stereo audio…", 82 + Math.round((f0 / Math.max(1, tTotal)) * 14));
        const chans = []; if (mAct) chans.push({ chOff: 0, nq: nqM, dst: fullM }); if (sAct) chans.push({ chOff: 9, nq: nqS, dst: fullS });
        const bs = chans.length, cIn = new BigInt64Array(bs * 9 * tw), mIn = new Float32Array(bs * 9 * tw);
        for (let bi = 0; bi < bs; bi++) for (let q = 0, chOff = chans[bi].chOff, nq = chans[bi].nq; q < 9; q++) for (let i = 0, sB = (chOff + q) * tTotal + c0, dB = (bi * 9 + q) * tw; i < tw; i++) {
          const v = codes18[sB + i]; cIn[dB + i] = BigInt(v < 0 ? 0 : v > 1023 ? 1023 : v); mIn[dB + i] = nq[c0 + i] > q ? 1.0 : 0.0;
        }
        const cT = new ort.Tensor("int64", cIn, [bs, 9, tw]), mT = new ort.Tensor("float32", mIn, [bs, 9, tw]), wavOut = (await dacS.run({ codes: cT, nq_mask: mT })).wav; dropT(cT, mT);
        const wavData = wavOut.data, wavLen = wavOut.dims[2] || (wavData.length / bs), st = (f0 - c0) * 512, ed = (f1 - c0) * 512;
        for (let bi = 0; bi < bs; bi++) {
          const { nq, dst } = chans[bi], wOff = bi * wavLen;
          if (!nq.subarray(c0, c1).some((v) => v === 0)) dst.set(wavData.subarray(wOff + st, wOff + ed), f0 * 512);
          else for (let j = st; j < ed; j++) { const x = (j + 0.5) * (tw / wavLen) - 0.5, i0 = Math.max(0, Math.min(tw - 1, Math.floor(x))), i1 = Math.min(tw - 1, i0 + 1), fr = Math.max(0, Math.min(1, x - i0)); dst[f0 * 512 + (j - st)] = wavData[wOff + j] * ((nq[c0 + i0] > 0 ? 1 : 0) * (1 - fr) + (nq[c0 + i1] > 0 ? 1 : 0) * fr); }
        }
        dropT(wavOut); await yieldUI();
      }
    }
    onStatus("Finalizing stereo audio…", 97);
    const rM = fullM.subarray(2048, 2048 + nSamples44k), rS = fullS.subarray(2048, 2048 + nSamples44k), l44 = new Float32Array(nSamples44k), r44 = new Float32Array(nSamples44k);
    for (let i = 0; i < nSamples44k; i++) { l44[i] = rM[i] + rS[i]; r44[i] = rM[i] - rS[i]; }
    const left = resample44100To48000(l44, nSamples48k), right = resample44100To48000(r44, nSamples48k), peaks = new Float32Array(256), bin = Math.max(1, Math.floor(left.length / 256));
    for (let i = 0; i < left.length; i++) { left[i] = Math.max(-1, Math.min(1, left[i])); right[i] = Math.max(-1, Math.min(1, right[i])); const b = Math.min(255, (i / bin) | 0), a = Math.max(Math.abs(left[i]), Math.abs(right[i])); if (a > peaks[b]) peaks[b] = a; }
    return { left, right, sampleRate: 48000, durationSec: nSamples48k / 48000, wavBlob: encodeStereoWav16(left, right, 48000), peaks, decodeMs: performance.now() - t0 };
  }

  async encodeAudioToOmni(left, right, sampleRate, { quality = 32, origBytes = 0, origFmt = "" } = {}, onStatus = () => {}) {
    const ort = globalThis.ort, t0 = performance.now(), sr = Math.max(1, Math.round(sampleRate || 48000)), isMono = !right?.length;
    const lSrc = left instanceof Float32Array ? left : Float32Array.from(left), rSrc = isMono ? lSrc : (right instanceof Float32Array ? right : Float32Array.from(right)), nIn = Math.min(lSrc.length, rSrc.length);
    const n48 = sr === 48000 ? nIn : sr === 44100 ? Math.round((nIn * 160) / 147) : Math.ceil((nIn * 48000) / sr);
    const n44 = sr === 44100 ? nIn : Math.ceil((n48 * 147) / 160);
    const l44 = sr === 44100 ? lSrc.subarray(0, nIn) : (sr === 48000 ? resample48000To44100(lSrc.subarray(0, nIn), n44) : resampleLinearOrSinc(lSrc.subarray(0, nIn), sr, 44100, n44));
    const r44 = isMono ? l44 : (sr === 44100 ? rSrc.subarray(0, nIn) : (sr === 48000 ? resample48000To44100(rSrc.subarray(0, nIn), n44) : resampleLinearOrSinc(rSrc.subarray(0, nIn), sr, 44100, n44)));
    const mid44 = new Float32Array(n44), side44 = new Float32Array(n44);
    for (let i = 0; i < n44; i++) { mid44[i] = 0.5 * (l44[i] + r44[i]); side44[i] = 0.5 * (l44[i] - r44[i]); }
    const padTail = (512 - ((n44 + 4096) % 512)) % 512, midEnc = replicatePad1d(mid44, 2048, 2048 + padTail), sideEnc = replicatePad1d(side44, 2048, 2048 + padTail), tTotal = (midEnc.length / 512) | 0;
    const [dacEncS, priorS, dacDecS] = await this._withDownloadBatch("audio encoder", onStatus, (st) => Promise.all([this.loadSession("audio_v7_dac_encoder", st), this.loadSession("audio_v7_prior", st, "fp32", true), this.loadSession("audio_v7_dac_decoder", st)]));
    const codes18 = new Int32Array(18 * tTotal), bs = isMono ? 1 : 2;
    for (let f0 = 0; f0 < tTotal; f0 += 256) {
      const f1 = Math.min(tTotal, f0 + 256), c0 = Math.max(0, f0 - 16), c1 = Math.min(tTotal, f1 + 16), sLen = (c1 - c0) * 512, wavIn = new Float32Array(bs * sLen);
      onStatus("Analyzing audio…", 12 + Math.round((f0 / Math.max(1, tTotal)) * 42));
      wavIn.set(midEnc.subarray(c0 * 512, c1 * 512), 0); if (bs === 2) wavIn.set(sideEnc.subarray(c0 * 512, c1 * 512), sLen);
      const wT = new ort.Tensor("float32", wavIn, [bs, 1, sLen]), cT = (await dacEncS.run({ wav: wT })).codes; dropT(wT);
      const tw = cT.dims[2], cd = cT.data, nF = f1 - f0;
      for (let q = 0; q < 9; q++) for (let i = 0, o = f0 - c0; i < nF; i++) { codes18[q * tTotal + f0 + i] = Number(cd[q * tw + o + i]); if (bs === 2) codes18[(9 + q) * tTotal + f0 + i] = Number(cd[(9 + q) * tw + o + i]); }
      dropT(cT); await yieldUI();
    }
    const { nqM, nqS } = computeAdaptiveMsDepths(replicatePad1d(mid44, 2048, 2048), replicatePad1d(side44, 2048, 2048), tTotal, quality, true, true);
    const body = await this._encodeAudioPg01(codes18, nqM, nqS, async (ctxSub, bsz, pIdx, books) => {
      const cT = new ort.Tensor("int64", ctxSub, [bsz, 18, 256]), pT = new ort.Tensor("int64", BigInt64Array.of(BigInt(pIdx)), [1]), bT = new ort.Tensor("int64", BigInt64Array.from(books.map(BigInt)), [books.length]);
      const lgT = (await priorS.run({ ctx_codes: cT, pass_idx: pT, book_indices: bT })).logits; dropT(cT, pT, bT); const d = new Float32Array(lgT.data); dropT(lgT); return d;
    }, (i, tot) => onStatus(`Compressing audio (${i + 1}/${tot})…`, 56 + Math.round((i / tot) * 26)));
    const oav7Bytes = new Uint8Array(17 + body.length), odv = new DataView(oav7Bytes.buffer);
    oav7Bytes.set([79, 65, 86, 55, 3], 0); odv.setUint32(5, n48 >>> 0, true); odv.setUint32(9, n44 >>> 0, true); odv.setUint32(13, body.length >>> 0, true); oav7Bytes.set(body, 17);
    const kbps = (oav7Bytes.length * 8) / Math.max(n48 / 48000, 1e-6) / 1000; let sumM = 0, sumS = 0; for (let i = 0; i < tTotal; i++) { sumM += nqM[i]; sumS += nqS[i]; }
    const omniBytes = packOmniAudioV7Container(oav7Bytes, { quality, channels: isMono ? 1 : 2, durationMs: (n48 / 48000) * 1000, origBytes, origFmt, kbps, meanNqM: sumM / Math.max(1, tTotal), meanNqS: sumS / Math.max(1, tTotal) });
    const encodeMs = performance.now() - t0, audio = await this._synthesizeOav7FromCodes(codes18, nqM, nqS, tTotal, n44, n48, dacDecS, (_, p) => onStatus("Preparing audio preview…", 86 + Math.round(((p || 0) / 100) * 14)));
    return { omniBytes, audio, encodeMs, kbps, provider: this.provider };
  }

  async encodeVideoToOmni({ framesRgba, width, height, fps = 30, audioLeft = null, audioRight = null, audioSampleRate = 48000, colorMeta = null }, { quality = 32, origBytes = 0, origFmt = "" } = {}, onStatus = () => {}, onFrame = () => {}) {
    if (!framesRgba?.length) throw new Error("encodeVideoToOmni requires at least 1 RGBA frame");
    const ort = globalThis.ort, t0 = performance.now(), nTotal = framesRgba.length, ew = Math.max(2, (width >>> 1) << 1), eh = Math.max(2, (height >>> 1) << 1);
    const qp = qualityToDcvcQp(quality), qpT = new ort.Tensor("int64", BigInt64Array.of(BigInt(qp)), [1]), gopFrames = 1 + Math.max(12, Math.min(28, Math.round((fps * 5.3 - 1) / 8))) * 8;
    const ph = ((eh + 63) >> 6) << 6, pw = ((ew + 63) >> 6) << 6, yh = ph >>> 4, yw = pw >>> 4, zh = ph >>> 6, zw = pw >>> 6, nY = 256 * yh * yw;
    const estOutBytes = 8 * 3 * ph * pw * 4, vidForceWasm = !this.hasWebGPU || estOutBytes > this.gpuLimits.maxBinding * 0.85 || estOutBytes * 2 > this.gpuLimits.maxBuffer * 0.85;
    const vidDimHints = { batch: 1, h: ph, w: pw, h8: ph >>> 3, w8: pw >>> 3, h16: ph >>> 4, w16: pw >>> 4, h64: ph >>> 6, w64: pw >>> 6 };
    const [omvt, sEnc, sInit, sStep, sDec, ...v5P] = await this._withDownloadBatch("video encoder", onStatus, (st) => Promise.all([
      this.loadOmvt(st), this.loadSession("video_dcvc_uf_encoder", st, null, vidForceWasm, vidDimHints),
      ...["video_dcvc_uf_mem_init", "video_dcvc_uf_mem_step", "video_dcvc_uf_decoder", ...V5_PRIOR_NAMES].map((n) => this.loadSession(n, st, "fp32", vidForceWasm, vidDimHints)),
    ]));
    const gops = [], frames = [], nGops = Math.ceil(nTotal / gopFrames), colorMode = resolveVideoColorMode(colorMeta); let decodeMs = 0;
    for (let gi = 0; gi < nGops; gi++) {
      const gStart = gi * gopFrames, gEnd = Math.min(nTotal, gStart + gopFrames), nChunks = Math.ceil(Math.max(0, gEnd - gStart - 1) / 8);
      const kfEnc = await this.encodeRgbaToOmni(cropRgbaEven(framesRgba[gStart], width, height, ew, eh), ew, eh, { quality, origBytes: ew * eh * 3, origFmt: "rgb", forceFp32: true, forceWasm: vidForceWasm, returnRgb01: true, colorMode }, (_, p) => onStatus(`Compressing video keyframe (${gi + 1}/${nGops})…`, p));
      decodeMs += kfEnc.decodeMs || 0; frames.push(kfEnc.decodedRgba); onFrame({ index: frames.length - 1, total: nTotal, rgba: kfEnc.decodedRgba, width: ew, height: eh, fps }); await yieldUI();
      if (!nChunks) { gops.push({ i_frame: kfEnc.omniBytes, chunks: [], valids: [], resets: [] }); continue; }
      const rf = rgbChw01ToYcbcrUnshuffle8(kfEnc.rgb01, kfEnc.rgb01PadW, ew, eh, kfEnc.rgb01PlaneStride), chunks = [], valids = [], resets = [], rfT = new ort.Tensor("float32", rf.data, rf.dims);
      let mem = (await sInit.run({ ref_feature: rfT })).memory; dropT(rfT);
      for (let ci = 0; ci < nChunks; ci++) {
        const fStart = gStart + 1 + ci * 8, fEnd = Math.min(gEnd, fStart + 8), valid = fEnd - fStart, resetMem = ((ci + 1) % 10 === 0) && ((ci + 1) < nChunks);
        valids.push(valid); resets.push(resetMem); onStatus(`Compressing video (${Math.min(nTotal, frames.length + valid)}/${nTotal} frames)…`, Math.round((frames.length / nTotal) * 90));
        const yc = rgbFramesToYcbcrUnshuffle(Array.from({ length: 8 }, (_, fi) => cropRgbaEven(framesRgba[fi < valid ? fStart + fi : fEnd - 1], width, height, ew, eh)), ew, eh), ycT = new ort.Tensor("float32", yc.data, yc.dims);
        const encOut = await sEnc.run({ ycbcr: ycT, memory: mem, qp: qpT }); dropT(ycT);
        const yData = new Float32Array(encOut.y.data), zRaw = encOut.z_hat.data, zHatInt = new Float32Array(zRaw.length), maxZ = omvt.maxZSym;
        for (let i = 0; i < zRaw.length; i++) { const zi = roundHalfToEven(zRaw[i]); zHatInt[i] = zi < -maxZ ? -maxZ : zi > maxZ ? maxZ : zi; }
        dropOut(encOut);
        let ySc = null; const ySteps = new Array(4), sSteps = new Array(4);
        const { y_hat, ctx } = await this._runVideoV5Prior(v5P, zHatInt, mem, qpT, yh, yw, zh, zw, (si, mk, sc, mn, qDec) => {
          if (!ySc) { ySc = new Float32Array(nY); for (let i = 0; i < nY; i++) ySc[i] = Math.fround(yData[i] * Math.fround(1.0 / qDec[i])); }
          const rkA = new Int32Array(mk.length), skA = new Float32Array(mk.length);
          for (let i = 0; i < mk.length; i++) { const idx = mk[i], r = roundHalfToEven(ySc[idx] - mn[idx]); rkA[i] = r < -127 ? -127 : r > 127 ? 127 : r; skA[i] = sc[idx]; }
          ySteps[si] = rkA; sSteps[si] = skA; return rkA;
        });
        const zB = encodeVideoZHat(zHatInt, qp, zh, zw, omvt), yB = await this._encodeVideoV5Y(ySteps, sSteps), blob = new Uint8Array(13 + zB.length + yB.length), bdv = new DataView(blob.buffer);
        bdv.setUint16(0, eh, false); bdv.setUint16(2, ew, false); blob[4] = (qp & 0x7f) | 0x80; bdv.setUint32(5, zB.length >>> 0, false); bdv.setUint32(9, yB.length >>> 0, false);
        blob.set(zB, 13); blob.set(yB, 13 + zB.length); chunks.push(blob);
        const td0 = performance.now(), { frames_rgb, next_feature, reset_feature } = await sDec.run({ y_hat, ctx, qp: qpT }), prevMem = mem; dropT(y_hat, ctx);
        mem = resetMem ? (await sInit.run({ ref_feature: reset_feature })).memory : (await sStep.run({ memory: mem, ref_feature: next_feature })).next_memory;
        dropT(prevMem, next_feature, reset_feature);
        for (let fi = 0, nF = Math.min(valid, frames_rgb.dims[1]), fW = frames_rgb.dims[4], fPl = frames_rgb.dims[3] * fW; fi < nF; fi++) { const rgba = rgbChwToRgba(frames_rgb.data.subarray(fi * 3 * fPl, (fi + 1) * 3 * fPl), fW, ew, eh, fPl, colorMode); frames.push(rgba); onFrame({ index: frames.length - 1, total: nTotal, rgba, width: ew, height: eh, fps }); }
        dropT(frames_rgb); decodeMs += performance.now() - td0; await yieldUI();
      }
      dropT(mem); gops.push({ i_frame: kfEnc.omniBytes, chunks, valids, resets });
    }
    dropT(qpT);
    let audioOmniBytes = null, audio = null;
    if (audioLeft?.length) { const aRes = await this.encodeAudioToOmni(audioLeft, audioRight, audioSampleRate, { quality, origBytes: audioLeft.length * (audioRight?.length ? 4 : 2), origFmt: "wav" }, (_, p) => onStatus("Compressing audio track…", 90 + Math.round(((p || 0) / 100) * 8))); audioOmniBytes = aRes.omniBytes; audio = aRes.audio; }
    return { omniBytes: packOmniVideoV5Container({ gops, width, height, ew, eh, fps, qp, numFrames: nTotal, gopFrames, quality, origBytes, origFmt, audioOmniBytes, colorMeta }), video: { width: ew, height: eh, fps, frames, audio, decodeMs, colorMeta, isHdr: Boolean(colorMeta?.is_hdr) }, encodeMs: performance.now() - t0, qp, provider: this.provider };
  }

  async decodeOav7(oav7, onStatus = () => {}) {
    const ort = globalThis.ort, t0 = performance.now(), body = oav7.body, dv = new DataView(body.buffer, body.byteOffset, body.byteLength);
    const tTotal = dv.getUint32(0, true), dLen = dv.getUint32(4, true), third = dv.getUint32(8, true);
    const [depths, priorS, dacS] = await this._withDownloadBatch("audio decoder", onStatus, (st) => Promise.all([inflateZlib(body.subarray(12, 12 + dLen)), oav7.usesPrior ? this.loadSession("audio_v7_prior", st, "fp32", true) : Promise.resolve(null), this.loadSession("audio_v7_dac_decoder", st)]));
    const nqM = depths.subarray(0, tTotal), nqS = depths.subarray(tTotal, 2 * tTotal), codes18 = new Int32Array(18 * tTotal).fill(1024);
    if (oav7.usesPrior) {
      const tailOff = 12 + dLen + third;
      let phases = null;
      if (body.length >= tailOff + 8 && body[tailOff] === 80 && body[tailOff + 1] === 71 && body[tailOff + 2] === 48 && body[tailOff + 3] === 49)
        phases = await inflateZlib(body.subarray(tailOff + 8, tailOff + 8 + dv.getUint32(tailOff + 4, true)));
      const nCh = Math.max(1, Math.ceil(tTotal / 256)), cBuf = new BigInt64Array(nCh * 18 * 256).fill(1024n), dec = new ConstrictionAnsDecoder(body.subarray(12 + dLen, tailOff)), cdfBuf = new Uint32Array(1025);
      const actCi = new Int32Array(tTotal), actTf = new Int32Array(tTotal); let phOff = 0;
      for (let pIdx = 0; pIdx < PASS_SCHED.length; pIdx++) {
        onStatus(`Decoding audio (${pIdx + 1}/8)…`, Math.round(((pIdx + 0.5) / 10) * 100));
        const [books, parity] = PASS_SCHED[pIdx], step = parity === "all" ? 1 : 2, t0Off = parity === "odd" ? 1 : 0;
        const pT = new ort.Tensor("int64", BigInt64Array.from([BigInt(pIdx)]), [1]), bT = new ort.Tensor("int64", BigInt64Array.from(books.map(BigInt)), [books.length]);
        const lgChunks = [];
        for (let ch = 0; ch < nCh; ch += 8) {
          const bs = Math.min(8, nCh - ch), sub = cBuf.subarray(ch * 18 * 256, (ch + bs) * 18 * 256), cT = new ort.Tensor("int64", sub, [bs, 18, 256]);
          const lgT = (await priorS.run({ ctx_codes: cT, pass_idx: pT, book_indices: bT })).logits; dropT(cT); lgChunks.push({ ch, bs, data: new Float32Array(lgT.data) }); dropT(lgT);
        }
        dropT(pT, bT);
        for (let bi = 0; bi < books.length; bi++) {
          const b = books[bi], nqArr = b >= 9 ? nqS : nqM, qNeed = b >= 9 ? b - 9 : b; let nAct = 0;
          for (let ci = 0; ci < nCh; ci++) for (let tf = t0Off; tf < 256; tf += step) { const gT = ci * 256 + tf; if (gT < tTotal && nqArr[gT] > qNeed) { actCi[nAct] = ci; actTf[nAct++] = tf; } }
          if (!nAct) continue;
          for (let r = 0; r < nAct; r++) {
            const ci = actCi[r], tf = actTf[r], blk = lgChunks[ci >>> 3], lOff = (((ci - blk.ch) * books.length + bi) * 256 + tf) * 1024;
            const cdf = phases ? audioLogitsToPgCdf(blk.data, lOff, 1024, phases[phOff + (r >>> 2)], cdfBuf) : audioLogitsToV1Cdf(blk.data, lOff, 1024, cdfBuf);
            cBuf[(ci * 18 + b) * 256 + tf] = BigInt(dec.decodeSymbol(cdf));
          }
          if (phases) phOff += (nAct + 3) >>> 2;
        }
        await yieldUI();
      }
      for (let b = 0; b < 18; b++) for (let t = 0; t < tTotal; t++) codes18[b * tTotal + t] = Number(cBuf[((t >>> 8) * 18 + b) * 256 + (t & 255)]);
    } else {
      const packed = body.subarray(12 + dLen); let bp = 0;
      for (let b = 0; b < 18; b++) for (let t = 0; t < tTotal; t++) {
        if ((b >= 9 ? nqS[t] : nqM[t]) <= (b >= 9 ? b - 9 : b)) continue;
        let sym = 0; for (let k = 0; k < 10; k++, bp++) if ((packed[bp >>> 3] >>> (7 - (bp & 7))) & 1) sym |= 1 << k;
        codes18[b * tTotal + t] = sym;
      }
    }
    return this._synthesizeOav7FromCodes(codes18, nqM, nqS, tTotal, oav7.nSamples44k, oav7.nSamples48k, dacS, onStatus, t0);
  }

  async decodeVideo(parsed, onStatus = () => {}, onFrame = () => {}, { useRefiner = false } = {}) {
    const ort = globalThis.ort, t0 = performance.now(), vd = parsed.videoData, colorMode = resolveVideoColorMode(vd.colorMeta);
    const totalEst = vd.numFrames || vd.gops.reduce((s, g) => s + 1 + (g.valids || []).reduce((a, b) => a + b, 0), 0);
    onFrame({ type: "meta", parsed, width: vd.ew, height: vd.eh, fps: vd.fps, total: totalEst, hasAudio: Boolean(vd.audioOmniBytes), isHdr: Boolean(vd.colorMeta?.is_hdr), colorMeta: vd.colorMeta });
    let hasV5 = false, hasV4 = false, maxPh = ((vd.eh + 63) >> 6) << 6, maxPw = ((vd.ew + 63) >> 6) << 6;
    for (const g of vd.gops) for (const bl of (g.chunks || [])) {
      if (!bl || bl.byteLength < 13) { hasV4 = true; continue; }
      const dv = new DataView(bl.buffer, bl.byteOffset, bl.byteLength), oh = dv.getUint16(0, false), ow = dv.getUint16(2, false), zL = dv.getUint32(5, false), yL = dv.getUint32(9, false);
      maxPh = Math.max(maxPh, ((oh + 63) >> 6) << 6); maxPw = Math.max(maxPw, ((ow + 63) >> 6) << 6);
      if (isVideoV5Y(bl.subarray(13 + zL, 13 + zL + yL))) hasV5 = true; else hasV4 = true;
    }
    const vPrec = hasV5 ? "fp32" : null, estOutBytes = 8 * 3 * maxPh * maxPw * 4;
    const vidForceWasm = !this.hasWebGPU || estOutBytes > this.gpuLimits.maxBinding * 0.85 || estOutBytes * 2 > this.gpuLimits.maxBuffer * 0.85;
    const vidDimHints = { batch: 1, h: maxPh, w: maxPw, h8: maxPh >>> 3, w8: maxPw >>> 3, h16: maxPh >>> 4, w16: maxPw >>> 4, h64: maxPh >>> 6, w64: maxPw >>> 6 };
    const [omvt, sInit, sStep, sDec, sRef, sPrior, v5P] = await this._withDownloadBatch("video decoder", onStatus, (st) => Promise.all([
      this.loadOmvt(st), this.loadSession("video_dcvc_uf_mem_init", st, vPrec, vidForceWasm, vidDimHints),
      this.loadSession("video_dcvc_uf_mem_step", st, vPrec, vidForceWasm, vidDimHints), this.loadSession("video_dcvc_uf_decoder", st, vPrec, vidForceWasm, vidDimHints),
      useRefiner ? this.loadSession("video_v5_static_refiner", st, null, vidForceWasm, vidDimHints) : Promise.resolve(null),
      (hasV4 || !hasV5) ? this.loadSession("video_dcvc_uf_prior", st, "fp32", true, vidDimHints) : Promise.resolve(null),
      hasV5 ? Promise.all(V5_PRIOR_NAMES.map((n) => this.loadSession(n, st, "fp32", vidForceWasm, vidDimHints))) : Promise.resolve(null),
    ]));
    const frames = [], qpNormT = new ort.Tensor("float32", Float32Array.of((vd.qp ?? 32) / 63.0), [1]);
    let audio = null, audioDecoded = false;
    const decodeAudioTrack = async () => {
      audioDecoded = true;
      const ap = parseOmniFile(vd.audioOmniBytes);
      if (ap.audioOav7) audio = await this.decodeOav7(ap.audioOav7, (m, p) => onStatus(m && /^(Downloading|Preparing) /i.test(m) ? m : "Decoding audio track…", p));
      onFrame({ type: "audio", audio });
      await yieldUI();
    };
    for (let gi = 0; gi < vd.gops.length; gi++) {
      const gop = vd.gops[gi];
      const kfMsg = gi === 0 ? "Opening video…" : `Decoding video (${frames.length}/${totalEst} frames)…`;
      onStatus(kfMsg, Math.round((frames.length / Math.max(1, totalEst)) * 100));
      const kfImg = await this.decodeOi5pToRgba(parseOmniFile(gop.i_frame).imageOi5p, (m, p) => onStatus(m && /^(Downloading|Preparing) /i.test(m) ? m : kfMsg, p), { forceFp32: hasV5, forceWasm: vidForceWasm, returnRgb01: hasV5, colorMode });
      const W = kfImg.width, H = kfImg.height, hw = W * H;
      frames.push(kfImg.rgba); onFrame({ index: frames.length - 1, total: totalEst, rgba: kfImg.rgba, width: W, height: H, fps: vd.fps }); await yieldUI();
      if (gi === 0 && vd.audioOmniBytes && !audioDecoded) await decodeAudioTrack();
      if (!(gop.chunks || []).length) continue;
      let prevDec = null, prevEnh = null;
      if (sRef) {
        prevDec = new Float32Array(3 * hw);
        for (let i = 0; i < hw; i++) { prevDec[i] = kfImg.rgba[i * 4] / 255; prevDec[hw + i] = kfImg.rgba[i * 4 + 1] / 255; prevDec[2 * hw + i] = kfImg.rgba[i * 4 + 2] / 255; }
        prevEnh = prevDec;
      }
      const rf = (hasV5 && kfImg.rgb01) ? rgbChw01ToYcbcrUnshuffle8(kfImg.rgb01, kfImg.rgb01PadW, W, H, kfImg.rgb01PlaneStride) : rgbToYcbcrUnshuffle8(kfImg.rgba, W, H);
      const nativeGop = (!sRef && hasV5 && !hasV4) ? await this._openNativeVideoGop({ sInit, sStep, sDec, v5P }, rf.data, rf.dims[2], rf.dims[3]) : null;
      if (nativeGop != null) {
        try {
          for (let ci = 0; ci < gop.chunks.length; ci++) {
            const blob = gop.chunks[ci], dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
            const oh = dv.getUint16(0, false), ow = dv.getUint16(2, false), qp = blob[4] & 0x7f, zLen = dv.getUint32(5, false), yLen = dv.getUint32(9, false);
            const ph = ((oh + 63) >> 6) << 6, pw = ((ow + 63) >> 6) << 6, yh = ph >>> 4, yw = pw >>> 4, zh = ph >>> 6, zw = pw >>> 6;
            const zHat = decodeVideoZHat(blob.subarray(13, 13 + zLen), qp, zh, zw, omvt), yBytes = blob.subarray(13 + zLen, 13 + zLen + yLen);
            const valid = gop.valids[ci] || 8;
            onStatus(`Decoding video (${Math.min(totalEst, frames.length + valid)}/${totalEst} frames)…`, Math.round((frames.length / Math.max(1, totalEst)) * 100));
            const chunkFrames = await this._decodeNativeVideoChunk(nativeGop, { oh, ow, qp, valid, resetMem: Boolean(gop.resets[ci]), skipMem: ci + 1 >= gop.chunks.length, colorMode, yh, yw, zh, zw, zHat, yBytes });
            for (let fi = 0; fi < (chunkFrames?.length || 0); fi++) {
              const rgba = chunkFrames[fi]; frames.push(rgba); onFrame({ index: frames.length - 1, total: totalEst, rgba, width: ow, height: oh, fps: vd.fps });
            }
            await yieldUI();
          }
        } finally { await this._closeNativeVideoGop(nativeGop); }
        continue;
      }
      const rfT = new ort.Tensor("float32", rf.data, rf.dims);
      let mem = (await sInit.run({ ref_feature: rfT })).memory; dropT(rfT);
      for (let ci = 0; ci < gop.chunks.length; ci++) {
        const blob = gop.chunks[ci], dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
        const oh = dv.getUint16(0, false), ow = dv.getUint16(2, false), qp = blob[4] & 0x7f, zLen = dv.getUint32(5, false), yLen = dv.getUint32(9, false);
        const ph = ((oh + 63) >> 6) << 6, pw = ((ow + 63) >> 6) << 6, yh = ph >>> 4, yw = pw >>> 4, zh = ph >>> 6, zw = pw >>> 6;
        const zHat = decodeVideoZHat(blob.subarray(13, 13 + zLen), qp, zh, zw, omvt), yBytes = blob.subarray(13 + zLen, 13 + zLen + yLen);
        const qpT = new ort.Tensor("int64", BigInt64Array.from([BigInt(qp)]), [1]);
        onStatus(`Decoding video (${Math.min(totalEst, frames.length + (gop.valids[ci] || 8))}/${totalEst} frames)…`, Math.round((frames.length / Math.max(1, totalEst)) * 100));
        let y_hat, ctx;
        if (isVideoV5Y(yBytes)) {
          const v5Dec = await this._createVideoV5Decoder(yBytes);
          ({ y_hat, ctx } = await this._runVideoV5Prior(v5P, zHat, mem, qpT, yh, yw, zh, zw, async (si, mk, sc) => { const sk = new Float32Array(mk.length); for (let i = 0; i < mk.length; i++) sk[i] = sc[mk[i]]; return v5Dec.decodeStep(sk); }));
        } else {
          const rTot = decodeVideoV4Y(yBytes, yh, yw), zT = new ort.Tensor("float32", zHat, [1, 128, zh, zw]), rT = new ort.Tensor("float32", rTot, [1, 256, yh, yw]);
          ({ y_hat, ctx } = await sPrior.run({ z_hat: zT, r_tot: rT, memory: mem, qp: qpT })); dropT(zT, rT);
        }
        const { frames_rgb, next_feature, reset_feature } = await sDec.run({ y_hat, ctx, qp: qpT }), prevMem = mem; dropT(y_hat, ctx, qpT);
        mem = ci + 1 >= gop.chunks.length ? null : (gop.resets[ci] ? (await sInit.run({ ref_feature: reset_feature })).memory : (await sStep.run({ memory: mem, ref_feature: next_feature })).next_memory);
        dropT(prevMem, next_feature, reset_feature);
        const fData = frames_rgb.data, nF = Math.min(gop.valids[ci] || 8, frames_rgb.dims[1]), fH = frames_rgb.dims[3], fW = frames_rgb.dims[4], fPl = fH * fW;
        const ph4 = ((oh + 3) >> 2) << 2, pw4 = ((ow + 3) >> 2) << 2, rPl = ph4 * pw4;
        for (let fi = 0; fi < nF; fi++) {
          const base = fi * 3 * fPl; let rgba;
          if (sRef) {
            const cur = new Float32Array(3 * oh * ow);
            for (let c = 0; c < 3; c++) for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) { const v = fData[base + c * fPl + y * fW + x]; cur[c * oh * ow + y * ow + x] = v < 0 ? 0 : v > 1 ? 1 : v; }
            const t1 = new ort.Tensor("float32", padChwEdge(cur, oh, ow, ph4, pw4), [1, 3, ph4, pw4]), t2 = new ort.Tensor("float32", padChwEdge(prevDec, oh, ow, ph4, pw4), [1, 3, ph4, pw4]), t3 = new ort.Tensor("float32", padChwEdge(prevEnh, oh, ow, ph4, pw4), [1, 3, ph4, pw4]);
            const rOutT = (await sRef.run({ x_dec_t: t1, x_dec_prev: t2, x_prev_enh: t3, qp_norm: qpNormT })).x_enh_t; dropT(t1, t2, t3);
            const rOut = rOutT.data, enh = new Float32Array(3 * oh * ow);
            for (let c = 0; c < 3; c++) for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) { const v = rOut[c * rPl + y * pw4 + x]; enh[c * oh * ow + y * ow + x] = v < 0 ? 0 : v > 1 ? 1 : v; }
            dropT(rOutT); prevDec = cur; prevEnh = enh; rgba = rgbChwToRgba(enh, ow, ow, oh, oh * ow, colorMode);
          } else rgba = rgbChwToRgba(fData.subarray(base, base + 3 * fPl), fW, ow, oh, fPl, colorMode);
          frames.push(rgba); onFrame({ index: frames.length - 1, total: totalEst, rgba, width: ow, height: oh, fps: vd.fps });
        }
        dropT(frames_rgb); await yieldUI();
      }
      dropT(mem);
    }
    dropT(qpNormT);
    if (vd.audioOmniBytes && !audioDecoded) await decodeAudioTrack();
    return { width: vd.ew, height: vd.eh, fps: vd.fps, frames, audio, decodeMs: performance.now() - t0, isHdr: Boolean(vd.colorMeta?.is_hdr), colorMeta: vd.colorMeta };
  }

  async decodeOmniBuffer(bytes, onStatus = () => {}, onFrame = () => {}, opts = {}) {
    const parsed = parseOmniFile(bytes);
    const run = async () => {
      if (parsed.imageOi5p) return { kind: "image", parsed, image: await this.decodeOi5pToRgba(parsed.imageOi5p, onStatus, { colorMode: resolveImageIccColorMode(parsed.iccProfile) }) };
      if (parsed.audioOav7) return { kind: "audio", parsed, audio: await this.decodeOav7(parsed.audioOav7, onStatus) };
      if (parsed.videoData) return { kind: "video", parsed, video: await this.decodeVideo(parsed, onStatus, onFrame, opts) };
      return { kind: "unknown", parsed };
    };
    try { return await run(); }
    catch (err) {
      if (this.hasWebGPU && isWebGpuRuntimeErr(err)) {
        await this._fallbackToWasm();
        onFrame({ reset: true });
        onStatus("Switching to compatibility engine…", 8);
        return await run();
      }
      throw err;
    }
  }
}

export function createStreamVideoPlayer({ vidScrub, vidPlay, vidTime, vidFrame = null, vidMute, vidBar, draw, fmtSec, onStatus, onMeta = () => {}, onStartStream = () => {}, onReset = () => {}, createBlobUrl }) {
  let st = null, meta = null, pendAud = null, rafId = 0;
  const updateScrubTrack = () => {
    if (!st) { vidScrub.style.background = ""; return; }
    const maxI = Math.max(1, Number(vidScrub.max) || 1), tot = Math.max(st.frames.length, st.totalEst || 1);
    const p = Math.max(0, Math.min(100, (st.curIdx / maxI) * 100));
    const b = st.streaming ? Math.max(p, Math.min(100, (st.frames.length / tot) * 100)) : 100;
    vidScrub.style.background = `linear-gradient(to right, var(--played) 0% ${p.toFixed(2)}%, var(--buffered) ${p.toFixed(2)}% ${b.toFixed(2)}%, var(--track) ${b.toFixed(2)}% 100%)`;
  };
  const render = (idx) => {
    if (!st?.frames.length) return;
    const c = Math.max(0, Math.min(st.frames.length - 1, idx)), tot = Math.max(st.frames.length, st.totalEst || 1);
    st.curIdx = c; draw(st.frames[c], st.width, st.height);
    vidScrub.value = String(c); vidTime.textContent = `${fmtSec(c / st.fps)} / ${fmtSec(tot / st.fps)}`;
    if (vidFrame) vidFrame.textContent = st.streaming ? `${c + 1} / ${st.frames.length} (of ${tot})` : `${c + 1} / ${st.frames.length}`;
    updateScrubTrack();
  };
  const bufLabel = () => (!st.autoStarted ? (st.frames.length >= st.startBuf && st.hasAudio && !st.audioEl ? "Preparing synced audio…" : `Buffering first second (${Math.min(st.frames.length, st.startBuf)} / ${st.startBuf} frames)…`) : "Buffering next frames…");
  const loop = () => {
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    const tick = () => {
      if (!st?.playing) { rafId = 0; return; }
      const { frames, fps, audioEl: aEl, streaming } = st, dur = frames.length / fps, totDur = Math.max(frames.length, st.totalEst || 1) / fps;
      let t = aEl && !aEl.paused && !aEl.ended ? aEl.currentTime : (performance.now() - st.t0) / 1000;
      if (streaming) {
        const idx = Math.max(0, Math.floor(t * fps));
        if (idx >= frames.length - 1) {
          const last = frames.length - 1;
          if (last !== st.curIdx) render(last); else updateScrubTrack();
          st.playing = false; st.buffering = true;
          if (aEl) { aEl.pause(); aEl.currentTime = last / fps; }
          onStatus("Buffering next frames…", Math.round((frames.length / Math.max(1, st.totalEst)) * 100));
          rafId = 0; return;
        }
        if (idx !== st.curIdx) render(idx); else vidTime.textContent = `${fmtSec(t)} / ${fmtSec(totDur)}`;
      } else {
        if (t >= dur) { t = 0; st.t0 = performance.now(); if (aEl) { aEl.currentTime = 0; aEl.play().catch(() => {}); } }
        const idx = Math.max(0, Math.min(frames.length - 1, Math.floor(t * fps)));
        if (idx !== st.curIdx) render(idx); else vidTime.textContent = `${fmtSec(t)} / ${fmtSec(totDur)}`;
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
  };
  const begin = () => {
    if (!st) return;
    st.autoStarted = true; st.buffering = false; st.userPaused = false; st.playing = true; vidPlay.textContent = "Pause";
    const t = st.curIdx / st.fps; st.t0 = performance.now() - t * 1000;
    if (st.audioEl) { st.audioEl.currentTime = t; st.audioEl.play().catch(() => {}); }
    loop();
  };
  const attachAudio = (audio) => {
    if (!st) return;
    if (audio?.wavBlob) {
      const aEl = new Audio(createBlobUrl(audio.wavBlob)); aEl.preload = "auto";
      st.audioEl = aEl; st.audioReady = true; vidMute.textContent = "Mute"; vidMute.classList.remove("hidden");
      if (st.playing && !st.buffering) { aEl.currentTime = st.curIdx / st.fps; aEl.play().catch(() => {}); }
    } else { st.hasAudio = false; st.audioReady = true; }
  };
  const maybeAdvance = () => {
    if (!st?.streaming || st.userPaused) return;
    const pct = Math.round((st.frames.length / Math.max(1, st.totalEst)) * 100);
    if (!st.autoStarted) {
      if (st.frames.length >= st.startBuf && (!st.hasAudio || st.audioEl)) { begin(); onStatus(`Decoding video (${st.frames.length}/${st.totalEst} frames)…`, pct); }
      else onStatus(bufLabel(), pct);
    } else if (st.buffering && st.frames.length - 1 - st.curIdx >= Math.min(8, Math.max(1, st.totalEst - 1 - st.curIdx))) {
      begin(); onStatus(`Decoding video (${st.frames.length}/${st.totalEst} frames)…`, pct);
    }
  };
  const togglePlay = () => {
    if (!st) return;
    if (st.playing || (st.buffering && st.autoStarted)) { st.playing = false; st.buffering = false; st.userPaused = true; vidPlay.textContent = "Play"; st.audioEl?.pause(); return; }
    if (st.streaming && st.curIdx >= st.frames.length - 1) { st.autoStarted = true; st.userPaused = false; st.buffering = true; st.playing = false; vidPlay.textContent = "Pause"; onStatus("Buffering next frames…", Math.round((st.frames.length / Math.max(1, st.totalEst)) * 100)); return; }
    begin();
  };
  const seek = (idx) => {
    if (!st) return;
    render(Math.max(0, Math.min(st.frames.length - 1, idx)));
    const t = st.curIdx / st.fps; st.t0 = performance.now() - t * 1000;
    if (st.audioEl) st.audioEl.currentTime = t;
    if (st.streaming && st.buffering && st.autoStarted && !st.userPaused && st.curIdx < st.frames.length - 1) begin();
  };
  const step = (d) => { if (!st) return; if (st.playing || (st.buffering && st.autoStarted)) togglePlay(); else st.userPaused = true; seek(st.curIdx + d); };
  const toggleMute = () => { if (!st?.audioEl) return; st.audioEl.muted = !st.audioEl.muted; vidMute.textContent = st.audioEl.muted ? "Unmute" : "Mute"; };
  const stop = () => {
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    if (st?.audioEl) { st.audioEl.pause(); st.audioEl.src = ""; }
    st = null; meta = null; pendAud = null; vidScrub.style.background = "";
  };
  const onDecodeStatus = (msg, pct = null) => { onStatus(st?.streaming && st.buffering && /^Decoding video\b/.test(String(msg || "")) ? bufLabel() : msg, pct); };
  const pushFrame = (fr) => {
    if (fr?.reset) { onReset(); return; }
    if (fr?.type === "meta") { meta = fr; onMeta(fr); return; }
    if (fr?.type === "audio") { if (st?.streaming) { attachAudio(fr.audio); maybeAdvance(); } else pendAud = { audio: fr.audio || null }; return; }
    if (!st || !st.streaming) {
      const fps = fr.fps || meta?.fps || 30, totalEst = Math.max(1, fr.total || meta?.total || 1);
      const startBuf = Math.min(totalEst, Math.max(9, Math.ceil(fps))), hasAudio = Boolean(meta?.hasAudio);
      vidMute.classList.add("hidden"); vidBar.classList.remove("hidden");
      st = { width: fr.width, height: fr.height, fps, frames: [fr.rgba], totalEst, startBuf, streaming: true, hasAudio, audioReady: !hasAudio, curIdx: 0, playing: false, autoStarted: false, buffering: true, userPaused: false, t0: performance.now(), audioEl: null };
      if (pendAud) { attachAudio(pendAud.audio); pendAud = null; }
      vidScrub.max = String(Math.max(1, totalEst - 1)); vidPlay.textContent = "Play";
      render(0); onStartStream(fr); maybeAdvance();
    } else {
      st.frames.push(fr.rgba);
      if (fr.total && fr.total > st.totalEst) { st.totalEst = fr.total; st.startBuf = Math.min(st.totalEst, Math.max(9, Math.ceil(st.fps))); vidScrub.max = String(Math.max(1, st.totalEst - 1)); }
      if (vidFrame) vidFrame.textContent = `${st.curIdx + 1} / ${st.frames.length} (of ${Math.max(st.frames.length, st.totalEst)})`;
      updateScrubTrack(); maybeAdvance();
    }
  };
  const mount = (v) => {
    const reuse = Boolean(st?.streaming && st.width === v.width && st.height === v.height), existingAudio = reuse ? st.audioEl : null;
    const syncAudio = existingAudio || (v.audio ? Object.assign(new Audio(createBlobUrl(v.audio.wavBlob)), { preload: "auto" }) : null);
    if (syncAudio) { vidMute.textContent = syncAudio.muted ? "Unmute" : "Mute"; vidMute.classList.remove("hidden"); } else vidMute.classList.add("hidden");
    const keepIdx = reuse ? Math.min(v.frames.length - 1, st.curIdx) : 0, wasPlaying = reuse && st.playing && !st.buffering;
    const keepPlay = reuse ? (!st.userPaused && (st.playing || st.buffering)) : true, keepT0 = wasPlaying ? st.t0 : performance.now() - (keepIdx / v.fps) * 1000;
    st = { ...v, totalEst: v.frames.length, startBuf: v.frames.length, streaming: false, hasAudio: Boolean(syncAudio), audioReady: true, curIdx: keepIdx, playing: keepPlay, autoStarted: true, buffering: false, userPaused: reuse ? Boolean(st.userPaused) : false, t0: keepT0, audioEl: syncAudio };
    vidScrub.max = String(Math.max(1, v.frames.length - 1)); vidPlay.textContent = keepPlay ? "Pause" : "Play"; vidBar.classList.remove("hidden");
    render(keepIdx);
    if (syncAudio) {
      if (!existingAudio || (!wasPlaying && keepPlay)) syncAudio.currentTime = keepIdx / v.fps;
      if (keepPlay && syncAudio.paused) syncAudio.play().catch(() => {}); else if (!keepPlay && !syncAudio.paused) syncAudio.pause();
    }
    if (keepPlay) loop();
    return reuse;
  };
  return { getState: () => st, canReuse: (v) => Boolean(st?.streaming && st.width === v.width && st.height === v.height), updateScrubTrack, stop, onDecodeStatus, pushFrame, mount, togglePlay, seek, step, toggleMute };
}
