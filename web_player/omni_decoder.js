/**
 * omni_decoder.js — Offline Client-Side WebGPU / WASM `.omni` Neural Decoder.
 *
 * Uses `onnxruntime-web` (WebGPU with automatic WASM SIMD fallback) + `pulse_rans.js`
 * to decode real OmniImage-V5.4 (`OI5P`) files and OmniVideo-V5.3 keyframes 100% locally
 * in the browser with ZERO server calls during decode. Also builds stereo 48 kHz RIFF WAV
 * blobs client-side for OmniAudio-V7 (`OAV7`).
 */

import { parseOmniFile } from "./omni_parser.js";
import { decodePulseYPart, decodePulseZAndScales, parseOmpeSidecar } from "./pulse_rans.js";

const IDB_NAME = "omnicodec_offline_decoders_v3";
const IDB_STORE = "artifacts";

async function idbGet(key) {
  if (typeof indexedDB === "undefined") return null;
  return new Promise((resolve) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => { if (!req.result.objectStoreNames.contains(IDB_STORE)) req.result.createObjectStore(IDB_STORE); };
    req.onsuccess = () => {
      const tx = req.result.transaction(IDB_STORE, "readonly");
      const g = tx.objectStore(IDB_STORE).get(key);
      g.onsuccess = () => resolve(g.result || null);
      g.onerror = () => resolve(null);
    };
    req.onerror = () => resolve(null);
  });
}

async function idbPut(key, val) {
  if (typeof indexedDB === "undefined") return;
  return new Promise((resolve) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => { if (!req.result.objectStoreNames.contains(IDB_STORE)) req.result.createObjectStore(IDB_STORE); };
    req.onsuccess = () => {
      const tx = req.result.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).put(val, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    };
    req.onerror = () => resolve();
  });
}

export function encodeStereoWav16(left, right, sampleRate = 48000) {
  const n = Math.min(left.length, right.length);
  const buf = new ArrayBuffer(44 + n * 4);
  const dv = new DataView(buf);
  const wStr = (off, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i)); };
  wStr(0, "RIFF"); dv.setUint32(4, 36 + n * 4, true); wStr(8, "WAVE");
  wStr(12, "fmt "); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 2, true);
  dv.setUint32(24, sampleRate, true); dv.setUint32(28, sampleRate * 4, true);
  dv.setUint16(32, 4, true); dv.setUint16(34, 16, true);
  wStr(36, "data"); dv.setUint32(40, n * 4, true);
  for (let i = 0, o = 44; i < n; i++, o += 4) {
    dv.setInt16(o, Math.max(-32768, Math.min(32767, Math.round(left[i] * 32767))), true);
    dv.setInt16(o + 2, Math.max(-32768, Math.min(32767, Math.round(right[i] * 32767))), true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

export class OmniOfflineDecoder {
  constructor(modelsBaseUrl = "../models/exported_decoders", precision = "fp32") {
    this.modelsBaseUrl = modelsBaseUrl.replace(/\/+$/, "");
    this.precision = precision;
    this.sessions = new Map();
    this.ompe = null;
    this.provider = "wasm";
    this.hasWebGPU = false;
  }

  async init(onStatus = () => {}) {
    if (typeof navigator !== "undefined" && navigator.gpu) {
      try {
        const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        if (ad) { this.hasWebGPU = true; this.provider = "webgpu"; }
      } catch { this.hasWebGPU = false; }
    }
    onStatus(this.hasWebGPU ? "WebGPU Ready" : "WASM SIMD Ready");
    return { hasWebGPU: this.hasWebGPU, provider: this.provider };
  }

  async _fetchCached(relPath) {
    const key = `${this.modelsBaseUrl}/${relPath}`;
    const cached = await idbGet(key);
    if (cached) return new Uint8Array(cached);
    const resp = await fetch(key);
    if (!resp.ok) throw new Error(`Failed loading local model asset ${relPath} (HTTP ${resp.status})`);
    const ab = await resp.arrayBuffer();
    await idbPut(key, ab);
    return new Uint8Array(ab);
  }

  async loadOmpe(onStatus = () => {}) {
    if (this.ompe) return this.ompe;
    onStatus("Loading OMPE entropy tables (1.64 MB)…");
    const zst = await this._fetchCached("pulse_entropy_tables.bin.zst");
    this.ompe = parseOmpeSidecar(zst);
    return this.ompe;
  }

  async loadSession(name, onStatus = () => {}) {
    if (this.sessions.has(name)) return this.sessions.get(name);
    const ort = globalThis.ort;
    if (!ort) throw new Error("onnxruntime-web (globalThis.ort) is not loaded");
    if (ort.env) ort.env.logLevel = "error";
    const suffix = this.precision === "fp16" ? "fp16.onnx" : "webgpu.onnx";
    onStatus(`Loading ${name} (${this.precision.toUpperCase()})…`);
    const bytes = await this._fetchCached(`${name}/${name}.${suffix}`);
    const providers = this.hasWebGPU ? ["webgpu", "wasm"] : ["wasm"];
    let sess;
    try {
      sess = await ort.InferenceSession.create(bytes, { executionProviders: providers });
    } catch {
      this.provider = "wasm";
      sess = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    }
    this.sessions.set(name, sess);
    return sess;
  }

  async decodeOi5pToRgba(oi5p, onStatus = () => {}) {
    const ort = globalThis.ort;
    const t0 = performance.now();
    const tables = await this.loadOmpe(onStatus);
    const [s1, s2, sDec] = await Promise.all([
      this.loadSession("image_pulse_em_step1", onStatus),
      this.loadSession("image_pulse_em_step2", onStatus),
      this.loadSession("image_pulse_decoder", onStatus),
    ]);
    onStatus("Decoding PULSE rANS latents…");
    const { zNchw, part0, part1, dec } = decodePulseZAndScales(oi5p.stream, oi5p.qp, oi5p.cz, oi5p.zh, oi5p.zw, tables);
    const qpT = new ort.Tensor("int64", BigInt64Array.from([BigInt(oi5p.qp)]), [1]);
    const zT = new ort.Tensor("float32", zNchw, [1, oi5p.cz, oi5p.zh, oi5p.zw]);

    onStatus("Running PULSE neural decoder…");
    const out1 = await s1.run({ z_hat: zT, qp: qpT });
    const common = out1.common, qDec = out1.q_dec.data, means0 = out1.means_0.data;

    const p0 = decodePulseYPart(dec, part0, 0, oi5p.yh, oi5p.yw, tables);
    const nY = p0.ySym.length;
    const yHat0 = new Float32Array(nY);
    for (let i = 0; i < nY; i++) yHat0[i] = (p0.ySym[i] + means0[i]) * p0.mask[i];

    const out2 = await s2.run({ y_hat_0: new ort.Tensor("float32", yHat0, [1, oi5p.cy, oi5p.yh, oi5p.yw]), common, qp: qpT });
    const means1 = out2.means_1.data;

    const p1 = decodePulseYPart(dec, part1, 1, oi5p.yh, oi5p.yw, tables);
    const yHat = new Float32Array(nY);
    for (let i = 0; i < nY; i++) yHat[i] = (yHat0[i] + (p1.ySym[i] + means1[i]) * p1.mask[i]) * qDec[i];

    const outRgb = await sDec.run({ y_hat: new ort.Tensor("float32", yHat, [1, oi5p.cy, oi5p.yh, oi5p.yw]), qp: qpT });
    const rgb = outRgb.rgb01.data;
    const padH = outRgb.rgb01.dims[2], padW = outRgb.rgb01.dims[3], plane = padH * padW;
    const W = oi5p.origW, H = oi5p.origH;
    const rgba = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) {
      const srcRow = y * padW, dstRow = y * W * 4;
      for (let x = 0; x < W; x++) {
        const s = srcRow + x, d = dstRow + x * 4;
        rgba[d] = Math.round(Math.max(0, Math.min(1, rgb[s])) * 255);
        rgba[d + 1] = Math.round(Math.max(0, Math.min(1, rgb[plane + s])) * 255);
        rgba[d + 2] = Math.round(Math.max(0, Math.min(1, rgb[2 * plane + s])) * 255);
        rgba[d + 3] = 255;
      }
    }
    return { width: W, height: H, rgba, decodeMs: performance.now() - t0, provider: this.provider };
  }

  async decodeOmniBuffer(bytes, onStatus = () => {}) {
    const parsed = parseOmniFile(bytes);
    if (parsed.imageOi5p) {
      const img = await this.decodeOi5pToRgba(parsed.imageOi5p, onStatus);
      return { kind: "image", parsed, image: img };
    }
    if (parsed.videoSummary && parsed.videoSummary.firstKeyframeOmni) {
      const kfParsed = parseOmniFile(parsed.videoSummary.firstKeyframeOmni);
      const kfImg = kfParsed.imageOi5p ? await this.decodeOi5pToRgba(kfParsed.imageOi5p, onStatus) : null;
      return { kind: "video", parsed, keyframe: kfImg };
    }
    if (parsed.audioOav7) return { kind: "audio", parsed };
    return { kind: "unknown", parsed };
  }
}
