/**
 * omni_decoder.js — 100% Client-Side 3-Modality WebGPU / WASM `.omni` Decoder.
 * Decodes Images (`OI5P`), Audio (`OAV7`), and Video (`omni_video_dcvc_uf` + `OAV7`)
 * locally with ZERO server decode calls, lazy-loaded & IndexedDB-cached ONNX weights.
 */
import { parseOav7Header, parseOmniFile } from "./omni_parser.js";
import { decodePulseYPart, decodePulseZAndScales, encodePulseOi5p, packOmniImageV5Container, parseOmpeSidecar } from "./pulse_rans.js";
import {
  AUDIO_PASS_SCHED, ConstrictionAnsDecoder, VideoV5YDecoder, audioLogitsToPgCdf, audioLogitsToV1Cdf,
  buildDcvcMasks4x, computeAdaptiveMsDepths, decodeVideoV4Y, decodeVideoZHat, encodeAudioPg01Body,
  encodeVideoV5Y, encodeVideoZHat, inflateZlib, isVideoV5Y, packOmniAudioV7Container, packOmniVideoV5Container,
  parseOmvtSidecar, resample44100To48000, resample48000To44100, resampleLinearOrSinc,
  rgbChw01ToYcbcrUnshuffle8, rgbFramesToYcbcrUnshuffle, rgbToYcbcrUnshuffle8, roundHalfToEven,
} from "./constriction_rans.js";

const IDB_NAME = "omnicodec_offline_decoders_v4", IDB_STORE = "artifacts", ROI_GAINS = [0.74, 0.94, 1.16, 1.48], PASS_SCHED = AUDIO_PASS_SCHED;
const V5_PRIOR_NAMES = ["video_dcvc_uf_prior_v5_common", "video_dcvc_uf_prior_v5_adaptor_1", "video_dcvc_uf_prior_v5_adaptor_2", "video_dcvc_uf_prior_v5_adaptor_3", "video_dcvc_uf_prior_v5_spatial"];
const yieldUI = () => new Promise((r) => setTimeout(r, 0));
export const PRESET_QUALITIES = { max_compression: { image: 24, audio: 16, video: 16 }, balanced: { image: 42, audio: 32, video: 32 }, highest_quality: { image: 75, audio: 55, video: 65 } };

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

function rgbChwToRgba(rgb, padW, W, H, planeStride) {
  const rgba = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const s = y * padW + x, d = (y * W + x) * 4;
    rgba[d] = Math.round(Math.max(0, Math.min(1, rgb[s])) * 255);
    rgba[d + 1] = Math.round(Math.max(0, Math.min(1, rgb[planeStride + s])) * 255);
    rgba[d + 2] = Math.round(Math.max(0, Math.min(1, rgb[2 * planeStride + s])) * 255);
    rgba[d + 3] = 255;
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
    this.sessions = new Map(); this.ompe = null; this.omvt = null;
    this.provider = "wasm"; this.hasWebGPU = false; this.hasF16 = false;
  }

  async init(onStatus = () => {}) {
    if (typeof navigator !== "undefined" && navigator.gpu) {
      try {
        const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        if (ad) { this.hasWebGPU = true; this.provider = "webgpu"; this.hasF16 = ad.features?.has?.("shader-f16") || false; }
      } catch { this.hasWebGPU = false; }
    }
    onStatus(this.hasWebGPU ? `WebGPU Ready${this.hasF16 ? " (FP16)" : ""}` : "WASM SIMD Ready");
    return { hasWebGPU: this.hasWebGPU, hasF16: this.hasF16, provider: this.provider };
  }

  async _fetchCached(relPath, onStatus = () => {}, label = relPath) {
    const key = `${this.modelsBaseUrl}/${relPath}`, cached = await idbGet(key);
    if (cached) return new Uint8Array(cached);
    const resp = await fetch(key);
    if (!resp.ok) throw new Error(`Failed loading model asset ${relPath} (HTTP ${resp.status})`);
    const total = Number(resp.headers.get("content-length") || 0);
    if (!resp.body || !total) { const ab = await resp.arrayBuffer(); await idbPut(key, ab); return new Uint8Array(ab); }
    const reader = resp.body.getReader(), chunks = []; let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read(); if (done) break;
      chunks.push(value); loaded += value.byteLength;
      const pct = Math.min(99, Math.round((loaded / total) * 100));
      onStatus(`Downloading ${label} (${(loaded / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB · ${pct}%)`, pct);
    }
    const out = new Uint8Array(loaded); let pos = 0;
    for (const c of chunks) { out.set(c, pos); pos += c.byteLength; }
    await idbPut(key, out.buffer); return out;
  }

  async loadOmpe(onStatus = () => {}) { return this.ompe || (this.ompe = parseOmpeSidecar(await this._fetchCached("pulse_entropy_tables.bin.zst", onStatus, "OMPE tables"))); }
  async loadOmvt(onStatus = () => {}) { return this.omvt || (this.omvt = parseOmvtSidecar(await this._fetchCached("video_dcvc_uf_tables.bin.zst", onStatus, "OMVT tables"))); }

  _resolveSuffix(name, override) {
    if (name === "audio_v7_prior" || name === "audio_v7_dac_encoder" || name === "video_dcvc_uf_encoder" || name.startsWith("video_dcvc_uf_prior")) return "webgpu.onnx";
    const p = override || (this.precision === "auto" ? (this.hasWebGPU && this.hasF16 ? "fp16" : "int8") : this.precision);
    return p === "fp16" ? "fp16.onnx" : (p === "int8" && !name.startsWith("image_pulse_")) ? "int8_dynamic.onnx" : "webgpu.onnx";
  }

  async loadSession(name, onStatus = () => {}, precOverride = null, forceWasm = false) {
    const suf = this._resolveSuffix(name, precOverride), cacheKey = `${name}:${suf}:${forceWasm}`;
    if (this.sessions.has(cacheKey)) return this.sessions.get(cacheKey);
    const ort = globalThis.ort; if (!ort) throw new Error("onnxruntime-web (globalThis.ort) is not loaded");
    if (ort.env) ort.env.logLevel = "error";
    const bytes = await this._fetchCached(`${name}/${name}.${suf}`, onStatus, name);
    onStatus(`Initializing ${name}…`);
    const useGpu = this.hasWebGPU && !forceWasm && !suf.includes("int8") && (!suf.includes("fp16") || this.hasF16);
    let sess;
    try { sess = await ort.InferenceSession.create(bytes, { executionProviders: useGpu ? ["webgpu", "wasm"] : ["wasm"] }); }
    catch { sess = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }); }
    this.sessions.set(cacheKey, sess); return sess;
  }

  async decodeOi5pToRgba(oi5p, onStatus = () => {}, { forceFp32 = false, forceWasm = false, returnRgb01 = false } = {}) {
    const ort = globalThis.ort, t0 = performance.now(), tables = await this.loadOmpe(onStatus);
    const imgP = forceFp32 ? "fp32" : (this.precision === "auto" ? (this.hasWebGPU && this.hasF16 ? "fp16" : "fp32") : this.precision);
    const [s1, s2, sDec] = await Promise.all(["image_pulse_em_step1", "image_pulse_em_step2", "image_pulse_decoder"].map((n) => this.loadSession(n, onStatus, imgP, forceWasm)));
    onStatus("Decoding PULSE rANS latents…");
    const { zNchw, part0, part1, dec } = decodePulseZAndScales(oi5p.stream, oi5p.qp, oi5p.cz, oi5p.zh, oi5p.zw, tables);
    const qpT = new ort.Tensor("int64", BigInt64Array.from([BigInt(oi5p.qp)]), [1]);
    const out1 = await s1.run({ z_hat: new ort.Tensor("float32", zNchw, [1, oi5p.cz, oi5p.zh, oi5p.zw]), qp: qpT });
    const common = out1.common, qDec = out1.q_dec.data, means0 = out1.means_0.data;
    const p0 = decodePulseYPart(dec, part0, 0, oi5p.yh, oi5p.yw, tables), nY = p0.ySym.length, yHat0 = new Float32Array(nY);
    for (let i = 0; i < nY; i++) yHat0[i] = (p0.ySym[i] + means0[i]) * p0.mask[i];
    const means1 = (await s2.run({ y_hat_0: new ort.Tensor("float32", yHat0, [1, oi5p.cy, oi5p.yh, oi5p.yw]), common, qp: qpT })).means_1.data;
    const p1 = decodePulseYPart(dec, part1, 1, oi5p.yh, oi5p.yw, tables), yHat = new Float32Array(nY);
    for (let i = 0; i < nY; i++) yHat[i] = (yHat0[i] + (p1.ySym[i] + means1[i]) * p1.mask[i]) * qDec[i];
    if (oi5p.hasRoi && oi5p.roiBlob?.length) {
      const raw = await inflateZlib(oi5p.roiBlob), hw = oi5p.yh * oi5p.yw;
      for (let i = 0; i < hw; i++) { const g = ROI_GAINS[(raw[i >>> 2] >>> ((i & 3) * 2)) & 3]; for (let c = 0; c < oi5p.cy; c++) yHat[c * hw + i] /= g; }
    }
    const outRgb = await sDec.run({ y_hat: new ort.Tensor("float32", yHat, [1, oi5p.cy, oi5p.yh, oi5p.yw]), qp: qpT });
    const padW = outRgb.rgb01.dims[3], planeStride = outRgb.rgb01.dims[2] * padW;
    const res = { width: oi5p.origW, height: oi5p.origH, rgba: rgbChwToRgba(outRgb.rgb01.data, padW, oi5p.origW, oi5p.origH, planeStride), decodeMs: performance.now() - t0, provider: this.provider };
    if (returnRgb01) { res.rgb01 = outRgb.rgb01.data; res.rgb01PadW = padW; res.rgb01PlaneStride = planeStride; }
    return res;
  }

  async _runVideoV5Prior(v5P, zHat, mem, qpT, yh, yw, zh, zw, stepFn) {
    const ort = globalThis.ort, [sCom, sA1, sA2, sA3, sSp] = v5P, masks = buildDcvcMasks4x(yh, yw), nY = 256 * yh * yw;
    const com = await sCom.run({ z_hat: new ort.Tensor("float32", zHat, [1, 128, zh, zw]), memory: mem, qp: qpT }), qDec = com.q_dec.data, ysf = new Float32Array(nY);
    const apply = (si, sc, mn) => { const mk = masks[si], rk = stepFn(si, mk, sc, mn, qDec); for (let i = 0; i < mk.length; i++) ysf[mk[i]] = rk[i] + mn[mk[i]]; };
    apply(0, com.scales_0.data, com.means_0.data);
    for (let si = 1; si <= 3; si++) { const h = (await [sA1, sA2, sA3][si - 1].run({ y_so_far: new ort.Tensor("float32", ysf, [1, 256, yh, yw]), cp_red: com.cp_red })).h, sp = await sSp.run({ h }); apply(si, sp.scales_k.data, sp.means_k.data); }
    for (let i = 0; i < nY; i++) ysf[i] *= qDec[i];
    return { y_hat: new ort.Tensor("float32", ysf, [1, 256, yh, yw]), ctx: com.ctx };
  }

  async encodeRgbaToOmni(rgba, width, height, { quality = 42, origBytes = 0, origFmt = "", forceFp32 = false, forceWasm = false, returnRgb01 = false } = {}, onStatus = () => {}) {
    const ort = globalThis.ort, t0 = performance.now(), qp = qualityToPulseQp(quality, width, height), tables = await this.loadOmpe(onStatus);
    const imgP = forceFp32 ? "fp32" : (this.precision === "auto" ? (this.hasWebGPU && this.hasF16 ? "fp16" : "fp32") : this.precision);
    const [sEnc, s1, s2, sDec] = await Promise.all(["image_pulse_encoder", "image_pulse_em_step1", "image_pulse_em_step2", "image_pulse_decoder"].map((n) => this.loadSession(n, onStatus, imgP, forceWasm)));
    const padH = (height + 63) & ~63, padW = (width + 63) & ~63, pl = padH * padW, rgb = new Float32Array(3 * pl);
    for (let y = 0; y < padH; y++) for (let x = 0, sy = y < height ? y : height - 1; x < padW; x++) {
      const s = (sy * width + (x < width ? x : width - 1)) * 4, d = y * padW + x;
      rgb[d] = rgba[s] / 255; rgb[pl + d] = rgba[s + 1] / 255; rgb[2 * pl + d] = rgba[s + 2] / 255;
    }
    onStatus("Encoding with OmniImage-V5.5 (Local)…", 35);
    const qpT = new ort.Tensor("int64", BigInt64Array.from([BigInt(qp)]), [1]);
    const encOut = await sEnc.run({ rgb01: new ort.Tensor("float32", rgb, [1, 3, padH, padW]), qp: qpT });
    const [, cy, yh, yw] = encOut.y.dims, [, cz, zh, zw] = encOut.z_hat.dims;
    const out1 = await s1.run({ z_hat: encOut.z_hat, qp: qpT });
    onStatus("Entropy coding (Pure-JS PULSE rANS)…", 65);
    const { oi5pBytes, yHat } = await encodePulseOi5p({
      y: encOut.y.data, zHat: encOut.z_hat.data, qDec: out1.q_dec.data, means0: out1.means_0.data, qp, origW: width, origH: height, cz, zh, zw, cy, yh, yw, tables,
      runEmStep2: async (yHat0) => (await s2.run({ y_hat_0: new ort.Tensor("float32", yHat0, [1, cy, yh, yw]), common: out1.common, qp: qpT })).means_1.data,
    });
    const encodeMs = performance.now() - t0, omniBytes = packOmniImageV5Container(oi5pBytes, { width, height, quality, pulseQp: qp, origBytes, origFmt });
    onStatus("Rendering A/B preview…", 88);
    const td0 = performance.now(), outRgb = await sDec.run({ y_hat: new ort.Tensor("float32", yHat, [1, cy, yh, yw]), qp: qpT });
    const rgb01PadW = outRgb.rgb01.dims[3], rgb01PlaneStride = outRgb.rgb01.dims[2] * rgb01PadW;
    const decodedRgba = rgbChwToRgba(outRgb.rgb01.data, rgb01PadW, width, height, rgb01PlaneStride), decodeMs = performance.now() - td0;
    let mse = 0; const nPix = width * height;
    for (let i = 0; i < nPix * 4; i += 4) for (let c = 0; c < 3; c++) { const d = rgba[i + c] - decodedRgba[i + c]; mse += d * d; }
    const psnrDb = mse > 0 ? 10 * Math.log10((255 * 255 * 3 * nPix) / mse) : 99.9;
    const res = { omniBytes, decodedRgba, width, height, qp, psnrDb, encodeMs, decodeMs, provider: this.provider, layerBreakdown: { HEADER: omniBytes.length - oi5pBytes.length - 4, BASE_SCAFFOLD: oi5pBytes.length } };
    if (returnRgb01) { res.rgb01 = outRgb.rgb01.data; res.rgb01PadW = rgb01PadW; res.rgb01PlaneStride = rgb01PlaneStride; }
    return res;
  }

  async encodeAudioToOmni(left, right, sampleRate, { quality = 32, origBytes = 0, origFmt = "" } = {}, onStatus = () => {}) {
    const ort = globalThis.ort, t0 = performance.now(), sr = Math.max(1, Math.round(sampleRate || 48000)), isMono = !right?.length;
    const lSrc = left instanceof Float32Array ? left : Float32Array.from(left), rSrc = isMono ? lSrc : (right instanceof Float32Array ? right : Float32Array.from(right)), nIn = Math.min(lSrc.length, rSrc.length);
    const l48 = sr === 48000 ? lSrc.subarray(0, nIn) : resampleLinearOrSinc(lSrc.subarray(0, nIn), sr, 48000), r48 = isMono ? l48 : (sr === 48000 ? rSrc.subarray(0, nIn) : resampleLinearOrSinc(rSrc.subarray(0, nIn), sr, 48000));
    const n48 = l48.length, n44 = Math.ceil((n48 * 147) / 160), l44 = resample48000To44100(l48, n44), r44 = isMono ? l44 : resample48000To44100(r48, n44), mid44 = new Float32Array(n44), side44 = new Float32Array(n44);
    for (let i = 0; i < n44; i++) { mid44[i] = 0.5 * (l44[i] + r44[i]); side44[i] = 0.5 * (l44[i] - r44[i]); }
    const padTail = (512 - ((n44 + 4096) % 512)) % 512, midEnc = replicatePad1d(mid44, 2048, 2048 + padTail), sideEnc = replicatePad1d(side44, 2048, 2048 + padTail), tTotal = (midEnc.length / 512) | 0;
    const [dacEncS, priorS] = await Promise.all([this.loadSession("audio_v7_dac_encoder", onStatus, "fp32"), this.loadSession("audio_v7_prior", onStatus, "fp32", true)]);
    const encMono = async (xPad, label, p0) => {
      const c9 = new Int32Array(9 * tTotal);
      for (let f0 = 0; f0 < tTotal; f0 += 80) {
        const f1 = Math.min(tTotal, f0 + 80), c0 = Math.max(0, f0 - 16), c1 = Math.min(tTotal, f1 + 16), seg = xPad.subarray(c0 * 512, c1 * 512);
        onStatus(`Encoding 44.1 kHz ${label}…`, p0 + Math.round((f0 / Math.max(1, tTotal)) * 22));
        const cT = (await dacEncS.run({ wav: new ort.Tensor("float32", seg, [1, 1, seg.length]) })).codes, tw = cT.dims[2], cd = cT.data;
        for (let q = 0; q < 9; q++) for (let i = 0, sB = q * tw + (f0 - c0), dB = q * tTotal + f0, n = f1 - f0; i < n; i++) c9[dB + i] = Number(cd[sB + i]);
        await yieldUI();
      }
      return c9;
    };
    const codes18 = new Int32Array(18 * tTotal); codes18.set(await encMono(midEnc, "Mid", 12), 0); codes18.set(await encMono(sideEnc, "Side", 34), 9 * tTotal);
    const { nqM, nqS } = computeAdaptiveMsDepths(replicatePad1d(mid44, 2048, 2048), replicatePad1d(side44, 2048, 2048), tTotal, quality, true, true);
    const body = await encodeAudioPg01Body(codes18, nqM, nqS, async (ctxSub, bs, pIdx, books) => (await priorS.run({ ctx_codes: new ort.Tensor("int64", ctxSub, [bs, 18, 256]), pass_idx: new ort.Tensor("int64", BigInt64Array.of(BigInt(pIdx)), [1]), book_indices: new ort.Tensor("int64", BigInt64Array.from(books.map(BigInt)), [books.length]) })).logits.data, (i, tot) => onStatus(`Audio PG01 rANS pass ${i + 1}/${tot}…`, 58 + Math.round((i / tot) * 26)));
    const oav7Bytes = new Uint8Array(17 + body.length), odv = new DataView(oav7Bytes.buffer);
    oav7Bytes.set([79, 65, 86, 55, 3], 0); odv.setUint32(5, n48 >>> 0, true); odv.setUint32(9, n44 >>> 0, true); odv.setUint32(13, body.length >>> 0, true); oav7Bytes.set(body, 17);
    const kbps = (oav7Bytes.length * 8) / Math.max(n48 / 48000, 1e-6) / 1000; let sumM = 0, sumS = 0; for (let i = 0; i < tTotal; i++) { sumM += nqM[i]; sumS += nqS[i]; }
    const omniBytes = packOmniAudioV7Container(oav7Bytes, { quality, channels: isMono ? 1 : 2, durationMs: (n48 / 48000) * 1000, origBytes, origFmt, kbps, meanNqM: sumM / Math.max(1, tTotal), meanNqS: sumS / Math.max(1, tTotal) });
    const encodeMs = performance.now() - t0, audio = await this.decodeOav7(parseOav7Header(oav7Bytes), (m, p) => onStatus(`Preview · ${m}`, 88 + Math.round(((p || 0) / 100) * 12)));
    return { omniBytes, audio, encodeMs, kbps, provider: this.provider };
  }

  async encodeVideoToOmni({ framesRgba, width, height, fps = 30, audioLeft = null, audioRight = null, audioSampleRate = 48000 }, { quality = 32, origBytes = 0, origFmt = "" } = {}, onStatus = () => {}, onFrame = () => {}) {
    if (!framesRgba?.length) throw new Error("encodeVideoToOmni requires at least 1 RGBA frame");
    const ort = globalThis.ort, t0 = performance.now(), nTotal = framesRgba.length, ew = Math.max(2, (width >>> 1) << 1), eh = Math.max(2, (height >>> 1) << 1);
    const qp = qualityToDcvcQp(quality), qpT = new ort.Tensor("int64", BigInt64Array.of(BigInt(qp)), [1]), gopFrames = 1 + Math.max(12, Math.min(28, Math.round((fps * 5.3 - 1) / 8))) * 8;
    const ph = ((eh + 63) >> 6) << 6, pw = ((ew + 63) >> 6) << 6, yh = ph >>> 4, yw = pw >>> 4, zh = ph >>> 6, zw = pw >>> 6, nY = 256 * yh * yw, omvt = await this.loadOmvt(onStatus);
    const [sEnc, sInit, sStep, sDec, ...v5P] = await Promise.all(["video_dcvc_uf_encoder", "video_dcvc_uf_mem_init", "video_dcvc_uf_mem_step", "video_dcvc_uf_decoder", ...V5_PRIOR_NAMES].map((n) => this.loadSession(n, onStatus, "fp32", true)));
    const gops = [], frames = [], nGops = Math.ceil(nTotal / gopFrames); let decodeMs = 0;
    for (let gi = 0; gi < nGops; gi++) {
      const gStart = gi * gopFrames, gEnd = Math.min(nTotal, gStart + gopFrames), nChunks = Math.ceil(Math.max(0, gEnd - gStart - 1) / 8);
      const kfEnc = await this.encodeRgbaToOmni(cropRgbaEven(framesRgba[gStart], width, height, ew, eh), ew, eh, { quality, origBytes: ew * eh * 3, origFmt: "rgb", forceFp32: true, forceWasm: true, returnRgb01: true }, (m, p) => onStatus(`GOP ${gi + 1}/${nGops} · ${m}`, p));
      decodeMs += kfEnc.decodeMs || 0; frames.push(kfEnc.decodedRgba); onFrame({ index: frames.length - 1, total: nTotal, rgba: kfEnc.decodedRgba, width: ew, height: eh }); await yieldUI();
      if (!nChunks) { gops.push({ i_frame: kfEnc.omniBytes, chunks: [], valids: [], resets: [] }); continue; }
      const rf = rgbChw01ToYcbcrUnshuffle8(kfEnc.rgb01, kfEnc.rgb01PadW, ew, eh, kfEnc.rgb01PlaneStride), chunks = [], valids = [], resets = [];
      let mem = (await sInit.run({ ref_feature: new ort.Tensor("float32", rf.data, rf.dims) })).memory;
      for (let ci = 0; ci < nChunks; ci++) {
        const fStart = gStart + 1 + ci * 8, fEnd = Math.min(gEnd, fStart + 8), valid = fEnd - fStart, resetMem = ((ci + 1) % 10 === 0) && ((ci + 1) < nChunks);
        valids.push(valid); resets.push(resetMem); onStatus(`Encoding frames ${frames.length + 1}–${Math.min(nTotal, frames.length + valid)}/${nTotal}…`, Math.round((frames.length / nTotal) * 90));
        const yc = rgbFramesToYcbcrUnshuffle(Array.from({ length: 8 }, (_, fi) => cropRgbaEven(framesRgba[fi < valid ? fStart + fi : fEnd - 1], width, height, ew, eh)), ew, eh);
        const encOut = await sEnc.run({ ycbcr: new ort.Tensor("float32", yc.data, yc.dims), memory: mem, qp: qpT }), yData = encOut.y.data, zRaw = encOut.z_hat.data, zHatInt = new Float32Array(zRaw.length), maxZ = omvt.maxZSym;
        for (let i = 0; i < zRaw.length; i++) { const zi = roundHalfToEven(zRaw[i]); zHatInt[i] = zi < -maxZ ? -maxZ : zi > maxZ ? maxZ : zi; }
        let ySc = null; const ySteps = new Array(4), sSteps = new Array(4);
        const { y_hat, ctx } = await this._runVideoV5Prior(v5P, zHatInt, mem, qpT, yh, yw, zh, zw, (si, mk, sc, mn, qDec) => {
          if (!ySc) { ySc = new Float32Array(nY); for (let i = 0; i < nY; i++) ySc[i] = Math.fround(yData[i] * Math.fround(1.0 / qDec[i])); }
          const rkA = new Int32Array(mk.length), skA = new Float32Array(mk.length);
          for (let i = 0; i < mk.length; i++) { const idx = mk[i], r = roundHalfToEven(ySc[idx] - mn[idx]); rkA[i] = r < -127 ? -127 : r > 127 ? 127 : r; skA[i] = sc[idx]; }
          ySteps[si] = rkA; sSteps[si] = skA; return rkA;
        });
        const zB = encodeVideoZHat(zHatInt, qp, zh, zw, omvt), yB = encodeVideoV5Y(ySteps, sSteps), blob = new Uint8Array(13 + zB.length + yB.length), bdv = new DataView(blob.buffer);
        bdv.setUint16(0, eh, false); bdv.setUint16(2, ew, false); blob[4] = (qp & 0x7f) | 0x80; bdv.setUint32(5, zB.length >>> 0, false); bdv.setUint32(9, yB.length >>> 0, false);
        blob.set(zB, 13); blob.set(yB, 13 + zB.length); chunks.push(blob);
        const td0 = performance.now(), { frames_rgb, next_feature, reset_feature } = await sDec.run({ y_hat, ctx, qp: qpT });
        mem = resetMem ? (await sInit.run({ ref_feature: reset_feature })).memory : (await sStep.run({ memory: mem, ref_feature: next_feature })).next_memory;
        for (let fi = 0, nF = Math.min(valid, frames_rgb.dims[1]), fW = frames_rgb.dims[4], fPl = frames_rgb.dims[3] * fW; fi < nF; fi++) { const rgba = rgbChwToRgba(frames_rgb.data.subarray(fi * 3 * fPl, (fi + 1) * 3 * fPl), fW, ew, eh, fPl); frames.push(rgba); onFrame({ index: frames.length - 1, total: nTotal, rgba, width: ew, height: eh }); }
        decodeMs += performance.now() - td0; await yieldUI();
      }
      gops.push({ i_frame: kfEnc.omniBytes, chunks, valids, resets });
    }
    let audioOmniBytes = null, audio = null;
    if (audioLeft?.length) { const aRes = await this.encodeAudioToOmni(audioLeft, audioRight, audioSampleRate, { quality, origBytes: audioLeft.length * (audioRight?.length ? 4 : 2), origFmt: "wav" }, (m, p) => onStatus(`Soundtrack · ${m}`, 90 + Math.round(((p || 0) / 100) * 8))); audioOmniBytes = aRes.omniBytes; audio = aRes.audio; }
    return { omniBytes: packOmniVideoV5Container({ gops, width, height, ew, eh, fps, qp, numFrames: nTotal, gopFrames, quality, origBytes, origFmt, audioOmniBytes }), video: { width: ew, height: eh, fps, frames, audio, decodeMs }, encodeMs: performance.now() - t0, qp, provider: this.provider };
  }

  async decodeOav7(oav7, onStatus = () => {}) {
    const ort = globalThis.ort, t0 = performance.now(), body = oav7.body, dv = new DataView(body.buffer, body.byteOffset, body.byteLength);
    const tTotal = dv.getUint32(0, true), dLen = dv.getUint32(4, true), third = dv.getUint32(8, true);
    const depths = await inflateZlib(body.subarray(12, 12 + dLen)), nqM = depths.subarray(0, tTotal), nqS = depths.subarray(tTotal, 2 * tTotal);
    const codes18 = new Int32Array(18 * tTotal).fill(1024);
    if (oav7.usesPrior) {
      const priorS = await this.loadSession("audio_v7_prior", onStatus, "fp32", true), tailOff = 12 + dLen + third;
      let phases = null;
      if (body.length >= tailOff + 8 && body[tailOff] === 80 && body[tailOff + 1] === 71 && body[tailOff + 2] === 48 && body[tailOff + 3] === 49)
        phases = await inflateZlib(body.subarray(tailOff + 8, tailOff + 8 + dv.getUint32(tailOff + 4, true)));
      const nCh = Math.max(1, Math.ceil(tTotal / 256)), cBuf = new BigInt64Array(nCh * 18 * 256).fill(1024n);
      const dec = new ConstrictionAnsDecoder(body.subarray(12 + dLen, tailOff)), cdfBuf = new Uint32Array(1025);
      let phOff = 0;
      for (let pIdx = 0; pIdx < PASS_SCHED.length; pIdx++) {
        onStatus(`Decoding audio entropy pass ${pIdx + 1}/8…`, Math.round(((pIdx + 0.5) / 10) * 100));
        const [books, parity] = PASS_SCHED[pIdx], step = parity === "all" ? 1 : 2, t0Off = parity === "odd" ? 1 : 0;
        const pT = new ort.Tensor("int64", BigInt64Array.from([BigInt(pIdx)]), [1]), bT = new ort.Tensor("int64", BigInt64Array.from(books.map(BigInt)), [books.length]);
        const lgChunks = [];
        for (let ch = 0; ch < nCh; ch += 8) {
          const bs = Math.min(8, nCh - ch), sub = cBuf.subarray(ch * 18 * 256, (ch + bs) * 18 * 256);
          lgChunks.push({ ch, bs, data: (await priorS.run({ ctx_codes: new ort.Tensor("int64", sub, [bs, 18, 256]), pass_idx: pT, book_indices: bT })).logits.data });
        }
        for (let bi = 0; bi < books.length; bi++) {
          const b = books[bi], nqArr = b >= 9 ? nqS : nqM, qNeed = b >= 9 ? b - 9 : b, activePos = [];
          for (let ci = 0; ci < nCh; ci++) for (let tf = t0Off; tf < 256; tf += step) { const gT = ci * 256 + tf; if (gT < tTotal && nqArr[gT] > qNeed) activePos.push([ci, tf]); }
          if (!activePos.length) continue;
          let r = 0;
          for (const [ci, tf] of activePos) {
            const blk = lgChunks.find((x) => ci >= x.ch && ci < x.ch + x.bs), lOff = (((ci - blk.ch) * books.length + bi) * 256 + tf) * 1024;
            const cdf = phases ? audioLogitsToPgCdf(blk.data, lOff, 1024, phases[phOff + (r >>> 2)], cdfBuf) : audioLogitsToV1Cdf(blk.data, lOff, 1024, cdfBuf);
            cBuf[(ci * 18 + b) * 256 + tf] = BigInt(dec.decodeSymbol(cdf)); r++;
          }
          if (phases) phOff += (activePos.length + 3) >>> 2;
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
    const dacS = await this.loadSession("audio_v7_dac_decoder", onStatus);
    const decMono = async (chOff, nqArr, label) => {
      if (!nqArr.some((v) => v > 0)) return new Float32Array(oav7.nSamples44k);
      onStatus(`Synthesizing 44.1 kHz ${label}…`, label === "Mid" ? 84 : 92);
      const chunkF = 80, ctxF = 16, full = new Float32Array(tTotal * 512);
      for (let f0 = 0; f0 < tTotal; f0 += chunkF) {
        const f1 = Math.min(tTotal, f0 + chunkF), c0 = Math.max(0, f0 - ctxF), c1 = Math.min(tTotal, f1 + ctxF), tw = c1 - c0;
        if (!nqArr.subarray(c0, c1).some((v) => v > 0)) continue;
        const cIn = new BigInt64Array(9 * tw), mIn = new Float32Array(9 * tw);
        for (let q = 0; q < 9; q++) for (let i = 0; i < tw; i++) {
          const v = codes18[(chOff + q) * tTotal + c0 + i];
          cIn[q * tw + i] = BigInt(v < 0 ? 0 : v > 1023 ? 1023 : v); mIn[q * tw + i] = nqArr[c0 + i] > q ? 1.0 : 0.0;
        }
        const wav = (await dacS.run({ codes: new ort.Tensor("int64", cIn, [1, 9, tw]), nq_mask: new ort.Tensor("float32", mIn, [1, 9, tw]) })).wav.data;
        const allPos = !nqArr.subarray(c0, c1).some((v) => v === 0), st = (f0 - c0) * 512, ed = (f1 - c0) * 512;
        for (let j = st; j < ed; j++) {
          let g = 1.0;
          if (!allPos) {
            const x = (j + 0.5) * (tw / wav.length) - 0.5, i0 = Math.max(0, Math.min(tw - 1, Math.floor(x))), i1 = Math.min(tw - 1, i0 + 1), fr = Math.max(0, Math.min(1, x - i0));
            g = (nqArr[c0 + i0] > 0 ? 1 : 0) * (1 - fr) + (nqArr[c0 + i1] > 0 ? 1 : 0) * fr;
          }
          full[f0 * 512 + (j - st)] = wav[j] * g;
        }
      }
      return full.subarray(2048, 2048 + oav7.nSamples44k);
    };
    const rM = await decMono(0, nqM, "Mid"), rS = await decMono(9, nqS, "Side");
    onStatus("Resampling 44.1 kHz -> 48 kHz stereo…", 97);
    const l44 = new Float32Array(oav7.nSamples44k), r44 = new Float32Array(oav7.nSamples44k);
    for (let i = 0; i < oav7.nSamples44k; i++) { l44[i] = rM[i] + rS[i]; r44[i] = rM[i] - rS[i]; }
    const left = resample44100To48000(l44, oav7.nSamples48k), right = resample44100To48000(r44, oav7.nSamples48k);
    const peaks = new Float32Array(256), bin = Math.max(1, Math.floor(left.length / 256));
    for (let i = 0; i < left.length; i++) {
      left[i] = Math.max(-1, Math.min(1, left[i])); right[i] = Math.max(-1, Math.min(1, right[i]));
      const b = Math.min(255, (i / bin) | 0), a = Math.max(Math.abs(left[i]), Math.abs(right[i])); if (a > peaks[b]) peaks[b] = a;
    }
    return { left, right, sampleRate: 48000, durationSec: oav7.nSamples48k / 48000, wavBlob: encodeStereoWav16(left, right, 48000), peaks, decodeMs: performance.now() - t0 };
  }

  async decodeVideo(parsed, onStatus = () => {}, onFrame = () => {}, { useRefiner = false } = {}) {
    const ort = globalThis.ort, t0 = performance.now(), vd = parsed.videoData, omvt = await this.loadOmvt(onStatus);
    let hasV5 = false, hasV4 = false;
    for (const g of vd.gops) for (const bl of (g.chunks || [])) {
      if (!bl || bl.byteLength < 13) { hasV4 = true; continue; }
      const dv = new DataView(bl.buffer, bl.byteOffset, bl.byteLength), zL = dv.getUint32(5, false), yL = dv.getUint32(9, false);
      if (isVideoV5Y(bl.subarray(13 + zL, 13 + zL + yL))) hasV5 = true; else hasV4 = true;
    }
    const vPrec = hasV5 ? "fp32" : null, vWasm = hasV5;
    const [sInit, sStep, sDec, sRef] = await Promise.all([
      this.loadSession("video_dcvc_uf_mem_init", onStatus, vPrec, vWasm),
      this.loadSession("video_dcvc_uf_mem_step", onStatus, vPrec, vWasm),
      this.loadSession("video_dcvc_uf_decoder", onStatus, vPrec, vWasm),
      useRefiner ? this.loadSession("video_v5_static_refiner", onStatus) : Promise.resolve(null),
    ]);
    const sPrior = (hasV4 || !hasV5) ? await this.loadSession("video_dcvc_uf_prior", onStatus, "fp32", true) : null;
    const v5P = hasV5 ? await Promise.all(V5_PRIOR_NAMES.map((n) => this.loadSession(n, onStatus, "fp32", true))) : null;
    const frames = [], totalEst = vd.numFrames || vd.gops.reduce((s, g) => s + 1 + (g.valids || []).reduce((a, b) => a + b, 0), 0);
    const qpNormT = new ort.Tensor("float32", Float32Array.of((vd.qp ?? 32) / 63.0), [1]);
    for (let gi = 0; gi < vd.gops.length; gi++) {
      const gop = vd.gops[gi];
      onStatus(`Decoding GOP ${gi + 1}/${vd.gops.length} keyframe…`, Math.round((frames.length / Math.max(1, totalEst)) * 100));
      const kfImg = await this.decodeOi5pToRgba(parseOmniFile(gop.i_frame).imageOi5p, onStatus, { forceFp32: hasV5, forceWasm: hasV5, returnRgb01: hasV5 });
      const W = kfImg.width, H = kfImg.height, hw = W * H;
      frames.push(kfImg.rgba); onFrame({ index: frames.length - 1, total: totalEst, rgba: kfImg.rgba, width: W, height: H }); await yieldUI();
      if (!(gop.chunks || []).length) continue;
      let prevDec = null, prevEnh = null;
      if (sRef) {
        prevDec = new Float32Array(3 * hw);
        for (let i = 0; i < hw; i++) { prevDec[i] = kfImg.rgba[i * 4] / 255; prevDec[hw + i] = kfImg.rgba[i * 4 + 1] / 255; prevDec[2 * hw + i] = kfImg.rgba[i * 4 + 2] / 255; }
        prevEnh = prevDec;
      }
      const rf = (hasV5 && kfImg.rgb01) ? rgbChw01ToYcbcrUnshuffle8(kfImg.rgb01, kfImg.rgb01PadW, W, H, kfImg.rgb01PlaneStride) : rgbToYcbcrUnshuffle8(kfImg.rgba, W, H);
      let mem = (await sInit.run({ ref_feature: new ort.Tensor("float32", rf.data, rf.dims) })).memory;
      for (let ci = 0; ci < gop.chunks.length; ci++) {
        const blob = gop.chunks[ci], dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
        const oh = dv.getUint16(0, false), ow = dv.getUint16(2, false), qp = blob[4] & 0x7f, zLen = dv.getUint32(5, false), yLen = dv.getUint32(9, false);
        const ph = ((oh + 63) >> 6) << 6, pw = ((ow + 63) >> 6) << 6, yh = ph >>> 4, yw = pw >>> 4, zh = ph >>> 6, zw = pw >>> 6;
        const zHat = decodeVideoZHat(blob.subarray(13, 13 + zLen), qp, zh, zw, omvt), yBytes = blob.subarray(13 + zLen, 13 + zLen + yLen);
        const qpT = new ort.Tensor("int64", BigInt64Array.from([BigInt(qp)]), [1]);
        onStatus(`Decoding frames ${frames.length + 1}–${Math.min(totalEst, frames.length + (gop.valids[ci] || 8))}/${totalEst}…`, Math.round((frames.length / Math.max(1, totalEst)) * 100));
        let y_hat, ctx;
        if (isVideoV5Y(yBytes)) {
          const v5Dec = new VideoV5YDecoder(yBytes);
          ({ y_hat, ctx } = await this._runVideoV5Prior(v5P, zHat, mem, qpT, yh, yw, zh, zw, (si, mk, sc) => { const sk = new Float32Array(mk.length); for (let i = 0; i < mk.length; i++) sk[i] = sc[mk[i]]; return v5Dec.decodeStep(sk); }));
        } else {
          const rTot = decodeVideoV4Y(yBytes, yh, yw);
          ({ y_hat, ctx } = await sPrior.run({ z_hat: new ort.Tensor("float32", zHat, [1, 128, zh, zw]), r_tot: new ort.Tensor("float32", rTot, [1, 256, yh, yw]), memory: mem, qp: qpT }));
        }
        const { frames_rgb, next_feature, reset_feature } = await sDec.run({ y_hat, ctx, qp: qpT });
        mem = gop.resets[ci] ? (await sInit.run({ ref_feature: reset_feature })).memory : (await sStep.run({ memory: mem, ref_feature: next_feature })).next_memory;
        const fData = frames_rgb.data, nF = Math.min(gop.valids[ci] || 8, frames_rgb.dims[1]), fH = frames_rgb.dims[3], fW = frames_rgb.dims[4], fPl = fH * fW;
        const ph4 = ((oh + 3) >> 2) << 2, pw4 = ((ow + 3) >> 2) << 2, rPl = ph4 * pw4;
        for (let fi = 0; fi < nF; fi++) {
          const cur = new Float32Array(3 * oh * ow), base = fi * 3 * fPl;
          for (let c = 0; c < 3; c++) for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) { const v = fData[base + c * fPl + y * fW + x]; cur[c * oh * ow + y * ow + x] = v < 0 ? 0 : v > 1 ? 1 : v; }
          let outRgb = cur;
          if (sRef) {
            const rOut = (await sRef.run({ x_dec_t: new ort.Tensor("float32", padChwEdge(cur, oh, ow, ph4, pw4), [1, 3, ph4, pw4]), x_dec_prev: new ort.Tensor("float32", padChwEdge(prevDec, oh, ow, ph4, pw4), [1, 3, ph4, pw4]), x_prev_enh: new ort.Tensor("float32", padChwEdge(prevEnh, oh, ow, ph4, pw4), [1, 3, ph4, pw4]), qp_norm: qpNormT })).x_enh_t.data;
            const enh = new Float32Array(3 * oh * ow);
            for (let c = 0; c < 3; c++) for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) { const v = rOut[c * rPl + y * pw4 + x]; enh[c * oh * ow + y * ow + x] = v < 0 ? 0 : v > 1 ? 1 : v; }
            prevDec = cur; prevEnh = enh; outRgb = enh;
          }
          const rgba = rgbChwToRgba(outRgb, ow, ow, oh, oh * ow);
          frames.push(rgba); onFrame({ index: frames.length - 1, total: totalEst, rgba, width: ow, height: oh });
        }
        await yieldUI();
      }
    }
    let audio = null;
    if (vd.audioOmniBytes) { const ap = parseOmniFile(vd.audioOmniBytes); if (ap.audioOav7) audio = await this.decodeOav7(ap.audioOav7, (m, p) => onStatus(`Soundtrack · ${m}`, p)); }
    return { width: vd.ew, height: vd.eh, fps: vd.fps, frames, audio, decodeMs: performance.now() - t0 };
  }

  async decodeOmniBuffer(bytes, onStatus = () => {}, onFrame = () => {}, opts = {}) {
    const parsed = parseOmniFile(bytes);
    if (parsed.imageOi5p) return { kind: "image", parsed, image: await this.decodeOi5pToRgba(parsed.imageOi5p, onStatus) };
    if (parsed.audioOav7) return { kind: "audio", parsed, audio: await this.decodeOav7(parsed.audioOav7, onStatus) };
    if (parsed.videoData) return { kind: "video", parsed, video: await this.decodeVideo(parsed, onStatus, onFrame, opts) };
    return { kind: "unknown", parsed };
  }
}
