/**
 * omni_decoder.js — 100% Client-Side 3-Modality WebGPU / WASM `.omni` Decoder.
 * Decodes Images (`OI5P`), Audio (`OAV7`), and Video (`omni_video_dcvc_uf` + `OAV7`)
 * locally with ZERO server decode calls, lazy-loaded & IndexedDB-cached ONNX weights.
 */
import { parseOmniFile } from "./omni_parser.js";
import { decodePulseYPart, decodePulseZAndScales, encodePulseOi5p, packOmniImageV5Container, parseOmpeSidecar } from "./pulse_rans.js";
import {
  ConstrictionAnsDecoder, VideoV5YDecoder, audioLogitsToPgCdf, audioLogitsToV1Cdf,
  buildDcvcMasks4x, decodeVideoV4Y, decodeVideoZHat, inflateZlib, isVideoV5Y,
  parseOmvtSidecar, resample44100To48000, rgbChw01ToYcbcrUnshuffle8, rgbToYcbcrUnshuffle8,
} from "./constriction_rans.js";

const IDB_NAME = "omnicodec_offline_decoders_v4", IDB_STORE = "artifacts", ROI_GAINS = [0.74, 0.94, 1.16, 1.48];
const PASS_SCHED = [[[0], "even"], [[0], "odd"], [[1, 2], "all"], [[3, 4, 5], "all"], [[6, 7, 8], "all"], [[9, 10], "all"], [[11, 12, 13], "all"], [[14, 15, 16, 17], "all"]];
const yieldUI = () => new Promise((r) => setTimeout(r, 0));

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
  const qc = Math.max(1, Math.min(100, Math.round(q)));
  if (qc <= 6) return 0; if (qc <= 12) return 1;
  const base = qc <= 20 ? 2 : qc <= 38 ? 3 : qc <= 58 ? 4 : qc <= 74 ? 5 : qc <= 88 ? 6 : 7;
  const mp = (w > 0 && h > 0) ? (w * h) / 1e6 : 4.0;
  return Math.min(7, base + (mp < 0.6 ? 2 : mp < 2.5 ? 1 : 0));
}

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
    if (name === "audio_v7_prior" || name.startsWith("video_dcvc_uf_prior")) return "webgpu.onnx";
    const p = override || (this.precision === "auto" ? (this.hasWebGPU && this.hasF16 ? "fp16" : "int8") : this.precision);
    if (p === "fp16") return "fp16.onnx";
    if (p === "int8" && !name.startsWith("image_pulse_")) return "int8_dynamic.onnx";
    return "webgpu.onnx";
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

  async encodeRgbaToOmni(rgba, width, height, { quality = 42, origBytes = 0, origFmt = "" } = {}, onStatus = () => {}) {
    const ort = globalThis.ort, t0 = performance.now(), qp = qualityToPulseQp(quality, width, height), tables = await this.loadOmpe(onStatus);
    const imgP = this.precision === "auto" ? (this.hasWebGPU && this.hasF16 ? "fp16" : "fp32") : this.precision;
    const [sEnc, s1, s2, sDec] = await Promise.all(["image_pulse_encoder", "image_pulse_em_step1", "image_pulse_em_step2", "image_pulse_decoder"].map((n) => this.loadSession(n, onStatus, imgP)));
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
    const decodedRgba = rgbChwToRgba(outRgb.rgb01.data, outRgb.rgb01.dims[3], width, height, outRgb.rgb01.dims[2] * outRgb.rgb01.dims[3]), decodeMs = performance.now() - td0;
    let mse = 0; const nPix = width * height;
    for (let i = 0; i < nPix * 4; i += 4) for (let c = 0; c < 3; c++) { const d = rgba[i + c] - decodedRgba[i + c]; mse += d * d; }
    const psnrDb = mse > 0 ? 10 * Math.log10((255 * 255 * 3 * nPix) / mse) : 99.9;
    return { omniBytes, decodedRgba, width, height, qp, psnrDb, encodeMs, decodeMs, provider: this.provider, layerBreakdown: { HEADER: omniBytes.length - oi5pBytes.length - 4, BASE_SCAFFOLD: oi5pBytes.length } };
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
    const v5P = hasV5 ? await Promise.all(["video_dcvc_uf_prior_v5_common", "video_dcvc_uf_prior_v5_adaptor_1", "video_dcvc_uf_prior_v5_adaptor_2", "video_dcvc_uf_prior_v5_adaptor_3", "video_dcvc_uf_prior_v5_spatial"].map((n) => this.loadSession(n, onStatus, "fp32", true))) : null;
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
          const [sCom, sA1, sA2, sA3, sSp] = v5P, v5Dec = new VideoV5YDecoder(yBytes), masks = buildDcvcMasks4x(yh, yw), nY = 256 * yh * yw;
          const com = await sCom.run({ z_hat: new ort.Tensor("float32", zHat, [1, 128, zh, zw]), memory: mem, qp: qpT });
          const qDec = com.q_dec.data, sc0 = com.scales_0.data, mn0 = com.means_0.data, cpRed = com.cp_red; ctx = com.ctx;
          const ysf = new Float32Array(nY), m0 = masks[0], s0 = new Float32Array(m0.length);
          for (let i = 0; i < m0.length; i++) s0[i] = sc0[m0[i]];
          const r0 = v5Dec.decodeStep(s0); for (let i = 0; i < m0.length; i++) ysf[m0[i]] = r0[i] + mn0[m0[i]];
          for (let si = 1; si <= 3; si++) {
            const h = (await [sA1, sA2, sA3][si - 1].run({ y_so_far: new ort.Tensor("float32", ysf, [1, 256, yh, yw]), cp_red: cpRed })).h;
            const spOut = await sSp.run({ h }), scK = spOut.scales_k.data, mnK = spOut.means_k.data, mk = masks[si], sk = new Float32Array(mk.length);
            for (let i = 0; i < mk.length; i++) sk[i] = scK[mk[i]];
            const rk = v5Dec.decodeStep(sk); for (let i = 0; i < mk.length; i++) ysf[mk[i]] = rk[i] + mnK[mk[i]];
          }
          for (let i = 0; i < nY; i++) ysf[i] *= qDec[i];
          y_hat = new ort.Tensor("float32", ysf, [1, 256, yh, yw]);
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
