/**
 * constriction_rans.js — Bit-Exact Pure-JS Port of Rust `constriction` 0.5.0
 * `DefaultAnsCoder` (u32 words, u64 state, PRECISION=24) Encoder & Decoder +
 * `Categorical(perfect=False)` + OmniVideo-V5.4 `OMVT`/`OVY5` + OmniAudio-V7 `PG01`.
 */
import { decompressZstd } from "../adapters/webgpu_player/zstd_msgpack.js";
import { crc32 } from "./omni_parser.js";

export const RANS_PRECISION = 24, RANS_TOTAL = 1 << 24, HT_CH_Y = 256, HT_CH_Z = 128;
export const PGV5_NUM_BINS = 64, PGV5_SCALE_MIN = 0.11, PGV5_SCALE_MAX = 16.0, PGV5_PHASE_STEP = 7.0 / 2048.0, PGV5_GROUP_SIZE = 512, PGV5_MARGIN = 0.002;
export const AUDIO_PASS_SCHED = [[[0], "even"], [[0], "odd"], [[1, 2], "all"], [[3, 4, 5], "all"], [[6, 7, 8], "all"], [[9, 10], "all"], [[11, 12, 13], "all"], [[14, 15, 16, 17], "all"]];
const RANS_MASK = BigInt(RANS_TOTAL - 1), STATE_LOWER = 1n << 32n, _pmfBuf = new Float64Array(1024);
const _PGV5_LOG_MIN = Math.log(PGV5_SCALE_MIN), _PGV5_LOG_SPAN = Math.log(PGV5_SCALE_MAX) - _PGV5_LOG_MIN, _PGV5_N_SYM = 255, _PGV5_FREE_W = RANS_TOTAL - _PGV5_N_SYM;
const _PGV5_PHASE_LUT = Float64Array.from({ length: 256 }, (_, k) => (k === 0 ? 0 : (k & 1) ? ((k + 1) >> 1) : -(k >> 1)) * PGV5_PHASE_STEP);
const _pgv5CdfCache = new Map(), _dcvcMaskCache = new Map(), _polyphaseCache = new Map();
const _AUDIO_PRESET_SPECS = { ultra_squeeze: [1, 4, 2, -36], extreme_compression: [2, 6, 3, -40], max_compression: [2, 8, 4, -44], balanced: [2, 9, 6, -48], highest_quality: [4, 9, 9, -54] };
let _fft512Tables = null;
export const roundHalfToEven = (v) => { const f = Math.floor(v), d = v - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f & 1) ? f + 1 : f; };

export function buildCategoricalCdfFastF64(probs, outCdf = null) {
  const n = probs.length, freeW = RANS_TOTAL - n, cdf = outCdf && outCdf.length === n + 1 ? outCdf : new Uint32Array(n + 1);
  let norm = 0.0, cum = 0.0; for (let i = 0; i < n; i++) norm += probs[i];
  for (let i = 0, sc = freeW / norm; i < n; i++) { const l = Math.trunc(cum * sc) + i, mx = RANS_TOTAL - (n - i); cdf[i] = (l < i ? i : l > mx ? mx : l) >>> 0; cum += probs[i]; }
  cdf[n] = RANS_TOTAL; return cdf;
}
export function buildCategoricalCdfFastF32(probs, outCdf = null) {
  const n = probs.length, freeW = RANS_TOTAL - n, fr = Math.fround, cdf = outCdf && outCdf.length === n + 1 ? outCdf : new Uint32Array(n + 1);
  let norm = 0.0, cum = 0.0; for (let i = 0; i < n; i++) norm = fr(norm + fr(probs[i]));
  for (let i = 0, sc = fr(fr(freeW) / norm); i < n; i++) { const l = Math.trunc(fr(cum * sc)) + i, mx = RANS_TOTAL - (n - i); cdf[i] = (l < i ? i : l > mx ? mx : l) >>> 0; cum = fr(cum + fr(probs[i])); }
  cdf[n] = RANS_TOTAL; return cdf;
}

export class ConstrictionAnsDecoder {
  constructor(input) {
    let words;
    if (input instanceof Uint32Array) words = input;
    else {
      const b = input instanceof Uint8Array ? input : new Uint8Array(input);
      if ((b.byteLength & 3) !== 0) throw new Error(`AnsCoder length ${b.byteLength} not mult of 4`);
      const count = b.byteLength >>> 2, dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
      words = new Uint32Array(count);
      for (let i = 0; i < count; i++) words[i] = dv.getUint32(i * 4, true);
    }
    this.words = words; this.ptr = words.length; this.state = 0n;
    if (this.ptr > 0) {
      const first = this.words[--this.ptr];
      if (first === 0) throw new Error("Invalid constriction AnsCoder stream: trailing zero word");
      this.state = BigInt(first);
      while (this.ptr > 0) { this.state = (this.state << 32n) | BigInt(this.words[--this.ptr]); if (this.state >= STATE_LOWER) break; }
    }
  }
  decodeSymbol(cdf) {
    const q = Number(this.state & RANS_MASK);
    let lo = 0, hi = cdf.length - 1;
    while (lo + 1 < hi) { const mid = (lo + hi) >>> 1; if (cdf[mid] <= q) lo = mid; else hi = mid; }
    const left = cdf[lo];
    this.state = (this.state >> 24n) * BigInt(cdf[lo + 1] - left) + BigInt(q - left);
    if (this.state < STATE_LOWER && this.ptr > 0) this.state = (this.state << 32n) | BigInt(this.words[--this.ptr]);
    return lo;
  }
  decodeIID(cdf, count) { const out = new Int32Array(count); for (let i = 0; i < count; i++) out[i] = this.decodeSymbol(cdf); return out; }
}

export class ConstrictionAnsEncoder {
  constructor(cap = 4096) { this.words = new Uint32Array(Math.max(16, cap)); this.len = 0; this.state = 0n; }
  _push(w) { if (this.len >= this.words.length) { const n = new Uint32Array(this.words.length * 2); n.set(this.words); this.words = n; } this.words[this.len++] = w >>> 0; }
  encodeSymbol(sym, cdf) { const left = cdf[sym], prob = cdf[sym + 1] - left, pB = BigInt(prob); if (prob <= 0) throw new Error(`Invalid symbol ${sym}`); let st = this.state; if ((st >> 40n) >= pB) { this._push(Number(st & 0xffffffffn)); st >>= 32n; } this.state = ((st / pB) << 24n) | (BigInt(left) + (st % pB)); }
  encodeReverse(syms, cdfsOrSingleCdf) { const a = Array.isArray(cdfsOrSingleCdf); for (let i = syms.length - 1; i >= 0; i--) this.encodeSymbol(syms[i], a ? cdfsOrSingleCdf[i] : cdfsOrSingleCdf); }
  getCompressedWords() { const ex = this.state === 0n ? 0 : this.state >= STATE_LOWER ? 2 : 1, o = new Uint32Array(this.len + ex); if (this.len) o.set(this.words.subarray(0, this.len), 0); if (ex === 1) o[this.len] = Number(this.state) >>> 0; else if (ex === 2) { o[this.len] = Number(this.state & 0xffffffffn) >>> 0; o[this.len + 1] = Number(this.state >> 32n) >>> 0; } return o; }
  getCompressedBytes() { const w = this.getCompressedWords(), o = new Uint8Array(w.length * 4), dv = new DataView(o.buffer); for (let i = 0; i < w.length; i++) dv.setUint32(i * 4, w[i], true); return o; }
}

export function parseOmvtSidecar(zstdBytes) {
  const raw = decompressZstd(zstdBytes instanceof Uint8Array ? zstdBytes : new Uint8Array(zstdBytes));
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const magic = String.fromCharCode(raw[0], raw[1], raw[2], raw[3]), ver = dv.getUint16(4, true);
  if (magic !== "OMVT" || ver !== 1) throw new Error(`Unsupported OMVT sidecar (${magic} v${ver})`);
  const qpNum = dv.getUint16(6, true), zCh = dv.getUint16(8, true), maxZSym = dv.getUint16(10, true);
  const nBins = 2 * maxZSym + 1, total = qpNum * zCh * nBins, pmfs = new Float32Array(total), cache = new Map();
  for (let i = 0; i < total; i++) pmfs[i] = dv.getFloat32(12 + i * 4, true);
  const getCdfsForQp = (qp) => {
    if (cache.has(qp)) return cache.get(qp);
    const list = new Array(zCh), qb = qp * zCh * nBins;
    for (let c = 0; c < zCh; c++) list[c] = buildCategoricalCdfFastF32(pmfs.subarray(qb + c * nBins, qb + (c + 1) * nBins));
    cache.set(qp, list); return list;
  };
  return { qpNum, zCh, maxZSym, nBins, pmfs, getCdfsForQp };
}

export function decodeVideoZHat(zBytes, qp, zh, zw, omvt) {
  const dec = new ConstrictionAnsDecoder(zBytes), cdfs = omvt.getCdfsForQp(qp), hw = zh * zw, zHat = new Float32Array(omvt.zCh * hw);
  for (let c = 0; c < omvt.zCh; c++) { const cdf = cdfs[c], base = c * hw; for (let i = 0; i < hw; i++) zHat[base + i] = dec.decodeSymbol(cdf) - omvt.maxZSym; }
  return zHat;
}

export function encodeVideoZHat(zHatFloat32, qp, zh, zw, omvt) {
  const enc = new ConstrictionAnsEncoder(), cdfs = omvt.getCdfsForQp(qp), hw = zh * zw, maxZ = omvt.maxZSym;
  for (let c = omvt.zCh - 1; c >= 0; c--) for (let i = hw - 1, cdf = cdfs[c], base = c * hw; i >= 0; i--) { const z = roundHalfToEven(zHatFloat32[base + i]); enc.encodeSymbol((z < -maxZ ? -maxZ : z > maxZ ? maxZ : z) + maxZ, cdf); }
  return enc.getCompressedBytes();
}

export function decodeVideoV4Y(yBytes, yh, yw) {
  const hw = yh * yw, rFull = new Float32Array(HT_CH_Y * hw);
  if (!yBytes || !yBytes.length || yBytes[0] === 0) return rFull;
  if (yBytes[0] !== 3) throw new Error(`Unsupported OmniVideo y-stream tag=${yBytes[0]} (expected v4 tag=3)`);
  const dv = new DataView(yBytes.buffer, yBytes.byteOffset, yBytes.byteLength);
  const posMode = yBytes[1], kMag = yBytes[2], p1Q = dv.getUint16(3, false);
  const hdrLen = dv.getUint32(5, false), posLen = dv.getUint32(9, false), signLen = dv.getUint32(13, false);
  let off = 17, tblLen = kMag <= 1 ? 0 : kMag * 2;
  const magTbl = yBytes.subarray(off, off + tblLen); off += tblLen;
  const hdrRaw = decompressZstd(yBytes.subarray(off, off + hdrLen)); off += hdrLen;
  const posRans = yBytes.subarray(off, off + posLen); off += posLen;
  const signsRaw = yBytes.subarray(off, off + signLen), magRans = yBytes.subarray(off + signLen);
  const active = [];
  for (let c = 0; c < HT_CH_Y; c++) if ((hdrRaw[c >>> 3] >>> (7 - (c & 7))) & 1) active.push(c);
  if (!active.length) return rFull;
  const ph = ((yh + 3) >> 2) << 2, pw = ((yw + 3) >> 2) << 2, bh = ph >>> 2, bw = pw >>> 2, nBlk = active.length * bh * bw, actBlocks = [];
  for (let i = 0; i < nBlk; i++) if ((hdrRaw[32 + (i >>> 3)] >>> (7 - (i & 7))) & 1) actBlocks.push(i);
  const nAct = actBlocks.length; if (!nAct) return rFull;
  const nPos = nAct * 16, posNz = new Uint8Array(nPos);
  let nNz = 0;
  if (posMode === 1) {
    const cdf2 = buildCategoricalCdfFastF64(new Float64Array([(65535 - p1Q) / 65535.0, p1Q / 65535.0]));
    const dp = new ConstrictionAnsDecoder(posRans);
    for (let i = 0; i < nPos; i++) { const bit = dp.decodeSymbol(cdf2); posNz[i] = bit; if (bit) nNz++; }
  } else {
    const pOff = 32 + ((nBlk + 7) >>> 3);
    for (let i = 0; i < nPos; i++) { const bit = (hdrRaw[pOff + (i >>> 3)] >>> (7 - (i & 7))) & 1; posNz[i] = bit; if (bit) nNz++; }
  }
  if (!nNz) return rFull;
  let mags;
  if (kMag <= 1) mags = new Int32Array(nNz);
  else {
    const mDv = new DataView(magTbl.buffer, magTbl.byteOffset, magTbl.byteLength), qp = new Float64Array(kMag);
    let qSum = 0.0; for (let i = 0; i < kMag; i++) { qp[i] = mDv.getUint16(i * 2, true); qSum += qp[i]; }
    for (let i = 0; i < kMag; i++) qp[i] /= qSum;
    mags = new ConstrictionAnsDecoder(magRans).decodeIID(buildCategoricalCdfFastF64(qp), nNz);
  }
  let nzIdx = 0; const bhBw = bh * bw;
  for (let a = 0; a < nAct; a++) {
    const blkIdx = actBlocks[a], ci = (blkIdx / bhBw) | 0, rem = blkIdx - ci * bhBw, by = (rem / bw) | 0, bx = rem - by * bw;
    const chOff = active[ci] * hw, y0 = by << 2, x0 = bx << 2, pBase = a << 4;
    for (let dy = 0; dy < 4; dy++) {
      const yy = y0 + dy, rowOff = chOff + yy * yw;
      for (let dx = 0; dx < 4; dx++) if (posNz[pBase + (dy << 2) + dx]) {
        const isNeg = (signsRaw[nzIdx >>> 3] >>> (7 - (nzIdx & 7))) & 1, mag = mags[nzIdx++] + 1, xx = x0 + dx;
        if (yy < yh && xx < yw) rFull[rowOff + xx] = isNeg ? -mag : mag;
      }
    }
  }
  return rFull;
}

export function getPgv5GaussianCdfs(numBins = PGV5_NUM_BINS) {
  if (_pgv5CdfCache.has(numBins)) return _pgv5CdfCache.get(numBins);
  const cdfs = new Array(numBins), denom = Math.max(1, numBins - 1), raw = new Float64Array(_PGV5_N_SYM), wi = new Float64Array(_PGV5_N_SYM);
  for (let b = 0; b < numBins; b++) {
    const sig = Math.exp(_PGV5_LOG_MIN + (b * _PGV5_LOG_SPAN) / denom), inv2s2 = 0.5 / (sig * sig);
    let sm = 0.0;
    for (let s = -127; s <= 127; s++) {
      const a = Math.abs(s); let acc = 0.0;
      for (let j = 0; j < 32; j++) { const x = a + ((j + 0.5) / 32.0 - 0.5), t = x * x * inv2s2; if (t < 700.0) acc += Math.exp(-t); }
      raw[s + 127] = acc; sm += acc;
    }
    let wsum = 0;
    for (let i = 0; i < _PGV5_N_SYM; i++) { const v = Math.floor((raw[i] / sm) * _PGV5_FREE_W + 0.5); wi[i] = v; wsum += v; }
    wi[127] += _PGV5_FREE_W - wsum;
    cdfs[b] = buildCategoricalCdfFastF64(wi);
  }
  _pgv5CdfCache.set(numBins, cdfs); return cdfs;
}

export const isVideoV5Y = (b) => Boolean(b && b.length >= 4 && b[0] === 79 && b[1] === 86 && b[2] === 89 && b[3] === 53);

export class VideoV5YDecoder {
  constructor(yBytes) {
    const b = yBytes instanceof Uint8Array ? yBytes : new Uint8Array(yBytes);
    if (b.length < 26 || !isVideoV5Y(b)) throw new Error("Expected OVY5 v5 video y-stream");
    const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
    this.numBins = b[4]; this.nSteps = b[5] & 0x0f; this.allZero = (b[5] & 0x10) !== 0;
    this.groupSize = dv.getUint16(6, false); this.margin = dv.getUint16(8, false) / 1e6;
    this.nElems = dv.getUint32(10, false); this.stepLen = (this.nElems / Math.max(1, this.nSteps)) | 0; this.pos = 0;
    const phLen = dv.getUint32(14, false), ovCount = dv.getUint32(18, false), ovLen = dv.getUint32(22, false);
    if (this.allZero || !this.nElems) { this.phases = new Uint8Array(0); this.ovIdx = new Uint32Array(0); this.ovBins = new Uint8Array(0); this.coder = null; this.cdfs = null; return; }
    let off = 26;
    this.phases = decompressZstd(b.subarray(off, off + phLen)); off += phLen;
    if (ovCount > 0) {
      const ovRaw = decompressZstd(b.subarray(off, off + ovLen)), odv = new DataView(ovRaw.buffer, ovRaw.byteOffset, ovRaw.byteLength);
      this.ovIdx = new Uint32Array(ovCount); let acc = 0;
      for (let i = 0; i < ovCount; i++) { acc += odv.getUint32(i * 4, true); this.ovIdx[i] = acc; }
      this.ovBins = ovRaw.subarray(ovCount * 4, ovCount * 5);
    } else { this.ovIdx = new Uint32Array(0); this.ovBins = new Uint8Array(0); }
    this.coder = new ConstrictionAnsDecoder(b.subarray(off + ovLen));
    this.cdfs = getPgv5GaussianCdfs(this.numBins);
    this._bins = null; this._decoded = null; this._counts = new Int32Array(this.numBins); this._offsets = new Int32Array(this.numBins);
  }
  decodeStep(scalesStep) {
    const n = scalesStep.length;
    if (this.pos + n > this.nElems) throw new Error(`OVY5 overflow: ${this.pos}+${n} > ${this.nElems}`);
    const out = new Float32Array(n);
    if (this.allZero || !n || !this.coder) { this.pos += n; return out; }
    const L = this.numBins, lM1 = L - 1, gs = this.groupSize, p0 = this.pos, invSpan = lM1 / _PGV5_LOG_SPAN;
    if (!this._bins || this._bins.length < n) { this._bins = new Uint8Array(n); this._decoded = new Int32Array(n); }
    const bins = this._bins, counts = this._counts, offsets = this._offsets, decoded = this._decoded, phases = this.phases;
    for (let i = 0; i < n;) {
      const gp = p0 + i, g = (gp / gs) | 0, i1 = Math.min(n, i + gs - (gp - g * gs)), phiH = _PGV5_PHASE_LUT[phases[g]] + 0.5;
      for (; i < i1; i++) { let s = scalesStep[i]; s = s < PGV5_SCALE_MIN ? PGV5_SCALE_MIN : s > PGV5_SCALE_MAX ? PGV5_SCALE_MAX : s; const q = Math.floor((Math.log(s) - _PGV5_LOG_MIN) * invSpan + phiH); bins[i] = q < 0 ? 0 : q > lM1 ? lM1 : q; }
    }
    if (this.ovIdx.length) {
      let lo = 0, hi = this.ovIdx.length;
      while (lo < hi) { const mid = (lo + hi) >>> 1; if (this.ovIdx[mid] < p0) lo = mid + 1; else hi = mid; }
      for (let j = lo; j < this.ovIdx.length && this.ovIdx[j] < p0 + n; j++) bins[this.ovIdx[j] - p0] = this.ovBins[j];
    }
    this.pos += n; counts.fill(0); for (let j = 0; j < n; j++) counts[bins[j]]++;
    for (let b = 0, tot = 0; b < L; b++) { offsets[b] = tot; tot += counts[b]; }
    for (let b = 0; b < L; b++) { const c = counts[b]; if (!c) continue; const cdf = this.cdfs[b], base = offsets[b]; for (let j = 0; j < c; j++) decoded[base + j] = this.coder.decodeSymbol(cdf) - 127; }
    for (let j = 0; j < n; j++) out[j] = decoded[offsets[bins[j]]++];
    return out;
  }
}

export function decodeVideoV5Y(yBytes, scalesK) {
  const dec = new VideoV5YDecoder(yBytes);
  if (Array.isArray(scalesK)) {
    const parts = scalesK.map((s) => dec.decodeStep(s)), out = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
    let off = 0; for (const p of parts) { out.set(p, off); off += p.length; } return out;
  }
  if (dec.nSteps <= 1) return dec.decodeStep(scalesK);
  const out = new Float32Array(scalesK.length), c = dec.stepLen;
  for (let i = 0; i < dec.nSteps; i++) out.set(dec.decodeStep(scalesK.subarray(i * c, (i + 1) * c)), i * c);
  return out;
}

function _scaleToU(s, lM1) { return ((Math.log(s < PGV5_SCALE_MIN ? PGV5_SCALE_MIN : s > PGV5_SCALE_MAX ? PGV5_SCALE_MAX : s) - _PGV5_LOG_MIN) / _PGV5_LOG_SPAN) * lM1; }

export function pgv5QuantizeEncode(scalesFlat, { numBins = PGV5_NUM_BINS, groupSize = PGV5_GROUP_SIZE, margin = PGV5_MARGIN } = {}) {
  const n = scalesFlat.length; if (!n) return { bins: new Uint8Array(0), phases: new Uint8Array(0), ovIdx: new Uint32Array(0), ovBins: new Uint8Array(0) };
  const lM1 = numBins - 1, gs = Math.max(1, groupSize | 0), ng = Math.ceil(n / gs), invSpan = lM1 / _PGV5_LOG_SPAN, lowSkip = Math.max(0.0, 0.5 - margin);
  const u = new Float64Array(n), bins = new Uint8Array(n), phases = new Uint8Array(ng), actU = new Float64Array(gs), ovIdx = [], ovBins = [];
  for (let i = 0; i < n; i++) { let s = scalesFlat[i]; s = s < PGV5_SCALE_MIN ? PGV5_SCALE_MIN : s > PGV5_SCALE_MAX ? PGV5_SCALE_MAX : s; u[i] = (Math.log(s) - _PGV5_LOG_MIN) * invSpan; }
  for (let g = 0; g < ng; g++) {
    const i0 = g * gs, i1 = Math.min(n, i0 + gs); let nAct = 0, phK = 0;
    for (let i = i0; i < i1; i++) if (u[i] > lowSkip) actU[nAct++] = u[i];
    let ok = nAct === 0;
    if (!ok) for (let k = 0; k < 256; k++) { const phi = _PGV5_PHASE_LUT[k]; let bad = false; for (let j = 0; j < nAct; j++) { const v = actU[j] + phi; if (Math.abs((v - Math.floor(v)) - 0.5) < margin) { bad = true; break; } } if (!bad) { phK = k; ok = true; break; } }
    phases[g] = phK; const phi = _PGV5_PHASE_LUT[phK], phiH = phi + 0.5;
    for (let i = i0; i < i1; i++) { const ui = u[i], q = Math.floor(ui + phiH), b = q < 0 ? 0 : q > lM1 ? lM1 : q; bins[i] = b; if (!ok && Math.abs(((ui + phi) - Math.floor(ui + phi)) - 0.5) < margin) { ovIdx.push(i); ovBins.push(b); } }
  }
  return { bins, phases, ovIdx: Uint32Array.from(ovIdx), ovBins: Uint8Array.from(ovBins) };
}
export function encodeVideoV5Y(yStepsIn, sStepsIn, { numBins = PGV5_NUM_BINS, groupSize = PGV5_GROUP_SIZE, margin = PGV5_MARGIN, nSteps = null } = {}) {
  const isA = Array.isArray(yStepsIn), st = isA ? yStepsIn.length : (nSteps == null ? 1 : (nSteps | 0)), c0 = isA ? 0 : ((yStepsIn.length / Math.max(1, st)) | 0);
  if (isA ? (!Array.isArray(sStepsIn) || sStepsIn.length !== st) : (yStepsIn.length !== sStepsIn.length || (st > 1 && yStepsIn.length % st !== 0))) throw new Error("Invalid OVY5 steps");
  const ySteps = isA ? yStepsIn : (st <= 1 ? [yStepsIn] : Array.from({ length: st }, (_, i) => yStepsIn.subarray(i * c0, (i + 1) * c0)));
  const sSteps = isA ? sStepsIn : (st <= 1 ? [sStepsIn] : Array.from({ length: st }, (_, i) => sStepsIn.subarray(i * c0, (i + 1) * c0)));
  const sl = ySteps[0]?.length || 0, nElems = st * sl, me6 = Math.min(65535, Math.max(0, Math.round(margin * 1e6)));
  if (st < 1 || st > 15 || ySteps.some((a) => a.length !== sl)) throw new Error(`Invalid OVY5 steps=${st}`);
  if (!nElems || ySteps.every((ys) => { for (let i = 0; i < sl; i++) if (ys[i] !== 0) return false; return true; })) { const o = new Uint8Array(26), dv = new DataView(o.buffer); o.set([79, 86, 89, 53, numBins, st | 0x10], 0); dv.setUint16(6, groupSize, false); dv.setUint16(8, me6, false); dv.setUint32(10, nElems >>> 0, false); return o; }
  let sAll = sSteps[0]; if (st > 1) { sAll = new Float64Array(nElems); for (let si = 0; si < st; si++) sAll.set(sSteps[si], si * sl); }
  const { bins, phases, ovIdx, ovBins } = pgv5QuantizeEncode(sAll, { numBins, groupSize, margin }), cdfs = getPgv5GaussianCdfs(numBins), enc = new ConstrictionAnsEncoder(), counts = new Int32Array(numBins), offsets = new Int32Array(numBins), cur = new Int32Array(numBins), sorted = new Int32Array(sl);
  for (let si = st - 1; si >= 0; si--) {
    const bOff = si * sl, ys = ySteps[si]; counts.fill(0); for (let i = 0; i < sl; i++) counts[bins[bOff + i]]++;
    for (let b = 0, tot = 0; b < numBins; b++) { offsets[b] = cur[b] = tot; tot += counts[b]; }
    for (let i = 0; i < sl; i++) { const v = ys[i] | 0; sorted[cur[bins[bOff + i]]++] = (v < -127 ? -127 : v > 127 ? 127 : v) + 127; }
    for (let b = numBins - 1; b >= 0; b--) { const cnt = counts[b]; if (!cnt) continue; const cdf = cdfs[b], s0 = offsets[b]; for (let j = s0 + cnt - 1; j >= s0; j--) enc.encodeSymbol(sorted[j], cdf); }
  }
  const phZ = encodeZstdRawFrame(phases); let ovZ = new Uint8Array(0);
  if (ovIdx.length) { const ovR = new Uint8Array(ovIdx.length * 5), odv = new DataView(ovR.buffer); for (let i = 0, p = 0; i < ovIdx.length; i++) { odv.setUint32(i * 4, (ovIdx[i] - p) >>> 0, true); p = ovIdx[i]; } ovR.set(ovBins, ovIdx.length * 4); ovZ = encodeZstdRawFrame(ovR); }
  const rans = enc.getCompressedBytes(), out = new Uint8Array(26 + phZ.length + ovZ.length + rans.length), dv = new DataView(out.buffer);
  out.set([79, 86, 89, 53, numBins, st], 0); dv.setUint16(6, groupSize, false); dv.setUint16(8, me6, false); dv.setUint32(10, nElems >>> 0, false); dv.setUint32(14, phZ.length >>> 0, false); dv.setUint32(18, ovIdx.length >>> 0, false); dv.setUint32(22, ovZ.length >>> 0, false);
  out.set(phZ, 26); out.set(ovZ, 26 + phZ.length); out.set(rans, 26 + phZ.length + ovZ.length); return out;
}

export function buildDcvcMasks4x(yh, yw) {
  const key = `${yh}x${yw}`;
  if (_dcvcMaskCache.has(key)) return _dcvcMaskCache.get(key);
  const hw = yh * yw, c4 = HT_CH_Y >>> 2, xorStep = [0, 3, 2, 1], masks = [];
  for (let si = 0; si < 4; si++) {
    const idx = new Int32Array(c4 * hw); let p = 0;
    for (let c = 0; c < HT_CH_Y; c++) {
      const pat = xorStep[si] ^ (c >>> 6), py = pat >>> 1, px = pat & 1, cOff = c * hw;
      for (let y = py; y < yh; y += 2) { const rOff = cOff + y * yw; for (let x = px; x < yw; x += 2) idx[p++] = rOff + x; }
    }
    masks.push(idx.subarray(0, p));
  }
  _dcvcMaskCache.set(key, masks);
  return masks;
}

async function _zlibRun(s, bytes) { const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes), w = s.writable.getWriter(); return new Uint8Array((await Promise.all([new Response(s.readable).arrayBuffer(), w.write(src).then(() => w.close())]))[0]); }
export const inflateZlib = (bytes) => _zlibRun(new DecompressionStream("deflate"), bytes);
export const deflateZlib = (bytes) => _zlibRun(new CompressionStream("deflate"), bytes);

export function encodeZstdRawFrame(rawBytes) {
  const src = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes), n = src.length, maxBlk = 131071, nBlks = n ? Math.ceil(n / maxBlk) : 1;
  const out = new Uint8Array(9 + nBlks * 3 + n), dv = new DataView(out.buffer); out.set([0x28, 0xb5, 0x2f, 0xfd, 0xa0], 0); dv.setUint32(5, n >>> 0, true);
  for (let b = 0, sOff = 0, dOff = 9; b < nBlks; b++) { const sz = Math.min(maxBlk, n - sOff), bh = ((sz << 3) | (b === nBlks - 1 ? 1 : 0)) >>> 0; out[dOff++] = bh & 0xff; out[dOff++] = (bh >>> 8) & 0xff; out[dOff++] = (bh >>> 16) & 0xff; if (sz) { out.set(src.subarray(sOff, sOff + sz), dOff); sOff += sz; dOff += sz; } }
  return out;
}

export function encodeMsgPack(val) {
  let buf = new Uint8Array(1024), len = 0, dv = new DataView(buf.buffer); const utf8 = new TextEncoder();
  const grow = (need) => { if (len + need <= buf.length) return; let c = buf.length * 2; while (c < len + need) c *= 2; const n = new Uint8Array(c); n.set(buf.subarray(0, len)); buf = n; dv = new DataView(buf.buffer); };
  const put1 = (a) => { grow(1); buf[len++] = a; }, putB = (u8) => { grow(u8.length); buf.set(u8, len); len += u8.length; };
  const putU = (t, v, s) => { grow(1 + s); buf[len++] = t; if (s === 1) buf[len++] = v; else if (s === 2) { dv.setUint16(len, v, false); len += 2; } else { dv.setUint32(len, v >>> 0, false); len += 4; } };
  const put64 = (v, u) => { grow(9); buf[len++] = u ? 0xcf : 0xd3; if (u) dv.setBigUint64(len, v, false); else dv.setBigInt64(len, v, false); len += 8; };
  const wr = (v) => {
    if (v == null) put1(0xc0); else if (typeof v === "boolean") put1(v ? 0xc3 : 0xc2); else if (typeof v === "bigint") put64(v, v >= 0n && v <= 0xffffffffffffffffn);
    else if (typeof v === "number") {
      if (Number.isInteger(v) && Number.isSafeInteger(v)) {
        if (v >= 0 && v <= 127) put1(v); else if (v >= -32 && v < 0) put1(v & 0xff); else if (v >= 0 && v <= 255) putU(0xcc, v, 1); else if (v >= 0 && v <= 65535) putU(0xcd, v, 2); else if (v >= 0 && v <= 4294967295) putU(0xce, v, 4);
        else if (v >= -128 && v < 0) { grow(2); buf[len++] = 0xd0; dv.setInt8(len++, v); } else if (v >= -32768 && v < 0) { grow(3); buf[len++] = 0xd1; dv.setInt16(len, v, false); len += 2; } else if (v >= -2147483648 && v < 0) { grow(5); buf[len++] = 0xd2; dv.setInt32(len, v | 0, false); len += 4; } else put64(BigInt(v), v >= 0);
      } else { grow(9); buf[len++] = 0xcb; dv.setFloat64(len, v, false); len += 8; }
    } else if (typeof v === "string") { const s = utf8.encode(v), n = s.length; if (n < 32) put1(0xa0 | n); else if (n < 256) putU(0xd9, n, 1); else if (n < 65536) putU(0xda, n, 2); else putU(0xdb, n, 4); putB(s); }
    else if (v instanceof Uint8Array) { const n = v.byteLength; if (n < 256) putU(0xc4, n, 1); else if (n < 65536) putU(0xc5, n, 2); else putU(0xc6, n, 4); putB(v); }
    else if (Array.isArray(v)) { const n = v.length; if (n < 16) put1(0x90 | n); else if (n < 65536) putU(0xdc, n, 2); else putU(0xdd, n, 4); for (let i = 0; i < n; i++) wr(v[i]); }
    else { const es = Object.entries(v), n = es.length; if (n < 16) put1(0x80 | n); else if (n < 65536) putU(0xde, n, 2); else putU(0xdf, n, 4); for (let i = 0; i < n; i++) { wr(es[i][0]); wr(es[i][1]); } }
  };
  wr(val); return buf.slice(0, len);
}

export function packOmniContainer(route, headerDict, chunks) {
  const hdrZ = encodeZstdRawFrame(encodeMsgPack(headerDict)); let bodyLen = 2;
  const prep = chunks.map(({ chunkType, data, compress = false }) => { const raw = data instanceof Uint8Array ? data : new Uint8Array(data), payload = compress ? encodeZstdRawFrame(raw) : raw; bodyLen += 6 + payload.length; return { chunkType, compFlag: compress ? 1 : 0, payload }; });
  const total = 11 + hdrZ.length + bodyLen + 4, out = new Uint8Array(total), dv = new DataView(out.buffer);
  out.set([79, 77, 78, 73, 1, 0, route & 0xff], 0); dv.setUint32(7, hdrZ.length >>> 0, false); out.set(hdrZ, 11);
  let pos = 11 + hdrZ.length; dv.setUint16(pos, prep.length, false); pos += 2;
  for (const ch of prep) { out[pos] = ch.chunkType & 0xff; out[pos + 1] = ch.compFlag; dv.setUint32(pos + 2, ch.payload.length >>> 0, false); pos += 6; out.set(ch.payload, pos); pos += ch.payload.length; }
  dv.setUint32(total - 4, crc32(out.subarray(0, total - 4)), false); return out;
}

export const packOmniAudioV7Container = (oav7Bytes, { quality = 32, channels = 2, durationMs = 0, origBytes = 0, origFmt = "", kbps = 0, meanNqM = 0, meanNqS = 0, usesPrior = true, usesFlow = true } = {}) => packOmniContainer(21, { route: 21, media_type: "audio", route_name: "AUDIO_MUSIC", quality: Math.round(quality), w: 0, h: 0, fps: 0.0, sr: 48000, ch: channels, dur: Math.round(durationMs), orig_sz: origBytes, orig_fmt: origFmt, model: "omni-audio-v7-bihier-flow-rans", extra: { codec: "omni_audio_v7_flow", actual_engine: "OmniAudio-V7 (Client-Side WebGPU/WASM DAC-44k + 8-Pass BiHier Pure-JS rANS)", orig_channels: channels, kbps: Number(kbps.toFixed(3)), mean_nq_m: Number(meanNqM.toFixed(3)), mean_nq_s: Number(meanNqS.toFixed(3)), used_prior: Boolean(usesPrior), used_flow: Boolean(usesFlow) } }, [{ chunkType: 5, data: oav7Bytes, compress: false }]);

export const packOmniVideoV5Container = ({ gops, width, height, ew, eh, fps = 30, qp = 28, numFrames = 0, gopFrames = 193, quality = 32, origBytes = 0, origFmt = "", audioOmniBytes = null, colorMeta = null }) => packOmniContainer(32, { route: 32, media_type: "video", route_name: "VIDEO_GENERAL", quality: Math.round(quality), w: width, h: height, fps: Number(fps), sr: 0, ch: 0, dur: Math.round((numFrames / Math.max(1.0, fps)) * 1000.0), orig_sz: origBytes, orig_fmt: origFmt, model: "omni-video-dcvc-uf-htl+omni-image-v5.5+omni-audio-v7", extra: { codec: "omni_video_dcvc_uf", model_structure: "htl", encoded_size: [ew, eh], gop_frames: gopFrames, dcvc_qp: qp, num_frames: numFrames, has_audio: Boolean(audioOmniBytes?.length), ...(colorMeta ? { color_meta: colorMeta } : {}), actual_engine: "OmniVideo-V5.4 (Client-Side WebGPU/WASM DCVC-UF HT-L + OmniImage-V5.5 + OmniAudio-V7)" } }, audioOmniBytes?.length ? [{ chunkType: 6, data: encodeMsgPack({ gops, ew, eh, qp, num_frames: numFrames }), compress: false }, { chunkType: 8, data: audioOmniBytes, compress: false }] : [{ chunkType: 6, data: encodeMsgPack({ gops, ew, eh, qp, num_frames: numFrames }), compress: false }]);

function _softmaxExp(logits, off, vocab) { let mx = -Infinity, sumE = 0.0; for (let i = 0; i < vocab; i++) if (logits[off + i] > mx) mx = logits[off + i]; for (let i = 0; i < vocab; i++) { const e = Math.exp(logits[off + i] - mx); _pmfBuf[i] = e; sumE += e; } return sumE; }

export function audioLogitsToPgCdf(logits, off, vocab, phaseByte, outCdf) {
  const sumE = _softmaxExp(logits, off, vocab), phi = phaseByte / 256.0; let sumNz = 0, nTail = 0;
  for (let i = 0; i < vocab; i++) { const q = Math.floor((_pmfBuf[i] / sumE) * 256.0 + phi + 0.5); if (q >= 2) { _pmfBuf[i] = q; sumNz += q; } else { _pmfBuf[i] = 0; nTail++; } }
  const nt = nTail > 0 ? nTail : 1, rem2 = Math.max(1, 2 * (256 - sumNz));
  for (let i = 0; i < vocab; i++) _pmfBuf[i] = _pmfBuf[i] >= 2 ? 2 * _pmfBuf[i] * nt : rem2;
  return buildCategoricalCdfFastF64(_pmfBuf.subarray(0, vocab), outCdf);
}

export function computeAdaptiveMsDepths(mid44k, side44k, nFrames, quality = 16, adaptive = true, psychoJnd = true) {
  const q = Math.trunc(quality), [minM, maxM, maxS, sThresh] = _AUDIO_PRESET_SPECS[q <= 8 ? "ultra_squeeze" : q <= 14 ? "extreme_compression" : q <= 24 ? "max_compression" : q <= 44 ? "balanced" : "highest_quality"];
  const nqM = new Uint8Array(nFrames).fill(maxM), nqS = new Uint8Array(nFrames).fill(maxS); if (!adaptive || nFrames <= 0) return { nqM, nqS };
  const smooth5 = (a) => Float64Array.from({ length: a.length }, (_, i) => { let s = 0; for (let d = -2; d <= 2; d++) s += a[i + d < 0 ? 0 : i + d >= a.length ? a.length - 1 : i + d]; return s * 0.2; });
  const mDb = new Float64Array(nFrames), sDb = new Float64Array(nFrames), dDb = new Float64Array(nFrames), mL = mid44k.length, sL = side44k.length;
  for (let f = 0; f < nFrames; f++) { let ms = 0, ss = 0; for (let i = 0, b = f * 512; i < 512; i++) { const mv = b + i < mL ? mid44k[b + i] : 0, sv = b + i < sL ? side44k[b + i] : 0; ms += mv * mv; ss += sv * sv; } mDb[f] = 20 * Math.log10(Math.sqrt(ms / 512 + 1e-12)); sDb[f] = 20 * Math.log10(Math.sqrt(ss / 512 + 1e-12)); dDb[f] = sDb[f] - mDb[f]; }
  const mS = smooth5(mDb), sS = smooth5(sDb), rS = smooth5(dDb);
  for (let f = 0; f < nFrames; f++) { nqM[f] = mS[f] < -62 ? minM : mS[f] < -48 ? Math.max(minM, 4) : maxM; nqS[f] = (rS[f] < -30 || sS[f] < sThresh) ? 0 : (rS[f] < -22 || sS[f] < sThresh + 4) ? Math.min(maxS, 3) : (rS[f] < -14 || sS[f] < sThresh + 10) ? Math.min(maxS, 5) : maxS; }
  if (psychoJnd && maxM >= 6) {
    if (!_fft512Tables) {
      const win = new Float32Array(512), bitRev = new Uint16Array(512), cosT = new Float64Array(256), sinT = new Float64Array(256);
      for (let i = 0; i < 512; i++) { win[i] = Math.fround(0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 511)); let r = 0, x = i; for (let b = 0; b < 9; b++) { r = (r << 1) | (x & 1); x >>>= 1; } bitRev[i] = r; }
      for (let k = 0; k < 256; k++) { const a = (-2 * Math.PI * k) / 512; cosT[k] = Math.cos(a); sinT[k] = Math.sin(a); }
      _fft512Tables = { win, bitRev, cosT, sinT };
    }
    const { win, bitRev, cosT, sinT } = _fft512Tables, re = new Float64Array(512), im = new Float64Array(512), sfm = new Float64Array(nFrames);
    for (let f = 0; f < nFrames; f++) {
      for (let i = 0, b = f * 512; i < 512; i++) { const rv = bitRev[i]; re[rv] = (b + i < mL ? mid44k[b + i] : 0) * win[i]; im[rv] = 0; }
      for (let sz = 2; sz <= 512; sz <<= 1) for (let i = 0, h = sz >>> 1, st = 512 / sz; i < 512; i += sz) for (let j = 0, tw = 0; j < h; j++, tw += st) { const u = i + j, v = u + h, wr = cosT[tw], wi = sinT[tw], tr = wr * re[v] - wi * im[v], ti = wr * im[v] + wi * re[v]; re[v] = re[u] - tr; im[v] = im[u] - ti; re[u] += tr; im[u] += ti; }
      let lSum = 0, pSum = 0; for (let k = 46; k < 186; k++) { const p = re[k] * re[k] + im[k] * im[k] + 1e-12; lSum += Math.log(p); pSum += p; }
      sfm[f] = Math.exp(lSum / 140) / (pSum / 140);
    }
    const sfmS = smooth5(sfm);
    for (let f = 0; f < nFrames; f++) { if (sfmS[f] > 0.36) { nqM[f] = Math.min(nqM[f], Math.max(minM, maxM - 2)); nqS[f] = Math.max(0, nqS[f] - 1); } else if (sfmS[f] > 0.25) nqM[f] = Math.min(nqM[f], Math.max(minM, maxM - 1)); }
  }
  return { nqM, nqS };
}

function _findPg01PhaseFromActive(actU, actM, nAct) {
  if (!nAct) return 0;
  for (let k = 0; k < 256; k++) { const phi = k / 256.0; let bad = false; for (let j = 0; j < nAct; j++) { const v = actU[j] + phi, m = actM[j]; if (v >= 1.5 - m && Math.abs((v - Math.floor(v)) - 0.5) < m) { bad = true; break; } } if (!bad) return k; }
  let bestK = 0, bestSc = -1.0;
  for (let k = 0; k < 256; k++) { const phi = k / 256.0; let anyA = false, minSc = Infinity; for (let j = 0; j < nAct; j++) { const v = actU[j] + phi, m = actM[j]; if (v >= 1.5 - m) { anyA = true; const sc = Math.abs((v - Math.floor(v)) - 0.5) / m; if (sc < minSc) minSc = sc; } } if (!anyA) return k; if (minSc > bestSc) { bestSc = minSc; bestK = k; } }
  return bestK;
}
export function findAudioPg01Phases(logitsFloat32, nRows, vocab = 1024) {
  const nGrp = (nRows + 3) >>> 2, phases = new Uint8Array(nGrp), actU = new Float64Array(4 * vocab), actM = new Float64Array(4 * vocab);
  for (let gi = 0; gi < nGrp; gi++) {
    let nAct = 0;
    for (let r = gi * 4, r1 = Math.min(nRows, gi * 4 + 4); r < r1; r++) { const invS = 256.0 / _softmaxExp(logitsFloat32, r * vocab, vocab); for (let i = 0; i < vocab; i++) { const u = _pmfBuf[i] * invS; if (u >= 0.49) { actU[nAct] = u; actM[nAct++] = Math.max(5e-5, 1.5e-4 * u); } } }
    phases[gi] = _findPg01PhaseFromActive(actU, actM, nAct);
  }
  return phases;
}
export async function encodeAudioPg01Body(codes18, nqM, nqS, runPriorPass, onPass = () => {}) {
  const tTotal = nqM.length, nCh = Math.max(1, Math.ceil(tTotal / 256)), vocab = 1024, ctxBuf = new BigInt64Array(nCh * 4608).fill(1024n), streams = [], phaseParts = [];
  const actCi = new Int32Array(tTotal), actTf = new Int32Array(tTotal), actGt = new Int32Array(tTotal), gActU = new Float64Array(4 * vocab), gActM = new Float64Array(4 * vocab), rLen = new Int32Array(4);
  const rIdx = Array.from({ length: 4 }, () => new Uint16Array(vocab)), rU = Array.from({ length: 4 }, () => new Float64Array(vocab));
  for (let pIdx = 0; pIdx < AUDIO_PASS_SCHED.length; pIdx++) {
    onPass(pIdx, AUDIO_PASS_SCHED.length);
    const [books, parity] = AUDIO_PASS_SCHED[pIdx], step = parity === "all" ? 1 : 2, t0Off = parity === "odd" ? 1 : 0, lgChunks = [];
    for (let ch = 0; ch < nCh; ch += 8) { const bs = Math.min(8, nCh - ch); lgChunks.push({ ch, bs, data: await runPriorPass(ctxBuf.subarray(ch * 4608, (ch + bs) * 4608), bs, pIdx, books) }); }
    for (let bi = 0; bi < books.length; bi++) {
      const b = books[bi], nqArr = b >= 9 ? nqS : nqM, qNeed = b >= 9 ? b - 9 : b; let nAct = 0;
      for (let ci = 0; ci < nCh; ci++) for (let tf = t0Off; tf < 256; tf += step) { const gT = ci * 256 + tf; if (gT < tTotal && nqArr[gT] > qNeed) { actCi[nAct] = ci; actTf[nAct] = tf; actGt[nAct++] = gT; } }
      if (!nAct) continue;
      const syms = new Int32Array(nAct), nGrp = (nAct + 3) >>> 2, ph = new Uint8Array(nGrp), sparse = new Array(nAct);
      for (let r = 0; r < nAct; r++) { const s = Number(codes18[b * tTotal + actGt[r]]), cl = s < 0 ? 0 : s >= vocab ? vocab - 1 : s; syms[r] = cl; ctxBuf[(actCi[r] * 18 + b) * 256 + actTf[r]] = BigInt(cl); }
      for (let gi = 0; gi < nGrp; gi++) {
        const r0 = gi * 4, r1 = Math.min(nAct, r0 + 4); let gN = 0;
        for (let r = r0; r < r1; r++) {
          const ci = actCi[r], blk = lgChunks[ci >>> 3], lOff = (((ci - blk.ch) * books.length + bi) * 256 + actTf[r]) * vocab, invS = 256.0 / _softmaxExp(blk.data, lOff, vocab), sl = r - r0; let cnt = 0;
          for (let i = 0; i < vocab; i++) { const u = _pmfBuf[i] * invS; if (u >= 0.49) { rIdx[sl][cnt] = i; rU[sl][cnt++] = u; gActU[gN] = u; gActM[gN++] = Math.max(5e-5, 1.5e-4 * u); } }
          rLen[sl] = cnt;
        }
        const pb = _findPg01PhaseFromActive(gActU, gActM, gN), phiH = pb / 256.0 + 0.5; ph[gi] = pb;
        for (let r = r0; r < r1; r++) {
          const sl = r - r0, cnt = rLen[sl], ia = rIdx[sl], ua = rU[sl]; let nz = 0, sumNz = 0;
          for (let j = 0; j < cnt; j++) if (Math.floor(ua[j] + phiH) >= 2) nz++;
          const nzIdx = new Uint16Array(nz), nzQ = new Uint8Array(nz);
          for (let j = 0, w = 0; j < cnt; j++) { const q = Math.floor(ua[j] + phiH); if (q >= 2) { nzIdx[w] = ia[j]; nzQ[w++] = q; sumNz += q; } }
          sparse[r] = { nzIdx, nzQ, sumNz, nTail: vocab - nz };
        }
      }
      phaseParts.push(ph); streams.push({ syms, sparse });
    }
  }
  const coder = new ConstrictionAnsEncoder(), cdfBuf = new Uint32Array(vocab + 1);
  for (let s = streams.length - 1; s >= 0; s--) for (let r = streams[s].syms.length - 1; r >= 0; r--) { const rec = streams[s].sparse[r], nt = rec.nTail > 0 ? rec.nTail : 1; _pmfBuf.fill(Math.max(1, 2 * (256 - rec.sumNz)), 0, vocab); for (let j = 0; j < rec.nzIdx.length; j++) _pmfBuf[rec.nzIdx[j]] = 2 * rec.nzQ[j] * nt; coder.encodeSymbol(streams[s].syms[r], buildCategoricalCdfFastF64(_pmfBuf.subarray(0, vocab), cdfBuf)); }
  const depthsRaw = new Uint8Array(2 * tTotal); depthsRaw.set(nqM, 0); depthsRaw.set(nqS, tTotal);
  const phRaw = new Uint8Array(phaseParts.reduce((a, p) => a + p.length, 0)); for (let i = 0, off = 0; i < phaseParts.length; i++) { phRaw.set(phaseParts[i], off); off += phaseParts[i].length; }
  const [depthPacked, phPacked] = await Promise.all([deflateZlib(depthsRaw), deflateZlib(phRaw)]), rans = coder.getCompressedBytes(), body = new Uint8Array(12 + depthPacked.length + rans.length + 8 + phPacked.length), dv = new DataView(body.buffer), tOff = 12 + depthPacked.length + rans.length;
  dv.setUint32(0, tTotal >>> 0, true); dv.setUint32(4, depthPacked.length >>> 0, true); dv.setUint32(8, rans.length >>> 0, true); body.set(depthPacked, 12); body.set(rans, 12 + depthPacked.length); body.set([80, 71, 48, 49], tOff); dv.setUint32(tOff + 4, phPacked.length >>> 0, true); body.set(phPacked, tOff + 8);
  return body;
}

export function audioLogitsToV1Cdf(logits, off, vocab, outCdf) {
  let mx = -Infinity; for (let i = 0; i < vocab; i++) { const q = Math.round(logits[off + i] * 128.0) / 128.0; _pmfBuf[i] = q; if (q > mx) mx = q; }
  let sumE = 0.0; for (let i = 0; i < vocab; i++) { const e = Math.exp(_pmfBuf[i] - mx); _pmfBuf[i] = e; sumE += e; }
  let tot = 0.0; for (let i = 0; i < vocab; i++) { const p = Math.max(_pmfBuf[i] / sumE, 1e-7); _pmfBuf[i] = p; tot += p; }
  for (let i = 0; i < vocab; i++) _pmfBuf[i] /= tot;
  return buildCategoricalCdfFastF64(_pmfBuf.subarray(0, vocab), outCdf);
}

function _unshuffleYcbcr8(w, h, readRgb) {
  const ph = ((h + 63) >> 6) << 6, pw = ((w + 63) >> 6) << 6, h8 = ph >>> 3, w8 = pw >>> 3, hw8 = h8 * w8, out = new Float32Array(192 * hw8), rgb = [0, 0, 0];
  for (let py = 0; py < ph; py++) for (let px = 0, sy = py < h ? py : h - 1, by = py >>> 3, dy = py & 7; px < pw; px++) {
    readRgb(sy, px < w ? px : w - 1, rgb);
    const [r, g, b] = rgb, y = 0.2126 * r + 0.7152 * g + 0.0722 * b, sub = (dy << 3) + (px & 7), pos = by * w8 + (px >>> 3);
    out[sub * hw8 + pos] = y - 0.5; out[(64 + sub) * hw8 + pos] = (b - y) / 1.8556; out[(128 + sub) * hw8 + pos] = (r - y) / 1.5748;
  }
  return { data: out, dims: [1, 192, h8, w8] };
}
export const rgbToYcbcrUnshuffle8 = (rgba, w, h) => _unshuffleYcbcr8(w, h, (sy, sx, o) => { const p = (sy * w + sx) * 4; o[0] = rgba[p] / 255; o[1] = rgba[p + 1] / 255; o[2] = rgba[p + 2] / 255; });
export const rgbChw01ToYcbcrUnshuffle8 = (rgb, padW, w, h, st) => _unshuffleYcbcr8(w, h, (sy, sx, o) => { const s = sy * padW + sx; o[0] = Math.max(0, Math.min(1, rgb[s])); o[1] = Math.max(0, Math.min(1, rgb[st + s])); o[2] = Math.max(0, Math.min(1, rgb[2 * st + s])); });

export function rgbFramesToYcbcrUnshuffle(framesRgba, width, height) {
  const ph = ((height + 63) >> 6) << 6, pw = ((width + 63) >> 6) << 6, pl = ph * pw, out = new Float32Array(24 * pl), nIn = framesRgba.length;
  if (!nIn) throw new Error("rgbFramesToYcbcrUnshuffle requires at least 1 frame");
  for (let fi = 0; fi < 8; fi++) {
    const rgba = framesRgba[fi < nIn ? fi : nIn - 1], yB = fi * 3 * pl, cbB = (fi * 3 + 1) * pl, crB = (fi * 3 + 2) * pl;
    for (let py = 0; py < ph; py++) for (let px = 0, sR = (py < height ? py : height - 1) * width, dR = py * pw; px < pw; px++) {
      const p = (sR + (px < width ? px : width - 1)) * 4, r = rgba[p] / 255, g = rgba[p + 1] / 255, b = rgba[p + 2] / 255;
      const y = 0.2126 * r + 0.7152 * g + 0.0722 * b, cb = 0.5 * (b - y) / 0.9278 + 0.5, cr = 0.5 * (r - y) / 0.7874 + 0.5, d = dR + px;
      out[yB + d] = (y < 0 ? 0 : y > 1 ? 1 : y) - 0.5; out[cbB + d] = (cb < 0 ? 0 : cb > 1 ? 1 : cb) - 0.5; out[crB + d] = (cr < 0 ? 0 : cr > 1 ? 1 : cr) - 0.5;
    }
  }
  return { data: out, dims: [1, 24, ph, pw] };
}

function _getPolyphaseTable(origSr, targetSr) {
  const key = `${origSr}->${targetSr}`; if (_polyphaseCache.has(key)) return _polyphaseCache.get(key);
  let a = Math.abs(origSr | 0), b = Math.abs(targetSr | 0); while (b) { const t = a % b; a = b; b = t; }
  const g = a || 1, up = targetSr / g, down = origSr / g, exact = up <= 1024, nPh = exact ? up : 256, cut = Math.min(1.0, targetSr / origSr), rad = Math.ceil(12 / cut), taps = rad * 2, table = new Float32Array(nPh * taps);
  for (let p = 0; p < nPh; p++) {
    const frac = p / nPh, row = p * taps; let ws = 0.0;
    for (let t = 0; t < taps; t++) { const x = frac - (t - rad + 1), ax = Math.abs(x) * cut; let w = 0.0; if (ax < 12) { const sx = Math.PI * x * cut; w = (Math.abs(sx) < 1e-8 ? 1.0 : Math.sin(sx) / sx) * (0.5 * (1.0 + Math.cos((Math.PI * ax) / 12))); } table[row + t] = w; ws += w; }
    for (let t = 0, inv = ws > 1e-9 ? 1.0 / ws : 0.0; t < taps; t++) table[row + t] *= inv;
  }
  const spec = { exact, up, down, nPh, rad, taps, table }; _polyphaseCache.set(key, spec); return spec;
}
export function resampleLinearOrSinc(src, origSr, targetSr, outLen = null) {
  const n = src.length, tLen = outLen != null ? outLen : (origSr === targetSr ? n : Math.ceil((n * targetSr) / origSr));
  if (!n || !tLen) return new Float32Array(tLen);
  if (origSr === targetSr && tLen === n) return src instanceof Float32Array ? src.slice() : Float32Array.from(src);
  const { exact, up, down, nPh, rad, taps, table } = _getPolyphaseTable(origSr, targetSr), out = new Float32Array(tLen), ratio = origSr / targetSr, maxK = n - 1, safeLo = rad - 1, safeHi = n - rad - 1;
  for (let i = 0, num = 0, c = 0; i < tLen; i++) {
    const pos = exact ? 0 : i * ratio, ci = exact ? c : Math.floor(pos), pOff = (exact ? num : Math.min(nPh - 1, Math.round((pos - ci) * nPh))) * taps, base = ci - safeLo; let acc = 0.0;
    if (ci >= safeLo && ci <= safeHi) { for (let t = 0; t < taps; t++) acc += src[base + t] * table[pOff + t]; }
    else { for (let t = 0; t < taps; t++) { const k = base + t; acc += src[k < 0 ? 0 : k > maxK ? maxK : k] * table[pOff + t]; } }
    out[i] = acc; if (exact) { num += down; if (num >= up) { const st = (num / up) | 0; c += st; num -= st * up; } }
  }
  return out;
}
export const resample48000To44100 = (src, outLen = Math.ceil((src.length * 147) / 160)) => resampleLinearOrSinc(src, 48000, 44100, outLen);
export const resample44100To48000 = (src, outLen) => resampleLinearOrSinc(src, 44100, 48000, outLen);
