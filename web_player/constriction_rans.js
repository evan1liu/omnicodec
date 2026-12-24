/**
 * constriction_rans.js — Bit-Exact Pure-JS Port of Rust `constriction` 0.5.0
 * `DefaultAnsCoder` (u32 words, u64 state, PRECISION=24) + `Categorical(perfect=False)`
 * (f32 & f64) + OmniVideo-V5.3 `OMVT`/`v4` + OmniAudio-V7 `PG01` CDF & 44.1->48 kHz sinc resampler.
 */
import { decompressZstd } from "../adapters/webgpu_player/zstd_msgpack.js";

export const RANS_PRECISION = 24, RANS_TOTAL = 1 << 24, HT_CH_Y = 256, HT_CH_Z = 128;
export const PGV5_NUM_BINS = 64, PGV5_SCALE_MIN = 0.11, PGV5_SCALE_MAX = 16.0, PGV5_PHASE_STEP = 7.0 / 2048.0;
const RANS_MASK = BigInt(RANS_TOTAL - 1), STATE_LOWER = 1n << 32n, _pmfBuf = new Float64Array(1024);
const _PGV5_LOG_MIN = Math.log(PGV5_SCALE_MIN), _PGV5_LOG_SPAN = Math.log(PGV5_SCALE_MAX) - _PGV5_LOG_MIN, _PGV5_N_SYM = 255, _PGV5_FREE_W = RANS_TOTAL - _PGV5_N_SYM;
const _PGV5_PHASE_LUT = Float64Array.from({ length: 256 }, (_, k) => (k === 0 ? 0 : (k & 1) ? ((k + 1) >> 1) : -(k >> 1)) * PGV5_PHASE_STEP);
const _pgv5CdfCache = new Map();

function _buildCdf(probs, isF32, outCdf) {
  const n = probs.length, freeW = RANS_TOTAL - n, f = isF32 ? Math.fround : (x) => x;
  let norm = 0.0;
  for (let i = 0; i < n; i++) norm = f(norm + f(probs[i]));
  const scale = f(f(freeW) / norm), cdf = outCdf && outCdf.length === n + 1 ? outCdf : new Uint32Array(n + 1);
  let cum = 0.0;
  for (let i = 0; i < n; i++) {
    let left = Math.trunc(f(cum * scale)) + i;
    const maxL = RANS_TOTAL - (n - i);
    cdf[i] = (left < i ? i : left > maxL ? maxL : left) >>> 0;
    cum = f(cum + f(probs[i]));
  }
  cdf[n] = RANS_TOTAL;
  return cdf;
}
export const buildCategoricalCdfFastF64 = (probs, outCdf = null) => _buildCdf(probs, false, outCdf);
export const buildCategoricalCdfFastF32 = (probs, outCdf = null) => _buildCdf(probs, true, outCdf);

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
  }
  decodeStep(scalesStep) {
    const n = scalesStep.length;
    if (this.pos + n > this.nElems) throw new Error(`OVY5 overflow: ${this.pos}+${n} > ${this.nElems}`);
    const out = new Float32Array(n);
    if (this.allZero || !n || !this.coder) { this.pos += n; return out; }
    const L = this.numBins, lM1 = L - 1, gs = this.groupSize, p0 = this.pos, bins = new Uint8Array(n), counts = new Int32Array(L);
    for (let i = 0; i < n; i++) {
      let s = scalesStep[i]; if (s < PGV5_SCALE_MIN) s = PGV5_SCALE_MIN; else if (s > PGV5_SCALE_MAX) s = PGV5_SCALE_MAX;
      const u = ((Math.log(s) - _PGV5_LOG_MIN) / _PGV5_LOG_SPAN) * lM1;
      let q = Math.floor(u + _PGV5_PHASE_LUT[this.phases[Math.floor((p0 + i) / gs)]] + 0.5);
      bins[i] = q < 0 ? 0 : q > lM1 ? lM1 : q;
    }
    if (this.ovIdx.length) {
      let lo = 0, hi = this.ovIdx.length;
      while (lo < hi) { const mid = (lo + hi) >>> 1; if (this.ovIdx[mid] < p0) lo = mid + 1; else hi = mid; }
      for (let j = lo; j < this.ovIdx.length && this.ovIdx[j] < p0 + n; j++) bins[this.ovIdx[j] - p0] = this.ovBins[j];
    }
    this.pos += n;
    for (let i = 0; i < n; i++) counts[bins[i]]++;
    const offsets = new Int32Array(L), decoded = new Int32Array(n); let tot = 0;
    for (let b = 0; b < L; b++) { offsets[b] = tot; tot += counts[b]; }
    for (let b = 0; b < L; b++) { const c = counts[b]; if (!c) continue; const cdf = this.cdfs[b], base = offsets[b]; for (let j = 0; j < c; j++) decoded[base + j] = this.coder.decodeSymbol(cdf) - 127; }
    for (let i = 0; i < n; i++) out[i] = decoded[offsets[bins[i]]++];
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

export function buildDcvcMasks4x(yh, yw) {
  const hw = yh * yw, c4 = HT_CH_Y >>> 2, xorStep = [0, 3, 2, 1], masks = [];
  for (let si = 0; si < 4; si++) {
    const idx = new Int32Array(c4 * hw); let p = 0;
    for (let c = 0; c < HT_CH_Y; c++) {
      const pat = xorStep[si] ^ (c >>> 6), py = pat >>> 1, px = pat & 1, cOff = c * hw;
      for (let y = py; y < yh; y += 2) { const rOff = cOff + y * yw; for (let x = px; x < yw; x += 2) idx[p++] = rOff + x; }
    }
    masks.push(idx.subarray(0, p));
  }
  return masks;
}

export async function inflateZlib(bytes) {
  const ds = new DecompressionStream("deflate"), w = ds.writable.getWriter();
  w.write(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)); w.close();
  return new Uint8Array(await new Response(ds.readable).arrayBuffer());
}

export function audioLogitsToPgCdf(logits, off, vocab, phaseByte, outCdf) {
  let mx = -Infinity; for (let i = 0; i < vocab; i++) { const v = logits[off + i]; if (v > mx) mx = v; }
  let sumE = 0.0; for (let i = 0; i < vocab; i++) { const e = Math.exp(logits[off + i] - mx); _pmfBuf[i] = e; sumE += e; }
  const phi = phaseByte / 256.0; let sumNz = 0, nTail = 0;
  for (let i = 0; i < vocab; i++) { const q = Math.floor((_pmfBuf[i] / sumE) * 256.0 + phi + 0.5); if (q >= 2) { _pmfBuf[i] = q; sumNz += q; } else { _pmfBuf[i] = 0; nTail++; } }
  const nt = nTail > 0 ? nTail : 1, rem2 = Math.max(1, 2 * (256 - sumNz));
  for (let i = 0; i < vocab; i++) _pmfBuf[i] = _pmfBuf[i] >= 2 ? 2 * _pmfBuf[i] * nt : rem2;
  return buildCategoricalCdfFastF64(_pmfBuf.subarray(0, vocab), outCdf);
}

export function audioLogitsToV1Cdf(logits, off, vocab, outCdf) {
  let mx = -Infinity; for (let i = 0; i < vocab; i++) { const q = Math.round(logits[off + i] * 128.0) / 128.0; _pmfBuf[i] = q; if (q > mx) mx = q; }
  let sumE = 0.0; for (let i = 0; i < vocab; i++) { const e = Math.exp(_pmfBuf[i] - mx); _pmfBuf[i] = e; sumE += e; }
  let tot = 0.0; for (let i = 0; i < vocab; i++) { const p = Math.max(_pmfBuf[i] / sumE, 1e-7); _pmfBuf[i] = p; tot += p; }
  for (let i = 0; i < vocab; i++) _pmfBuf[i] /= tot;
  return buildCategoricalCdfFastF64(_pmfBuf.subarray(0, vocab), outCdf);
}

export function rgbToYcbcrUnshuffle8(rgba, w, h) {
  const ph = ((h + 63) >> 6) << 6, pw = ((w + 63) >> 6) << 6, h8 = ph >>> 3, w8 = pw >>> 3, hw8 = h8 * w8, out = new Float32Array(192 * hw8);
  for (let py = 0; py < ph; py++) {
    const sy = py < h ? py : h - 1, by = py >>> 3, dy = py & 7, sRow = sy * w;
    for (let px = 0; px < pw; px++) {
      const sx = px < w ? px : w - 1, bx = px >>> 3, dx = px & 7, p = (sRow + sx) * 4;
      const r = rgba[p] / 255.0, g = rgba[p + 1] / 255.0, b = rgba[p + 2] / 255.0;
      const y = 0.2126 * r + 0.7152 * g + 0.0722 * b, sub = (dy << 3) + dx, pos = by * w8 + bx;
      out[sub * hw8 + pos] = y - 0.5; out[(64 + sub) * hw8 + pos] = (b - y) / 1.8556; out[(128 + sub) * hw8 + pos] = (r - y) / 1.5748;
    }
  }
  return { data: out, dims: [1, 192, h8, w8] };
}

export function rgbChw01ToYcbcrUnshuffle8(rgb, padW, w, h, planeStride) {
  const ph = ((h + 63) >> 6) << 6, pw = ((w + 63) >> 6) << 6, h8 = ph >>> 3, w8 = pw >>> 3, hw8 = h8 * w8, out = new Float32Array(192 * hw8);
  for (let py = 0; py < ph; py++) {
    const sy = py < h ? py : h - 1, by = py >>> 3, dy = py & 7, sRow = sy * padW;
    for (let px = 0; px < pw; px++) {
      const sx = px < w ? px : w - 1, bx = px >>> 3, dx = px & 7, s = sRow + sx;
      const r = Math.max(0, Math.min(1, rgb[s])), g = Math.max(0, Math.min(1, rgb[planeStride + s])), b = Math.max(0, Math.min(1, rgb[2 * planeStride + s]));
      const y = 0.2126 * r + 0.7152 * g + 0.0722 * b, sub = (dy << 3) + dx, pos = by * w8 + bx;
      out[sub * hw8 + pos] = y - 0.5; out[(64 + sub) * hw8 + pos] = (b - y) / 1.8556; out[(128 + sub) * hw8 + pos] = (r - y) / 1.5748;
    }
  }
  return { data: out, dims: [1, 192, h8, w8] };
}

export function resample44100To48000(src, outLen) {
  const out = new Float32Array(outLen), ratio = 44100.0 / 48000.0, half = 12, n = src.length;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio, c = Math.floor(pos); let acc = 0.0, wsum = 0.0;
    for (let k = c - half + 1; k <= c + half; k++) {
      const x = pos - k, ax = Math.abs(x); if (ax >= half) continue;
      const w = (ax < 1e-8 ? 1.0 : Math.sin(Math.PI * x) / (Math.PI * x)) * (0.5 * (1.0 + Math.cos((Math.PI * x) / half)));
      acc += src[k < 0 ? 0 : k >= n ? n - 1 : k] * w; wsum += w;
    }
    out[i] = wsum > 1e-9 ? acc / wsum : 0.0;
  }
  return out;
}
