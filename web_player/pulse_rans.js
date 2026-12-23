/**
 * pulse_rans.js — Bit-Exact Pure-JS OmniImage-V5.4 (PULSE-L `OI5P`) Entropy & rANS Codec.
 */
import { decompressZstd } from "../adapters/webgpu_player/zstd_msgpack.js";
import { crc32 } from "./omni_parser.js";

const roundEven = (v) => { const f = Math.floor(v), d = v - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f & 1) ? f + 1 : f; };
const clamp63 = (v) => (v < -63 ? -63 : v > 63 ? 63 : v);
let _l2Lut = null;
const l2Lut = () => { if (!_l2Lut) { _l2Lut = new Float32Array(65537); for (let i = 1; i <= 65536; i++) _l2Lut[i] = Math.log2(i); } return _l2Lut; };

function unpackCdfBlock(bytes, off, rows) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), lens = bytes.subarray(off, off + rows), cdfs = new Array(rows);
  off += rows;
  for (let r = 0; r < rows; r++) {
    const n = lens[r], row = new Int32Array(n); row[0] = 0;
    for (let k = 1; k < n - 1; k++, off += 2) row[k] = dv.getUint16(off, true);
    row[n - 1] = 65536; cdfs[r] = row;
  }
  return { cdfs, off };
}

export function parseOmpeSidecar(zstdBytes) {
  const raw = decompressZstd(zstdBytes instanceof Uint8Array ? zstdBytes : new Uint8Array(zstdBytes));
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const magic = String.fromCharCode(raw[0], raw[1], raw[2], raw[3]), ver = dv.getUint16(4, true);
  if (magic !== "OMPE" || ver !== 1) throw new Error(`Unsupported OMPE sidecar (${magic} v${ver})`);
  const qpNum = dv.getUint16(6, true), M = dv.getUint16(8, true), zCh = dv.getUint16(10, true), upFactor = dv.getUint16(12, true);
  const inputClip = dv.getUint16(14, true), bankCount = dv.getUint16(16, true), skipCutoff = dv.getUint16(18, true);
  const imShift = dv.getUint16(20, true), yCdfRows = dv.getUint16(22, true);
  let off = 24; const outCh = M * upFactor * upFactor;
  const readI32 = (n) => { const a = new Int32Array(n); for (let i = 0; i < n; i++, off += 4) a[i] = dv.getInt32(off, true); return a; };
  const inputDivisor = readI32(zCh), weightQ = new Int8Array(raw.buffer, raw.byteOffset + off, outCh * zCh).slice(); off += outCh * zCh;
  const multiplier = readI32(outCh), affineBias = Array.from({ length: qpNum }, () => readI32(outCh));
  const imLen = dv.getUint32(off, true); off += 4;
  const imProbs = Array.from({ length: qpNum }, () => { const a = new Uint16Array(imLen); for (let i = 0; i < imLen; i++, off += 2) a[i] = dv.getUint16(off, true); return a; });
  const metaPriorCdfs = []; for (let q = 0; q < qpNum; q++) { const b = unpackCdfBlock(raw, off, bankCount * zCh); metaPriorCdfs.push(b.cdfs); off = b.off; }
  const yBlk = unpackCdfBlock(raw, off, yCdfRows), yCdfs = yBlk.cdfs; off = yBlk.off;
  const zRows = dv.getUint16(off, true); off += 2;
  const zCdfs = []; for (let q = 0; q < qpNum; q++) { const b = unpackCdfBlock(raw, off, zRows); zCdfs.push(b.cdfs); off = b.off; }
  return { qpNum, M, zCh, upFactor, inputClip, bankCount, skipCutoff, imShift, yCdfRows, inputDivisor, weightQ, multiplier, affineBias, imProbs, metaPriorCdfs, yCdfs, zCdfs };
}

export function decodeMetaPriorPrefix(stream, zh, zw, qp, tables) {
  if (stream.length < 8 || stream[0] !== 77 || stream[1] !== 80 || stream[2] !== 82 || stream[3] !== 73) return { metaIdx: null, ransBytes: stream };
  const dv = new DataView(stream.buffer, stream.byteOffset, stream.byteLength), ver = stream[4], bits = stream[5], nPos = zh * zw;
  if (ver === 1) {
    const nBytes = (nPos * bits + 7) >>> 3, raw = stream.subarray(8, 8 + nBytes), out = new Int32Array(nPos);
    for (let i = 0, bp = 0; i < nPos; i++) { let v = 0; for (let k = 0; k < bits; k++, bp++) v = (v << 1) | ((bp >>> 3) < raw.length ? ((raw[bp >>> 3] >>> (7 - (bp & 7))) & 1) : 0); out[i] = v; }
    return { metaIdx: out, ransBytes: stream.subarray(8 + nBytes) };
  }
  if (ver !== 2) throw new Error(`Unsupported MPRI version ${ver}`);
  const payLen = dv.getUint32(8, true), payload = stream.subarray(12, 12 + payLen), ransBytes = stream.subarray(12 + payLen);
  const probs = new Int32Array(tables.imProbs[qp]), shift = tables.imShift, totalBits = payload.length * 8;
  let bitPos = 0, low = 0, high = 0xffffffff, code = 0;
  const readBit = () => { if (bitPos >= totalBits) { bitPos++; return 0; } const v = (payload[bitPos >>> 3] >>> (7 - (bitPos & 7))) & 1; bitPos++; return v; };
  for (let i = 0; i < 32; i++) code = ((code * 2) + readBit()) >>> 0;
  const decBit = (ctx) => {
    let p = probs[ctx]; const split = (low + Math.floor((((high - low) + 1) * p) / 2048)) >>> 0, bit = code >= split ? 1 : 0;
    if (bit === 0) { high = (split - 1) >>> 0; p += (2048 - p) >> shift; } else { low = split; p -= p >> shift; }
    probs[ctx] = p < 1 ? 1 : p > 2047 ? 2047 : p;
    for (;;) {
      if (high < 0x80000000) {}
      else if (low >= 0x80000000) { low = (low - 0x80000000) >>> 0; high = (high - 0x80000000) >>> 0; code = (code - 0x80000000) >>> 0; }
      else if (low >= 0x40000000 && high < 0xc0000000) { low = (low - 0x40000000) >>> 0; high = (high - 0x40000000) >>> 0; code = (code - 0x40000000) >>> 0; }
      else break;
      low = (low << 1) >>> 0; high = ((high << 1) | 1) >>> 0; code = ((code << 1) | readBit()) >>> 0;
    }
    return bit;
  };
  const out = new Int32Array(nPos);
  for (let h = 0; h < zh; h++) {
    const rowOff = h * zw;
    for (let w = 0; w < zw; w++) {
      const hasL = w > 0, hasU = h > 0, left = hasL ? out[rowOff + w - 1] : 0, up = hasU ? out[rowOff - zw + w] : 0;
      let val = 0;
      if (hasL && decBit(hasU && up === left ? 1 : 0)) val = left;
      else if (hasU && (!hasL || left !== up) && decBit(hasL && left !== up ? 3 : 2)) val = up;
      else {
        let prefix = 0;
        for (let lv = 0; lv < bits; lv++) {
          const bp = bits - 1 - lv, ctx = ((hasL && ((left >>> bp) & 1)) ? 1 : 0) | ((hasU && ((up >>> bp) & 1)) ? 2 : 0);
          const b = decBit(4 + (((1 << lv) - 1 + prefix) * 4) + ctx); val |= b << bp; prefix = (prefix << 1) | b;
        }
      }
      out[rowOff + w] = val;
    }
  }
  return { metaIdx: out, ransBytes };
}

export class PulseRansDecoder {
  constructor(bytes) { this.buf = bytes; this.state = (bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24)) >>> 0; this.ptr = 4; }
  decodeOne(cdf) {
    let st = this.state, ptr = this.ptr; const buf = this.buf, cf = st & 0xffff;
    let lo = 0, hi = cdf.length - 1;
    while (lo + 1 < hi) { const mid = (lo + hi) >>> 1; if (cdf[mid] <= cf) lo = mid; else hi = mid; }
    let s = lo; const cLo = cdf[s];
    st = (Math.imul(cdf[s + 1] - cLo, st >>> 16) + cf - cLo) >>> 0;
    while (st < 0x800000) st = ((st << 8) | buf[ptr++]) >>> 0;
    const maxVal = cdf.length - 2;
    if (s === maxVal) {
      const gb = () => { const v = st & 3; st >>>= 2; if (st < 0x800000) st = ((st << 8) | buf[ptr++]) >>> 0; return v; };
      let val = gb(), nb = val, raw = 0;
      while (val === 3) { val = gb(); nb += val; }
      for (let j = 0; j < nb; j++) raw |= gb() << (j * 2);
      s = raw + maxVal;
    }
    this.state = st; this.ptr = ptr;
    return (s & 1) ? ((s + 1) >> 1) : -((s + 1) >> 1);
  }
}

export function computePulseScales(zNhwc, qp, cz, zh, zw, tables) {
  const nPos = zh * zw, clip = tables.inputClip, div = tables.inputDivisor, wq = tables.weightQ, mult = tables.multiplier, bias = tables.affineBias[qp], zq = new Int8Array(nPos * cz);
  for (let p = 0; p < nPos; p++) for (let c = 0; c < cz; c++) {
    const v = zNhwc[p * cz + c], d = div[c], mag = v < 0 ? -v : v; let q = (mag / d) | 0;
    const r2 = (mag - q * d) * 2; if (r2 > d || (r2 === d && (q & 1) === 1)) q++;
    const s = v < 0 ? -q : q; zq[p * cz + c] = s < -clip ? -clip : s > clip ? clip : s;
  }
  const M = tables.M, half = M >>> 1, up = tables.upFactor, yh = zh * up, yw = zw * up, outCh = M * up * up;
  const part0 = new Uint8Array(yh * yw * half), part1 = new Uint8Array(yh * yw * half);
  for (let zy = 0; zy < zh; zy++) for (let zx = 0; zx < zw; zx++) {
    const zOff = (zy * zw + zx) * cz;
    for (let o = 0; o < outCh; o++) {
      let acc = 0; const wOff = o * cz; for (let c = 0; c < cz; c++) acc += zq[zOff + c] * wq[wOff + c];
      let b = (Math.imul(acc, mult[o]) + bias[o] + 512) >> 18; b = b < 0 ? 0 : b > 63 ? 63 : b;
      const sub = o & 15, cFull = o >>> 4, yy = (zy << 2) + (sub >>> 2), xx = (zx << 2) + (sub & 3), even = ((yy + xx) & 1) === 0, dst = (yy * yw + xx) * half;
      if (cFull < half) (even ? part0 : part1)[dst + cFull] = b; else (even ? part1 : part0)[dst + cFull - half] = b;
    }
  }
  return { part0, part1 };
}

export function decodePulseZAndScales(stream, qp, cz, zh, zw, tables) {
  const { metaIdx, ransBytes } = decodeMetaPriorPrefix(stream, zh, zw, qp, tables);
  const dec = new PulseRansDecoder(ransBytes), nPos = zh * zw, zNhwc = new Int16Array(nPos * cz), zNchw = new Float32Array(cz * nPos);
  const cdfs = metaIdx ? tables.metaPriorCdfs[qp] : tables.zCdfs[qp];
  for (let p = 0; p < nPos; p++) {
    const base = metaIdx ? metaIdx[p] * cz : 0, rowOff = p * cz;
    for (let c = 0; c < cz; c++) { const sym = dec.decodeOne(cdfs[base + c]); zNhwc[rowOff + c] = sym; zNchw[c * nPos + p] = sym; }
  }
  return { zNchw, ...computePulseScales(zNhwc, qp, cz, zh, zw, tables), dec };
}

export function decodePulseYPart(dec, partScales, partIdx, yh, yw, tables) {
  const M = tables.M, half = M >>> 1, hw = yh * yw, skip = tables.skipCutoff, ySym = new Float32Array(M * hw), mask = new Float32Array(M * hw);
  const cdfs = tables.yCdfs, cdfOff = (partIdx === 1 && tables.yCdfRows >= 128) ? 64 : 0;
  for (let y = 0; y < yh; y++) for (let x = 0; x < yw; x++) {
    const even = ((y + x) & 1) === 0, pix = y * yw + x, base = pix * half, cStart = ((partIdx === 0 && even) || (partIdx === 1 && !even)) ? 0 : half;
    for (let c = 0; c < half; c++) { const dst = (cStart + c) * hw + pix; mask[dst] = 1.0; const sIdx = partScales[base + c]; if (sIdx > skip) ySym[dst] = dec.decodeOne(cdfs[sIdx + cdfOff]); }
  }
  return { ySym, mask };
}

export class PulseRansEncoder {
  constructor() { this.st = 0x800000; this.rev = new Uint8Array(65536); this.len = 0; }
  _push(b) { if (this.len >= this.rev.length) { const n = new Uint8Array(this.rev.length * 2); n.set(this.rev); this.rev = n; } this.rev[this.len++] = b; }
  putBits(v) { let s = this.st; while (s >= 0x20000000) { this._push(s & 0xff); s >>>= 8; } this.st = ((s << 2) | v) >>> 0; }
  put(start, freq) { let s = this.st; const rMax = freq * 32768; while (s >= rMax) { this._push(s & 0xff); s >>>= 8; } const q = Math.floor(s / freq); this.st = (q * 65536 + (s - q * freq) + start) >>> 0; }
  encodeOne(sym, cdf) {
    let val = (sym < 0 ? -sym : sym) * 2 - (sym > 0 ? 1 : 0); const maxVal = cdf.length - 2;
    if (val >= maxVal) {
      const raw = val - maxVal; val = maxVal;
      let nb = 0; while ((raw >>> (nb * 2)) !== 0) nb++;
      const bins = []; let rem = nb; while (rem >= 3) { bins.push(3); rem -= 3; } bins.push(rem);
      for (let j = 0; j < nb; j++) bins.push((raw >>> (j * 2)) & 3);
      for (let j = bins.length - 1; j >= 0; j--) this.putBits(bins[j]);
    }
    this.put(cdf[val], cdf[val + 1] - cdf[val]);
  }
  flush() {
    const out = new Uint8Array(4 + this.len), s = this.st;
    out[0] = s & 0xff; out[1] = (s >>> 8) & 0xff; out[2] = (s >>> 16) & 0xff; out[3] = (s >>> 24) & 0xff;
    for (let i = 0; i < this.len; i++) out[4 + i] = this.rev[this.len - 1 - i];
    return out;
  }
}

export function selectMetaPriorIndexes(zNhwc, zh, zw, cz, qp, tables) {
  const nPos = zh * zw, banks = tables.bankCount, cdfs = tables.metaPriorCdfs[qp], l2 = l2Lut(), out = new Uint8Array(nPos);
  for (let p = 0; p < nPos; p++) {
    const ro = p * cz; let bestK = 0, bestC = Infinity;
    for (let k = 0; k < banks; k++) {
      let cost = 0; const kb = k * cz;
      for (let c = 0; c < cz; c++) {
        const sym = zNhwc[ro + c], cdf = cdfs[kb + c], mv = cdf.length - 2;
        let val = (sym < 0 ? -sym : sym) * 2 - (sym > 0 ? 1 : 0), bp = 0;
        if (val >= mv) { const raw = val - mv; val = mv; let nb = 0; while ((raw >>> (nb * 2)) !== 0) nb++; bp = 2 * (((nb / 3) | 0) + 1 + nb); }
        cost += bp - l2[cdf[val + 1] - cdf[val]];
      }
      if (cost < bestC) { bestC = cost; bestK = k; }
    }
    out[p] = bestK;
  }
  return out;
}

export function encodeMetaPriorPrefix(metaIdx, zh, zw, qp, tables) {
  const banks = tables.bankCount, bits = Math.ceil(Math.log2(banks)), probs = new Int32Array(tables.imProbs[qp]), shift = tables.imShift;
  const bytes = []; let cur = 0, used = 0, low = 0, high = 0xffffffff, pend = 0;
  const wBit = (b) => { cur = (cur << 1) | b; if (++used === 8) { bytes.push(cur); cur = 0; used = 0; } };
  const emit = (b) => { wBit(b); while (pend > 0) { wBit(b ^ 1); pend--; } };
  const encBit = (ctx, bit) => {
    let p = probs[ctx]; const split = (low + Math.floor((((high - low) + 1) * p) / 2048)) >>> 0;
    if (bit === 0) { high = (split - 1) >>> 0; p += (2048 - p) >> shift; } else { low = split; p -= p >> shift; }
    probs[ctx] = p < 1 ? 1 : p > 2047 ? 2047 : p;
    for (;;) {
      if (high < 0x80000000) emit(0);
      else if (low >= 0x80000000) { emit(1); low = (low - 0x80000000) >>> 0; high = (high - 0x80000000) >>> 0; }
      else if (low >= 0x40000000 && high < 0xc0000000) { pend++; low = (low - 0x40000000) >>> 0; high = (high - 0x40000000) >>> 0; }
      else break;
      low = (low << 1) >>> 0; high = ((high << 1) | 1) >>> 0;
    }
  };
  for (let h = 0; h < zh; h++) for (let w = 0, ro = h * zw; w < zw; w++) {
    const val = metaIdx[ro + w], hasL = w > 0, hasU = h > 0, left = hasL ? metaIdx[ro + w - 1] : 0, up = hasU ? metaIdx[ro - zw + w] : 0;
    let m = false;
    if (hasL) { const s = val === left ? 1 : 0; encBit(hasU && up === left ? 1 : 0, s); m = s === 1; }
    if (!m && hasU && (!hasL || left !== up)) { const s = val === up ? 1 : 0; encBit(hasL && left !== up ? 3 : 2, s); m = s === 1; }
    if (!m) for (let lv = 0, pre = 0; lv < bits; lv++) {
      const bp = bits - 1 - lv, ctx = ((hasL && ((left >>> bp) & 1)) ? 1 : 0) | ((hasU && ((up >>> bp) & 1)) ? 2 : 0), b = (val >>> bp) & 1;
      encBit(4 + (((1 << lv) - 1 + pre) * 4) + ctx, b); pre = (pre << 1) | b;
    }
  }
  pend++; emit(low < 0x40000000 ? 0 : 1); if (used > 0) bytes.push(cur << (8 - used));
  const out = new Uint8Array(12 + bytes.length), dv = new DataView(out.buffer);
  out.set([77, 80, 82, 73, 2, bits], 0); dv.setUint16(6, banks, true); dv.setUint32(8, bytes.length, true); out.set(bytes, 12); return out;
}

export async function encodePulseOi5p({ y, zHat, qDec, means0, qp, origW, origH, cz, zh, zw, cy, yh, yw, tables, runEmStep2 }) {
  const nPos = zh * zw, hw = yh * yw, half = cy >>> 1, skip = tables.skipCutoff, zNhwc = new Int16Array(nPos * cz);
  for (let p = 0; p < nPos; p++) for (let c = 0; c < cz; c++) { const v = roundEven(zHat[c * nPos + p]); zNhwc[p * cz + c] = v < -32768 ? -32768 : v > 32767 ? 32767 : v; }
  const { part0, part1 } = computePulseScales(zNhwc, qp, cz, zh, zw, tables), ySc = new Float32Array(cy * hw);
  for (let i = 0; i < ySc.length; i++) ySc[i] = y[i] / qDec[i];
  const sym0 = new Int8Array(hw * half), yHat0 = new Float32Array(cy * hw);
  for (let py = 0; py < yh; py++) for (let px = 0; px < yw; px++) {
    const pix = py * yw + px, base = pix * half, cs = ((py + px) & 1) === 0 ? 0 : half;
    for (let c = 0; c < half; c++) { const dst = (cs + c) * hw + pix, qv = part0[base + c] > skip ? clamp63(roundEven(ySc[dst] - means0[dst])) : 0; sym0[base + c] = qv; yHat0[dst] = qv + means0[dst]; }
  }
  const means1 = await runEmStep2(yHat0), sym1 = new Int8Array(hw * half), yHat = yHat0.slice();
  for (let py = 0; py < yh; py++) for (let px = 0; px < yw; px++) {
    const pix = py * yw + px, base = pix * half, cs = ((py + px) & 1) === 0 ? half : 0;
    for (let c = 0; c < half; c++) { const dst = (cs + c) * hw + pix, qv = part1[base + c] > skip ? clamp63(roundEven(ySc[dst] - means1[dst])) : 0; sym1[base + c] = qv; yHat[dst] = qv + means1[dst]; }
  }
  for (let i = 0; i < yHat.length; i++) yHat[i] *= qDec[i];
  const metaIdx = selectMetaPriorIndexes(zNhwc, zh, zw, cz, qp, tables), enc = new PulseRansEncoder(), yCdfs = tables.yCdfs, off1 = tables.yCdfRows >= 128 ? 64 : 0;
  for (let i = hw * half - 1; i >= 0; i--) if (part1[i] > skip) enc.encodeOne(sym1[i], yCdfs[part1[i] + off1]);
  for (let i = hw * half - 1; i >= 0; i--) if (part0[i] > skip) enc.encodeOne(sym0[i], yCdfs[part0[i]]);
  const mCdfs = tables.metaPriorCdfs[qp];
  for (let p = nPos - 1; p >= 0; p--) for (let c = cz - 1, base = metaIdx[p] * cz, ro = p * cz; c >= 0; c--) enc.encodeOne(zNhwc[ro + c], mCdfs[base + c]);
  const mpri = encodeMetaPriorPrefix(metaIdx, zh, zw, qp, tables), rans = enc.flush(), sLen = mpri.length + rans.length;
  const oi5p = new Uint8Array(30 + sLen), dv = new DataView(oi5p.buffer);
  oi5p.set([79, 73, 53, 80, 0, qp], 0);
  dv.setUint16(6, origH, true); dv.setUint16(8, origW, true); dv.setUint16(10, cz, true); dv.setUint16(12, zh, true); dv.setUint16(14, zw, true);
  dv.setUint16(16, cy, true); dv.setUint16(18, yh, true); dv.setUint16(20, yw, true); dv.setUint32(22, 0, true); dv.setUint32(26, sLen, true);
  oi5p.set(mpri, 30); oi5p.set(rans, 30 + mpri.length);
  return { oi5pBytes: oi5p, yHat };
}

function encodeMsgPack(val) {
  const b = [], utf8 = new TextEncoder(), f64 = new ArrayBuffer(8), fdv = new DataView(f64);
  const wr = (v) => {
    if (v == null) b.push(0xc0);
    else if (typeof v === "boolean") b.push(v ? 0xc3 : 0xc2);
    else if (typeof v === "number") {
      if (Number.isInteger(v) && v >= -2147483648 && v <= 4294967295) {
        if (v >= 0 && v <= 127) b.push(v); else if (v >= -32 && v < 0) b.push(v & 0xff);
        else if (v >= 0 && v <= 255) b.push(0xcc, v); else if (v >= 0 && v <= 65535) b.push(0xcd, v >>> 8, v & 0xff);
        else if (v >= 0) b.push(0xce, (v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff);
        else b.push(0xd2, (v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff);
      } else { fdv.setFloat64(0, v, false); b.push(0xcb); for (let i = 0; i < 8; i++) b.push(fdv.getUint8(i)); }
    } else if (typeof v === "string") {
      const s = utf8.encode(v);
      if (s.length < 32) b.push(0xa0 | s.length); else if (s.length < 256) b.push(0xd9, s.length); else b.push(0xda, s.length >>> 8, s.length & 0xff);
      for (let i = 0; i < s.length; i++) b.push(s[i]);
    } else {
      const es = Object.entries(v);
      if (es.length < 16) b.push(0x80 | es.length); else b.push(0xde, es.length >>> 8, es.length & 0xff);
      for (const [k, x] of es) { wr(k); wr(x); }
    }
  };
  wr(val); return new Uint8Array(b);
}

export function packOmniImageV5Container(oi5pBytes, { width, height, quality = 42, pulseQp = 4, origBytes = 0, origFmt = "" }) {
  const rawH = encodeMsgPack({
    route: 12, media_type: "image", route_name: "IMAGE_PHOTO", quality, w: width, h: height, fps: 0.0, sr: 0, ch: 0, dur: 0,
    orig_sz: origBytes, orig_fmt: origFmt, model: "omni-image-v5.4-e2e-pulse-rans",
    extra: { engine: "omni-image-v5", actual_engine: "OmniImage-V5.4 (Client-Side WebGPU PULSE-L, Pure-JS Zero-Drift rANS)", pure_neural_v4: true, pulse_qp: pulseQp, bpp: Number(((oi5pBytes.length * 8) / Math.max(1, width * height)).toFixed(4)), roi_bytes: 0, used_roi: false, tiled: false, edge_flags: {} },
  });
  const hdrZ = new Uint8Array(12 + rawH.length), hdv = new DataView(hdrZ.buffer), bh = (rawH.length << 3) | 1;
  hdrZ.set([0x28, 0xb5, 0x2f, 0xfd, 0xa0], 0); hdv.setUint32(5, rawH.length, true); hdrZ[9] = bh & 0xff; hdrZ[10] = (bh >>> 8) & 0xff; hdrZ[11] = (bh >>> 16) & 0xff; hdrZ.set(rawH, 12);
  const total = 11 + hdrZ.length + 8 + oi5pBytes.length + 4, out = new Uint8Array(total), dv = new DataView(out.buffer);
  out.set([79, 77, 78, 73, 1, 0, 12], 0); dv.setUint32(7, hdrZ.length, false); out.set(hdrZ, 11);
  const cOff = 11 + hdrZ.length; dv.setUint16(cOff, 1, false); out[cOff + 2] = 1; out[cOff + 3] = 0; dv.setUint32(cOff + 4, oi5pBytes.length, false); out.set(oi5pBytes, cOff + 8);
  dv.setUint32(total - 4, crc32(out.subarray(0, total - 4)), false);
  return out;
}
