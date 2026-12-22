/**
 * pulse_rans.js — Bit-Exact Pure-JS OmniImage-V5.4 (PULSE-L `OI5P`) Entropy & rANS Decoder.
 */

import { decompressZstd } from "../adapters/webgpu_player/zstd_msgpack.js";

function unpackCdfBlock(bytes, off, rows) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const lens = bytes.subarray(off, off + rows);
  off += rows;
  const cdfs = new Array(rows);
  for (let r = 0; r < rows; r++) {
    const n = lens[r], row = new Int32Array(n);
    row[0] = 0;
    for (let k = 1; k < n - 1; k++, off += 2) row[k] = dv.getUint16(off, true);
    row[n - 1] = 65536;
    cdfs[r] = row;
  }
  return { cdfs, off };
}

export function parseOmpeSidecar(zstdBytes) {
  const raw = decompressZstd(zstdBytes instanceof Uint8Array ? zstdBytes : new Uint8Array(zstdBytes));
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const magic = String.fromCharCode(raw[0], raw[1], raw[2], raw[3]), ver = dv.getUint16(4, true);
  if (magic !== "OMPE" || ver !== 1) throw new Error(`Unsupported OMPE sidecar (${magic} v${ver})`);
  const qpNum = dv.getUint16(6, true), M = dv.getUint16(8, true), zCh = dv.getUint16(10, true);
  const upFactor = dv.getUint16(12, true), inputClip = dv.getUint16(14, true);
  const bankCount = dv.getUint16(16, true), skipCutoff = dv.getUint16(18, true);
  const imShift = dv.getUint16(20, true), yCdfRows = dv.getUint16(22, true);
  let off = 24;
  const outCh = M * upFactor * upFactor;
  const readI32 = (n) => { const a = new Int32Array(n); for (let i = 0; i < n; i++, off += 4) a[i] = dv.getInt32(off, true); return a; };
  const inputDivisor = readI32(zCh);
  const weightQ = new Int8Array(raw.buffer, raw.byteOffset + off, outCh * zCh).slice(); off += outCh * zCh;
  const multiplier = readI32(outCh);
  const affineBias = Array.from({ length: qpNum }, () => readI32(outCh));
  const imLen = dv.getUint32(off, true); off += 4;
  const imProbs = Array.from({ length: qpNum }, () => {
    const a = new Uint16Array(imLen);
    for (let i = 0; i < imLen; i++, off += 2) a[i] = dv.getUint16(off, true);
    return a;
  });
  const metaPriorCdfs = [];
  for (let q = 0; q < qpNum; q++) { const b = unpackCdfBlock(raw, off, bankCount * zCh); metaPriorCdfs.push(b.cdfs); off = b.off; }
  const yBlk = unpackCdfBlock(raw, off, yCdfRows); const yCdfs = yBlk.cdfs; off = yBlk.off;
  const zRows = dv.getUint16(off, true); off += 2;
  const zCdfs = [];
  for (let q = 0; q < qpNum; q++) { const b = unpackCdfBlock(raw, off, zRows); zCdfs.push(b.cdfs); off = b.off; }
  return {
    qpNum, M, zCh, upFactor, inputClip, bankCount, skipCutoff, imShift, yCdfRows,
    inputDivisor, weightQ, multiplier, affineBias, imProbs, metaPriorCdfs, yCdfs, zCdfs,
  };
}

export function decodeMetaPriorPrefix(stream, zh, zw, qp, tables) {
  if (stream.length < 8 || stream[0] !== 77 || stream[1] !== 80 || stream[2] !== 82 || stream[3] !== 73) {
    return { metaIdx: null, ransBytes: stream };
  }
  const dv = new DataView(stream.buffer, stream.byteOffset, stream.byteLength);
  const ver = stream[4], bits = stream[5], nPos = zh * zw;
  if (ver === 1) {
    const nBytes = (nPos * bits + 7) >>> 3, raw = stream.subarray(8, 8 + nBytes), out = new Int32Array(nPos);
    for (let i = 0, bp = 0; i < nPos; i++) {
      let v = 0;
      for (let k = 0; k < bits; k++, bp++) v = (v << 1) | ((bp >>> 3) < raw.length ? ((raw[bp >>> 3] >>> (7 - (bp & 7))) & 1) : 0);
      out[i] = v;
    }
    return { metaIdx: out, ransBytes: stream.subarray(8 + nBytes) };
  }
  if (ver !== 2) throw new Error(`Unsupported MPRI version ${ver}`);
  const payLen = dv.getUint32(8, true), payload = stream.subarray(12, 12 + payLen), ransBytes = stream.subarray(12 + payLen);
  const probs = new Int32Array(tables.imProbs[qp]), shift = tables.imShift, totalBits = payload.length * 8;
  let bitPos = 0, low = 0, high = 0xffffffff, code = 0;
  const readBit = () => {
    if (bitPos >= totalBits) { bitPos++; return 0; }
    const v = (payload[bitPos >>> 3] >>> (7 - (bitPos & 7))) & 1; bitPos++; return v;
  };
  for (let i = 0; i < 32; i++) code = ((code * 2) + readBit()) >>> 0;
  const decBit = (ctx) => {
    let p = probs[ctx];
    const split = (low + Math.floor((((high - low) + 1) * p) / 2048)) >>> 0;
    const bit = code >= split ? 1 : 0;
    if (bit === 0) { high = (split - 1) >>> 0; p += (2048 - p) >> shift; } else { low = split; p -= p >> shift; }
    probs[ctx] = p < 1 ? 1 : (p > 2047 ? 2047 : p);
    for (;;) {
      if (high < 0x80000000) { /* noop */ }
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
          const bp = bits - 1 - lv, node = (1 << lv) - 1 + prefix;
          const ctx = ((hasL && ((left >>> bp) & 1)) ? 1 : 0) | ((hasU && ((up >>> bp) & 1)) ? 2 : 0);
          const b = decBit(4 + node * 4 + ctx); val |= b << bp; prefix = (prefix << 1) | b;
        }
      }
      out[rowOff + w] = val;
    }
  }
  return { metaIdx: out, ransBytes };
}

export class PulseRansDecoder {
  constructor(bytes) {
    this.buf = bytes;
    this.state = (bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24)) >>> 0;
    this.ptr = 4;
  }
  decodeOne(cdf) {
    let st = this.state, ptr = this.ptr;
    const buf = this.buf, cf = st & 0xffff;
    let lo = 0, hi = cdf.length - 1;
    while (lo + 1 < hi) { const mid = (lo + hi) >>> 1; if (cdf[mid] <= cf) lo = mid; else hi = mid; }
    let s = lo;
    const cLo = cdf[s];
    st = (Math.imul(cdf[s + 1] - cLo, st >>> 16) + cf - cLo) >>> 0;
    while (st < 0x800000) st = ((st << 8) | buf[ptr++]) >>> 0;
    const maxVal = cdf.length - 2;
    if (s === maxVal) {
      const gb = () => { const v = st & 3; st >>>= 2; if (st < 0x800000) st = ((st << 8) | buf[ptr++]) >>> 0; return v; };
      let val = gb(), nb = val;
      while (val === 3) { val = gb(); nb += val; }
      let raw = 0;
      for (let j = 0; j < nb; j++) raw |= gb() << (j * 2);
      s = raw + maxVal;
    }
    this.state = st; this.ptr = ptr;
    return (s & 1) ? ((s + 1) >> 1) : -((s + 1) >> 1);
  }
}

export function decodePulseZAndScales(stream, qp, cz, zh, zw, tables) {
  const { metaIdx, ransBytes } = decodeMetaPriorPrefix(stream, zh, zw, qp, tables);
  const dec = new PulseRansDecoder(ransBytes), nPos = zh * zw;
  const zNhwc = new Int16Array(nPos * cz), zNchw = new Float32Array(cz * nPos);
  const cdfs = metaIdx ? tables.metaPriorCdfs[qp] : tables.zCdfs[qp];
  for (let p = 0; p < nPos; p++) {
    const base = metaIdx ? metaIdx[p] * cz : 0, rowOff = p * cz;
    for (let c = 0; c < cz; c++) {
      const sym = dec.decodeOne(cdfs[base + c]);
      zNhwc[rowOff + c] = sym; zNchw[c * nPos + p] = sym;
    }
  }
  const clip = tables.inputClip, div = tables.inputDivisor, wq = tables.weightQ;
  const mult = tables.multiplier, bias = tables.affineBias[qp], zq = new Int8Array(nPos * cz);
  for (let p = 0; p < nPos; p++) {
    const r = p * cz;
    for (let c = 0; c < cz; c++) {
      const v = zNhwc[r + c], d = div[c], mag = v < 0 ? -v : v;
      let q = (mag / d) | 0;
      const r2 = (mag - q * d) * 2;
      if (r2 > d || (r2 === d && (q & 1) === 1)) q++;
      const s = v < 0 ? -q : q;
      zq[r + c] = s < -clip ? -clip : (s > clip ? clip : s);
    }
  }
  const M = tables.M, half = M >>> 1, up = tables.upFactor, yh = zh * up, yw = zw * up, outCh = M * up * up;
  const part0 = new Uint8Array(yh * yw * half), part1 = new Uint8Array(yh * yw * half);
  for (let zy = 0; zy < zh; zy++) {
    for (let zx = 0; zx < zw; zx++) {
      const zOff = (zy * zw + zx) * cz;
      for (let o = 0; o < outCh; o++) {
        let acc = 0;
        const wOff = o * cz;
        for (let c = 0; c < cz; c++) acc += zq[zOff + c] * wq[wOff + c];
        let b = (Math.imul(acc, mult[o]) + bias[o] + 512) >> 18;
        b = b < 0 ? 0 : (b > 63 ? 63 : b);
        const sub = o & 15, cFull = o >>> 4, yy = (zy << 2) + (sub >>> 2), xx = (zx << 2) + (sub & 3);
        const even = ((yy + xx) & 1) === 0, dstBase = (yy * yw + xx) * half;
        if (cFull < half) { if (even) part0[dstBase + cFull] = b; else part1[dstBase + cFull] = b; }
        else { const cr = cFull - half; if (even) part1[dstBase + cr] = b; else part0[dstBase + cr] = b; }
      }
    }
  }
  return { zNchw, part0, part1, dec };
}

export function decodePulseYPart(dec, partScales, partIdx, yh, yw, tables) {
  const M = tables.M, half = M >>> 1, hw = yh * yw, skip = tables.skipCutoff;
  const ySym = new Float32Array(M * hw), mask = new Float32Array(M * hw);
  const cdfs = tables.yCdfs, cdfOff = (partIdx === 1 && tables.yCdfRows >= 128) ? 64 : 0;
  for (let y = 0; y < yh; y++) {
    for (let x = 0; x < yw; x++) {
      const even = ((y + x) & 1) === 0, pix = y * yw + x, base = pix * half;
      const cStart = ((partIdx === 0 && even) || (partIdx === 1 && !even)) ? 0 : half;
      for (let c = 0; c < half; c++) {
        const dst = (cStart + c) * hw + pix;
        mask[dst] = 1.0;
        const sIdx = partScales[base + c];
        if (sIdx > skip) ySym[dst] = dec.decodeOne(cdfs[sIdx + cdfOff]);
      }
    }
  }
  return { ySym, mask };
}
