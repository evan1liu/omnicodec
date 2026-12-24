/**
 * zstd_msgpack.js — Zero-Dependency Pure-JS RFC 8878 Zstandard Decompressor
 * (Raw, RLE, FSE, 1-stream & 4-stream Canonical Huffman) + MessagePack Decoder.
 */

const LL_DIST = [4,3,2,2,2,2,2,2,2,2,2,2,2,1,1,1,2,2,2,2,2,2,2,2,2,3,2,1,1,1,1,1,-1,-1,-1,-1];
const ML_DIST = [1,4,3,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1];
const OF_DIST = [1,1,1,1,1,1,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1];

const LL_BASE = new Int32Array([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,24,28,32,40,48,64,128,256,512,1024,2048,4096,8192,16384,32768,65536]);
const LL_BITS = new Uint8Array([0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,2,2,3,3,4,6,7,8,9,10,11,12,13,14,15,16]);
const ML_BASE = new Int32Array([3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,37,39,41,43,47,51,59,67,83,99,131,259,515,1027,2051,4099,8195,16387,32771,65539]);
const ML_BITS = new Uint8Array([0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,2,2,3,3,4,4,5,7,8,9,10,11,12,13,14,15,16]);

const hiBit = (v) => 31 - Math.clz32(v >>> 0);
const u32le = (b, p) => (b[p] | (b[p + 1] << 8) | (b[p + 2] << 16) | (b[p + 3] << 24)) >>> 0;

function buildFseTable(counts, accLog) {
  const size = 1 << accLog, symbols = new Uint8Array(size), numBits = new Uint8Array(size), baselines = new Uint16Array(size);
  const next = new Int32Array(counts.length);
  let hi = size - 1;
  for (let s = 0; s < counts.length; s++) {
    if (counts[s] === -1) { symbols[hi--] = s; next[s] = 1; }
    else if (counts[s] > 0) next[s] = counts[s];
  }
  const step = (size >>> 1) + (size >>> 3) + 3, mask = size - 1;
  let pos = 0;
  for (let s = 0; s < counts.length; s++) {
    for (let i = 0; i < counts[s]; i++) {
      symbols[pos] = s;
      do { pos = (pos + step) & mask; } while (pos > hi);
    }
  }
  for (let i = 0; i < size; i++) {
    const ns = next[symbols[i]]++, nb = accLog - hiBit(ns);
    numBits[i] = nb;
    baselines[i] = (ns << nb) - size;
  }
  return { accLog, symbols, numBits, baselines };
}

const rleFse = (sym) => ({ accLog: 0, symbols: Uint8Array.of(sym), numBits: Uint8Array.of(0), baselines: Uint16Array.of(0) });
const DEF_LL = buildFseTable(LL_DIST, 6), DEF_ML = buildFseTable(ML_DIST, 6), DEF_OF = buildFseTable(OF_DIST, 5);

function readFseTable(src, offset, maxSym, maxLog) {
  let bp = offset, bit = 0;
  const peek = (n) => {
    let v = 0;
    for (let i = 0; i < n; i++) {
      const idx = bp + ((bit + i) >>> 3);
      v |= (((idx < src.length ? src[idx] : 0) >>> ((bit + i) & 7)) & 1) << i;
    }
    return v;
  };
  const adv = (n) => { bit += n; bp += bit >>> 3; bit &= 7; };

  const accLog = peek(4) + 5; adv(4);
  if (accLog > maxLog) throw new Error(`Zstd FSE accLog ${accLog} > ${maxLog}`);
  let rem = (1 << accLog) + 1, thresh = 1 << accLog, nb = accLog + 1, sym = 0, prevZero = false;
  const counts = new Int32Array(maxSym + 1);
  while (rem > 1 && sym <= maxSym) {
    if (prevZero) {
      let rep = 0, f;
      do { f = peek(2); adv(2); rep += f; } while (f === 3);
      sym += rep;
      if (sym > maxSym) break;
    }
    const max = 2 * thresh - 1 - rem;
    let val = peek(nb - 1);
    if (val < max) adv(nb - 1);
    else { val = peek(nb); adv(nb); if (val >= thresh) val -= max; }
    const c = val - 1;
    counts[sym++] = c;
    rem -= c === -1 ? 1 : c;
    prevZero = c === 0;
    while (rem < thresh && thresh > 1) { nb--; thresh >>>= 1; }
  }
  if (bit !== 0) bp++;
  return { table: buildFseTable(counts.subarray(0, sym), accLog), bytesRead: bp - offset };
}

class RevBits {
  constructor(src, start, end) {
    if (end <= start || src[end - 1] === 0) throw new Error("Invalid Zstd reverse bitstream");
    this.src = src; this.start = start;
    this.idx = (end - start - 1) * 8 + hiBit(src[end - 1]);
  }
  read(n) {
    let out = 0;
    while (n > 0) {
      if (this.idx <= 0) return (out << n) >>> 0;
      this.idx--;
      out = (out << 1) | ((this.src[this.start + (this.idx >>> 3)] >>> (this.idx & 7)) & 1);
      n--;
    }
    return out >>> 0;
  }
}

function buildHuffman(weights) {
  let sum = 0;
  for (let i = 0; i < weights.length; i++) if (weights[i] > 0) sum += 1 << (weights[i] - 1);
  if (!sum) throw new Error("Zero Zstd Huffman weight sum");
  const maxBits = hiBit(sum) + 1, left = (1 << maxBits) - sum;
  if ((left & (left - 1)) !== 0) throw new Error("Invalid Zstd Huffman weights");
  const full = new Uint8Array(weights.length + 1);
  full.set(weights); full[weights.length] = hiBit(left) + 1;
  const rc = new Uint32Array(maxBits + 2), ri = new Uint32Array(maxBits + 2);
  for (const w of full) if (w > 0) rc[w]++;
  let cur = 0;
  for (let w = 1; w <= maxBits; w++) { ri[w] = cur; cur += rc[w] * (1 << (w - 1)); }
  const symbols = new Uint8Array(1 << maxBits), nbBits = new Uint8Array(1 << maxBits);
  for (let s = 0; s < full.length; s++) {
    const w = full[s]; if (!w) continue;
    const len = 1 << (w - 1), bits = maxBits + 1 - w, st = ri[w];
    symbols.fill(s, st, st + len); nbBits.fill(bits, st, st + len);
    ri[w] += len;
  }
  return { maxBits, symbols, nbBits };
}

function readHuffmanTree(src, off) {
  const hb = src[off];
  if (hb >= 128) {
    const n = hb - 127, w = new Uint8Array(n);
    let p = off + 1;
    for (let i = 0; i < n; i += 2) { const b = src[p++]; w[i] = b >>> 4; if (i + 1 < n) w[i + 1] = b & 15; }
    return { table: buildHuffman(w), bytesRead: p - off };
  }
  const { table: fse, bytesRead } = readFseTable(src, off + 1, 12, 6);
  const br = new RevBits(src, off + 1 + bytesRead, off + 1 + hb);
  let s1 = br.read(fse.accLog), s2 = br.read(fse.accLog);
  const w = [];
  for (;;) {
    w.push(fse.symbols[s1]);
    if (br.idx < fse.numBits[s1]) { w.push(fse.symbols[s2]); break; }
    s1 = fse.baselines[s1] + br.read(fse.numBits[s1]);
    w.push(fse.symbols[s2]);
    if (br.idx < fse.numBits[s2]) { w.push(fse.symbols[s1]); break; }
    s2 = fse.baselines[s2] + br.read(fse.numBits[s2]);
  }
  return { table: buildHuffman(w), bytesRead: 1 + hb };
}

function decHuffStream(src, start, end, tbl, out, o0, oLim) {
  const br = new RevBits(src, start, end), mb = tbl.maxBits, mask = (1 << mb) - 1;
  let st = br.read(mb), avail = mb, p = o0;
  while (avail > 0 && p < oLim) {
    const i = st & mask, used = tbl.nbBits[i], ref = Math.min(used, br.idx);
    out[p++] = tbl.symbols[i];
    st = ((st << used) | (ref > 0 ? br.read(ref) << (used - ref) : 0)) & mask;
    avail -= used - ref;
  }
}

function decodeLiterals(src, off, st) {
  const b0 = src[off], ltype = b0 & 3, sf = (b0 >>> 2) & 3;
  if (ltype <= 1) {
    const hdr = (sf === 0 || sf === 2) ? 1 : sf === 1 ? 2 : 3;
    const len = hdr === 1 ? b0 >>> 3 : hdr === 2 ? (b0 >>> 4) | (src[off + 1] << 4) : (b0 >>> 4) | (src[off + 1] << 4) | (src[off + 2] << 12);
    if (ltype === 0) return { lits: src.subarray(off + hdr, off + hdr + len), next: off + hdr + len };
    return { lits: new Uint8Array(len).fill(src[off + hdr]), next: off + hdr + 1 };
  }
  let regen, comp, hdr, nStr = 4;
  if (sf <= 1) {
    nStr = sf === 0 ? 1 : 4; hdr = 3;
    const v = src[off] | (src[off + 1] << 8) | (src[off + 2] << 16);
    regen = (v >>> 4) & 0x3ff; comp = (v >>> 14) & 0x3ff;
  } else if (sf === 2) {
    hdr = 4; const v = u32le(src, off);
    regen = (v >>> 4) & 0x3fff; comp = (v >>> 18) & 0x3fff;
  } else {
    hdr = 5; const lo = u32le(src, off);
    regen = (lo >>> 4) & 0x3ffff; comp = ((lo >>> 22) | (src[off + 4] << 10)) & 0x3ffff;
  }
  let dp = off + hdr; const end = dp + comp;
  if (ltype === 2) { const { table, bytesRead } = readHuffmanTree(src, dp); st.huff = table; dp += bytesRead; }
  else if (!st.huff) throw new Error("Zstd treeless literals missing Huffman table");
  const out = new Uint8Array(regen);
  if (nStr === 1) decHuffStream(src, dp, end, st.huff, out, 0, regen);
  else {
    const p1 = dp + 6, p2 = p1 + (src[dp] | (src[dp + 1] << 8)), p3 = p2 + (src[dp + 2] | (src[dp + 3] << 8)), p4 = p3 + (src[dp + 4] | (src[dp + 5] << 8));
    const c = Math.floor((regen + 3) / 4);
    decHuffStream(src, p1, p2, st.huff, out, 0, c);
    decHuffStream(src, p2, p3, st.huff, out, c, c * 2);
    decHuffStream(src, p3, p4, st.huff, out, c * 2, c * 3);
    decHuffStream(src, p4, end, st.huff, out, c * 3, regen);
  }
  return { lits: out, next: end };
}

function appendHistory(st, chunk) {
  if (st.hLen + chunk.length > st.hist.length) {
    const g = new Uint8Array(Math.max(st.hist.length * 2, st.hLen + chunk.length + 4096));
    g.set(st.hist.subarray(0, st.hLen));
    st.hist = g;
  }
  st.hist.set(chunk, st.hLen);
  st.hLen += chunk.length;
}

function decodeCompressedBlock(src, bStart, bEnd, st, chunks, totalRef) {
  const { lits, next } = decodeLiterals(src, bStart, st);
  let p = next;
  const b0 = src[p++];
  const numSeq = b0 === 0 ? 0 : b0 < 128 ? b0 : b0 < 255 ? ((b0 - 128) << 8) + src[p++] : src[p++] + (src[p++] << 8) + 0x7f00;
  if (numSeq === 0) {
    const cp = new Uint8Array(lits); appendHistory(st, cp); chunks.push(cp); totalRef.len += cp.length; return;
  }
  const mb = src[p++];
  const load = (mode, prev, def, maxS, maxL) => {
    if (mode === 0) return def;
    if (mode === 1) return rleFse(src[p++]);
    if (mode === 2) { const { table, bytesRead } = readFseTable(src, p, maxS, maxL); p += bytesRead; return table; }
    if (!prev) throw new Error("Zstd Repeat_Mode missing prior table");
    return prev;
  };
  st.ll = load((mb >>> 6) & 3, st.ll, DEF_LL, 35, 9);
  st.of = load((mb >>> 4) & 3, st.of, DEF_OF, 31, 8);
  st.ml = load((mb >>> 2) & 3, st.ml, DEF_ML, 52, 9);

  const br = new RevBits(src, p, bEnd);
  let llS = br.read(st.ll.accLog), ofS = br.read(st.of.accLog), mlS = br.read(st.ml.accLog);
  let litPos = 0; const startLen = st.hLen;

  for (let i = 0; i < numSeq; i++) {
    const ofC = st.of.symbols[ofS], mlC = st.ml.symbols[mlS], llC = st.ll.symbols[llS];
    const ofVal = (1 << ofC) + br.read(ofC);
    const mLen = ML_BASE[mlC] + br.read(ML_BITS[mlC]);
    const lLen = LL_BASE[llC] + br.read(LL_BITS[llC]);

    let off;
    if (ofVal > 3) { off = ofVal - 3; st.rep = [off, st.rep[0], st.rep[1]]; }
    else {
      const idx = ofVal - 1 + (lLen === 0 ? 1 : 0);
      if (idx === 0) off = st.rep[0];
      else if (idx === 1) { off = st.rep[1]; st.rep = [off, st.rep[0], st.rep[2]]; }
      else if (idx === 2) { off = st.rep[2]; st.rep = [off, st.rep[0], st.rep[1]]; }
      else { off = st.rep[0] - 1; if (off <= 0) throw new Error("Invalid Zstd repeat offset"); st.rep = [off, st.rep[0], st.rep[1]]; }
    }

    if (st.hLen + lLen + mLen > st.hist.length) {
      const g = new Uint8Array(Math.max(st.hist.length * 2, st.hLen + lLen + mLen + 4096));
      g.set(st.hist.subarray(0, st.hLen)); st.hist = g;
    }
    if (lLen > 0) { st.hist.set(lits.subarray(litPos, litPos + lLen), st.hLen); litPos += lLen; st.hLen += lLen; }
    let ms = st.hLen - off;
    if (ms < 0) throw new Error(`Zstd offset ${off} > history ${st.hLen}`);
    for (let m = 0; m < mLen; m++) st.hist[st.hLen++] = st.hist[ms++];
    if (i + 1 < numSeq) {
      llS = st.ll.baselines[llS] + br.read(st.ll.numBits[llS]);
      mlS = st.ml.baselines[mlS] + br.read(st.ml.numBits[mlS]);
      ofS = st.of.baselines[ofS] + br.read(st.of.numBits[ofS]);
    }
  }
  if (litPos < lits.length) appendHistory(st, lits.subarray(litPos));
  const produced = st.hist.slice(startLen, st.hLen);
  chunks.push(produced); totalRef.len += produced.length;
}

export function decompressZstd(input, maxOutputBytes = 512 * 1024 * 1024) {
  const src = input instanceof Uint8Array ? input : new Uint8Array(input);
  let pos = 0; const chunks = [], totalRef = { len: 0 };
  while (pos < src.length) {
    if (pos + 4 > src.length) throw new Error("Truncated Zstd magic");
    const magic = u32le(src, pos); pos += 4;
    if ((magic & 0xfffffff0) === 0x184d2a50) { pos += 4 + u32le(src, pos); continue; }
    if (magic !== 0xfd2fb528) throw new Error(`Invalid Zstd magic: 0x${magic.toString(16)}`);

    const fhd = src[pos++], fcsFlag = (fhd >>> 6) & 3, singleSeg = ((fhd >>> 5) & 1) !== 0, hasCsum = ((fhd >>> 2) & 1) !== 0;
    if (!singleSeg) pos++;
    pos += [0, 1, 2, 4][fhd & 3];
    const fcsSz = fcsFlag === 0 ? (singleSeg ? 1 : 0) : fcsFlag === 1 ? 2 : fcsFlag === 2 ? 4 : 8;
    const cap = fcsSz === 1 ? src[pos] : fcsSz === 2 ? (src[pos] | (src[pos + 1] << 8)) + 256 : fcsSz === 4 ? u32le(src, pos) : 4096;
    if (cap > maxOutputBytes) throw new Error(`Zstd frame exceeds maxOutputBytes (${cap} > ${maxOutputBytes})`);
    pos += fcsSz;

    const st = { huff: null, ll: null, of: null, ml: null, rep: [1, 4, 8], hist: new Uint8Array(Math.min(Math.max(cap, 4096), 8388608)), hLen: 0 };
    let last = false;
    while (!last) {
      const bh = src[pos] | (src[pos + 1] << 8) | (src[pos + 2] << 16); pos += 3;
      last = (bh & 1) !== 0; const btype = (bh >>> 1) & 3, bsz = bh >>> 3;
      if (btype === 0) { if (totalRef.len + bsz > maxOutputBytes) throw new Error("Zstd output exceeds maxOutputBytes"); const r = src.slice(pos, pos + bsz); pos += bsz; appendHistory(st, r); chunks.push(r); totalRef.len += r.length; }
      else if (btype === 1) { if (totalRef.len + bsz > maxOutputBytes) throw new Error("Zstd output exceeds maxOutputBytes"); const r = new Uint8Array(bsz).fill(src[pos++]); appendHistory(st, r); chunks.push(r); totalRef.len += r.length; }
      else if (btype === 2) { decodeCompressedBlock(src, pos, pos + bsz, st, chunks, totalRef); pos += bsz; if (totalRef.len > maxOutputBytes) throw new Error("Zstd output exceeds maxOutputBytes"); }
      else throw new Error("Reserved Zstd block type 3");
    }
    if (hasCsum) pos += 4;
  }
  const out = new Uint8Array(totalRef.len);
  let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

const UTF8 = new TextDecoder("utf-8");

export function decodeMsgPack(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let p = 0;
  const rBin = (n) => { const s = bytes.subarray(p, p + n); p += n; return s; };
  const rStr = (n) => UTF8.decode(rBin(n));
  const rArr = (n) => Array.from({ length: n }, () => rVal());
  const rMap = (n) => { const o = {}; for (let i = 0; i < n; i++) o[String(rVal())] = rVal(); return o; };
  function rVal() {
    if (p >= bytes.length) throw new Error("EOF decoding MessagePack");
    const b = bytes[p++];
    if (b <= 0x7f) return b;
    if (b >= 0xe0) return b - 256;
    if ((b & 0xe0) === 0xa0) return rStr(b & 0x1f);
    if ((b & 0xf0) === 0x90) return rArr(b & 0x0f);
    if ((b & 0xf0) === 0x80) return rMap(b & 0x0f);
    switch (b) {
      case 0xc0: return null;
      case 0xc2: return false;
      case 0xc3: return true;
      case 0xc4: return rBin(bytes[p++]);
      case 0xc5: { const n = dv.getUint16(p, false); p += 2; return rBin(n); }
      case 0xc6: { const n = dv.getUint32(p, false); p += 4; return rBin(n); }
      case 0xca: { const v = dv.getFloat32(p, false); p += 4; return v; }
      case 0xcb: { const v = dv.getFloat64(p, false); p += 8; return v; }
      case 0xcc: return bytes[p++];
      case 0xcd: { const v = dv.getUint16(p, false); p += 2; return v; }
      case 0xce: { const v = dv.getUint32(p, false); p += 4; return v; }
      case 0xcf: { const v = Number(dv.getBigUint64(p, false)); p += 8; return v; }
      case 0xd0: return dv.getInt8(p++);
      case 0xd1: { const v = dv.getInt16(p, false); p += 2; return v; }
      case 0xd2: { const v = dv.getInt32(p, false); p += 4; return v; }
      case 0xd3: { const v = Number(dv.getBigInt64(p, false)); p += 8; return v; }
      case 0xd4: case 0xd5: case 0xd6: case 0xd7: case 0xd8: { const t = dv.getInt8(p++); return { __ext: t, data: rBin(1 << (b - 0xd4)) }; }
      case 0xc7: { const n = bytes[p++]; const t = dv.getInt8(p++); return { __ext: t, data: rBin(n) }; }
      case 0xc8: { const n = dv.getUint16(p, false); p += 2; const t = dv.getInt8(p++); return { __ext: t, data: rBin(n) }; }
      case 0xc9: { const n = dv.getUint32(p, false); p += 4; const t = dv.getInt8(p++); return { __ext: t, data: rBin(n) }; }
      case 0xd9: return rStr(bytes[p++]);
      case 0xda: { const n = dv.getUint16(p, false); p += 2; return rStr(n); }
      case 0xdb: { const n = dv.getUint32(p, false); p += 4; return rStr(n); }
      case 0xdc: { const n = dv.getUint16(p, false); p += 2; return rArr(n); }
      case 0xdd: { const n = dv.getUint32(p, false); p += 4; return rArr(n); }
      case 0xde: { const n = dv.getUint16(p, false); p += 2; return rMap(n); }
      case 0xdf: { const n = dv.getUint32(p, false); p += 4; return rMap(n); }
      default: throw new Error(`Unsupported MessagePack prefix 0x${b.toString(16)}`);
    }
  }
  return rVal();
}
