//! Multi-threaded Rust `constriction`/Rayon entropy & scale accelerators (`R439`).
use crate::native_ort::{rd_u16, rd_u32};
use constriction::stream::model::ContiguousCategoricalEntropyModel;
use constriction::stream::stack::DefaultAnsCoder;
use constriction::stream::Decode;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use tauri::ipc::{InvokeBody, Request, Response};

static OVY5_DEC_MAP: OnceLock<Mutex<HashMap<u32, Ovy5Decoder>>> = OnceLock::new();
static OVY5_NEXT_ID: AtomicU32 = AtomicU32::new(1);
static PGV5_CDFS: OnceLock<Vec<ContiguousCategoricalEntropyModel<u32, Vec<u32>, 24>>> = OnceLock::new();
const PGV5_MIN: f64 = 0.11;
const PGV5_MAX: f64 = 16.0;
const PGV5_STEP: f64 = 7.0 / 2048.0;
const PGV5_FREE_W: f64 = ((1u32 << 24) - 255) as f64;

#[inline]
fn pgv5_phase(k: u8) -> f64 { let ki = k as i32; (if ki == 0 { 0 } else if (ki & 1) != 0 { (ki + 1) >> 1 } else { -(ki >> 1) }) as f64 * PGV5_STEP }

fn pgv5_cdfs() -> &'static [ContiguousCategoricalEntropyModel<u32, Vec<u32>, 24>] {
    PGV5_CDFS.get_or_init(|| {
        let (lmin, lspan) = (PGV5_MIN.ln(), PGV5_MAX.ln() - PGV5_MIN.ln());
        (0..64).map(|b| {
            let (sig, mut raw, mut wi, mut sm, mut wsum) = ((lmin + (b as f64) * lspan / 63.0).exp(), [0.0f64; 255], [0.0f64; 255], 0.0, 0.0);
            let inv2s2 = 0.5 / (sig * sig);
            for s in -127i32..=127 {
                let (a, mut acc) = (s.unsigned_abs() as f64, 0.0f64);
                for j in 0..32 { let x = a + ((j as f64 + 0.5) / 32.0 - 0.5); let t = x * x * inv2s2; if t < 700.0 { acc += (-t).exp(); } }
                raw[(s + 127) as usize] = acc; sm += acc;
            }
            for i in 0..255 { let v = ((raw[i] / sm) * PGV5_FREE_W + 0.5).floor(); wi[i] = v; wsum += v; }
            wi[127] += PGV5_FREE_W - wsum;
            ContiguousCategoricalEntropyModel::from_floating_point_probabilities_fast(&wi, None).expect("pgv5 cdf")
        }).collect()
    })
}

pub fn compute_pulse_scales_rs(z_nhwc: &[i16], cz: usize, zh: usize, zw: usize, m: usize, up: usize, clip: i32, div: &[i32], wq_t: &[i8], mult: &[i32], bias: &[i32]) -> (Vec<u8>, Vec<u8>) {
    let (n_pos, half, yh, yw, out_ch) = (zh * zw, m / 2, zh * up, zw * up, m * up * up);
    let mut zq = vec![0i8; n_pos * cz];
    for p in 0..n_pos {
        for c in 0..cz {
            let v = z_nhwc[p * cz + c] as i32; if v == 0 { continue; }
            let (d, mag) = (div[c], v.abs()); let mut q = mag / d; let r2 = (mag - q * d) << 1;
            if r2 > d || (r2 == d && (q & 1) == 1) { q += 1; }
            zq[p * cz + c] = (if v < 0 { -q } else { q }).clamp(-clip, clip) as i8;
        }
    }
    let (yw_h, row_sz) = (yw * half, up * yw * half);
    let (mut p0, mut p1) = (vec![0u8; yh * yw_h], vec![0u8; yh * yw_h]);
    p0.par_chunks_mut(row_sz).zip(p1.par_chunks_mut(row_sz)).enumerate().for_each(|(zy, (p0r, p1r))| {
        let mut acc = vec![0i32; out_ch];
        for zx in 0..zw {
            let (z_off, x_base) = ((zy * zw + zx) * cz, (zx << 2) * half);
            acc.fill(0);
            for c in 0..cz { let zv = zq[z_off + c] as i32; if zv == 0 { continue; } let w_row = &wq_t[c * out_ch..(c + 1) * out_ch]; for o in 0..out_ch { acc[o] += zv * (w_row[o] as i32); } }
            for o in 0..out_ch {
                let b = ((acc[o].wrapping_mul(mult[o]).wrapping_add(bias[o]).wrapping_add(512)) >> 18).clamp(0, 63) as u8;
                let (sub, c_full) = (o & 15, o >> 4); let (dy, dx) = (sub >> 2, sub & 3);
                let (dst, even) = (dy * yw_h + x_base + dx * half, ((dy + dx) & 1) == 0);
                if c_full < half { (if even { &mut *p0r } else { &mut *p1r })[dst + c_full] = b; } else { (if even { &mut *p1r } else { &mut *p0r })[dst + c_full - half] = b; }
            }
        }
    });
    (p0, p1)
}

#[tauri::command]
pub async fn fast_pulse_scales(request: Request<'_>) -> Result<Response, String> {
    let body = match request.body() { InvokeBody::Raw(b) => b.clone(), InvokeBody::Json(_) => return Err("Expected raw body".into()) };
    let out = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
        let mut o = 0usize;
        let (cz, zh, zw, m, up, clip) = (rd_u16(&body, &mut o)? as usize, rd_u16(&body, &mut o)? as usize, rd_u16(&body, &mut o)? as usize, rd_u16(&body, &mut o)? as usize, rd_u16(&body, &mut o)? as usize, rd_u16(&body, &mut o)? as i32);
        let out_ch = m * up * up;
        let z_nhwc: Vec<i16> = body.get(o..o + zh * zw * cz * 2).ok_or("eof z")?.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect(); o += zh * zw * cz * 2;
        let div: Vec<i32> = body.get(o..o + cz * 4).ok_or("eof d")?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(); o += cz * 4;
        let wq_t: Vec<i8> = body.get(o..o + cz * out_ch).ok_or("eof w")?.iter().map(|&b| b as i8).collect(); o += cz * out_ch;
        let mult: Vec<i32> = body.get(o..o + out_ch * 4).ok_or("eof m")?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(); o += out_ch * 4;
        let bias: Vec<i32> = body.get(o..o + out_ch * 4).ok_or("eof b")?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let (mut p0, p1) = compute_pulse_scales_rs(&z_nhwc, cz, zh, zw, m, up, clip, &div, &wq_t, &mult, &bias);
        p0.extend_from_slice(&p1); Ok(p0)
    }).await.map_err(|e| e.to_string())??;
    Ok(Response::new(out))
}

pub fn encode_ovy5_rs(y_all: &[i32], s_all: &[f32], n_steps: usize, gs: usize, margin: f64) -> Result<Vec<u8>, String> {
    let (n, sl, me6) = (y_all.len(), y_all.len() / n_steps.max(1), (margin * 1e6).round().clamp(0.0, 65535.0) as u16);
    if n == 0 || y_all.iter().all(|&v| v == 0) {
        let mut o = vec![0u8; 26]; o[0..4].copy_from_slice(b"OVY5"); o[4] = 64; o[5] = (n_steps as u8) | 0x10;
        o[6..8].copy_from_slice(&(gs as u16).to_be_bytes()); o[8..10].copy_from_slice(&me6.to_be_bytes()); o[10..14].copy_from_slice(&(n as u32).to_be_bytes()); return Ok(o);
    }
    let (lmin, inv_span, low_skip, ng) = (PGV5_MIN.ln(), 63.0 / (PGV5_MAX.ln() - PGV5_MIN.ln()), (0.5 - margin).max(0.0), n.div_ceil(gs));
    let u: Vec<f64> = s_all.par_iter().map(|&s| ((s as f64).clamp(PGV5_MIN, PGV5_MAX).ln() - lmin) * inv_span).collect();
    let grp: Vec<(u8, Vec<u8>, Vec<(u32, u8)>)> = (0..ng).into_par_iter().map(|g| {
        let (i0, i1) = (g * gs, ((g + 1) * gs).min(n));
        let act: Vec<f64> = u[i0..i1].iter().copied().filter(|&v| v > low_skip).collect();
        let (mut pk, mut ok) = (0u8, act.is_empty());
        if !ok { for k in 0u8..=255 { let phi = pgv5_phase(k); if act.iter().all(|&ui| { let v = ui + phi; ((v - v.floor()) - 0.5).abs() >= margin }) { pk = k; ok = true; break; } } }
        let (phi, mut gb, mut ov) = (pgv5_phase(pk), Vec::with_capacity(i1 - i0), Vec::new());
        for i in i0..i1 { let v = u[i] + phi; let b = (v + 0.5).floor().clamp(0.0, 63.0) as u8; gb.push(b); if !ok && ((v - v.floor()) - 0.5).abs() < margin { ov.push((i as u32, b)); } }
        (pk, gb, ov)
    }).collect();
    let (mut phases, mut bins, mut ov_idx, mut ov_bins) = (Vec::with_capacity(ng), Vec::with_capacity(n), Vec::new(), Vec::new());
    for (pk, gb, ov) in grp { phases.push(pk); bins.extend_from_slice(&gb); for (i, b) in ov { ov_idx.push(i); ov_bins.push(b); } }
    let (cdfs, mut coder) = (pgv5_cdfs(), DefaultAnsCoder::new());
    let (mut counts, mut offsets, mut cur, mut sorted) = ([0usize; 64], [0usize; 64], [0usize; 64], vec![0usize; sl]);
    for si in (0..n_steps).rev() {
        let b_off = si * sl; counts.fill(0); for i in 0..sl { counts[bins[b_off + i] as usize] += 1; }
        let mut tot = 0; for b in 0..64 { offsets[b] = tot; cur[b] = tot; tot += counts[b]; }
        for i in 0..sl { let b = bins[b_off + i] as usize; sorted[cur[b]] = (y_all[b_off + i].clamp(-127, 127) + 127) as usize; cur[b] += 1; }
        for b in (0..64).rev() { if counts[b] > 0 { coder.encode_iid_symbols_reverse(sorted[offsets[b]..offsets[b] + counts[b]].iter().copied(), &cdfs[b]).map_err(|e| format!("ovy5: {e:?}"))?; } }
    }
    let ph_z = zstd::bulk::compress(&phases, 1).map_err(|e| e.to_string())?;
    let ov_z = if ov_idx.is_empty() { Vec::new() } else {
        let (mut r, mut prev) = (Vec::with_capacity(ov_idx.len() * 5), 0u32);
        for &idx in &ov_idx { r.extend_from_slice(&idx.wrapping_sub(prev).to_le_bytes()); prev = idx; }
        r.extend_from_slice(&ov_bins); zstd::bulk::compress(&r, 1).map_err(|e| e.to_string())?
    };
    let words = coder.into_compressed().map_err(|e| format!("ovy5 flush: {e:?}"))?;
    let mut out = Vec::with_capacity(26 + ph_z.len() + ov_z.len() + words.len() * 4);
    out.extend_from_slice(b"OVY5"); out.push(64); out.push(n_steps as u8);
    out.extend_from_slice(&(gs as u16).to_be_bytes()); out.extend_from_slice(&me6.to_be_bytes()); out.extend_from_slice(&(n as u32).to_be_bytes());
    out.extend_from_slice(&(ph_z.len() as u32).to_be_bytes()); out.extend_from_slice(&(ov_idx.len() as u32).to_be_bytes()); out.extend_from_slice(&(ov_z.len() as u32).to_be_bytes());
    out.extend_from_slice(&ph_z); out.extend_from_slice(&ov_z);
    for w in words { out.extend_from_slice(&w.to_le_bytes()); }
    Ok(out)
}

pub struct Ovy5Decoder { all_zero: bool, gs: usize, n_elems: usize, pos: usize, phases: Vec<u8>, ov_idx: Vec<u32>, ov_bins: Vec<u8>, coder: Option<DefaultAnsCoder> }
impl Ovy5Decoder {
    pub fn open(b: &[u8]) -> Result<Self, String> {
        if b.len() < 26 || &b[0..4] != b"OVY5" || b[4] != 64 { return Err("Invalid OVY5".into()); }
        let (all_zero, gs, n_elems) = ((b[5] & 0x10) != 0, u16::from_be_bytes([b[6], b[7]]) as usize, u32::from_be_bytes([b[10], b[11], b[12], b[13]]) as usize);
        let (ph_len, ov_cnt, ov_len) = (u32::from_be_bytes([b[14], b[15], b[16], b[17]]) as usize, u32::from_be_bytes([b[18], b[19], b[20], b[21]]) as usize, u32::from_be_bytes([b[22], b[23], b[24], b[25]]) as usize);
        if all_zero || n_elems == 0 { return Ok(Self { all_zero: true, gs, n_elems, pos: 0, phases: vec![], ov_idx: vec![], ov_bins: vec![], coder: None }); }
        let phases = zstd::stream::decode_all(&b[26..26 + ph_len]).map_err(|e| e.to_string())?;
        let (mut ov_idx, mut ov_bins) = (Vec::with_capacity(ov_cnt), Vec::with_capacity(ov_cnt));
        if ov_cnt > 0 {
            let ov_raw = zstd::stream::decode_all(&b[26 + ph_len..26 + ph_len + ov_len]).map_err(|e| e.to_string())?;
            let mut acc = 0u32; for i in 0..ov_cnt { acc = acc.wrapping_add(u32::from_le_bytes(ov_raw[i * 4..i * 4 + 4].try_into().unwrap())); ov_idx.push(acc); }
            ov_bins.extend_from_slice(&ov_raw[ov_cnt * 4..ov_cnt * 5]);
        }
        let words: Vec<u32> = b[26 + ph_len + ov_len..].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(Self { all_zero: false, gs, n_elems, pos: 0, phases, ov_idx, ov_bins, coder: Some(DefaultAnsCoder::from_compressed(words).map_err(|e| format!("{e:?}"))?) })
    }
    pub fn decode_step(&mut self, scales: &[f32]) -> Result<Vec<f32>, String> {
        let n = scales.len(); if self.pos + n > self.n_elems { return Err("OVY5 overflow".into()); }
        let mut out = vec![0.0f32; n];
        if self.all_zero || n == 0 || self.coder.is_none() { self.pos += n; return Ok(out); }
        let (lmin, inv_span, p0, mut bins) = (PGV5_MIN.ln(), 63.0 / (PGV5_MAX.ln() - PGV5_MIN.ln()), self.pos, vec![0u8; n]);
        let mut i = 0;
        while i < n { let (g, i1) = ((p0 + i) / self.gs, (i + self.gs - ((p0 + i) % self.gs)).min(n)); let phi_h = pgv5_phase(self.phases[g]) + 0.5; for j in i..i1 { bins[j] = (((scales[j] as f64).clamp(PGV5_MIN, PGV5_MAX).ln() - lmin) * inv_span + phi_h).floor().clamp(0.0, 63.0) as u8; } i = i1; }
        if !self.ov_idx.is_empty() { let mut lo = self.ov_idx.partition_point(|&x| (x as usize) < p0); while lo < self.ov_idx.len() && (self.ov_idx[lo] as usize) < p0 + n { bins[self.ov_idx[lo] as usize - p0] = self.ov_bins[lo]; lo += 1; } }
        self.pos += n;
        let (mut counts, mut offsets, mut decoded) = ([0usize; 64], [0usize; 64], vec![0i32; n]);
        for &b in &bins { counts[b as usize] += 1; }
        let mut tot = 0; for b in 0..64 { offsets[b] = tot; tot += counts[b]; }
        let (cdfs, coder) = (pgv5_cdfs(), self.coder.as_mut().unwrap());
        for b in 0..64 { for j in 0..counts[b] { decoded[offsets[b] + j] = coder.decode_symbol(&cdfs[b]).map_err(|e| format!("{e:?}"))? as i32 - 127; } }
        for j in 0..n { let b = bins[j] as usize; out[j] = decoded[offsets[b]] as f32; offsets[b] += 1; }
        Ok(out)
    }
}

#[tauri::command]
pub async fn fast_ovy5_encode(request: Request<'_>) -> Result<Response, String> {
    let body = match request.body() { InvokeBody::Raw(b) => b.clone(), InvokeBody::Json(_) => return Err("Expected raw body".into()) };
    let out = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
        let mut o = 5usize; let (st, gs, me6, sl) = (body[0] as usize, u16::from_le_bytes([body[1], body[2]]) as usize, u16::from_le_bytes([body[3], body[4]]) as f64 / 1e6, rd_u32(&body, &mut o)? as usize);
        let n = st * sl;
        let y_all: Vec<i32> = body.get(o..o + n * 4).ok_or("eof y")?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(); o += n * 4;
        let s_all: Vec<f32> = body.get(o..o + n * 4).ok_or("eof s")?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        encode_ovy5_rs(&y_all, &s_all, st, gs, me6)
    }).await.map_err(|e| e.to_string())??;
    Ok(Response::new(out))
}

#[tauri::command]
pub fn fast_ovy5_open(request: Request<'_>) -> Result<u32, String> {
    let body = match request.body() { InvokeBody::Raw(b) => b.as_slice(), InvokeBody::Json(_) => return Err("Expected raw body".into()) };
    let id = OVY5_NEXT_ID.fetch_add(1, Ordering::Relaxed);
    OVY5_DEC_MAP.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| "lock")?.insert(id, Ovy5Decoder::open(body)?);
    Ok(id)
}

#[tauri::command]
pub fn fast_ovy5_step(request: Request<'_>) -> Result<Response, String> {
    let body = match request.body() { InvokeBody::Raw(b) => b.as_slice(), InvokeBody::Json(_) => return Err("Expected raw body".into()) };
    let mut o = 0usize; let id = rd_u32(body, &mut o)?;
    let scales: Vec<f32> = body[o..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut guard = OVY5_DEC_MAP.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| "lock")?;
    let dec = guard.get_mut(&id).ok_or("missing ovy5 handle")?;
    let res = dec.decode_step(&scales)?; if dec.pos >= dec.n_elems { guard.remove(&id); }
    let mut out = Vec::with_capacity(res.len() * 4); for v in res { out.extend_from_slice(&v.to_le_bytes()); }
    Ok(Response::new(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ovy5_and_pulse_scales_rust_roundtrip() {
        let (st, sl) = (4, 1024);
        let y: Vec<i32> = (0..st * sl).map(|i| if i % 5 == 0 { ((i as i32 * 7) % 11) - 5 } else { 0 }).collect();
        let s: Vec<f32> = (0..st * sl).map(|i| 0.12 + ((i % 64) as f32) * 0.08).collect();
        let mut dec = Ovy5Decoder::open(&encode_ovy5_rs(&y, &s, st, 512, 0.002).unwrap()).unwrap();
        for k in 0..st { let got = dec.decode_step(&s[k * sl..(k + 1) * sl]).unwrap(); for i in 0..sl { assert_eq!(got[i] as i32, y[k * sl + i]); } }
        let (cz, zh, zw, m, up) = (8, 2, 2, 4, 4);
        let out_ch = m * up * up;
        let (p0, p1) = compute_pulse_scales_rs(&vec![1i16; zh * zw * cz], cz, zh, zw, m, up, 15, &vec![1; cz], &vec![2i8; cz * out_ch], &vec![1024; out_ch], &vec![50000; out_ch]);
        assert_eq!((p0.len(), p1.len()), (zh * up * zw * up * (m / 2), zh * up * zw * up * (m / 2)));
    }
}
