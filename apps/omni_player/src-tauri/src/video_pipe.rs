//! Zero-copy in-Rust OmniVideo-V5.4 chunk pipeline: keeps temporal memory in Rust RAM,
//! runs OVY5 rANS in-process, and converts RGB frames to RGBA8 in parallel via Rayon (`R439`, `R553`).
use crate::fast_codec::Ovy5Decoder;
use crate::native_ort::{get_session, raw_to_f32_vec, rd_str, rd_u16, rd_u32};
use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tauri::ipc::{InvokeBody, Request, Response};

static VIDEO_GOPS: OnceLock<Mutex<HashMap<u32, VideoGopState>>> = OnceLock::new();
static VIDEO_GOP_NEXT_ID: AtomicU32 = AtomicU32::new(1);
static COLOR_LUTS: OnceLock<ColorLuts> = OnceLock::new();
struct VideoGopState { s: [Arc<Mutex<Session>>; 8], mem: Vec<f32>, mem_dims: [usize; 4] }
struct ColorLuts { hlg: [f32; 4096], pq: [f32; 4096], srgb: [f32; 4096], to_u8: [u8; 4096] }

fn color_luts() -> &'static ColorLuts {
    COLOR_LUTS.get_or_init(|| {
        let (mut hlg, mut pq, mut srgb, mut to_u8) = ([0.0f32; 4096], [0.0f32; 4096], [0.0f32; 4096], [0u8; 4096]);
        let (a, b, c, m1, m2, c1, c2, c3) = (0.17883277f64, 0.28466892f64, 0.55991073f64, 0.1593017578125f64, 78.84375f64, 0.8359375f64, 18.8515625f64, 18.6875f64);
        for i in 0..4096 {
            let e = (i as f64) / 4095.0;
            hlg[i] = (if e <= 0.5 { (e * e) / 3.0 } else { (((e - c) / a).exp() + b) / 12.0 }) as f32;
            let p = e.powf(1.0 / m2);
            pq[i] = (((p - c1).max(0.0) / (c2 - c3 * p).max(1e-7)).powf(1.0 / m1) * (10000.0 / 203.0)) as f32;
            srgb[i] = (if e <= 0.04045 { e / 12.92 } else { ((e + 0.055) / 1.055).powf(2.4) }) as f32;
            let enc = if e <= 0.0031308 { 12.92 * e } else { 1.055 * e.powf(1.0 / 2.4) - 0.055 };
            to_u8[i] = (enc * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        ColorLuts { hlg, pq, srgb, to_u8 }
    })
}

#[inline] fn lut_idx(v: f32) -> usize { if v <= 0.0 { 0 } else if v >= 1.0 { 4095 } else { (v * 4095.0 + 0.5) as usize } }
#[inline] fn display_rgb_to_srgb_u8(r0: f32, g0: f32, b0: f32, mode: u8, l: &ColorLuts) -> [u8; 3] {
    let lut = match mode { 1 => &l.hlg, 2 => &l.pq, _ => &l.srgb };
    let (mut lr, mut lg, mut lb) = (lut[lut_idx(r0)], lut[lut_idx(g0)], lut[lut_idx(b0)]);
    if mode == 1 {
        let ys = (0.2627 * lr + 0.6780 * lg + 0.0593 * lb).max(1e-7);
        let sc = ys.powf(0.2) * 3.6; let yd = ys * sc; let tm = sc * (1.0 + yd / 12.96) / (1.0 + yd);
        lr *= tm; lg *= tm; lb *= tm;
    } else if mode == 2 {
        let yd = (0.2627 * lr + 0.6780 * lg + 0.0593 * lb).max(1e-7);
        let tm = (1.0 + yd / 24.265) / (1.0 + yd);
        lr *= tm; lg *= tm; lb *= tm;
    }
    let (mut sr, mut sg, mut sb) = if mode == 4 {
        (1.2249401 * lr - 0.2249401 * lg, -0.0420569 * lr + 1.0420569 * lg, -0.0196376 * lr - 0.0786361 * lg + 1.0982737 * lb)
    } else {
        (1.6604910 * lr - 0.5876411 * lg - 0.0728499 * lb, -0.1245505 * lr + 1.1328999 * lg - 0.0083494 * lb, -0.0181508 * lr - 0.1005789 * lg + 1.1187297 * lb)
    };
    let mn = sr.min(sg).min(sb);
    if mn < 0.0 {
        let y7 = (0.2126 * sr + 0.7152 * sg + 0.0722 * sb).clamp(0.0, 1.0);
        let a = y7 / (y7 - mn).max(1e-6);
        sr = y7 + a * (sr - y7); sg = y7 + a * (sg - y7); sb = y7 + a * (sb - y7);
    }
    [l.to_u8[lut_idx(sr)], l.to_u8[lut_idx(sg)], l.to_u8[lut_idx(sb)]]
}

fn ex4(v: &ort::value::DynValue) -> Result<(Vec<f32>, [usize; 4]), String> {
    let (sh, d) = v.try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
    Ok((d.to_vec(), [sh[0] as usize, sh[1] as usize, sh[2] as usize, sh[3] as usize]))
}
fn tf32(dims: [usize; 4], data: Vec<f32>) -> Result<Tensor<f32>, String> { Tensor::from_array((dims, data)).map_err(|e| e.to_string()) }
fn build_masks_4x(yh: usize, yw: usize) -> [Vec<usize>; 4] {
    let (hw, xs) = (yh * yw, [0usize, 3, 2, 1]);
    std::array::from_fn(|si| {
        let mut idx = Vec::with_capacity(64 * hw);
        for c in 0..256 { let p = xs[si] ^ (c >> 6); for y in (p >> 1..yh).step_by(2) { for x in (p & 1..yw).step_by(2) { idx.push(c * hw + y * yw + x); } } }
        idx
    })
}

fn open_gop(b: &[u8]) -> Result<u32, String> {
    let mut o = 0usize;
    let mut keys = Vec::with_capacity(8);
    for _ in 0..8 { keys.push(get_session(rd_str(b, &mut o)?)?); }
    let s: [Arc<Mutex<Session>>; 8] = keys.try_into().map_err(|_| "8 keys")?;
    let (h8, w8, rl) = (rd_u32(b, &mut o)? as usize, rd_u32(b, &mut o)? as usize, rd_u32(b, &mut o)? as usize);
    let rf = raw_to_f32_vec(b.get(o..o + rl).ok_or("eof rf")?)?;
    let (mem, mem_dims) = ex4(&s[0].lock().map_err(|_| "lock")?.run(ort::inputs!["ref_feature" => tf32([1, 192, h8, w8], rf)?]).map_err(|e| format!("mem_init: {e}"))?["memory"])?;
    let id = VIDEO_GOP_NEXT_ID.fetch_add(1, Ordering::Relaxed);
    VIDEO_GOPS.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| "lock")?.insert(id, VideoGopState { s, mem, mem_dims });
    Ok(id)
}

fn decode_chunk(b: &[u8]) -> Result<Vec<u8>, String> {
    let mut o = 0usize;
    let (gid, oh, ow) = (rd_u32(b, &mut o)?, rd_u16(b, &mut o)? as usize, rd_u16(b, &mut o)? as usize);
    let flags = *b.get(o + 3).ok_or("eof")?;
    let (qp, valid, reset, skip_mem, color_mode) = (*b.get(o).ok_or("eof")? as i64, *b.get(o + 1).ok_or("eof")? as usize, *b.get(o + 2).ok_or("eof")? != 0, (flags & 1) != 0, (flags >> 1) & 0x7); o += 4;
    let (yh, yw, zh, zw, zl) = (rd_u32(b, &mut o)? as usize, rd_u32(b, &mut o)? as usize, rd_u32(b, &mut o)? as usize, rd_u32(b, &mut o)? as usize, rd_u32(b, &mut o)? as usize);
    let z_hat = raw_to_f32_vec(b.get(o..o + zl).ok_or("eof z")?)?; o += zl;
    let yl = rd_u32(b, &mut o)? as usize;
    let y_bytes = b.get(o..o + yl).ok_or("eof y")?;
    let mut st = VIDEO_GOPS.get().ok_or("gop uninit")?.lock().map_err(|_| "lock")?.remove(&gid).ok_or("missing gop")?;
    let res = (|| -> Result<Vec<u8>, String> {
        let (masks, mut v5) = (build_masks_4x(yh, yw), Ovy5Decoder::open(y_bytes)?);
        let (qd, s0, m0, cp, cp_d, ctx, ctx_d) = {
            let mut s = st.s[3].lock().map_err(|_| "lock")?;
            let out = s.run(ort::inputs!["z_hat" => tf32([1, 128, zh, zw], z_hat)?, "memory" => tf32(st.mem_dims, st.mem.clone())?, "qp" => Tensor::from_array(([1usize], vec![qp])).map_err(|e| e.to_string())?]).map_err(|e| format!("prior_v5_common: {e}"))?;
            let ((cp, cp_d), (ctx, ctx_d)) = (ex4(&out["cp_red"])?, ex4(&out["ctx"])?);
            (ex4(&out["q_dec"])?.0, ex4(&out["scales_0"])?.0, ex4(&out["means_0"])?.0, cp, cp_d, ctx, ctx_d)
        };
        let (mut ysf, mut sk) = (vec![0.0f32; 256 * yh * yw], Vec::with_capacity(masks[0].len()));
        sk.extend(masks[0].iter().map(|&i| s0[i]));
        for (&i, &r) in masks[0].iter().zip(v5.decode_step(&sk)?.iter()) { ysf[i] = r + m0[i]; }
        for si in 0..3usize {
            let (hv, hd) = ex4(&st.s[4 + si].lock().map_err(|_| "lock")?.run(ort::inputs!["y_so_far" => tf32([1, 256, yh, yw], ysf.clone())?, "cp_red" => tf32(cp_d, cp.clone())?]).map_err(|e| format!("adaptor_{}: {e}", si + 1))?["h"])?;
            let (sc, mn) = { let mut s = st.s[7].lock().map_err(|_| "lock")?; let o = s.run(ort::inputs!["h" => tf32(hd, hv)?]).map_err(|e| format!("spatial: {e}"))?; (ex4(&o["scales_k"])?.0, ex4(&o["means_k"])?.0) };
            sk.clear(); sk.extend(masks[si + 1].iter().map(|&i| sc[i]));
            for (&i, &r) in masks[si + 1].iter().zip(v5.decode_step(&sk)?.iter()) { ysf[i] = r + mn[i]; }
        }
        ysf.par_iter_mut().zip(qd.par_iter()).for_each(|(y, &q)| *y *= q);
        let (rgba, fnxt, fd) = {
            let mut s = st.s[2].lock().map_err(|_| "lock")?;
            let out = s.run(ort::inputs!["y_hat" => tf32([1, 256, yh, yw], ysf)?, "ctx" => tf32(ctx_d, ctx)?, "qp" => Tensor::from_array(([1usize], vec![qp])).map_err(|e| e.to_string())?]).map_err(|e| format!("decoder: {e}"))?;
            let (fs, f_data) = out["frames_rgb"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let (nf, fh, fw) = (valid.min(fs[1] as usize), fs[3] as usize, fs[4] as usize);
            let (fpl, fb) = (fh * fw, oh * ow * 4);
            let mut rgba = vec![0u8; 4 + nf * fb];
            rgba[0..4].copy_from_slice(&(nf as u32).to_le_bytes());
            let luts = if color_mode != 0 { Some(color_luts()) } else { None };
            rgba[4..].par_chunks_mut(fb).enumerate().for_each(|(fi, dst)| {
                let (base, p2) = (fi * 3 * fpl, fpl * 2);
                if let Some(l) = luts {
                    for y in 0..oh { let (sr, dr) = (base + y * fw, y * ow * 4); for x in 0..ow { let (k, d) = (sr + x, dr + (x << 2)); let rgb = display_rgb_to_srgb_u8(f_data[k], f_data[k + fpl], f_data[k + p2], color_mode, l); dst[d] = rgb[0]; dst[d + 1] = rgb[1]; dst[d + 2] = rgb[2]; dst[d + 3] = 255; } }
                } else {
                    let c = |v: f32| if v <= 0.0 { 0 } else if v >= 1.0 { 255 } else { (v * 255.0 + 0.5) as u8 };
                    for y in 0..oh { let (sr, dr) = (base + y * fw, y * ow * 4); for x in 0..ow { let (k, d) = (sr + x, dr + (x << 2)); dst[d] = c(f_data[k]); dst[d + 1] = c(f_data[k + fpl]); dst[d + 2] = c(f_data[k + p2]); dst[d + 3] = 255; } }
                }
            });
            let (nv, nd) = if skip_mem { (Vec::new(), [0; 4]) } else { ex4(&out[if reset { "reset_feature" } else { "next_feature" }])? };
            (rgba, nv, nd)
        };
        if !skip_mem {
            let (nm, nd) = if reset {
                ex4(&st.s[0].lock().map_err(|_| "lock")?.run(ort::inputs!["ref_feature" => tf32(fd, fnxt)?]).map_err(|e| format!("mem_reset: {e}"))?["memory"])?
            } else {
                ex4(&st.s[1].lock().map_err(|_| "lock")?.run(ort::inputs!["memory" => tf32(st.mem_dims, std::mem::take(&mut st.mem))?, "ref_feature" => tf32(fd, fnxt)?]).map_err(|e| format!("mem_step: {e}"))?["next_memory"])?
            };
            st.mem = nm; st.mem_dims = nd;
        }
        Ok(rgba)
    })();
    if let Ok(mut g) = VIDEO_GOPS.get_or_init(|| Mutex::new(HashMap::new())).lock() { g.insert(gid, st); }
    res
}

#[tauri::command]
pub async fn native_video_gop_open(request: Request<'_>) -> Result<u32, String> { let b = match request.body() { InvokeBody::Raw(b) => b.clone(), InvokeBody::Json(_) => return Err("Expected raw body".into()) }; tokio::task::spawn_blocking(move || open_gop(&b)).await.map_err(|e| e.to_string())? }
#[tauri::command]
pub async fn native_video_chunk_decode(request: Request<'_>) -> Result<Response, String> { let b = match request.body() { InvokeBody::Raw(b) => b.clone(), InvokeBody::Json(_) => return Err("Expected raw body".into()) }; Ok(Response::new(tokio::task::spawn_blocking(move || decode_chunk(&b)).await.map_err(|e| e.to_string())??)) }
#[tauri::command]
pub fn native_video_gop_close(gop_id: u32) -> Result<(), String> { if let Some(m) = VIDEO_GOPS.get() { if let Ok(mut g) = m.lock() { g.remove(&gop_id); } } Ok(()) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dcvc_masks_4x_cover_all_elements_disjointly() {
        let masks = build_masks_4x(8, 12);
        let mut seen = vec![0u8; 256 * 8 * 12];
        for m in &masks { assert_eq!(m.len(), 64 * 8 * 12); for &i in m { seen[i] += 1; } }
        assert!(seen.iter().all(|&c| c == 1));
    }

    #[test]
    fn color_modes_preserve_neutrals_and_vivid_bt2020_hlg_red() {
        let l = color_luts();
        for mode in 1..=4u8 {
            assert_eq!(display_rgb_to_srgb_u8(0.0, 0.0, 0.0, mode, l), [0, 0, 0]);
            let [rw, gw, bw] = display_rgb_to_srgb_u8(1.0, 1.0, 1.0, mode, l);
            assert!(rw >= 250 && gw >= 250 && bw >= 250, "mode {mode} white: {rw},{gw},{bw}");
            let [rm, gm, bm] = display_rgb_to_srgb_u8(0.5, 0.5, 0.5, mode, l);
            assert!((rm as i16 - gm as i16).abs() <= 1 && (gm as i16 - bm as i16).abs() <= 1, "mode {mode} gray drift: {rm},{gm},{bm}");
        }
        // BT.2020 HLG red (e.g. McDonald's fries box) becomes significantly richer & redder than raw HLG
        let hlg_red = display_rgb_to_srgb_u8(0.72, 0.38, 0.30, 1, l);
        assert!(hlg_red[0] > 195 && hlg_red[0] - hlg_red[1] > 110, "expected vivid HLG->sRGB red, got {:?}", hlg_red);
    }
}
