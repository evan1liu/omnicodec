//! Bit-exact `constriction` 0.5.0 Universal Zero-Drift rANS entropy decoder/encoder
//! for Pure 2026 OmniCodec V4 (`OmniImage-V4`, `OmniAudio-V4`, `OmniVideo-V4`).
//!
//! Uses identical 24-bit fixed-point precision (`PRECISION = 24`), `u32` compressed word stacks,
//! and identical CPU float64 scale LUTs so bitstreams produced on NVIDIA Blackwell BF16,
//! Apple Silicon Metal, Windows DirectML, Linux CUDA, or Browser WebGPU decode with
//! 0-ULP drift and 0-symbol error across every device.

use constriction::stream::model::{ContiguousCategoricalEntropyModel, LeakyQuantizer};
use constriction::stream::stack::DefaultAnsCoder;
use constriction::stream::{Decode, Encode};
use probability::distribution::Gaussian;

use crate::container::{OmniError, Result};

pub const NUM_GAIN_LEVELS: usize = 8;
pub const GAIN_LUT: [f64; NUM_GAIN_LEVELS] = [0.60, 0.78, 1.00, 1.28, 1.65, 2.10, 2.75, 3.60];

pub const DCVC_SCALE_MIN: f64 = 0.11;
pub const DCVC_SCALE_MAX: f64 = 16.0;
pub const DCVC_SCALE_LEVELS: usize = 128;

pub const DMCI_CH_Y: usize = 256;
pub const RES8_CHANNELS: usize = 32;
pub const INTRA_MAX_Y_SYM: i32 = 2048;
pub const INTRA_MAX_R8_SYM: i32 = 256;

pub const HTL_CH_Y: usize = 256;
pub const VIDEO_MAX_Y_SYM: i32 = 127;

fn bytes_to_u32_le(blob: &[u8]) -> Result<Vec<u32>> {
    if blob.len() % 4 != 0 {
        return Err(OmniError::Rans(format!(
            "rANS word buffer length {} is not a multiple of 4 bytes",
            blob.len()
        )));
    }
    let mut words = Vec::with_capacity(blob.len() / 4);
    for chunk in blob.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(words)
}

fn u32_le_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Deterministic 128-level logarithmic scale table matching Microsoft CVPR 2026 DCVC-UF.
pub fn build_dcvc_scale_table_128() -> [f64; DCVC_SCALE_LEVELS] {
    let mut table = [0.0f64; DCVC_SCALE_LEVELS];
    let log_min = DCVC_SCALE_MIN.ln();
    let log_max = DCVC_SCALE_MAX.ln();
    let denom = (DCVC_SCALE_LEVELS - 1) as f64;
    for (i, slot) in table.iter_mut().enumerate() {
        let t = (i as f64) / denom;
        *slot = (log_min + t * (log_max - log_min)).exp();
    }
    table
}

/// Universal Zero-Drift Image V4 256-level log channel scale LUT (`[0.05 .. 64.0]`).
pub fn build_zd_image_ch_table() -> [f64; 256] {
    let mut table = [0.0f64; 256];
    let log_min = 0.05_f64.ln();
    let log_span = 64.0_f64.ln() - log_min;
    for (i, slot) in table.iter_mut().enumerate() {
        *slot = (log_min + ((i as f64) / 255.0) * log_span).exp();
    }
    table
}

/// Universal Zero-Drift Image V4 32-level spatial envelope LUT.
pub fn build_zd_image_sp_table() -> [f64; 32] {
    let mut table = [0.0f64; 32];
    for (i, slot) in table.iter_mut().enumerate() {
        *slot = (((i as f64) / 8.0).exp_m1() / 3.0).max(0.10);
    }
    table
}

/// Universal Zero-Drift Video V4 v2 256-level log channel scale LUT (`[0.05 .. 16.0]`).
pub fn build_zd_video_ch_table() -> [f64; 256] {
    let mut table = [0.0f64; 256];
    let log_min = 0.05_f64.ln();
    let log_span = 16.0_f64.ln() - log_min;
    for (i, slot) in table.iter_mut().enumerate() {
        *slot = (log_min + ((i as f64) / 255.0) * log_span).exp();
    }
    table
}

/// Universal Zero-Drift Video V4 v2 16-level spatial envelope LUT.
pub fn build_zd_video_sp_table() -> [f64; 16] {
    let mut table = [0.0f64; 16];
    for (i, slot) in table.iter_mut().enumerate() {
        *slot = (((i as f64) / 5.0).exp_m1() / 3.0).max(0.15);
    }
    table
}

/// Encode integer symbols in `0..pmf.len()` using `constriction` AnsCoder + Categorical(perfect=False).
pub fn encode_categorical_rans(symbols: &[usize], pmf: &[f64]) -> Result<Vec<u8>> {
    let model = ContiguousCategoricalEntropyModel::<u32, Vec<u32>, 24>::from_floating_point_probabilities_fast(
        pmf, None,
    )
    .map_err(|_| OmniError::Rans("Invalid categorical PMF for rANS encode".into()))?;
    let mut coder = DefaultAnsCoder::new();
    coder
        .encode_iid_symbols_reverse(symbols.iter().copied(), &model)
        .map_err(|e| OmniError::Rans(format!("Categorical rANS encode failed: {e:?}")))?;
    let words = coder
        .into_compressed()
        .map_err(|e| OmniError::Rans(format!("Failed finalizing rANS words: {e:?}")))?;
    Ok(u32_le_to_bytes(&words))
}

/// Decode `count` integer symbols in `0..pmf.len()` matching Python `constriction` `Categorical(pmf, perfect=False)`.
pub fn decode_categorical_rans(blob: &[u8], pmf: &[f64], count: usize) -> Result<Vec<usize>> {
    let words = bytes_to_u32_le(blob)?;
    let model = ContiguousCategoricalEntropyModel::<u32, Vec<u32>, 24>::from_floating_point_probabilities_fast(
        pmf, None,
    )
    .map_err(|_| OmniError::Rans("Invalid categorical PMF for rANS decode".into()))?;
    let mut decoder = DefaultAnsCoder::from_compressed(words)
        .map_err(|e| OmniError::Rans(format!("Invalid compressed rANS state: {e:?}")))?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let sym = decoder
            .decode_symbol(&model)
            .map_err(|e| OmniError::Rans(format!("Categorical rANS decode error: {e:?}")))?;
        out.push(sym);
    }
    Ok(out)
}

/// Bit-exact encode of OmniImage-V4 spatial quantization gain map (`vision_qwen4.py::encode_gain_map_rans`).
pub fn encode_v4_gain_map(gain_idx: &[usize]) -> Result<Vec<u8>> {
    let mut counts = [0.0f64; NUM_GAIN_LEVELS];
    for &idx in gain_idx {
        if idx >= NUM_GAIN_LEVELS {
            return Err(OmniError::Rans(format!("Gain index {idx} >= {NUM_GAIN_LEVELS}")));
        }
        counts[idx] += 1.0;
    }
    let denom = (gain_idx.len().max(1)) as f64;
    let mut probs = [0.0f64; NUM_GAIN_LEVELS];
    let mut p_sum = 0.0f64;
    for i in 0..NUM_GAIN_LEVELS {
        probs[i] = (counts[i] / denom).max(1e-4);
        p_sum += probs[i];
    }
    let mut q_probs = [0u16; NUM_GAIN_LEVELS];
    let mut q_sum = 0.0f64;
    for i in 0..NUM_GAIN_LEVELS {
        let q = ((probs[i] / p_sum) * 65535.0).round().max(1.0) as u16;
        q_probs[i] = q;
        q_sum += f64::from(q);
    }
    let p_norm: Vec<f64> = q_probs.iter().map(|&q| f64::from(q) / q_sum).collect();
    let rans = encode_categorical_rans(gain_idx, &p_norm)?;
    let mut out = Vec::with_capacity(NUM_GAIN_LEVELS * 2 + rans.len());
    for q in q_probs {
        out.extend_from_slice(&q.to_le_bytes());
    }
    out.extend_from_slice(&rans);
    Ok(out)
}

/// Bit-exact decode of OmniImage-V4 spatial quantization gain map (`vision_qwen4.py::decode_gain_map_rans`).
/// Note: `q_probs` are stored as 8 little-endian `uint16` values (matching `numpy.uint16.tobytes()`).
pub fn decode_v4_gain_map(blob: &[u8], h16: usize, w16: usize) -> Result<Vec<usize>> {
    let hdr_sz = NUM_GAIN_LEVELS * 2;
    if blob.len() < hdr_sz {
        return Err(OmniError::Rans(
            "V4 gain map blob shorter than 16-byte probability header".into(),
        ));
    }
    let mut counts = [0.0f64; NUM_GAIN_LEVELS];
    let mut sum = 0.0f64;
    for i in 0..NUM_GAIN_LEVELS {
        let c = f64::from(u16::from_le_bytes([blob[i * 2], blob[i * 2 + 1]]));
        counts[i] = c;
        sum += c;
    }
    if sum <= 0.0 {
        return Err(OmniError::Rans("V4 gain map header has zero total weight".into()));
    }
    let pmf: Vec<f64> = counts.iter().map(|&c| c / sum).collect();
    decode_categorical_rans(&blob[hdr_sz..], &pmf, h16 * w16)
}

/// Encode integer residuals in `[min_sym, max_sym]` with per-symbol Gaussian `(mean, std)`.
/// Matches Python `constriction.stream.model.QuantizedGaussian(min_sym, max_sym)`.
pub fn encode_quantized_gaussian_rans(
    symbols: &[i32],
    min_sym: i32,
    max_sym: i32,
    means: &[f64],
    stds: &[f64],
) -> Result<Vec<u8>> {
    if symbols.len() != means.len() || symbols.len() != stds.len() {
        return Err(OmniError::Rans(
            "symbols, means, and stds must have identical lengths".into(),
        ));
    }
    let quantizer = LeakyQuantizer::<f64, i32, u32, 24>::new(min_sym..=max_sym);
    let mut coder = DefaultAnsCoder::new();
    for (&sym, (&mu, &std)) in symbols.iter().zip(means.iter().zip(stds.iter())).rev() {
        let model = quantizer.quantize(Gaussian::new(mu, std));
        coder
            .encode_symbol(sym, model)
            .map_err(|e| OmniError::Rans(format!("QuantizedGaussian encode error: {e:?}")))?;
    }
    let words = coder
        .into_compressed()
        .map_err(|e| OmniError::Rans(format!("Failed finalizing Gaussian rANS words: {e:?}")))?;
    Ok(u32_le_to_bytes(&words))
}

/// Bit-exact decode of `constriction.stream.model.QuantizedGaussian(min_sym, max_sym)` rANS bitstream.
pub fn decode_quantized_gaussian_rans(
    blob: &[u8],
    min_sym: i32,
    max_sym: i32,
    means: &[f64],
    stds: &[f64],
) -> Result<Vec<i32>> {
    if means.len() != stds.len() {
        return Err(OmniError::Rans(
            "means and stds must have identical lengths".into(),
        ));
    }
    let words = bytes_to_u32_le(blob)?;
    let quantizer = LeakyQuantizer::<f64, i32, u32, 24>::new(min_sym..=max_sym);
    let mut decoder = DefaultAnsCoder::from_compressed(words)
        .map_err(|e| OmniError::Rans(format!("Invalid compressed Gaussian rANS words: {e:?}")))?;
    let mut out = Vec::with_capacity(means.len());
    for (&mu, &std) in means.iter().zip(stds.iter()) {
        let model = quantizer.quantize(Gaussian::new(mu, std));
        let sym = decoder
            .decode_symbol(model)
            .map_err(|e| OmniError::Rans(format!("QuantizedGaussian decode error: {e:?}")))?;
        out.push(sym);
    }
    Ok(out)
}

/// Bit-exact decode of OmniImage-V4 Universal Zero-Drift 4-group Gaussian rANS tensor `(C, H, W)`.
/// Matches `omnicodec/neural/image_dcvc_uf.py::_decode_zd_tensor_rans` with 0-ULP drift globally.
pub fn decode_zd_image_tensor_rans(
    blob: &[u8],
    c_tot: usize,
    h: usize,
    w: usize,
    max_sym: i32,
) -> Result<Vec<i32>> {
    let hw = h * w;
    let mut out = vec![0i32; c_tot * hw];
    if blob.is_empty() || blob[0] == 0 {
        return Ok(out);
    }
    if blob[0] != 1 || blob.len() < 5 {
        return Err(OmniError::Rans("Invalid Universal Zero-Drift image rANS tag/header".into()));
    }
    let hdr_len = u32::from_be_bytes([blob[1], blob[2], blob[3], blob[4]]) as usize;
    if 5 + hdr_len > blob.len() {
        return Err(OmniError::Rans("Truncated Universal Zero-Drift image header".into()));
    }
    let hdr_raw = zstd::stream::decode_all(&blob[5..5 + hdr_len])
        .map_err(|e| OmniError::Zstd(e.to_string()))?;
    let rans_b = &blob[5 + hdr_len..];
    if hdr_raw.len() < 3 {
        return Err(OmniError::Rans("Truncated decompressed Zero-Drift header".into()));
    }
    let c_hdr = u16::from_be_bytes([hdr_raw[0], hdr_raw[1]]) as usize;
    let g_eff = hdr_raw[2] as usize;
    if c_hdr != c_tot || g_eff == 0 {
        return Err(OmniError::Rans(format!(
            "Channel/group mismatch in Zero-Drift tensor: c_hdr={c_hdr} vs {c_tot}, g_eff={g_eff}"
        )));
    }
    let nz_len = (c_tot + 7) / 8;
    let mut pos = 3usize;
    if pos + nz_len > hdr_raw.len() {
        return Err(OmniError::Rans("Truncated Zero-Drift channel bitmask".into()));
    }
    let nz_bytes = &hdr_raw[pos..pos + nz_len];
    pos += nz_len;
    let mut active = Vec::with_capacity(c_tot);
    for c in 0..c_tot {
        if ((nz_bytes[c / 8] >> (7 - (c % 8))) & 1) != 0 {
            active.push(c);
        }
    }
    let ca = active.len();
    if ca == 0 {
        return Ok(out);
    }
    let sp_len = g_eff * hw;
    if pos + ca + sp_len > hdr_raw.len() {
        return Err(OmniError::Rans("Truncated Zero-Drift scale tables".into()));
    }
    let ch_idx = &hdr_raw[pos..pos + ca];
    pos += ca;
    let sp_q_groups = &hdr_raw[pos..pos + sp_len];

    // Stable argsort matching `np.argsort(ch_idx, kind="stable")`
    let mut order: Vec<usize> = (0..ca).collect();
    order.sort_by_key(|&i| ch_idx[i]);
    let mut group_of_active = vec![0usize; ca];
    for g in 0..g_eff {
        let lo = (g * ca) / g_eff;
        let hi = ((g + 1) * ca) / g_eff;
        for &idx in &order[lo..hi] {
            group_of_active[idx] = g;
        }
    }

    let ch_table = build_zd_image_ch_table();
    let sp_table = build_zd_image_sp_table();
    let mut stds = Vec::with_capacity(ca * hw);
    for ai in 0..ca {
        let ch_s = ch_table[usize::from(ch_idx[ai])];
        let g_base = group_of_active[ai] * hw;
        for k in 0..hw {
            let sp_q = usize::from(sp_q_groups[g_base + k]).min(31);
            stds.push((ch_s * sp_table[sp_q]).clamp(DCVC_SCALE_MIN, 128.0));
        }
    }
    let zeros = vec![0.0f64; ca * hw];
    let syms = decode_quantized_gaussian_rans(rans_b, -max_sym, max_sym, &zeros, &stds)?;
    for (ai, &c_idx) in active.iter().enumerate() {
        let dst = &mut out[c_idx * hw..(c_idx + 1) * hw];
        dst.copy_from_slice(&syms[ai * hw..(ai + 1) * hw]);
    }
    Ok(out)
}

/// Bit-exact decode of OmniVideo-V4 DCVC-UF HT-L v2 zero-drift residual tensor `(256, yh, yw)`.
/// Matches `omnicodec/neural/video_dcvc_uf.py::_decode_rans_chunk_v2_cpu` byte-for-byte.
pub fn decode_zd_video_v2_y_rans(y_bytes: &[u8], yh: usize, yw: usize) -> Result<Vec<i32>> {
    let hw = yh * yw;
    let mut out = vec![0i32; HTL_CH_Y * hw];
    if y_bytes.is_empty() || y_bytes[0] == 0 {
        return Ok(out);
    }
    if y_bytes[0] == 3 {
        if y_bytes.len() < 17 { return Err(OmniError::Rans("Truncated DCVC-UF v4 video header".into())); }
        let (pos_mode, k_mag, p1_q) = (y_bytes[1], usize::from(y_bytes[2]), u16::from_be_bytes([y_bytes[3], y_bytes[4]]));
        let hdr_len = u32::from_be_bytes([y_bytes[5], y_bytes[6], y_bytes[7], y_bytes[8]]) as usize;
        let pos_len = u32::from_be_bytes([y_bytes[9], y_bytes[10], y_bytes[11], y_bytes[12]]) as usize;
        let sign_len = u32::from_be_bytes([y_bytes[13], y_bytes[14], y_bytes[15], y_bytes[16]]) as usize;
        let tbl_len = if k_mag <= 1 { 0 } else { k_mag * 2 };
        let mut off = 17usize;
        if off + tbl_len + hdr_len + pos_len + sign_len > y_bytes.len() { return Err(OmniError::Rans("Truncated DCVC-UF v4 payload".into())); }
        let mag_tbl_b = &y_bytes[off..off + tbl_len]; off += tbl_len;
        let hdr_raw = zstd::stream::decode_all(&y_bytes[off..off + hdr_len]).map_err(|e| OmniError::Zstd(e.to_string()))?; off += hdr_len;
        let pos_rans_b = &y_bytes[off..off + pos_len]; off += pos_len;
        let signs_raw = &y_bytes[off..off + sign_len]; let mag_rans_b = &y_bytes[off + sign_len..];
        if hdr_raw.len() < 32 { return Err(OmniError::Rans("Truncated DCVC-UF v4 channel mask".into())); }
        let active: Vec<usize> = (0..HTL_CH_Y).filter(|&c| ((hdr_raw[c / 8] >> (7 - (c % 8))) & 1) != 0).collect();
        if active.is_empty() { return Ok(out); }
        let (bh, bw) = (((yh + 3) / 4), ((yw + 3) / 4));
        let (n_blk, b_nz_len) = (active.len() * bh * bw, (active.len() * bh * bw + 7) / 8);
        if hdr_raw.len() < 32 + b_nz_len { return Err(OmniError::Rans("Truncated DCVC-UF v4 block mask".into())); }
        let act_coords: Vec<usize> = (0..n_blk).filter(|&i| ((hdr_raw[32 + i / 8] >> (7 - (i % 8))) & 1) != 0).collect();
        if act_coords.is_empty() { return Ok(out); }
        let n_pos = act_coords.len() * 16;
        let pos_nz: Vec<bool> = if pos_mode == 1 {
            let pmf2 = [f64::from(65535u16 - p1_q) / 65535.0, f64::from(p1_q) / 65535.0];
            decode_categorical_rans(pos_rans_b, &pmf2, n_pos)?.into_iter().map(|v| v != 0).collect()
        } else {
            let pb = &hdr_raw[32 + b_nz_len..];
            if pb.len() < (n_pos + 7) / 8 { return Err(OmniError::Rans("Truncated DCVC-UF v4 pos mask".into())); }
            (0..n_pos).map(|i| ((pb[i / 8] >> (7 - (i % 8))) & 1) != 0).collect()
        };
        let n_nz = pos_nz.iter().filter(|&&b| b).count();
        if n_nz == 0 { return Ok(out); }
        if signs_raw.len() < (n_nz + 7) / 8 { return Err(OmniError::Rans("Truncated DCVC-UF v4 sign mask".into())); }
        let mags: Vec<usize> = if k_mag <= 1 { vec![0usize; n_nz] } else {
            let ws: Vec<f64> = (0..k_mag).map(|i| f64::from(u16::from_le_bytes([mag_tbl_b[i * 2], mag_tbl_b[i * 2 + 1]]))).collect();
            let s: f64 = ws.iter().sum();
            decode_categorical_rans(mag_rans_b, &ws.into_iter().map(|w| w / s).collect::<Vec<_>>(), n_nz)?
        };
        let mut nz_i = 0usize;
        for (bi, &blk) in act_coords.iter().enumerate() {
            let (c_idx, by, bx) = (active[blk / (bh * bw)], (blk % (bh * bw)) / bw, blk % bw);
            for dy in 0..4 {
                for dx in 0..4 {
                    if pos_nz[bi * 16 + dy * 4 + dx] {
                        let neg = ((signs_raw[nz_i / 8] >> (7 - (nz_i % 8))) & 1) != 0;
                        let val = if neg { -((mags[nz_i] as i32) + 1) } else { (mags[nz_i] as i32) + 1 };
                        nz_i += 1;
                        if by * 4 + dy < yh && bx * 4 + dx < yw { out[c_idx * hw + (by * 4 + dy) * yw + (bx * 4 + dx)] = val; }
                    }
                }
            }
        }
        return Ok(out);
    }
    if (y_bytes[0] != 1 && y_bytes[0] != 2) || y_bytes.len() < 5 {
        return Err(OmniError::Rans("Invalid DCVC-UF v2/v3/v4 zero-drift video residual tag".into()));
    }
    let hdr_len = u32::from_be_bytes([y_bytes[1], y_bytes[2], y_bytes[3], y_bytes[4]]) as usize;
    if 5 + hdr_len > y_bytes.len() {
        return Err(OmniError::Rans("Truncated DCVC-UF v2/v3 video header".into()));
    }
    let hdr_raw = zstd::stream::decode_all(&y_bytes[5..5 + hdr_len])
        .map_err(|e| OmniError::Zstd(e.to_string()))?;
    let rans_b = &y_bytes[5 + hdr_len..];
    if hdr_raw.len() < 32 {
        return Err(OmniError::Rans("Truncated DCVC-UF v2/v3 active-channel bitmask".into()));
    }
    let mut active = Vec::with_capacity(HTL_CH_Y);
    for c in 0..HTL_CH_Y {
        if ((hdr_raw[c / 8] >> (7 - (c % 8))) & 1) != 0 {
            active.push(c);
        }
    }
    let ca = active.len();
    if ca == 0 {
        return Ok(out);
    }
    if y_bytes[0] == 2 {
        const BS: usize = 4;
        const BLK_STDS: [f64; 8] = [0.0, 0.22, 0.45, 0.85, 1.50, 2.75, 5.20, 10.5];
        let ph = ((yh + BS - 1) / BS) * BS;
        let pw = ((yw + BS - 1) / BS) * BS;
        let bh = ph / BS;
        let bw = pw / BS;
        let n_blk = ca * bh * bw;
        if hdr_raw.len() < 32 + n_blk {
            return Err(OmniError::Rans("Truncated DCVC-UF v3 4x4 block class map".into()));
        }
        let b_cls = &hdr_raw[32..32 + n_blk];
        let mut stds = Vec::new();
        for &cls in b_cls {
            if cls > 0 {
                let s = BLK_STDS[usize::from(cls).min(7)];
                for _ in 0..(BS * BS) {
                    stds.push(s);
                }
            }
        }
        let zeros = vec![0.0f64; stds.len()];
        let syms = decode_quantized_gaussian_rans(rans_b, -VIDEO_MAX_Y_SYM, VIDEO_MAX_Y_SYM, &zeros, &stds)?;
        let mut s_pos = 0usize;
        for (ai, &c_idx) in active.iter().enumerate() {
            for by in 0..bh {
                for bx in 0..bw {
                    let cls = b_cls[(ai * bh + by) * bw + bx];
                    if cls > 0 {
                        for dy in 0..BS {
                            let y = by * BS + dy;
                            for dx in 0..BS {
                                let x = bx * BS + dx;
                                let val = syms[s_pos];
                                s_pos += 1;
                                if y < yh && x < yw {
                                    out[c_idx * hw + y * yw + x] = val;
                                }
                            }
                        }
                    }
                }
            }
        }
        return Ok(out);
    }
    if hdr_raw.len() < 32 + ca + hw {
        return Err(OmniError::Rans("Truncated DCVC-UF v2 spatial envelope".into()));
    }
    let ch_idx = &hdr_raw[32..32 + ca];
    let sp_q = &hdr_raw[32 + ca..32 + ca + hw];

    let ch_grid = build_zd_video_ch_table();
    let sp_lut = build_zd_video_sp_table();
    let mut sp_m = Vec::with_capacity(hw);
    let mut sp_sum = 0.0f64;
    for &q in sp_q {
        let v = sp_lut[usize::from(q).min(15)];
        sp_m.push(v);
        sp_sum += v;
    }
    let sp_mean = (sp_sum / (hw.max(1) as f64)).max(1e-6);
    for v in &mut sp_m {
        *v /= sp_mean;
    }

    let mut stds = Vec::with_capacity(ca * hw);
    for &ci in ch_idx {
        let c_scale = ch_grid[usize::from(ci)];
        for &sm in &sp_m {
            stds.push((c_scale * sm).clamp(0.05, 16.0));
        }
    }
    let zeros = vec![0.0f64; ca * hw];
    let syms = decode_quantized_gaussian_rans(rans_b, -VIDEO_MAX_Y_SYM, VIDEO_MAX_Y_SYM, &zeros, &stds)?;
    for (ai, &c_idx) in active.iter().enumerate() {
        let dst = &mut out[c_idx * hw..(c_idx + 1) * hw];
        dst.copy_from_slice(&syms[ai * hw..(ai + 1) * hw]);
    }
    Ok(out)
}

/// Unpack bit-tight 10-bit OmniAudio-V4 (`MOSS-Audio-Tokenizer-v2`) token stream `(n_q, t_len)` in `[0..1023]`.
/// Matches `omnicodec/neural/audio_moss_v4.py::_unpack_10bit_codes` byte-for-byte.
pub fn unpack_audio_v4_10bit_codes(blob: &[u8], n_q: usize, t_len: usize) -> Result<Vec<i32>> {
    let n = n_q * t_len;
    let n_groups = (n + 3) / 4;
    if blob.len() < n_groups * 5 {
        return Err(OmniError::Rans(format!(
            "10-bit OA4 token payload too short: {} < {}",
            blob.len(),
            n_groups * 5
        )));
    }
    let mut out = Vec::with_capacity(n);
    for g in 0..n_groups {
        let off = g * 5;
        let packed40 = u64::from(blob[off])
            | (u64::from(blob[off + 1]) << 8)
            | (u64::from(blob[off + 2]) << 16)
            | (u64::from(blob[off + 3]) << 24)
            | (u64::from(blob[off + 4]) << 32);
        for k in 0..4 {
            if out.len() < n {
                out.push(((packed40 >> (10 * k)) & 0x3FF) as i32);
            }
        }
    }
    Ok(out)
}

/// Bit-exact decode of OmniAudio-V6 4x4 block-skip Universal Zero-Drift Rust rANS (`OA6\x01`).
/// Matches `omnicodec/neural/audio_v6_codec.py::decode_v6_y_rans` byte-for-byte on every device.
pub fn decode_zd_audio_v6_y_rans(blob: &[u8], c: usize, h: usize, w: usize) -> Result<Vec<i8>> {
    const V6_BLOCK_SCALES: [f64; 8] = [0.0, 0.30, 0.65, 1.25, 2.30, 4.20, 7.50, 14.0];
    if blob.len() < 5 || blob[0] != 2 {
        return Err(OmniError::Rans("Invalid or unsupported Audio V6 rANS header".into()));
    }
    let idx_len = u32::from_be_bytes([blob[1], blob[2], blob[3], blob[4]]) as usize;
    if 5 + idx_len > blob.len() {
        return Err(OmniError::Rans("Truncated Audio V6 rANS index header".into()));
    }
    let (bh, bw) = ((h + 3) / 4, (w + 3) / 4);
    let idx = zstd::stream::decode_all(&blob[5..5 + idx_len]).map_err(|e| OmniError::Zstd(e.to_string()))?;
    if idx.len() != c * bh * bw {
        return Err(OmniError::Rans("Audio V6 block index length mismatch".into()));
    }
    let mut stds = Vec::new();
    for &cl in &idx {
        if cl > 0 {
            let s = V6_BLOCK_SCALES[usize::from(cl).min(7)];
            stds.extend(std::iter::repeat(s).take(16));
        }
    }
    let mut out = vec![0i8; c * h * w];
    if stds.is_empty() {
        return Ok(out);
    }
    let syms = decode_quantized_gaussian_rans(&blob[5 + idx_len..], -127, 127, &vec![0.0; stds.len()], &stds)?;
    let mut si = 0usize;
    for ch in 0..c {
        for by in 0..bh {
            for bx in 0..bw {
                if idx[(ch * bh + by) * bw + bx] > 0 {
                    for dy in 0..4 {
                        for dx in 0..4 {
                            let v = syms[si].clamp(-127, 127) as i8;
                            si += 1;
                            if by * 4 + dy < h && bx * 4 + dx < w {
                                out[(ch * h + by * 4 + dy) * w + (bx * 4 + dx)] = v;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}
