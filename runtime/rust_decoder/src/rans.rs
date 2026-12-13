//! Bit-exact `constriction` 0.5.0 rANS entropy decoder/encoder matching Python's `constriction`.
//!
//! Uses identical 24-bit fixed-point precision (`PRECISION = 24`), `u32` compressed word stacks,
//! and identical 64-level (`SCALE_TABLE`) & 128-level (`DCVC_SCALE_TABLE`) log-scale tables
//! so bitstreams produced by Python `omnicodec` decode with 0-symbol error in native Rust.

use constriction::stream::model::{
    ContiguousCategoricalEntropyModel, LeakyQuantizer,
};
use constriction::stream::stack::DefaultAnsCoder;
use constriction::stream::{Decode, Encode};
use probability::distribution::Gaussian;

use crate::container::{OmniError, Result};

pub const NUM_GAIN_LEVELS: usize = 8;
pub const GAIN_LUT: [f64; NUM_GAIN_LEVELS] = [0.60, 0.78, 1.00, 1.28, 1.65, 2.10, 2.75, 3.60];

pub const MIN_SCALE: f64 = 0.11;
pub const MAX_SCALE: f64 = 25.0;
pub const SCALE_TABLE_SIZE: usize = 64;

pub const DCVC_SCALE_MIN: f64 = 0.11;
pub const DCVC_SCALE_MAX: f64 = 16.0;
pub const DCVC_SCALE_LEVELS: usize = 128;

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

/// Deterministic 64-level logarithmic scale table matching `omnicodec/neural/entropy.py`.
pub fn build_scale_table_64() -> [f64; SCALE_TABLE_SIZE] {
    let mut table = [0.0f64; SCALE_TABLE_SIZE];
    let log_min = MIN_SCALE.ln();
    let log_max = MAX_SCALE.ln();
    let denom = (SCALE_TABLE_SIZE - 1) as f64;
    for (i, slot) in table.iter_mut().enumerate() {
        let t = (i as f64) / denom;
        *slot = (log_min + t * (log_max - log_min)).exp();
    }
    table
}

/// Deterministic 128-level logarithmic scale table matching `omnicodec/neural/video_dcvc_uf.py`.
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

/// Quantize continuous scales onto the exact 64-level log table (0-ULP safe).
pub fn quantize_scales_deterministic_64(scales: &[f64]) -> Vec<f64> {
    let table = build_scale_table_64();
    let log_min = MIN_SCALE.ln();
    let log_span = MAX_SCALE.ln() - log_min;
    let max_idx = (SCALE_TABLE_SIZE - 1) as f64;
    scales
        .iter()
        .map(|&s| {
            let clamped = s.clamp(MIN_SCALE, MAX_SCALE);
            let idx = (((clamped.ln() - log_min) / log_span) * max_idx)
                .round()
                .clamp(0.0, max_idx) as usize;
            table[idx]
        })
        .collect()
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

/// Bit-exact decode of OmniImage-V3 spatial quantization gain map (`_decode_gain_map_rans`).
pub fn decode_v3_gain_map(blob: &[u8], h16: usize, w16: usize) -> Result<Vec<usize>> {
    let hdr_sz = NUM_GAIN_LEVELS * 2;
    if blob.len() < hdr_sz {
        return Err(OmniError::Rans("V3 gain map blob shorter than 16-byte count header".into()));
    }
    let mut counts = [0.0f64; NUM_GAIN_LEVELS];
    let mut sum = 0.0f64;
    for i in 0..NUM_GAIN_LEVELS {
        let c = u16::from_be_bytes([blob[i * 2], blob[i * 2 + 1]]) as f64;
        counts[i] = c;
        sum += c;
    }
    if sum <= 0.0 {
        return Err(OmniError::Rans("V3 gain map header has zero total count".into()));
    }
    let pmf: Vec<f64> = counts.iter().map(|&c| c / sum).collect();
    decode_categorical_rans(&blob[hdr_sz..], &pmf, h16 * w16)
}

/// Bit-exact decode of OmniImage-V3 Sparse 8x binary significance mask (`_decode_binary_mask_rans`).
pub fn decode_v3_binary_mask(blob: &[u8], h8: usize, w8: usize) -> Result<Vec<bool>> {
    let n = h8 * w8;
    let Some(&tag) = blob.first() else {
        return Err(OmniError::Rans("Empty V3 binary mask blob".into()));
    };
    match tag {
        0 => Ok(vec![false; n]),
        1 => Ok(vec![true; n]),
        2 => {
            if blob.len() < 3 {
                return Err(OmniError::Rans("Truncated V3 binary mask header".into()));
            }
            let q1 = u16::from_be_bytes([blob[1], blob[2]]) as f64;
            let pmf = [(65536.0 - q1) / 65536.0, q1 / 65536.0];
            let syms = decode_categorical_rans(&blob[3..], &pmf, n)?;
            Ok(syms.into_iter().map(|s| s != 0).collect())
        }
        other => Err(OmniError::Rans(format!("Unknown V3 binary mask tag: {other}"))),
    }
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
