//! Bit-exact `.omni` binary container parser, Pure 2026 V4 bitstream header parsers,
//! streaming chunk index, and audio/video GOP seeker.
//! Wire layout matches `omnicodec/container.py`, `image_dcvc_uf.py`, `audio_moss_v4.py`,
//! and `video_dcvc_uf.py` byte-for-byte.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Number as JsonNumber, Value as JsonValue};
use thiserror::Error;

pub const MAGIC: &[u8; 4] = b"OMNI";
pub const FORMAT_VERSION: u8 = 1;

/// OmniImage-V4 (Microsoft CVPR 2026 DCVC-UF-Intra + Sparse 8x) bitstream header magic.
pub const MAGIC_V4: &[u8; 4] = b"OMV4";
pub const FORMAT_V4: u8 = 1;

/// OmniAudio-V4 (`OA4\x01`) & OmniAudio-V5 (`OA5\x01`) 48 kHz Stereo constants.
pub const MAGIC_AUD4: &[u8; 4] = b"OA4\x01";
pub const MAGIC_AUD5: &[u8; 4] = b"OA5\x01";
pub const MAGIC_AUD6: &[u8; 4] = b"OA6\x01";
pub const AUDIO_V5_ADAPTER_PREFIX_BYTES: usize = 128; // 64B file_code + 64B film_code
pub const AUDIO_V4_SAMPLE_RATE: u32 = 48_000;
pub const AUDIO_V4_CHANNELS: u8 = 2;
pub const AUDIO_V4_DOWNSAMPLE: u64 = 3_840; // 48000 / 3840 = 12.5 Hz (80 ms per frame)
pub const AUDIO_V4_FRAME_MS: u64 = 80;
pub const AUDIO_V4_DEFAULT_WINDOW_FRAMES: u16 = 128;

/// OmniVideo-V4 (Microsoft CVPR 2026 DCVC-UF HT-L 120.54M) v2 zero-drift chunk flag.
pub const VIDEO_V2_ZERO_DRIFT_FLAG: u8 = 0x80;
pub const VIDEO_HTL_FRAME_DELAY: u64 = 8;

/// Canonical Pure 2026 V4 System-1 decoder model names (ZERO VLM on decode).
pub const MODEL_IMAGE_BASE_DECODER: &str = "image_base_decoder";
pub const MODEL_IMAGE_RES8_DECODER: &str = "image_res8_decoder";
pub const MODEL_IMAGE_RES8_PRIOR: &str = "image_res8_prior";
pub const MODEL_AUDIO_V4_PREDICTOR: &str = "audio_v4_predictor";
pub const MODEL_AUDIO_V5_ADAPTER: &str = "audio_v5_decoder_adapter";
pub const MODEL_AUDIO_V5_TEMPORAL: &str = "audio_v5_temporal";
pub const MODEL_AUDIO_V6_MDCT_RESTORER: &str = "audio_v6_mdct_restorer";
pub const MODEL_VIDEO_DCVC_UF_DECODER: &str = "video_dcvc_uf_decoder";

#[derive(Debug, Error)]
pub enum OmniError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid .omni file: {0}")]
    Format(String),
    #[error("Corrupted .omni file: CRC32 mismatch (actual={actual:#010x}, expected={expected:#010x})")]
    CrcMismatch { actual: u32, expected: u32 },
    #[error("Chunk index {index} out of range (len={len})")]
    OutOfRange { index: usize, len: usize },
    #[error("Zstd decompression error: {0}")]
    Zstd(String),
    #[error("MessagePack decode error: {0}")]
    MsgPack(String),
    #[error("rANS entropy coding error: {0}")]
    Rans(String),
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
}

pub type Result<T> = std::result::Result<T, OmniError>;

macro_rules! u8_enum {
    ($name:ident { $($var:ident = $val:literal => $str:literal),+ $(,)? }) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[repr(u8)]
        pub enum $name { $($var = $val),+ }
        impl $name {
            pub fn from_u8(v: u8) -> Result<Self> {
                match v { $($val => Ok(Self::$var),)+ other => Err(OmniError::Format(format!("Unknown {} ID: {other}", stringify!($name)))) }
            }
            pub fn name(self) -> &'static str {
                match self { $(Self::$var => $str),+ }
            }
        }
    };
}

u8_enum!(OmniRoute {
    ImageVector = 10 => "IMAGE_VECTOR",
    ImageDocumentUi = 11 => "IMAGE_DOCUMENT_UI",
    ImagePhoto = 12 => "IMAGE_PHOTO",
    ImageIllustration = 13 => "IMAGE_ILLUSTRATION",
    AudioSpeech = 20 => "AUDIO_SPEECH",
    AudioMusic = 21 => "AUDIO_MUSIC",
    AudioAmbientSfx = 22 => "AUDIO_AMBIENT_SFX",
    VideoTalkingHead = 30 => "VIDEO_TALKING_HEAD",
    VideoScreen = 31 => "VIDEO_SCREEN",
    VideoGeneral = 32 => "VIDEO_GENERAL",
    VideoStaticCam = 33 => "VIDEO_STATIC_CAM",
});

impl OmniRoute {
    pub fn media_type(self) -> &'static str {
        match self as u8 {
            10..20 => "image",
            20..30 => "audio",
            30..40 => "video",
            _ => "unknown",
        }
    }
}

u8_enum!(ChunkType {
    BaseScaffold = 1 => "BASE_SCAFFOLD",
    SemanticHint = 2 => "SEMANTIC_HINT",
    RoiPatches = 3 => "ROI_PATCHES",
    VectorSvg = 4 => "VECTOR_SVG",
    AudioTokens = 5 => "AUDIO_TOKENS",
    VideoBaseStream = 6 => "VIDEO_BASE_STREAM",
    VideoBgImage = 7 => "VIDEO_BG_IMAGE",
    VideoAudioStream = 8 => "VIDEO_AUDIO_STREAM",
    VideoMaskStream = 9 => "VIDEO_MASK_STREAM",
    ExtraBlob = 10 => "EXTRA_BLOB",
    AlphaMask = 11 => "ALPHA_MASK",
    LosslessPatches = 12 => "LOSSLESS_PATCHES",
    IccProfile = 13 => "ICC_PROFILE",
    VideoHdrMetadata = 14 => "VIDEO_HDR_METADATA",
});

u8_enum!(ChunkCompression { Raw = 0 => "RAW", Zstd = 1 => "ZSTD" });

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniHeader {
    pub route: u8,
    pub route_name: String,
    pub media_type: String,
    pub quality: i64,
    pub width: i64,
    pub height: i64,
    pub fps: f64,
    pub sample_rate: i64,
    pub channels: i64,
    pub duration_ms: i64,
    pub original_size_bytes: i64,
    pub original_format: String,
    pub model_id: String,
    pub extra: JsonValue,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkIndexEntry {
    pub index: usize,
    pub chunk_type: u8,
    pub chunk_type_name: String,
    pub compressed: bool,
    pub payload_offset: usize,
    pub payload_len: usize,
}

/// Parsed OmniImage-V4 (`OMV4`) 27-byte header (`>4sBHHBBIIII`) for Microsoft CVPR 2026 DCVC-UF-Intra.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniV4BitstreamHeader {
    pub format_v4: u8,
    pub orig_h: u16,
    pub orig_w: u16,
    pub padded_h: u32,
    pub padded_w: u32,
    pub qp: u8,
    pub flags: u8,
    pub has_res8: bool,
    pub uniform_gain: bool,
    pub gain_bytes: u32,
    pub z_bytes: u32,
    pub y_bytes: u32,
    pub res8_bytes: u32,
    pub gain_offset: usize,
    pub z_offset: usize,
    pub y_offset: usize,
    pub res8_offset: usize,
}

/// Parsed OmniAudio-V4 (`OA4\x01`) 20-byte header (`>4sBBHIfI`) for 48 kHz Stereo MOSS-Audio-Tokenizer-v2.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniAudioV4Header {
    pub n_codebooks: u8,
    pub coded_with_predictor: bool,
    pub window_frames: u16,
    pub total_frames_12_5hz: u32,
    pub headroom_scale: f32,
    pub orig_samples_48k: u32,
    pub sample_rate: u32,
    pub channels: u8,
    pub duration_ms: u64,
    pub rans_chunks_count: u16,
}

/// Parsed OmniAudio-V5 (`OA5\x01`) 26-byte header (`>4sBBHHIfIHH`) with dynamic depth & instant file adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniAudioV5Header {
    pub coded_with_predictor: bool,
    pub depth_lut_len: u8,
    pub window_frames: u16,
    pub n_drift_chunks: u16,
    pub total_frames_12_5hz: u32,
    pub headroom_scale: f32,
    pub orig_samples_48k: u32,
    pub depths_zlib_len: u16,
    pub drift_bytes_len: u16,
    pub sample_rate: u32,
    pub channels: u8,
    pub duration_ms: u64,
    pub rans_chunks_count: u16,
}

/// Parsed 13-byte header (`>HHBII`) of a DCVC-UF HT-L 8-frame v2 zero-drift video chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoChunkV2Header {
    pub orig_h: u16,
    pub orig_w: u16,
    pub padded_h: u32,
    pub padded_w: u32,
    pub qp: u8,
    pub is_v2_zero_drift: bool,
    pub z_bytes: u32,
    pub y_bytes: u32,
    pub z_offset: usize,
    pub y_offset: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioChunkIndexEntry {
    pub sub_index: usize,
    pub channel_stream: String,
    pub num_codebooks: u8,
    pub t_frames: u32,
    pub window_frames: u32,
    pub coded_with_predictor: bool,
    pub start_frame: u64,
    pub start_ms: u64,
    pub end_ms: u64,
    pub byte_offset: usize,
    pub byte_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoGopIndexEntry {
    pub gop_index: usize,
    pub start_frame: u64,
    pub frame_count: u64,
    pub start_ms: u64,
    pub end_ms: u64,
    pub i_frame_bytes: usize,
    pub dcvc_chunk_count: usize,
    pub dcvc_chunk_bytes: Vec<usize>,
    pub v2_zero_drift_chunks: usize,
    pub qp: Option<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniStreamIndex {
    pub total_bytes: usize,
    pub header_bytes: usize,
    pub stored_chunk_sizes: BTreeMap<String, usize>,
    pub chunks: Vec<ChunkIndexEntry>,
    pub image_v4: Option<OmniV4BitstreamHeader>,
    pub audio_v4: Option<OmniAudioV4Header>,
    pub audio_v5: Option<OmniAudioV5Header>,
    pub audio_chunks: Vec<AudioChunkIndexEntry>,
    pub video_gops: Vec<VideoGopIndexEntry>,
    pub video_encoded_size: Option<[i64; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeekResult {
    pub found: bool,
    pub media_type: String,
    pub chunk_index: usize,
    pub sub_index: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub frame_index: u64,
    pub byte_offset: usize,
    pub byte_length: usize,
}

#[derive(Debug, Clone)]
pub struct OmniContainer {
    raw: Vec<u8>,
    pub version: u8,
    pub flags: u8,
    pub header: OmniHeader,
    pub index: OmniStreamIndex,
}

fn rmpv_to_json(val: &rmpv::Value) -> JsonValue {
    match val {
        rmpv::Value::Nil => JsonValue::Null,
        rmpv::Value::Boolean(b) => JsonValue::Bool(*b),
        rmpv::Value::Integer(i) => i
            .as_i64()
            .map(JsonNumber::from)
            .or_else(|| i.as_u64().map(JsonNumber::from))
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null),
        rmpv::Value::F32(f) => JsonNumber::from_f64(f64::from(*f))
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null),
        rmpv::Value::F64(f) => JsonNumber::from_f64(*f)
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null),
        rmpv::Value::String(s) => JsonValue::String(s.as_str().unwrap_or_default().to_string()),
        rmpv::Value::Binary(b) => serde_json::json!({"__omni_bin_len": b.len()}),
        rmpv::Value::Array(arr) => JsonValue::Array(arr.iter().map(rmpv_to_json).collect()),
        rmpv::Value::Map(entries) => JsonValue::Object(
            entries
                .iter()
                .map(|(k, v)| {
                    (
                        k.as_str().map(str::to_string).unwrap_or_else(|| k.to_string()),
                        rmpv_to_json(v),
                    )
                })
                .collect(),
        ),
        rmpv::Value::Ext(tag, d) => serde_json::json!({"__ext_tag": tag, "__ext_len": d.len()}),
    }
}

fn rmpv_get<'a>(val: &'a rmpv::Value, key: &str) -> Option<&'a rmpv::Value> {
    if let rmpv::Value::Map(entries) = val {
        entries.iter().find(|(k, _)| k.as_str() == Some(key)).map(|(_, v)| v)
    } else {
        None
    }
}

fn u16_be(b: &[u8], off: usize) -> Result<u16> {
    let s = b
        .get(off..off + 2)
        .ok_or_else(|| OmniError::Format(format!("EOF u16 @{off}")))?;
    Ok(u16::from_be_bytes([s[0], s[1]]))
}

fn u32_be(b: &[u8], off: usize) -> Result<u32> {
    let s = b
        .get(off..off + 4)
        .ok_or_else(|| OmniError::Format(format!("EOF u32 @{off}")))?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

/// Parse an OmniImage-V4 (`OMV4`) 27-byte bitstream header (`>4sBHHBBIIII`).
pub fn parse_v4_bitstream_header(blob: &[u8]) -> Option<OmniV4BitstreamHeader> {
    if blob.len() < 27 || &blob[0..4] != MAGIC_V4 {
        return None;
    }
    let format_v4 = blob[4];
    if format_v4 != FORMAT_V4 {
        return None;
    }
    let orig_h = u16::from_be_bytes([blob[5], blob[6]]);
    let orig_w = u16::from_be_bytes([blob[7], blob[8]]);
    let qp = blob[9];
    let flags = blob[10];
    let [gain_bytes, z_bytes, y_bytes, res8_bytes] = [11, 15, 19, 23]
        .map(|o| u32::from_be_bytes([blob[o], blob[o + 1], blob[o + 2], blob[o + 3]]));
    let gain_offset = 27usize;
    let z_offset = gain_offset.checked_add(gain_bytes as usize)?;
    let y_offset = z_offset.checked_add(z_bytes as usize)?;
    let res8_offset = y_offset.checked_add(y_bytes as usize)?;
    if res8_offset.checked_add(res8_bytes as usize)? > blob.len() {
        return None;
    }
    let oh = u32::from(orig_h);
    let ow = u32::from(orig_w);
    Some(OmniV4BitstreamHeader {
        format_v4,
        orig_h,
        orig_w,
        padded_h: ((oh + 63) / 64) * 64,
        padded_w: ((ow + 63) / 64) * 64,
        qp,
        flags,
        has_res8: (flags & 0x01) != 0,
        uniform_gain: (flags & 0x02) != 0,
        gain_bytes,
        z_bytes,
        y_bytes,
        res8_bytes,
        gain_offset,
        z_offset,
        y_offset,
        res8_offset,
    })
}

fn index_audio_windows(
    blob: &[u8], tok_off: usize, coded_flag: u8, n_codebooks: u8,
    window_frames: u16, total_frames: u32, stream_name: &str,
) -> Option<(u16, Vec<AudioChunkIndexEntry>)> {
    let wf_u64 = u64::from(window_frames);
    let mut chunks = Vec::new();
    if coded_flag == 1 {
        if tok_off + 2 > blob.len() { return None; }
        let n_rans = u16::from_be_bytes([blob[tok_off], blob[tok_off + 1]]);
        let mut off = tok_off + 2;
        for ci in 0..usize::from(n_rans) {
            if off + 4 > blob.len() { return None; }
            let clen = u32::from_be_bytes([blob[off], blob[off + 1], blob[off + 2], blob[off + 3]]) as usize;
            off += 4;
            if off + clen > blob.len() { return None; }
            let start_frame = (ci as u64) * wf_u64;
            let tw = wf_u64.min(u64::from(total_frames).saturating_sub(start_frame)) as u32;
            chunks.push(AudioChunkIndexEntry {
                sub_index: ci, channel_stream: stream_name.into(), num_codebooks: n_codebooks,
                t_frames: tw, window_frames: u32::from(window_frames), coded_with_predictor: true,
                start_frame, start_ms: start_frame * AUDIO_V4_FRAME_MS,
                end_ms: (start_frame + u64::from(tw)) * AUDIO_V4_FRAME_MS, byte_offset: off, byte_len: clen,
            });
            off += clen;
        }
        Some((n_rans, chunks))
    } else {
        let n_win = if total_frames == 0 { 0 } else { ((u64::from(total_frames) + wf_u64 - 1) / wf_u64) as usize };
        let payload_len = blob.len().saturating_sub(tok_off);
        for wi in 0..n_win {
            let start_frame = (wi as u64) * wf_u64;
            let tw = wf_u64.min(u64::from(total_frames).saturating_sub(start_frame)) as u32;
            chunks.push(AudioChunkIndexEntry {
                sub_index: wi, channel_stream: stream_name.into(), num_codebooks: n_codebooks,
                t_frames: tw, window_frames: u32::from(window_frames), coded_with_predictor: false,
                start_frame, start_ms: start_frame * AUDIO_V4_FRAME_MS,
                end_ms: (start_frame + u64::from(tw)) * AUDIO_V4_FRAME_MS, byte_offset: tok_off, byte_len: payload_len,
            });
        }
        Some((0, chunks))
    }
}

/// Parse an OmniAudio-V4 (`OA4\x01`) 20-byte header (`>4sBBHIfI`) and index seekable 12.5 Hz windows.
pub fn parse_audio_v4_stream(blob: &[u8]) -> Option<(OmniAudioV4Header, Vec<AudioChunkIndexEntry>)> {
    if blob.len() < 20 || &blob[0..4] != MAGIC_AUD4 { return None; }
    let (n_codebooks, coded_flag) = (blob[4], blob[5]);
    let raw_win = u16::from_be_bytes([blob[6], blob[7]]);
    let window_frames = if raw_win == 0 { AUDIO_V4_DEFAULT_WINDOW_FRAMES } else { raw_win };
    let total_frames = u32::from_be_bytes([blob[8], blob[9], blob[10], blob[11]]);
    let headroom_scale = f32::from_be_bytes([blob[12], blob[13], blob[14], blob[15]]);
    let orig_samples_48k = u32::from_be_bytes([blob[16], blob[17], blob[18], blob[19]]);
    let duration_ms = ((u64::from(orig_samples_48k) * 1000) + u64::from(AUDIO_V4_SAMPLE_RATE / 2)) / u64::from(AUDIO_V4_SAMPLE_RATE);
    let (rans_chunks_count, chunks) = index_audio_windows(blob, 20, coded_flag, n_codebooks, window_frames, total_frames, "stereo_48k")?;
    Some((OmniAudioV4Header {
        n_codebooks, coded_with_predictor: coded_flag == 1, window_frames, total_frames_12_5hz: total_frames,
        headroom_scale, orig_samples_48k, sample_rate: AUDIO_V4_SAMPLE_RATE, channels: AUDIO_V4_CHANNELS, duration_ms, rans_chunks_count,
    }, chunks))
}

/// Parse an OmniAudio-V5 (`OA5\x01`) 26-byte header (`>4sBBHHIfIHH`) and index seekable 12.5 Hz windows.
pub fn parse_audio_v5_stream(blob: &[u8]) -> Option<(OmniAudioV5Header, Vec<AudioChunkIndexEntry>)> {
    if blob.len() < 26 || &blob[0..4] != MAGIC_AUD5 { return None; }
    let (coded_flag, depth_lut_len) = (blob[4], blob[5]);
    let raw_win = u16::from_be_bytes([blob[6], blob[7]]);
    let window_frames = if raw_win == 0 { AUDIO_V4_DEFAULT_WINDOW_FRAMES } else { raw_win };
    let n_drift_chunks = u16::from_be_bytes([blob[8], blob[9]]);
    let total_frames = u32::from_be_bytes([blob[10], blob[11], blob[12], blob[13]]);
    let headroom_scale = f32::from_be_bytes([blob[14], blob[15], blob[16], blob[17]]);
    let orig_samples_48k = u32::from_be_bytes([blob[18], blob[19], blob[20], blob[21]]);
    let depths_zlib_len = u16::from_be_bytes([blob[22], blob[23]]);
    let drift_bytes_len = u16::from_be_bytes([blob[24], blob[25]]);
    let tok_off = 26usize.checked_add(AUDIO_V5_ADAPTER_PREFIX_BYTES)?.checked_add(usize::from(drift_bytes_len))?.checked_add(usize::from(depths_zlib_len))?;
    if tok_off > blob.len() { return None; }
    let duration_ms = ((u64::from(orig_samples_48k) * 1000) + u64::from(AUDIO_V4_SAMPLE_RATE / 2)) / u64::from(AUDIO_V4_SAMPLE_RATE);
    let (rans_chunks_count, chunks) = index_audio_windows(blob, tok_off, coded_flag, 28, window_frames, total_frames, "stereo_48k_v5")?;
    Some((OmniAudioV5Header {
        coded_with_predictor: coded_flag == 1, depth_lut_len, window_frames, n_drift_chunks, total_frames_12_5hz: total_frames,
        headroom_scale, orig_samples_48k, depths_zlib_len, drift_bytes_len, sample_rate: AUDIO_V4_SAMPLE_RATE, channels: AUDIO_V4_CHANNELS, duration_ms, rans_chunks_count,
    }, chunks))
}

/// Parse a 13-byte OmniVideo-V4 DCVC-UF HT-L 8-frame chunk header (`>HHBII`).
pub fn parse_video_chunk_v2_header(blob: &[u8]) -> Option<VideoChunkV2Header> {
    if blob.len() < 13 {
        return None;
    }
    let orig_h = u16::from_be_bytes([blob[0], blob[1]]);
    let orig_w = u16::from_be_bytes([blob[2], blob[3]]);
    let qp_flag = blob[4];
    let is_v2_zero_drift = (qp_flag & VIDEO_V2_ZERO_DRIFT_FLAG) != 0;
    let qp = qp_flag & 0x7F;
    let z_bytes = u32::from_be_bytes([blob[5], blob[6], blob[7], blob[8]]);
    let y_bytes = u32::from_be_bytes([blob[9], blob[10], blob[11], blob[12]]);
    let z_offset = 13usize;
    let y_offset = z_offset.checked_add(z_bytes as usize)?;
    if y_offset.checked_add(y_bytes as usize)? > blob.len() {
        return None;
    }
    let oh = u32::from(orig_h);
    let ow = u32::from(orig_w);
    Some(VideoChunkV2Header {
        orig_h,
        orig_w,
        padded_h: ((oh + 63) / 64) * 64,
        padded_w: ((ow + 63) / 64) * 64,
        qp,
        is_v2_zero_drift,
        z_bytes,
        y_bytes,
        z_offset,
        y_offset,
    })
}

fn index_dcvc_video_gops(blob: &[u8], fps: f64) -> (Option<[i64; 2]>, Vec<VideoGopIndexEntry>) {
    let Ok(val) = rmpv::decode::read_value(&mut std::io::Cursor::new(blob)) else {
        return (None, Vec::new());
    };
    let ew = rmpv_get(&val, "ew").and_then(|v| v.as_i64()).unwrap_or(0);
    let eh = rmpv_get(&val, "eh").and_then(|v| v.as_i64()).unwrap_or(0);
    let enc_sz = (ew > 0 && eh > 0).then_some([ew, eh]);
    let stream_qp = rmpv_get(&val, "qp").and_then(|v| v.as_u64()).map(|q| q as u8);
    let Some(rmpv::Value::Array(gops)) = rmpv_get(&val, "gops") else {
        return (enc_sz, Vec::new());
    };
    let fps_s = if fps > 0.0 { fps } else { 30.0 };
    let mut cur_frame = 0u64;
    let entries = gops
        .iter()
        .enumerate()
        .map(|(gi, gop)| {
            let i_frame_bytes = match rmpv_get(gop, "i_frame") {
                Some(rmpv::Value::Binary(b)) => b.len(),
                _ => 0,
            };
            let mut v2_zero_drift_chunks = 0usize;
            let mut gop_qp = stream_qp;
            let chunk_sizes: Vec<usize> = match rmpv_get(gop, "chunks") {
                Some(rmpv::Value::Array(a)) => a
                    .iter()
                    .map(|c| {
                        if let rmpv::Value::Binary(b) = c {
                            if let Some(ch) = parse_video_chunk_v2_header(b) {
                                if ch.is_v2_zero_drift {
                                    v2_zero_drift_chunks += 1;
                                }
                                if gop_qp.is_none() {
                                    gop_qp = Some(ch.qp);
                                }
                            }
                            b.len()
                        } else {
                            0
                        }
                    })
                    .collect(),
                _ => Vec::new(),
            };
            let p_frames: u64 = match rmpv_get(gop, "valids") {
                Some(rmpv::Value::Array(v)) => v.iter().filter_map(|x| x.as_u64()).sum(),
                _ => (chunk_sizes.len() as u64) * VIDEO_HTL_FRAME_DELAY,
            };
            let fc = 1 + p_frames;
            let e = VideoGopIndexEntry {
                gop_index: gi,
                start_frame: cur_frame,
                frame_count: fc,
                start_ms: ((cur_frame as f64) * 1000.0 / fps_s).round() as u64,
                end_ms: (((cur_frame + fc) as f64) * 1000.0 / fps_s).round() as u64,
                i_frame_bytes,
                dcvc_chunk_count: chunk_sizes.len(),
                dcvc_chunk_bytes: chunk_sizes,
                v2_zero_drift_chunks,
                qp: gop_qp,
            };
            cur_frame += fc;
            e
        })
        .collect();
    (enc_sz, entries)
}

impl OmniContainer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(fs::read(path)?)
    }

    pub fn from_bytes(raw: Vec<u8>) -> Result<Self> {
        if raw.len() < 17 {
            return Err(OmniError::Format("Container too short (< 17 bytes)".into()));
        }
        if &raw[0..4] != MAGIC {
            return Err(OmniError::Format(format!("Invalid magic: {:?}", &raw[0..4])));
        }
        let payload_end = raw.len() - 4;
        let expected_crc = u32_be(&raw, payload_end)?;
        let actual_crc = crc32fast::hash(&raw[..payload_end]);
        if actual_crc != expected_crc {
            return Err(OmniError::CrcMismatch {
                actual: actual_crc,
                expected: expected_crc,
            });
        }

        let (version, flags, route_byte) = (raw[4], raw[5], raw[6]);
        if version != FORMAT_VERSION {
            return Err(OmniError::Format(format!("Unsupported version: {version}")));
        }
        let header_len = u32_be(&raw, 7)? as usize;
        let mut offset = 11usize;
        let hdr_zstd = raw
            .get(offset..offset + header_len)
            .ok_or_else(|| OmniError::Format("Header OOB".into()))?;
        offset += header_len;
        let hdr_mp = zstd::stream::decode_all(hdr_zstd).map_err(|e| OmniError::Zstd(e.to_string()))?;
        let h_json = rmpv_to_json(
            &rmpv::decode::read_value(&mut std::io::Cursor::new(&hdr_mp))
                .map_err(|e| OmniError::MsgPack(e.to_string()))?,
        );

        let route_num = h_json
            .get("route")
            .and_then(|v| v.as_u64())
            .map(|v| v as u8)
            .unwrap_or(route_byte);
        let route_enum = OmniRoute::from_u8(route_num)?;
        let get_i = |k: &str, d: i64| h_json.get(k).and_then(|v| v.as_i64()).unwrap_or(d);
        let get_s = |k: &str, d: &str| h_json.get(k).and_then(|v| v.as_str()).unwrap_or(d).to_string();
        let header = OmniHeader {
            route: route_num,
            route_name: get_s("route_name", route_enum.name()),
            media_type: get_s("media_type", route_enum.media_type()),
            quality: get_i("quality", 50),
            width: get_i("w", 0),
            height: get_i("h", 0),
            fps: h_json.get("fps").and_then(|v| v.as_f64()).unwrap_or(0.0),
            sample_rate: get_i("sr", 0),
            channels: get_i("ch", 0),
            duration_ms: get_i("dur", 0),
            original_size_bytes: get_i("orig_sz", 0),
            original_format: get_s("orig_fmt", ""),
            model_id: get_s("model", ""),
            extra: h_json
                .get("extra")
                .cloned()
                .unwrap_or(JsonValue::Object(JsonMap::new())),
        };

        let num_chunks = u16_be(&raw, offset)? as usize;
        offset += 2;
        let header_bytes = offset;
        let mut stored_chunk_sizes = BTreeMap::from([("HEADER".to_string(), header_bytes)]);
        let mut chunks = Vec::with_capacity(num_chunks);

        for idx in 0..num_chunks {
            if offset + 6 > payload_end {
                return Err(OmniError::Format(format!("Chunk {idx} truncated")));
            }
            let c_type = ChunkType::from_u8(raw[offset])?;
            let comp = ChunkCompression::from_u8(raw[offset + 1])?;
            let c_len = u32_be(&raw, offset + 2)? as usize;
            offset += 6;
            if offset + c_len > payload_end {
                return Err(OmniError::Format(format!("Chunk {idx} payload OOB")));
            }
            chunks.push(ChunkIndexEntry {
                index: idx,
                chunk_type: c_type as u8,
                chunk_type_name: c_type.name().into(),
                compressed: comp == ChunkCompression::Zstd,
                payload_offset: offset,
                payload_len: c_len,
            });
            *stored_chunk_sizes.entry(c_type.name().into()).or_insert(0) += c_len + 6;
            offset += c_len;
        }

        let total_bytes = raw.len();
        let mut c = Self {
            raw,
            version,
            flags,
            header,
            index: OmniStreamIndex {
                total_bytes,
                header_bytes,
                stored_chunk_sizes,
                chunks,
                image_v4: None,
                audio_v4: None,
                audio_v5: None,
                audio_chunks: Vec::new(),
                video_gops: Vec::new(),
                video_encoded_size: None,
            },
        };
        c.build_modality_index()?;
        Ok(c)
    }

    fn build_modality_index(&mut self) -> Result<()> {
        if let Some(idx) = self.find_chunk_index(ChunkType::BaseScaffold) {
            self.index.image_v4 = parse_v4_bitstream_header(&self.read_chunk(idx)?);
        }
        if let Some(idx) = self.find_chunk_index(ChunkType::AudioTokens) {
            let blob = self.read_chunk(idx)?;
            if let Some((aud4, chunks)) = parse_audio_v4_stream(&blob) {
                self.index.audio_v4 = Some(aud4);
                self.index.audio_chunks = chunks;
            } else if let Some((aud5, chunks)) = parse_audio_v5_stream(&blob) {
                self.index.audio_v5 = Some(aud5);
                self.index.audio_chunks = chunks;
            }
        }
        if self.header.media_type == "video"
            && self.header.extra.get("codec").and_then(|v| v.as_str()) == Some("omni_video_dcvc_uf")
        {
            if let Some(idx) = self.find_chunk_index(ChunkType::VideoBaseStream) {
                let (enc_sz, gops) = index_dcvc_video_gops(&self.read_chunk(idx)?, self.header.fps);
                self.index.video_encoded_size = enc_sz;
                self.index.video_gops = gops;
            }
        }
        Ok(())
    }

    pub fn chunk_count(&self) -> usize {
        self.index.chunks.len()
    }

    pub fn find_chunk_index(&self, t: ChunkType) -> Option<usize> {
        self.index
            .chunks
            .iter()
            .find(|c| c.chunk_type == t as u8)
            .map(|c| c.index)
    }

    pub fn read_chunk(&self, index: usize) -> Result<Vec<u8>> {
        let e = self.index.chunks.get(index).ok_or(OmniError::OutOfRange {
            index,
            len: self.index.chunks.len(),
        })?;
        let slice = &self.raw[e.payload_offset..e.payload_offset + e.payload_len];
        if e.compressed {
            zstd::stream::decode_all(slice).map_err(|err| OmniError::Zstd(err.to_string()))
        } else {
            Ok(slice.to_vec())
        }
    }

    pub fn get_chunk(&self, t: ChunkType) -> Result<Option<Vec<u8>>> {
        self.find_chunk_index(t).map(|i| self.read_chunk(i)).transpose()
    }

    pub fn compression_ratio(&self) -> f64 {
        if self.header.original_size_bytes > 0 && !self.raw.is_empty() {
            (self.header.original_size_bytes as f64) / (self.raw.len() as f64)
        } else {
            0.0
        }
    }

    pub fn seek_ms(&self, target_ms: u64) -> SeekResult {
        if self.header.media_type == "video" && !self.index.video_gops.is_empty() {
            let chunk_index = self.find_chunk_index(ChunkType::VideoBaseStream).unwrap_or(0);
            let chosen = self
                .index
                .video_gops
                .iter()
                .take_while(|g| target_ms >= g.start_ms)
                .last()
                .unwrap_or(&self.index.video_gops[0]);
            return SeekResult {
                found: true,
                media_type: "video".into(),
                chunk_index,
                sub_index: chosen.gop_index,
                start_ms: chosen.start_ms,
                end_ms: chosen.end_ms,
                frame_index: chosen.start_frame,
                byte_offset: 0,
                byte_length: chosen.i_frame_bytes + chosen.dcvc_chunk_bytes.iter().sum::<usize>(),
            };
        }
        if self.header.media_type == "audio" && !self.index.audio_chunks.is_empty() {
            let chunk_index = self.find_chunk_index(ChunkType::AudioTokens).unwrap_or(0);
            let chosen = self
                .index
                .audio_chunks
                .iter()
                .take_while(|c| target_ms >= c.start_ms)
                .last()
                .unwrap_or(&self.index.audio_chunks[0]);
            return SeekResult {
                found: true,
                media_type: "audio".into(),
                chunk_index,
                sub_index: chosen.sub_index,
                start_ms: chosen.start_ms,
                end_ms: chosen.end_ms,
                frame_index: chosen.start_frame,
                byte_offset: chosen.byte_offset,
                byte_length: chosen.byte_len,
            };
        }
        if let Some(first) = self.index.chunks.first() {
            return SeekResult {
                found: true,
                media_type: self.header.media_type.clone(),
                chunk_index: first.index,
                sub_index: 0,
                start_ms: 0,
                end_ms: self.header.duration_ms.max(0) as u64,
                frame_index: 0,
                byte_offset: first.payload_offset,
                byte_length: first.payload_len,
            };
        }
        SeekResult {
            found: false,
            media_type: self.header.media_type.clone(),
            chunk_index: 0,
            sub_index: 0,
            start_ms: 0,
            end_ms: 0,
            frame_index: 0,
            byte_offset: 0,
            byte_length: 0,
        }
    }
}
