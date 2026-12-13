//! Bit-exact `.omni` binary container parser, streaming chunk index, and audio/video seeker.
//! Wire layout matches `omnicodec/container.py` byte-for-byte.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Number as JsonNumber, Value as JsonValue};
use thiserror::Error;

pub const MAGIC: &[u8; 4] = b"OMNI";
pub const FORMAT_VERSION: u8 = 1;
pub const MAGIC_V3: &[u8; 2] = b"O3";
pub const DEFAULT_AUDIO_HOP_LENGTH: u64 = 512;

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniV3BitstreamHeader {
    pub orig_h: u16,
    pub orig_w: u16,
    pub padded_h: u32,
    pub padded_w: u32,
    pub gain_bytes: u32,
    pub z_bytes: u32,
    pub y_bytes: u32,
    pub res8_mask_bytes: u32,
    pub res8_bytes: u32,
    pub gain_offset: usize,
    pub z_offset: usize,
    pub y_offset: usize,
    pub res8_mask_offset: usize,
    pub res8_offset: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioChunkIndexEntry {
    pub sub_index: usize,
    pub channel_stream: String,
    pub num_codebooks: u8,
    pub t_frames: u32,
    pub rans_subchunk_frames: u32,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniStreamIndex {
    pub total_bytes: usize,
    pub header_bytes: usize,
    pub stored_chunk_sizes: BTreeMap<String, usize>,
    pub chunks: Vec<ChunkIndexEntry>,
    pub image_v3: Option<OmniV3BitstreamHeader>,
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
        rmpv::Value::Integer(i) => i.as_i64().map(JsonNumber::from).or_else(|| i.as_u64().map(JsonNumber::from)).map(JsonValue::Number).unwrap_or(JsonValue::Null),
        rmpv::Value::F32(f) => JsonNumber::from_f64(f64::from(*f)).map(JsonValue::Number).unwrap_or(JsonValue::Null),
        rmpv::Value::F64(f) => JsonNumber::from_f64(*f).map(JsonValue::Number).unwrap_or(JsonValue::Null),
        rmpv::Value::String(s) => JsonValue::String(s.as_str().unwrap_or_default().to_string()),
        rmpv::Value::Binary(b) => serde_json::json!({"__omni_bin_len": b.len()}),
        rmpv::Value::Array(arr) => JsonValue::Array(arr.iter().map(rmpv_to_json).collect()),
        rmpv::Value::Map(entries) => JsonValue::Object(
            entries.iter().map(|(k, v)| (k.as_str().map(str::to_string).unwrap_or_else(|| k.to_string()), rmpv_to_json(v))).collect()
        ),
        rmpv::Value::Ext(tag, d) => serde_json::json!({"__ext_tag": tag, "__ext_len": d.len()}),
    }
}

fn rmpv_get<'a>(val: &'a rmpv::Value, key: &str) -> Option<&'a rmpv::Value> {
    if let rmpv::Value::Map(entries) = val {
        entries.iter().find(|(k, _)| k.as_str() == Some(key)).map(|(_, v)| v)
    } else { None }
}

fn u16_be(b: &[u8], off: usize) -> Result<u16> {
    let s = b.get(off..off + 2).ok_or_else(|| OmniError::Format(format!("EOF u16 @{off}")))?;
    Ok(u16::from_be_bytes([s[0], s[1]]))
}

fn u32_be(b: &[u8], off: usize) -> Result<u32> {
    let s = b.get(off..off + 4).ok_or_else(|| OmniError::Format(format!("EOF u32 @{off}")))?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

pub fn parse_v3_bitstream_header(blob: &[u8]) -> Option<OmniV3BitstreamHeader> {
    if blob.len() < 26 || &blob[0..2] != MAGIC_V3 { return None; }
    let orig_h = u16::from_be_bytes([blob[2], blob[3]]);
    let orig_w = u16::from_be_bytes([blob[4], blob[5]]);
    let [gain_bytes, z_bytes, y_bytes, res8_mask_bytes, res8_bytes] = [6, 10, 14, 18, 22]
        .map(|o| u32::from_be_bytes([blob[o], blob[o + 1], blob[o + 2], blob[o + 3]]));
    let gain_offset = 26usize;
    let z_offset = gain_offset.checked_add(gain_bytes as usize)?;
    let y_offset = z_offset.checked_add(z_bytes as usize)?;
    let res8_mask_offset = y_offset.checked_add(y_bytes as usize)?;
    let res8_offset = res8_mask_offset.checked_add(res8_mask_bytes as usize)?;
    if res8_offset.checked_add(res8_bytes as usize)? > blob.len() { return None; }
    let (oh, ow) = (u32::from(orig_h), u32::from(orig_w));
    Some(OmniV3BitstreamHeader {
        orig_h, orig_w, padded_h: oh + (64 - (oh % 64)) % 64, padded_w: ow + (64 - (ow % 64)) % 64,
        gain_bytes, z_bytes, y_bytes, res8_mask_bytes, res8_bytes,
        gain_offset, z_offset, y_offset, res8_mask_offset, res8_offset,
    })
}

fn index_chunked_audio_stream(blob: &[u8], base_off: usize, stream: &str, sr: u64, hop: u64) -> Vec<AudioChunkIndexEntry> {
    if blob.len() < 4 { return Vec::new(); }
    let n = u32::from_be_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
    let (mut off, mut cur_frame, sr_s) = (4usize, 0u64, sr.max(1));
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        if off + 4 > blob.len() { return Vec::new(); }
        let clen = u32::from_be_bytes([blob[off], blob[off + 1], blob[off + 2], blob[off + 3]]) as usize;
        off += 4;
        if off + clen > blob.len() || clen < 9 { return Vec::new(); }
        let sub = &blob[off..off + clen];
        let t_frames = u32::from_be_bytes([sub[1], sub[2], sub[3], sub[4]]);
        let next_frame = cur_frame + u64::from(t_frames);
        out.push(AudioChunkIndexEntry {
            sub_index: idx, channel_stream: stream.into(), num_codebooks: sub[0], t_frames,
            rans_subchunk_frames: u32::from_be_bytes([sub[5], sub[6], sub[7], sub[8]]),
            start_frame: cur_frame, start_ms: (cur_frame * hop * 1000) / sr_s,
            end_ms: (next_frame * hop * 1000) / sr_s, byte_offset: base_off + off, byte_len: clen,
        });
        cur_frame = next_frame;
        off += clen;
    }
    if off == blob.len() { out } else { Vec::new() }
}

fn index_dcvc_video_gops(blob: &[u8], fps: f64) -> (Option<[i64; 2]>, Vec<VideoGopIndexEntry>) {
    let Ok(val) = rmpv::decode::read_value(&mut std::io::Cursor::new(blob)) else { return (None, Vec::new()); };
    let (ew, eh) = (rmpv_get(&val, "ew").and_then(|v| v.as_i64()).unwrap_or(0), rmpv_get(&val, "eh").and_then(|v| v.as_i64()).unwrap_or(0));
    let enc_sz = (ew > 0 && eh > 0).then_some([ew, eh]);
    let Some(rmpv::Value::Array(gops)) = rmpv_get(&val, "gops") else { return (enc_sz, Vec::new()); };
    let fps_s = if fps > 0.0 { fps } else { 24.0 };
    let mut cur_frame = 0u64;
    let entries = gops.iter().enumerate().map(|(gi, gop)| {
        let i_frame_bytes = match rmpv_get(gop, "i_frame") { Some(rmpv::Value::Binary(b)) => b.len(), _ => 0 };
        let chunk_sizes: Vec<usize> = match rmpv_get(gop, "chunks") {
            Some(rmpv::Value::Array(a)) => a.iter().map(|c| if let rmpv::Value::Binary(b) = c { b.len() } else { 0 }).collect(),
            _ => Vec::new(),
        };
        let p_frames: u64 = match rmpv_get(gop, "valids") {
            Some(rmpv::Value::Array(v)) => v.iter().filter_map(|x| x.as_u64()).sum(),
            _ => (chunk_sizes.len() as u64) * 8,
        };
        let fc = 1 + p_frames;
        let e = VideoGopIndexEntry {
            gop_index: gi, start_frame: cur_frame, frame_count: fc,
            start_ms: ((cur_frame as f64) * 1000.0 / fps_s).round() as u64,
            end_ms: (((cur_frame + fc) as f64) * 1000.0 / fps_s).round() as u64,
            i_frame_bytes, dcvc_chunk_count: chunk_sizes.len(), dcvc_chunk_bytes: chunk_sizes,
        };
        cur_frame += fc;
        e
    }).collect();
    (enc_sz, entries)
}

impl OmniContainer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> { Self::from_bytes(fs::read(path)?) }

    pub fn from_bytes(raw: Vec<u8>) -> Result<Self> {
        if raw.len() < 17 { return Err(OmniError::Format("Container too short (< 17 bytes)".into())); }
        if &raw[0..4] != MAGIC { return Err(OmniError::Format(format!("Invalid magic: {:?}", &raw[0..4]))); }
        let payload_end = raw.len() - 4;
        let expected_crc = u32_be(&raw, payload_end)?;
        let actual_crc = crc32fast::hash(&raw[..payload_end]);
        if actual_crc != expected_crc { return Err(OmniError::CrcMismatch { actual: actual_crc, expected: expected_crc }); }

        let (version, flags, route_byte) = (raw[4], raw[5], raw[6]);
        if version != FORMAT_VERSION { return Err(OmniError::Format(format!("Unsupported version: {version}"))); }
        let header_len = u32_be(&raw, 7)? as usize;
        let mut offset = 11usize;
        let hdr_zstd = raw.get(offset..offset + header_len).ok_or_else(|| OmniError::Format("Header OOB".into()))?;
        offset += header_len;
        let hdr_mp = zstd::stream::decode_all(hdr_zstd).map_err(|e| OmniError::Zstd(e.to_string()))?;
        let h_json = rmpv_to_json(&rmpv::decode::read_value(&mut std::io::Cursor::new(&hdr_mp)).map_err(|e| OmniError::MsgPack(e.to_string()))?);

        let route_num = h_json.get("route").and_then(|v| v.as_u64()).map(|v| v as u8).unwrap_or(route_byte);
        let route_enum = OmniRoute::from_u8(route_num)?;
        let get_i = |k: &str, d: i64| h_json.get(k).and_then(|v| v.as_i64()).unwrap_or(d);
        let get_s = |k: &str, d: &str| h_json.get(k).and_then(|v| v.as_str()).unwrap_or(d).to_string();
        let header = OmniHeader {
            route: route_num, route_name: get_s("route_name", route_enum.name()),
            media_type: get_s("media_type", route_enum.media_type()),
            quality: get_i("quality", 50), width: get_i("w", 0), height: get_i("h", 0),
            fps: h_json.get("fps").and_then(|v| v.as_f64()).unwrap_or(0.0),
            sample_rate: get_i("sr", 0), channels: get_i("ch", 0), duration_ms: get_i("dur", 0),
            original_size_bytes: get_i("orig_sz", 0), original_format: get_s("orig_fmt", ""),
            model_id: get_s("model", ""), extra: h_json.get("extra").cloned().unwrap_or(JsonValue::Object(JsonMap::new())),
        };

        let num_chunks = u16_be(&raw, offset)? as usize;
        offset += 2;
        let header_bytes = offset;
        let mut stored_chunk_sizes = BTreeMap::from([("HEADER".to_string(), header_bytes)]);
        let mut chunks = Vec::with_capacity(num_chunks);

        for idx in 0..num_chunks {
            if offset + 6 > payload_end { return Err(OmniError::Format(format!("Chunk {idx} truncated"))); }
            let c_type = ChunkType::from_u8(raw[offset])?;
            let comp = ChunkCompression::from_u8(raw[offset + 1])?;
            let c_len = u32_be(&raw, offset + 2)? as usize;
            offset += 6;
            if offset + c_len > payload_end { return Err(OmniError::Format(format!("Chunk {idx} payload OOB"))); }
            chunks.push(ChunkIndexEntry {
                index: idx, chunk_type: c_type as u8, chunk_type_name: c_type.name().into(),
                compressed: comp == ChunkCompression::Zstd, payload_offset: offset, payload_len: c_len,
            });
            *stored_chunk_sizes.entry(c_type.name().into()).or_insert(0) += c_len + 6;
            offset += c_len;
        }

        let total_bytes = raw.len();
        let mut c = Self {
            raw, version, flags, header,
            index: OmniStreamIndex {
                total_bytes, header_bytes, stored_chunk_sizes, chunks,
                image_v3: None, audio_chunks: Vec::new(), video_gops: Vec::new(), video_encoded_size: None,
            },
        };
        c.build_modality_index()?;
        Ok(c)
    }

    fn build_modality_index(&mut self) -> Result<()> {
        if let Some(idx) = self.find_chunk_index(ChunkType::BaseScaffold) {
            self.index.image_v3 = parse_v3_bitstream_header(&self.read_chunk(idx)?);
        }
        if self.header.media_type == "audio" && self.header.extra.get("entropy_coder").and_then(|v| v.as_str()).unwrap_or("").ends_with("_rans") {
            if let Some(idx) = self.find_chunk_index(ChunkType::AudioTokens) {
                let blob = self.read_chunk(idx)?;
                let sr = if self.header.sample_rate > 0 { self.header.sample_rate as u64 } else { 44100 };
                let is_stereo = self.header.extra.get("stereo").and_then(|v| v.as_bool()).unwrap_or(false);
                if is_stereo {
                    if let Some(mid) = self.header.extra.get("mid_bytes").and_then(|v| v.as_u64()).map(|v| v as usize) {
                        if mid <= blob.len() {
                            let mut all = index_chunked_audio_stream(&blob[..mid], 0, "left", sr, DEFAULT_AUDIO_HOP_LENGTH);
                            all.extend(index_chunked_audio_stream(&blob[mid..], mid, "right", sr, DEFAULT_AUDIO_HOP_LENGTH));
                            self.index.audio_chunks = all;
                        }
                    }
                } else {
                    self.index.audio_chunks = index_chunked_audio_stream(&blob, 0, "mono", sr, DEFAULT_AUDIO_HOP_LENGTH);
                }
            }
        }
        if self.header.media_type == "video" && self.header.extra.get("codec").and_then(|v| v.as_str()) == Some("omni_video_dcvc_uf") {
            if let Some(idx) = self.find_chunk_index(ChunkType::VideoBaseStream) {
                let (enc_sz, gops) = index_dcvc_video_gops(&self.read_chunk(idx)?, self.header.fps);
                self.index.video_encoded_size = enc_sz;
                self.index.video_gops = gops;
            }
        }
        Ok(())
    }

    pub fn chunk_count(&self) -> usize { self.index.chunks.len() }
    pub fn find_chunk_index(&self, t: ChunkType) -> Option<usize> { self.index.chunks.iter().find(|c| c.chunk_type == t as u8).map(|c| c.index) }

    pub fn read_chunk(&self, index: usize) -> Result<Vec<u8>> {
        let e = self.index.chunks.get(index).ok_or(OmniError::OutOfRange { index, len: self.index.chunks.len() })?;
        let slice = &self.raw[e.payload_offset..e.payload_offset + e.payload_len];
        if e.compressed { zstd::stream::decode_all(slice).map_err(|err| OmniError::Zstd(err.to_string())) } else { Ok(slice.to_vec()) }
    }

    pub fn get_chunk(&self, t: ChunkType) -> Result<Option<Vec<u8>>> {
        self.find_chunk_index(t).map(|i| self.read_chunk(i)).transpose()
    }

    pub fn compression_ratio(&self) -> f64 {
        if self.header.original_size_bytes > 0 && !self.raw.is_empty() { (self.header.original_size_bytes as f64) / (self.raw.len() as f64) } else { 0.0 }
    }

    pub fn seek_ms(&self, target_ms: u64) -> SeekResult {
        if self.header.media_type == "video" && !self.index.video_gops.is_empty() {
            let chunk_index = self.find_chunk_index(ChunkType::VideoBaseStream).unwrap_or(0);
            let chosen = self.index.video_gops.iter().take_while(|g| target_ms >= g.start_ms).last().unwrap_or(&self.index.video_gops[0]);
            return SeekResult {
                found: true, media_type: "video".into(), chunk_index, sub_index: chosen.gop_index,
                start_ms: chosen.start_ms, end_ms: chosen.end_ms, frame_index: chosen.start_frame,
                byte_offset: 0, byte_length: chosen.i_frame_bytes + chosen.dcvc_chunk_bytes.iter().sum::<usize>(),
            };
        }
        if self.header.media_type == "audio" && !self.index.audio_chunks.is_empty() {
            let chunk_index = self.find_chunk_index(ChunkType::AudioTokens).unwrap_or(0);
            let mut primary = self.index.audio_chunks.iter().filter(|c| c.channel_stream == "mono" || c.channel_stream == "left");
            if let Some(first) = primary.next() {
                let chosen = std::iter::once(first).chain(primary).take_while(|c| target_ms >= c.start_ms).last().unwrap_or(first);
                return SeekResult {
                    found: true, media_type: "audio".into(), chunk_index, sub_index: chosen.sub_index,
                    start_ms: chosen.start_ms, end_ms: chosen.end_ms, frame_index: chosen.start_frame,
                    byte_offset: chosen.byte_offset, byte_length: chosen.byte_len,
                };
            }
        }
        if let Some(first) = self.index.chunks.first() {
            return SeekResult {
                found: true, media_type: self.header.media_type.clone(), chunk_index: first.index, sub_index: 0,
                start_ms: 0, end_ms: self.header.duration_ms.max(0) as u64, frame_index: 0,
                byte_offset: first.payload_offset, byte_length: first.payload_len,
            };
        }
        SeekResult { found: false, media_type: self.header.media_type.clone(), chunk_index: 0, sub_index: 0, start_ms: 0, end_ms: 0, frame_index: 0, byte_offset: 0, byte_length: 0 }
    }
}
