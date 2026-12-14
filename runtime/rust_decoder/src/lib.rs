//! OmniCodec Pure 2026 V4 Native Standalone Runtime (`omni_runtime`).
//!
//! Zero-Python, zero-PyTorch, zero-VLM-on-decode native Rust runtime providing:
//!   - Bit-exact `.omni` binary container parser & CRC-32 validator
//!   - Pure 2026 V4 header parsers:
//!       * Image: `OMV4` (Microsoft CVPR 2026 `DCVC-UF-Intra` + Sparse 8x detail residual)
//!       * Audio: `OA4\x01` (April 2026 `MOSS-Audio-Tokenizer-v2`, 48 kHz Native Stereo, 12.5 Hz, 32-layer RLFQ)
//!       * Video: `DCVC-UF HT-L` (120.54M, `v2` zero-drift 8-frame chunks, ~2s GOP streaming seek)
//!   - Bit-exact `constriction` 0.5.0 Universal Zero-Drift rANS entropy decoder/encoder
//!   - Dynamic ONNX Runtime (`ort`) bridge (CoreML / DirectML / CUDA / CPU)
//!   - Panic-safe C-ABI (`include/omni_runtime.h`) for Swift, C++, Objective-C, JNI, and C apps

pub mod container;
pub mod ffi;
pub mod ort_bridge;
pub mod rans;

pub use container::{
    parse_audio_v4_stream, parse_audio_v5_stream, parse_v4_bitstream_header,
    parse_video_chunk_v2_header, AudioChunkIndexEntry, ChunkCompression, ChunkIndexEntry,
    ChunkType, OmniAudioV4Header, OmniAudioV5Header, OmniContainer, OmniError, OmniHeader,
    OmniRoute, OmniStreamIndex, OmniV4BitstreamHeader, Result, SeekResult, VideoChunkV2Header,
    VideoGopIndexEntry, AUDIO_V4_CHANNELS, AUDIO_V4_DOWNSAMPLE, AUDIO_V4_FRAME_MS,
    AUDIO_V4_SAMPLE_RATE, AUDIO_V5_ADAPTER_PREFIX_BYTES, FORMAT_V4, FORMAT_VERSION, MAGIC,
    MAGIC_AUD4, MAGIC_AUD5, MAGIC_V4, MODEL_AUDIO_V4_PREDICTOR, MODEL_AUDIO_V5_ADAPTER,
    MODEL_AUDIO_V5_TEMPORAL, MODEL_IMAGE_BASE_DECODER, MODEL_IMAGE_RES8_DECODER,
    MODEL_IMAGE_RES8_PRIOR, MODEL_VIDEO_DCVC_UF_DECODER, VIDEO_HTL_FRAME_DELAY,
    VIDEO_V2_ZERO_DRIFT_FLAG,
};
pub use ort_bridge::{
    discover_ort_dylib, run_onnx_f32_inference, run_onnx_i64_inference, OrtInferenceSummary,
    V4DecoderModelSpec, V4_DECODER_MODELS,
};
pub use rans::{
    build_dcvc_scale_table_128, build_zd_image_ch_table, build_zd_image_sp_table,
    build_zd_video_ch_table, build_zd_video_sp_table, decode_categorical_rans,
    decode_quantized_gaussian_rans, decode_v4_gain_map, decode_zd_image_tensor_rans,
    decode_zd_video_v2_y_rans, encode_categorical_rans, encode_quantized_gaussian_rans,
    encode_v4_gain_map, unpack_audio_v4_10bit_codes, DMCI_CH_Y, GAIN_LUT, HTL_CH_Y,
    INTRA_MAX_R8_SYM, INTRA_MAX_Y_SYM, RES8_CHANNELS, VIDEO_MAX_Y_SYM,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::ptr;

    fn pack_test_omni(route: u8, media_type: &str, route_name: &str, model: &str, sr: u64, ch: u64, dur: u64, chunk_type: ChunkType, payload: &[u8]) -> Vec<u8> {
        let hdr_map = rmpv::Value::Map(vec![
            (rmpv::Value::from("route"), rmpv::Value::from(u64::from(route))),
            (rmpv::Value::from("media_type"), rmpv::Value::from(media_type)),
            (rmpv::Value::from("route_name"), rmpv::Value::from(route_name)),
            (rmpv::Value::from("quality"), rmpv::Value::from(50u64)),
            (rmpv::Value::from("w"), rmpv::Value::from(640u64)),
            (rmpv::Value::from("h"), rmpv::Value::from(480u64)),
            (rmpv::Value::from("fps"), rmpv::Value::from(30.0f64)),
            (rmpv::Value::from("sr"), rmpv::Value::from(sr)),
            (rmpv::Value::from("ch"), rmpv::Value::from(ch)),
            (rmpv::Value::from("dur"), rmpv::Value::from(dur)),
            (rmpv::Value::from("orig_sz"), rmpv::Value::from(123456u64)),
            (rmpv::Value::from("orig_fmt"), rmpv::Value::from(".png")),
            (rmpv::Value::from("model"), rmpv::Value::from(model)),
            (rmpv::Value::from("extra"), rmpv::Value::Map(vec![
                (rmpv::Value::from("codec"), rmpv::Value::from("omni_video_dcvc_uf")),
            ])),
        ]);
        let mut hdr_raw = Vec::new();
        rmpv::encode::write_value(&mut hdr_raw, &hdr_map).unwrap();
        let hdr_zstd = zstd::stream::encode_all(&hdr_raw[..], 3).unwrap();

        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.push(FORMAT_VERSION);
        out.push(0);
        out.push(route);
        out.extend_from_slice(&(hdr_zstd.len() as u32).to_be_bytes());
        out.extend_from_slice(&hdr_zstd);
        out.extend_from_slice(&1u16.to_be_bytes());
        out.push(chunk_type as u8);
        out.push(ChunkCompression::Raw as u8);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(payload);
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    #[test]
    fn test_categorical_gain_and_gaussian_rans_roundtrip() {
        let pmf = [0.05, 0.10, 0.40, 0.20, 0.10, 0.08, 0.04, 0.03];
        let syms: Vec<usize> = (0..256).map(|i| (i * 7 + 3) % pmf.len()).collect();
        let blob = encode_categorical_rans(&syms, &pmf).unwrap();
        let dec = decode_categorical_rans(&blob, &pmf, syms.len()).unwrap();
        assert_eq!(syms, dec);

        // OmniImage-V4 spatial gain map (little-endian uint16 probability table)
        let g_blob = encode_v4_gain_map(&syms).unwrap();
        let g_dec = decode_v4_gain_map(&g_blob, 16, 16).unwrap();
        assert_eq!(syms, g_dec);

        // QuantizedGaussian rANS using DCVC-UF 128-level scale table
        let scale_tbl = build_dcvc_scale_table_128();
        let g_syms: Vec<i32> = (-64..64).map(|v| (v * 3) % 127).collect();
        let means = vec![0.0f64; g_syms.len()];
        let stds: Vec<f64> = (0..g_syms.len()).map(|i| scale_tbl[i % scale_tbl.len()]).collect();
        let qg_blob = encode_quantized_gaussian_rans(&g_syms, -127, 127, &means, &stds).unwrap();
        let qg_dec = decode_quantized_gaussian_rans(&qg_blob, -127, 127, &means, &stds).unwrap();
        assert_eq!(g_syms, qg_dec);
    }

    #[test]
    fn test_v4_image_audio_video_headers_and_ffi_roundtrip() {
        // 1. OmniImage-V4 ("OMV4") 27-byte header + gain map + FFI
        let gain_syms: Vec<usize> = (0..16).map(|i| i % 8).collect();
        let g_bytes = encode_v4_gain_map(&gain_syms).unwrap();
        let z_bytes = vec![0u8; 8];
        let y_bytes = vec![0u8; 1]; // zero-residual marker
        let mut omv4 = Vec::new();
        omv4.extend_from_slice(MAGIC_V4);
        omv4.push(FORMAT_V4);
        omv4.extend_from_slice(&64u16.to_be_bytes());
        omv4.extend_from_slice(&64u16.to_be_bytes());
        omv4.push(38u8); // QP
        omv4.push(0x00u8); // flags: no res8, non-uniform gain
        omv4.extend_from_slice(&(g_bytes.len() as u32).to_be_bytes());
        omv4.extend_from_slice(&(z_bytes.len() as u32).to_be_bytes());
        omv4.extend_from_slice(&(y_bytes.len() as u32).to_be_bytes());
        omv4.extend_from_slice(&0u32.to_be_bytes());
        omv4.extend_from_slice(&g_bytes);
        omv4.extend_from_slice(&z_bytes);
        omv4.extend_from_slice(&y_bytes);

        let img_omni = pack_test_omni(
            12, "image", "IMAGE_PHOTO", "omni-image-v4-dcvc-uf-qwen4-rans", 0, 0, 0,
            ChunkType::BaseScaffold, &omv4,
        );
        let parsed = OmniContainer::from_bytes(img_omni.clone()).unwrap();
        let v4 = parsed.index.image_v4.as_ref().unwrap();
        assert_eq!(v4.orig_h, 64);
        assert_eq!(v4.orig_w, 64);
        assert_eq!(v4.qp, 38);
        assert_eq!(decode_v4_gain_map(&omv4[v4.gain_offset..v4.z_offset], 4, 4).unwrap(), gain_syms);

        // Corrupt 1 byte -> must reject CRC
        let mut corrupted = img_omni.clone();
        corrupted[12] ^= 0xFF;
        assert!(matches!(
            OmniContainer::from_bytes(corrupted),
            Err(OmniError::CrcMismatch { .. })
        ));

        // 2. OmniAudio-V4 ("OA4\x01") 48 kHz stereo predictor rANS container + seek
        let mut oa4 = Vec::new();
        oa4.extend_from_slice(MAGIC_AUD4);
        oa4.push(32u8); // 32 codebooks
        oa4.push(1u8);  // coded_with_predictor
        oa4.extend_from_slice(&128u16.to_be_bytes()); // 128 frames @ 12.5 Hz = 10.24s/window
        oa4.extend_from_slice(&300u32.to_be_bytes()); // 300 frames = 24.0s
        oa4.extend_from_slice(&1.0f32.to_be_bytes());
        oa4.extend_from_slice(&(48_000u32 * 24).to_be_bytes());
        oa4.extend_from_slice(&3u16.to_be_bytes()); // 3 windows
        for ci in 0..3u32 {
            let dummy = vec![(ci as u8) + 1; 24];
            oa4.extend_from_slice(&(dummy.len() as u32).to_be_bytes());
            oa4.extend_from_slice(&dummy);
        }
        let aud_omni = pack_test_omni(
            21, "audio", "AUDIO_MUSIC", "omni-audio-v4-moss-v2-predictor-rans", 48_000, 2, 24_000,
            ChunkType::AudioTokens, &oa4,
        );
        let parsed_a = OmniContainer::from_bytes(aud_omni.clone()).unwrap();
        let a4 = parsed_a.index.audio_v4.as_ref().unwrap();
        assert_eq!(a4.sample_rate, 48_000);
        assert_eq!(a4.channels, 2);
        assert_eq!(a4.n_codebooks, 32);
        assert_eq!(parsed_a.index.audio_chunks.len(), 3);
        assert_eq!(parsed_a.seek_ms(12_000).sub_index, 1);
        assert_eq!(parsed_a.seek_ms(22_000).sub_index, 2);

        // 3. Exercise C-ABI for both Image V4 & Audio V4
        unsafe {
            let ver = CStr::from_ptr(ffi::omni_runtime_version()).to_str().unwrap();
            assert_eq!(ver, "0.4.0");

            let mut h_img: *mut ffi::OmniHandle = ptr::null_mut();
            assert_eq!(ffi::omni_open_buffer(img_omni.as_ptr(), img_omni.len(), &mut h_img), ffi::OMNI_OK);
            let mut v4_c = std::mem::zeroed::<ffi::OmniV4ImageHeaderC>();
            assert_eq!(ffi::omni_parse_v4_image_header(h_img, &mut v4_c), ffi::OMNI_OK);
            assert_eq!(v4_c.orig_h, 64);
            assert_eq!(v4_c.qp, 38);
            ffi::omni_close(h_img);

            let mut h_aud: *mut ffi::OmniHandle = ptr::null_mut();
            assert_eq!(ffi::omni_open_buffer(aud_omni.as_ptr(), aud_omni.len(), &mut h_aud), ffi::OMNI_OK);
            let mut a4_c = std::mem::zeroed::<ffi::OmniAudioV4HeaderC>();
            assert_eq!(ffi::omni_parse_v4_audio_header(h_aud, &mut a4_c), ffi::OMNI_OK);
            assert_eq!(a4_c.sample_rate, 48_000);
            assert_eq!(a4_c.n_codebooks, 32);
            let mut seek_c = std::mem::zeroed::<ffi::OmniSeekResultC>();
            assert_eq!(ffi::omni_seek_ms(h_aud, 12_000, &mut seek_c), ffi::OMNI_OK);
            assert_eq!(seek_c.found, 1);
            assert_eq!(seek_c.sub_index, 1);
            ffi::omni_close(h_aud);

            // Non-existent file returns IO error cleanly
            let bad = CString::new("/nonexistent/path/test.omni").unwrap();
            let mut bad_h = ptr::null_mut();
            assert_eq!(ffi::omni_open_file(bad.as_ptr(), &mut bad_h), ffi::OMNI_ERR_IO);
        }

        // 4. Verify OmniAudio-V5 (OA5\x01) + VideoHdrMetadata (ChunkType=14)
        let mut oa5 = Vec::new();
        oa5.extend_from_slice(MAGIC_AUD5);
        oa5.extend_from_slice(&[1, 8]);
        oa5.extend_from_slice(&128u16.to_be_bytes());
        oa5.extend_from_slice(&2u16.to_be_bytes());
        oa5.extend_from_slice(&256u32.to_be_bytes());
        oa5.extend_from_slice(&1.0f32.to_be_bytes());
        oa5.extend_from_slice(&(256u32 * 3840).to_be_bytes());
        oa5.extend_from_slice(&12u16.to_be_bytes());
        oa5.extend_from_slice(&32u16.to_be_bytes());
        oa5.extend_from_slice(&vec![0u8; 128 + 32 + 12]);
        oa5.extend_from_slice(&2u16.to_be_bytes());
        for ci in 0..2u32 {
            oa5.extend_from_slice(&20u32.to_be_bytes());
            oa5.extend_from_slice(&vec![(ci as u8) + 9; 20]);
        }
        let parsed_a5 = OmniContainer::from_bytes(pack_test_omni(
            21, "audio", "AUDIO_MUSIC", "omni-audio-v5-qwen3-omni-hyper", 48_000, 2, 20_480, ChunkType::AudioTokens, &oa5,
        )).unwrap();
        assert_eq!(parsed_a5.index.audio_v5.as_ref().unwrap().n_drift_chunks, 2);
        assert_eq!(parsed_a5.seek_ms(12_000).sub_index, 1);
        let parsed_hdr = OmniContainer::from_bytes(pack_test_omni(
            32, "video", "VIDEO_GENERAL", "omni-video-dcvc-uf-htl", 0, 0, 1000, ChunkType::VideoHdrMetadata, b"{\"dv_profile\":8}",
        )).unwrap();
        assert!(parsed_hdr.find_chunk_index(ChunkType::VideoHdrMetadata).is_some());

        // 5. Verify Pure 2026 V4/V5/V6 model registry has ZERO VLM on decode
        assert_eq!(V4_DECODER_MODELS.len(), 8);
        assert!(V4_DECODER_MODELS.iter().all(|m| !m.requires_vlm_on_decode));

        // 6. Verify OmniAudio-V6 Zero-Drift 4x4 block-skip rANS decode roundtrip
        let idx_raw = vec![0u8, 2u8, 0u8, 0u8]; // c=2, bh=1, bw=2 -> 1 active 4x4 block at (ch=0, bx=1)
        let idx_z = zstd::stream::encode_all(&idx_raw[..], 3).unwrap();
        let syms_in: Vec<i32> = (-8..8).collect();
        let rans_b = rans::encode_quantized_gaussian_rans(&syms_in, -127, 127, &vec![0.0; 16], &vec![0.65; 16]).unwrap();
        let mut blob = Vec::new();
        blob.push(2u8);
        blob.extend_from_slice(&(idx_z.len() as u32).to_be_bytes());
        blob.extend_from_slice(&idx_z);
        blob.extend_from_slice(&rans_b);
        let dec = rans::decode_zd_audio_v6_y_rans(&blob, 2, 4, 8).unwrap();
        assert_eq!(dec.len(), 64);
        assert_eq!(dec[0], 0);
        assert_eq!(dec[4], -8);
        assert_eq!(dec[3 * 8 + 7], 7);
    }
}
