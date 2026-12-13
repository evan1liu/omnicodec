//! OmniCodec Native Standalone Runtime (`omni_runtime`).
//!
//! Zero-Python, zero-PyTorch native Rust runtime providing:
//!   - Bit-exact `.omni` binary container parser & CRC-32 validator
//!   - O(1) chunk index & streaming audio/video GOP random-access seeker
//!   - Bit-exact `constriction` 0.5.0 rANS entropy decoder/encoder
//!   - Dynamic ONNX Runtime (`ort`) bridge (CoreML / DirectML / CUDA / CPU)
//!   - Panic-safe C-ABI (`include/omni_runtime.h`) for Swift, C++, Objective-C, JNI, and C apps

pub mod container;
pub mod ffi;
pub mod ort_bridge;
pub mod rans;

pub use container::{
    AudioChunkIndexEntry, ChunkCompression, ChunkIndexEntry, ChunkType, OmniContainer, OmniError,
    OmniHeader, OmniRoute, OmniStreamIndex, OmniV3BitstreamHeader, Result, SeekResult,
    VideoGopIndexEntry, FORMAT_VERSION, MAGIC, MAGIC_V3,
};
pub use ort_bridge::{discover_ort_dylib, run_onnx_f32_inference, OrtInferenceSummary};
pub use rans::{
    build_dcvc_scale_table_128, build_scale_table_64, decode_categorical_rans,
    decode_quantized_gaussian_rans, decode_v3_binary_mask, decode_v3_gain_map,
    encode_categorical_rans, encode_quantized_gaussian_rans, quantize_scales_deterministic_64,
    GAIN_LUT,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::ptr;

    #[test]
    fn test_categorical_and_gaussian_rans_roundtrip() {
        let pmf = [0.05, 0.10, 0.40, 0.20, 0.10, 0.08, 0.04, 0.03];
        let syms: Vec<usize> = (0..256).map(|i| (i * 7 + 3) % pmf.len()).collect();
        let blob = encode_categorical_rans(&syms, &pmf).unwrap();
        let dec = decode_categorical_rans(&blob, &pmf, syms.len()).unwrap();
        assert_eq!(syms, dec);

        let g_syms: Vec<i32> = (-32..32).map(|v| (v * 3) % 63).collect();
        let means: Vec<f64> = g_syms.iter().enumerate().map(|(i, _)| ((i % 7) as f64 - 3.0) * 0.25).collect();
        let raw_scales: Vec<f64> = (0..g_syms.len()).map(|i| 0.2 + (i as f64) * 0.15).collect();
        let stds = quantize_scales_deterministic_64(&raw_scales);
        let g_blob = encode_quantized_gaussian_rans(&g_syms, -63, 63, &means, &stds).unwrap();
        let g_dec = decode_quantized_gaussian_rans(&g_blob, -63, 63, &means, &stds).unwrap();
        assert_eq!(g_syms, g_dec);
    }

    #[test]
    fn test_container_crc_and_ffi_roundtrip() {
        // Construct a valid minimal .omni container in Rust and verify parser + CRC rejection + C-ABI
        let hdr_map = rmpv::Value::Map(vec![
            (rmpv::Value::from("route"), rmpv::Value::from(12u64)),
            (rmpv::Value::from("media_type"), rmpv::Value::from("image")),
            (rmpv::Value::from("route_name"), rmpv::Value::from("IMAGE_PHOTO")),
            (rmpv::Value::from("quality"), rmpv::Value::from(55u64)),
            (rmpv::Value::from("w"), rmpv::Value::from(640u64)),
            (rmpv::Value::from("h"), rmpv::Value::from(480u64)),
            (rmpv::Value::from("fps"), rmpv::Value::from(0.0f64)),
            (rmpv::Value::from("sr"), rmpv::Value::from(0u64)),
            (rmpv::Value::from("ch"), rmpv::Value::from(0u64)),
            (rmpv::Value::from("dur"), rmpv::Value::from(0u64)),
            (rmpv::Value::from("orig_sz"), rmpv::Value::from(123456u64)),
            (rmpv::Value::from("orig_fmt"), rmpv::Value::from(".png")),
            (rmpv::Value::from("model"), rmpv::Value::from("omni-image-v3-dual-system-rans")),
            (rmpv::Value::from("extra"), rmpv::Value::Map(vec![])),
        ]);
        let mut hdr_raw = Vec::new();
        rmpv::encode::write_value(&mut hdr_raw, &hdr_map).unwrap();
        let hdr_zstd = zstd::stream::encode_all(&hdr_raw[..], 3).unwrap();

        let payload = b"hello_omni_chunk_payload_for_testing_zstd_and_raw".to_vec();
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.push(FORMAT_VERSION);
        out.push(0);
        out.push(12);
        out.extend_from_slice(&(hdr_zstd.len() as u32).to_be_bytes());
        out.extend_from_slice(&hdr_zstd);
        out.extend_from_slice(&1u16.to_be_bytes());
        out.push(ChunkType::BaseScaffold as u8);
        out.push(ChunkCompression::Raw as u8);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(&payload);
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_be_bytes());

        let parsed = OmniContainer::from_bytes(out.clone()).unwrap();
        assert_eq!(parsed.header.width, 640);
        assert_eq!(parsed.header.height, 480);
        assert_eq!(parsed.header.route_name, "IMAGE_PHOTO");
        assert_eq!(parsed.read_chunk(0).unwrap(), payload);

        // Corrupt 1 byte -> must reject CRC
        let mut corrupted = out.clone();
        corrupted[12] ^= 0xFF;
        assert!(matches!(
            OmniContainer::from_bytes(corrupted),
            Err(OmniError::CrcMismatch { .. })
        ));

        // Exercise C-ABI
        unsafe {
            let ver = CStr::from_ptr(ffi::omni_runtime_version()).to_str().unwrap();
            assert!(!ver.is_empty());

            let mut handle: *mut ffi::OmniHandle = ptr::null_mut();
            let rc = ffi::omni_open_buffer(out.as_ptr(), out.len(), &mut handle);
            assert_eq!(rc, ffi::OMNI_OK);
            assert_eq!(ffi::omni_chunk_count(handle), 1);

            let mut hdr_json_ptr = ptr::null_mut();
            assert_eq!(ffi::omni_get_header_json(handle, &mut hdr_json_ptr), ffi::OMNI_OK);
            let hdr_json = CStr::from_ptr(hdr_json_ptr).to_str().unwrap().to_string();
            ffi::omni_free_string(hdr_json_ptr);
            assert!(hdr_json.contains("IMAGE_PHOTO"));

            let mut buf_ptr = ptr::null_mut();
            let mut buf_len = 0usize;
            let mut ctype = 0u8;
            assert_eq!(
                ffi::omni_read_chunk(handle, 0, &mut buf_ptr, &mut buf_len, &mut ctype),
                ffi::OMNI_OK
            );
            assert_eq!(ctype, ChunkType::BaseScaffold as u8);
            assert_eq!(std::slice::from_raw_parts(buf_ptr, buf_len), &payload[..]);
            ffi::omni_free_buffer(buf_ptr, buf_len);

            ffi::omni_close(handle);

            // Non-existent file returns IO error cleanly
            let bad = CString::new("/nonexistent/path/test.omni").unwrap();
            let mut bad_h = ptr::null_mut();
            assert_eq!(ffi::omni_open_file(bad.as_ptr(), &mut bad_h), ffi::OMNI_ERR_IO);
        }
    }
}
