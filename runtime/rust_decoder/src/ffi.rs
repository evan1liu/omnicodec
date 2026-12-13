//! Panic-safe C-ABI bindings matching `include/omni_runtime.h` (Pure 2026 OmniCodec V4).

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use crate::container::{OmniContainer, OmniError};

pub const OMNI_OK: i32 = 0;
pub const OMNI_ERR_INVALID_ARG: i32 = -1;
pub const OMNI_ERR_IO: i32 = -2;
pub const OMNI_ERR_FORMAT: i32 = -3;
pub const OMNI_ERR_CRC: i32 = -4;
pub const OMNI_ERR_OUT_OF_RANGE: i32 = -5;
pub const OMNI_ERR_RANS: i32 = -6;
pub const OMNI_ERR_ORT: i32 = -7;
pub const OMNI_ERR_INTERNAL: i32 = -99;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl AsRef<str>) {
    let clean = msg.as_ref().replace('\0', " ");
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::new(clean).unwrap_or_else(|_| CString::new("error").unwrap());
    });
}

fn clear_last_error() {
    set_last_error("");
}

fn map_err(err: OmniError) -> i32 {
    let code = match &err {
        OmniError::Io(_) => OMNI_ERR_IO,
        OmniError::Format(_) | OmniError::Zstd(_) | OmniError::MsgPack(_) => OMNI_ERR_FORMAT,
        OmniError::CrcMismatch { .. } => OMNI_ERR_CRC,
        OmniError::OutOfRange { .. } => OMNI_ERR_OUT_OF_RANGE,
        OmniError::Rans(_) => OMNI_ERR_RANS,
        OmniError::Ort(_) => OMNI_ERR_ORT,
    };
    set_last_error(err.to_string());
    code
}

pub struct OmniHandle {
    pub inner: OmniContainer,
}

#[repr(C)]
pub struct OmniSeekResultC {
    pub found: u32,
    pub chunk_index: u32,
    pub sub_index: u32,
    pub start_ms: u64,
    pub end_ms: u64,
    pub frame_index: u64,
    pub byte_offset: u64,
    pub byte_length: u64,
}

#[repr(C)]
pub struct OmniV4ImageHeaderC {
    pub format_v4: u8,
    pub qp: u8,
    pub flags: u8,
    pub reserved: u8,
    pub orig_h: u16,
    pub orig_w: u16,
    pub gain_bytes: u32,
    pub z_bytes: u32,
    pub y_bytes: u32,
    pub res8_bytes: u32,
}

#[repr(C)]
pub struct OmniAudioV4HeaderC {
    pub n_codebooks: u8,
    pub coded_with_predictor: u8,
    pub channels: u8,
    pub reserved: u8,
    pub window_frames: u16,
    pub rans_chunks_count: u16,
    pub total_frames_12_5hz: u32,
    pub sample_rate: u32,
    pub orig_samples_48k: u32,
    pub headroom_scale: f32,
}

#[no_mangle]
pub extern "C" fn omni_runtime_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn omni_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn omni_open_buffer(
    data: *const u8,
    len: usize,
    out_handle: *mut *mut OmniHandle,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if data.is_null() || out_handle.is_null() || len == 0 {
            set_last_error("Invalid NULL pointer or zero length passed to omni_open_buffer");
            return OMNI_ERR_INVALID_ARG;
        }
        let bytes = slice::from_raw_parts(data, len).to_vec();
        match OmniContainer::from_bytes(bytes) {
            Ok(inner) => {
                clear_last_error();
                *out_handle = Box::into_raw(Box::new(OmniHandle { inner }));
                OMNI_OK
            }
            Err(e) => map_err(e),
        }
    }))
    .unwrap_or(OMNI_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn omni_open_file(
    path: *const c_char,
    out_handle: *mut *mut OmniHandle,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if path.is_null() || out_handle.is_null() {
            set_last_error("Invalid NULL pointer passed to omni_open_file");
            return OMNI_ERR_INVALID_ARG;
        }
        let Ok(path_str) = CStr::from_ptr(path).to_str() else {
            set_last_error("Path is not valid UTF-8");
            return OMNI_ERR_INVALID_ARG;
        };
        match OmniContainer::from_file(path_str) {
            Ok(inner) => {
                clear_last_error();
                *out_handle = Box::into_raw(Box::new(OmniHandle { inner }));
                OMNI_OK
            }
            Err(e) => map_err(e),
        }
    }))
    .unwrap_or(OMNI_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn omni_close(handle: *mut OmniHandle) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(handle));
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn omni_get_header_json(
    handle: *const OmniHandle,
    out_json: *mut *mut c_char,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_json.is_null() {
            set_last_error("Invalid NULL pointer in omni_get_header_json");
            return OMNI_ERR_INVALID_ARG;
        }
        let c = &(*handle).inner;
        match serde_json::to_string(&c.header) {
            Ok(s) => match CString::new(s) {
                Ok(cs) => {
                    clear_last_error();
                    *out_json = cs.into_raw();
                    OMNI_OK
                }
                Err(_) => OMNI_ERR_INTERNAL,
            },
            Err(e) => {
                set_last_error(e.to_string());
                OMNI_ERR_INTERNAL
            }
        }
    }))
    .unwrap_or(OMNI_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn omni_get_index_json(
    handle: *const OmniHandle,
    out_json: *mut *mut c_char,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_json.is_null() {
            set_last_error("Invalid NULL pointer in omni_get_index_json");
            return OMNI_ERR_INVALID_ARG;
        }
        let c = &(*handle).inner;
        match serde_json::to_string(&c.index) {
            Ok(s) => match CString::new(s) {
                Ok(cs) => {
                    clear_last_error();
                    *out_json = cs.into_raw();
                    OMNI_OK
                }
                Err(_) => OMNI_ERR_INTERNAL,
            },
            Err(e) => {
                set_last_error(e.to_string());
                OMNI_ERR_INTERNAL
            }
        }
    }))
    .unwrap_or(OMNI_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn omni_chunk_count(handle: *const OmniHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    (*handle).inner.chunk_count()
}

#[no_mangle]
pub unsafe extern "C" fn omni_read_chunk(
    handle: *const OmniHandle,
    index: usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_chunk_type: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_buf.is_null() || out_len.is_null() {
            set_last_error("Invalid NULL pointer in omni_read_chunk");
            return OMNI_ERR_INVALID_ARG;
        }
        let c = &(*handle).inner;
        let Some(entry) = c.index.chunks.get(index) else {
            return map_err(OmniError::OutOfRange {
                index,
                len: c.chunk_count(),
            });
        };
        let ctype = entry.chunk_type;
        match c.read_chunk(index) {
            Ok(mut bytes) => {
                bytes.shrink_to_fit();
                let len = bytes.len();
                let ptr = if len == 0 {
                    ptr::null_mut()
                } else {
                    let p = bytes.as_mut_ptr();
                    std::mem::forget(bytes);
                    p
                };
                *out_buf = ptr;
                *out_len = len;
                if !out_chunk_type.is_null() {
                    *out_chunk_type = ctype;
                }
                clear_last_error();
                OMNI_OK
            }
            Err(e) => map_err(e),
        }
    }))
    .unwrap_or(OMNI_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn omni_seek_ms(
    handle: *const OmniHandle,
    target_ms: u64,
    out_result: *mut OmniSeekResultC,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_result.is_null() {
            set_last_error("Invalid NULL pointer in omni_seek_ms");
            return OMNI_ERR_INVALID_ARG;
        }
        let res = (*handle).inner.seek_ms(target_ms);
        *out_result = OmniSeekResultC {
            found: u32::from(res.found),
            chunk_index: res.chunk_index as u32,
            sub_index: res.sub_index as u32,
            start_ms: res.start_ms,
            end_ms: res.end_ms,
            frame_index: res.frame_index,
            byte_offset: res.byte_offset as u64,
            byte_length: res.byte_length as u64,
        };
        clear_last_error();
        OMNI_OK
    }))
    .unwrap_or(OMNI_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn omni_parse_v4_image_header(
    handle: *const OmniHandle,
    out_v4: *mut OmniV4ImageHeaderC,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_v4.is_null() {
            set_last_error("Invalid NULL pointer in omni_parse_v4_image_header");
            return OMNI_ERR_INVALID_ARG;
        }
        let Some(v4) = &(*handle).inner.index.image_v4 else {
            set_last_error("Container does not hold an OmniImage-V4 ('OMV4') bitstream");
            return OMNI_ERR_FORMAT;
        };
        *out_v4 = OmniV4ImageHeaderC {
            format_v4: v4.format_v4,
            qp: v4.qp,
            flags: v4.flags,
            reserved: 0,
            orig_h: v4.orig_h,
            orig_w: v4.orig_w,
            gain_bytes: v4.gain_bytes,
            z_bytes: v4.z_bytes,
            y_bytes: v4.y_bytes,
            res8_bytes: v4.res8_bytes,
        };
        clear_last_error();
        OMNI_OK
    }))
    .unwrap_or(OMNI_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn omni_parse_v4_audio_header(
    handle: *const OmniHandle,
    out_aud4: *mut OmniAudioV4HeaderC,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_aud4.is_null() {
            set_last_error("Invalid NULL pointer in omni_parse_v4_audio_header");
            return OMNI_ERR_INVALID_ARG;
        }
        let Some(a4) = &(*handle).inner.index.audio_v4 else {
            set_last_error("Container does not hold an OmniAudio-V4 ('OA4\\x01') stream");
            return OMNI_ERR_FORMAT;
        };
        *out_aud4 = OmniAudioV4HeaderC {
            n_codebooks: a4.n_codebooks,
            coded_with_predictor: u8::from(a4.coded_with_predictor),
            channels: a4.channels,
            reserved: 0,
            window_frames: a4.window_frames,
            rans_chunks_count: a4.rans_chunks_count,
            total_frames_12_5hz: a4.total_frames_12_5hz,
            sample_rate: a4.sample_rate,
            orig_samples_48k: a4.orig_samples_48k,
            headroom_scale: a4.headroom_scale,
        };
        clear_last_error();
        OMNI_OK
    }))
    .unwrap_or(OMNI_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn omni_free_string(s: *mut c_char) {
    if !s.is_null() {
        let _ = CString::from_raw(s);
    }
}

#[no_mangle]
pub unsafe extern "C" fn omni_free_buffer(buf: *mut u8, len: usize) {
    if !buf.is_null() && len > 0 {
        let _ = Vec::from_raw_parts(buf, len, len);
    }
}
