//! Dynamic ONNX Runtime (`ort`) execution bridge for standalone Pure 2026 V4 decoding.
//!
//! Uses `ort` in `load-dynamic` mode so the compiled Rust binary/library stays tiny (~2 MB)
//! and links at runtime to platform-accelerated ONNX Runtime libraries for System-1 V4 decoders
//! (`image_base_decoder` DCVC-UF-Intra, `image_res8_decoder`, `image_res8_prior`,
//! `audio_v4_predictor` for 48 kHz Stereo MOSS-Audio-Tokenizer-v2, and `video_dcvc_uf_decoder`
//! DCVC-UF HT-L — ZERO VLM on decode):
//!   - macOS / iOS:   CoreML Execution Provider (Apple Neural Engine + Metal GPU)
//!   - Windows:       DirectML Execution Provider (DX12 GPU / NPU)
//!   - Linux:         CUDA / ROCm / XNNPACK / CPU Execution Provider
//!   - Android:       NNAPI / QNN / XNNPACK Execution Provider

use std::env;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use ort::session::Session;
use ort::value::Tensor;
use serde::Serialize;

use crate::container::{
    OmniError, Result, MODEL_AUDIO_V4_PREDICTOR, MODEL_AUDIO_V5_ADAPTER, MODEL_AUDIO_V5_TEMPORAL,
    MODEL_AUDIO_V6_MDCT_RESTORER, MODEL_IMAGE_BASE_DECODER, MODEL_IMAGE_RES8_DECODER,
    MODEL_IMAGE_RES8_PRIOR, MODEL_VIDEO_DCVC_UF_DECODER,
};

static ORT_INIT: OnceLock<std::result::Result<String, String>> = OnceLock::new();

#[derive(Debug, Clone, Copy, Serialize)]
pub struct V4DecoderModelSpec {
    pub name: &'static str,
    pub modality: &'static str,
    pub architecture: &'static str,
    pub requires_vlm_on_decode: bool,
}

/// Registry of all Pure 2026 V4 System-1 decoder models (ZERO VLM on decode).
pub const V4_DECODER_MODELS: &[V4DecoderModelSpec] = &[
    V4DecoderModelSpec {
        name: MODEL_IMAGE_BASE_DECODER,
        modality: "image",
        architecture: "DCVC-UF-Intra-DMCI",
        requires_vlm_on_decode: false,
    },
    V4DecoderModelSpec {
        name: MODEL_IMAGE_RES8_DECODER,
        modality: "image",
        architecture: "Sparse8xDetailResidual.dec",
        requires_vlm_on_decode: false,
    },
    V4DecoderModelSpec {
        name: MODEL_IMAGE_RES8_PRIOR,
        modality: "image",
        architecture: "Sparse8xDetailResidual.prior_net",
        requires_vlm_on_decode: false,
    },
    V4DecoderModelSpec {
        name: MODEL_AUDIO_V4_PREDICTOR,
        modality: "audio",
        architecture: "OmniAudioPredictorV4-MOSSv2",
        requires_vlm_on_decode: false,
    },
    V4DecoderModelSpec {
        name: MODEL_AUDIO_V5_ADAPTER,
        modality: "audio",
        architecture: "OmniAudioV5-DecoderWeightAdapter",
        requires_vlm_on_decode: false,
    },
    V4DecoderModelSpec {
        name: MODEL_AUDIO_V5_TEMPORAL,
        modality: "audio",
        architecture: "OmniAudioV5-FastVariableDepthTemporal",
        requires_vlm_on_decode: false,
    },
    V4DecoderModelSpec {
        name: MODEL_AUDIO_V6_MDCT_RESTORER,
        modality: "audio",
        architecture: "OmniAudioV6-ResidualMDCT-256-128-UNet",
        requires_vlm_on_decode: false,
    },
    V4DecoderModelSpec {
        name: MODEL_VIDEO_DCVC_UF_DECODER,
        modality: "video",
        architecture: "OmniVideoDCVCUF-HTL",
        requires_vlm_on_decode: false,
    },
];

#[derive(Debug, Clone, Serialize)]
pub struct OrtInferenceSummary {
    pub dylib_path: String,
    pub model_path: String,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    pub output_shape: Vec<i64>,
    pub output_len: usize,
    pub output_min: f32,
    pub output_max: f32,
    pub output_mean: f32,
    pub output_sample: Vec<f32>,
    pub elapsed_ms: f64,
}

/// Locate a usable `libonnxruntime` shared library on macOS, Linux, or Windows.
pub fn discover_ort_dylib(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    if let Ok(env_p) = env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            #[cfg(target_os = "macos")]
            candidates.push(dir.join("libonnxruntime.dylib"));
            #[cfg(target_os = "windows")]
            candidates.push(dir.join("onnxruntime.dll"));
            #[cfg(target_os = "linux")]
            candidates.push(dir.join("libonnxruntime.so"));
        }
    }

    #[cfg(target_os = "macos")]
    {
        candidates.push(PathBuf::from("/opt/homebrew/lib/libonnxruntime.dylib"));
        candidates.push(PathBuf::from("/usr/local/lib/libonnxruntime.dylib"));
    }
    #[cfg(target_os = "linux")]
    {
        candidates.push(PathBuf::from("/usr/lib/libonnxruntime.so"));
        candidates.push(PathBuf::from("/usr/local/lib/libonnxruntime.so"));
    }
    #[cfg(target_os = "windows")]
    {
        candidates.push(PathBuf::from("C:\\Program Files\\OmniCodec\\onnxruntime.dll"));
    }

    // Check local workspace `.venv` ONNX Runtime shared library (developer & CI convenience)
    if let Ok(cwd) = env::current_dir() {
        for base in [cwd.as_path(), cwd.parent().unwrap_or(cwd.as_path())] {
            let venv_lib = base.join(".venv").join("lib");
            if let Ok(rd) = std::fs::read_dir(&venv_lib) {
                for entry in rd.flatten() {
                    let capi = entry.path().join("site-packages").join("onnxruntime").join("capi");
                    if let Ok(files) = std::fs::read_dir(&capi) {
                        for f in files.flatten() {
                            let name = f.file_name().to_string_lossy().to_string();
                            if name.starts_with("libonnxruntime.")
                                && (name.ends_with(".dylib") || name.ends_with(".so"))
                            {
                                candidates.push(f.path());
                            } else if name.eq_ignore_ascii_case("onnxruntime.dll") {
                                candidates.push(f.path());
                            }
                        }
                    }
                }
            }
        }
    }

    candidates.into_iter().find(|p| p.is_file())
}

pub fn ensure_ort_initialized(explicit_dylib: Option<&Path>) -> Result<String> {
    let init_res = ORT_INIT.get_or_init(|| {
        let Some(dylib) = discover_ort_dylib(explicit_dylib) else {
            return Err("Could not locate libonnxruntime shared library (set ORT_DYLIB_PATH)".into());
        };
        let dylib_str = dylib.display().to_string();
        match ort::init_from(&dylib) {
            Ok(builder) => {
                builder.with_name("omni_runtime").commit();
                Ok(dylib_str)
            }
            Err(e) => Err(format!("ort::init_from({dylib_str}) failed: {e}")),
        }
    });
    match init_res {
        Ok(p) => Ok(p.clone()),
        Err(msg) => Err(OmniError::Ort(msg.clone())),
    }
}

fn summarize_ort_output(
    dylib_path: String,
    model_path: &Path,
    input_names: Vec<String>,
    output_names: Vec<String>,
    outputs: ort::session::SessionOutputs<'_>,
    elapsed_ms: f64,
) -> Result<OrtInferenceSummary> {
    let first_out = outputs
        .values()
        .next()
        .ok_or_else(|| OmniError::Ort("ONNX session returned zero outputs".into()))?;
    let (shape, data) = first_out
        .try_extract_tensor::<f32>()
        .map_err(|e| OmniError::Ort(format!("Failed extracting f32 output tensor: {e}")))?;

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum_v = 0.0f64;
    for &v in data {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        sum_v += f64::from(v);
    }
    let mean_v = if data.is_empty() {
        0.0
    } else {
        (sum_v / (data.len() as f64)) as f32
    };

    Ok(OrtInferenceSummary {
        dylib_path,
        model_path: model_path.display().to_string(),
        input_names,
        output_names,
        output_shape: shape.iter().copied().collect(),
        output_len: data.len(),
        output_min: min_v,
        output_max: max_v,
        output_mean: mean_v,
        output_sample: data.iter().take(16).copied().collect(),
        elapsed_ms,
    })
}

fn create_session(model_path: &Path, explicit_dylib: Option<&Path>) -> Result<(String, Session)> {
    let dylib_path = ensure_ort_initialized(explicit_dylib)?;
    let session = Session::builder()
        .map_err(|e| OmniError::Ort(format!("Session::builder failed: {e}")))?
        .with_intra_threads(4)
        .map_err(|e| OmniError::Ort(format!("with_intra_threads failed: {e}")))?
        .commit_from_file(model_path)
        .map_err(|e| OmniError::Ort(format!("Failed loading ONNX model {}: {e}", model_path.display())))?;
    Ok((dylib_path, session))
}

/// Load an exported OmniCodec V4 `.onnx` decoder and run a float32 tensor inference pass.
pub fn run_onnx_f32_inference(
    model_path: &Path,
    input_name: Option<&str>,
    input_shape: &[usize],
    input_data: Vec<f32>,
    explicit_dylib: Option<&Path>,
) -> Result<OrtInferenceSummary> {
    let (dylib_path, mut session) = create_session(model_path, explicit_dylib)?;
    let input_names: Vec<String> = session.inputs().iter().map(|i| i.name().to_string()).collect();
    let output_names: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
    let chosen_in = input_name
        .map(|s| s.to_string())
        .or_else(|| input_names.first().cloned())
        .ok_or_else(|| OmniError::Ort("ONNX model has no inputs".into()))?;

    let tensor = Tensor::from_array((input_shape.to_vec(), input_data))
        .map_err(|e| OmniError::Ort(format!("Tensor creation failed: {e}")))?;

    let t0 = Instant::now();
    let outputs = session
        .run(ort::inputs![chosen_in.as_str() => tensor])
        .map_err(|e| OmniError::Ort(format!("ONNX inference failed: {e}")))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    summarize_ort_output(dylib_path, model_path, input_names, output_names, outputs, elapsed_ms)
}

/// Load an exported OmniAudio-V4 `audio_v4_predictor` `.onnx` model and run an int64 token inference pass.
pub fn run_onnx_i64_inference(
    model_path: &Path,
    input_name: Option<&str>,
    input_shape: &[usize],
    input_data: Vec<i64>,
    explicit_dylib: Option<&Path>,
) -> Result<OrtInferenceSummary> {
    let (dylib_path, mut session) = create_session(model_path, explicit_dylib)?;
    let input_names: Vec<String> = session.inputs().iter().map(|i| i.name().to_string()).collect();
    let output_names: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
    let chosen_in = input_name
        .map(|s| s.to_string())
        .or_else(|| input_names.first().cloned())
        .ok_or_else(|| OmniError::Ort("ONNX model has no inputs".into()))?;

    let tensor = Tensor::from_array((input_shape.to_vec(), input_data))
        .map_err(|e| OmniError::Ort(format!("Int64 tensor creation failed: {e}")))?;

    let t0 = Instant::now();
    let outputs = session
        .run(ort::inputs![chosen_in.as_str() => tensor])
        .map_err(|e| OmniError::Ort(format!("ONNX int64 inference failed: {e}")))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    summarize_ort_output(dylib_path, model_path, input_names, output_names, outputs, elapsed_ms)
}
