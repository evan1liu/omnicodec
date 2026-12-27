//! Native Rust ONNX Runtime engine with static-shape CoreML/DirectML GPU acceleration & fast bulk IPC (`R439`, `R553`).
use crate::model_cache::{ensure_asset_on_disk, ModelCacheState};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue, SessionInputs};
use ort::value::{Tensor, TensorElementType, ValueType};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use tauri::ipc::{InvokeBody, Request, Response};
use tauri::{AppHandle, State};

static ORT_SESSIONS: OnceLock<Mutex<HashMap<String, Arc<Mutex<Session>>>>> = OnceLock::new();

#[inline] pub(crate) fn rd_u16(b: &[u8], o: &mut usize) -> Result<u16, String> { let s = b.get(*o..*o + 2).ok_or("eof u16")?; *o += 2; Ok(u16::from_le_bytes([s[0], s[1]])) }
#[inline] pub(crate) fn rd_u32(b: &[u8], o: &mut usize) -> Result<u32, String> { let s = b.get(*o..*o + 4).ok_or("eof u32")?; *o += 4; Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]])) }
#[inline] pub(crate) fn rd_i64(b: &[u8], o: &mut usize) -> Result<i64, String> { let s = b.get(*o..*o + 8).ok_or("eof i64")?; *o += 8; Ok(i64::from_le_bytes(s.try_into().unwrap())) }
#[inline] pub(crate) fn rd_str<'a>(b: &'a [u8], o: &mut usize) -> Result<&'a str, String> { let n = rd_u16(b, o)? as usize; let s = std::str::from_utf8(b.get(*o..*o + n).ok_or("eof str")?).map_err(|_| "utf8")?; *o += n; Ok(s) }
#[inline] pub(crate) fn raw_to_f32_vec(raw: &[u8]) -> Result<Vec<f32>, String> { if raw.len() % 4 != 0 { return Err("unaligned f32".into()); } let mut v = vec![0.0f32; raw.len() / 4]; unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), v.as_mut_ptr().cast::<u8>(), raw.len()); } Ok(v) }
#[inline] fn raw_to_i64_vec(raw: &[u8]) -> Result<Vec<i64>, String> { if raw.len() % 8 != 0 { return Err("unaligned i64".into()); } let mut v = vec![0i64; raw.len() / 8]; unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), v.as_mut_ptr().cast::<u8>(), raw.len()); } Ok(v) }
#[inline] fn push_slice_le<T>(out: &mut Vec<u8>, data: &[T]) { unsafe { out.extend_from_slice(std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))); } }
fn dims_tag(d: Option<&BTreeMap<String, i64>>) -> String { d.filter(|m| !m.is_empty()).map(|m| m.iter().map(|(k, v)| format!("{k}_{v}")).collect::<Vec<_>>().join("-")).unwrap_or_default() }
pub(crate) fn get_session(key: &str) -> Result<Arc<Mutex<Session>>, String> { ORT_SESSIONS.get().ok_or("ort uninit")?.lock().map_err(|_| "lock")?.get(key).cloned().ok_or_else(|| format!("missing {key}")) }

pub fn load_ort_session_from_path_with_dims(path: &Path, prefer_gpu: bool, dims: Option<&BTreeMap<String, i64>>, strict_fp32: bool) -> Result<Session, String> {
    let threads = std::thread::available_parallelism().map(|n| n.get().clamp(2, if cfg!(all(target_os = "macos", target_arch = "aarch64")) { 4 } else { 8 })).unwrap_or(4);
    let make = || -> Result<ort::session::builder::SessionBuilder, String> {
        let mut b = Session::builder().map_err(|e| e.to_string())?.with_optimization_level(GraphOptimizationLevel::Level3).map_err(|e| e.to_string())?.with_intra_threads(threads).map_err(|e| e.to_string())?;
        if let Some(m) = dims { for (k, &v) in m { if v > 0 { b = b.with_dimension_override(k, v).map_err(|e| e.to_string())?; } } }
        Ok(b)
    };
    let mut b = make()?;
    if prefer_gpu {
        #[cfg(target_os = "macos")]
        {
            let mut ep = ort::ep::CoreML::default().with_model_format(ort::ep::coreml::ModelFormat::MLProgram).with_compute_units(ort::ep::coreml::ComputeUnits::CPUAndGPU).with_low_precision_accumulation_on_gpu(!strict_fp32);
            if let Some(dir) = path.parent() {
                let (stem, flen, dtag) = (path.file_stem().and_then(|s| s.to_str()).unwrap_or("m"), std::fs::metadata(path).map(|m| m.len()).unwrap_or(0), dims_tag(dims));
                let sub = if dtag.is_empty() { format!("{stem}_{flen}_s{}", strict_fp32 as u8) } else { format!("{stem}_{flen}_s{}_{dtag}", strict_fp32 as u8) };
                let c = dir.join("coreml_cache").join(sub); let _ = std::fs::create_dir_all(&c); ep = ep.with_model_cache_dir(c.to_string_lossy());
            }
            b = b.with_execution_providers([ep.build()]).unwrap_or_else(|_| make().expect("ort cpu"));
        }
        #[cfg(target_os = "windows")]
        { b = b.with_execution_providers([ort::ep::DirectML::default().build()]).unwrap_or_else(|_| make().expect("ort cpu")); }
    }
    if prefer_gpu {
        if let Ok(sess) = b.commit_from_file(path) { return Ok(sess); }
        return make()?.commit_from_file(path).map_err(|e| format!("ort load {}: {e}", path.display()));
    }
    b.commit_from_file(path).map_err(|e| format!("ort load {}: {e}", path.display()))
}

#[tauri::command]
pub async fn native_ort_load(app: AppHandle, state: State<'_, ModelCacheState>, rel_path: String, label: Option<String>, prefer_gpu: Option<bool>, dim_overrides: Option<HashMap<String, i64>>, strict_fp32: Option<bool>) -> Result<String, String> {
    let (gpu, strict) = (prefer_gpu.unwrap_or(false), strict_fp32.unwrap_or(true));
    let dims_bt: Option<BTreeMap<String, i64>> = dim_overrides.filter(|m| !m.is_empty()).map(|m| m.into_iter().collect());
    let dtag = dims_tag(dims_bt.as_ref());
    let key = if dtag.is_empty() { format!("{rel_path}:{}:{}", gpu as u8, strict as u8) } else { format!("{rel_path}:{}:{}:{dtag}", gpu as u8, strict as u8) };
    let map = ORT_SESSIONS.get_or_init(|| Mutex::new(HashMap::new()));
    if map.lock().map_err(|_| "lock")?.contains_key(&key) { return Ok(key); }
    let disk = ensure_asset_on_disk(&app, &state, &rel_path, label.as_deref().unwrap_or(&rel_path)).await?;
    let dims_c = dims_bt.clone();
    let sess = tokio::task::spawn_blocking(move || load_ort_session_from_path_with_dims(&disk, gpu, dims_c.as_ref(), strict)).await.map_err(|e| e.to_string())??;
    let mut g = map.lock().map_err(|_| "lock")?;
    if dims_bt.is_some() { let pfx = format!("{rel_path}:"); g.retain(|k, _| !k.starts_with(&pfx) || k == &key); }
    g.insert(key.clone(), Arc::new(Mutex::new(sess)));
    Ok(key)
}

pub fn run_ort_binary(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut o = 0usize;
    let klen = rd_u32(body, &mut o)? as usize;
    let key = std::str::from_utf8(body.get(o..o + klen).ok_or("eof key")?).map_err(|_| "utf8")?; o += klen;
    let n_in = rd_u32(body, &mut o)? as usize;
    let sess_arc = get_session(key)?;
    let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'static>)> = Vec::with_capacity(n_in);
    for _ in 0..n_in {
        let name = rd_str(body, &mut o)?;
        let (dtype, ndim) = (*body.get(o).ok_or("eof")?, *body.get(o + 1).ok_or("eof")? as usize); o += 2;
        let mut dims = Vec::with_capacity(ndim); for _ in 0..ndim { dims.push(rd_i64(body, &mut o)? as usize); }
        let bl = rd_u32(body, &mut o)? as usize;
        let raw = body.get(o..o + bl).ok_or("eof data")?; o += bl;
        let val: SessionInputValue<'static> = match dtype {
            0 => Tensor::from_array((dims, raw_to_f32_vec(raw)?)).map_err(|e| e.to_string())?.into(),
            1 => Tensor::from_array((dims, raw_to_i64_vec(raw)?)).map_err(|e| e.to_string())?.into(),
            _ => return Err(format!("dtype {dtype}")),
        };
        inputs.push((Cow::Borrowed(name), val));
    }
    let mut sess = sess_arc.lock().map_err(|_| "lock")?;
    let outputs = sess.run(SessionInputs::<0>::ValueMap(inputs)).map_err(|e| format!("ort run {key}: {e}"))?;
    let mut out = Vec::with_capacity(4096);
    out.extend_from_slice(&(outputs.len() as u32).to_le_bytes());
    for (name, val) in outputs.iter() {
        let nb = name.as_bytes(); out.extend_from_slice(&(nb.len() as u16).to_le_bytes()); out.extend_from_slice(nb);
        if matches!(val.dtype(), ValueType::Tensor { ty: TensorElementType::Int64, .. }) {
            let (sh, data) = val.try_extract_tensor::<i64>().map_err(|e| e.to_string())?;
            out.push(1); out.push(sh.len() as u8); for &d in sh.iter() { out.extend_from_slice(&d.to_le_bytes()); }
            out.extend_from_slice(&((data.len() * 8) as u32).to_le_bytes()); push_slice_le(&mut out, data);
        } else {
            let (sh, data) = val.try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            out.push(0); out.push(sh.len() as u8); for &d in sh.iter() { out.extend_from_slice(&d.to_le_bytes()); }
            out.extend_from_slice(&((data.len() * 4) as u32).to_le_bytes()); push_slice_le(&mut out, data);
        }
    }
    Ok(out)
}

#[tauri::command]
pub async fn native_ort_run(request: Request<'_>) -> Result<Response, String> {
    let body = match request.body() { InvokeBody::Raw(b) => b.clone(), InvokeBody::Json(_) => return Err("Expected raw body".into()) };
    Ok(Response::new(tokio::task::spawn_blocking(move || run_ort_binary(&body)).await.map_err(|e| e.to_string())??))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_ort_loads_and_runs_local_model_if_present() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/exported_decoders/image_pulse_em_step1/image_pulse_em_step1.webgpu.onnx");
        if !model.is_file() { return; }
        let mut dims = BTreeMap::new();
        for (k, v) in [("batch", 1), ("hz", 8), ("wz", 12), ("hy", 32), ("wy", 48)] { dims.insert(k.into(), v); }
        let mut sess = load_ort_session_from_path_with_dims(&model, true, Some(&dims), true).unwrap();
        let out = sess.run(ort::inputs!["z_hat" => Tensor::from_array(([1usize, 144, 8, 12], vec![0.0f32; 144 * 8 * 12])).unwrap(), "qp" => Tensor::from_array(([1usize], vec![4i64])).unwrap()]).unwrap();
        assert!(out.contains_key("common") && out.contains_key("q_dec") && out.contains_key("means_0"));
    }
}
