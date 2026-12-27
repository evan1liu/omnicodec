//! Native Rust multi-threaded ONNX Runtime engine with session cache & zero-JSON binary IPC (`R439`).
use crate::model_cache::{ensure_asset_on_disk, ModelCacheState};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue, SessionInputs};
use ort::value::{Tensor, TensorElementType, ValueType};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use tauri::ipc::{InvokeBody, Request, Response};
use tauri::{AppHandle, State};

static ORT_SESSIONS: OnceLock<Mutex<HashMap<String, Arc<Mutex<Session>>>>> = OnceLock::new();

#[inline] pub(crate) fn rd_u16(b: &[u8], o: &mut usize) -> Result<u16, String> { let s = b.get(*o..*o + 2).ok_or("eof u16")?; *o += 2; Ok(u16::from_le_bytes([s[0], s[1]])) }
#[inline] pub(crate) fn rd_u32(b: &[u8], o: &mut usize) -> Result<u32, String> { let s = b.get(*o..*o + 4).ok_or("eof u32")?; *o += 4; Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]])) }
#[inline] pub(crate) fn rd_i64(b: &[u8], o: &mut usize) -> Result<i64, String> { let s = b.get(*o..*o + 8).ok_or("eof i64")?; *o += 8; Ok(i64::from_le_bytes(s.try_into().unwrap())) }

pub fn load_ort_session_from_path(path: &Path, prefer_gpu: bool) -> Result<Session, String> {
    let threads = std::thread::available_parallelism().map(|n| n.get().clamp(2, 8)).unwrap_or(4);
    let make = || -> Result<ort::session::builder::SessionBuilder, String> {
        Session::builder().map_err(|e| e.to_string())?.with_optimization_level(GraphOptimizationLevel::Level3).map_err(|e| e.to_string())?.with_intra_threads(threads).map_err(|e| e.to_string())
    };
    let mut b = make()?;
    if prefer_gpu {
        #[cfg(target_os = "macos")]
        {
            let mut ep = ort::ep::CoreML::default().with_model_format(ort::ep::coreml::ModelFormat::MLProgram).with_compute_units(ort::ep::coreml::ComputeUnits::All);
            if let Some(dir) = path.parent() { let c = dir.join("coreml_cache"); let _ = std::fs::create_dir_all(&c); ep = ep.with_model_cache_dir(c.to_string_lossy()); }
            b = b.with_execution_providers([ep.build()]).unwrap_or_else(|_| make().expect("ort cpu"));
        }
        #[cfg(target_os = "windows")]
        { b = b.with_execution_providers([ort::ep::DirectML::default().build()]).unwrap_or_else(|_| make().expect("ort cpu")); }
    }
    b.commit_from_file(path).map_err(|e| format!("ort load {}: {e}", path.display()))
}

#[tauri::command]
pub async fn native_ort_load(app: AppHandle, state: State<'_, ModelCacheState>, rel_path: String, label: Option<String>, prefer_gpu: Option<bool>) -> Result<String, String> {
    let (gpu, map) = (prefer_gpu.unwrap_or(false), ORT_SESSIONS.get_or_init(|| Mutex::new(HashMap::new())));
    let key = format!("{rel_path}:{}", gpu as u8);
    if map.lock().map_err(|_| "lock")?.contains_key(&key) { return Ok(key); }
    let disk = ensure_asset_on_disk(&app, &state, &rel_path, label.as_deref().unwrap_or(&rel_path)).await?;
    let sess = tokio::task::spawn_blocking(move || load_ort_session_from_path(&disk, gpu)).await.map_err(|e| e.to_string())??;
    map.lock().map_err(|_| "lock")?.insert(key.clone(), Arc::new(Mutex::new(sess)));
    Ok(key)
}

pub fn run_ort_binary(body: &[u8]) -> Result<Vec<u8>, String> {
    let (mut o, klen) = (0usize, 0usize); let _ = klen;
    let klen = rd_u32(body, &mut o)? as usize;
    let key = std::str::from_utf8(body.get(o..o + klen).ok_or("eof key")?).map_err(|_| "utf8")?; o += klen;
    let n_in = rd_u32(body, &mut o)? as usize;
    let sess_arc = ORT_SESSIONS.get().ok_or("ort uninit")?.lock().map_err(|_| "lock")?.get(key).cloned().ok_or_else(|| format!("missing {key}"))?;
    let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'static>)> = Vec::with_capacity(n_in);
    for _ in 0..n_in {
        let nl = rd_u16(body, &mut o)? as usize;
        let name = std::str::from_utf8(body.get(o..o + nl).ok_or("eof name")?).map_err(|_| "utf8")?; o += nl;
        let (dtype, ndim) = (*body.get(o).ok_or("eof")?, *body.get(o + 1).ok_or("eof")? as usize); o += 2;
        let mut dims = Vec::with_capacity(ndim); for _ in 0..ndim { dims.push(rd_i64(body, &mut o)? as usize); }
        let bl = rd_u32(body, &mut o)? as usize;
        let raw = body.get(o..o + bl).ok_or("eof data")?; o += bl;
        let val: SessionInputValue<'static> = match dtype {
            0 => Tensor::from_array((dims, raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<f32>>())).map_err(|e| e.to_string())?.into(),
            1 => Tensor::from_array((dims, raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect::<Vec<i64>>())).map_err(|e| e.to_string())?.into(),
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
            out.extend_from_slice(&((data.len() * 8) as u32).to_le_bytes()); out.reserve(data.len() * 8);
            for &v in data { out.extend_from_slice(&v.to_le_bytes()); }
        } else {
            let (sh, data) = val.try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            out.push(0); out.push(sh.len() as u8); for &d in sh.iter() { out.extend_from_slice(&d.to_le_bytes()); }
            out.extend_from_slice(&((data.len() * 4) as u32).to_le_bytes()); out.reserve(data.len() * 4);
            for &v in data { out.extend_from_slice(&v.to_le_bytes()); }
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
        let mut sess = load_ort_session_from_path(&model, false).unwrap();
        let out = sess.run(ort::inputs!["z_hat" => Tensor::from_array(([1usize, 144, 8, 12], vec![0.0f32; 144 * 8 * 12])).unwrap(), "qp" => Tensor::from_array(([1usize], vec![4i64])).unwrap()]).unwrap();
        assert!(out.contains_key("common") && out.contains_key("q_dec") && out.contains_key("means_0"));
    }
}
