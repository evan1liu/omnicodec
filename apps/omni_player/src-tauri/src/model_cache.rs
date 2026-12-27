//! Native disk cache & Hugging Face streaming downloader for ONNX decoder/encoder weights.
use futures_util::StreamExt;
use serde::Serialize;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::AsyncWriteExt;

pub const HF_MODELS_BASE: &str = "https://huggingface.co/evan1liu/omnicodec-weights/resolve/main/exported_decoders";
static HTTP_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
static CACHE_MIGRATED: OnceLock<()> = OnceLock::new();

fn ensure_pure4d_cache_migrated(root: &Path) {
    CACHE_MIGRATED.get_or_init(|| {
        let marker = root.join(".pure4d_v1");
        if marker.is_file() { return; }
        if let Ok(rd) = std::fs::read_dir(root) {
            for e in rd.flatten() {
                if let Some(name) = e.file_name().to_str() {
                    if name.starts_with("video_dcvc_uf_") && e.path().is_dir() {
                        let _ = std::fs::remove_dir_all(e.path());
                    }
                }
            }
        }
        let _ = std::fs::create_dir_all(root);
        let _ = std::fs::write(&marker, b"pure4d_v1\n");
    });
}

fn http_client() -> Result<&'static reqwest::Client, String> {
    if let Some(c) = HTTP_CLIENT.get() { return Ok(c); }
    let c = reqwest::Client::builder().user_agent("OmniPlayer/1.0.2").connect_timeout(Duration::from_secs(20)).pool_max_idle_per_host(8).build().map_err(|e| e.to_string())?;
    let _ = HTTP_CLIENT.set(c);
    Ok(HTTP_CLIENT.get().expect("client initialized"))
}

#[derive(Default)]
pub struct ModelCacheState { pub custom_dir: Mutex<Option<PathBuf>> }

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheInfo { pub cache_dir: String, pub custom_dir: Option<String>, pub cached_files: usize, pub total_bytes: u64 }

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct DownloadProgress { rel_path: String, label: String, loaded: u64, total: u64, pct: u8 }

pub fn sanitize_rel_path(rel_path: &str) -> Result<PathBuf, String> {
    let trimmed = rel_path.trim_start_matches('/');
    if trimmed.is_empty() { return Err("Empty model asset path".into()); }
    let mut clean = PathBuf::new();
    for comp in Path::new(trimmed).components() {
        match comp { Component::Normal(s) => clean.push(s), Component::CurDir => {}, _ => return Err(format!("Invalid model path: {rel_path}")) }
    }
    if clean.as_os_str().is_empty() { Err("Empty model asset path".into()) } else { Ok(clean) }
}

pub fn resolve_cache_dir(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(app.path().app_cache_dir().map_err(|e| e.to_string())?.join("exported_decoders"))
}

pub fn resolve_local_override(state: &ModelCacheState) -> Option<PathBuf> {
    state.custom_dir.lock().ok().and_then(|g| g.clone()).or_else(|| std::env::var_os("OMNI_MODELS_DIR").map(PathBuf::from))
}

pub fn walk_dir_stats(root: &Path) -> (usize, u64) {
    let (mut files, mut bytes, mut stack) = (0usize, 0u64, if root.exists() { vec![root.to_path_buf()] } else { vec![] });
    while let Some(dir) = stack.pop() {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() { stack.push(p); }
                else if let Ok(m) = e.metadata() { if !p.extension().is_some_and(|x| x == "tmp") { files += 1; bytes += m.len(); } }
            }
        }
    }
    (files, bytes)
}

pub fn clear_dir_files(root: &Path) -> Result<u64, String> {
    if !root.exists() { return Ok(0); }
    let (_, bytes) = walk_dir_stats(root);
    std::fs::remove_dir_all(root).map_err(|e| format!("Failed clearing cache: {e}"))?;
    std::fs::create_dir_all(root).map_err(|e| format!("Failed recreating cache: {e}"))?;
    Ok(bytes)
}

pub async fn ensure_asset_on_disk(app: &AppHandle, state: &ModelCacheState, rel_path: &str, label: &str) -> Result<PathBuf, String> {
    let safe_rel = sanitize_rel_path(rel_path)?;
    if let Some(root) = resolve_local_override(state) {
        let cand = root.join(&safe_rel);
        if cand.is_file() { return Ok(cand); }
    }
    let cache_root = resolve_cache_dir(app)?;
    ensure_pure4d_cache_migrated(&cache_root);
    let cached = cache_root.join(&safe_rel);
    if cached.is_file() { return Ok(cached); }
    if let Some(parent) = cached.parent() { tokio::fs::create_dir_all(parent).await.map_err(|e| e.to_string())?; }

    let url = format!("{HF_MODELS_BASE}/{}", safe_rel.to_string_lossy().replace('\\', "/"));
    let resp = http_client()?.get(&url).send().await.map_err(|e| format!("Offline/network error fetching {label}: {e}"))?;
    if !resp.status().is_success() { return Err(format!("Failed downloading {label} (HTTP {})", resp.status())); }

    let total = resp.content_length().unwrap_or(0);
    let _ = app.emit("model-download-progress", DownloadProgress { rel_path: rel_path.into(), label: label.into(), loaded: 0, total, pct: 0 });
    let tmp = cached.with_extension("download.tmp");
    let mut file = tokio::fs::File::create(&tmp).await.map_err(|e| e.to_string())?;
    let (mut stream, mut loaded, mut last_emit) = (resp.bytes_stream(), 0u64, Instant::now() - Duration::from_secs(1));

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| { let _ = std::fs::remove_file(&tmp); format!("Stream error {label}: {e}") })?;
        file.write_all(&chunk).await.map_err(|e| format!("Cache write error {label}: {e}"))?;
        loaded += chunk.len() as u64;
        if last_emit.elapsed() >= Duration::from_millis(80) || (total > 0 && loaded >= total) {
            last_emit = Instant::now();
            let pct = if total > 0 { ((loaded * 100) / total).min(99) as u8 } else { 0 };
            let _ = app.emit("model-download-progress", DownloadProgress { rel_path: rel_path.into(), label: label.into(), loaded, total, pct });
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    tokio::fs::rename(&tmp, &cached).await.map_err(|e| format!("Cache commit error: {e}"))?;
    let _ = app.emit("model-download-progress", DownloadProgress { rel_path: rel_path.into(), label: label.into(), loaded, total: total.max(loaded), pct: 100 });
    Ok(cached)
}

pub async fn fetch_or_load_asset(app: &AppHandle, state: &ModelCacheState, rel_path: &str, label: &str) -> Result<Vec<u8>, String> {
    let path = ensure_asset_on_disk(app, state, rel_path, label).await?;
    tokio::fs::read(&path).await.map_err(|e| format!("Read {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_path_traversal() {
        assert!(sanitize_rel_path("../etc/passwd").is_err() && sanitize_rel_path("a/../../b").is_err() && sanitize_rel_path("").is_err());
        assert_eq!(sanitize_rel_path("image_pulse_decoder/image_pulse_decoder.fp16.onnx").unwrap(), PathBuf::from("image_pulse_decoder/image_pulse_decoder.fp16.onnx"));
    }
}
