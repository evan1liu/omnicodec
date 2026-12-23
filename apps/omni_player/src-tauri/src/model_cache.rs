//! Native disk cache & Hugging Face streaming downloader for ONNX decoder weights.

use futures_util::StreamExt;
use serde::Serialize;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::AsyncWriteExt;

pub const HF_MODELS_BASE: &str =
    "https://huggingface.co/evan1liu/omnicodec-weights/resolve/main/exported_decoders";

#[derive(Default)]
pub struct ModelCacheState {
    pub custom_dir: Mutex<Option<PathBuf>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheInfo {
    pub cache_dir: String,
    pub custom_dir: Option<String>,
    pub cached_files: usize,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct DownloadProgress {
    rel_path: String,
    label: String,
    loaded: u64,
    total: u64,
    pct: u8,
}

pub fn sanitize_rel_path(rel_path: &str) -> Result<PathBuf, String> {
    let trimmed = rel_path.trim_start_matches('/');
    if trimmed.is_empty() {
        return Err("Empty model asset path".into());
    }
    let mut clean = PathBuf::new();
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            _ => return Err(format!("Invalid relative model asset path: {rel_path}")),
        }
    }
    if clean.as_os_str().is_empty() {
        return Err("Empty sanitized model asset path".into());
    }
    Ok(clean)
}

pub fn resolve_cache_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_cache_dir()
        .map_err(|e| format!("Failed resolving app cache dir: {e}"))?;
    Ok(base.join("exported_decoders"))
}

pub fn resolve_local_override(state: &ModelCacheState) -> Option<PathBuf> {
    if let Ok(guard) = state.custom_dir.lock() {
        if let Some(p) = guard.as_ref() {
            return Some(p.clone());
        }
    }
    std::env::var_os("OMNI_MODELS_DIR").map(PathBuf::from)
}

pub fn walk_dir_stats(root: &Path) -> (usize, u64) {
    let mut files = 0usize;
    let mut bytes = 0u64;
    if !root.exists() {
        return (0, 0);
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if let Ok(meta) = entry.metadata() {
                    if !p.extension().is_some_and(|e| e == "tmp") {
                        files += 1;
                        bytes += meta.len();
                    }
                }
            }
        }
    }
    (files, bytes)
}

pub fn clear_dir_files(root: &Path) -> Result<u64, String> {
    if !root.exists() {
        return Ok(0);
    }
    let (_, bytes) = walk_dir_stats(root);
    std::fs::remove_dir_all(root).map_err(|e| format!("Failed clearing cache: {e}"))?;
    std::fs::create_dir_all(root).map_err(|e| format!("Failed recreating cache dir: {e}"))?;
    Ok(bytes)
}

pub async fn fetch_or_load_asset(
    app: &AppHandle,
    state: &ModelCacheState,
    rel_path: &str,
    label: &str,
) -> Result<Vec<u8>, String> {
    let safe_rel = sanitize_rel_path(rel_path)?;

    // 1. Check user-selected local models dir or OMNI_MODELS_DIR env override
    if let Some(override_root) = resolve_local_override(state) {
        let local_candidate = override_root.join(&safe_rel);
        if local_candidate.is_file() {
            return tokio::fs::read(&local_candidate)
                .await
                .map_err(|e| format!("Failed reading local model {}: {e}", local_candidate.display()));
        }
    }

    // 2. Check persistent OS app cache directory (100% offline hit)
    let cache_root = resolve_cache_dir(app)?;
    let cached_path = cache_root.join(&safe_rel);
    if cached_path.is_file() {
        return tokio::fs::read(&cached_path)
            .await
            .map_err(|e| format!("Failed reading cached model {}: {e}", cached_path.display()));
    }

    // 3. One-time streaming download from Hugging Face into cache
    if let Some(parent) = cached_path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| format!("Failed creating cache directory: {e}"))?;
    }

    let url_rel = safe_rel.to_string_lossy().replace('\\', "/");
    let url = format!("{HF_MODELS_BASE}/{url_rel}");
    let client = reqwest::Client::builder()
        .user_agent("OmniPlayer/0.1.0")
        .connect_timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP client init failed: {e}"))?;

    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("Offline or network error fetching {label}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Failed downloading {label} (HTTP {})", resp.status()));
    }

    let total = resp.content_length().unwrap_or(0);
    let tmp_path = cached_path.with_extension("download.tmp");
    let mut file = tokio::fs::File::create(&tmp_path)
        .await
        .map_err(|e| format!("Failed creating temp cache file: {e}"))?;

    let mut bytes = Vec::with_capacity(if total > 0 && total < 512 * 1024 * 1024 { total as usize } else { 65536 });
    let mut stream = resp.bytes_stream();
    let mut loaded: u64 = 0;
    let mut last_emit = Instant::now() - Duration::from_secs(1);

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            format!("Stream error downloading {label}: {e}")
        })?;
        file.write_all(&chunk)
            .await
            .map_err(|e| format!("Disk write error caching {label}: {e}"))?;
        bytes.extend_from_slice(&chunk);
        loaded += chunk.len() as u64;

        if last_emit.elapsed() >= Duration::from_millis(80) || (total > 0 && loaded >= total) {
            last_emit = Instant::now();
            let pct = if total > 0 { ((loaded * 100) / total).min(99) as u8 } else { 0 };
            let _ = app.emit(
                "model-download-progress",
                DownloadProgress {
                    rel_path: rel_path.to_string(),
                    label: label.to_string(),
                    loaded,
                    total,
                    pct,
                },
            );
        }
    }

    file.flush().await.map_err(|e| format!("Flush error: {e}"))?;
    drop(file);
    tokio::fs::rename(&tmp_path, &cached_path)
        .await
        .map_err(|e| format!("Failed committing cache file: {e}"))?;

    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_path_traversal() {
        assert!(sanitize_rel_path("../etc/passwd").is_err());
        assert!(sanitize_rel_path("a/../../b").is_err());
        assert!(sanitize_rel_path("").is_err());
        let ok = sanitize_rel_path("image_pulse_decoder/image_pulse_decoder.fp16.onnx").unwrap();
        assert_eq!(ok, PathBuf::from("image_pulse_decoder/image_pulse_decoder.fp16.onnx"));
    }
}
