//! OmniPlayer native desktop backend:
//! - macOS `RunEvent::Opened` (Finder double-click / Dock icon drop)
//! - Windows & CLI `std::env::args()` + single-instance forwarding
//! - Zero-copy binary IPC (`tauri::ipc::Response` / `InvokeBody::Raw`)
//! - Native disk-cached ONNX weight fetcher (`model_cache`)

mod model_cache;

use model_cache::{
    clear_dir_files, fetch_or_load_asset, resolve_cache_dir, resolve_local_override,
    walk_dir_stats, CacheInfo, ModelCacheState,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use tauri::ipc::{InvokeBody, Request, Response};
use tauri::{AppHandle, Emitter, Manager, State};

#[derive(Default)]
struct OpenFileState {
    pending: Mutex<Vec<String>>,
    frontend_ready: AtomicBool,
}

fn is_omni_arg(arg: &str) -> bool {
    !arg.starts_with('-') && arg.to_ascii_lowercase().ends_with(".omni")
}

fn extract_omni_paths_from_args<I, S>(args: I, cwd: Option<&str>) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    args.into_iter()
        .skip(1)
        .filter_map(|raw| {
            let s = raw.as_ref().trim();
            if !is_omni_arg(s) {
                return None;
            }
            let p = Path::new(s);
            let resolved = if p.is_absolute() {
                p.to_path_buf()
            } else if let Some(base) = cwd {
                Path::new(base).join(p)
            } else {
                p.to_path_buf()
            };
            if resolved.is_file() {
                resolved.to_str().map(|v| v.to_string())
            } else {
                None
            }
        })
        .collect()
}

fn queue_or_emit_file(app: &AppHandle, path: String) {
    let state = app.state::<OpenFileState>();
    if state.frontend_ready.load(Ordering::SeqCst) {
        let _ = app.emit("open-omni-file", path);
    } else if let Ok(mut pending) = state.pending.lock() {
        if !pending.contains(&path) {
            pending.push(path);
        }
    }
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
    }
}

fn percent_decode(input: &str) -> Result<String, String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3])
                .map_err(|_| "Invalid percent escape".to_string())?;
            let val = u8::from_str_radix(hex, 16)
                .map_err(|_| format!("Invalid hex escape %{hex}"))?;
            out.push(val);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|e| format!("Invalid UTF-8 path: {e}"))
}

#[tauri::command]
fn take_pending_files(state: State<'_, OpenFileState>) -> Vec<String> {
    state.frontend_ready.store(true, Ordering::SeqCst);
    state
        .pending
        .lock()
        .map(|mut q| std::mem::take(&mut *q))
        .unwrap_or_default()
}

#[tauri::command]
async fn read_omni_file(path: String) -> Result<Response, String> {
    let bytes = tokio::fs::read(&path)
        .await
        .map_err(|e| format!("Failed reading {path}: {e}"))?;
    if bytes.len() < 17 || &bytes[0..4] != b"OMNI" {
        return Err("Selected file does not have a valid OMNI container header".into());
    }
    Ok(Response::new(bytes))
}

#[tauri::command]
fn get_file_name(path: String) -> String {
    Path::new(&path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("decoded.omni")
        .to_string()
}

#[tauri::command]
async fn save_export_file(request: Request<'_>) -> Result<(), String> {
    let encoded_path = request
        .headers()
        .get("x-file-path")
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| "Missing x-file-path header".to_string())?;
    let target_path = percent_decode(encoded_path)?;
    let data = match request.body() {
        InvokeBody::Raw(bytes) => bytes.clone(),
        InvokeBody::Json(_) => return Err("Expected raw binary body".into()),
    };
    tokio::fs::write(&target_path, &data)
        .await
        .map_err(|e| format!("Failed writing {target_path}: {e}"))
}

#[tauri::command]
async fn fetch_model_asset(
    app: AppHandle,
    state: State<'_, ModelCacheState>,
    rel_path: String,
    label: Option<String>,
) -> Result<Response, String> {
    let lbl = label.as_deref().unwrap_or(&rel_path);
    let bytes = fetch_or_load_asset(&app, &state, &rel_path, lbl).await?;
    Ok(Response::new(bytes))
}

#[tauri::command]
fn get_cache_info(app: AppHandle, state: State<'_, ModelCacheState>) -> Result<CacheInfo, String> {
    let cache_dir = resolve_cache_dir(&app)?;
    let (cached_files, total_bytes) = walk_dir_stats(&cache_dir);
    let custom_dir = resolve_local_override(&state).map(|p| p.to_string_lossy().to_string());
    Ok(CacheInfo {
        cache_dir: cache_dir.to_string_lossy().to_string(),
        custom_dir,
        cached_files,
        total_bytes,
    })
}

#[tauri::command]
fn clear_model_cache(app: AppHandle) -> Result<u64, String> {
    let cache_dir = resolve_cache_dir(&app)?;
    clear_dir_files(&cache_dir)
}

#[tauri::command]
fn set_custom_models_dir(
    app: AppHandle,
    state: State<'_, ModelCacheState>,
    dir: Option<String>,
) -> Result<CacheInfo, String> {
    if let Ok(mut guard) = state.custom_dir.lock() {
        *guard = dir.filter(|s| !s.trim().is_empty()).map(PathBuf::from);
    }
    get_cache_info(app, state)
}

pub fn run() {
    let builder = tauri::Builder::default()
        .manage(OpenFileState::default())
        .manage(ModelCacheState::default())
        .plugin(tauri_plugin_dialog::init());

    #[cfg(desktop)]
    let builder = builder.plugin(tauri_plugin_single_instance::init(|app, args, cwd| {
        for path in extract_omni_paths_from_args(args, Some(&cwd)) {
            queue_or_emit_file(app, path);
        }
        if let Some(win) = app.get_webview_window("main") {
            let _ = win.unminimize();
            let _ = win.show();
            let _ = win.set_focus();
        }
    }));

    let app = builder
        .setup(|app| {
            for path in extract_omni_paths_from_args(std::env::args(), None) {
                queue_or_emit_file(app.handle(), path);
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            take_pending_files,
            read_omni_file,
            get_file_name,
            save_export_file,
            fetch_model_asset,
            get_cache_info,
            clear_model_cache,
            set_custom_models_dir,
        ])
        .build(tauri::generate_context!())
        .expect("failed to build OmniPlayer Tauri application");

    app.run(|app_handle, event| {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if let tauri::RunEvent::Opened { urls } = event {
            for url in urls {
                if let Ok(path) = url.to_file_path() {
                    if let Some(s) = path.to_str() {
                        queue_or_emit_file(app_handle, s.to_string());
                    }
                }
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let _ = (app_handle, event);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_percent_encoded_paths() {
        assert_eq!(
            percent_decode("/Users/test/My%20Photo%20%281%29.png").unwrap(),
            "/Users/test/My Photo (1).png"
        );
        assert_eq!(
            percent_decode("C%3A%5CUsers%5Cevan%5Ctest.wav").unwrap(),
            "C:\\Users\\evan\\test.wav"
        );
    }

    #[test]
    fn filters_omni_cli_args() {
        assert!(is_omni_arg("sample.omni"));
        assert!(is_omni_arg("/tmp/CLIP.OMNI"));
        assert!(!is_omni_arg("--flag.omni"));
        assert!(!is_omni_arg("photo.png"));
    }
}
