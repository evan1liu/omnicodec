//! OmniPlayer native desktop backend (macOS RunEvent::Opened, Windows single-instance, binary IPC, safe batch export).
mod fast_codec;
mod media_decode;
mod model_cache;
mod native_ort;
mod video_pipe;

use fast_codec::{fast_ovy5_encode, fast_ovy5_open, fast_ovy5_step, fast_pulse_scales};
use media_decode::{decode_audio_to_pcm48k, decode_image_to_rgba, decode_video_native};
use model_cache::{clear_dir_files, fetch_or_load_asset, resolve_cache_dir, resolve_local_override, walk_dir_stats, CacheInfo, ModelCacheState};
use native_ort::{native_ort_load, native_ort_run};
use video_pipe::{native_video_chunk_decode, native_video_gop_close, native_video_gop_open};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use tauri::ipc::{InvokeBody, Request, Response};
use tauri::{AppHandle, Emitter, Manager, State};

#[derive(Default)]
struct OpenFileState { pending: Mutex<Vec<String>>, frontend_ready: AtomicBool }

const SUPPORTED_INPUT_EXTS: &[&str] = &[
    "omni", "png", "jpg", "jpeg", "webp", "heic", "heif", "avif", "bmp", "gif", "tif", "tiff",
    "wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "aiff", "aif", "caf",
    "mp4", "mov", "m4v", "mkv", "webm", "avi", "ts", "mts",
];

fn is_supported_input_arg(arg: &str) -> bool {
    !arg.starts_with('-') && Path::new(arg).extension().and_then(|e| e.to_str())
        .is_some_and(|e| SUPPORTED_INPUT_EXTS.contains(&e.to_ascii_lowercase().as_str()))
}

fn extract_input_paths<I, S>(args: I, cwd: Option<&str>) -> Vec<String>
where I: IntoIterator<Item = S>, S: AsRef<str> {
    args.into_iter().skip(1).filter_map(|raw| {
        let s = raw.as_ref().trim();
        if !is_supported_input_arg(s) { return None; }
        let p = Path::new(s);
        let res = if p.is_absolute() { p.to_path_buf() } else if let Some(b) = cwd { Path::new(b).join(p) } else { p.to_path_buf() };
        res.is_file().then(|| res.to_str().map(str::to_string)).flatten()
    }).collect()
}

fn queue_or_emit_files(app: &AppHandle, paths: Vec<String>) {
    if paths.is_empty() { return; }
    let st = app.state::<OpenFileState>();
    if st.frontend_ready.load(Ordering::SeqCst) { let _ = app.emit("open-files", paths); }
    else if let Ok(mut q) = st.pending.lock() { for p in paths { if !q.contains(&p) { q.push(p); } } }
    if let Some(w) = app.get_webview_window("main") { let _ = w.unminimize(); let _ = w.show(); let _ = w.set_focus(); }
}

fn percent_decode(input: &str) -> Result<String, String> {
    let (b, mut out, mut i) = (input.as_bytes(), Vec::with_capacity(input.len()), 0);
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = std::str::from_utf8(&b[i + 1..i + 3]).map_err(|_| "Invalid percent escape")?;
            out.push(u8::from_str_radix(hex, 16).map_err(|_| format!("Invalid hex %{hex}"))?);
            i += 3;
        } else { out.push(b[i]); i += 1; }
    }
    String::from_utf8(out).map_err(|e| format!("Invalid UTF-8 path: {e}"))
}

pub fn resolve_safe_output_path(dir: &Path, filename: &str) -> Result<PathBuf, String> {
    let trimmed = filename.trim();
    if trimmed.is_empty() || trimmed.contains('\0') || trimmed.contains('/') || trimmed.contains('\\') {
        return Err(format!("Invalid output filename: {filename}"));
    }
    let mut comps = Path::new(trimmed).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(seg)), None) => Ok(dir.join(seg)),
        _ => Err(format!("Unsafe output filename: {filename}")),
    }
}

fn raw_body<'a>(req: &'a Request<'_>) -> Result<&'a [u8], String> {
    match req.body() { InvokeBody::Raw(b) => Ok(b.as_slice()), InvokeBody::Json(_) => Err("Expected raw binary body".into()) }
}

fn req_header(req: &Request<'_>, name: &str) -> Result<String, String> {
    let raw = req.headers().get(name).and_then(|v| v.to_str().ok()).ok_or_else(|| format!("Missing {name} header"))?;
    percent_decode(raw)
}

#[tauri::command]
fn take_pending_files(state: State<'_, OpenFileState>) -> Vec<String> {
    state.frontend_ready.store(true, Ordering::SeqCst);
    state.pending.lock().map(|mut q| std::mem::take(&mut *q)).unwrap_or_default()
}

#[tauri::command]
async fn read_omni_file(path: String) -> Result<Response, String> {
    let bytes = tokio::fs::read(&path).await.map_err(|e| format!("Failed reading {path}: {e}"))?;
    if bytes.len() < 17 || &bytes[0..4] != b"OMNI" { return Err("File does not have a valid OMNI container header".into()); }
    Ok(Response::new(bytes))
}

#[tauri::command]
async fn read_local_file(path: String) -> Result<Response, String> {
    tokio::fs::read(&path).await.map(Response::new).map_err(|e| format!("Failed reading {path}: {e}"))
}

#[tauri::command]
fn get_file_name(path: String) -> String {
    Path::new(&path).file_name().and_then(|s| s.to_str()).unwrap_or("decoded.omni").to_string()
}

#[tauri::command]
fn get_file_size(path: String) -> Result<u64, String> {
    std::fs::metadata(&path).map(|m| m.len()).map_err(|e| format!("Failed reading metadata for {path}: {e}"))
}

#[tauri::command]
async fn save_export_file(request: Request<'_>) -> Result<(), String> {
    let target = req_header(&request, "x-file-path")?;
    tokio::fs::write(&target, raw_body(&request)?).await.map_err(|e| format!("Failed writing {target}: {e}"))
}

#[tauri::command]
async fn write_file_to_dir(request: Request<'_>) -> Result<String, String> {
    let dir_str = req_header(&request, "x-dir-path")?;
    let filename = req_header(&request, "x-file-name")?;
    let dir_path = Path::new(&dir_str);
    if !dir_path.is_dir() { return Err(format!("Destination is not an existing folder: {dir_str}")); }
    let out = resolve_safe_output_path(dir_path, &filename)?;
    tokio::fs::write(&out, raw_body(&request)?).await.map_err(|e| format!("Failed writing {}: {e}", out.display()))?;
    Ok(out.to_string_lossy().to_string())
}

#[tauri::command]
async fn fetch_model_asset(app: AppHandle, state: State<'_, ModelCacheState>, rel_path: String, label: Option<String>) -> Result<Response, String> {
    Ok(Response::new(fetch_or_load_asset(&app, &state, &rel_path, label.as_deref().unwrap_or(&rel_path)).await?))
}

#[tauri::command]
fn get_cache_info(app: AppHandle, state: State<'_, ModelCacheState>) -> Result<CacheInfo, String> {
    let cache_dir = resolve_cache_dir(&app)?;
    let (cached_files, total_bytes) = walk_dir_stats(&cache_dir);
    Ok(CacheInfo { cache_dir: cache_dir.to_string_lossy().into(), custom_dir: resolve_local_override(&state).map(|p| p.to_string_lossy().into()), cached_files, total_bytes })
}

#[tauri::command]
fn clear_model_cache(app: AppHandle) -> Result<u64, String> { clear_dir_files(&resolve_cache_dir(&app)?) }

#[tauri::command]
fn set_custom_models_dir(app: AppHandle, state: State<'_, ModelCacheState>, dir: Option<String>) -> Result<CacheInfo, String> {
    if let Ok(mut g) = state.custom_dir.lock() { *g = dir.filter(|s| !s.trim().is_empty()).map(PathBuf::from); }
    get_cache_info(app, state)
}

pub fn run() {
    let builder = tauri::Builder::default().manage(OpenFileState::default()).manage(ModelCacheState::default()).plugin(tauri_plugin_dialog::init());
    #[cfg(desktop)]
    let builder = builder.plugin(tauri_plugin_single_instance::init(|app, args, cwd| {
        queue_or_emit_files(app, extract_input_paths(args, Some(&cwd)));
        if let Some(w) = app.get_webview_window("main") { let _ = w.unminimize(); let _ = w.show(); let _ = w.set_focus(); }
    }));
    let app = builder
        .setup(|app| { queue_or_emit_files(app.handle(), extract_input_paths(std::env::args(), None)); Ok(()) })
        .invoke_handler(tauri::generate_handler![take_pending_files, read_omni_file, read_local_file, get_file_name, get_file_size, decode_image_to_rgba, decode_audio_to_pcm48k, decode_video_native, save_export_file, write_file_to_dir, fetch_model_asset, get_cache_info, clear_model_cache, set_custom_models_dir, native_ort_load, native_ort_run, native_video_gop_open, native_video_chunk_decode, native_video_gop_close, fast_pulse_scales, fast_ovy5_encode, fast_ovy5_open, fast_ovy5_step])
        .build(tauri::generate_context!())
        .expect("failed to build OmniPlayer");

    app.run(|app_handle, event| {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if let tauri::RunEvent::Opened { urls } = event {
            queue_or_emit_files(app_handle, urls.into_iter().filter_map(|u| u.to_file_path().ok()?.to_str().map(str::to_string)).collect());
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
        assert_eq!(percent_decode("/Users/test/My%20Photo%20%281%29.png").unwrap(), "/Users/test/My Photo (1).png");
        assert_eq!(percent_decode("C%3A%5CUsers%5Cevan%5Ctest.wav").unwrap(), "C:\\Users\\evan\\test.wav");
    }
    #[test]
    fn filters_supported_cli_args() {
        for ok in ["sample.omni", "/tmp/PHOTO.PNG", "shot.jpeg", "art.webp", "iphone.HEIC", "a.heif", "b.avif", "c.tif", "d.TIFF", "e.bmp", "f.gif", "t.wav", "s.MP3", "v.m4a", "a.aac", "m.flac", "c.ogg", "n.opus", "s.aiff", "s.aif", "c.caf", "m.mp4", "i.MOV", "f.m4v", "r.mkv", "w.webm", "o.avi", "b.ts", "c.mts"] {
            assert!(is_supported_input_arg(ok), "should accept {ok}");
        }
        for bad in ["--flag.omni", "-v", "notes.txt", "archive.zip", "README"] { assert!(!is_supported_input_arg(bad), "should reject {bad}"); }
    }
    #[test]
    fn write_file_to_dir_rejects_traversal() {
        let dir = Path::new("/tmp/omni_out");
        for bad in ["", " ", ".", "..", "../evil.omni", "sub/a.omni", "sub\\a.omni", "/etc/passwd", "a\0b.omni"] {
            assert!(resolve_safe_output_path(dir, bad).is_err(), "should reject {bad:?}");
        }
        assert_eq!(resolve_safe_output_path(dir, "photo.omni").unwrap(), PathBuf::from("/tmp/omni_out/photo.omni"));
    }
}
