//! Cross-platform native image, audio, and video decoders for OmniPlayer local offline encoding.
use image::{metadata::Orientation, DynamicImage, ImageDecoder, ImageFormat, ImageReader};
use std::{f64::consts::PI, ffi::OsStr, fs::File, path::{Path, PathBuf}, process::Command, sync::atomic::{AtomicU64, Ordering}};
use symphonia::core::{audio::SampleBuffer, codecs::{CODEC_TYPE_NULL, DecoderOptions}, errors::Error as SymErr, formats::FormatOptions, io::MediaSourceStream, meta::MetadataOptions, probe::Hint};
use tauri::ipc::Response;

pub const TARGET_SAMPLE_RATE: u32 = 48_000;
const MAX_VIDEO_RGBA_BYTES: usize = 2 * 1024 * 1024 * 1024;
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempFile(PathBuf);
impl TempFile { fn new(ext: &str) -> Self { Self(std::env::temp_dir().join(format!("omni_dec_{}_{}.{}", std::process::id(), TMP_SEQ.fetch_add(1, Ordering::Relaxed), ext))) } }
impl Drop for TempFile { fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); } }

pub fn validate_input_file(path: &str) -> Result<PathBuf, String> {
    let t = path.trim();
    if t.is_empty() || t.contains('\0') { return Err("Invalid empty or NUL file path".into()); }
    let p = PathBuf::from(t);
    if !p.is_file() { return Err(format!("Input file does not exist: {t}")); }
    Ok(std::fs::canonicalize(&p).unwrap_or(p))
}
fn run_cmd(bin: &Path, args: &[&OsStr]) -> Result<Vec<u8>, String> {
    let mut cmd = Command::new(bin);
    #[cfg(target_os = "windows")]
    { use std::os::windows::process::CommandExt; cmd.creation_flags(0x0800_0000); }
    let out = cmd.args(args).output().map_err(|e| format!("{}: {e}", bin.display()))?;
    if !out.status.success() { return Err(format!("{}: {}", bin.display(), String::from_utf8_lossy(&out.stderr).trim())); }
    Ok(out.stdout)
}
pub fn find_binary(name: &str) -> Option<PathBuf> {
    let bin = if cfg!(target_os = "windows") && !name.to_ascii_lowercase().ends_with(".exe") { format!("{name}.exe") } else { name.into() };
    let from_env = std::env::var_os("PATH").into_iter().flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>());
    #[cfg(target_os = "macos")] let extra = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"].into_iter().map(PathBuf::from);
    #[cfg(not(target_os = "macos"))] let extra = std::iter::empty::<PathBuf>();
    from_env.chain(extra).map(|d| d.join(&bin)).find(|c| c.is_file())
}
fn ext_lower(p: &Path) -> String { p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).unwrap_or_default() }
#[inline] fn clean_s(v: f32) -> f32 { if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 } }
fn img_to_rgba(img: DynamicImage) -> Result<(u32, u32, Vec<u8>), String> {
    let rgba = img.to_rgba8(); let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 { Err("Zero image dimensions".into()) } else { Ok((w, h, rgba.into_raw())) }
}
fn decode_img_rs(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let mut dec = ImageReader::open(path).map_err(|e| format!("open: {e}"))?.with_guessed_format().map_err(|e| format!("fmt: {e}"))?.into_decoder().map_err(|e| format!("dec: {e}"))?;
    let orient = dec.orientation().unwrap_or(Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(dec).map_err(|e| format!("decode: {e}"))?;
    img.apply_orientation(orient); img_to_rgba(img)
}
pub fn decode_image_path_to_rgba_buf(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let (ext, mut errs, o) = (ext_lower(path), Vec::new(), OsStr::new);
    let prefer_os = matches!(ext.as_str(), "heic" | "heif" | "avif");
    if !prefer_os { match decode_img_rs(path) { Ok(r) => return Ok(r), Err(e) => errs.push(format!("image: {e}")) } }
    #[cfg(target_os = "macos")]
    { let tmp = TempFile::new("png"); match run_cmd(Path::new("/usr/bin/sips"), &[o("-s"), o("format"), o("png"), path.as_os_str(), o("--out"), tmp.0.as_os_str()]).and_then(|_| decode_img_rs(&tmp.0)) { Ok(r) => return Ok(r), Err(e) => errs.push(e) } }
    if let Some(ff) = find_binary("ffmpeg") {
        match run_cmd(&ff, &[o("-v"), o("error"), o("-i"), path.as_os_str(), o("-frames:v"), o("1"), o("-f"), o("image2pipe"), o("-vcodec"), o("png"), o("pipe:1")]).and_then(|b| image::load_from_memory_with_format(&b, ImageFormat::Png).map_err(|e| format!("png: {e}"))).and_then(img_to_rgba) { Ok(r) => return Ok(r), Err(e) => errs.push(e) }
    }
    if prefer_os { match decode_img_rs(path) { Ok(r) => return Ok(r), Err(e) => errs.push(format!("image: {e}")) } }
    let hint = if prefer_os && !cfg!(target_os = "macos") { " Install ffmpeg on PATH or convert to PNG/JPEG/WebP." } else { "" };
    Err(format!("Could not decode .{}: {}.{}", if ext.is_empty() { "img" } else { &ext }, errs.join("; "), hint))
}
#[tauri::command]
pub async fn decode_image_to_rgba(path: String) -> Result<Response, String> {
    let p = validate_input_file(&path)?;
    tokio::task::spawn_blocking(move || {
        let (w, h, rgba) = decode_image_path_to_rgba_buf(&p)?;
        let mut out = Vec::with_capacity(8 + rgba.len());
        out.extend_from_slice(&w.to_le_bytes()); out.extend_from_slice(&h.to_le_bytes()); out.extend_from_slice(&rgba);
        Ok::<Response, String>(Response::new(out))
    }).await.map_err(|e| format!("Image task failed: {e}"))?
}

pub fn resample_channel(input: &[f32], in_sr: u32, out_sr: u32) -> Vec<f32> {
    if input.is_empty() || in_sr == 0 || out_sr == 0 { return Vec::new(); }
    if in_sr == out_sr { return input.iter().map(|&v| clean_s(v)).collect(); }
    let out_len = (((input.len() as u128) * (out_sr as u128) + (in_sr as u128 / 2)) / (in_sr as u128)).max(1) as usize;
    let (ratio, cutoff, max_i) = (in_sr as f64 / out_sr as f64, (out_sr as f64 / in_sr as f64).min(1.0), (input.len() - 1) as isize);
    let rad = (16.0 / cutoff).min(64.0);
    (0..out_len).map(|i| {
        let (c, mut acc, mut ws) = ((i as f64 + 0.5) * ratio - 0.5, 0.0f64, 0.0f64);
        for j in ((c - rad).ceil() as isize)..=((c + rad).floor() as isize) {
            let (d, x) = (j as f64 - c, (j as f64 - c) * cutoff);
            let w = (if x.abs() < 1e-9 { 1.0 } else { (PI * x).sin() / (PI * x) }) * 0.5 * (1.0 + (PI * d / rad).cos());
            acc += clean_s(input[j.clamp(0, max_i) as usize]) as f64 * w; ws += w;
        }
        if ws.abs() > 1e-9 { clean_s((acc / ws) as f32) } else { 0.0 }
    }).collect()
}
fn decode_audio_symphonia(path: &Path) -> Result<(Vec<f32>, Vec<f32>), String> {
    let mss = MediaSourceStream::new(Box::new(File::open(path).map_err(|e| format!("open: {e}"))?), Default::default());
    let mut hint = Hint::new(); let ext = ext_lower(path); if !ext.is_empty() { hint.with_extension(&ext); }
    let mut probed = symphonia::default::get_probe().format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default()).map_err(|e| format!("probe: {e}"))?;
    let (codecs, mut sel, mut saw, mut lerr) = (symphonia::default::get_codecs(), None, false, String::new());
    for t in probed.format.tracks() {
        if t.codec_params.codec == CODEC_TYPE_NULL { continue; }
        saw = true;
        match codecs.make(&t.codec_params, &DecoderOptions::default()) { Ok(d) => { sel = Some((t.id, d, t.codec_params.sample_rate.unwrap_or(TARGET_SAMPLE_RATE))); break; } Err(e) => lerr = e.to_string() }
    }
    let (tid, mut dec, mut sr) = sel.ok_or_else(|| if !saw { "NO_AUDIO_TRACK".into() } else { format!("codec: {lerr}") })?;
    let (mut left, mut right, mut sbuf, mut bad) = (Vec::new(), Vec::new(), None::<SampleBuffer<f32>>, 0usize);
    loop {
        let pkt = match probed.format.next_packet() {
            Ok(p) => p, Err(SymErr::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymErr::ResetRequired) => { dec.reset(); continue; }
            Err(e) => { if left.is_empty() { return Err(format!("read: {e}")); } break; }
        };
        if pkt.track_id() != tid { continue; }
        match dec.decode(&pkt) {
            Ok(d) => {
                let spec = *d.spec(); if spec.rate > 0 { sr = spec.rate; }
                let ch = spec.channels.count().max(1);
                if sbuf.as_ref().map(|b| (b.capacity() as u64) < (d.capacity() as u64) * (ch as u64)).unwrap_or(true) { sbuf = Some(SampleBuffer::<f32>::new(d.capacity() as u64, spec)); }
                if let Some(b) = sbuf.as_mut() {
                    b.copy_interleaved_ref(d); let s = b.samples();
                    if ch == 1 { for &v in s { let c = clean_s(v); left.push(c); right.push(c); } }
                    else if ch >= 6 { const K: f32 = std::f32::consts::FRAC_1_SQRT_2; const N: f32 = 1.0 / (1.0 + 2.0 * K); for c in s.chunks_exact(ch) { left.push(clean_s((c[0] + K * c[2] + K * c[4]) * N)); right.push(clean_s((c[1] + K * c[2] + K * c[5]) * N)); } }
                    else { for c in s.chunks_exact(ch) { left.push(clean_s(c[0])); right.push(clean_s(c[1])); } }
                }
            }
            Err(SymErr::DecodeError(_)) => { bad += 1; if bad > 64 && left.is_empty() { return Err("Corrupt audio".into()); } }
            Err(SymErr::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymErr::ResetRequired) => dec.reset(),
            Err(e) => { if left.is_empty() { return Err(format!("decode: {e}")); } break; }
        }
    }
    if left.is_empty() { return Err("Decoded audio contains zero samples".into()); }
    Ok((resample_channel(&left, sr, TARGET_SAMPLE_RATE), resample_channel(&right, sr, TARGET_SAMPLE_RATE)))
}
pub fn decode_audio_path_to_pcm48k(path: &Path) -> Result<(Vec<f32>, Vec<f32>), String> {
    let (mut errs, o) = (Vec::new(), OsStr::new);
    match decode_audio_symphonia(path) { Ok(r) => return Ok(r), Err(e) => errs.push(format!("symphonia: {e}")) }
    #[cfg(target_os = "macos")]
    { let tmp = TempFile::new("wav"); match run_cmd(Path::new("/usr/bin/afconvert"), &[o("-f"), o("WAVE"), o("-d"), o("LEF32@48000"), o("-c"), o("2"), path.as_os_str(), tmp.0.as_os_str()]).and_then(|_| decode_audio_symphonia(&tmp.0)) { Ok(r) => return Ok(r), Err(e) => errs.push(e) } }
    if let Some(ff) = find_binary("ffmpeg") {
        match run_cmd(&ff, &[o("-v"), o("error"), o("-i"), path.as_os_str(), o("-vn"), o("-ac"), o("2"), o("-ar"), o("48000"), o("-f"), o("f32le"), o("pipe:1")]) {
            Ok(b) if b.len() >= 8 => { let (mut l, mut r) = (Vec::with_capacity(b.len() / 8), Vec::with_capacity(b.len() / 8)); for c in b.chunks_exact(8) { l.push(clean_s(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))); r.push(clean_s(f32::from_le_bytes([c[4], c[5], c[6], c[7]]))); } return Ok((l, r)); }
            Ok(_) => errs.push("ffmpeg: empty audio".into()), Err(e) => errs.push(e),
        }
    }
    Err(format!("Could not decode audio natively: {}", errs.join("; ")))
}
#[tauri::command]
pub async fn decode_audio_to_pcm48k(path: String) -> Result<Response, String> {
    let p = validate_input_file(&path)?;
    tokio::task::spawn_blocking(move || {
        let (l, r) = decode_audio_path_to_pcm48k(&p)?;
        let n = l.len().min(r.len());
        let n_u32 = u32::try_from(n).map_err(|_| "Audio exceeds max sample count")?;
        let mut out = Vec::with_capacity(8 + n * 8);
        out.extend_from_slice(&TARGET_SAMPLE_RATE.to_le_bytes()); out.extend_from_slice(&n_u32.to_le_bytes());
        for &v in l[..n].iter().chain(&r[..n]) { out.extend_from_slice(&v.to_le_bytes()); }
        Ok::<Response, String>(Response::new(out))
    }).await.map_err(|e| format!("Audio task failed: {e}"))?
}

pub fn parse_fraction(s: &str) -> Option<f32> {
    let t = s.trim();
    let v = if let Some((a, b)) = t.split_once('/') { let d: f64 = b.trim().parse().ok()?; if d <= 0.0 { return None; } a.trim().parse::<f64>().ok()? / d } else { t.parse::<f64>().ok()? };
    (v.is_finite() && v > 0.5 && v <= 240.0).then_some(v as f32)
}
pub fn extract_rotation_degrees(s: &serde_json::Value) -> i32 {
    if let Some(v) = s.get("tags").and_then(|t| t.get("rotate")) { if let Some(n) = v.as_i64().or_else(|| v.as_str().and_then(|x| x.trim().parse().ok())) { return n as i32; } }
    for it in s.get("side_data_list").and_then(|v| v.as_array()).into_iter().flatten() { if let Some(v) = it.get("rotation") { if let Some(f) = v.as_f64().or_else(|| v.as_str().and_then(|x| x.trim().parse().ok())) { return f.round() as i32; } } }
    0
}
pub fn decode_video_path_native(path: &Path, max_frames: Option<u32>) -> Result<(u32, u32, f32, u32, Vec<u8>), String> {
    let (Some(ff), Some(fp)) = (find_binary("ffmpeg"), find_binary("ffprobe")) else { return Err("ERR_NO_FFMPEG: ffmpeg/ffprobe not found on PATH".into()); };
    let o = OsStr::new;
    let pj = run_cmd(&fp, &[o("-v"), o("error"), o("-select_streams"), o("v:0"), o("-show_entries"), o("stream=width,height,avg_frame_rate,r_frame_rate,side_data_list:stream_tags=rotate"), o("-of"), o("json"), path.as_os_str()])?;
    let meta: serde_json::Value = serde_json::from_slice(&pj).map_err(|e| format!("ffprobe json: {e}"))?;
    let st = meta.get("streams").and_then(|v| v.as_array()).and_then(|a| a.first()).ok_or("No video stream found")?;
    let (rw, rh) = (st.get("width").and_then(|v| v.as_u64()).unwrap_or(0) as u32, st.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as u32);
    if rw < 2 || rh < 2 { return Err(format!("Invalid video dimensions: {rw}x{rh}")); }
    let (rot_w, rot_h) = if extract_rotation_degrees(st).abs() % 180 == 90 { (rh, rw) } else { (rw, rh) };
    let (w, h) = ((rot_w & !1).max(2), (rot_h & !1).max(2));
    let fps = st.get("avg_frame_rate").and_then(|v| v.as_str()).and_then(parse_fraction).or_else(|| st.get("r_frame_rate").and_then(|v| v.as_str()).and_then(parse_fraction)).unwrap_or(30.0);
    let fb = (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(4)).ok_or("Video frame size overflow")?;
    let lim = max_frames.filter(|&m| m > 0).map(|m| m.min((MAX_VIDEO_RGBA_BYTES / fb).max(1) as u32)).unwrap_or((MAX_VIDEO_RGBA_BYTES / fb).max(1) as u32).to_string();
    let mut raw = run_cmd(&ff, &[o("-v"), o("error"), o("-i"), path.as_os_str(), o("-map"), o("0:v:0"), o("-vf"), o("scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=bicubic,format=rgba"), o("-color_primaries"), o("bt709"), o("-color_trc"), o("bt709"), o("-colorspace"), o("bt709"), o("-frames:v"), o(&lim), o("-f"), o("rawvideo"), o("-pix_fmt"), o("rgba"), o("pipe:1")])?;
    let n = raw.len() / fb;
    if n == 0 { return Err("No video frames decoded".into()); }
    raw.truncate(n * fb); Ok((w, h, fps, n as u32, raw))
}
#[tauri::command]
pub async fn decode_video_native(path: String, max_frames: Option<u32>) -> Result<Response, String> {
    let p = validate_input_file(&path)?;
    tokio::task::spawn_blocking(move || {
        let (w, h, fps, n, raw) = decode_video_path_native(&p, max_frames)?;
        let mut out = Vec::with_capacity(16 + raw.len());
        out.extend_from_slice(&w.to_le_bytes()); out.extend_from_slice(&h.to_le_bytes()); out.extend_from_slice(&fps.to_le_bytes()); out.extend_from_slice(&n.to_le_bytes()); out.extend_from_slice(&raw);
        Ok::<Response, String>(Response::new(out))
    }).await.map_err(|e| format!("Video task failed: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgba};
    use std::io::Write;

    #[test]
    fn validates_paths_and_metadata() {
        for bad in ["", " ", "a\0b.png", "/nonexistent/omni_missing_file_999.png"] { assert!(validate_input_file(bad).is_err()); }
        assert!((parse_fraction("30000/1001").unwrap() - 29.97003).abs() < 0.001 && parse_fraction("0/0").is_none());
        assert_eq!(extract_rotation_degrees(&serde_json::json!({"tags":{"rotate":"90"}})), 90);
        assert_eq!(extract_rotation_degrees(&serde_json::json!({"side_data_list":[{"rotation":-90}]})), -90);
    }

    #[test]
    fn decodes_images_and_heic() {
        let img = DynamicImage::ImageRgba8(ImageBuffer::from_fn(20, 14, |x, y| Rgba([(x * 12) as u8, (y * 16) as u8, 200, 255])));
        for (ext, fmt) in [("png", ImageFormat::Png), ("jpg", ImageFormat::Jpeg), ("bmp", ImageFormat::Bmp), ("gif", ImageFormat::Gif), ("tiff", ImageFormat::Tiff)] {
            let tmp = TempFile::new(ext);
            if fmt == ImageFormat::Jpeg { img.to_rgb8().save_with_format(&tmp.0, fmt).unwrap(); } else { img.save_with_format(&tmp.0, fmt).unwrap(); }
            let (w, h, rgba) = decode_image_path_to_rgba_buf(&tmp.0).unwrap();
            assert_eq!((w, h, rgba.len()), (20, 14, 20 * 14 * 4));
            assert!((170..=230).contains(&rgba[(7 * 20 + 10) * 4 + 2]));
        }
        #[cfg(target_os = "macos")]
        {
            let (png, heic, o) = (TempFile::new("png"), TempFile::new("heic"), OsStr::new);
            img.save(&png.0).unwrap();
            if run_cmd(Path::new("/usr/bin/sips"), &[o("-s"), o("format"), o("heic"), png.0.as_os_str(), o("--out"), heic.0.as_os_str()]).is_ok() {
                assert_eq!(decode_image_path_to_rgba_buf(&heic.0).unwrap().0, 20);
            }
        }
    }

    #[test]
    fn decodes_wav_and_resamples_44100_to_48000() {
        let tmp = TempFile::new("wav");
        let sine: Vec<f32> = (0..4_410).map(|i| (2.0 * PI * 440.0 * (i as f64) / 44_100.0).sin() as f32 * 0.8).collect();
        let sz = (sine.len() * 2) as u32;
        let mut f = File::create(&tmp.0).unwrap();
        for b in [b"RIFF".as_slice(), &(36 + sz).to_le_bytes(), b"WAVE", b"fmt ", &16u32.to_le_bytes(), &1u16.to_le_bytes(), &1u16.to_le_bytes(), &44_100u32.to_le_bytes(), &88_200u32.to_le_bytes(), &2u16.to_le_bytes(), &16u16.to_le_bytes(), b"data", &sz.to_le_bytes()] { f.write_all(b).unwrap(); }
        for &s in &sine { f.write_all(&((s * 32767.0).round() as i16).to_le_bytes()).unwrap(); }
        let (l, r) = decode_audio_path_to_pcm48k(&tmp.0).unwrap();
        assert_eq!((l.len(), r.len()), (4_800, 4_800)); assert_eq!(l, r);
        let mse: f64 = (400..4_400).map(|i| { let t = (i as f64 + 0.5) / 48_000.0 - 0.5 / 44_100.0; (l[i] as f64 - (2.0 * PI * 440.0 * t).sin() * 0.8).powi(2) }).sum::<f64>() / 4_000.0;
        assert!(mse.sqrt() < 0.01, "RMS error {}", mse.sqrt());
    }

    #[test]
    fn decodes_video_native_if_ffmpeg_available() {
        let (Some(ff), Some(_)) = (find_binary("ffmpeg"), find_binary("ffprobe")) else { return; };
        let (tmp, o) = (TempFile::new("mp4"), OsStr::new);
        run_cmd(&ff, &[o("-y"), o("-v"), o("error"), o("-f"), o("lavfi"), o("-i"), o("testsrc=duration=0.4:size=66x50:rate=10"), o("-pix_fmt"), o("yuv420p"), tmp.0.as_os_str()]).unwrap();
        let (w, h, fps, n, raw) = decode_video_path_native(&tmp.0, None).unwrap();
        assert_eq!((w, h, n, raw.len()), (66, 50, 4, 4 * 66 * 50 * 4));
        assert!((fps - 10.0).abs() < 0.2);
        assert_eq!(decode_video_path_native(&tmp.0, Some(2)).unwrap().3, 2);
    }
}
