//! Cross-platform native image, audio, and video decoders for OmniPlayer local offline encoding.
use image::{metadata::Orientation, DynamicImage, ImageDecoder, ImageFormat, ImageReader};
use std::{f64::consts::PI, ffi::OsStr, fs::File, io::Read, path::{Path, PathBuf}, process::{Command, Stdio}, sync::atomic::{AtomicU64, Ordering}};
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
    let (mut a, mut b) = (in_sr, out_sr); while b != 0 { let t = a % b; a = b; b = t; }
    let (up, down) = ((out_sr / a.max(1)) as usize, (in_sr / a.max(1)) as usize);
    let (exact, n_ph, ratio, cutoff) = (up <= 1024, if up <= 1024 { up } else { 256 }, in_sr as f64 / out_sr as f64, (out_sr as f64 / in_sr as f64).min(1.0));
    let rad = ((12.0 / cutoff).ceil() as usize).clamp(12, 48); let taps = rad * 2;
    let mut tbl = vec![0.0f32; n_ph * taps];
    for p in 0..n_ph {
        let (frac, row, mut ws) = (p as f64 / n_ph as f64, p * taps, 0.0f64);
        for t in 0..taps {
            let x = frac - (t as isize - rad as isize + 1) as f64; let ax = x.abs() * cutoff;
            let w = if ax < 12.0 { let sx = PI * x * cutoff; (if sx.abs() < 1e-8 { 1.0 } else { sx.sin() / sx }) * 0.5 * (1.0 + (PI * ax / 12.0).cos()) } else { 0.0 };
            tbl[row + t] = w as f32; ws += w;
        }
        let inv = if ws > 1e-9 { (1.0 / ws) as f32 } else { 0.0 }; for t in 0..taps { tbl[row + t] *= inv; }
    }
    let clean: Vec<f32> = input.iter().map(|&v| clean_s(v)).collect();
    let (n, safe_lo, safe_hi, mut out, mut num, mut c) = (clean.len() as isize, (rad - 1) as isize, clean.len() as isize - rad as isize - 1, vec![0.0f32; out_len], 0usize, 0isize);
    for (i, slot) in out.iter_mut().enumerate() {
        let (ci, p) = if exact { (c, num) } else { let pos = i as f64 * ratio; let fl = pos.floor(); (fl as isize, (((pos - fl) * n_ph as f64).round() as usize).min(n_ph - 1)) };
        let (w, mut acc) = (&tbl[p * taps..(p + 1) * taps], 0.0f32);
        if ci >= safe_lo && ci <= safe_hi { let s = &clean[(ci - safe_lo) as usize..(ci - safe_lo) as usize + taps]; for t in 0..taps { acc += s[t] * w[t]; } }
        else { let base = ci - safe_lo; for t in 0..taps { acc += clean[(base + t as isize).clamp(0, n - 1) as usize] * w[t]; } }
        *slot = clean_s(acc); if exact { num += down; if num >= up { c += (num / up) as isize; num %= up; } }
    }
    out
}
fn decode_audio_symphonia_raw(path: &Path) -> Result<(u32, Vec<f32>, Vec<f32>), String> {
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
    Ok((sr, left, right))
}
pub fn decode_audio_path_native(path: &Path, preserve_44k: bool) -> Result<(u32, Vec<f32>, Vec<f32>), String> {
    let (mut errs, o) = (Vec::new(), OsStr::new);
    match decode_audio_symphonia_raw(path) {
        Ok((sr, l, r)) => {
            let dst_sr = if preserve_44k && sr == 44_100 { 44_100 } else { TARGET_SAMPLE_RATE };
            return Ok((dst_sr, resample_channel(&l, sr, dst_sr), resample_channel(&r, sr, dst_sr)));
        }
        Err(e) => errs.push(format!("symphonia: {e}")),
    }
    #[cfg(target_os = "macos")]
    { let tmp = TempFile::new("wav"); match run_cmd(Path::new("/usr/bin/afconvert"), &[o("-f"), o("WAVE"), o("-d"), o("LEF32@48000"), o("-c"), o("2"), path.as_os_str(), tmp.0.as_os_str()]).and_then(|_| decode_audio_symphonia_raw(&tmp.0)) { Ok((sr, l, r)) => return Ok((TARGET_SAMPLE_RATE, resample_channel(&l, sr, TARGET_SAMPLE_RATE), resample_channel(&r, sr, TARGET_SAMPLE_RATE))), Err(e) => errs.push(e) } }
    if let Some(ff) = find_binary("ffmpeg") {
        match run_cmd(&ff, &[o("-v"), o("error"), o("-i"), path.as_os_str(), o("-vn"), o("-ac"), o("2"), o("-ar"), o("48000"), o("-f"), o("f32le"), o("pipe:1")]) {
            Ok(b) if b.len() >= 8 => { let (mut l, mut r) = (Vec::with_capacity(b.len() / 8), Vec::with_capacity(b.len() / 8)); for c in b.chunks_exact(8) { l.push(clean_s(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))); r.push(clean_s(f32::from_le_bytes([c[4], c[5], c[6], c[7]]))); } return Ok((TARGET_SAMPLE_RATE, l, r)); }
            Ok(_) => errs.push("ffmpeg: empty audio".into()), Err(e) => errs.push(e),
        }
    }
    Err(format!("Could not decode audio natively: {}", errs.join("; ")))
}
#[tauri::command]
pub async fn decode_audio_to_pcm48k(path: String) -> Result<Response, String> {
    let p = validate_input_file(&path)?;
    tokio::task::spawn_blocking(move || {
        let (sr, l, r) = decode_audio_path_native(&p, true)?;
        let n = l.len().min(r.len());
        let n_u32 = u32::try_from(n).map_err(|_| "Audio exceeds max sample count")?;
        let mut out = Vec::with_capacity(8 + n * 8);
        out.extend_from_slice(&sr.to_le_bytes()); out.extend_from_slice(&n_u32.to_le_bytes());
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
fn run_ffmpeg_prefixed(ff: &Path, args: &[&OsStr], hdr_len: usize) -> Result<Vec<u8>, String> {
    let mut cmd = Command::new(ff);
    #[cfg(target_os = "windows")]
    { use std::os::windows::process::CommandExt; cmd.creation_flags(0x0800_0000); }
    let mut child = cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("{}: {e}", ff.display()))?;
    let mut out = vec![0u8; hdr_len];
    if let Some(mut so) = child.stdout.take() { so.read_to_end(&mut out).map_err(|e| format!("ffmpeg read: {e}"))?; }
    let mut err_buf = Vec::new();
    if let Some(mut se) = child.stderr.take() { let _ = se.read_to_end(&mut err_buf); }
    let st = child.wait().map_err(|e| format!("ffmpeg wait: {e}"))?;
    if !st.success() { return Err(format!("{}: {}", ff.display(), String::from_utf8_lossy(&err_buf).trim())); }
    Ok(out)
}
fn detect_video_color_mode(st: &serde_json::Value) -> (u32, &'static str, &'static str) {
    let gs = |k| st.get(k).and_then(|v| v.as_str()).unwrap_or("").to_ascii_lowercase();
    let (cs, cp, ct, cr, pf) = (gs("color_space"), gs("color_primaries"), gs("color_transfer"), gs("color_range"), gs("pix_fmt"));
    let has_dovi = st.get("side_data_list").and_then(|v| v.as_array()).into_iter().flatten().any(|sd| sd.get("side_data_type").and_then(|v| v.as_str()).unwrap_or("").contains("DOVI"));
    let is_hdr = pf.contains("10") || pf.contains("12") || ct == "arib-std-b67" || ct == "smpte2084" || cp == "bt2020" || cs.starts_with("bt2020") || has_dovi;
    let mode = if ct == "smpte2084" { 2 } else if ct == "arib-std-b67" || is_hdr { 1 } else if cp == "bt2020" || cs.starts_with("bt2020") { 3 } else if cp == "smpte432" || cp == "smpte431" { 4 } else { 0 };
    let mat = if cs.contains("2020") || is_hdr { "bt2020" } else if matches!(cs.as_str(), "smpte170m" | "bt470bg" | "fcc" | "bt601") { "bt601" } else { "bt709" };
    let rng = if matches!(cr.as_str(), "pc" | "full" | "jpeg") { "full" } else { "tv" };
    (mode, mat, rng)
}
fn decode_video_with_prefix(path: &Path, max_frames: Option<u32>, hdr_len: usize) -> Result<(u32, u32, f32, u32, u32, Vec<u8>), String> {
    let (Some(ff), Some(fp)) = (find_binary("ffmpeg"), find_binary("ffprobe")) else { return Err("ERR_NO_FFMPEG: ffmpeg/ffprobe not found on PATH".into()); };
    let o = OsStr::new;
    let pj = run_cmd(&fp, &[o("-v"), o("error"), o("-select_streams"), o("v:0"), o("-show_entries"), o("stream=width,height,pix_fmt,color_range,color_space,color_primaries,color_transfer,avg_frame_rate,r_frame_rate,side_data_list:stream_tags=rotate"), o("-of"), o("json"), path.as_os_str()])?;
    let meta: serde_json::Value = serde_json::from_slice(&pj).map_err(|e| format!("ffprobe json: {e}"))?;
    let st = meta.get("streams").and_then(|v| v.as_array()).and_then(|a| a.first()).ok_or("No video stream found")?;
    let (rw, rh) = (st.get("width").and_then(|v| v.as_u64()).unwrap_or(0) as u32, st.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as u32);
    if rw < 2 || rh < 2 { return Err(format!("Invalid video dimensions: {rw}x{rh}")); }
    let (rot_w, rot_h) = if extract_rotation_degrees(st).abs() % 180 == 90 { (rh, rw) } else { (rw, rh) };
    let (w, h) = ((rot_w & !1).max(2), (rot_h & !1).max(2));
    let fps = st.get("avg_frame_rate").and_then(|v| v.as_str()).and_then(parse_fraction).or_else(|| st.get("r_frame_rate").and_then(|v| v.as_str()).and_then(parse_fraction)).unwrap_or(30.0);
    let (color_mode, in_mat, in_rng) = detect_video_color_mode(st);
    let vf = format!("scale=trunc(iw/2)*2:trunc(ih/2)*2:in_color_matrix={in_mat}:in_range={in_rng}:out_range=full:flags=accurate_rnd+full_chroma_int,format=rgba");
    let fb = (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(4)).ok_or("Video frame size overflow")?;
    let lim = max_frames.filter(|&m| m > 0).map(|m| m.min((MAX_VIDEO_RGBA_BYTES / fb).max(1) as u32)).unwrap_or((MAX_VIDEO_RGBA_BYTES / fb).max(1) as u32).to_string();
    let tail = [o("-i"), path.as_os_str(), o("-map"), o("0:v:0"), o("-vf"), o(&vf), o("-frames:v"), o(&lim), o("-f"), o("rawvideo"), o("-pix_fmt"), o("rgba"), o("pipe:1")];
    let hw_args: Vec<&OsStr> = [o("-v"), o("error"), o("-hwaccel"), o("auto")].into_iter().chain(tail).collect();
    let sw_args: Vec<&OsStr> = [o("-v"), o("error")].into_iter().chain(tail).collect();
    let mut raw = run_ffmpeg_prefixed(&ff, &hw_args, hdr_len).or_else(|_| run_ffmpeg_prefixed(&ff, &sw_args, hdr_len))?;
    let n = raw.len().saturating_sub(hdr_len) / fb;
    if n == 0 { return Err("No video frames decoded".into()); }
    raw.truncate(hdr_len + n * fb);
    Ok((w, h, fps, n as u32, color_mode, raw))
}
#[tauri::command]
pub async fn decode_video_native(path: String, max_frames: Option<u32>) -> Result<Response, String> {
    let p = validate_input_file(&path)?;
    tokio::task::spawn_blocking(move || {
        let (w, h, fps, n, color_mode, mut out) = decode_video_with_prefix(&p, max_frames, 20)?;
        out[0..4].copy_from_slice(&w.to_le_bytes()); out[4..8].copy_from_slice(&h.to_le_bytes()); out[8..12].copy_from_slice(&fps.to_le_bytes()); out[12..16].copy_from_slice(&n.to_le_bytes()); out[16..20].copy_from_slice(&color_mode.to_le_bytes());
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
        let (_, l, r) = decode_audio_path_native(&tmp.0, false).unwrap();
        assert_eq!((l.len(), r.len()), (4_800, 4_800)); assert_eq!(l, r);
        let mse: f64 = (400..4_400).map(|i| { let t = (i as f64 + 0.5) / 48_000.0 - 0.5 / 44_100.0; (l[i] as f64 - (2.0 * PI * 440.0 * t).sin() * 0.8).powi(2) }).sum::<f64>() / 4_000.0;
        assert!(mse.sqrt() < 0.01, "RMS error {}", mse.sqrt());
    }

    #[test]
    fn decodes_video_native_if_ffmpeg_available() {
        let (Some(ff), Some(_)) = (find_binary("ffmpeg"), find_binary("ffprobe")) else { return; };
        let (tmp, o) = (TempFile::new("mp4"), OsStr::new);
        run_cmd(&ff, &[o("-y"), o("-v"), o("error"), o("-f"), o("lavfi"), o("-i"), o("testsrc=duration=0.4:size=66x50:rate=10"), o("-pix_fmt"), o("yuv420p"), tmp.0.as_os_str()]).unwrap();
        let (w, h, fps, n, cm, raw) = decode_video_with_prefix(&tmp.0, None, 0).unwrap();
        assert_eq!((w, h, n, cm, raw.len()), (66, 50, 4, 0, 4 * 66 * 50 * 4));
        assert!((fps - 10.0).abs() < 0.2);
        assert_eq!(decode_video_with_prefix(&tmp.0, Some(2), 0).unwrap().3, 2);
    }
}
