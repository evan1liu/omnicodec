//! Standalone Native OmniCodec V4 CLI (`omni_decode`) — zero Python, zero PyTorch, zero VLM on decode.
//!
//! Commands:
//!   omni_decode inspect <file.omni> [--json]
//!   omni_decode seek <file.omni> --ms <timestamp_ms> [--json]
//!   omni_decode extract-chunk <file.omni> --index <idx> -o <out_path>
//!   omni_decode decode-v4-image <file.omni> [--json]
//!   omni_decode decode-v4-video-chunk --blob <path> [--json]
//!   omni_decode rans-decode-gaussian --blob <path> --min <i32> --max <i32> --params-json <path>
//!   omni_decode ort-infer --model <path.onnx> --shape <d0,d1,...> [--dtype f32|i64] [--dylib <path>] [--input-name <name>] [--fill <val>]
//!   omni_decode models [--json]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use omni_runtime::{
    decode_quantized_gaussian_rans, decode_v4_gain_map, decode_zd_image_tensor_rans,
    decode_zd_video_v2_y_rans, parse_video_chunk_v2_header, run_onnx_f32_inference,
    run_onnx_i64_inference, ChunkType, OmniContainer, DMCI_CH_Y, INTRA_MAX_R8_SYM,
    INTRA_MAX_Y_SYM, RES8_CHANNELS, V4_DECODER_MODELS,
};
use serde_json::json;

fn usage() {
    eprintln!(
        "omni_decode v{} — Native Rust OmniCodec V4 (.omni) Runtime CLI\n\n\
         USAGE:\n\
           omni_decode inspect <file.omni> [--json]\n\
           omni_decode seek <file.omni> --ms <ms> [--json]\n\
           omni_decode extract-chunk <file.omni> --index <idx> -o <out_file>\n\
           omni_decode decode-v4-image <file.omni> [--json]\n\
           omni_decode decode-v4-video-chunk --blob <path> [--json]\n\
           omni_decode rans-decode-gaussian --blob <path> --min <i32> --max <i32> --params-json <path>\n\
           omni_decode ort-infer --model <file.onnx> --shape <1,32,4,4> [--dtype f32|i64] [--dylib <path>] [--input-name <name>] [--fill <val>]\n\
           omni_decode models [--json]",
        env!("CARGO_PKG_VERSION")
    );
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn cmd_models(args: &[String]) -> Result<(), String> {
    if has_flag(args, "--json") {
        println!("{}", serde_json::to_string_pretty(&V4_DECODER_MODELS).unwrap());
    } else {
        for m in V4_DECODER_MODELS {
            println!("{} ({}) -> {} [vlm_on_decode={}]", m.name, m.modality, m.architecture, m.requires_vlm_on_decode);
        }
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or("Missing <file.omni> path")?;
    let as_json = has_flag(args, "--json");
    let c = OmniContainer::from_file(path).map_err(|e| e.to_string())?;
    let payload = json!({
        "runtime_version": env!("CARGO_PKG_VERSION"),
        "format_version": c.version,
        "header": c.header,
        "compression_ratio": (c.compression_ratio() * 100.0).round() / 100.0,
        "index": c.index,
    });
    if as_json {
        println!("{}", serde_json::to_string_pretty(&payload).unwrap());
    } else {
        println!(
            "OmniCodec {} | route={} ({}) | {}x{} | {} Hz {}ch | {} ms | {} chunks | {} B ({:.2}x)",
            c.header.model_id,
            c.header.route_name,
            c.header.media_type,
            c.header.width,
            c.header.height,
            c.header.sample_rate,
            c.header.channels,
            c.header.duration_ms,
            c.chunk_count(),
            c.index.total_bytes,
            c.compression_ratio()
        );
    }
    Ok(())
}

fn cmd_seek(args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or("Missing <file.omni> path")?;
    let ms: u64 = arg_val(args, "--ms")
        .ok_or("Missing --ms <timestamp_ms>")?
        .parse()
        .map_err(|e| format!("Invalid --ms value: {e}"))?;
    let c = OmniContainer::from_file(path).map_err(|e| e.to_string())?;
    let res = c.seek_ms(ms);
    println!("{}", serde_json::to_string_pretty(&res).unwrap());
    Ok(())
}

fn cmd_extract_chunk(args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or("Missing <file.omni> path")?;
    let idx: usize = arg_val(args, "--index")
        .ok_or("Missing --index <idx>")?
        .parse()
        .map_err(|e| format!("Invalid --index: {e}"))?;
    let out_path = arg_val(args, "-o").ok_or("Missing -o <out_file>")?;
    let c = OmniContainer::from_file(path).map_err(|e| e.to_string())?;
    let data = c.read_chunk(idx).map_err(|e| e.to_string())?;
    fs::write(&out_path, &data).map_err(|e| format!("Failed writing {out_path}: {e}"))?;
    println!(
        "{}",
        json!({"chunk_index": idx, "bytes_written": data.len(), "output": out_path})
    );
    Ok(())
}

fn cmd_decode_v4_image(args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or("Missing <file.omni> path")?;
    let c = OmniContainer::from_file(path).map_err(|e| e.to_string())?;
    let v4 = c
        .index
        .image_v4
        .as_ref()
        .ok_or("Container does not contain an OmniImage-V4 ('OMV4') bitstream")?;
    let blob = c
        .get_chunk(ChunkType::BaseScaffold)
        .map_err(|e| e.to_string())?
        .ok_or("Missing BASE_SCAFFOLD chunk")?;

    let h16 = (v4.padded_h / 16) as usize;
    let w16 = (v4.padded_w / 16) as usize;
    let h8 = (v4.padded_h / 8) as usize;
    let w8 = (v4.padded_w / 8) as usize;

    let gain_idx = if v4.uniform_gain || v4.gain_bytes == 0 {
        vec![2usize; h16 * w16]
    } else {
        let g_slice = &blob[v4.gain_offset..v4.gain_offset + v4.gain_bytes as usize];
        decode_v4_gain_map(g_slice, h16, w16).map_err(|e| e.to_string())?
    };

    let y_slice = &blob[v4.y_offset..v4.y_offset + v4.y_bytes as usize];
    let y_syms = decode_zd_image_tensor_rans(y_slice, DMCI_CH_Y, h16, w16, INTRA_MAX_Y_SYM)
        .map_err(|e| e.to_string())?;
    let y_nonzero = y_syms.iter().filter(|&&v| v != 0).count();

    let (res8_nonzero, res8_sample): (usize, Vec<i32>) = if v4.has_res8 && v4.res8_bytes > 0 {
        let r8_slice = &blob[v4.res8_offset..v4.res8_offset + v4.res8_bytes as usize];
        let r8_syms = decode_zd_image_tensor_rans(r8_slice, RES8_CHANNELS, h8, w8, INTRA_MAX_R8_SYM)
            .map_err(|e| e.to_string())?;
        let nz = r8_syms.iter().filter(|&&v| v != 0).count();
        (nz, r8_syms.iter().take(16).copied().collect())
    } else {
        (0, Vec::new())
    };

    let out = json!({
        "format_v4": v4.format_v4,
        "orig_h": v4.orig_h,
        "orig_w": v4.orig_w,
        "qp": v4.qp,
        "flags": v4.flags,
        "has_res8": v4.has_res8,
        "uniform_gain": v4.uniform_gain,
        "h16": h16,
        "w16": w16,
        "h8": h8,
        "w8": w8,
        "gain_idx": gain_idx,
        "y_total": y_syms.len(),
        "y_nonzero": y_nonzero,
        "y_sample": y_syms.iter().take(32).copied().collect::<Vec<i32>>(),
        "res8_nonzero": res8_nonzero,
        "res8_sample": res8_sample,
    });
    println!("{}", serde_json::to_string(&out).unwrap());
    Ok(())
}

fn cmd_decode_v4_video_chunk(args: &[String]) -> Result<(), String> {
    let blob_path = arg_val(args, "--blob").ok_or("Missing --blob <path>")?;
    let blob = fs::read(&blob_path).map_err(|e| format!("Failed reading video chunk blob: {e}"))?;
    let hdr = parse_video_chunk_v2_header(&blob)
        .ok_or("Invalid OmniVideo-V4 DCVC-UF HT-L chunk header")?;
    if !hdr.is_v2_zero_drift {
        return Err("Chunk does not have v2 zero-drift flag (0x80) set".into());
    }
    let yh = (hdr.padded_h / 16) as usize;
    let yw = (hdr.padded_w / 16) as usize;
    let y_slice = &blob[hdr.y_offset..hdr.y_offset + hdr.y_bytes as usize];
    let y_syms = decode_zd_video_v2_y_rans(y_slice, yh, yw).map_err(|e| e.to_string())?;
    let y_nonzero = y_syms.iter().filter(|&&v| v != 0).count();
    let out = json!({
        "orig_h": hdr.orig_h,
        "orig_w": hdr.orig_w,
        "qp": hdr.qp,
        "is_v2_zero_drift": hdr.is_v2_zero_drift,
        "yh": yh,
        "yw": yw,
        "y_total": y_syms.len(),
        "y_nonzero": y_nonzero,
        "y_sample": y_syms.iter().take(32).copied().collect::<Vec<i32>>(),
    });
    println!("{}", serde_json::to_string(&out).unwrap());
    Ok(())
}

fn cmd_rans_decode_gaussian(args: &[String]) -> Result<(), String> {
    let blob_path = arg_val(args, "--blob").ok_or("Missing --blob <path>")?;
    let min_sym: i32 = arg_val(args, "--min")
        .ok_or("Missing --min")?
        .parse()
        .map_err(|e| format!("Invalid --min: {e}"))?;
    let max_sym: i32 = arg_val(args, "--max")
        .ok_or("Missing --max")?
        .parse()
        .map_err(|e| format!("Invalid --max: {e}"))?;
    let params_path = arg_val(args, "--params-json").ok_or("Missing --params-json <path>")?;

    let blob = fs::read(&blob_path).map_err(|e| format!("Failed reading blob: {e}"))?;
    let params_txt =
        fs::read_to_string(&params_path).map_err(|e| format!("Failed reading params: {e}"))?;
    let params: serde_json::Value =
        serde_json::from_str(&params_txt).map_err(|e| format!("Invalid params JSON: {e}"))?;

    let means: Vec<f64> = params["means"]
        .as_array()
        .ok_or("params.means must be array")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(0.0))
        .collect();
    let stds: Vec<f64> = params["stds"]
        .as_array()
        .ok_or("params.stds must be array")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(1.0))
        .collect();

    let decoded = decode_quantized_gaussian_rans(&blob, min_sym, max_sym, &means, &stds)
        .map_err(|e| e.to_string())?;
    println!("{}", serde_json::to_string(&json!({ "symbols": decoded })).unwrap());
    Ok(())
}

fn cmd_ort_infer(args: &[String]) -> Result<(), String> {
    let model = PathBuf::from(arg_val(args, "--model").ok_or("Missing --model <path.onnx>")?);
    let shape_str = arg_val(args, "--shape").ok_or("Missing --shape <d0,d1,...>")?;
    let shape: Vec<usize> = shape_str
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| format!("Invalid --shape: {e}"))?;
    let dtype = arg_val(args, "--dtype").unwrap_or_else(|| "f32".into());
    let dylib = arg_val(args, "--dylib").map(PathBuf::from);
    let in_name = arg_val(args, "--input-name");
    let n: usize = shape.iter().product();

    let summary = if dtype == "i64" || dtype == "int64" {
        let fill: i64 = arg_val(args, "--fill")
            .map(|s| s.parse::<i64>())
            .transpose()
            .map_err(|e| format!("Invalid --fill i64: {e}"))?
            .unwrap_or(1);
        run_onnx_i64_inference(&model, in_name.as_deref(), &shape, vec![fill; n], dylib.as_deref())
            .map_err(|e| e.to_string())?
    } else {
        let fill: f32 = arg_val(args, "--fill")
            .map(|s| s.parse::<f32>())
            .transpose()
            .map_err(|e| format!("Invalid --fill f32: {e}"))?
            .unwrap_or(0.25);
        run_onnx_f32_inference(&model, in_name.as_deref(), &shape, vec![fill; n], dylib.as_deref())
            .map_err(|e| e.to_string())?
    };

    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = env::args().collect();
    if argv.len() < 2 {
        usage();
        return ExitCode::from(2);
    }
    let cmd = argv[1].as_str();
    let rest = &argv[2..];
    let res = match cmd {
        "inspect" => cmd_inspect(rest),
        "seek" => cmd_seek(rest),
        "extract-chunk" => cmd_extract_chunk(rest),
        "decode-v4-image" => cmd_decode_v4_image(rest),
        "decode-v4-video-chunk" => cmd_decode_v4_video_chunk(rest),
        "rans-decode-gaussian" => cmd_rans_decode_gaussian(rest),
        "ort-infer" => cmd_ort_infer(rest),
        "models" => cmd_models(rest),
        "-h" | "--help" | "help" => {
            usage();
            Ok(())
        }
        other => Err(format!("Unknown subcommand: {other}")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
