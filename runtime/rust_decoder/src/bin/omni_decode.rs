//! Standalone Native OmniCodec CLI (`omni_decode`) — zero Python, zero PyTorch required.
//!
//! Commands:
//!   omni_decode inspect <file.omni> [--json]
//!   omni_decode seek <file.omni> --ms <timestamp_ms> [--json]
//!   omni_decode extract-chunk <file.omni> --index <idx> -o <out_path>
//!   omni_decode decode-v3-masks <file.omni> [--json]
//!   omni_decode rans-decode-gaussian --blob <path> --min <i32> --max <i32> --params-json <path>
//!   omni_decode ort-infer --model <path.onnx> --shape <d0,d1,...> [--dylib <path>] [--input-name <name>] [--fill <f32>]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use omni_runtime::{
    decode_quantized_gaussian_rans, decode_v3_binary_mask, decode_v3_gain_map,
    run_onnx_f32_inference, ChunkType, OmniContainer,
};
use serde_json::json;

fn usage() {
    eprintln!(
        "omni_decode v{} — Native Rust OmniCodec (.omni) Runtime CLI\n\n\
         USAGE:\n\
           omni_decode inspect <file.omni> [--json]\n\
           omni_decode seek <file.omni> --ms <ms> [--json]\n\
           omni_decode extract-chunk <file.omni> --index <idx> -o <out_file>\n\
           omni_decode decode-v3-masks <file.omni> [--json]\n\
           omni_decode rans-decode-gaussian --blob <path> --min <i32> --max <i32> --params-json <path>\n\
           omni_decode ort-infer --model <file.onnx> --shape <1,32,4,4> [--dylib <path>] [--input-name <name>] [--fill <f32>]",
        env!("CARGO_PKG_VERSION")
    );
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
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
            "OmniCodec {} | route={} ({}) | {}x{} | {} ms | {} chunks | {} B ({:.2}x)",
            c.header.model_id,
            c.header.route_name,
            c.header.media_type,
            c.header.width,
            c.header.height,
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

fn cmd_decode_v3_masks(args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or("Missing <file.omni> path")?;
    let c = OmniContainer::from_file(path).map_err(|e| e.to_string())?;
    let v3 = c
        .index
        .image_v3
        .as_ref()
        .ok_or("Container does not contain an OmniImage-V3 ('O3') bitstream")?;
    let blob = c
        .get_chunk(ChunkType::BaseScaffold)
        .map_err(|e| e.to_string())?
        .ok_or("Missing BASE_SCAFFOLD chunk")?;

    let h16 = (v3.padded_h / 16) as usize;
    let w16 = (v3.padded_w / 16) as usize;
    let h8 = (v3.padded_h / 8) as usize;
    let w8 = (v3.padded_w / 8) as usize;

    let g_slice = &blob[v3.gain_offset..v3.gain_offset + v3.gain_bytes as usize];
    let m_slice = &blob[v3.res8_mask_offset..v3.res8_mask_offset + v3.res8_mask_bytes as usize];

    let gain_idx = decode_v3_gain_map(g_slice, h16, w16).map_err(|e| e.to_string())?;
    let res8_mask = decode_v3_binary_mask(m_slice, h8, w8).map_err(|e| e.to_string())?;
    let active_blocks = res8_mask.iter().filter(|&&b| b).count();

    let out = json!({
        "orig_h": v3.orig_h,
        "orig_w": v3.orig_w,
        "h16": h16,
        "w16": w16,
        "h8": h8,
        "w8": w8,
        "gain_idx": gain_idx,
        "res8_mask": res8_mask,
        "active_res8_blocks": active_blocks,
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
    let params_txt = fs::read_to_string(&params_path).map_err(|e| format!("Failed reading params: {e}"))?;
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
    let fill: f32 = arg_val(args, "--fill")
        .map(|s| s.parse::<f32>())
        .transpose()
        .map_err(|e| format!("Invalid --fill: {e}"))?
        .unwrap_or(0.25);
    let dylib = arg_val(args, "--dylib").map(PathBuf::from);
    let in_name = arg_val(args, "--input-name");

    let n: usize = shape.iter().product();
    let data = vec![fill; n];
    let summary = run_onnx_f32_inference(
        &model,
        in_name.as_deref(),
        &shape,
        data,
        dylib.as_deref(),
    )
    .map_err(|e| e.to_string())?;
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
        "decode-v3-masks" => cmd_decode_v3_masks(rest),
        "rans-decode-gaussian" => cmd_rans_decode_gaussian(rest),
        "ort-infer" => cmd_ort_infer(rest),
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
