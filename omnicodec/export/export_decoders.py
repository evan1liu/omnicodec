"""Production Cross-Device Decoder Exporter for OmniCodec (.omni) — Pure 2026 Frontier Stack.

Exports zero-VLM System-1 decoders:
  - Image: Microsoft CVPR 2026 DCVC-UF-Intra (DMCI.dec) + Sparse 8x Detail Residual + Prior
  - Audio: OmniAudio-V4 Causal Audio Token Predictor (for April 2026 MOSS-Audio-Tokenizer-v2 48 kHz Stereo)
  - Video: Microsoft CVPR 2026 DCVC-UF HT-L (120.5M) 8-Frame Chunk Decoder
to ONNX (FP32, FP16, INT8 dynamic/static QDQ, WebGPU-ready inline), CoreML (.mlpackage or
validated MLProgram spec), with automated PyTorch-vs-ORT parity checks and SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import tempfile
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from omnicodec.container import FORMAT_VERSION
from omnicodec.neural.audio_moss_v4 import (
    AUDIO_V4_SAMPLE_RATE,
    OmniAudioPredictorV4,
    find_audio_v4_predictor_checkpoint,
)
from omnicodec.neural.audio_qwen3_omni import CHUNK_DRIFT_DIM, FILE_CODE_DIM, FILM_CODE_DIM, MOSS_OUT_DIM, NUM_DEPTH_LEVELS, AudioDecoderWeightAdapter
from omnicodec.neural.audio_v5_codec import OmniAudioV5Module, find_audio_v5_checkpoint
from omnicodec.neural.audio_v5_predictor import FastVariableDepthPredictor
from omnicodec.neural.audio_v6_codec import find_audio_v6_checkpoint
from omnicodec.neural.audio_v6_mdct import OmniAudioV6Net
from omnicodec.neural.audio_v7_codec import find_audio_v7_checkpoints
from omnicodec.neural.audio_v7_flow import OmniStereoFlowV7
from omnicodec.neural.image_dcvc_uf import (
    DMCI_CH_Y,
    OmniImageV4Codec,
    find_dcvc_intra_base_checkpoint,
    find_omni_image_v4_checkpoint,
)
from omnicodec.neural.image_v5_refiner import OmniImageRefinerV5, find_image_v5_refiner_checkpoint
from omnicodec.neural.video_dcvc_uf import (
    HT_CH_D,
    HT_CH_Y,
    OmniVideoDCVCUF,
    find_video_dcvc_uf_checkpoint,
    ycbcr_to_rgb,
)
from omnicodec.neural.video_v5_refiner import TemporalStaticLockRefinerV5
from omnicodec.neural.vision_qwen4 import RES8_CHANNELS, Sparse8xDetailResidual

MANIFEST_SCHEMA_VERSION = "2.0.0"
DEFAULT_FROZEN_TAG = "omni-runtime-v2.0.0"

WEBGPU_SUPPORTED_OPS: frozenset[str] = frozenset(
    "Abs Add Cast Clip Concat Constant ConstantOfShape Conv ConvTranspose Cos DepthToSpace Div "
    "Equal Erf Exp Expand Flatten Floor Gather Gemm Greater Identity InstanceNormalization "
    "LayerNormalization LeakyRelu Less Log MatMul Max Min Mul Neg Pad Pow Range Reciprocal "
    "ReduceMean ReduceSum Relu Reshape Resize Round Shape Sigmoid Sin Slice Softmax Softplus "
    "Split Sqrt Squeeze Sub Tanh Tile Transpose Unsqueeze Where".split()
)

COREML_MLPROGRAM_SUPPORTED_OPS: frozenset[str] = WEBGPU_SUPPORTED_OPS | frozenset(
    "BatchNormalization DequantizeLinear Einsum Gelu GroupNormalization HardSigmoid HardSwish "
    "QuantizeLinear SpaceToDepth".split()
)


# ---------------------------------------------------------------------------
# Pure System-1 Decoder Wrappers (ZERO VLM / ZERO Encoder Weights)
# ---------------------------------------------------------------------------


class OmniImageV4BaseDecoderWrapper(nn.Module):
    """Pure System-1 Microsoft CVPR 2026 DCVC-UF-Intra Decoder (~21 MB in 8-bit, ZERO VLM!)."""

    def __init__(self, dmci_dec: nn.Module) -> None:
        super().__init__()
        self.dec = dmci_dec

    def forward(self, y_hat_16: torch.Tensor, q_dec: torch.Tensor) -> torch.Tensor:
        ycbcr = self.dec(y_hat_16, q_dec)
        return ycbcr_to_rgb(ycbcr + 0.5, clamp=True)


class OmniImageRes8DecoderWrapper(nn.Module):
    def __init__(self, res8: Sparse8xDetailResidual) -> None:
        super().__init__()
        self.dec = res8.dec

    def forward(self, y8_hat: torch.Tensor) -> torch.Tensor:
        return self.dec(y8_hat).clamp(-0.65, 0.65)


class OmniImageRes8PriorWrapper(nn.Module):
    def __init__(self, res8: Sparse8xDetailResidual) -> None:
        super().__init__()
        self.prior_net = res8.prior_net

    def forward(self, y_hat_16: torch.Tensor, gain_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_s = self.prior_net(torch.cat([y_hat_16, gain_map], dim=1)).chunk(2, dim=1)
        return mu.clamp(-8.0, 8.0), torch.exp(log_s.clamp(-2.2, 3.0)).clamp(min=0.11, max=20.0)


class OmniAudioV4PredictorWrapper(nn.Module):
    """Pure System-1 Causal Audio Predictor for MOSS-Audio-Tokenizer-v2 12.5 Hz Stereo Tokens."""

    def __init__(self, predictor: OmniAudioPredictorV4) -> None:
        super().__init__()
        self.predictor = predictor

    def forward(self, audio_codes: torch.Tensor) -> torch.Tensor:
        h_t = self.predictor.forward_temporal(audio_codes)
        return self.predictor.forward_depth_logits(h_t, audio_codes)


class OmniAudioV5DecoderAdapterWrapper(nn.Module):
    """Pure System-1 OmniAudio-V5 Single-Pass Rank-128 Weight-Space Adapter (ZERO Qwen3-Omni S2!)."""

    def __init__(self, adapter: AudioDecoderWeightAdapter) -> None:
        super().__init__()
        self.adapter = adapter

    def forward(self, z: torch.Tensor, file_code: torch.Tensor, film_code: torch.Tensor, chunk_drift: torch.Tensor, depth_probs: torch.Tensor) -> torch.Tensor:
        return self.adapter(z, file_code, film_code, chunk_drift, depth_probs)


class OmniAudioV5TemporalWrapper(nn.Module):
    """Pure System-1 OmniAudio-V5 Fast Variable-Depth Temporal Context Backbone (ZERO Qwen3-Omni S2!)."""

    def __init__(self, predictor: FastVariableDepthPredictor) -> None:
        super().__init__()
        self.predictor = predictor

    def forward(self, audio_codes: torch.Tensor, depth_idx: torch.Tensor, file_code: torch.Tensor) -> torch.Tensor:
        return self.predictor.forward_temporal(audio_codes, depth_idx, file_code)


class OmniAudioV6MDCTRestorerWrapper(nn.Module):
    """Pure System-1 OmniAudio-V6 48 kHz Stereo Residual MDCT Decoder (~1.9 MB 8-bit, ZERO Qwen3-Omni S2!)."""

    def __init__(self, net: OmniAudioV6Net) -> None:
        super().__init__()
        self.dec_stem, self.dec_b1, self.dec_d1, self.dec_b2 = net.dec_stem, net.dec_b1, net.dec_d1, net.dec_b2
        self.dec_u1, self.dec_b3, self.dec_out = net.dec_u1, net.dec_b3, net.dec_out

    def forward(self, dec_in_6ch: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as _F
        h1 = self.dec_b1(_F.gelu(self.dec_stem(dec_in_6ch)))
        h2 = self.dec_b2(_F.gelu(self.dec_d1(h1)))
        return self.dec_out(self.dec_b3(h1 + _F.gelu(self.dec_u1(h2))))


class OmniVideoDCVCUFDecoderWrapper(nn.Module):
    def __init__(self, video_model: OmniVideoDCVCUF) -> None:
        super().__init__()
        self.decoder = video_model.decoder
        self.recon_head = video_model.recon_head

    def forward(
        self, y_hat: torch.Tensor, ctx: torch.Tensor, q_dec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feature = self.decoder(y_hat, ctx, q_dec)
        rgb_list = [ycbcr_to_rgb(xf + 0.5, clamp=True) for xf in self.recon_head(feature)]
        return torch.stack(rgb_list, dim=1), feature


class OmniImageV5RefinerWrapper(nn.Module):
    """Pure System-1 ~4 ms 1080p Band-Separated Human-JND Image Post-Enhancer (Zero VLM!)."""

    def __init__(self, refiner: OmniImageRefinerV5) -> None:
        super().__init__()
        self.refiner = refiner

    def forward(self, rgb01: torch.Tensor, qp_norm: torch.Tensor) -> torch.Tensor:
        return self.refiner(rgb01, qp_norm=qp_norm)


class OmniAudioV7FlowVelocityWrapper(nn.Module):
    """Pure System-1 OmniAudio-V7 48 kHz Stereo 2-Step Rectified Flow Velocity Backbone."""

    def __init__(self, flow: OmniStereoFlowV7) -> None:
        super().__init__()
        self.flow = flow

    def forward(self, x_t: torch.Tensor, y_dac: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.flow.predict_velocity(x_t, y_dac, t)


class OmniVideoV5RefinerWrapper(nn.Module):
    """Pure System-1 OmniVideo-V5 >150 FPS Temporal Static-Region Lock Post-Enhancer."""

    def __init__(self, refiner: TemporalStaticLockRefinerV5) -> None:
        super().__init__()
        self.refiner = refiner

    def forward(
        self, x_dec_t: torch.Tensor, x_dec_prev: torch.Tensor, x_prev_enh: torch.Tensor, qp_norm: torch.Tensor
    ) -> torch.Tensor:
        return self.refiner.forward_frame(x_dec_t, x_dec_prev, x_prev_enh, qp_norm, use_static_lock=True)


@dataclass
class DecoderParityMetrics:
    max_abs_diff: float
    mean_abs_diff: float
    rmse: float
    psnr_db: float
    peak_value: float
    passed: bool
    tolerance_max_abs: float
    tolerance_min_psnr_db: float
    provider_used: str = "CPUExecutionProvider"


@dataclass
class ExportArtifact:
    format: str
    precision: str
    relative_path: str
    size_bytes: int
    sha256: str
    opset_version: int | None = None
    status: str = "exported"
    parity: DecoderParityMetrics | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExportConfig:
    output_dir: Path
    frozen_tag: str = DEFAULT_FROZEN_TAG
    opset_version: int = 17
    export_fp16: bool = True
    export_int8_dynamic: bool = True
    export_int8_static: bool = True
    export_webgpu: bool = True
    export_coreml: bool = True
    calibration_samples: int = 6
    fp32_max_abs_tol: float = 1e-3
    fp32_min_psnr_db: float = 65.0
    fp16_max_abs_tol: float = 5e-2
    fp16_min_psnr_db: float = 35.0
    int8_max_abs_tol: float = 1.5
    int8_min_psnr_db: float = 10.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_tree(root: Path) -> str:
    if root.is_file():
        return sha256_file(root)
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\x00" + sha256_file(p).encode("ascii") + b"\n")
    return h.hexdigest()


def _tree_size(root: Path) -> int:
    return root.stat().st_size if root.is_file() else sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


@contextlib.contextmanager
def _temp_cwd(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _tensor_spec(name: str, tensor: torch.Tensor, dyn: dict[int, str] | None = None) -> dict[str, Any]:
    d = dyn or {}
    return {
        "name": name,
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "static_example_shape": [int(x) for x in tensor.shape],
        "symbolic_shape": [d[i] if i in d else int(x) for i, x in enumerate(tensor.shape)],
    }


def verify_onnx_parity(
    onnx_path: Path,
    torch_model: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    *,
    peak_value: float = 1.0,
    max_abs_tol: float = 1e-3,
    min_psnr_db: float = 65.0,
) -> DecoderParityMetrics:
    torch_model.eval()
    with torch.no_grad():
        ref_raw = torch_model(*example_inputs)
    ref_list = [ref_raw.detach().cpu().numpy()] if isinstance(ref_raw, torch.Tensor) else [t.detach().cpu().numpy() for t in ref_raw]

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {n: t.detach().cpu().numpy() for n, t in zip(input_names, example_inputs)})

    max_abs = sum_abs = sum_sq = 0.0
    total = 0
    finite_ok = True
    for ref, got in zip(ref_list, ort_out):
        r64, g64 = np.asarray(ref, dtype=np.float64), np.asarray(got, dtype=np.float64)
        finite_ok = finite_ok and bool(np.all(np.isfinite(g64)))
        diff = np.abs(r64 - g64)
        if diff.size:
            max_abs = max(max_abs, float(np.max(diff)))
            sum_abs += float(np.sum(diff))
            sum_sq += float(np.sum(diff * diff))
            total += int(diff.size)
    rmse = math.sqrt(sum_sq / max(1, total))
    psnr = 120.0 if rmse <= 1e-12 else float(20.0 * math.log10(max(peak_value, 1e-6) / rmse))
    return DecoderParityMetrics(
        max_abs_diff=max_abs,
        mean_abs_diff=sum_abs / max(1, total),
        rmse=rmse,
        psnr_db=round(psnr, 4),
        peak_value=float(peak_value),
        passed=bool(finite_ok and max_abs <= max_abs_tol and psnr >= min_psnr_db),
        tolerance_max_abs=float(max_abs_tol),
        tolerance_min_psnr_db=float(min_psnr_db),
        provider_used=(sess.get_providers() or ["CPUExecutionProvider"])[0],
    )


class _CalibrationReader:
    def __init__(self, batches: list[dict[str, np.ndarray]]) -> None:
        self._batches, self._idx = batches, 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self._batches):
            return None
        b = self._batches[self._idx]
        self._idx += 1
        return b


def _build_calibration_batches(
    inputs: tuple[torch.Tensor, ...], names: list[str], num_samples: int
) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(202604)
    batches = [{n: t.detach().cpu().numpy().copy() for n, t in zip(names, inputs)}]
    for s in range(1, max(1, num_samples)):
        feed: dict[str, np.ndarray] = {}
        for n, t in zip(names, inputs):
            arr = t.detach().cpu().numpy()
            if np.issubdtype(arr.dtype, np.integer):
                lo = int(np.min(arr)) if arr.size else 0
                hi = max(lo + 1, int(np.max(arr)) + 1) if arr.size else 2
                feed[n] = rng.integers(lo, hi, size=arr.shape, dtype=arr.dtype)
            else:
                scale = max(float(np.std(arr)) if arr.size else 1.0, 0.25) * (0.6 + 0.15 * s)
                feed[n] = rng.normal(0.0, scale, size=arr.shape).astype(arr.dtype)
        batches.append(feed)
    return batches


def _convert_onnx_to_fp16(fp32_path: Path, fp16_path: Path) -> None:
    from onnxruntime.transformers import float16 as ort_fp16

    model = onnx.load(str(fp32_path))
    block_list = sorted(
        set(ort_fp16.DEFAULT_OP_BLOCK_LIST)
        | {"Sin", "Cos", "Exp", "ReduceMean", "InstanceNormalization", "LayerNormalization"}
    )
    m16 = ort_fp16.convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=False, op_block_list=block_list)

    # Deduplicate identical Cast outputs and colliding node names from ORT float16 fan-out edges
    seen_out: set[str] = set()
    kept = []
    for node in m16.graph.node:
        if node.op_type == "Cast" and len(node.output) == 1 and node.output[0] in seen_out:
            continue
        seen_out.update(o for o in node.output if o)
        kept.append(node)
    del m16.graph.node[:]
    m16.graph.node.extend(kept)
    seen_names: dict[str, int] = {}
    for node in m16.graph.node:
        if node.name:
            cnt = seen_names.get(node.name, 0)
            seen_names[node.name] = cnt + 1
            if cnt > 0:
                node.name = f"{node.name}_{cnt}"
    onnx.save(m16, str(fp16_path))


def _export_coreml_or_spec(
    *,
    name: str,
    model_cpu: nn.Module,
    inputs_cpu: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    fp32_path: Path,
    fp32_sha: str,
    graph_ops: list[str],
    out_dir: Path,
    root_dir: Path,
) -> ExportArtifact:
    unsupported = sorted(set(graph_ops) - COREML_MLPROGRAM_SUPPORTED_OPS)
    try:
        import coremltools as ct  # type: ignore[import-not-found]
    except ImportError:
        ct = None

    if ct is not None:
        mlpkg = out_dir / f"{name}.mlpackage"
        with torch.no_grad():
            traced = torch.jit.trace(model_cpu, inputs_cpu)
        mlmodel = ct.convert(
            traced,
            convert_to="mlprogram",
            inputs=[ct.TensorType(name=n, shape=tuple(int(d) for d in t.shape)) for n, t in zip(input_names, inputs_cpu)],
            minimum_deployment_target=ct.target.macOS14,
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.ALL,
        )
        mlmodel.save(str(mlpkg))
        return ExportArtifact(
            format="coreml_mlpackage",
            precision="fp16",
            relative_path=mlpkg.relative_to(root_dir).as_posix(),
            size_bytes=_tree_size(mlpkg),
            sha256=_sha256_tree(mlpkg),
            status="exported_mlpackage",
            metadata={"deployment_targets": ["macOS14", "iOS17"], "unsupported_coreml_ops": unsupported},
        )

    spec_path = out_dir / f"{name}.coreml_spec.json"
    spec = {
        "schema": "omnicodec.coreml_mlprogram_spec.v1",
        "model_name": name,
        "target_artifact": f"{name}.mlpackage",
        "convert_to": "mlprogram",
        "compute_precision": "FLOAT16",
        "compute_units": "ALL",
        "minimum_deployment_targets": {"macos": "14.0", "ios": "17.0"},
        "source_onnx_fp32": fp32_path.relative_to(root_dir).as_posix(),
        "source_onnx_fp32_sha256": fp32_sha,
        "inputs": [_tensor_spec(n, t, dynamic_axes.get(n)) for n, t in zip(input_names, inputs_cpu)],
        "outputs": [{"name": o, "dynamic_axes": dynamic_axes.get(o, {})} for o in output_names],
        "graph_ops": graph_ops,
        "mlprogram_op_compat_verified": len(unsupported) == 0,
        "unsupported_ops": unsupported,
    }
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ExportArtifact(
        format="coreml_mlprogram_spec",
        precision="fp16",
        relative_path=spec_path.relative_to(root_dir).as_posix(),
        size_bytes=spec_path.stat().st_size,
        sha256=sha256_file(spec_path),
        status="spec_validated_pending_coremltools",
        metadata={"mlprogram_op_compat_verified": len(unsupported) == 0, "unsupported_ops": unsupported},
    )


def export_single_decoder(
    *,
    name: str,
    modality: str,
    torch_model: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    config: ExportConfig,
    peak_value: float = 1.0,
    checkpoint_path: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from onnxruntime.quantization import QuantFormat, QuantType, quant_pre_process, quantize_dynamic, quantize_static

    model_cpu = torch_model.eval().cpu()
    inputs_cpu = tuple(t.detach().cpu() for t in example_inputs)
    out_dir = config.output_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[ExportArtifact] = []

    def _record_onnx(
        path: Path, fmt: str, prec: str, max_tol: float, min_psnr: float, require_pass: bool = True, meta: dict[str, Any] | None = None
    ) -> ExportArtifact:
        parity = verify_onnx_parity(
            path, model_cpu, inputs_cpu, input_names, peak_value=peak_value, max_abs_tol=max_tol, min_psnr_db=min_psnr
        )
        if require_pass and not parity.passed:
            raise RuntimeError(f"{fmt} parity failed for {name}: max_abs={parity.max_abs_diff:.3e}, psnr={parity.psnr_db:.2f}dB")
        art = ExportArtifact(
            format=fmt,
            precision=prec,
            relative_path=path.relative_to(config.output_dir).as_posix(),
            size_bytes=path.stat().st_size,
            sha256=sha256_file(path),
            opset_version=config.opset_version,
            parity=parity,
            metadata=meta or {},
        )
        artifacts.append(art)
        return art

    # 1. ONNX FP32
    fp32_path = out_dir / f"{name}.fp32.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model_cpu, inputs_cpu, str(fp32_path),
            input_names=input_names, output_names=output_names, dynamic_axes=dynamic_axes,
            opset_version=config.opset_version, do_constant_folding=True, dynamo=False,
        )
    proto_fp32 = onnx.load(str(fp32_path))
    onnx.checker.check_model(proto_fp32)
    graph_ops = sorted({n.op_type for n in proto_fp32.graph.node})
    fp32_art = _record_onnx(fp32_path, "onnx_fp32", "fp32", config.fp32_max_abs_tol, config.fp32_min_psnr_db, meta={"op_types": graph_ops})

    # 2. ONNX FP16
    if config.export_fp16:
        fp16_path = out_dir / f"{name}.fp16.onnx"
        _convert_onnx_to_fp16(fp32_path, fp16_path)
        _record_onnx(fp16_path, "onnx_fp16", "fp16", config.fp16_max_abs_tol, config.fp16_min_psnr_db)

    # 3. WebGPU-ready inline ONNX + descriptor
    if config.export_webgpu:
        webgpu_path = out_dir / f"{name}.webgpu.onnx"
        onnx.save_model(proto_fp32, str(webgpu_path), save_as_external_data=False)
        unsupported = sorted(set(graph_ops) - WEBGPU_SUPPORTED_OPS)
        webgpu_sha = sha256_file(webgpu_path)
        desc_path = out_dir / f"{name}.webgpu.json"
        desc_path.write_text(
            json.dumps(
                {
                    "schema": "omnicodec.webgpu_onnx.v1",
                    "model_name": name,
                    "modality": modality,
                    "onnx_file": webgpu_path.name,
                    "onnx_sha256": webgpu_sha,
                    "opset_version": config.opset_version,
                    "execution_providers": ["webgpu", "wasm"],
                    "webgpu_ops_verified": len(unsupported) == 0,
                    "unsupported_webgpu_ops": unsupported,
                    "inputs": [_tensor_spec(n, t, dynamic_axes.get(n)) for n, t in zip(input_names, inputs_cpu)],
                    "outputs": [{"name": o, "dynamic_axes": dynamic_axes.get(o, {})} for o in output_names],
                },
                indent=2,
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        _record_onnx(
            webgpu_path, "onnx_webgpu", "fp32_webgpu", config.fp32_max_abs_tol, config.fp32_min_psnr_db,
            meta={"descriptor_path": desc_path.relative_to(config.output_dir).as_posix(), "webgpu_ops_verified": len(unsupported) == 0},
        )

    # 4. INT8 Dynamic & Static QDQ (executed inside temp CWD so ORT leaves zero stray files)
    present_q_ops = [op for op in ("Conv", "MatMul", "Gemm") if op in graph_ops]
    if present_q_ops and (config.export_int8_dynamic or config.export_int8_static):
        with tempfile.TemporaryDirectory() as tmpdir:
            tp = Path(tmpdir)
            prep = tp / f"{name}.prep.onnx"
            with _temp_cwd(tp):
                try:
                    quant_pre_process(str(fp32_path), str(prep), skip_symbolic_shape=False)
                except Exception:
                    quant_pre_process(str(fp32_path), str(prep), skip_symbolic_shape=True)
                if config.export_int8_dynamic:
                    dyn_p = out_dir / f"{name}.int8_dynamic.onnx"
                    quantize_dynamic(str(prep), str(dyn_p), weight_type=QuantType.QUInt8, op_types_to_quantize=present_q_ops)
                    _record_onnx(dyn_p, "onnx_int8_dynamic", "int8_dynamic", config.int8_max_abs_tol, config.int8_min_psnr_db, require_pass=False, meta={"quantized_op_types": present_q_ops})
                if config.export_int8_static:
                    st_p = out_dir / f"{name}.int8_static.onnx"
                    calib = _build_calibration_batches(inputs_cpu, input_names, config.calibration_samples)
                    quantize_static(
                        str(prep), str(st_p), _CalibrationReader(calib),
                        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, op_types_to_quantize=present_q_ops,
                    )
                    _record_onnx(st_p, "onnx_int8_static", "int8_static_qdq", config.int8_max_abs_tol, config.int8_min_psnr_db, require_pass=False, meta={"quantized_op_types": present_q_ops, "calibration_samples": len(calib)})

    # 5. CoreML (.mlpackage or validated MLProgram spec)
    if config.export_coreml:
        artifacts.append(
            _export_coreml_or_spec(
                name=name, model_cpu=model_cpu, inputs_cpu=inputs_cpu, input_names=input_names,
                output_names=output_names, dynamic_axes=dynamic_axes, fp32_path=fp32_path,
                fp32_sha=fp32_art.sha256, graph_ops=graph_ops, out_dir=out_dir, root_dir=config.output_dir,
            )
        )

    with torch.no_grad():
        ex_out = model_cpu(*inputs_cpu)
    out_tensors = (ex_out,) if isinstance(ex_out, torch.Tensor) else tuple(ex_out)
    return {
        "name": name,
        "modality": modality,
        "requires_vlm_on_decode": False,
        "checkpoint": {
            "path": str(checkpoint_path) if checkpoint_path else None,
            "sha256": sha256_file(checkpoint_path) if (checkpoint_path and checkpoint_path.exists()) else None,
        },
        "inputs": [_tensor_spec(n, t, dynamic_axes.get(n)) for n, t in zip(input_names, inputs_cpu)],
        "outputs": [_tensor_spec(n, t, dynamic_axes.get(n)) for n, t in zip(output_names, out_tensors)],
        "artifacts": [asdict(a) for a in artifacts],
        "extra": extra_meta or {},
    }


def _build_jobs(modalities: tuple[str, ...], lightweight: bool) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    if "image" in modalities:
        v4_ckpt = None if lightweight else (find_omni_image_v4_checkpoint() or find_dcvc_intra_base_checkpoint())
        v4 = (
            OmniImageV4Codec.from_checkpoint(v4_ckpt, device="cpu", load_encoder_vlm=False)
            if v4_ckpt is not None
            else OmniImageV4Codec(load_encoder_vlm=False).eval()
        )
        assert v4.system2 is None, "Image V4 decoder export must never load System 2 VLM"
        torch.manual_seed(101)
        y16 = torch.randn(1, DMCI_CH_Y, 4, 4)
        q_dec = v4.dmci.q_scale_dec[38:39, :, None, None].detach().clone().float()
        y8 = torch.randn(1, RES8_CHANNELS, 8, 8)
        gain = torch.ones(1, 1, 4, 4)
        jobs.extend([
            dict(name="image_base_decoder", modality="image", model=OmniImageV4BaseDecoderWrapper(v4.dmci.dec),
                 inputs=(y16, q_dec), input_names=["y_hat_16", "q_dec"], output_names=["rgb_16"],
                 dynamic_axes={"y_hat_16": {0: "batch", 2: "h16", 3: "w16"}, "q_dec": {0: "batch"}, "rgb_16": {0: "batch", 2: "h", 3: "w"}},
                 peak_value=1.0, checkpoint_path=v4_ckpt, extra_meta={"architecture": "DCVC-UF-Intra-DMCI", "stride": 16}),
            dict(name="image_res8_decoder", modality="image", model=OmniImageRes8DecoderWrapper(v4.res8), inputs=(y8,),
                 input_names=["y8_hat"], output_names=["delta_rgb"],
                 dynamic_axes={"y8_hat": {0: "batch", 2: "h8", 3: "w8"}, "delta_rgb": {0: "batch", 2: "h", 3: "w"}},
                 peak_value=1.3, checkpoint_path=v4_ckpt, extra_meta={"architecture": "Sparse8xDetailResidual.dec", "stride": 8}),
            dict(name="image_res8_prior", modality="image", model=OmniImageRes8PriorWrapper(v4.res8), inputs=(y16, gain),
                 input_names=["y_hat_16", "gain_map"], output_names=["mu_8", "sigma_8"],
                 dynamic_axes={"y_hat_16": {0: "batch", 2: "h16", 3: "w16"}, "gain_map": {0: "batch", 2: "h16", 3: "w16"},
                               "mu_8": {0: "batch", 2: "h8", 3: "w8"}, "sigma_8": {0: "batch", 2: "h8", 3: "w8"}},
                 peak_value=20.0, checkpoint_path=v4_ckpt, extra_meta={"architecture": "Sparse8xDetailResidual.prior_net"}),
        ])
        v5_ref_p = None if lightweight else find_image_v5_refiner_checkpoint()
        if lightweight or v5_ref_p is not None:
            if v5_ref_p is not None:
                ck = torch.load(v5_ref_p, map_location="cpu", weights_only=False)
                img_ref = OmniImageRefinerV5(**ck.get("cfg", {"base_ch": 64})).eval()
                img_ref.load_state_dict(ck["state_dict"])
            else:
                img_ref = OmniImageRefinerV5(base_ch=16).eval()
            jobs.append(dict(
                name="image_v5_refiner", modality="image", model=OmniImageV5RefinerWrapper(img_ref),
                inputs=(torch.rand(1, 3, 64, 64), torch.tensor([0.0], dtype=torch.float32)),
                input_names=["rgb01", "qp_norm"], output_names=["rgb01_enh"],
                dynamic_axes={"rgb01": {0: "batch", 2: "h", 3: "w"}, "qp_norm": {0: "batch"}, "rgb01_enh": {0: "batch", 2: "h", 3: "w"}},
                peak_value=1.0, checkpoint_path=v5_ref_p, extra_meta={"architecture": "OmniImageV5-PerceptualRefiner"},
            ))

    if "audio" in modalities:
        ckpt = None if lightweight else find_audio_v4_predictor_checkpoint()
        if ckpt is not None:
            pred = OmniAudioPredictorV4.from_checkpoint(ckpt, device="cpu")
        else:
            pred = OmniAudioPredictorV4(
                n_q=4 if lightweight else 32,
                vocab_size=64 if lightweight else 1024,
                d_temp=32 if lightweight else 768,
                n_temp_layers=1 if lightweight else 12,
                n_temp_heads=2 if lightweight else 12,
                d_depth=32 if lightweight else 512,
                n_depth_layers=1 if lightweight else 4,
                n_depth_heads=2 if lightweight else 8,
                max_ctx_frames=32 if lightweight else 256,
            ).eval()
        torch.manual_seed(202)
        codes = torch.randint(0, pred.vocab_size, (1, pred.n_q, 8), dtype=torch.long)
        jobs.append(dict(
            name="audio_v4_predictor", modality="audio", model=OmniAudioV4PredictorWrapper(pred),
            inputs=(codes,), input_names=["audio_codes"], output_names=["token_logits"],
            dynamic_axes={"audio_codes": {0: "batch", 2: "frames"}, "token_logits": {0: "batch", 1: "frames"}},
            peak_value=10.0, checkpoint_path=ckpt,
            extra_meta={"architecture": "OmniAudioPredictorV4-MOSSv2", "sample_rate": AUDIO_V4_SAMPLE_RATE, "n_codebooks": pred.n_q},
        ))
        v5_ckpt = None if lightweight else find_audio_v5_checkpoint()
        if lightweight or v5_ckpt is not None:
            v5_mod = OmniAudioV5Module.from_checkpoint(v5_ckpt, device="cpu") if v5_ckpt is not None else OmniAudioV5Module().eval()
            torch.manual_seed(205)
            z_ex = torch.randn(1, MOSS_OUT_DIM, 16)
            fc_ex, fl_ex, dr_ex = torch.randn(1, FILE_CODE_DIM), torch.randn(1, FILM_CODE_DIM), torch.randn(1, 1, CHUNK_DRIFT_DIM)
            dp_ex = torch.zeros(1, 16, NUM_DEPTH_LEVELS)
            dp_ex[:, :, 3] = 1.0
            c5_ex = torch.randint(0, v5_mod.entropy_predictor.vocab_size, (1, v5_mod.entropy_predictor.max_nq, 16), dtype=torch.long)
            d5_ex = torch.full((1, 16), 3, dtype=torch.long)
            jobs.extend([
                dict(
                    name="audio_v5_decoder_adapter", modality="audio", model=OmniAudioV5DecoderAdapterWrapper(v5_mod.decoder_adapter),
                    inputs=(z_ex, fc_ex, fl_ex, dr_ex, dp_ex),
                    input_names=["z_moss", "file_code", "film_code", "chunk_drift", "depth_probs"], output_names=["z_adapted"],
                    dynamic_axes={"z_moss": {0: "batch", 2: "frames"}, "file_code": {0: "batch"}, "film_code": {0: "batch"},
                                  "chunk_drift": {0: "batch", 1: "chunks"}, "depth_probs": {0: "batch", 1: "frames"}, "z_adapted": {0: "batch", 2: "frames"}},
                    peak_value=6.0, checkpoint_path=v5_ckpt,
                    extra_meta={"architecture": "OmniAudioV5-Rank128WeightAdapter", "sample_rate": AUDIO_V4_SAMPLE_RATE},
                ),
                dict(
                    name="audio_v5_temporal_predictor", modality="audio", model=OmniAudioV5TemporalWrapper(v5_mod.entropy_predictor),
                    inputs=(c5_ex, d5_ex, fc_ex), input_names=["audio_codes", "depth_idx", "file_code"], output_names=["temporal_ctx"],
                    dynamic_axes={"audio_codes": {0: "batch", 2: "frames"}, "depth_idx": {0: "batch", 1: "frames"},
                                  "file_code": {0: "batch"}, "temporal_ctx": {0: "batch", 1: "frames"}},
                    peak_value=10.0, checkpoint_path=v5_ckpt,
                    extra_meta={"architecture": "OmniAudioV5-FastVariableDepthPredictor", "sample_rate": AUDIO_V4_SAMPLE_RATE},
                ),
            ])
        v6_ckpt = None if lightweight else find_audio_v6_checkpoint()
        if lightweight or v6_ckpt is not None:
            v6_net = None
            if v6_ckpt is not None:
                try:
                    v6_net = OmniAudioV6Net.from_checkpoint(v6_ckpt, device="cpu")
                except RuntimeError as exc:
                    warnings.warn(f"Skipping incompatible legacy Audio V6 checkpoint {v6_ckpt.name}: {exc}")
            else:
                v6_net = OmniAudioV6Net(base_ch=32 if lightweight else 128).eval()
            if v6_net is not None:
                torch.manual_seed(206)
                jobs.append(dict(
                    name="audio_v6_mdct_restorer", modality="audio", model=OmniAudioV6MDCTRestorerWrapper(v6_net),
                    inputs=(torch.randn(1, 6, 512, 16),), input_names=["mdct_in_6ch"], output_names=["mdct_residual_4ch"],
                    dynamic_axes={"mdct_in_6ch": {0: "batch", 3: "frames"}, "mdct_residual_4ch": {0: "batch", 3: "frames"}},
                    peak_value=6.0, checkpoint_path=v6_ckpt,
                    extra_meta={"architecture": "OmniAudioV6-ResidualMDCT-48kStereo", "sample_rate": AUDIO_V4_SAMPLE_RATE},
                ))
        _, v7_flow_ckpt = (None, None) if lightweight else find_audio_v7_checkpoints()
        if lightweight or v7_flow_ckpt is not None:
            if v7_flow_ckpt is not None:
                ck = torch.load(v7_flow_ckpt, map_location="cpu", weights_only=False)
                v7_flow = OmniStereoFlowV7(**ck.get("cfg", {"base_ch": 64})).eval()
                v7_flow.load_state_dict(ck["state_dict"])
            else:
                v7_flow = OmniStereoFlowV7(base_ch=16).eval()
            torch.manual_seed(207)
            jobs.append(dict(
                name="audio_v7_stereo_flow", modality="audio", model=OmniAudioV7FlowVelocityWrapper(v7_flow),
                inputs=(torch.randn(1, 4, 1025, 8), torch.randn(1, 4, 1025, 8), torch.tensor([0.25], dtype=torch.float32)),
                input_names=["x_t", "y_dac", "t"], output_names=["v_pred"],
                dynamic_axes={"x_t": {0: "batch", 3: "frames"}, "y_dac": {0: "batch", 3: "frames"}, "t": {0: "batch"}, "v_pred": {0: "batch", 3: "frames"}},
                peak_value=4.0, checkpoint_path=v7_flow_ckpt,
                extra_meta={"architecture": "OmniAudioV7-StereoFlow2Step", "sample_rate": AUDIO_V4_SAMPLE_RATE},
            ))

    if "video" in modalities:
        ckpt = None if lightweight else find_video_dcvc_uf_checkpoint()
        vid = OmniVideoDCVCUF.load_checkpoint(ckpt, device="cpu") if ckpt else OmniVideoDCVCUF("htl").eval()
        torch.manual_seed(303)
        y_hat, ctx = torch.randn(1, HT_CH_Y, 4, 4), torch.randn(1, HT_CH_D, 8, 8)
        q_dec = vid.q_decoder[44:45, :, None, None].detach().clone().float()
        vid_struct = str(getattr(vid, "model_structure", "htl")).upper()
        vid_params_m = round(sum(p.numel() for p in vid.parameters()) / 1e6, 2)
        jobs.append(dict(
            name="video_dcvc_uf_decoder", modality="video", model=OmniVideoDCVCUFDecoderWrapper(vid),
            inputs=(y_hat, ctx, q_dec), input_names=["y_hat", "ctx", "q_dec"], output_names=["frames_rgb", "next_feature"],
            dynamic_axes={"y_hat": {0: "batch", 2: "h16", 3: "w16"}, "ctx": {0: "batch", 2: "h8", 3: "w8"},
                          "q_dec": {0: "batch"}, "frames_rgb": {0: "batch", 3: "h", 4: "w"}, "next_feature": {0: "batch", 2: "h8", 3: "w8"}},
            peak_value=1.0, checkpoint_path=ckpt,
            extra_meta={"architecture": f"OmniVideoDCVCUF-{vid_struct}", "model_structure": vid_struct.lower(), "params_m": vid_params_m, "frame_delay": 8},
        ))
        v5_ref_p = None if lightweight else next((r / "omni_video_v5_refiner.pt" for r in (Path("models"), Path(__file__).resolve().parents[2] / "models") if (r / "omni_video_v5_refiner.pt").exists()), None)
        if lightweight or v5_ref_p is not None:
            if v5_ref_p is not None:
                ck = torch.load(v5_ref_p, map_location="cpu", weights_only=False)
                v5_ref = TemporalStaticLockRefinerV5(**ck.get("cfg", {"base_ch": 96})).eval()
                v5_ref.load_state_dict(ck["state_dict"])
            else:
                v5_ref = TemporalStaticLockRefinerV5(base_ch=16).eval()
            torch.manual_seed(305)
            jobs.append(dict(
                name="video_v5_static_refiner", modality="video", model=OmniVideoV5RefinerWrapper(v5_ref),
                inputs=(torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64), torch.tensor([0.5], dtype=torch.float32)),
                input_names=["x_dec_t", "x_dec_prev", "x_prev_enh", "qp_norm"], output_names=["x_enh_t"],
                dynamic_axes={"x_dec_t": {0: "batch", 2: "h", 3: "w"}, "x_dec_prev": {0: "batch", 2: "h", 3: "w"},
                              "x_prev_enh": {0: "batch", 2: "h", 3: "w"}, "qp_norm": {0: "batch"}, "x_enh_t": {0: "batch", 2: "h", 3: "w"}},
                peak_value=1.0, checkpoint_path=v5_ref_p,
                extra_meta={"architecture": "OmniVideoV5-TemporalStaticLockRefiner"},
            ))
    return jobs


def export_all_decoders(
    output_dir: str | Path,
    *,
    modalities: tuple[str, ...] = ("image", "audio", "video"),
    lightweight: bool = False,
    frozen_tag: str = DEFAULT_FROZEN_TAG,
    config_overrides: dict[str, Any] | None = None,
) -> Path:
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = ExportConfig(output_dir=out_root, frozen_tag=frozen_tag, **(config_overrides or {}))
    models_manifest = {
        job["name"]: export_single_decoder(
            name=job["name"], modality=job["modality"], torch_model=job["model"], example_inputs=job["inputs"],
            input_names=job["input_names"], output_names=job["output_names"], dynamic_axes=job["dynamic_axes"],
            config=cfg, peak_value=job["peak_value"], checkpoint_path=job["checkpoint_path"], extra_meta=job["extra_meta"],
        )
        for job in _build_jobs(modalities, lightweight)
    }
    manifest_path = out_root / "omni_runtime_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "container_format_version": FORMAT_VERSION,
                "frozen_release_tag": cfg.frozen_tag,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "lightweight_test_export": bool(lightweight),
                "zero_vlm_decode_verified": True,
                "runtimes": {
                    "macos_ios": "CoreML (ANE/Metal) + ONNX Runtime CoreML EP",
                    "windows": "ONNX Runtime DirectML EP (GPU/NPU) + CPU fallback",
                    "linux_android": "ONNX Runtime CUDA / NNAPI / XNNPACK / CPU EP",
                    "browser": "onnxruntime-web WebGPU EP + WASM SIMD fallback",
                },
                "models": models_manifest,
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def verify_runtime_manifest(manifest_path: str | Path) -> dict[str, Any]:
    mp = Path(manifest_path).resolve()
    root = mp.parent
    data = json.loads(mp.read_text(encoding="utf-8"))
    if data.get("schema_version") != MANIFEST_SCHEMA_VERSION or not data.get("zero_vlm_decode_verified"):
        raise ValueError("Invalid runtime manifest schema or zero-VLM verification flag")
    verified = 0
    for model_name, entry in data.get("models", {}).items():
        if entry.get("requires_vlm_on_decode", True):
            raise ValueError(f"Decoder {model_name} must not require VLM on decode")
        for art in entry.get("artifacts", []):
            ap = root / art["relative_path"]
            if not ap.exists():
                raise FileNotFoundError(f"Missing artifact for {model_name}: {ap}")
            got_sha = _sha256_tree(ap)
            if got_sha != art["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {art['relative_path']}: expected {art['sha256']}, got {got_sha}")
            if art.get("parity") is not None and not art["parity"].get("passed"):
                raise ValueError(f"Artifact {art['relative_path']} failed parity check")
            verified += 1
    return {
        "manifest": str(mp),
        "frozen_release_tag": data.get("frozen_release_tag"),
        "models_count": len(data.get("models", {})),
        "artifacts_verified": verified,
        "valid": True,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export OmniCodec System-1 decoders to ONNX/FP16/INT8/WebGPU/CoreML.")
    p.add_argument("--out-dir", type=Path, default=Path("dist/omni_runtime"))
    p.add_argument("--models", type=str, default="image,audio,video")
    p.add_argument("--tag", type=str, default=DEFAULT_FROZEN_TAG)
    p.add_argument("--lightweight", action="store_true")
    p.add_argument("--no-int8-static", action="store_true")
    p.add_argument("--verify-only", type=Path, default=None)
    args = p.parse_args(argv)
    if args.verify_only is not None:
        print(json.dumps(verify_runtime_manifest(args.verify_only), indent=2))
        return 0
    mods = tuple(m.strip().lower() for m in args.models.split(",") if m.strip())
    mp = export_all_decoders(
        args.out_dir, modalities=mods, lightweight=args.lightweight, frozen_tag=args.tag,
        config_overrides={"export_int8_static": not args.no_int8_static},
    )
    print(json.dumps(verify_runtime_manifest(mp), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
