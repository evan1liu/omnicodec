"""Colab H100/G4 Cloud Batch Pack: X-Demo 26 Assets + Tecnick20 + CompressAI PGV5 + Exact UVG OVY5."""
from __future__ import annotations

import argparse, concurrent.futures, gc, hashlib, json, math, os, platform, struct, sys, tempfile, time
from pathlib import Path
from typing import Any

os.environ["OMNI_VIDEO_REFINER"] = "0"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import constriction, cv2, msgpack, numpy as np, soundfile as sf, torch, torch.nn.functional as F, zstandard as zstd
from PIL import Image
from skimage.metrics import structural_similarity as skimage_ssim
import benchmarks.eval_video_uvg_mcl as _uvm
from benchmarks.eval_neural_baselines_img_audio import IMG_METRICS, NativeFullResImageEval, _bd_matrix, _bin_search_img_ext, _nbytes
from benchmarks.eval_video_fullrigor_baselines import FullRigorVideoScorer, H as VH, MSPECS as VMS, QPS_5, SKEYS as VSK, W as VW, _cmd_line, _gauss_rans, read_yuv_bt709_rgb_u8
from benchmarks.eval_vvc_intra import _decode_vvc, _encode_vvc_only, rgb_to_yuv420_bt709_10bit
from benchmarks.standard_rd_benchmarks import bd_rate_pchip_checked, compute_audio_pair_metrics, to_stereo_48k
from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.engine import compress_file, decompress_file
from omnicodec.metrics import compute_psnr
from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
from omnicodec.neural.video_dcvc_uf import (
    DCVC_MAX_Z_SYM, DCVC_SCALE_MAX, DCVC_SCALE_MIN, DCVC_SCALE_TABLE, HT_CH_Y, HT_FRAME_DELAY,
    OmniVideoDCVCUF, pad_to_multiple_replicate, quantize_dcvc_scales_indices_gpu, rgb_to_ycbcr, ycbcr_to_rgb,
)
from omnicodec.neural.video_rans import (
    PGV5_GROUP_SIZE, PGV5_HDR_FMT, PGV5_HDR_SIZE, PGV5_MARGIN, PGV5_NUM_BINS, PGV5_RANS_TOTAL,
    VideoV5YDecoder, encode_zd_video_y_v4, encode_zd_video_y_v5, is_video_y_v5, pgv5_phase_lut, pgv5_quantize_encode,
)

XDEMO_SPECS = [
    ("jensen", "image", "x_demo_videos/_tech_candidates/images/jensen_congress.jpg", 24),
    ("wildlife", "image", "demo_stocks/viral_media/images/02_wildlife_kingfisher.jpg", 24),
    ("blackwell", "image", "x_demo_videos/_tech_candidates/images/blackwell_wafer.jpg", 24),
    ("street", "image", "demo_stocks/viral_media/images/06_street_neon_hong_kong.jpg", 24),
    ("code_ui", "image", "x_demo_videos/_tech_candidates/images/code_ui_highdpi.png", 42),
    ("pelican_img", "image", "x_demo_videos/_tech_candidates/images/pelican_bicycle.png", 32),
    ("g_starship", "image", "x_demo_videos/_tech_candidates/images/starship_chopsticks_16x9.jpg", 24),
    ("g_cybercab", "image", "x_demo_videos/_tech_candidates/images/tesla_optimus_cybercab_still.jpg", 24),
    ("g_city", "image", "demo_stocks/viral_media/images/07_city_neon_aerial.jpg", 24),
    ("g_pet", "image", "demo_stocks/viral_media/images/08_cat_siberian.jpg", 24),
    ("g_burano", "image", "demo_stocks/viral_media/images/g_burano.jpg", 24),
    ("g_macarons", "image", "demo_stocks/viral_media/images/g_macarons.jpg", 24),
    ("karpathy", "audio", "x_demo_videos/_tech_candidates/audio/karpathy_speech_8s.wav", 16),
    ("jensen_audio", "audio", "x_demo_videos/_tech_candidates/audio/jensen_keynote_8s.wav", 16),
    ("starship", "video", "x_demo_videos/_tech_candidates/video/starship_booster_catch.mp4", 24),
    ("sintel", "video", "demo_stocks/viral_media/video/01_sintel_dragon_4bar.mp4", 32),
    ("skydive", "video", "x_demo_videos/_tech_candidates/video/openai_skydive.mp4", 36),
    ("fireworks", "video", "demo_stocks/viral_media/video/h_fireworks_zhongshan.mp4", 24),
    ("cybercab", "video", "x_demo_videos/_tech_candidates/video/tesla_cybercab.mp4", 24),
    ("mtn", "video", "demo_stocks/viral_media/video/h_alpine_peaks_6s.mp4", 24),
    ("optimus", "video", "x_demo_videos/_tech_candidates/video/tesla_optimus.mp4", 28),
    ("pelican_vid", "video", "x_demo_videos/_tech_candidates/video/pelican_bicycle_video.mp4", 28),
    ("g_tokyo", "video", "demo_stocks/viral_media/video/g_tokyo_night.mp4", 20),
    ("g_drone", "video", "demo_stocks/viral_media/video/g_drone_beach.mp4", 20),
    ("g_surf", "video", "demo_stocks/viral_media/video/g_surfer.mp4", 20),
    ("g_coral", "video", "demo_stocks/viral_media/video/g_coral.mp4", 20),
]


def _sha8(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()[:8]


def ensure_weights(md: Path) -> dict[str, str]:
    from huggingface_hub import snapshot_download

    md.mkdir(parents=True, exist_ok=True)
    req = [
        "omni_image_v5_pulse/model.pt", "omni_image_v5_pulse/entropy_control_int.pt",
        "omni_audio_v7_prior.pt", "omni_audio_v7_flow.pt",
        "omni_video_dcvc_uf.pt", "base_weights/cvpr2026_video_htl.pth.tar",
    ]
    if any(not (md / r).exists() for r in req):
        snapshot_download(
            "evan1liu/omnicodec-weights", repo_type="model", local_dir=str(md),
            allow_patterns=["omni_image_v5_pulse/*", "omni_audio_v7_prior.pt", "omni_audio_v7_flow.pt", "omni_video_dcvc_uf.pt", "base_weights/cvpr2026_video_htl.pth.tar"],
        )
    shas = {Path(r).stem if "/" not in r else r.split("/")[0]: _sha8(md / r) for r in req if not r.endswith("entropy_control_int.pt")}
    print(f">>> Weights SHA8: {shas}", flush=True)
    return shas


def _vid_psnr(op: Path, dp: Path, ns: int = 16) -> tuple[float, float]:
    co, cd = cv2.VideoCapture(str(op)), cv2.VideoCapture(str(dp))
    n = min(int(co.get(cv2.CAP_PROP_FRAME_COUNT) or 0), int(cd.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    ps: list[float] = []
    for i in sorted({int(x) for x in np.linspace(0, max(0, n - 1), min(max(1, n), ns))}):
        co.set(cv2.CAP_PROP_POS_FRAMES, i); cd.set(cv2.CAP_PROP_POS_FRAMES, i)
        o1, f1 = co.read(); o2, f2 = cd.read()
        if not (o1 and o2 and f1 is not None and f2 is not None):
            continue
        if f1.shape != f2.shape:
            f1 = cv2.resize(f1, (f2.shape[1], f2.shape[0]), interpolation=cv2.INTER_AREA)
        m = float(np.mean((f1.astype(np.float64) - f2.astype(np.float64)) ** 2))
        ps.append(99.0 if m < 1e-6 else float(10.0 * math.log10((255.0 ** 2) / m)))
    co.release(); cd.release()
    return (round(float(np.mean(ps)), 3), round(float(np.min(ps)), 3)) if ps else (0.0, 0.0)


def run_job1_xdemo(out_dir: Path, lpre: str = "/Users/evanliu/image_compression") -> Path:
    print("\n=== JOB 1: X-DEMO 26 ASSETS (SHIPPED V1.0 WEIGHTS, OVY5, refiner=None) ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rp = out_dir / "results.json"
    res: dict[str, Any] = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    for key, mt, rel, q in XDEMO_SPECS:
        ip = REPO_ROOT / rel
        ext = {"image": ".png", "audio": ".wav", "video": ".mp4"}[mt]
        op, dp = out_dir / f"{key}.omni", out_dir / f"{key}_omni{ext}"
        if key in res and op.exists() and dp.exists() and res[key].get("quality") == q:
            continue
        t0 = time.perf_counter()
        cr = compress_file(ip, op, quality=q)
        dr = decompress_file(op, dp)
        ws = round(time.perf_counter() - t0, 2)
        c = OmniContainer.load(op)
        e: dict[str, Any] = {
            "orig": f"{lpre}/{rel}", "orig_rel": rel, "orig_bytes": int(cr.original_bytes),
            "omni": f"{lpre}/x_demo_videos/_cache_v2/{op.name}", "omni_bytes": int(cr.omni_bytes),
            "ratio": round(cr.original_bytes / max(1, cr.omni_bytes), 2),
            "decoded": f"{lpre}/x_demo_videos/_cache_v2/{dp.name}", "media_type": mt, "route": cr.route.name,
            "engine": str(cr.extra.get("engine") or cr.extra.get("codec") or c.header.model_id),
            "model_id": str(c.header.model_id), "model_sha8": str(cr.extra.get("model_sha8") or ""),
            "quality": q, "encode_s": cr.encode_seconds, "decode_s": dr.decode_seconds, "wall_s": ws, "device": gpu, "v5_chunks": 0,
        }
        if mt == "image":
            uo = np.asarray(Image.open(ip).convert("RGB"), np.uint8)
            ud = np.asarray(Image.open(dp).convert("RGB"), np.uint8)
            ms = min(uo.shape[:2])
            e.update({
                "width": uo.shape[1], "height": uo.shape[0], "pulse_qp": int(cr.extra.get("pulse_qp", -1)),
                "bpp": round(cr.omni_bytes * 8.0 / float(uo.shape[0] * uo.shape[1]), 4),
                "psnr_db": round(float(compute_psnr(uo, ud)), 3),
                "ssim": round(float(skimage_ssim(uo, ud, win_size=min(7, ms if ms % 2 else ms - 1), channel_axis=2, data_range=255)), 4),
            })
            print(f"  [IMG {key:11s}] q={q:2d}(qp={e['pulse_qp']}) {cr.original_bytes/1024:6.1f}KB->{cr.omni_bytes/1024:5.1f}KB ({e['ratio']:5.2f}x) PSNR={e['psnr_db']:.2f} sha={e['model_sha8']} [{ws}s]", flush=True)
        elif mt == "audio":
            am = compute_audio_pair_metrics(
                to_stereo_48k(*sf.read(str(ip), dtype="float32"), max_sec=60.0),
                to_stereo_48k(*sf.read(str(dp), dtype="float32"), max_sec=60.0),
                int(cr.omni_bytes),
            )
            e.update({"kbps": round(float(am["kbps"]), 3), "si_sdr_lr_db": round(float(am["si_sdr_lr_db"]), 3), "mr_stft_log_l1": round(float(am["mr_stft_log_l1"]), 4), "psnr_db": round(float(am["si_sdr_lr_db"]), 3)})
            print(f"  [AUD {key:11s}] q={q:2d} {cr.original_bytes/1024:6.1f}KB->{cr.omni_bytes/1024:4.1f}KB ({e['ratio']:5.1f}x) {e['kbps']:.2f}kbps SDR={e['si_sdr_lr_db']:.2f} sha={e['model_sha8']} [{ws}s]", flush=True)
        else:
            pl = msgpack.unpackb(c.get_chunk(ChunkType.VIDEO_BASE_STREAM), raw=False)
            v5c = tc = trb = 0
            for g in pl.get("gops", []):
                for bl in g.get("chunks", []):
                    tc += 1
                    _, _, _, zl, yl = struct.unpack(">HHBII", bl[:13])
                    yb = bl[13 + zl : 13 + zl + yl]
                    if is_video_y_v5(yb):
                        v5c += 1
                        h_ = struct.unpack_from(PGV5_HDR_FMT, yb, 0)
                        trb += PGV5_HDR_SIZE + h_[6] + h_[8]
            assert tc > 0 and v5c == tc, f"{key}: OVY5 {v5c}/{tc}"
            pm, pmn = _vid_psnr(ip, dp)
            e.update({"width": int(c.header.width), "height": int(c.header.height), "fps": round(float(c.header.fps), 3), "num_frames": int(cr.extra.get("num_frames", 0)), "dcvc_qp": int(cr.extra.get("dcvc_qp", -1)), "v5_chunks": v5c, "total_chunks": tc, "v5_trailer_bytes": trb, "psnr_db": pm, "psnr_min_db": pmn})
            print(f"  [VID {key:11s}] q={q:2d}(qp={e['dcvc_qp']}) {cr.original_bytes/1e6:5.2f}MB->{cr.omni_bytes/1024:6.1f}KB ({e['ratio']:5.1f}x) OVY5={v5c}/{tc} PSNR={pm:.2f} sha={e['model_sha8']} [{ws}s]", flush=True)
        res[key] = e
        rp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rp


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab H100/G4 Cloud Batch Pack (Jobs 1-4)")
    ap.add_argument("--jobs", default="job1,job2,job3,job4")
    ap.add_argument("--work-dir", type=Path, default=Path("/workspace/p0_pack_work"))
    ap.add_argument("--xdemo-out", type=Path, default=REPO_ROOT / "x_demo_videos/_cache_v2")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks/results_standard_2026")
    ap.add_argument("--helper-dir", type=Path, default=Path("/workspace/p0_helpers"))
    ap.add_argument("--vvenc", default="vvencapp")
    ap.add_argument("--vvdec", default="vvdecapp")
    a = ap.parse_args()
    if a.helper_dir.exists() and str(a.helper_dir) not in sys.path:
        sys.path.insert(0, str(a.helper_dir))
    jobs = [j.strip().lower() for j in a.jobs.split(",") if j.strip()]
    a.work_dir.mkdir(parents=True, exist_ok=True)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    mdir = REPO_ROOT / "models"
    ensure_weights(mdir)
    t_all = time.perf_counter()
    if "job1" in jobs:
        run_job1_xdemo(a.xdemo_out)
    if "job2" in jobs:
        from job2_tecnick20 import run_job2_tecnick20
        run_job2_tecnick20(a.out_dir / "image_unseen_tecnick20.json", a.work_dir, mdir, a.vvenc, a.vvdec)
    if "job3" in jobs:
        from job3_compressai_pgv5 import run_job3_compressai_pgv5
        run_job3_compressai_pgv5(a.out_dir / "phaseguard_compressai_zeroshot.json", a.work_dir)
    if "job4" in jobs:
        from job4_uvg_ovy5 import run_job4_uvg_ovy5
        run_job4_uvg_ovy5(a.out_dir / "video_ovy5_uvg_exact.json", a.work_dir, mdir, a.out_dir / "video_fullrigor_vvc_medium_neural.json")
    print(f"\n>>> ALL JOBS ({jobs}) COMPLETE in {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
