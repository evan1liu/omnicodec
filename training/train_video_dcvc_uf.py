"""Shared open-world video helper (`ensure_pretrained_dcvc_uf`)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

OUT_CKPT = Path("models/omni_video_dcvc_uf.pt")
HF_DCVC_UF_HTL_URL = (
    "https://huggingface.co/LittleYang0531/DCVC-family/resolve/main/"
    "DCVC-UF/checkpoints/cvpr2026_video_htl.pth.tar"
)
HF_WEIGHTS_REPO = "evan1liu/omnicodec-weights"


def ensure_pretrained_dcvc_uf(model_structure: str = "htl") -> Path:
    """Locate or download official Microsoft Research Asia CVPR 2026 DCVC-UF HT-L (120.54M, MIT license) weights."""
    if model_structure != "htl":
        raise ValueError(f"OmniVideo-V4 supports strictly 'htl' (120.54M flagship); got {model_structure!r}")
    fn = "cvpr2026_video_htl.pth.tar"
    min_sz = 400_000_000
    candidates = [
        Path(f"models/base_weights/{fn}"),
        Path(f"models/{fn}"),
        Path(f"/tmp/dcvc_eval/DCVC-UF/checkpoints/{fn}"),
        Path(f"/workspace/dcvc_probe/{fn}"),
        Path.home() / ".cache" / "omnicodec" / fn,
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > min_sz:
            return p
    try:
        from huggingface_hub import hf_hub_download

        print(f">>> Downloading official Microsoft Research Asia DCVC-UF HT-L (120.54M, 482 MB) from {HF_WEIGHTS_REPO}...", flush=True)
        src = hf_hub_download(HF_WEIGHTS_REPO, f"base_weights/{fn}")
        return Path(src)
    except Exception:
        dst = Path.home() / ".cache" / "omnicodec" / fn
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f">>> Downloading official Microsoft Research Asia DCVC-UF HT-L (120.54M, MIT license) from DCVC-family mirror -> {dst}...", flush=True)
        tmp = dst.with_suffix(".tmp")
        urllib.request.urlretrieve(HF_DCVC_UF_HTL_URL, tmp)
        tmp.replace(dst)
        print(f">>> Downloaded {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dst
