#!/usr/bin/env python3
"""Generate OmniPlayer desktop icons (1024px PNG + macOS .icns + Windows .ico)."""
import shutil, subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

def render_icon(out_png: Path, size: int = 1024) -> None:
    W = size * 2; pad, rad = int(W * 0.098), int(W * 0.185); box = [pad, pad, W - pad, W - pad]
    img = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    sh = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([pad, pad + int(W * 0.016), W - pad, W - pad + int(W * 0.016)], radius=rad, fill=(0, 0, 0, 128))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(radius=int(W * 0.022))))
    card = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    ImageDraw.Draw(card).rounded_rectangle(box, radius=rad, fill=(9, 9, 11, 255))
    cx, cy, gr = W // 2, int(W * 0.365), int(W * 0.23)
    glow = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([cx - gr, cy - gr, cx + gr, cy + gr], fill=(37, 99, 235, 110))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=int(W * 0.09)))
    mask = Image.new("L", (W, W), 0); ImageDraw.Draw(mask).rounded_rectangle(box, radius=rad, fill=255)
    glow.putalpha(Image.composite(glow.split()[3], Image.new("L", (W, W), 0), mask))
    card.alpha_composite(glow)
    for layer_fn in [
        lambda d: d.rounded_rectangle(box, radius=rad, outline=(72, 76, 92, 185), width=int(W * 0.007)),
        lambda d: d.ellipse([cx - int(W * 0.098), cy - int(W * 0.098), cx + int(W * 0.098), cy + int(W * 0.098)], fill=(37, 99, 235, 255)),
    ]:
        ly = Image.new("RGBA", (W, W), (0, 0, 0, 0)); layer_fn(ImageDraw.Draw(ly)); card.alpha_composite(ly)
    font = next((ImageFont.truetype(p, int(W * 0.195)) for p in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/SFNS.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if Path(p).exists()), ImageFont.load_default())
    tl = Image.new("RGBA", (W, W), (0, 0, 0, 0)); td = ImageDraw.Draw(tl)
    tb = td.textbbox((0, 0), ".omni", font=font); tx, ty = (W - (tb[2] - tb[0])) // 2 - tb[0], int(W * 0.565) - tb[1]
    td.text((tx, ty), ".", font=font, fill=(59, 130, 246, 255))
    td.text((tx + td.textlength(".", font=font), ty), "omni", font=font, fill=(244, 244, 245, 255))
    card.alpha_composite(tl); img.alpha_composite(card)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.resize((size, size), Image.Resampling.LANCZOS).save(out_png, "PNG")

if __name__ == "__main__":
    app_dir = Path(__file__).resolve().parents[1]; icons = app_dir / "src-tauri" / "icons"; master = icons / "icon-source.png"
    render_icon(master); subprocess.run(["npx", "tauri", "icon", str(master), "-o", str(icons)], cwd=str(app_dir), check=True)
    master.unlink(missing_ok=True)
    for d in ("android", "ios"): shutil.rmtree(icons / d, ignore_errors=True)
