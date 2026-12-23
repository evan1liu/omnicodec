#!/usr/bin/env python3
"""Generate crisp OmniPlayer desktop icon (1024x1024 PNG + macOS .icns + Windows .ico)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        p = Path(path)
        if p.exists():
            try:
                font = ImageFont.truetype(str(p), size=size)
                # Prefer Semibold/Bold variable font weight if SFNS supports it
                try:
                    font.set_variation_by_name("Semibold")
                except Exception:
                    pass
                return font
            except Exception:
                continue
    return ImageFont.load_default()


def render_icon(out_png: Path, size: int = 1024) -> None:
    scale = 2
    W = size * scale
    img = Image.new("RGBA", (W, W), (0, 0, 0, 0))

    # macOS icon inset (~100px on 1024 canvas -> ~824px squircle)
    pad = int(W * 0.098)
    radius = int(W * 0.185)
    box = [pad, pad, W - pad, W - pad]

    # Subtle drop shadow
    shadow = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle(
        [pad, pad + int(W * 0.016), W - pad, W - pad + int(W * 0.016)],
        radius=radius,
        fill=(0, 0, 0, 128),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=int(W * 0.022)))
    img.alpha_composite(shadow)

    # Dark base squircle (#09090B)
    card = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    ImageDraw.Draw(card).rounded_rectangle(box, radius=radius, fill=(9, 9, 11, 255))

    # Soft ambient blue radial glow centered on the signature dot
    glow = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    cx, cy = W // 2, int(W * 0.365)
    gr = int(W * 0.23)
    ImageDraw.Draw(glow).ellipse([cx - gr, cy - gr, cx + gr, cy + gr], fill=(37, 99, 235, 110))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=int(W * 0.09)))

    mask = Image.new("L", (W, W), 0)
    ImageDraw.Draw(mask).rounded_rectangle(box, radius=radius, fill=255)
    glow.putalpha(Image.composite(glow.split()[3], Image.new("L", (W, W), 0), mask))
    card.alpha_composite(glow)

    # Crisp subtle border (#3F3F46) composited cleanly
    border_layer = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    ImageDraw.Draw(border_layer).rounded_rectangle(
        box, radius=radius, outline=(72, 76, 92, 185), width=int(W * 0.007)
    )
    card.alpha_composite(border_layer)

    # Signature minimal #2563EB dot (pure crisp vector circle + subtle outer halo)
    dot_r = int(W * 0.098)
    dot_layer = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dot_layer)
    dd.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(37, 99, 235, 255))
    card.alpha_composite(dot_layer)

    # Crisp `.omni` monogram centered in lower half
    text_layer = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    td = ImageDraw.Draw(text_layer)
    font = _load_font(int(W * 0.195))
    text = ".omni"
    tb = td.textbbox((0, 0), text, font=font)
    tw = tb[2] - tb[0]
    tx = (W - tw) // 2 - tb[0]
    ty = int(W * 0.565) - tb[1]
    dot_adv = td.textlength(".", font=font)
    td.text((tx, ty), ".", font=font, fill=(59, 130, 246, 255))
    td.text((tx + dot_adv, ty), "omni", font=font, fill=(244, 244, 245, 255))
    card.alpha_composite(text_layer)

    img.alpha_composite(card)
    final = img.resize((size, size), Image.Resampling.LANCZOS)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_png, "PNG")
    print(f"Wrote {out_png} ({size}x{size})")


def main() -> None:
    app_dir = Path(__file__).resolve().parents[1]
    icons_dir = app_dir / "src-tauri" / "icons"
    master = icons_dir / "icon-source.png"
    render_icon(master, 1024)
    subprocess.run(
        ["npx", "tauri", "icon", str(master), "-o", str(icons_dir)],
        cwd=str(app_dir),
        check=True,
    )
    master.unlink(missing_ok=True)
    for mobile_dir in ("android", "ios"):
        p = icons_dir / mobile_dir
        if p.exists():
            shutil.rmtree(p)
    print(f"Generated desktop icons in {icons_dir}")


if __name__ == "__main__":
    main()
