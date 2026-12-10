"""Render the 3Blue1Brown / Welch Labs style educational explainer video for OmniCodec (.omni).

Produces:
  x_demo_videos/04_how_omnicodec_works_3b1b.mp4  (1920x1080, 30fps, H.264 + 48kHz AAC)

Usage (via /tmp/explainer_venv/bin/python):
  python benchmarks/render_3b1b_explainer.py --all
  python benchmarks/render_3b1b_explainer.py --chapters 4 --assemble
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
from manim import (
    BOLD,
    DEGREES,
    DOWN,
    DR,
    DL,
    LEFT,
    LIGHT,
    MEDIUM,
    ORIGIN,
    PI,
    RIGHT,
    UL,
    UP,
    UR,
    ArcBetweenPoints,
    Arrow,
    Axes,
    Brace,
    Circle,
    Create,
    CurvedArrow,
    DashedLine,
    Dot,
    DoubleArrow,
    FadeIn,
    FadeOut,
    FunctionGraph,
    Group,
    GrowArrow,
    GrowFromCenter,
    ImageMobject,
    Indicate,
    LaggedStart,
    Line,
    MathTex,
    NumberLine,
    NumberPlane,
    Polygon,
    Rectangle,
    RegularPolygon,
    ReplacementTransform,
    RoundedRectangle,
    Scene,
    Square,
    SurroundingRectangle,
    Text,
    Transform,
    TransformMatchingTex,
    VGroup,
    ValueTracker,
    Write,
    always_redraw,
    rate_functions,
    smooth,
)

# ---------------------------------------------------------------------------
# Authentic 3Blue1Brown / Welch Labs Palette & Typography
# ---------------------------------------------------------------------------
BG = "#0B0E14"
SURFACE = "#131926"
SURFACE_HI = "#1B2436"
BORDER = "#2B3A55"

CYAN = "#58C4DD"      # 3b1b Blue
YELLOW = "#F4D35E"    # 3b1b Yellow
GREEN = "#83C167"     # 3b1b Green
RED = "#FC6255"       # 3b1b Coral Red
VIOLET = "#C792EA"    # 3b1b Soft Violet
WHITE_TXT = "#F2F4F8" # Crisp chalk white
MUTED = "#8B95A8"     # Subtle slate

FONT_SANS = "Avenir Next"
FONT_MONO = "Menlo"

WORK_DIR = Path("/tmp/omnicodec_3b1b")
ASSET_DIR = WORK_DIR / "assets"
AUDIO_JSON = WORK_DIR / "chapters_audio.json"
REPO = Path("/Users/evanliu/image_compression")
OUT_VIDEO = REPO / "x_demo_videos/04_how_omnicodec_works_3b1b.mp4"


def _load_chapter_meta(ch_num: int) -> dict:
    data = json.loads(AUDIO_JSON.read_text())
    return data[str(ch_num)]


def _txt(
    s: str,
    size: int = 24,
    color: str = WHITE_TXT,
    weight: str = MEDIUM,
    mono: bool = False,
) -> Text:
    return Text(
        s,
        font=FONT_MONO if mono else FONT_SANS,
        font_size=size,
        color=color,
        weight=weight,
    )


def _pill(
    label: str,
    color: str = CYAN,
    fill: str = SURFACE,
    font_size: int = 20,
    mono: bool = False,
    pad_x: float = 0.42,
    pad_y: float = 0.22,
) -> VGroup:
    t = _txt(label, size=font_size, color=color, weight=BOLD, mono=mono)
    bg = RoundedRectangle(
        width=t.width + pad_x,
        height=t.height + pad_y,
        corner_radius=0.14,
        fill_color=fill,
        fill_opacity=0.95,
        stroke_color=color,
        stroke_width=1.8,
    )
    t.move_to(bg)
    return VGroup(bg, t)


def _framed_img(
    path: Path,
    width: float,
    border_color: str = BORDER,
    stroke_width: float = 2.4,
) -> Group:
    im = ImageMobject(str(path)).scale_to_fit_width(width)
    frame = SurroundingRectangle(
        im,
        color=border_color,
        buff=0.03,
        corner_radius=0.08,
        stroke_width=stroke_width,
    )
    return Group(im, frame)


class BaseExplainerScene(Scene):
    CH_NUM: int = 1
    CH_TAG: str = "01 · CHAPTER"
    CH_TITLE: str = ""
    CH_SUBTITLE: str = ""

    def setup_blackboard(self) -> dict:
        self.camera.background_color = BG
        self._meta = _load_chapter_meta(self.CH_NUM)
        self._t = 0.0

        # Faint 3Blue1Brown coordinate grid
        grid = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={
                "stroke_color": "#182133",
                "stroke_width": 0.9,
                "stroke_opacity": 0.48,
            },
            axis_config={
                "stroke_color": "#1E2A40",
                "stroke_width": 1.1,
                "stroke_opacity": 0.55,
            },
        )
        grid.set_z_index(-20)
        self.add(grid)
        self._grid = grid
        return self._meta

    def sent_t(self, idx: int, frac: float = 0.0) -> float:
        """Absolute scene timestamp for sentence `idx` (0=start, 1=end)."""
        sents = self._meta["sentences"]
        idx = max(0, min(len(sents) - 1, idx))
        s = sents[idx]
        return float(self._meta["intro_dur"]) + s["start"] + frac * s["dur"]

    def play_timed(self, *anims, run_time: float = 0.8, rate_func=smooth) -> None:
        rt = max(0.12, float(run_time))
        self.play(*anims, run_time=rt, rate_func=rate_func)
        self._t += rt

    def wait_timed(self, dur: float) -> None:
        if dur > 0.035:
            self.wait(dur)
            self._t += dur

    def wait_until(self, target_t: float) -> None:
        rem = target_t - self._t
        if rem > 0.035:
            self.wait(rem)
            self._t += rem

    def play_intro_and_header(self, is_opening: bool = False) -> VGroup:
        intro_dur = float(self._meta["intro_dur"])
        if is_opening:
            # Grand opening title card
            title_l = _txt("How ", size=48, color=WHITE_TXT, weight=BOLD)
            title_m = _txt("OmniCodec", size=48, color=CYAN, weight=BOLD)
            title_r = _txt(" Works", size=48, color=WHITE_TXT, weight=BOLD)
            title = VGroup(title_l, title_m, title_r).arrange(RIGHT, buff=0.16)
            badge = _pill(".omni", color=YELLOW, fill=SURFACE_HI, font_size=24, mono=True)
            top_row = VGroup(title, badge).arrange(RIGHT, buff=0.25).move_to(UP * 0.55)
            bar = Line(LEFT * 3.8, RIGHT * 3.8, color=CYAN, stroke_width=2.4).next_to(top_row, DOWN, buff=0.32)
            sub = _txt(
                "Neural Compression — From High-School Math to Bit-Exact Bits",
                size=22,
                color=MUTED,
                weight=MEDIUM,
            ).next_to(bar, DOWN, buff=0.30)

            self.play_timed(
                FadeIn(top_row, shift=UP * 0.25),
                Create(bar),
                FadeIn(sub, shift=UP * 0.15),
                run_time=0.75,
                rate_func=rate_functions.ease_out_cubic,
            )
            self.wait_until(intro_dur - 0.45)
            header = self._make_header()
            self.play_timed(
                FadeOut(top_row, shift=UP * 0.2),
                FadeOut(bar),
                FadeOut(sub),
                FadeIn(header, shift=DOWN * 0.1),
                run_time=0.45,
            )
            return header
        else:
            tag = _txt(f"CHAPTER 0{self.CH_NUM}", size=20, color=CYAN, weight=BOLD)
            t_main = _txt(self.CH_TITLE, size=42, color=WHITE_TXT, weight=BOLD)
            bar = Line(LEFT * 3.0, RIGHT * 3.0, color=CYAN, stroke_width=2.2)
            sub = _txt(self.CH_SUBTITLE, size=21, color=MUTED, weight=MEDIUM)
            card = VGroup(tag, t_main, bar, sub).arrange(DOWN, buff=0.24).move_to(ORIGIN)
            self.play_timed(
                FadeIn(card, shift=UP * 0.2),
                run_time=0.48,
                rate_func=rate_functions.ease_out_cubic,
            )
            self.wait_until(intro_dur - 0.40)
            header = self._make_header()
            self.play_timed(FadeOut(card, shift=UP * 0.18), FadeIn(header), run_time=0.40)
            return header

    def _make_header(self) -> VGroup:
        tag = _txt(self.CH_TAG, size=17, color=CYAN, weight=BOLD)
        tag.to_corner(UL, buff=0.36)
        divider = Line(
            np.array([-6.6, 3.22, 0]),
            np.array([6.6, 3.22, 0]),
            color=BORDER,
            stroke_width=1.0,
            stroke_opacity=0.45,
        )
        return VGroup(tag, divider)

    def finish_chapter(self, fade_mobjects=None) -> None:
        scene_dur = float(self._meta["scene_dur"])
        if fade_mobjects:
            self.wait_until(scene_dur - 0.50)
            self.play_timed(FadeOut(fade_mobjects), run_time=0.45)
        self.wait_until(scene_dur)


# ===========================================================================
# CHAPTER 1 — The Mystery of Compression (~28s)
# ===========================================================================
class Chapter1Mystery(BaseExplainerScene):
    CH_NUM = 1
    CH_TAG = "01 · THE MYSTERY OF COMPRESSION"
    CH_TITLE = "The Mystery of Compression"
    CH_SUBTITLE = "Information, Probability & Surprise"

    def construct(self):
        self.setup_blackboard()
        header = self.play_intro_and_header(is_opening=True)

        # --- S0: Crisp photo = millions of (R, G, B) numbers (3.0 MB) ---
        photo_l = _framed_img(ASSET_DIR / "photo_clean.png", width=4.05, border_color=BORDER)
        photo_l.move_to(np.array([-4.35, 0.15, 0]))

        lbl_nums = _txt("2000 × 1333 × 3 = 8,000,000 numbers", size=16, color=MUTED)
        lbl_mb = _pill("3.0 MB  Raw Pixels", color=RED, fill=SURFACE, font_size=18)
        left_meta = VGroup(lbl_nums, lbl_mb).arrange(DOWN, buff=0.16).next_to(photo_l, DOWN, buff=0.28)

        # Real 3x3 vibrant ridge pixel patch zoomed from mountain photo
        rgb_patch = json.loads((ASSET_DIR / "pixel_patch_6x6.json").read_text())
        loupe = Square(side_length=0.30, color=YELLOW, stroke_width=2.2)
        loupe.move_to(photo_l.get_center() + np.array([0.45, -0.05, 0]))

        cells = VGroup()
        for r in range(3):
            for c in range(3):
                R, G, B = rgb_patch[r * 2][c * 2]
                hex_c = f"#{R:02x}{G:02x}{B:02x}"
                sq = Square(
                    side_length=0.40,
                    fill_color=hex_c,
                    fill_opacity=1.0,
                    stroke_color=WHITE_TXT,
                    stroke_width=1.0,
                )
                sq.move_to(np.array([(c - 1) * 0.42, (1 - r) * 0.42, 0]))
                cells.add(sq)
        cells.move_to(np.array([0.0, 1.48, 0]))
        cR, cG, cB = rgb_patch[2][2]
        rgb_tag = _txt(f"(R,G,B)=({cR},{cG},{cB})", size=15, color=YELLOW, mono=True)
        rgb_tag.next_to(cells, DOWN, buff=0.14)
        zoom_lines = VGroup(
            DashedLine(loupe.get_corner(UR), cells.get_corner(UL), color=YELLOW, stroke_width=1.3, dash_length=0.08),
            DashedLine(loupe.get_corner(DR), cells.get_corner(DL), color=YELLOW, stroke_width=1.3, dash_length=0.08),
        )

        self.play_timed(
            FadeIn(photo_l, shift=RIGHT * 0.2),
            FadeIn(left_meta, shift=UP * 0.15),
            run_time=1.0,
            rate_func=rate_functions.ease_out_cubic,
        )
        self.play_timed(
            Create(loupe),
            Create(zoom_lines),
            LaggedStart(*(FadeIn(c, scale=0.7) for c in cells), lag_ratio=0.05),
            FadeIn(rgb_tag),
            run_time=1.35,
        )

        # --- S1: OmniCodec shrinks 50x smaller, visually identical ---
        self.wait_until(self.sent_t(1, 0.0))
        omni_badge = _pill(".omni · 52 KB", color=CYAN, fill=SURFACE_HI, font_size=19, mono=True, pad_x=0.34, pad_y=0.18)
        omni_ratio = _txt("58× smaller", size=21, color=GREEN, weight=BOLD)
        center_pipe = VGroup(omni_badge, omni_ratio).arrange(DOWN, buff=0.14).move_to(np.array([0.0, -0.78, 0]))
        arr_l = Arrow(photo_l.get_right() + DOWN * 0.78, center_pipe.get_left() + LEFT * 0.04, color=CYAN, buff=0.12, stroke_width=2.8, max_tip_length_to_length_ratio=0.18)
        photo_r = _framed_img(ASSET_DIR / "photo_clean.png", width=4.05, border_color=GREEN, stroke_width=2.8)
        photo_r.move_to(np.array([4.35, 0.15, 0]))
        arr_r = Arrow(center_pipe.get_right() + RIGHT * 0.04, photo_r.get_left() + DOWN * 0.78, color=GREEN, buff=0.12, stroke_width=2.8, max_tip_length_to_length_ratio=0.18)
        right_meta = VGroup(
            _txt("Decoded Output", size=16, color=MUTED),
            _pill("✓ Identical to Human Eyes", color=GREEN, fill=SURFACE, font_size=18),
        ).arrange(DOWN, buff=0.16).next_to(photo_r, DOWN, buff=0.28)

        self.play_timed(
            GrowArrow(arr_l),
            FadeIn(center_pipe, scale=0.85),
            GrowArrow(arr_r),
            FadeIn(photo_r, shift=LEFT * 0.2),
            FadeIn(right_meta, shift=UP * 0.15),
            run_time=1.4,
            rate_func=rate_functions.ease_out_cubic,
        )

        # --- S2 & S3: Fair Coin (50/50 = 1 bit) ---
        self.wait_until(self.sent_t(2, 0.0))
        stage1 = Group(photo_l, left_meta, loupe, zoom_lines, cells, rgb_tag, center_pipe, arr_l, arr_r, photo_r, right_meta)
        t_surprise = VGroup(
            _txt("Information  =  ", size=34, color=WHITE_TXT, weight=BOLD),
            _txt("Surprise", size=34, color=YELLOW, weight=BOLD),
        ).arrange(RIGHT, buff=0.10).move_to(np.array([0.0, 2.52, 0]))

        self.play_timed(FadeOut(stage1), FadeIn(t_surprise, shift=UP * 0.15), run_time=0.8)

        # Coin on left + live probability bar chart on right
        p_tracker = ValueTracker(0.50)

        coin_outer = Circle(radius=1.12, color=YELLOW, fill_color="#242014", fill_opacity=0.95, stroke_width=4.0)
        coin_inner = Circle(radius=0.94, color=YELLOW, stroke_width=1.4, stroke_opacity=0.5)
        coin_grp = VGroup(coin_outer, coin_inner).move_to(np.array([-3.6, 0.15, 0]))
        coin_txt = always_redraw(
            lambda: _txt(
                "H / T" if p_tracker.get_value() < 0.72 else "HEADS",
                size=32 if p_tracker.get_value() < 0.72 else 28,
                color=YELLOW if p_tracker.get_value() < 0.72 else GREEN,
                weight=BOLD,
            ).move_to(coin_outer.get_center())
        )
        coin_lbl = always_redraw(
            lambda: _txt(
                "Fair Coin (50% / 50%)" if p_tracker.get_value() < 0.65 else f"Weighted Coin ({int(round(p_tracker.get_value()*100))}% Heads)",
                size=20,
                color=MUTED if p_tracker.get_value() < 0.65 else GREEN,
                weight=MEDIUM,
            ).next_to(coin_grp, DOWN, buff=0.35)
        )

        # Clean bar chart baseline at y = -1.15, centered at x = +2.2
        base_y = -1.15
        max_h = 2.65
        baseline = Line(np.array([0.2, base_y, 0]), np.array([4.6, base_y, 0]), color=MUTED, stroke_width=2.0)

        def make_bars():
            p = p_tracker.get_value()
            q = 1.0 - p
            h_col = CYAN if p < 0.75 else GREEN
            bh = Rectangle(
                width=1.25, height=max(0.05, p * max_h),
                fill_color=h_col, fill_opacity=0.88, stroke_color=h_col, stroke_width=2.0,
            ).move_to(np.array([1.45, base_y + max(0.05, p * max_h) / 2.0, 0]))
            bt = Rectangle(
                width=1.25, height=max(0.05, q * max_h),
                fill_color=VIOLET if p < 0.75 else RED, fill_opacity=0.82,
                stroke_color=VIOLET if p < 0.75 else RED, stroke_width=2.0,
            ).move_to(np.array([3.35, base_y + max(0.05, q * max_h) / 2.0, 0]))

            th = _txt(f"{p*100:.0f}%", size=22, color=h_col, weight=BOLD).next_to(bh, UP, buff=0.14)
            tt = _txt(f"{q*100:.0f}%", size=22, color=VIOLET if p < 0.75 else RED, weight=BOLD).next_to(bt, UP, buff=0.14)
            lh = _txt("Heads", size=18, color=WHITE_TXT).next_to(bh, DOWN, buff=0.20)
            lt = _txt("Tails", size=18, color=WHITE_TXT).next_to(bt, DOWN, buff=0.20)
            return VGroup(bh, bt, th, tt, lh, lt)

        bars = always_redraw(make_bars)

        eq_fair = MathTex(
            r"\text{Cost}(\text{Heads}) =", r"-\log_2(0.50)", r"=", r"1.00\text{ bit}",
            font_size=36,
            color=WHITE_TXT,
        ).move_to(np.array([0.0, -2.35, 0]))
        eq_fair[1].set_color(CYAN)
        eq_fair[3].set_color(YELLOW)

        self.wait_until(self.sent_t(3, 0.0))
        self.play_timed(
            FadeIn(coin_grp, scale=0.8),
            FadeIn(coin_txt),
            FadeIn(coin_lbl),
            Create(baseline),
            FadeIn(bars),
            Write(eq_fair),
            run_time=1.45,
        )
        # Subtle playful coin flip squeeze
        self.play_timed(coin_grp.animate.stretch(0.12, 1), run_time=0.22)
        self.play_timed(coin_grp.animate.stretch(1 / 0.12, 1), run_time=0.22)

        # --- S4 & S5: Weighted 99% Heads -> 0.014 bits! ---
        self.wait_until(self.sent_t(4, 0.0))
        eq_bias = MathTex(
            r"\text{Cost}(\text{Heads}) =", r"-\log_2(0.99)", r"=", r"0.014\text{ bits!}",
            font_size=36,
            color=WHITE_TXT,
        ).move_to(np.array([0.0, -2.35, 0]))
        eq_bias[1].set_color(CYAN)
        eq_bias[3].set_color(GREEN)

        self.play_timed(
            p_tracker.animate.set_value(0.99),
            coin_outer.animate.set_stroke(GREEN),
            ReplacementTransform(eq_fair, eq_bias),
            run_time=2.2,
            rate_func=rate_functions.ease_in_out_cubic,
        )

        # --- S6: Punchline callout ---
        self.wait_until(self.sent_t(6, 0.0))
        punch_bg = RoundedRectangle(
            width=9.6, height=0.82, corner_radius=0.16,
            fill_color=SURFACE_HI, fill_opacity=0.96, stroke_color=YELLOW, stroke_width=2.4,
        ).move_to(np.array([0.0, -3.22, 0]))
        punch_txt = VGroup(
            _txt("Compression = ", size=24, color=WHITE_TXT, weight=BOLD),
            _txt("Prediction", size=24, color=CYAN, weight=BOLD),
            _txt(".   Only store the ", size=24, color=WHITE_TXT, weight=BOLD),
            _txt("surprise.", size=24, color=YELLOW, weight=BOLD),
        ).arrange(RIGHT, buff=0.06).move_to(punch_bg)
        punch = VGroup(punch_bg, punch_txt)
        self.play_timed(FadeIn(punch, shift=UP * 0.2), run_time=0.75)

        all_end = Group(header, t_surprise, coin_grp, coin_txt, coin_lbl, baseline, bars, eq_bias, punch)
        self.finish_chapter(all_end)


# ===========================================================================
# CHAPTER 2 — Why JPEG, MP3 & H.264 Hit a Wall (~26s)
# ===========================================================================
class Chapter2WhyClassicsFail(BaseExplainerScene):
    CH_NUM = 2
    CH_TAG = "02 · WHY CLASSIC CODECS HIT A WALL"
    CH_TITLE = "Why JPEG, MP3 & H.264 Hit a Wall"
    CH_SUBTITLE = "Fixed Hand-Crafted Math vs. Learned Vision"

    def construct(self):
        self.setup_blackboard()
        header = self.play_intro_and_header()

        # --- S0 & S1: Photo sliced into blind 8x8 blocks -> DCT cosine waves -> discard high freq ---
        photo = _framed_img(ASSET_DIR / "ch2_clean.png", width=5.1, border_color=BORDER)
        photo.move_to(np.array([-3.35, -0.05, 0]))
        p_lbl = _txt("Photo + Crisp Text", size=19, color=MUTED).next_to(photo, DOWN, buff=0.22)

        # Build crisp 8x5 visual grid lines over the photo
        pw, ph = photo[0].width, photo[0].height
        gx0, gy0 = photo[0].get_left()[0], photo[0].get_bottom()[1]
        grid_lines = VGroup()
        nx, ny = 8, 5
        for i in range(1, nx):
            x = gx0 + pw * i / nx
            grid_lines.add(Line([x, gy0, 0], [x, gy0 + ph, 0], color=YELLOW, stroke_width=1.2, stroke_opacity=0.65))
        for j in range(1, ny):
            y = gy0 + ph * j / ny
            grid_lines.add(Line([gx0, y, 0], [gx0 + pw, y, 0], color=YELLOW, stroke_width=1.2, stroke_opacity=0.65))

        # Highlight one single 8x8 tile
        tile_w, tile_h = pw / nx, ph / ny
        hi_tile = Rectangle(
            width=tile_w, height=tile_h,
            color=YELLOW, stroke_width=3.2, fill_color=YELLOW, fill_opacity=0.20,
        ).move_to(np.array([gx0 + tile_w * 2.5, gy0 + tile_h * 3.5, 0]))
        tile_tag = _txt("Blind 8×8 block", size=16, color=YELLOW, weight=BOLD).next_to(photo, UP, buff=0.18)

        self.play_timed(FadeIn(photo, shift=RIGHT * 0.15), FadeIn(p_lbl), run_time=0.9)
        self.wait_until(self.sent_t(1, 0.0))
        self.play_timed(
            LaggedStart(*(Create(l) for l in grid_lines), lag_ratio=0.04),
            FadeIn(hi_tile),
            FadeIn(tile_tag),
            run_time=1.3,
        )

        # DCT 4x4 cosine basis grid on right
        dct_box = _framed_img(ASSET_DIR / "dct_4x4_grid.png", width=3.55, border_color=CYAN)
        dct_box.move_to(np.array([3.35, 0.05, 0]))
        arr_dct = Arrow(photo.get_right() + RIGHT * 0.1, dct_box.get_left() + LEFT * 0.1, color=YELLOW, stroke_width=3.0)
        arr_lbl = _txt("Fixed DCT\nCosine Waves", size=17, color=YELLOW).next_to(arr_dct, UP, buff=0.15)
        dct_top = _txt("Smooth low waves (kept)", size=17, color=CYAN, weight=BOLD).next_to(dct_box, UP, buff=0.20)
        dct_bot = _txt("Sharp high ripples (discarded!)", size=17, color=RED, weight=BOLD).next_to(dct_box, DOWN, buff=0.22)

        # Red slash across bottom-right high frequencies
        c_tr = dct_box[0].get_corner(UR) + DOWN * 0.55 + LEFT * 0.25
        c_bl = dct_box[0].get_corner(DL) + RIGHT * 0.55 + UP * 0.25
        slash1 = Line(dct_box[0].get_center() + np.array([0.05, 0.15, 0]), dct_box[0].get_corner(DR) + np.array([-0.15, 0.15, 0]), color=RED, stroke_width=5.5)
        slash2 = Line(dct_box[0].get_corner(UR) + np.array([-0.15, -0.95, 0]), dct_box[0].get_corner(DL) + np.array([0.95, 0.15, 0]), color=RED, stroke_width=5.5)
        x_mark = VGroup(
            Line(dct_box[0].get_center() + np.array([0.2, 0.2, 0]), dct_box[0].get_corner(DR) + np.array([-0.25, 0.25, 0]), color=RED, stroke_width=6.0),
            Line(dct_box[0].get_corner(DR) + np.array([-0.25, 1.45, 0]), dct_box[0].get_center() + np.array([0.2, -1.35, 0]), color=RED, stroke_width=6.0),
        )

        self.play_timed(
            GrowArrow(arr_dct),
            FadeIn(arr_lbl),
            FadeIn(dct_box, scale=0.9),
            FadeIn(dct_top),
            run_time=1.3,
        )
        self.wait_until(self.sent_t(1, 0.68))
        self.play_timed(Create(x_mark), FadeIn(dct_bot, shift=UP * 0.1), run_time=0.9)

        # --- S2: Side-by-side zoomed real JPEG artifacts ---
        self.wait_until(self.sent_t(2, 0.0))
        stage1 = Group(photo, p_lbl, grid_lines, hi_tile, tile_tag, arr_dct, arr_lbl, dct_box, dct_top, dct_bot, x_mark)

        z_clean = _framed_img(ASSET_DIR / "ch2_zoom_clean.png", width=5.3, border_color=GREEN, stroke_width=2.8)
        z_clean.move_to(np.array([-3.25, 0.05, 0]))
        z_clean_lbl = _pill("Original (2× Zoom)", color=GREEN, fill=SURFACE, font_size=19).next_to(z_clean, UP, buff=0.24)

        z_jpeg = _framed_img(ASSET_DIR / "ch2_zoom_jpeg.png", width=5.3, border_color=RED, stroke_width=2.8)
        z_jpeg.move_to(np.array([3.25, 0.05, 0]))
        z_jpeg_lbl = _pill("Low-Bitrate JPEG (Blind 8×8)", color=RED, fill=SURFACE, font_size=19).next_to(z_jpeg, UP, buff=0.24)

        self.play_timed(
            FadeOut(stage1),
            FadeIn(z_clean, shift=RIGHT * 0.15),
            FadeIn(z_clean_lbl),
            FadeIn(z_jpeg, shift=LEFT * 0.15),
            FadeIn(z_jpeg_lbl),
            run_time=1.0,
        )

        # Callouts pointing cleanly to genuine artifacts (sleek small tips, zero text collision!)
        call_sky_box = Rectangle(width=1.85, height=0.82, color=RED, stroke_width=2.6).move_to(z_jpeg.get_center() + np.array([-0.85, -1.08, 0]))
        call_sky_txt = _txt("Blocky 8×8 sky seams", size=17, color=RED, weight=BOLD).move_to(np.array([1.75, -2.55, 0]))
        call_sky_arr = Arrow(call_sky_txt.get_top(), call_sky_box.get_bottom(), color=RED, buff=0.08, stroke_width=2.4, max_tip_length_to_length_ratio=0.14)

        call_txt_box = Rectangle(width=2.30, height=0.92, color=YELLOW, stroke_width=2.6).move_to(z_jpeg.get_center() + np.array([0.45, 0.85, 0]))
        call_txt_txt = _txt("Mosquito fuzz on text", size=17, color=YELLOW, weight=BOLD).move_to(np.array([4.85, -2.55, 0]))
        call_txt_arr = Arrow(
            call_txt_txt.get_top() + LEFT * 0.15,
            call_txt_box.get_corner(DR) + LEFT * 0.20,
            color=YELLOW, buff=0.08, stroke_width=2.4, max_tip_length_to_length_ratio=0.08,
        )

        self.play_timed(Create(call_sky_box), GrowArrow(call_sky_arr), FadeIn(call_sky_txt), run_time=0.9)
        self.play_timed(Create(call_txt_box), GrowArrow(call_txt_arr), FadeIn(call_txt_txt), run_time=0.9)

        # --- S3: Neural compression sees whole image holistically ---
        self.wait_until(self.sent_t(3, 0.0))
        stage2 = Group(z_clean, z_clean_lbl, z_jpeg, z_jpeg_lbl, call_sky_box, call_sky_arr, call_sky_txt, call_txt_box, call_txt_arr, call_txt_txt)
        full_pic = _framed_img(ASSET_DIR / "ch2_clean.png", width=6.4, border_color=CYAN, stroke_width=3.0)
        full_pic.move_to(np.array([0.0, 0.05, 0]))

        # Holistic semantic boxes with clean dark-backed pills (never straddling frame border!)
        reg_text = RoundedRectangle(width=2.55, height=1.22, corner_radius=0.12, color=YELLOW, stroke_width=2.4, fill_color=YELLOW, fill_opacity=0.10)
        reg_text.move_to(full_pic[0].get_corner(UL) + np.array([1.50, -0.88, 0]))
        tag_text = _pill("Crisp Text", color=YELLOW, fill=SURFACE_HI, font_size=14, pad_x=0.22, pad_y=0.10).next_to(reg_text, DOWN, buff=0.08)

        reg_sky = RoundedRectangle(width=2.35, height=1.18, corner_radius=0.12, color=CYAN, stroke_width=2.4, fill_color=CYAN, fill_opacity=0.10)
        reg_sky.move_to(full_pic[0].get_corner(UR) + np.array([-1.45, -0.84, 0]))
        tag_sky = _pill("Smooth Sky", color=CYAN, fill=SURFACE_HI, font_size=14, pad_x=0.22, pad_y=0.10).next_to(reg_sky, DOWN, buff=0.08)

        reg_ridge = RoundedRectangle(width=4.35, height=1.28, corner_radius=0.12, color=GREEN, stroke_width=2.4, fill_color=GREEN, fill_opacity=0.10)
        reg_ridge.move_to(full_pic[0].get_bottom() + np.array([0.55, 0.96, 0]))
        tag_ridge = _pill("Mountain Edges & Texture", color=GREEN, fill=SURFACE_HI, font_size=14, pad_x=0.22, pad_y=0.10).next_to(reg_ridge, UP, buff=0.08)

        scan_bar = Rectangle(width=0.35, height=full_pic[0].height, fill_color=CYAN, fill_opacity=0.28, stroke_width=0)
        scan_bar.move_to(full_pic[0].get_left())

        bot_cap = _pill("Learned Neural Vision: Sees Whole Structure at Once", color=CYAN, fill=SURFACE_HI, font_size=21)
        bot_cap.move_to(np.array([0.0, -2.92, 0]))

        self.play_timed(FadeOut(stage2), FadeIn(full_pic, scale=0.95), FadeIn(bot_cap, shift=UP * 0.15), run_time=0.95)
        self.play_timed(
            scan_bar.animate.move_to(full_pic[0].get_right()),
            FadeIn(VGroup(reg_text, tag_text)),
            FadeIn(VGroup(reg_sky, tag_sky)),
            FadeIn(VGroup(reg_ridge, tag_ridge)),
            run_time=1.8,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        self.play_timed(FadeOut(scan_bar), run_time=0.35)

        all_end = Group(header, full_pic, reg_text, tag_text, reg_sky, tag_sky, reg_ridge, tag_ridge, bot_cap)
        self.finish_chapter(all_end)


# ===========================================================================
# CHAPTER 3 — Inside the Neural Codec: Autoencoder + Latents (~33s)
# ===========================================================================
class Chapter3Autoencoder(BaseExplainerScene):
    CH_NUM = 3
    CH_TAG = "03 · INSIDE THE NEURAL CODEC"
    CH_TITLE = "Inside the Neural Codec"
    CH_SUBTITLE = "Autoencoder, Latents & the Rate–Quality Curve"

    def construct(self):
        self.setup_blackboard()
        header = self.play_intro_and_header()

        # --- S0 & S1: Autoencoder Pipeline ---
        img_in = _framed_img(ASSET_DIR / "photo_clean.png", width=2.25, border_color=BORDER)
        img_in.move_to(np.array([-5.15, 0.25, 0]))
        lbl_in = _txt("Pixels\nH × W × 3", size=16, color=MUTED).next_to(img_in, DOWN, buff=0.22)

        enc_poly = Polygon(
            [-0.85, 1.25, 0], [0.85, 0.62, 0], [0.85, -0.62, 0], [-0.85, -1.25, 0],
            color=CYAN, fill_color="#112838", fill_opacity=0.92, stroke_width=2.6,
        ).move_to(np.array([-2.55, 0.25, 0]))
        enc_lbl = _txt("Encoder", size=20, color=CYAN, weight=BOLD).move_to(enc_poly)

        # Compact 4x4 glowing latent grid at center
        lat_sq = VGroup()
        vals = [3, 1, 4, 2, 0, 5, 2, 1, 4, 3, 1, 0, 2, 4, 3, 1]
        for r in range(4):
            for c in range(4):
                sq = Square(
                    side_length=0.32,
                    fill_color=YELLOW,
                    fill_opacity=0.18 + 0.13 * vals[r * 4 + c],
                    stroke_color=YELLOW,
                    stroke_width=1.4,
                ).move_to(np.array([(c - 1.5) * 0.34, (1.5 - r) * 0.34, 0]))
                lat_sq.add(sq)
        lat_sq.move_to(np.array([0.0, 0.25, 0]))
        lat_top = _txt("Latent Grid", size=20, color=YELLOW, weight=BOLD).next_to(lat_sq, UP, buff=0.22)
        lat_bot = VGroup(
            MathTex(r"\frac{H}{16} \times \frac{W}{16}", font_size=28, color=YELLOW),
            _txt("256× fewer spatial slots", size=15, color=MUTED),
        ).arrange(DOWN, buff=0.12).next_to(lat_sq, DOWN, buff=0.24)

        dec_poly = Polygon(
            [-0.85, 0.62, 0], [0.85, 1.25, 0], [0.85, -1.25, 0], [-0.85, -0.62, 0],
            color=VIOLET, fill_color="#231633", fill_opacity=0.92, stroke_width=2.6,
        ).move_to(np.array([2.55, 0.25, 0]))
        dec_lbl = _txt("Decoder", size=20, color=VIOLET, weight=BOLD).move_to(dec_poly)

        img_out = _framed_img(ASSET_DIR / "photo_clean.png", width=2.25, border_color=GREEN, stroke_width=2.8)
        img_out.move_to(np.array([5.15, 0.25, 0]))
        lbl_out = _txt("Rebuilt RGB\nH × W × 3", size=16, color=GREEN).next_to(img_out, DOWN, buff=0.22)

        a1 = Arrow(img_in.get_right(), enc_poly.get_left(), color=CYAN, buff=0.10, stroke_width=2.6)
        a2 = Arrow(enc_poly.get_right(), lat_sq.get_left(), color=YELLOW, buff=0.10, stroke_width=2.6)
        a3 = Arrow(lat_sq.get_right(), dec_poly.get_left(), color=VIOLET, buff=0.10, stroke_width=2.6)
        a4 = Arrow(dec_poly.get_right(), img_out.get_left(), color=GREEN, buff=0.10, stroke_width=2.6)

        self.play_timed(FadeIn(img_in, shift=RIGHT * 0.15), FadeIn(lbl_in), run_time=0.8)
        self.wait_until(self.sent_t(1, 0.0))
        self.play_timed(
            GrowArrow(a1), FadeIn(VGroup(enc_poly, enc_lbl), scale=0.9),
            GrowArrow(a2), LaggedStart(*(FadeIn(s, scale=0.7) for s in lat_sq), lag_ratio=0.03),
            FadeIn(lat_top), FadeIn(lat_bot),
            run_time=1.8,
        )
        self.wait_until(self.sent_t(1, 0.62))
        self.play_timed(
            GrowArrow(a3), FadeIn(VGroup(dec_poly, dec_lbl), scale=0.9),
            GrowArrow(a4), FadeIn(img_out, shift=LEFT * 0.15), FadeIn(lbl_out),
            run_time=1.4,
        )

        # --- S2 & S3: Inside ONE Neuron (High-School Algebra!) ---
        self.wait_until(self.sent_t(2, 0.0))
        pipe_grp = Group(img_in, lbl_in, enc_poly, enc_lbl, lat_sq, lat_top, lat_bot, dec_poly, dec_lbl, img_out, lbl_out, a1, a2, a3, a4)
        self.play_timed(FadeOut(pipe_grp), run_time=0.65)

        n_title = _txt("Inside a Single Neuron: Just High-School Algebra", size=26, color=WHITE_TXT, weight=BOLD)
        n_title.move_to(np.array([0.0, 2.55, 0]))

        # 3 input nodes
        ys = [1.2, 0.1, -1.0]
        in_nodes = VGroup()
        in_labels = ["x_1", "x_2", "x_3"]
        for yv, lb in zip(ys, in_labels):
            c = Circle(radius=0.38, color=CYAN, fill_color=SURFACE_HI, fill_opacity=0.95, stroke_width=2.4)
            c.move_to(np.array([-4.7, yv, 0]))
            t = MathTex(lb, font_size=30, color=CYAN).move_to(c)
            in_nodes.add(VGroup(c, t))

        sum_node = Circle(radius=0.88, color=YELLOW, fill_color="#252014", fill_opacity=0.95, stroke_width=2.8)
        sum_node.move_to(np.array([-1.35, 0.1, 0]))
        sum_tex = MathTex(r"\sum w_i x_i + b", font_size=24, color=YELLOW).move_to(sum_node)

        edges = VGroup()
        w_lbls = VGroup()
        for idx, (node, w_name) in enumerate(zip(in_nodes, ["w_1", "w_2", "w_3"])):
            ln = Arrow(node.get_right(), sum_node.get_left() + UP * (0.35 - 0.35 * idx), color=MUTED, buff=0.08, stroke_width=2.2)
            wl = MathTex(w_name, font_size=26, color=YELLOW).move_to(ln.get_center() + UP * 0.28)
            edges.add(ln)
            w_lbls.add(wl)

        # Smooth activation curve card (GELU-like smooth curve)
        act_card = RoundedRectangle(width=3.8, height=2.55, corner_radius=0.18, fill_color=SURFACE, fill_opacity=0.95, stroke_color=VIOLET, stroke_width=2.2)
        act_card.move_to(np.array([3.25, 0.1, 0]))
        act_axes = Axes(
            x_range=[-3, 3, 1], y_range=[-1, 3, 1],
            x_length=3.1, y_length=1.95,
            axis_config={"color": MUTED, "stroke_width": 1.4, "include_tip": False},
        ).move_to(act_card.get_center() + DOWN * 0.08)
        gelu_curve = act_axes.plot(
            lambda x: 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0))),
            x_range=[-2.8, 2.8],
            color=VIOLET,
            stroke_width=3.6,
        )
        act_lbl = _txt("Smooth Curve  f(z)", size=17, color=VIOLET, weight=BOLD).next_to(act_card, UP, buff=0.14)
        arr_act = Arrow(sum_node.get_right(), act_card.get_left(), color=VIOLET, buff=0.12, stroke_width=2.8)

        x_dot_t = ValueTracker(-1.8)
        act_dot = always_redraw(
            lambda: Dot(
                act_axes.c2p(x_dot_t.get_value(), 0.5 * x_dot_t.get_value() * (1.0 + math.erf(x_dot_t.get_value() / math.sqrt(2.0)))),
                color=YELLOW,
                radius=0.09,
            )
        )

        eq_alg = MathTex(
            r"y = f(w_1 x_1 + w_2 x_2 + w_3 x_3 + b)",
            font_size=36,
            color=WHITE_TXT,
        ).move_to(np.array([0.0, -2.50, 0]))
        eq_alg[0][2].set_color(VIOLET)
        eq_sub = _txt("Weighted sums + smooth curves, repeated millions of times", size=19, color=MUTED).next_to(eq_alg, DOWN, buff=0.22)

        self.play_timed(FadeIn(n_title), LaggedStart(*(FadeIn(n, scale=0.8) for n in in_nodes), lag_ratio=0.12), run_time=0.95)
        self.wait_until(self.sent_t(3, 0.0))
        self.play_timed(
            LaggedStart(*(GrowArrow(e) for e in edges), lag_ratio=0.1),
            FadeIn(w_lbls),
            FadeIn(VGroup(sum_node, sum_tex), scale=0.85),
            run_time=1.35,
        )
        self.play_timed(
            GrowArrow(arr_act),
            FadeIn(act_card),
            Create(act_axes),
            Create(gelu_curve),
            FadeIn(act_lbl),
            FadeIn(act_dot),
            Write(eq_alg),
            FadeIn(eq_sub),
            run_time=1.75,
        )
        self.play_timed(x_dot_t.animate.set_value(2.1), run_time=1.4, rate_func=rate_functions.ease_in_out_cubic)

        # --- S4 & S5: Rate-Distortion Tug-of-War 2D Curve ---
        self.wait_until(self.sent_t(4, 0.0))
        neuron_grp = VGroup(n_title, in_nodes, edges, w_lbls, sum_node, sum_tex, arr_act, act_card, act_axes, gelu_curve, act_lbl, act_dot, eq_alg, eq_sub)
        self.play_timed(FadeOut(neuron_grp), run_time=0.65)

        rd_axes = Axes(
            x_range=[0, 1.0, 0.2], y_range=[0, 1.0, 0.2],
            x_length=6.6, y_length=4.7,
            axis_config={"color": MUTED, "stroke_width": 2.0, "include_tip": True, "tip_width": 0.16, "tip_height": 0.20},
        ).move_to(np.array([-2.25, -0.25, 0]))
        x_lbl = _txt("File Size (Bits per Pixel) →", size=18, color=CYAN, weight=BOLD).next_to(rd_axes.x_axis, DOWN, buff=0.22)
        y_lbl = _txt("Visual Error ↑", size=18, color=RED, weight=BOLD).next_to(rd_axes.y_axis, UP, buff=0.16).shift(RIGHT * 0.35)

        # 99% Human-Indistinguishable Green Band (y in [0, 0.25])
        p_bl = rd_axes.c2p(0.0, 0.0)
        p_tr = rd_axes.c2p(1.0, 0.25)
        green_zone = Rectangle(
            width=p_tr[0] - p_bl[0],
            height=p_tr[1] - p_bl[1],
            fill_color=GREEN,
            fill_opacity=0.18,
            stroke_color=GREEN,
            stroke_width=1.4,
            stroke_opacity=0.75,
        ).move_to((p_bl + p_tr) / 2.0)
        zone_lbl = _txt("99% Human-Indistinguishable Zone", size=15, color=GREEN, weight=BOLD)
        zone_lbl.move_to(rd_axes.c2p(0.66, 0.165))

        # Loss equation card on right
        eq_card = RoundedRectangle(width=4.9, height=2.15, corner_radius=0.18, fill_color=SURFACE, fill_opacity=0.95, stroke_color=BORDER, stroke_width=2.0)
        eq_card.move_to(np.array([3.85, 1.25, 0]))
        loss_eq = MathTex(
            r"\mathcal{L} =", r"\text{Bits}", r"+", r"\lambda", r"\cdot", r"\text{Error}",
            font_size=34,
            color=WHITE_TXT,
        ).move_to(eq_card.get_center() + UP * 0.28)
        loss_eq[1].set_color(CYAN)
        loss_eq[3].set_color(YELLOW)
        loss_eq[5].set_color(RED)
        eq_note = _txt("λ balances size vs. fidelity", size=17, color=YELLOW).next_to(loss_eq, DOWN, buff=0.30)

        # Classical JPEG curve
        jpeg_curve = rd_axes.plot(
            lambda x: 0.16 + 0.78 * math.exp(-2.1 * x),
            x_range=[0.06, 0.96],
            color=RED,
            stroke_width=3.2,
        )
        jpeg_lbl = _txt("Classic JPEG", size=17, color=RED, weight=BOLD).move_to(rd_axes.c2p(0.76, 0.44))

        # Training sweep ValueTracker (0 -> 1 pushes OmniCodec curve down & left!)
        train_t = ValueTracker(0.0)
        omni_curve = always_redraw(
            lambda: rd_axes.plot(
                lambda x: (0.16 - 0.11 * train_t.get_value())
                + (0.78 - 0.12 * train_t.get_value()) * math.exp(-(2.1 + 4.3 * train_t.get_value()) * x),
                x_range=[0.04, 0.96],
                color=CYAN,
                stroke_width=4.2,
            )
        )

        self.play_timed(
            Create(rd_axes), FadeIn(x_lbl), FadeIn(y_lbl),
            FadeIn(green_zone), FadeIn(zone_lbl),
            FadeIn(eq_card), Write(loss_eq), FadeIn(eq_note),
            run_time=1.6,
        )
        self.play_timed(Create(jpeg_curve), FadeIn(jpeg_lbl), FadeIn(omni_curve), run_time=1.0)

        # --- S5: Training pushes curve down & left into sweet spot ---
        self.wait_until(self.sent_t(5, 0.0))
        self.play_timed(
            train_t.animate.set_value(1.0),
            run_time=2.4,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        # Highlight OmniCodec sweet spot inside the 99% zone at tiny bits!
        sx = 0.24
        sy = 0.05 + 0.66 * math.exp(-6.4 * sx)
        sweet_dot = Dot(rd_axes.c2p(sx, sy), color=GREEN, radius=0.11)
        sweet_ring = Circle(radius=0.22, color=GREEN, stroke_width=2.4).move_to(sweet_dot)
        omni_badge = _pill("OmniCodec Sweet Spot", color=CYAN, fill=SURFACE_HI, font_size=18)
        omni_badge.move_to(np.array([3.85, -1.20, 0]))
        omni_arr = Arrow(omni_badge.get_left(), sweet_ring.get_right() + RIGHT * 0.05, color=GREEN, buff=0.10, stroke_width=2.6, max_tip_length_to_length_ratio=0.06)

        self.play_timed(
            FadeIn(sweet_dot, scale=0.4), Create(sweet_ring),
            FadeIn(omni_badge, shift=UP * 0.15), GrowArrow(omni_arr),
            run_time=1.1,
        )

        all_end = Group(header, rd_axes, x_lbl, y_lbl, green_zone, zone_lbl, eq_card, loss_eq, eq_note, jpeg_curve, jpeg_lbl, omni_curve, sweet_dot, sweet_ring, omni_badge, omni_arr)
        self.finish_chapter(all_end)


# ===========================================================================
# CHAPTER 4 — Crown Jewel: Checkerboard Prediction & Shrinking [0, 1] Line (~45s)
# ===========================================================================
class Chapter4CheckerboardRANS(BaseExplainerScene):
    CH_NUM = 4
    CH_TAG = "04 · CHECKERBOARD & SHRINKING [0, 1] LINE"
    CH_TITLE = "The Crown Jewel"
    CH_SUBTITLE = "Checkerboard Context & Rust rANS Arithmetic Coding"

    def construct(self):
        self.setup_blackboard()
        header = self.play_intro_and_header()

        # --- S0 & S1: 5x5 Latent Grid -> Dark chessboard squares decoded first ---
        # Choose (r + c) % 2 == 1 as dark anchors so exact center (2, 2) is an unknown WHITE square
        # surrounded on ALL 4 sides (N, S, E, W) by decoded cyan dark squares!
        grid_center = np.array([-3.45, 1.05, 0])
        sq_sz = 0.52
        grid_vals = [
            [3, 4, 4, 3, 2],
            [4, 4, 4, 4, 3],
            [3, 4, 4, 4, 4],
            [2, 3, 4, 4, 3],
            [2, 2, 3, 3, 2],
        ]
        cells = {}
        dark_cells = VGroup()
        dark_nums = VGroup()
        white_cells = VGroup()
        all_grid = VGroup()

        for r in range(5):
            for c in range(5):
                pos = grid_center + np.array([(c - 2) * (sq_sz + 0.04), (2 - r) * (sq_sz + 0.04), 0])
                is_dark = ((r + c) % 2 == 1)
                sq = Square(
                    side_length=sq_sz,
                    fill_color=SURFACE,
                    fill_opacity=0.92,
                    stroke_color=BORDER,
                    stroke_width=1.6,
                ).move_to(pos)
                cells[(r, c)] = sq
                all_grid.add(sq)
                if is_dark:
                    dark_cells.add(sq)
                    num = _txt(str(grid_vals[r][c]), size=18, color=WHITE_TXT, weight=BOLD, mono=True).move_to(pos)
                    dark_nums.add(num)
                else:
                    white_cells.add(sq)

        grid_lbl = _txt("Quantized Latent Grid", size=19, color=WHITE_TXT, weight=BOLD).next_to(all_grid, UP, buff=0.20)
        pass1_card = _pill("Pass 1: Decode Dark Squares First", color=CYAN, fill=SURFACE_HI, font_size=19)
        pass1_card.move_to(np.array([2.55, 1.45, 0]))
        pass1_sub = _txt("Half the chessboard arrives as known anchors", size=18, color=MUTED).next_to(pass1_card, DOWN, buff=0.25)

        self.play_timed(FadeIn(all_grid), FadeIn(grid_lbl), run_time=1.0)
        self.wait_until(self.sent_t(1, 0.0))
        self.play_timed(
            LaggedStart(*(c.animate.set_fill(CYAN, opacity=0.45).set_stroke(CYAN, width=2.2) for c in dark_cells), lag_ratio=0.05),
            LaggedStart(*(FadeIn(n, scale=0.6) for n in dark_nums), lag_ratio=0.05),
            FadeIn(pass1_card, shift=UP * 0.15),
            FadeIn(pass1_sub),
            run_time=1.8,
        )

        # --- S2 & S3: Spotlight center white square (2,2), 4 neighbor arrows -> sharp bell curve P=0.85 ---
        self.wait_until(self.sent_t(2, 0.0))
        target_sq = cells[(2, 2)]
        q_mark = _txt("?", size=24, color=YELLOW, weight=BOLD).move_to(target_sq)

        nbr_coords = [(1, 2), (3, 2), (2, 1), (2, 3)]
        nbr_arrows = VGroup()
        for nr, nc in nbr_coords:
            src = cells[(nr, nc)].get_center()
            dst = target_sq.get_center()
            d_vec = dst - src
            u = d_vec / np.linalg.norm(d_vec)
            arr = Arrow(
                src + u * 0.16,
                dst - u * 0.18,
                color=YELLOW,
                buff=0.0,
                stroke_width=3.2,
                max_tip_length_to_length_ratio=0.45,
            )
            nbr_arrows.add(arr)

        self.play_timed(
            FadeOut(pass1_card),
            FadeOut(pass1_sub),
            target_sq.animate.set_fill(YELLOW, opacity=0.26).set_stroke(YELLOW, width=3.4),
            FadeIn(q_mark, scale=1.4),
            run_time=0.95,
        )
        self.play_timed(
            LaggedStart(*(GrowArrow(a) for a in nbr_arrows), lag_ratio=0.12),
            run_time=1.1,
        )

        # Probability Bell Curve on Upper-Right (x in [0, 8], peak at v=4)
        self.wait_until(self.sent_t(3, 0.0))
        bell_axes = Axes(
            x_range=[0.5, 7.5, 1], y_range=[0, 1.05, 0.5],
            x_length=5.6, y_length=2.15,
            axis_config={"color": MUTED, "stroke_width": 1.6, "include_tip": False},
        ).move_to(np.array([2.65, 1.00, 0]))
        bell_title = _txt("Predicted Probability Bell Curve", size=19, color=WHITE_TXT, weight=BOLD).next_to(bell_axes, UP, buff=0.18)

        # Clean integer ticks 1..7 below x-axis
        x_ticks = VGroup(*[
            _txt(str(k), size=14, color=YELLOW if k == 4 else MUTED, mono=True).next_to(bell_axes.c2p(k, 0), DOWN, buff=0.12)
            for k in range(1, 8)
        ])

        sigma_t = ValueTracker(1.85)

        def _gauss(x: float, s: float) -> float:
            # Normalized visually so peak rises smoothly from 0.22 -> 0.88 as sigma narrows 1.85 -> 0.36
            peak = min(0.92, 0.32 / s)
            return peak * math.exp(-0.5 * ((x - 4.0) / s) ** 2)

        bell_curve = always_redraw(
            lambda: bell_axes.plot(
                lambda x: _gauss(x, sigma_t.get_value()),
                x_range=[0.7, 7.3],
                color=CYAN if sigma_t.get_value() > 0.7 else YELLOW,
                stroke_width=3.6,
            )
        )
        bell_fill = always_redraw(
            lambda: bell_axes.get_area(
                bell_axes.plot(lambda x: _gauss(x, sigma_t.get_value()), x_range=[0.7, 7.3]),
                x_range=[3.55, 4.45],
                color=CYAN,
                opacity=0.35 if sigma_t.get_value() < 0.7 else 0.14,
            )
        )
        peak_tag = _pill("P(4) = 85%", color=YELLOW, fill=SURFACE_HI, font_size=19, mono=True)
        peak_tag.move_to(bell_axes.c2p(5.75, 0.80))
        peak_ptr = Arrow(peak_tag.get_left(), bell_axes.c2p(4.15, 0.84), color=YELLOW, buff=0.08, stroke_width=2.4)

        self.play_timed(Create(bell_axes), FadeIn(bell_title), FadeIn(x_ticks), FadeIn(bell_curve), FadeIn(bell_fill), run_time=1.0)
        self.play_timed(
            sigma_t.animate.set_value(0.36),
            run_time=2.1,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        self.play_timed(FadeIn(peak_tag, shift=LEFT * 0.15), GrowArrow(peak_ptr), run_time=0.75)

        # --- S4 & S5: The Shrinking [0, 1] Number Line (Arithmetic Coding / Rust rANS) ---
        self.wait_until(self.sent_t(4, 0.0))

        # Horizontal divider separating upper (Checkerboard + Bell) from lower ([0, 1] Number Line)
        mid_sep = Line(np.array([-6.4, -0.58, 0]), np.array([6.4, -0.58, 0]), color=BORDER, stroke_width=1.2, stroke_opacity=0.55)
        nl_title = _txt("Rust rANS: The Shrinking [0, 1] Number Line", size=20, color=CYAN, weight=BOLD)
        nl_title.move_to(np.array([-2.35, -0.94, 0]))

        bar_y = -1.68
        bar_w = 11.2
        bar_h = 0.64
        x_start = -bar_w / 2.0

        # Base [0, 1] bar outline + 0.00 / 1.00 ticks
        bar_bg = Rectangle(width=bar_w, height=bar_h, fill_color=SURFACE, fill_opacity=0.95, stroke_color=WHITE_TXT, stroke_width=1.8)
        bar_bg.move_to(np.array([0.0, bar_y, 0]))
        t0 = _txt("0.00", size=16, color=MUTED, mono=True).next_to(bar_bg.get_corner(DL), DOWN, buff=0.12)
        t1 = _txt("1.00", size=16, color=MUTED, mono=True).next_to(bar_bg.get_corner(DR), DOWN, buff=0.12)

        self.play_timed(Create(mid_sep), FadeIn(nl_title), Create(bar_bg), FadeIn(t0), FadeIn(t1), run_time=1.0)

        # Slice [0, 1] into probability slabs:
        # [0.00, 0.05] muted (v=2), [0.05, 0.10] coral RED (v=3, P=0.05),
        # [0.10, 0.95] CYAN/YELLOW giant slab (v=4, P=0.85!), [0.95, 1.00] muted (v=5)
        self.wait_until(self.sent_t(5, 0.0))

        def make_slab(p0: float, p1: float, col: str, op: float, lbl: str | None = None, lbl_col: str = WHITE_TXT):
            w = (p1 - p0) * bar_w
            cx = x_start + (p0 + p1) * 0.5 * bar_w
            r = Rectangle(width=w, height=bar_h, fill_color=col, fill_opacity=op, stroke_color=col, stroke_width=2.0)
            r.move_to(np.array([cx, bar_y, 0]))
            g = VGroup(r)
            if lbl:
                t = _txt(lbl, size=18, color=lbl_col, weight=BOLD).move_to(r)
                g.add(t)
            return g

        s_low = make_slab(0.00, 0.05, MUTED, 0.25)
        s_surp = make_slab(0.05, 0.10, RED, 0.72)
        s_pred = make_slab(0.10, 0.95, CYAN, 0.42, "v = 4   (P = 0.85  →  85% of the line!)", WHITE_TXT)
        s_high = make_slab(0.95, 1.00, MUTED, 0.25)

        t_10 = _txt("0.10", size=15, color=CYAN, mono=True).next_to(s_pred[0].get_corner(DL), DOWN, buff=0.12)
        t_95 = _txt("0.95", size=15, color=CYAN, mono=True).next_to(s_pred[0].get_corner(DR), DOWN, buff=0.12)

        # Drop arrow cleanly from Bell Peak down to the right-half of the giant slab (zero text overlap!)
        drop_arr = CurvedArrow(
            bell_axes.c2p(4.0, -0.04),
            np.array([2.25, bar_y + bar_h / 2.0 + 0.08, 0]),
            angle=-0.16,
            color=YELLOW,
            stroke_width=2.5,
            tip_length=0.18,
        )

        self.play_timed(
            FadeIn(s_low), FadeIn(s_surp), FadeIn(s_pred, scale=0.98), FadeIn(s_high),
            FadeIn(t_10), FadeIn(t_95),
            Create(drop_arr),
            run_time=1.6,
        )

        # --- S6: Zoom into [0.10, 0.95] -> barely shrinks -> 0.23 bits! ---
        self.wait_until(self.sent_t(6, 0.0))
        brace_pred = Brace(s_pred[0], DOWN, buff=0.38, color=GREEN)
        eq_pred = MathTex(
            r"P = 0.85 \;\Longrightarrow\; -\log_2(0.85) \approx", r"0.23\text{ bits!}",
            font_size=32,
            color=WHITE_TXT,
        ).next_to(brace_pred, DOWN, buff=0.14)
        eq_pred[1].set_color(GREEN)

        self.play_timed(
            s_pred[0].animate.set_stroke(GREEN, width=3.6).set_fill(GREEN, opacity=0.34),
            FadeIn(brace_pred),
            Write(eq_pred),
            run_time=1.55,
        )

        # --- S7: Contrast rare surprise P = 0.05 -> pinches tightly -> 4.32 bits! ---
        self.wait_until(self.sent_t(7, 0.0))
        surp_ring = SurroundingRectangle(s_surp[0], color=RED, buff=0.05, stroke_width=3.6)
        surp_cx = x_start + 0.075 * bar_w
        surp_arr = Arrow(
            np.array([surp_cx, -2.72, 0]),
            np.array([surp_cx, bar_y - bar_h / 2.0 - 0.06, 0]),
            color=RED,
            buff=0.02,
            stroke_width=2.6,
            max_tip_length_to_length_ratio=0.22,
        )
        eq_surp = MathTex(
            r"\text{Rare surprise } P = 0.05", r"\;\Longrightarrow\; -\log_2(0.05) \approx", r"4.32\text{ bits}",
            font_size=32,
            color=WHITE_TXT,
        ).move_to(eq_pred)
        eq_surp[0].set_color(RED)
        eq_surp[2].set_color(RED)

        self.play_timed(
            FadeOut(brace_pred),
            FadeOut(eq_pred, shift=DOWN * 0.12),
            s_pred[0].animate.set_stroke(CYAN, width=1.8).set_fill(CYAN, opacity=0.22),
            Create(surp_ring),
            GrowArrow(surp_arr),
            FadeIn(eq_surp, shift=UP * 0.12),
            run_time=1.35,
        )

        # --- S8: Repeat across grid -> whole image becomes ONE pinpoint decimal in [0, 1]! ---
        self.wait_until(self.sent_t(8, 0.0))
        pin_dot = Dot(np.array([0.85, bar_y, 0]), color=YELLOW, radius=0.11)
        pin_ring = Circle(radius=0.23, color=YELLOW, stroke_width=2.6).move_to(pin_dot)
        pin_txt = _pill("0.1011001011...₂   (Entire Image!)", color=YELLOW, fill=SURFACE_HI, font_size=20, mono=True)
        pin_txt.move_to(eq_surp)

        # Fill remaining white squares on chessboard in emerald green
        white_nums = VGroup()
        for r in range(5):
            for c in range(5):
                if (r + c) % 2 == 0:
                    pos = cells[(r, c)].get_center()
                    white_nums.add(_txt(str(grid_vals[r][c]), size=18, color=WHITE_TXT, weight=BOLD, mono=True).move_to(pos))

        self.play_timed(
            FadeOut(q_mark), FadeOut(nbr_arrows), FadeOut(surp_ring), FadeOut(surp_arr), FadeOut(s_pred[1]),
            FadeOut(eq_surp, shift=DOWN * 0.12),
            LaggedStart(*(w.animate.set_fill(GREEN, opacity=0.45).set_stroke(GREEN, width=2.2) for w in white_cells), lag_ratio=0.05),
            LaggedStart(*(FadeIn(n, scale=0.6) for n in white_nums), lag_ratio=0.05),
            FadeIn(pin_dot, scale=0.3), Create(pin_ring),
            FadeIn(pin_txt, shift=UP * 0.12),
            run_time=1.8,
        )

        all_end = Group(
            header, all_grid, dark_nums, white_nums, grid_lbl,
            bell_axes, bell_title, x_ticks, bell_curve, bell_fill, peak_tag, peak_ptr,
            mid_sep, nl_title, bar_bg, t0, t1, s_low, s_surp, s_pred, s_high, t_10, t_95,
            drop_arr, pin_dot, pin_ring, pin_txt,
        )
        self.finish_chapter(all_end)


# ===========================================================================
# CHAPTER 5 — Tesla FSD Insight: Unified End-to-End Neural vs. Brittle Rules (~29s)
# ===========================================================================
class Chapter5UnifiedNeural(BaseExplainerScene):
    CH_NUM = 5
    CH_TAG = "05 · THE TESLA FSD INSIGHT"
    CH_TITLE = "Unified Neural vs. Brittle Rules"
    CH_SUBTITLE = "End-to-End OmniImage-v2 + Four Tiny Math Shields"

    def construct(self):
        self.setup_blackboard()
        header = self.play_intro_and_header()

        # --- S0 & S1: Left Panel — Brittle if/else router breaks on frosted-glass widget ---
        l_hdr = _pill("Old Way: Brittle if / else Router", color=RED, fill=SURFACE, font_size=19)
        l_hdr.move_to(np.array([-3.35, 2.72, 0]))

        # Decision diamond: if text > 0.5?
        diamond = Polygon(
            [0, 0.48, 0], [1.25, 0, 0], [0, -0.48, 0], [-1.25, 0, 0],
            color=RED, fill_color="#2A161A", fill_opacity=0.95, stroke_width=2.2,
        ).move_to(np.array([-3.35, 1.70, 0]))
        d_txt = _txt("if text > 0.5?", size=16, color=WHITE_TXT, mono=True).move_to(diamond)

        br_photo = _txt("Photo Mode", size=14, color=MUTED).move_to(np.array([-5.35, 1.70, 0]))
        br_ui = _txt("UI Mode", size=15, color=RED, weight=BOLD).move_to(np.array([-1.35, 1.70, 0]))
        a_ph = Line(diamond.get_left(), br_photo.get_right() + RIGHT * 0.08, color=MUTED, stroke_width=1.6)
        a_ui = Arrow(diamond.get_right(), br_ui.get_left() + LEFT * 0.05, color=RED, buff=0.05, stroke_width=2.4)

        img_bad = _framed_img(ASSET_DIR / "hybrid_brittle_ui.png", width=5.0, border_color=RED, stroke_width=2.8)
        img_bad.move_to(np.array([-3.35, -0.78, 0]))
        arr_down_l = Arrow(diamond.get_bottom(), img_bad.get_top(), color=RED, buff=0.08, stroke_width=2.4)

        bad_cap = _txt("✗  UI Mode smears & erases wispy clouds!", size=18, color=RED, weight=BOLD)
        bad_cap.next_to(img_bad, DOWN, buff=0.22)
        cloud_circ = Circle(radius=0.68, color=RED, stroke_width=3.2).move_to(img_bad[0].get_corner(UR) + np.array([-1.05, -0.88, 0]))

        self.play_timed(FadeIn(l_hdr), FadeIn(VGroup(diamond, d_txt, br_photo, br_ui, a_ph, a_ui)), run_time=1.0)
        self.wait_until(self.sent_t(1, 0.0))
        self.play_timed(
            GrowArrow(arr_down_l),
            FadeIn(img_bad, shift=UP * 0.15),
            Create(cloud_circ),
            FadeIn(bad_cap),
            run_time=1.4,
        )

        # --- S2: Right Panel — Unified End-to-End Neural (OmniImage-v2) ---
        self.wait_until(self.sent_t(2, 0.0))
        v_div = DashedLine(np.array([0.0, 2.9, 0]), np.array([0.0, -3.1, 0]), color=BORDER, stroke_width=1.4)

        r_hdr = _pill("OmniCodec: Unified Neural (OmniImage-v2)", color=GREEN, fill=SURFACE, font_size=19)
        r_hdr.move_to(np.array([3.35, 2.72, 0]))

        uni_box = RoundedRectangle(
            width=4.45, height=0.88, corner_radius=0.16,
            fill_color="#102924", fill_opacity=0.95, stroke_color=GREEN, stroke_width=2.4,
        ).move_to(np.array([3.35, 1.70, 0]))
        uni_txt = VGroup(
            _txt("ONE End-to-End Neural Model", size=17, color=GREEN, weight=BOLD),
            _txt("Photos · Screenshots · Charts · Hybrid UI", size=13, color=MUTED),
        ).arrange(DOWN, buff=0.07).move_to(uni_box)

        img_good = _framed_img(ASSET_DIR / "hybrid_clean.png", width=5.0, border_color=GREEN, stroke_width=2.8)
        img_good.move_to(np.array([3.35, -0.78, 0]))
        arr_down_r = Arrow(uni_box.get_bottom(), img_good.get_top(), color=GREEN, buff=0.08, stroke_width=2.4)
        good_cap = _txt("✓  Sharp text AND silky clouds intact!", size=18, color=GREEN, weight=BOLD)
        good_cap.next_to(img_good, DOWN, buff=0.22)
        ok_circ = Circle(radius=0.68, color=GREEN, stroke_width=3.2).move_to(img_good[0].get_corner(UR) + np.array([-1.05, -0.88, 0]))

        self.play_timed(
            Create(v_div),
            FadeIn(r_hdr),
            FadeIn(VGroup(uni_box, uni_txt), scale=0.92),
            run_time=1.0,
        )
        self.play_timed(
            GrowArrow(arr_down_r),
            FadeIn(img_good, shift=UP * 0.15),
            Create(ok_circ),
            FadeIn(good_cap),
            run_time=1.4,
        )

        # --- S3: Four Tiny Mathematical Lossless Shields ---
        self.wait_until(self.sent_t(3, 0.0))
        prev_stage = Group(
            l_hdr, diamond, d_txt, br_photo, br_ui, a_ph, a_ui, img_bad, arr_down_l, bad_cap, cloud_circ,
            v_div, r_hdr, uni_box, uni_txt, img_good, arr_down_r, good_cap, ok_circ,
        )

        brain_box = RoundedRectangle(
            width=9.2, height=1.12, corner_radius=0.20,
            fill_color="#112636", fill_opacity=0.95, stroke_color=CYAN, stroke_width=2.8,
        ).move_to(np.array([0.0, 2.02, 0]))
        brain_lbl = VGroup(
            _txt("ONE Unified End-to-End Neural Brain  (OmniImage-v2)", size=22, color=CYAN, weight=BOLD),
            _txt("Photos · Screenshots · Slides · Art · Hybrid Frosted UI", size=16, color=MUTED),
        ).arrange(DOWN, buff=0.08).move_to(brain_box)

        sub_sh = _txt("Guarded by 4 Tiny Mathematical Lossless Shields:", size=19, color=GREEN, weight=BOLD)
        sub_sh.move_to(np.array([0.0, 0.88, 0]))

        shields_spec = [
            ("shield_qr.png", "QR Codes", "100% Scannable"),
            ("shield_alpha.png", "RGBA Alpha", "Exact Transparency"),
            ("shield_pixel.png", "Pixel Art", "Zero Blur"),
            ("shield_moire.png", "Optical Illusions", "Exact Moiré"),
        ]
        xs = [-4.65, -1.55, 1.55, 4.65]
        shield_cards = Group()
        connectors = VGroup()

        for x_pos, (fname, title_s, sub_s) in zip(xs, shields_spec):
            card_bg = RoundedRectangle(
                width=2.72, height=3.10, corner_radius=0.16,
                fill_color=SURFACE, fill_opacity=0.95, stroke_color=GREEN, stroke_width=2.0,
            ).move_to(np.array([x_pos, -1.32, 0]))
            thumb = _framed_img(ASSET_DIR / fname, width=1.82, border_color=BORDER, stroke_width=1.6)
            thumb.move_to(card_bg.get_center() + UP * 0.36)
            t1 = _txt(title_s, size=18, color=WHITE_TXT, weight=BOLD).next_to(thumb, DOWN, buff=0.18)
            t2 = _txt(sub_s, size=14, color=GREEN).next_to(t1, DOWN, buff=0.08)
            shield_cards.add(Group(card_bg, thumb, t1, t2))
            connectors.add(
                DashedLine(
                    np.array([x_pos * 0.52, 0.56, 0]),
                    card_bg.get_top(),
                    color=GREEN,
                    stroke_width=1.6,
                    stroke_opacity=0.65,
                    dash_length=0.09,
                )
            )

        self.play_timed(
            FadeOut(prev_stage),
            FadeIn(VGroup(brain_box, brain_lbl), shift=DOWN * 0.15),
            FadeIn(sub_sh),
            run_time=0.9,
        )
        self.play_timed(
            LaggedStart(*(Create(c) for c in connectors), lag_ratio=0.08),
            LaggedStart(*(FadeIn(card, shift=UP * 0.2) for card in shield_cards), lag_ratio=0.12),
            run_time=1.8,
        )

        all_end = Group(header, brain_box, brain_lbl, sub_sh, connectors, shield_cards)
        self.finish_chapter(all_end)


# ===========================================================================
# CHAPTER 6 — Audio, Video & One Universal .omni Container (~34s)
# ===========================================================================
class Chapter6AudioVideoFinale(BaseExplainerScene):
    CH_NUM = 6
    CH_TAG = "06 · AUDIO, VIDEO & ONE .OMNI FILE"
    CH_TITLE = "Audio, Video & One .omni File"
    CH_SUBTITLE = "Layered Sound Codebooks · Optical Flow · Universal Container"

    def construct(self):
        self.setup_blackboard()
        header = self.play_intro_and_header()

        # --- S0 & S1: Audio — 18 Layered Residual Codebooks + Bi-Directional Past/Future Prediction ---
        aud_hdr = _pill("Audio: 18 Layered Residual Codebooks + Rust rANS", color=CYAN, fill=SURFACE_HI, font_size=19)
        aud_hdr.move_to(np.array([0.0, 2.70, 0]))

        # Composite top waveform
        def f_base(x):
            return 0.42 * math.sin(1.4 * x) + 0.16 * math.cos(2.6 * x)

        def f_harm(x):
            return 0.22 * math.sin(4.7 * x + 0.5) + 0.12 * math.sin(7.3 * x)

        def f_shim(x):
            return 0.11 * math.sin(17.0 * x) * math.cos(2.1 * x)

        def wave_band(fn, y_c: float, col: str, title_s: str, desc_s: str, sw: float = 2.8) -> VGroup:
            ax = Axes(
                x_range=[-4.0, 4.0, 1], y_range=[-0.85, 0.85, 0.5],
                x_length=7.8, y_length=0.95,
                axis_config={"color": BORDER, "stroke_width": 0.9, "include_tip": False},
            ).move_to(np.array([-1.65, y_c, 0]))
            # Hide y-axis line for sleek audio lane look
            ax.y_axis.set_opacity(0.0)
            curve = ax.plot(fn, x_range=[-3.9, 3.9], color=col, stroke_width=sw)
            lbl = VGroup(
                _txt(title_s, size=18, color=col, weight=BOLD),
                _txt(desc_s, size=15, color=MUTED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
            lbl.move_to(np.array([4.35, y_c, 0]))
            lbl.align_to(np.array([2.70, 0, 0]), LEFT)
            return VGroup(ax, curve, lbl)

        band_full = wave_band(
            lambda x: f_base(x) + f_harm(x) + f_shim(x),
            1.78, WHITE_TXT, "Studio Sound Wave", "44.1 kHz Full Spectrum", sw=2.6,
        )
        band_1 = wave_band(f_base, 0.42, CYAN, "Layer 1 (Coarse)", "Core voice & melody", sw=3.2)
        band_2 = wave_band(f_harm, -0.82, YELLOW, "Layers 2–6 (Mid)", "Harmonies & warm timbre", sw=2.5)
        band_3 = wave_band(f_shim, -2.06, VIOLET, "Layers 7–18 (Fine)", "Breath & string shimmer", sw=2.0)

        self.play_timed(FadeIn(aud_hdr), Create(band_full[1]), FadeIn(band_full[0]), FadeIn(band_full[2]), run_time=1.35)
        self.wait_until(self.sent_t(1, 0.0))

        # Peel vertically into the 3 stacked codebook bands!
        self.play_timed(
            FadeIn(band_1, shift=DOWN * 0.35),
            run_time=1.2,
        )
        self.play_timed(
            FadeIn(band_2, shift=DOWN * 0.35),
            run_time=1.15,
        )
        self.play_timed(
            FadeIn(band_3, shift=DOWN * 0.35),
            run_time=1.15,
        )

        # Bi-directional Past <-> Future prediction arrows on Layer 1 (sleek small tips!)
        d_past = Dot(np.array([-3.35, 0.42, 0]), color=CYAN, radius=0.08)
        d_now = Dot(np.array([-1.65, 0.42, 0]), color=YELLOW, radius=0.10)
        d_fut = Dot(np.array([0.05, 0.42, 0]), color=CYAN, radius=0.08)
        arr_p = CurvedArrow(
            d_past.get_top() + UP * 0.08,
            d_now.get_top() + UP * 0.12 + LEFT * 0.14,
            angle=-0.42, color=GREEN, stroke_width=2.4, tip_length=0.14,
        )
        arr_f = CurvedArrow(
            d_fut.get_top() + UP * 0.08,
            d_now.get_top() + UP * 0.12 + RIGHT * 0.14,
            angle=0.42, color=GREEN, stroke_width=2.4, tip_length=0.14,
        )
        bidir_lbl = _pill("Past  →  Token  ←  Future   (Bi-Directional rANS)", color=GREEN, fill=SURFACE_HI, font_size=17)
        bidir_lbl.move_to(np.array([0.0, -3.12, 0]))

        self.play_timed(
            FadeIn(VGroup(d_past, d_now, d_fut)),
            Create(arr_p), Create(arr_f),
            FadeIn(bidir_lbl, shift=UP * 0.15),
            run_time=1.3,
        )

        # --- S2: Video — Optical Flow Arrows + Near-Zero Residual ---
        self.wait_until(self.sent_t(2, 0.0))
        aud_grp = VGroup(aud_hdr, band_full, band_1, band_2, band_3, d_past, d_now, d_fut, arr_p, arr_f, bidir_lbl)
        self.play_timed(FadeOut(aud_grp), run_time=0.6)

        vid_hdr = _pill("Video: Optical Flow Motion Warping (OmniVideo-N1)", color=VIOLET, fill=SURFACE_HI, font_size=19)
        vid_hdr.move_to(np.array([0.0, 2.70, 0]))

        fw = 3.35
        vf1 = _framed_img(ASSET_DIR / "video_f1.png", width=fw, border_color=CYAN, stroke_width=2.5)
        vf1.move_to(np.array([-4.68, 0.30, 0]))
        vf1_lbl = _txt("Frame t − 1 + Optical Flow", size=17, color=CYAN, weight=BOLD).next_to(vf1, DOWN, buff=0.22)

        vf2 = _framed_img(ASSET_DIR / "video_f2.png", width=fw, border_color=VIOLET, stroke_width=2.5)
        vf2.move_to(np.array([0.0, 0.30, 0]))
        vf2_lbl = _txt("Frame t  (Target)", size=17, color=VIOLET, weight=BOLD).next_to(vf2, DOWN, buff=0.22)

        vres = _framed_img(ASSET_DIR / "video_flow_residual.png", width=fw, border_color=GREEN, stroke_width=2.8)
        vres.move_to(np.array([4.68, 0.30, 0]))
        vres_lbl = VGroup(
            _txt("Warped Residual ≈ 0", size=18, color=GREEN, weight=BOLD),
            _txt("Nearly pitch black → almost 0 bits!", size=15, color=MUTED),
        ).arrange(DOWN, buff=0.06).next_to(vres, DOWN, buff=0.20)

        # Real sampled optical flow vector arrows overlaid cleanly onto vf1!
        flow_data = json.loads((ASSET_DIR / "video_flow_vectors.json").read_text())
        flow_arrows = VGroup()
        x0 = vf1[0].get_left()[0]
        y_top = vf1[0].get_top()[1]
        im_w = vf1[0].width
        im_h = vf1[0].height
        for v in flow_data:
            px = x0 + v["nx"] * im_w
            py = y_top - v["ny"] * im_h
            dx = np.clip(v["dx"] * 0.045, -0.22, 0.22)
            dy = np.clip(-v["dy"] * 0.045, -0.16, 0.16)
            if math.hypot(dx, dy) < 0.08:
                dx = 0.13
            arr = Arrow(
                np.array([px, py, 0]),
                np.array([px + dx, py + dy, 0]),
                color=YELLOW,
                buff=0.0,
                stroke_width=1.8,
                max_tip_length_to_length_ratio=0.35,
            )
            flow_arrows.add(arr)

        op_warp = VGroup(
            Arrow(vf1.get_right(), vf2.get_left(), color=YELLOW, buff=0.14, stroke_width=2.6, max_tip_length_to_length_ratio=0.22),
            _txt("Warp", size=15, color=YELLOW, weight=BOLD),
        )
        op_warp[1].next_to(op_warp[0], UP, buff=0.12)

        op_sub = VGroup(
            Arrow(vf2.get_right(), vres.get_left(), color=GREEN, buff=0.14, stroke_width=2.6, max_tip_length_to_length_ratio=0.22),
            _txt("Subtract", size=15, color=GREEN, weight=BOLD),
        )
        op_sub[1].next_to(op_sub[0], UP, buff=0.12)

        vid_note = _pill("Motion prediction strips out redundancy before bit-exact Rust rANS", color=GREEN, fill=SURFACE, font_size=18)
        vid_note.move_to(np.array([0.0, -2.85, 0]))

        self.play_timed(
            FadeIn(vid_hdr),
            FadeIn(vf1, shift=RIGHT * 0.15), FadeIn(vf1_lbl),
            FadeIn(vf2), FadeIn(vf2_lbl),
            run_time=1.0,
        )
        self.play_timed(
            LaggedStart(*(GrowArrow(a) for a in flow_arrows), lag_ratio=0.015),
            FadeIn(op_warp),
            run_time=1.35,
        )
        self.play_timed(
            FadeIn(op_sub),
            FadeIn(vres, scale=0.92),
            FadeIn(vres_lbl, shift=UP * 0.1),
            FadeIn(vid_note, shift=UP * 0.15),
            run_time=1.3,
        )

        # --- S3 & S4: Grand Finale — Images + Audio + Video snap into ONE .omni File! ---
        self.wait_until(self.sent_t(3, 0.0))
        vid_grp = Group(vid_hdr, vf1, vf1_lbl, vf2, vf2_lbl, vres, vres_lbl, flow_arrows, op_warp, op_sub, vid_note)
        self.play_timed(FadeOut(vid_grp), FadeOut(header), run_time=0.65)

        # Three modality badges converging into luminous center hexagonal .omni crystal
        c_img = _pill("IMAGE  ·  OmniImage-v2", color=CYAN, fill=SURFACE_HI, font_size=19)
        c_img.move_to(np.array([-4.55, 1.85, 0]))
        c_aud = _pill("AUDIO  ·  18-Layer rANS", color=YELLOW, fill=SURFACE_HI, font_size=19)
        c_aud.move_to(np.array([0.0, 2.75, 0]))
        c_vid = _pill("VIDEO  ·  Optical Flow", color=VIOLET, fill=SURFACE_HI, font_size=19)
        c_vid.move_to(np.array([4.55, 1.85, 0]))

        hex_outer = RegularPolygon(n=6, radius=1.22, color=CYAN, fill_color="#0F2334", fill_opacity=0.96, stroke_width=4.0)
        hex_outer.rotate(30 * DEGREES).move_to(np.array([0.0, 0.45, 0]))
        hex_glow = RegularPolygon(n=6, radius=1.40, color=CYAN, stroke_width=1.6, stroke_opacity=0.45)
        hex_glow.rotate(30 * DEGREES).move_to(hex_outer)
        hex_txt = _txt(".omni", size=40, color=WHITE_TXT, weight=BOLD, mono=True).move_to(hex_outer)
        emblem = VGroup(hex_glow, hex_outer, hex_txt)

        p_img = Arrow(c_img.get_right(), hex_outer.get_left() + UP * 0.35, color=CYAN, buff=0.16, stroke_width=2.5, max_tip_length_to_length_ratio=0.10)
        p_aud = Arrow(c_aud.get_bottom(), hex_outer.get_top(), color=YELLOW, buff=0.14, stroke_width=2.5, max_tip_length_to_length_ratio=0.22)
        p_vid = Arrow(c_vid.get_left(), hex_outer.get_right() + UP * 0.35, color=VIOLET, buff=0.16, stroke_width=2.5, max_tip_length_to_length_ratio=0.10)

        self.play_timed(
            FadeIn(c_img, shift=DR * 0.2),
            FadeIn(c_aud, shift=DOWN * 0.2),
            FadeIn(c_vid, shift=DL * 0.2),
            run_time=0.9,
        )
        self.play_timed(
            GrowArrow(p_img), GrowArrow(p_aud), GrowArrow(p_vid),
            FadeIn(emblem, scale=0.7),
            run_time=1.35,
            rate_func=rate_functions.ease_out_cubic,
        )

        # Snap cleanly into finale brand lockup with subtle luminous outer halo pulse
        brand = VGroup(
            _txt("OmniCodec", size=44, color=WHITE_TXT, weight=BOLD),
            _txt("One File Format  ·  Learned Prediction  ·  Bit-Exact Rust rANS", size=20, color=MUTED, weight=MEDIUM),
            _pill("github.com/evan1liu/omnicodec", color=CYAN, fill=SURFACE, font_size=20, mono=True),
        ).arrange(DOWN, buff=0.22).move_to(np.array([0.0, -2.18, 0]))

        self.play_timed(
            FadeIn(brand, shift=UP * 0.2),
            hex_glow.animate.scale(1.08).set_stroke(YELLOW, width=2.8, opacity=0.85),
            run_time=1.35,
        )
        # Hold cleanly through "That is OmniCodec." + warm musical resolution
        self.wait_until(float(self._meta["scene_dur"]) - 0.55)
        self.play_timed(
            FadeOut(Group(c_img, c_aud, c_vid, p_img, p_aud, p_vid, emblem, brand)),
            run_time=0.50,
        )
        self.wait_until(float(self._meta["scene_dur"]))


# ===========================================================================
# Warm 3Blue1Brown-Style Ambient Pad Synthesizer + Final Master Muxer
# ===========================================================================
SCENES = {
    1: "Chapter1Mystery",
    2: "Chapter2WhyClassicsFail",
    3: "Chapter3Autoencoder",
    4: "Chapter4CheckerboardRANS",
    5: "Chapter5UnifiedNeural",
    6: "Chapter6AudioVideoFinale",
}


def synthesize_ambient_bed(total_sec: float, sr: int = 48000, chapter_starts: list[float] | None = None) -> np.ndarray:
    """Synthesize a gentle, warm 3Blue1Brown-style Rhodes/pad ambient musical bed in D Major."""
    n = int(math.ceil(total_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    # Lush contemplative chord progression (Dmaj9 -> Bm9 -> Gmaj9 -> A6add9), 8.0s per chord
    chords_hz = [
        [146.83, 220.00, 277.18, 329.63, 369.99],  # D3 A3 C#4 E4 F#4 (Dmaj9)
        [123.47, 185.00, 220.00, 277.18, 293.66],  # B2 F#3 A3 C#4 D4 (Bm9)
        [196.00, 246.94, 293.66, 369.99, 440.00],  # G3 B3 D4 F#4 A4 (Gmaj9)
        [110.00, 220.00, 277.18, 329.63, 369.99],  # A2 A3 C#4 E4 F#4 (A6)
    ]
    chord_dur = 8.0
    bed = np.zeros(n, dtype=np.float64)

    num_chords = int(math.ceil(total_sec / chord_dur))
    for i in range(num_chords):
        s_idx = int(i * chord_dur * sr)
        e_idx = min(n, int((i + 1) * chord_dur * sr))
        if e_idx <= s_idx:
            break
        seg_t = (np.arange(e_idx - s_idx, dtype=np.float64)) / sr
        # Smooth crossfade window (1.4s attack, 1.4s release)
        env = np.ones_like(seg_t)
        att = min(int(1.4 * sr), len(env) // 2)
        env[:att] = 0.5 * (1.0 - np.cos(np.pi * np.arange(att) / att))
        env[-att:] = 0.5 * (1.0 - np.cos(np.pi * np.arange(att)[::-1] / att))

        chord = chords_hz[i % len(chords_hz)]
        sig = np.zeros_like(seg_t)
        for k, f0 in enumerate(chord):
            # Subtle warm detune chorus + soft 2nd harmonic (felt-piano / Rhodes timbre)
            amp = 0.24 if k == 0 else (0.16 if k < 3 else 0.10)
            vib = 1.0 + 0.0012 * np.sin(2 * np.pi * (0.35 + 0.07 * k) * (seg_t + i * chord_dur))
            phase = 2 * np.pi * f0 * seg_t * vib
            sig += amp * (np.sin(phase) + 0.14 * np.sin(2.0 * phase) * np.exp(-0.22 * seg_t))
        bed[s_idx:e_idx] += sig * env

    # Soft crystalline bell chime at each chapter intro
    if chapter_starts:
        for cs in chapter_starts:
            idx0 = int(cs * sr)
            chime_len = int(2.6 * sr)
            if idx0 + chime_len < n:
                ct = np.arange(chime_len, dtype=np.float64) / sr
                chime = (
                    0.18 * np.sin(2 * np.pi * 587.33 * ct) * np.exp(-2.1 * ct)
                    + 0.10 * np.sin(2 * np.pi * 880.00 * ct) * np.exp(-2.8 * ct)
                )
                bed[idx0:idx0 + chime_len] += chime

    # Gentle overall fade-in (1.5s) and finale fade-out (2.5s)
    fi = min(int(1.5 * sr), n // 4)
    fo = min(int(2.5 * sr), n // 4)
    bed[:fi] *= np.linspace(0.0, 1.0, fi)
    bed[-fo:] *= np.linspace(1.0, 0.0, fo)

    # Normalize bed to quiet warm -27 dB RMS (~0.018) so voice stays crystal clear
    rms = float(np.sqrt(np.mean(bed ** 2) + 1e-12))
    bed = bed * (0.017 / max(rms, 1e-6))
    return bed.astype(np.float32)


def _render_one_chapter(ch_num: int, quality: str = "h") -> tuple[int, str]:
    scene_name = SCENES[ch_num]
    env = os.environ.copy()
    env["PATH"] = f"/Library/TeX/texbin:/opt/homebrew/bin:{env.get('PATH', '')}"
    media_dir = WORK_DIR / "manim_media"
    q_flag = "-qh" if quality == "h" else "-ql"
    cmd = [
        "/tmp/explainer_venv/bin/manim",
        q_flag,
        "--fps", "30",
        "--media_dir", str(media_dir),
        "-o", f"ch{ch_num}.mp4",
        str(Path(__file__).resolve()),
        scene_name,
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Manim failed on Chapter {ch_num} ({scene_name}):\n{res.stdout[-1500:]}\n{res.stderr[-2500:]}")
    res_dir = "1080p30" if quality == "h" else "480p30"
    mp4 = media_dir / "videos" / Path(__file__).stem / res_dir / f"ch{ch_num}.mp4"
    if not mp4.exists():
        raise FileNotFoundError(f"Expected rendered video missing: {mp4}")
    return ch_num, str(mp4)


def _probe_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]).decode().strip()
    return float(out)


def assemble_final_video(quality: str = "h") -> Path:
    meta = json.loads(AUDIO_JSON.read_text())
    res_dir = "1080p30" if quality == "h" else "480p30"
    vid_dir = WORK_DIR / "manim_media/videos" / Path(__file__).stem / res_dir

    ch_mp4s = [vid_dir / f"ch{k}.mp4" for k in range(1, 7)]
    for p in ch_mp4s:
        if not p.exists():
            raise FileNotFoundError(f"Missing rendered chapter: {p}")

    # Concatenate video streams losslessly into concat_video.mp4
    concat_txt = WORK_DIR / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p}'" for p in ch_mp4s) + "\n")
    concat_mp4 = WORK_DIR / "concat_video.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(concat_mp4)],
        check=True,
    )

    # Measure exact rendered duration of each chapter so audio stays 100% frame-locked!
    sr = 48000
    ch_durs = [_probe_duration(p) for p in ch_mp4s]
    total_dur = sum(ch_durs)
    print(f"\nAssembling master audio ({total_dur:.2f}s across 6 chapters)...")

    chapter_starts = []
    cur_t = 0.0
    voice_track = np.zeros(int(math.ceil(total_dur * sr)) + sr, dtype=np.float32)

    for idx, ch_num in enumerate(range(1, 7)):
        chapter_starts.append(cur_t)
        ch_info = meta[str(ch_num)]
        wav, w_sr = sf.read(ch_info["wav"], dtype="float32")
        assert w_sr == sr
        speech_start = cur_t + float(ch_info["intro_dur"])
        s0 = int(round(speech_start * sr))
        s1 = min(len(voice_track), s0 + len(wav))
        voice_track[s0:s1] += wav[: s1 - s0]
        print(f"  Chapter {ch_num}: video={ch_durs[idx]:.2f}s  voice_at={speech_start:.2f}s..{speech_start + len(wav)/sr:.2f}s")
        cur_t += ch_durs[idx]

    voice_track = voice_track[: int(round(total_dur * sr))]
    bed = synthesize_ambient_bed(total_dur, sr=sr, chapter_starts=chapter_starts)[: len(voice_track)]

    # Gentle stereo width for ambient pad + dead-center crisp narration voice
    # Subtle Haas/phase warmth on ambient bed only
    delay = int(0.012 * sr)
    bed_l = bed
    bed_r = np.concatenate([np.zeros(delay, dtype=np.float32), bed[:-delay]])
    mix_l = np.clip(voice_track + bed_l, -0.96, 0.96)
    mix_r = np.clip(voice_track + bed_r, -0.96, 0.96)
    stereo = np.stack([mix_l, mix_r], axis=-1)

    master_wav = WORK_DIR / "master_audio.wav"
    sf.write(str(master_wav), stereo, sr)

    OUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(concat_mp4),
            "-i", str(master_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-shortest",
            str(OUT_VIDEO),
        ],
        check=True,
    )
    final_dur = _probe_duration(OUT_VIDEO)
    sz_mb = OUT_VIDEO.stat().st_size / (1024 * 1024)
    print(f"\nSUCCESS! Final explainer rendered to: {OUT_VIDEO}")
    print(f"  Duration: {final_dur:.2f}s ({int(final_dur//60)}m {final_dur%60:04.1f}s) | Size: {sz_mb:.2f} MB")
    return OUT_VIDEO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chapters", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--quality", choices=["l", "h"], default="h")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--assemble-only", action="store_true")
    args = parser.parse_args()

    if not args.assemble_only:
        print(f"Rendering chapters {args.chapters} at quality={args.quality} with {args.workers} workers...")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_render_one_chapter, ch, args.quality): ch for ch in args.chapters}
            for fut in as_completed(futs):
                ch, mp4 = fut.result()
                print(f"  [DONE] Chapter {ch} -> {mp4}", flush=True)

    assemble_final_video(quality=args.quality)


if __name__ == "__main__":
    main()
