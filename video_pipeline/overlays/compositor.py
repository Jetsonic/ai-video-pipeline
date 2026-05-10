"""
Professional motion graphics compositor.

Per-frame overlay pipeline:
  1. Upscale raw T2V frame to 1920×1080
  2. Apply cinematic vignette
  3. Color grade (contrast + saturation lift)
  4. Optional film grain
  5. Progress bar
  6. Scene number badge
  7. Lower third (onscreen text)
  8. Word-reveal narration caption
"""

from __future__ import annotations
import math
import random
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageEnhance

log = logging.getLogger("overlay")


# ── Font loader ───────────────────────────────────────────────────────────────

def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


# ── Primitives ────────────────────────────────────────────────────────────────

def _gradient_bg(W: int, H: int, top: tuple, bot: tuple) -> Image.Image:
    img = Image.new("RGB", (W, H))
    draw = ImageDraw.Draw(img)
    for y in range(H):
        t = y / H
        r = int(top[0] + t * (bot[0] - top[0]))
        g = int(top[1] + t * (bot[1] - top[1]))
        b = int(top[2] + t * (bot[2] - top[2]))
        draw.line([(0, y), (W, y)], fill=(r, g, b))
    return img


def _vignette(W: int, H: int, strength: float) -> Image.Image:
    mask = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(mask)
    cx, cy = W / 2, H / 2
    for y in range(H):
        for x in range(W):
            dx = (x - cx) / cx
            dy = (y - cy) / cy
            dist = math.sqrt(dx * dx + dy * dy)
            v = max(0, int(255 * min(1.0, dist * strength)))
            draw.point((x, y), fill=v)
    vig = Image.new("RGB", (W, H), (0, 0, 0))
    vig.putalpha(mask)
    return vig


def _draw_text_shadow(draw: ImageDraw.ImageDraw, pos: tuple, text: str,
                       font, fill: tuple, shadow_offset: int = 2) -> None:
    x, y = pos
    draw.text((x + shadow_offset, y + shadow_offset), text, font=font, fill=(0, 0, 0, 160))
    draw.text((x, y), text, font=font, fill=fill)


def _wrap_text(text: str, font, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    line  = ""
    for w in words:
        test = (line + " " + w).strip()
        bbox = font.getbbox(test)
        if bbox[2] - bbox[0] <= max_width:
            line = test
        else:
            if line:
                lines.append(line)
            line = w
    if line:
        lines.append(line)
    return lines


# ── Main compositor ───────────────────────────────────────────────────────────

class Compositor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.vc  = cfg.video
        self.oc  = cfg.overlay
        W, H = self.vc.width, self.vc.height
        # Pre-render static vignette mask (expensive, only once)
        log.info("Pre-rendering vignette mask …")
        self._vignette = _vignette(W, H, self.oc.vignette_strength)

        font_dir = self.oc.font_dir
        self._font_heavy  = str(font_dir / self.oc.font_heavy)
        self._font_reg    = str(font_dir / self.oc.font_regular)
        self._font_italic = str(font_dir / self.oc.font_italic)

    def composite(
        self,
        bg_frames: list[Path],
        scene_num: int,
        total_scenes: int,
        onscreen: str,
        narration: str,
        out_dir: Path,
    ) -> list[Path]:
        """
        Composite overlays onto bg_frames.
        Returns list of output PNG paths (same count as input).
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        W, H   = self.vc.width, self.vc.height
        N      = len(bg_frames)
        words  = narration.split()
        paths: list[Path] = []

        for fi, frame_path in enumerate(bg_frames):
            t = fi / max(N - 1, 1)   # 0 → 1 over clip duration

            # 1. Load + upscale background
            bg = Image.open(frame_path).convert("RGB").resize(
                (W, H), Image.LANCZOS
            )

            # 2. Color grade: slight contrast + saturation boost
            bg = ImageEnhance.Contrast(bg).enhance(1.12)
            bg = ImageEnhance.Color(bg).enhance(1.08)

            # 3. Vignette
            bg.paste(Image.new("RGB", (W, H), (0, 0, 0)),
                     mask=self._vignette.split()[-1])

            # 4. Film grain
            if self.oc.film_grain:
                g = self.oc.grain_strength
                noise = np.random.normal(0, g * 255, (H, W, 3)).astype(np.int16)
                arr   = np.array(bg, dtype=np.int16)
                arr   = np.clip(arr + noise, 0, 255).astype(np.uint8)
                bg    = Image.fromarray(arr)

            draw = ImageDraw.Draw(bg, "RGBA")

            # 5. Progress bar (bottom edge)
            if self.oc.progress_bar:
                self._draw_progress(draw, W, H, scene_num, total_scenes, t)

            # 6. Scene badge (top-right)
            self._draw_badge(draw, W, H, scene_num, total_scenes)

            # 7. Lower third — onscreen text (bottom third)
            if onscreen.strip():
                self._draw_lower_third(bg, draw, W, H, onscreen, t)

            # 8. Word-reveal narration caption
            if self.oc.word_reveal and words:
                self._draw_word_reveal(draw, W, H, words, t)

            p = out_dir / f"f{fi:04d}.png"
            bg.save(str(p))
            paths.append(p)

        return paths

    def _draw_progress(self, draw, W, H, scene_num, total, t):
        bar_h = 4
        y     = H - bar_h
        # Full bar background
        draw.rectangle([0, y, W, H], fill=(255, 255, 255, 25))
        # Overall progress
        overall = ((scene_num - 1) + t) / total
        draw.rectangle([0, y, int(W * overall), H], fill=(*self.cfg.overlay.accent, 200))

    def _draw_badge(self, draw, W, H, scene_num, total):
        font  = _font(self._font_heavy, 22)
        text  = f"{scene_num}/{total}"
        pad   = 12
        bbox  = font.getbbox(text)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = W - tw - pad * 2 - 16
        y = 20
        draw.rounded_rectangle(
            [x, y, x + tw + pad * 2, y + th + pad],
            radius=6, fill=(*self.cfg.overlay.accent, 180)
        )
        draw.text((x + pad, y + pad // 2), text,
                  font=font, fill=self.cfg.overlay.white)

    def _draw_lower_third(self, bg, draw, W, H, text, t):
        # Fade in first 15% of clip
        alpha = min(1.0, t / 0.15)
        if alpha <= 0:
            return

        font    = _font(self._font_heavy, 38)
        margin  = 80
        max_w   = W - margin * 2
        lines   = _wrap_text(text, font, max_w)
        line_h  = 52
        box_h   = len(lines) * line_h + 32
        box_y   = H - box_h - 80

        # Semi-transparent panel
        panel = Image.new("RGBA", (W - margin * 2, box_h), (0, 0, 0, 0))
        pd    = ImageDraw.Draw(panel)
        pd.rounded_rectangle(
            [0, 0, W - margin * 2, box_h],
            radius=10,
            fill=(8, 14, 30, int(200 * alpha))
        )
        # Accent left bar
        pd.rectangle([0, 0, 5, box_h], fill=(*self.cfg.overlay.accent, int(255 * alpha)))
        bg.paste(panel, (margin, box_y), panel)

        draw = ImageDraw.Draw(bg, "RGBA")
        for i, line in enumerate(lines):
            _draw_text_shadow(
                draw,
                (margin + 20, box_y + 16 + i * line_h),
                line, font,
                (*self.cfg.overlay.white, int(255 * alpha)),
            )

    def _draw_word_reveal(self, draw, W, H, words, t):
        font  = _font(self._font_italic, 28)
        # Reveal words proportional to timeline
        n_reveal = max(1, int(len(words) * t))
        visible  = " ".join(words[:n_reveal])
        lines    = _wrap_text(visible, font, W - 160)
        y_base   = H - 220
        for i, line in enumerate(lines[-2:]):   # max 2 lines
            _draw_text_shadow(
                draw,
                (80, y_base + i * 36),
                line, font,
                (*self.cfg.overlay.muted, 210),
            )
