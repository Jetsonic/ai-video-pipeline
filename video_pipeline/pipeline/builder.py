"""
Top-level pipeline orchestrator.

Responsibilities:
  - Load script → scenes
  - Init generator registry, cache, compositor
  - Render each scene (resumable — skips existing segments)
  - Build title + end cards
  - Concat via xfade
  - Optional music mix
  - Report timings
"""

from __future__ import annotations
import logging
import time
from pathlib import Path
from datetime import datetime

from ..config.settings import PipelineConfig
from ..generators.registry import GeneratorRegistry
from ..cache.scene_cache import SceneCache
from ..overlays.compositor import Compositor
from ..pipeline.renderer import SceneRenderer
from ..pipeline.cards import make_title_card, make_end_card
from ..parsers.script_parser import parse_file
from ..transitions.xfade import concat
from ..audio.mixer import mix_music
from ..utils import logging as log_util, ffmpeg as ff
from ..utils.gpu import gpu, has_nvenc

log = logging.getLogger("builder")


class VideoPipeline:
    def __init__(self, cfg: PipelineConfig | None = None):
        self.cfg = cfg or PipelineConfig()

    def run(
        self,
        script_path: Path,
        music_path: Path | None = None,
        output_path: Path | None = None,
    ) -> Path:
        cfg = self.cfg
        log_util.setup(cfg.log_level)

        # Auto-detect NVENC
        if has_nvenc():
            cfg.render.use_nvenc = True
            log.info("NVENC detected — using GPU encoding")

        # Paths
        cfg.tmp_dir.mkdir(parents=True, exist_ok=True)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        out  = output_path or (cfg.output_dir / f"AI_video_{ts}.mp4")
        raw  = cfg.tmp_dir / "raw.mp4"
        tmp  = cfg.tmp_dir

        # ── Parse script ──────────────────────────────────────────────────────
        scenes, title = parse_file(script_path)
        if not scenes:
            raise RuntimeError("No scenes found in script — check storyboard table")
        log.info(f"Script: {title!r}  |  {len(scenes)} scenes")

        # ── Init subsystems ───────────────────────────────────────────────────
        registry   = GeneratorRegistry(cfg.generator)
        cache      = SceneCache(cfg.cache.cache_dir, cfg.cache.manifest_file)
        compositor = Compositor(cfg)
        renderer   = SceneRenderer(cfg, registry, compositor, cache)

        log.info(f"GPU: {gpu().name}  {gpu().vram_gb} GB  |  Model: {registry.name}")

        # ── Title card ────────────────────────────────────────────────────────
        title_mp4 = tmp / "title.mp4"
        if not title_mp4.exists():
            make_title_card(title, script_path.stem, title_mp4, cfg, cfg.render.title_dur)
            log.info("Title card ready")

        # ── Scene rendering (resumable) ───────────────────────────────────────
        t_start = time.perf_counter()
        segments: list[Path] = [title_mp4]

        for scene in scenes:
            seg = tmp / f"seg_{scene.number:03d}.mp4"
            if seg.exists():
                log.info(f"[Scene {scene.number}] Resuming — segment exists, skipping")
            else:
                t0 = time.perf_counter()
                for attempt in range(cfg.max_retries + 1):
                    try:
                        seg = renderer.render(scene, len(scenes), tmp, attempt)
                        break
                    except Exception as e:
                        if attempt < cfg.max_retries:
                            log.warning(f"[Scene {scene.number}] Retry {attempt+1}: {e}")
                        else:
                            log.error(f"[Scene {scene.number}] Failed after {cfg.max_retries} retries: {e}")
                            raise
                elapsed = time.perf_counter() - t0
                log.info(f"[Scene {scene.number}] Done in {elapsed:.0f}s")
            segments.append(seg)

        # ── End card ──────────────────────────────────────────────────────────
        end_mp4 = tmp / "end.mp4"
        if not end_mp4.exists():
            make_end_card(end_mp4, cfg, cfg.render.end_dur)
        segments.append(end_mp4)

        # Unload T2V model before FFmpeg (free VRAM)
        registry.unload_all()

        # ── Concat + xfade ────────────────────────────────────────────────────
        log.info(f"Concatenating {len(segments)} clips …")
        concat(
            segs=segments,
            out=raw,
            fade_dur=cfg.render.fade_dur,
            fps=cfg.video.fps,
            size=f"{cfg.video.width}x{cfg.video.height}",
            use_nvenc=cfg.render.use_nvenc,
        )

        # ── Music mix ─────────────────────────────────────────────────────────
        if music_path and music_path.exists():
            mixed = cfg.tmp_dir / "mixed.mp4"
            mix_music(raw, music_path, mixed, cfg.audio.music_vol)
            raw = mixed

        # Copy to final output
        import shutil
        shutil.copy(raw, out)

        total = time.perf_counter() - t_start
        log.info(f"Done → {out}  (total: {total/60:.1f} min)")
        return out
