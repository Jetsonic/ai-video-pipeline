"""
Scene-level hash cache.

Each scene is identified by a SHA-256 hash of:
  (prompt, model_name, num_frames, num_inference_steps, width, height)

If a cached frame directory exists for that hash, generation is skipped.
A JSON manifest records all scene hashes for the current run.
"""

from __future__ import annotations
import hashlib
import json
import logging
import shutil
from pathlib import Path

log = logging.getLogger("cache")


def _hash(data: str) -> str:
    return hashlib.sha256(data.encode()).hexdigest()[:16]


class SceneCache:
    def __init__(self, cache_dir: Path, manifest_path: Path):
        self.cache_dir = cache_dir
        self.manifest_path = manifest_path
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._manifest: dict = self._load_manifest()

    def _load_manifest(self) -> dict:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text())
        return {}

    def _save_manifest(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(self._manifest, indent=2))

    def key(self, scene_idx: int, prompt: str, model: str, frames: int, steps: int, w: int, h: int) -> str:
        raw = f"{scene_idx}|{prompt}|{model}|{frames}|{steps}|{w}|{h}"
        return _hash(raw)

    def hit(self, cache_key: str) -> list[Path] | None:
        """Return cached frame paths if valid cache exists, else None."""
        slot = self.cache_dir / cache_key
        if not slot.exists():
            return None
        frames = sorted(slot.glob("f*.png"))
        if not frames:
            return None
        log.info(f"Cache hit: {cache_key} ({len(frames)} frames)")
        return frames

    def store(self, cache_key: str, frame_dir: Path) -> list[Path]:
        """Copy generated frames into cache slot."""
        slot = self.cache_dir / cache_key
        if slot.exists():
            shutil.rmtree(slot)
        shutil.copytree(frame_dir, slot)
        frames = sorted(slot.glob("f*.png"))
        self._manifest[cache_key] = {"dir": str(slot), "frames": len(frames)}
        self._save_manifest()
        log.info(f"Cached {len(frames)} frames → {cache_key}")
        return frames

    def invalidate(self, cache_key: str) -> None:
        slot = self.cache_dir / cache_key
        if slot.exists():
            shutil.rmtree(slot)
        self._manifest.pop(cache_key, None)
        self._save_manifest()
