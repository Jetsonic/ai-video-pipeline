"""
Parse markdown storyboard tables into Scene objects.

Supports:
  - Canonical format: | Scene # | Narration | Onscreen Text | Visual Prompt |
  - Column detection by keyword matching (robust to LLM header variations)
  - Uses last table in document (normalized one is always appended last)
"""

from __future__ import annotations
import re
import logging
from pathlib import Path
from dataclasses import dataclass

log = logging.getLogger("parser")


@dataclass
class Scene:
    number: int
    narration: str
    onscreen: str
    visual: str


def _col_idx(headers: list[str], keywords: list[str]) -> int:
    for i, h in enumerate(headers):
        if any(k in h.lower() for k in keywords):
            return i
    return -1


def _extract_tables(md: str) -> list[str]:
    return re.findall(
        r"(\|[^\n]+\|\n\|[-| :]+\|\n(?:\|[^\n]+\|\n?)+)",
        md,
    )


def parse(md: str) -> list[Scene]:
    tables = _extract_tables(md)
    if not tables:
        log.warning("No markdown tables found in script")
        return []

    # Use last table — normalized storyboard is always the final one
    raw = tables[-1]
    rows = [r.strip() for r in raw.strip().splitlines()]
    if len(rows) < 3:
        return []

    # Parse header row
    headers = [c.strip().lower() for c in rows[0].split("|") if c.strip()]

    num_col  = _col_idx(headers, ["scene", "number", "#"])
    narr_col = _col_idx(headers, ["narration", "script", "voice", "spoken"])
    on_col   = _col_idx(headers, ["onscreen", "on-screen", "text", "title", "caption"])
    vis_col  = _col_idx(headers, ["visual", "prompt", "background", "scene desc"])

    if narr_col == -1:
        log.warning("Could not detect narration column")
        return []

    scenes: list[Scene] = []
    for row in rows[2:]:   # skip header + separator
        cells = [c.strip() for c in row.split("|")]
        cells = [c for c in cells if c != ""]   # drop empty edge cells

        def cell(idx: int) -> str:
            if idx < 0 or idx >= len(cells):
                return ""
            return cells[idx].replace("/", "|").strip()

        num_str = cell(num_col)
        try:
            num = int(re.sub(r"\D", "", num_str) or str(len(scenes) + 1))
        except ValueError:
            num = len(scenes) + 1

        narration = cell(narr_col)
        if not narration:
            continue

        scenes.append(Scene(
            number=num,
            narration=narration,
            onscreen=cell(on_col),
            visual=cell(vis_col),
        ))

    log.info(f"Parsed {len(scenes)} scenes from storyboard")
    return scenes


def parse_file(path: Path) -> tuple[list[Scene], str]:
    """Return (scenes, title) from a script file."""
    md = path.read_text(encoding="utf-8")
    scenes = parse(md)

    # Extract video title from common patterns
    title = ""
    for pattern in [
        r"(?i)video title[:\s]+(.+)",
        r"(?i)title[:\s]+(.+)",
        r"^#\s+(.+)",
    ]:
        m = re.search(pattern, md, re.MULTILINE)
        if m:
            title = m.group(1).strip().strip("*_`")
            break

    return scenes, title or "AI Documentary"
