"""Cinematic prompt engineering — style templates, motion logic, negative prompts."""

from __future__ import annotations
import re

# ── negative prompt (universal) ───────────────────────────────────────────────
NEGATIVE = (
    "text, watermark, logo, caption, subtitle, label, title, "
    "low quality, blurry, grainy, noisy, overexposed, underexposed, "
    "ugly, distorted, deformed, extra limbs, duplicate, static, frozen, "
    "flickering, jittery, jump cut, color banding, compression artifacts, "
    "cartoon, anime, illustration, painting, drawing, sketch"
)

# ── cinematic style prefix (appended to every prompt) ────────────────────────
CINEMATIC_PREFIX = (
    "cinematic documentary, 4K UHD, photorealistic, professional cinematography, "
    "shallow depth of field, volumetric lighting, color graded, "
    "smooth camera motion, stable composition"
)

# ── category-specific style enhancers ────────────────────────────────────────
CATEGORY_STYLES = {
    "science":    "scientific visualization, laboratory environment, microscopic detail, NASA-grade visuals",
    "climate":    "environmental documentary, aerial drone footage, time-lapse atmosphere, golden hour",
    "economy":    "financial data visualization, urban cityscape, corporate architecture, blue tones",
    "technology": "futuristic interface, server room, glowing circuits, dark high-tech environment",
    "education":  "clean bright classroom aesthetic, infographic overlay, minimal design, soft lighting",
    "politics":   "governmental architecture, documentary journalism style, muted tones, gravitas",
    "war":        "documentary photojournalism, harsh contrast, desaturated, heavy atmosphere",
    "finance":    "stock exchange floor, digital data streams, glass towers, blue neon city",
    "space":      "interstellar vista, NASA imagery, cosmic scale, deep black, star field",
    "health":     "medical environment, clean white, scientific precision, macro biology",
}

# ── motion templates ──────────────────────────────────────────────────────────
MOTION_TEMPLATES = {
    "slow_push":    "slow cinematic push-in, subtle forward motion",
    "drone":        "aerial drone shot, slow rise, wide establishing shot",
    "dolly_zoom":   "dolly zoom effect, dramatic perspective shift",
    "handheld":     "handheld documentary camera, slight natural movement",
    "parallax":     "subtle parallax motion, layered depth",
    "pan":          "slow pan across scene, steady motion",
    "tilt_up":      "slow tilt upward, reveal motion",
    "static":       "locked-off tripod shot, perfectly still camera",
    "orbit":        "slow orbital camera movement around subject",
    "atmospheric":  "atmospheric floating motion, environmental particles",
}


def build(
    visual_prompt: str,
    category: str = "education",
    motion: str = "slow_push",
) -> str:
    """
    Compose a production-quality T2V prompt from components.
    Returns (positive_prompt, negative_prompt).
    """
    style   = CATEGORY_STYLES.get(category, CATEGORY_STYLES["education"])
    mv      = MOTION_TEMPLATES.get(motion, MOTION_TEMPLATES["slow_push"])
    base    = visual_prompt.strip().rstrip(".")

    positive = f"{CINEMATIC_PREFIX}, {style}, {mv}, {base}"
    # Collapse repeated commas / whitespace
    positive = re.sub(r"\s*,\s*,+", ", ", positive).strip(", ")
    return positive, NEGATIVE


def infer_motion(narration: str) -> str:
    """Heuristically pick a motion style from narration keywords."""
    n = narration.lower()
    if any(w in n for w in ["global", "world", "earth", "planet", "overview"]):
        return "drone"
    if any(w in n for w in ["reveal", "discover", "suddenly", "dramatic"]):
        return "dolly_zoom"
    if any(w in n for w in ["rise", "increase", "grow", "soar", "climb"]):
        return "tilt_up"
    if any(w in n for w in ["pan", "across", "wide", "landscape"]):
        return "pan"
    if any(w in n for w in ["detail", "close", "focus", "zoom"]):
        return "slow_push"
    return "slow_push"


def infer_category(narration: str) -> str:
    """Heuristically pick a category from narration keywords."""
    n = narration.lower()
    kw_map = {
        "climate":    ["climate", "warming", "carbon", "emission", "atmosphere", "weather"],
        "economy":    ["economy", "gdp", "market", "inflation", "trade", "economic"],
        "science":    ["science", "research", "study", "experiment", "physics", "chemistry"],
        "technology": ["technology", "ai", "software", "digital", "computer", "algorithm"],
        "space":      ["space", "galaxy", "universe", "planet", "star", "nasa", "orbit"],
        "health":     ["health", "disease", "medical", "body", "virus", "vaccine"],
        "finance":    ["stock", "finance", "investment", "bank", "crypto", "wall street"],
        "war":        ["war", "conflict", "military", "battle", "army", "weapon"],
        "politics":   ["government", "election", "policy", "senate", "president", "law"],
    }
    for cat, keywords in kw_map.items():
        if any(kw in n for kw in keywords):
            return cat
    return "education"
