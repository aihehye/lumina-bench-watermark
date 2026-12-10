"""Apply fine, polarity-aware engraving while protecting high-contrast strokes."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage


@dataclass(frozen=True)
class InkStrength:
    mesh: float
    glyph: float
    ribbon: float
    canary: float


PRESETS = {
    "clean": InkStrength(3.4, 6, 9, 28),
    "balanced": InkStrength(10.5, 14, 18, 42),
    "fortress": InkStrength(17.0, 23, 28, 62),
}
PATTERNS = ("wave", "hex")


def stroke_guard(luma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    horizontal = ndimage.sobel(luma, axis=1) * 0.125
    vertical = ndimage.sobel(luma, axis=0) * 0.125
    edges = np.hypot(horizontal, vertical)
    return ndimage.maximum_filter(edges, size=5) >= 9, edges


def _mosaic(size: tuple[int, int], label: str, rng: np.random.Generator) -> np.ndarray:
    width, height = size
    tile = Image.new("L", (max(82, len(label) * 7 + 16), 28))
    draw = ImageDraw.Draw(tile)
    font = ImageFont.load_default(size=8)
    draw.text((int(rng.integers(2, 13)), 2), label, fill=235, font=font)
    draw.text((tile.width // 2, 15), "LB", fill=210, font=font)
    draw.line((1, 24, 9, 24), fill=120)
    stamp = np.asarray(tile, dtype=np.float32)
    row = np.arange(height) % tile.height
    column = (np.arange(width)[None, :] + (np.arange(height)[:, None] // tile.height) * 19) % tile.width
    return stamp[row[:, None], column] / 255


def _ribbons(size: tuple[int, int], label: str, rng: np.random.Generator) -> np.ndarray:
    width, height = size
    layer = Image.new("L", size)
    font = ImageFont.load_default(size=10)
    span = max(70, round(font.getlength(label)) + 32)
    for lane in (0.20, 0.43, 0.66, 0.83):
        ribbon = Image.new("L", (width + span * 2, 16))
        draw = ImageDraw.Draw(ribbon)
        for x in range(int(rng.integers(0, span)), ribbon.width, span):
            draw.text((x, 0), label, font=font, fill=250)
            draw.line((x - 18, 8, x - 5, 8), fill=105)
        ribbon = ribbon.rotate(float(rng.uniform(-8, 8)), expand=True, resample=Image.Resampling.BICUBIC)
        layer.paste(ribbon, ((width - ribbon.width) // 2, round(height * lane - ribbon.height / 2)), ribbon)
    return np.asarray(layer, dtype=np.float32) / 255


def _canary(size: tuple[int, int], asset_id: str) -> np.ndarray:
    width, height = size
    strip = Image.new("L", size)
    draw = ImageDraw.Draw(strip)
    y = height - 12
    for x in range(6, max(6, min(106, width - 64)), 3):
        draw.line((x, y + (3 if (x // 3) % 3 else 0), x, y + 7), fill=255)
    draw.text((max(6, width - 58), y - 2), f"LB·{asset_id[-5:].upper()}", fill=255, font=ImageFont.load_default(size=8))
    return np.asarray(strip, dtype=np.float32) / 255


def _hex_mesh(size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    width, height = size
    radius = np.float32(11.0)
    sqrt3 = np.float32(np.sqrt(3.0))
    y, x = np.ogrid[:height, :width]
    x = x.astype(np.float32) + np.float32(rng.uniform(0.0, 19.0))
    y = y.astype(np.float32) + np.float32(rng.uniform(0.0, 19.0))
    qf = (sqrt3 / 3.0 * x - y / 3.0) / radius
    rf = (2.0 / 3.0 * y) / radius
    sf = -qf - rf
    q = np.rint(qf)
    r = np.rint(rf)
    s = np.rint(sf)
    dq = np.abs(q - qf)
    dr = np.abs(r - rf)
    ds = np.abs(s - sf)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = (~fix_q) & (dr > ds)
    q = np.where(fix_q, -r - s, q)
    r = np.where(fix_r, -q - s, r)
    cx = radius * sqrt3 * (q + 0.5 * r)
    cy = radius * 1.5 * r
    dx = x - cx
    dy = y - cy
    apothem = radius * (sqrt3 * 0.5)
    hex_dist = np.maximum(np.abs(dx), np.maximum(np.abs(0.5 * dx + (sqrt3 * 0.5) * dy), np.abs(0.5 * dx - (sqrt3 * 0.5) * dy))) / apothem
    cell_hash = np.sin(q * np.float32(12.9898) + r * np.float32(78.233) + np.float32(rng.uniform(0.0, 6.28))) * np.float32(43758.5453)
    facet = ((cell_hash - np.floor(cell_hash)) - np.float32(0.5)) * np.float32(1.1)
    rim = np.clip((hex_dist - np.float32(0.80)) / np.float32(0.18), 0.0, 1.0)
    return np.clip(facet * np.float32(0.65) + (rim - np.float32(0.25)) * np.float32(0.95), -1.0, 1.0)


def apply_ink(
    image: Image.Image,
    asset_id: str,
    creator: str = "LuminaBench",
    preset: str = "balanced",
    pattern: str = "wave",
) -> Image.Image:
    if pattern not in PATTERNS:
        raise ValueError("Choose a supported ink pattern.")
    strength = PRESETS[preset]
    pixels = np.array(image.convert("RGBA"))
    luma = np.asarray(image.convert("L"), dtype=np.float32)
    protected, edges = stroke_guard(luma)
    polarity = np.where(luma < 128, np.float32(1), np.float32(-1))
    rng = np.random.default_rng(int(asset_id, 16))
    if pattern == "hex":
        mesh = _hex_mesh(image.size, rng)
    else:
        y, x = np.ogrid[:image.height, :image.width]
        x, y = x.astype(np.float32), y.astype(np.float32)
        phase = float(rng.uniform(0, 2 * np.pi))
        mesh = (
            0.63 * np.sin(0.17 * x + 0.000059 * x**2 + 2.5 * np.sin(0.021 * y) + phase)
            + 0.37 * np.cos(0.23 * y + 0.000072 * x * y + phase)
        )
    fill = np.clip(1 - ndimage.uniform_filter(edges, size=9) / 10, 0, 1)
    label = creator.strip().lstrip("@")[:24] or "LuminaBench"
    glyphs = _mosaic(image.size, label.upper(), rng)
    ribbons = _ribbons(image.size, f"@{label}", rng)
    canary = _canary(image.size, asset_id)
    changes = (mesh * strength.mesh + polarity * (glyphs * strength.glyph + ribbons * strength.ribbon)) * fill
    changes += polarity * canary * strength.canary
    changes[protected | (pixels[..., 3] < 128)] = 0
    pixels[..., :3] = np.clip(np.rint(pixels[..., :3] + changes[..., None]), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)
