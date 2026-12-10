"""Generate benchmark artwork and measure exact stamp recovery after repost edits."""

from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .gpu_shield import apply_anti_ai
from .ink_shield import apply_ink
from .packaging import BORDER
from .protect import Options, read_image, render
from .watermark import extract


@dataclass(frozen=True)
class AttackResult:
    name: str
    passed: bool
    asset_id: str | None
    confidence: float
    verify_ms: float


def sample_image(index: int = 0) -> Image.Image:
    """Deterministic, labeled synthetic data across chart and table layouts."""
    width = (1280, 1200, 1152, 1440)[index % 4]
    height = (900, 1080, 832, 960, 760)[index % 5]
    dark = index % 2 == 0
    background, panel, line, text, muted, accent = (
        ("#101623", "#171f2e", "#303d50", "#e9eef8", "#a5b2c7", "#83d8c4") if dark else
        ("#f5f5f0", "#ffffff", "#d8dfdb", "#1d2b31", "#4a6365", "#176e5c")
    )
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(59001 + index)
    pad = round(width * 0.055)
    right = width - pad
    fonts = {size: ImageFont.load_default(size=size) for size in (20, 22, 26, 30, 35, 48, 63)}

    def label(x, y, value, size, fill=text, anchor=None):
        draw.text((x, y), value, font=fonts[size], fill=fill, anchor=anchor)

    draw.line((pad, 58, pad + 23, 42, pad + 45, 58), fill=accent, width=3)
    draw.line((pad, 69, pad + 23, 53, pad + 45, 69), fill=accent, width=3)
    label(pad + 58, 42, "LuminaBench", 26)
    label(right, 47, f"Sample report  /  {index + 1:02}", 22, muted, "ra")
    draw.line((pad, 95, right, 95), fill=line, width=2)
    title = ("Vision model accuracy", "Screenshot reading", "Chart reading accuracy", "Text recognition")[index % 4]
    label(pad, 127, title, 63)
    label(pad, 212, "Exact answer rate across 500 benchmark prompts", 26, muted)

    panel_y = 281
    panel_bottom = height - 80
    draw.rounded_rectangle((pad, panel_y, right, panel_bottom), radius=23, fill=panel, outline=line, width=2)
    label(pad + 30, panel_y + 24, "Model", 22, muted)
    label(right - 32, panel_y + 24, "Accuracy", 22, muted, "ra")
    models = ("Aurora Vision", "Atlas 3.2", "Prism Large", "Nova Mini", "Orchid Base")
    scores = np.array([94.2, 89.6, 82.7, 77.3, 69.9])
    if index:
        scores += rng.uniform(-3.6, 3.6, len(scores))
    row_height = (panel_bottom - panel_y - 78) // len(models)
    for row, (model, score) in enumerate(zip(models, scores)):
        top = panel_y + 62 + row * row_height
        center = top + row_height // 2
        draw.line((pad + 30, top, right - 30, top), fill=line)
        label(pad + 30, center, model, 30, anchor="lm")
        label(right - 32, center, f"{score:.1f}%", 35, accent if row == 0 else text, "rm")
        if index % 4 in (0, 3):
            start, stop = pad + 305, right - 148
            bar = start + round((stop - start) * score / 100)
            draw.rounded_rectangle((start, center - 7, stop, center + 7), radius=7, fill=line)
            draw.rounded_rectangle((start, center - 7, bar, center + 7), radius=7, fill=accent)
        else:
            label(right - 185, center, f"{round(score * 5)} / 500", 22, muted, "rm")
    label(pad, height - 51, "Synthetic benchmark data", 20, muted)
    label(right, height - 51, "luminabench", 20, muted, "ra")
    return image


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    rgba = image.convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (24, 29, 38, 255))
    canvas.alpha_composite(rgba)
    buffer = BytesIO()
    canvas.convert("RGB").save(buffer, format="JPEG", quality=quality, subsampling=2)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB")


def crop_area(image: Image.Image, retained: float, rng: np.random.Generator) -> Image.Image:
    width, height = image.size
    target_w, target_h = max(1, round(width * retained**0.5)), max(1, round(height * retained**0.5))
    x = int(rng.integers(0, width - target_w + 1))
    y = int(rng.integers(0, height - target_h + 1))
    return image.crop((x, y, x + target_w, y + target_h))


def _erase_corner(image: Image.Image) -> Image.Image:
    width, height = (max(1, round(side * 0.15**0.5)) for side in image.size)
    clone = image.copy().convert("RGB")
    clone.paste((118, 118, 118), (0, 0, width, height))
    return clone


def _scraper_exposes_border(image: Image.Image) -> bool:
    if min(image.size) < BORDER * 2 + 1:
        return False
    alpha = np.asarray(image.convert("RGBA"))[..., 3]
    rgb = np.asarray(image.convert("RGB"))
    return bool(
        not alpha[:BORDER].any() and not alpha[-BORDER:].any()
        and not alpha[:, :BORDER].any() and not alpha[:, -BORDER:].any()
        and len(np.unique(rgb[:16, :BORDER].reshape(-1, 3), axis=0)) > 2
    )


def attack_suite(
    image: Image.Image, asset_id: str | None, *, seed: int = 42,
    engine: str = "classical", quick: bool = False,
) -> list[AttackResult]:
    rng = np.random.default_rng(seed)
    cropped = crop_area(image, 0.50, rng)
    resized = tuple(max(1, round(side * 0.75)) for side in image.size)
    cases = {
        "JPEG Q70": lambda: jpeg(image, 70),
        "50% crop + JPEG Q70": lambda: jpeg(cropped, 70),
        "0.75× resize": lambda: image.resize(resized, Image.Resampling.LANCZOS),
        "15% corner erase": lambda: _erase_corner(image),
    }
    if not quick:
        cases = {
            "Clean PNG": lambda: image, "JPEG Q90": lambda: jpeg(image, 90),
            **cases, "JPEG Q50": lambda: jpeg(image, 50), "50% crop": lambda: cropped,
            "70% crop": lambda: crop_area(image, 0.30, rng), "Naive RGB alpha strip": lambda: image.convert("RGB"),
        }
    results = []
    for name, transform in cases.items():
        attacked = transform()
        start = perf_counter()
        found = extract(attacked, engine)
        elapsed = (perf_counter() - start) * 1000
        detected = found.asset_id if found else None
        results.append(AttackResult(name, asset_id is not None and detected == asset_id, detected, found.confidence if found else 0, elapsed))
    results.append(AttackResult("Scraper border trap", _scraper_exposes_border(image), None, 0, 0))
    return results


def benchmark(samples: int = 8) -> dict:
    timings = []
    decode_timings = []
    fast_timings = []
    counts: dict[str, int] = {}
    for index in range(samples):
        original = sample_image(index)
        asset_id = f"{0xac7b3501ea + index * 28433:010x}"
        start = perf_counter()
        exported = render(original, asset_id, Options(border_poison=True))
        timings.append((perf_counter() - start) * 1000)
        inked = apply_ink(original, asset_id)
        start = perf_counter()
        apply_anti_ai(inked, asset_id)
        fast_timings.append((perf_counter() - start) * 1000)
        for result in attack_suite(read_image(exported.png), asset_id, seed=8151 + index):
            counts[result.name] = counts.get(result.name, 0) + int(result.passed)
            if result.verify_ms:
                decode_timings.append(result.verify_ms)
        start = perf_counter()
        found = extract(original)
        decode_timings.append((perf_counter() - start) * 1000)
        counts["Unmarked correctly rejected"] = counts.get("Unmarked correctly rejected", 0) + int(found is None)
    return {
        "samples": samples, "passes": counts,
        "protect_p95_ms": float(np.percentile(timings, 95)),
        "verify_p95_ms": float(np.percentile(decode_timings, 95)),
        "fast_p95_ms": float(np.percentile(fast_timings, 95)),
    }


def write_examples(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    image = sample_image()
    image.save(directory / "sample_original.png")
    protected = render(image, "ac7b3501ea", Options())
    (directory / "sample_protected.png").write_bytes(protected.png)


def attack_json(results: list[AttackResult]) -> list[dict]:
    return [asdict(result) for result in results]
