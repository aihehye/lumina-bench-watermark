"""Shared image protection pipeline for the CLI, studio, and benchmark."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import secrets

from PIL import Image, ImageOps, UnidentifiedImageError

from .gpu_shield import apply_anti_ai, MODES
from .ink_shield import apply_ink, PATTERNS, PRESETS
from .packaging import package, Packaged
from .provenance import register
from .watermark import embed, ENGINES

MAX_UPLOAD = 32 * 1024 * 1024
MAX_PIXELS = 24_000_000


@dataclass(frozen=True)
class Options:
    creator: str = "LuminaBench"
    preset: str = "balanced"
    engine: str = "classical"
    stamp: bool = True
    ink: bool = True
    x_lock: bool = True
    border_poison: bool = False
    anti_ai: str = "fast"
    canonical_url: str | None = None
    pattern: str = "wave"


@dataclass(frozen=True)
class Protected:
    asset_id: str
    packaged: Packaged
    record: dict | None = None


def read_image(data: bytes) -> Image.Image:
    if len(data) > MAX_UPLOAD:
        raise ValueError("Choose an image under 32 MiB.")
    try:
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Choose an image under 24 megapixels.")
            return ImageOps.exif_transpose(source).convert("RGBA")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
        raise ValueError("Choose a readable image file such as PNG, JPEG, or WebP.") from error


def render(image: Image.Image, asset_id: str, options: Options) -> Packaged:
    if options.preset not in PRESETS or options.pattern not in PATTERNS or options.engine not in ENGINES or options.anti_ai not in MODES:
        raise ValueError("Choose a supported preset, pattern, stamp engine, and Anti-AI mode.")
    if options.ink:
        image = apply_ink(image, asset_id, options.creator, options.preset, options.pattern)
    image = apply_anti_ai(image, asset_id, options.anti_ai)
    if options.stamp:
        image = embed(image, asset_id, options.engine)
    return package(image, options.x_lock, options.border_poison)


def protect(source: bytes, options: Options = Options(), registry: Path | None = None) -> Protected:
    creator = options.creator.strip()
    if not creator or len(creator) > 100:
        raise ValueError("Enter a creator name between 1 and 100 characters.")
    asset_id = secrets.token_hex(5)
    packaged = render(read_image(source), asset_id, options)
    record = None
    if options.stamp:
        record = register(asset_id, creator, source, packaged.png, options.preset, options.engine, options.canonical_url, registry)
    return Protected(asset_id, packaged, record)
