"""Export PNG with optional near-transparent pixel and scraper-visible RGB."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BORDER = 8
FIVE_MB = 5_000_000


@dataclass(frozen=True)
class Packaged:
    png: bytes
    size_bytes: int
    exceeds_5mb: bool
    lock_pixel: tuple[int, int] | None


def _scraper_border(image: Image.Image) -> Image.Image:
    width, height = (side + BORDER * 2 for side in image.size)
    y, x = np.ogrid[:height, :width]
    checker = ((x // 4 + y // 4) % 2).astype(bool)
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    pixels[..., :3] = np.where(checker[..., None], [245, 28, 174], [11, 242, 97])
    result = Image.fromarray(pixels)
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=8)
    for x_position in range(0, width, 120):
        for y_position in (0, height - BORDER):
            draw.rectangle((x_position, y_position, x_position + 111, y_position + BORDER - 1), fill=(0, 0, 0, 0))
            draw.text((x_position + 1, y_position - 2), "LUMINABENCH PROTECTED", fill=(255, 255, 255, 0), font=font)
    result.paste(image, (BORDER, BORDER))
    return result


def package(image: Image.Image, x_lossless_lock: bool = True, border_poison: bool = False) -> Packaged:
    result = image.convert("RGBA")
    if border_poison:
        result = _scraper_border(result)
    lock_pixel = None
    if x_lossless_lock:
        origin = BORDER if border_poison else 0
        if result.getpixel((origin, origin))[3] in (254, 255):
            lock_pixel = (origin, origin)
        else:
            opaque = np.flatnonzero(np.asarray(result.getchannel("A")).ravel() == 255)
            if opaque.size:
                row, column = divmod(int(opaque[0]), result.width)
                lock_pixel = (column, row)
        if lock_pixel is not None:
            result.putpixel(lock_pixel, (*result.getpixel(lock_pixel)[:3], 254))
    if not (x_lossless_lock or border_poison) and result.getchannel("A").getextrema() == (255, 255):
        result = result.convert("RGB")
    stream = BytesIO()
    result.save(stream, format="PNG", compress_level=3)
    data = stream.getvalue()
    return Packaged(data, len(data), len(data) > FIVE_MB, lock_pixel)
