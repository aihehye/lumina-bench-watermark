"""A repeated 64-bit luma stamp with pixel-phase and tile-offset recovery."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2s
from itertools import combinations
from threading import Lock

import numpy as np
from PIL import Image
from scipy import fft, ndimage

ENGINES = ("classical", "trustmark")
BLOCK = 8
TILE = 32  # blocks per axis
DELTA = 52.0
MIN_SIDE = 96
MIN_EMBED_SIDE = BLOCK * TILE

_rng = np.random.default_rng(251709)
_order = _rng.permutation(TILE * TILE)
_pilot = np.zeros(TILE * TILE, dtype=np.float32)
_pilot[_order[:256]] = np.tile([1, -1], 128)
_pilot = _pilot.reshape(TILE, TILE)
_pilot_fft = fft.rfft2(_pilot).conj()
_data = _order[256:].reshape(12, 64)
_polarity = _rng.choice(np.array([-1, 1], dtype=np.float32), (TILE, TILE))
_samples = np.arange(BLOCK, dtype=np.float32) + 0.5
_first = (0.5 * np.cos(np.pi * _samples / BLOCK)).astype(np.float32)
_second = (0.5 * np.cos(2 * np.pi * _samples / BLOCK)).astype(np.float32)
_basis = np.outer(_first, _second) - np.outer(_second, _first)


@dataclass(frozen=True)
class Detection:
    asset_id: str
    confidence: float
    engine: str


def _payload(asset_id: str) -> bytes:
    identifier = bytes.fromhex(asset_id)
    if len(identifier) != 5:
        raise ValueError("Asset IDs must contain 10 hexadecimal characters.")
    return identifier + blake2s(identifier, digest_size=3, person=b"Lumina01").digest()


def _read_payload(payload: bytes) -> str | None:
    asset_id = payload[:5].hex()
    return asset_id if payload == _payload(asset_id) else None


def _luma(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32)


def _aligned_response(luma: np.ndarray) -> np.ndarray:
    rows, columns = (extent // BLOCK for extent in luma.shape)
    blocks = luma[:rows * BLOCK, :columns * BLOCK].reshape(rows, BLOCK, columns, BLOCK)
    return np.einsum("aibj,ij->ab", blocks, _basis)


def _embed_classical(image: Image.Image, asset_id: str) -> Image.Image:
    bits = np.unpackbits(np.frombuffer(_payload(asset_id), dtype=np.uint8))
    pattern = (_pilot < 0).ravel()
    pattern[_data] = bits
    pattern = pattern.reshape(TILE, TILE)
    luma = _luma(image)
    # Give pure white and black fills enough room for both halves of the DCT wave.
    headroom = np.clip(luma, 7, 248) - luma
    coefficients = _aligned_response(luma + headroom)
    rows, columns = coefficients.shape
    y = np.arange(rows) % TILE
    x = np.arange(columns) % TILE
    parity = pattern[np.ix_(y, x)]
    polarity = _polarity[np.ix_(y, x)]
    units = coefficients / DELTA
    # Randomize the sign around integer ties to avoid a repeated visible block motif.
    quantized = 2 * np.floor((units - parity + 1) / 2) + parity
    step = quantized - units
    step = np.where(np.abs(step) > 0.88, polarity - np.sign(step) + step, step)
    changes = (step[:, None, :, None] * (DELTA / 2) * _basis[None, :, None, :])
    pixels = np.array(image.convert("RGBA"))
    rgb = pixels[:rows * BLOCK, :columns * BLOCK, :3]
    offset = changes.reshape(rows * BLOCK, columns * BLOCK) + headroom[:rows * BLOCK, :columns * BLOCK]
    rgb[:] = np.clip(np.rint(rgb + offset[..., None]), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def _fold(grids: np.ndarray) -> np.ndarray:
    rows, columns = grids.shape[-2:]
    pad_rows, pad_columns = (-rows) % TILE, (-columns) % TILE
    padding = [(0, 0)] * (grids.ndim - 2) + [(0, pad_rows), (0, pad_columns)]
    padded = np.pad(grids, padding)
    return padded.reshape(
        *grids.shape[:-2], (rows + pad_rows) // TILE, TILE,
        (columns + pad_columns) // TILE, TILE,
    ).sum(axis=(-4, -2))


def _decode_votes(votes: np.ndarray, sync: float) -> Detection | None:
    packet_votes = votes.ravel()[_data].sum(axis=0)
    total = np.abs(votes.ravel()[_data]).sum()
    if not total or np.abs(packet_votes).sum() / total < 0.34:
        return None
    bits = (packet_votes < 0).astype(np.uint8)
    asset_id = _read_payload(np.packbits(bits).tobytes())
    if asset_id is None:
        weak = np.argsort(np.abs(packet_votes))[:7]
        for count in (1, 2):
            for positions in combinations(weak, count):
                trial = bits.copy()
                trial[list(positions)] ^= 1
                asset_id = _read_payload(np.packbits(trial).tobytes())
                if asset_id is not None:
                    break
            if asset_id is not None:
                break
    if asset_id is None:
        return None
    confidence = float(np.clip((np.abs(packet_votes).sum() / total + sync) / 2, 0, 1))
    return Detection(asset_id, round(confidence, 3), "classical")


def _all_responses(luma: np.ndarray) -> np.ndarray:
    first_x = ndimage.correlate1d(luma, _second, axis=1)
    second_x = ndimage.correlate1d(luma, _first, axis=1)
    first_y = ndimage.correlate1d(first_x, _first, axis=0)
    first_y -= ndimage.correlate1d(second_x, _second, axis=0)
    height, width = luma.shape
    # The center of the even-sized basis is four pixels after each block's origin.
    return first_y[4:height - 3, 4:width - 3]


def _search(luma: np.ndarray) -> Detection | None:
    aligned = np.cos((np.pi / DELTA) * _aligned_response(luma))
    aligned_votes = _fold(aligned)
    aligned_count = _fold(np.ones(aligned.shape, dtype=np.float32))
    sync = float(np.sum(aligned_votes * _pilot) / max(1, np.sum(aligned_count * np.abs(_pilot))))
    if sync > 0.28 and (found := _decode_votes(aligned_votes, sync)):
        return found

    responses = _all_responses(luma)
    rows, columns = (extent // BLOCK for extent in responses.shape)
    windows = responses[:rows * BLOCK, :columns * BLOCK].reshape(rows, BLOCK, columns, BLOCK)
    phases = np.cos((np.pi / DELTA) * windows.transpose(1, 3, 0, 2))
    # Remove each phase's DC bias. Flat unmarked fills give cos(0) == 1.
    centered = phases - phases.mean(axis=(-2, -1), keepdims=True)
    folded = _fold(centered)
    correlation = fft.irfft2(fft.rfft2(folded) * _pilot_fft, s=(TILE, TILE))
    coverage = _fold(np.ones((rows, columns), dtype=np.float32))
    pilot_counts = fft.irfft2(fft.rfft2(coverage) * fft.rfft2(np.abs(_pilot)).conj(), s=(TILE, TILE))
    correlation /= np.maximum(pilot_counts, 32)
    peaks = correlation.ravel()
    top = np.argpartition(peaks, -10)[-10:]
    for candidate in top[np.argsort(peaks[top])[::-1]]:
        sync = float(peaks[candidate])
        if sync < 0.22:
            break
        phase_y, phase_x, offset_y, offset_x = np.unravel_index(candidate, correlation.shape)
        absolute = np.cos((np.pi / DELTA) * responses[phase_y::BLOCK, phase_x::BLOCK])
        votes = np.roll(_fold(absolute), (-offset_y, -offset_x), axis=(0, 1))
        if found := _decode_votes(votes, sync):
            return found
    return None


@lru_cache(maxsize=1)
def _trustmark_model():
    try:
        from trustmark import TrustMark
    except ImportError as error:
        raise ValueError("TrustMark is optional. Run uv sync --extra trustmark or select the classical stamp.") from error
    return TrustMark(verbose=False, model_type="Q", encoding_type=TrustMark.Encoding.BCH_4, loadRemover=False)


_trustmark_lock = Lock()


def _embed_trustmark(image: Image.Image, asset_id: str) -> Image.Image:
    result = image.convert("RGBA")
    secret = "".join(f"{byte:08b}" for byte in _payload(asset_id)) + "0000"
    width, height = result.size
    with _trustmark_lock:
        model = _trustmark_model()
        for y in range(0, height - 255, 256):
            for x in range(0, width - 255, 256):
                box = (x, y, x + 256, y + 256)
                tile = result.crop(box)
                marked = model.encode(tile.convert("RGB"), secret, MODE="binary").convert("RGBA")
                marked.putalpha(tile.getchannel("A"))
                result.paste(marked, (x, y))
    return result


def _extract_trustmark(image: Image.Image) -> Detection | None:
    width, height = image.size
    tile_width, tile_height = min(width, 256), min(height, 256)
    rgb = image.convert("RGB")
    with _trustmark_lock:
        model = _trustmark_model()
        # Try intact tiles first, then windows spaced at one eighth of a tile.
        for stride in (256, 32):
            for y in range(0, height - tile_height + 1, stride):
                for x in range(0, width - tile_width + 1, stride):
                    if stride == 32 and x % 256 == 0 and y % 256 == 0:
                        continue
                    tile = rgb.crop((x, y, x + tile_width, y + tile_height))
                    secret, present, _ = model.decode(tile, MODE="binary")
                    if present and len(secret) >= 64:
                        asset_id = _read_payload(int(secret[:64], 2).to_bytes(8, "big"))
                        if asset_id:
                            return Detection(asset_id, 1.0, "trustmark")
    return None


def embed(image: Image.Image, asset_id: str, engine: str = "classical") -> Image.Image:
    if min(image.size) < MIN_EMBED_SIDE:
        raise ValueError(f"The invisible stamp needs an image at least {MIN_EMBED_SIDE} × {MIN_EMBED_SIDE} pixels.")
    if engine == "classical":
        return _embed_classical(image, asset_id)
    if engine == "trustmark":
        return _embed_trustmark(image, asset_id)
    raise ValueError(f"Unknown stamp engine: {engine}.")


def extract(image: Image.Image, engine: str = "classical") -> Detection | None:
    if min(image.size) < MIN_SIDE:
        return None
    if engine == "trustmark":
        return _extract_trustmark(image)
    if engine != "classical":
        raise ValueError(f"Unknown stamp engine: {engine}.")
    if found := _search(_luma(image)):
        return found
    corrected = image.convert("L").resize(tuple(round(side / 0.75) for side in image.size), Image.Resampling.BICUBIC)
    return _search(np.asarray(corrected, dtype=np.float32))
