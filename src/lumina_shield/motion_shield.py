"""Make a seamless, silent two-second 60 fps loop from a protected image."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 60
SECONDS = 2
MOTION_MODES = ("shimmer", "ghost")


def _ffmpeg() -> str:
    if binary := shutil.which("ffmpeg"):
        return binary
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise ValueError("MP4 export needs FFmpeg. Run uv sync --extra motion or add FFmpeg to PATH.") from error


def _ghost_pair(pixels: np.ndarray, asset_id: str, creator: str = "LuminaBench") -> tuple[np.ndarray, np.ndarray]:
    """Split an image into two complementary frames that average cleanly at 60 fps."""
    height, width, _ = pixels.shape
    rng = np.random.default_rng(int(asset_id, 16))
    # Map RGB into [70, 186] so +-66 complementary noise never clips (exact cancellation).
    mid = 70.0 + pixels * (116.0 / 255.0)
    # 4x4 block noise survives H.264 4:2:0 encoding cleanly while scrambling single frames.
    block = 4
    bh = (height + block - 1) // block
    bw = (width + block - 1) // block
    coarse = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(bh, bw))
    noise = np.repeat(np.repeat(coarse, block, axis=0), block, axis=1)[:height, :width]
    # Overlay bold diagonal creator text into the alternating scramble mask.
    stamp = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(stamp)
    font = ImageFont.load_default(size=36)
    label = f"{creator.upper()}  •  ORIGINAL"
    for y in range(-height, height * 2, 110):
        for x in range(-width, width * 2, 340):
            draw.text((x, y), label, fill=255, font=font)
    stamp = stamp.rotate(24, resample=Image.Resampling.BILINEAR)
    text_mask = (np.asarray(stamp, dtype=np.float32) / 255.0) * 2.0 - 1.0
    scramble = np.clip(noise * 0.65 + text_mask * 0.55, -1.0, 1.0) * np.float32(66.0)
    even = np.clip(np.rint(mid + scramble[..., None]), 0, 255).astype(np.uint8)
    odd = np.clip(np.rint(mid - scramble[..., None]), 0, 255).astype(np.uint8)
    return even, odd


def export_motion(
    image: Image.Image,
    output: Path,
    asset_id: str,
    mode: str = "shimmer",
    creator: str = "LuminaBench",
) -> None:
    if mode not in MOTION_MODES:
        raise ValueError("Choose a supported motion mode (shimmer or ghost).")
    executable = _ffmpeg()
    frame_size = tuple(side - side % 2 for side in image.size)
    if min(frame_size) < 2:
        raise ValueError("MP4 export needs an image at least 2 × 2 pixels.")
    rgba = image.convert("RGBA").crop((0, 0, *frame_size))
    base = Image.new("RGBA", frame_size, (18, 22, 30, 255))
    base.alpha_composite(rgba)
    pixels = np.asarray(base.convert("RGB"), dtype=np.float32)
    opaque = np.asarray(rgba.getchannel("A")) > 0
    y, x = np.ogrid[:frame_size[1], :frame_size[0]]
    phase = (np.pi / 9 * (x + y * 0.44) + int(asset_id[-4:], 16) / 512).astype(np.float32)
    amplitude = (np.mean(pixels, axis=2) < 128).astype(np.float32) * 2 - 1
    amplitude *= opaque * 5
    ghost_frames = _ghost_pair(pixels, asset_id, creator) if mode == "ghost" else None
    output = Path(output)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / "loop.mp4"
        command = [
            executable, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s:v", f"{frame_size[0]}x{frame_size[1]}", "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v",
            "libx264", "-preset", "fast", "-crf", "14" if mode == "ghost" else "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
        ]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with (Path(directory) / "ffmpeg.log").open("w+b") as log:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log, creationflags=flags) as encoder:
                try:
                    for number in range(FPS * SECONDS):
                        if ghost_frames is not None:
                            frame = ghost_frames[number % 2]
                        else:
                            wave = np.maximum(0, np.cos(phase - 2 * np.pi * number / (FPS * SECONDS))) ** 2
                            frame = np.clip(pixels + (amplitude * wave)[..., None], 0, 255).astype(np.uint8)
                        encoder.stdin.write(frame.tobytes())
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass
                if encoder.wait() != 0:
                    log.seek(0)
                    details = log.read().decode(errors="replace").strip()
                    raise ValueError(f"FFmpeg could not export the loop. {details}")
        temporary.replace(output)
