"""Fast, local texture perturbation, trained LuminaCloakNet inference, and an optional CUDA encoder lab."""

from dataclasses import dataclass
import os
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image
from scipy import ndimage

from .ink_shield import stroke_guard

MODES = ("none", "fast", "cloak", "gpu")
DEFAULT_CLOAK_PATH = Path(__file__).resolve().parents[2] / "runs" / "best_cloak.pt"
_gpu_lock = Lock()
_cloak_cache: dict[tuple[str, int, str], object] = {}


def _texture_mask(image: Image.Image) -> np.ndarray:
    luma = np.asarray(image.convert("L"), dtype=np.float32)
    guard, edges = stroke_guard(luma)
    highpass = luma - ndimage.gaussian_filter(luma, 1.4)
    activity = ndimage.uniform_filter(np.abs(highpass), 5)
    halo = ndimage.maximum_filter(edges, size=9)
    mask = np.clip((activity - 0.35) / 3, 0, 1)
    mask = np.maximum(mask, 0.18 * np.clip((halo - 10) / 40, 0, 1))
    mask[guard | (np.asarray(image.convert("RGBA"))[..., 3] < 128)] = 0
    return mask


def _fast(image: Image.Image, asset_id: str) -> Image.Image:
    pixels = np.array(image.convert("RGBA"))
    rng = np.random.default_rng(int(asset_id, 16))
    noise = rng.standard_normal(pixels.shape[:2], dtype=np.float32)
    band = ndimage.gaussian_filter(noise, 0.55) - ndimage.gaussian_filter(noise, 1.35)
    change = 3 * _texture_mask(image) * np.clip(band / 0.35, -1, 1)
    color = np.array([1.12, 0.95, 0.88], dtype=np.float32)
    pixels[..., :3] = np.clip(np.rint(pixels[..., :3] + change[..., None] * color), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def _get_cloak_net_class():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as error:
        raise ValueError("Cloak mode requires PyTorch. Install torch or run uv sync --extra gpu.") from error

    class ResBlock(nn.Module):
        def __init__(self, ch: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.GroupNorm(8, ch), nn.SiLU(inplace=True),
                nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.GroupNorm(8, ch),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.silu(x + self.net(x))

    class LuminaCloakNet(nn.Module):
        def __init__(self, base: int = 48, eps_max: float = 11.0 / 255.0):
            super().__init__()
            self.eps_max = eps_max
            self.stem = nn.Sequential(nn.Conv2d(3, base, 3, padding=1), nn.SiLU(inplace=True))
            self.enc1 = ResBlock(base)
            self.down1 = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)
            self.enc2 = ResBlock(base * 2)
            self.down2 = nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1)
            self.mid = nn.Sequential(ResBlock(base * 4), ResBlock(base * 4))
            self.up2 = nn.Conv2d(base * 4 + base * 2, base * 2, 3, padding=1)
            self.dec2 = ResBlock(base * 2)
            self.up1 = nn.Conv2d(base * 2 + base, base, 3, padding=1)
            self.dec1 = ResBlock(base)
            self.head_fine = nn.Conv2d(base, 3, 3, padding=1)
            self.head_mid = nn.Conv2d(base * 2, 3, 3, padding=1)
            for head in (self.head_fine, self.head_mid):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        @staticmethod
        def perceptual_mask(x: torch.Tensor) -> torch.Tensor:
            luma = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            mean = F.avg_pool2d(luma, kernel_size=5, stride=1, padding=2)
            std = torch.sqrt(F.avg_pool2d((luma - mean) ** 2, kernel_size=5, stride=1, padding=2) + 1e-6)
            return torch.clamp(0.25 + 6.0 * std, 0.25, 1.0)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            _, _, h, w = x.shape
            ph, pw = (4 - h % 4) % 4, (4 - w % 4) % 4
            xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
            s1 = self.enc1(self.stem(xp))
            s2 = self.enc2(F.silu(self.down1(s1)))
            m = self.mid(F.silu(self.down2(s2)))
            u2 = self.dec2(F.silu(self.up2(torch.cat([F.interpolate(m, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))))
            u1 = self.dec1(F.silu(self.up1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))))
            raw = (0.35 * self.head_fine(u1) + 0.65 * F.interpolate(self.head_mid(u2), size=u1.shape[-2:], mode="bicubic", align_corners=False))[..., :h, :w]
            delta = self.eps_max * self.perceptual_mask(x) * torch.tanh(raw)
            return torch.clamp(x + delta, 0.0, 1.0), delta

    return LuminaCloakNet


def __getattr__(name: str):
    if name == "LuminaCloakNet":
        return _get_cloak_net_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def resolve_cloak_path(checkpoint: Path | str | None = None) -> Path:
    if checkpoint is not None:
        path = Path(checkpoint).expanduser()
    elif env_path := os.environ.get("LUMINA_SHIELD_CLOAK_WEIGHTS"):
        path = Path(env_path).expanduser()
    elif (cwd_path := Path.cwd() / "runs" / "best_cloak.pt").is_file():
        path = cwd_path
    else:
        path = DEFAULT_CLOAK_PATH
    if not path.is_file():
        raise ValueError(f"Trained cloak weights not found at {path}. Train or place best_cloak.pt in runs/.")
    return path.resolve()


def _load_cloak_model(checkpoint: Path, device):
    import torch

    key = (str(checkpoint), checkpoint.stat().st_mtime_ns, str(device))
    cached = _cloak_cache.get(key)
    if cached is not None:
        return cached
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    weights = state["cloak"] if isinstance(state, dict) and "cloak" in state else state
    eps_max = float(state.get("eps_max", 11.0 / 255.0)) if isinstance(state, dict) else 11.0 / 255.0
    cloak_cls = _get_cloak_net_class()
    model = cloak_cls(base=48, eps_max=eps_max).to(device).eval()
    model.load_state_dict(weights, strict=True)
    _cloak_cache.clear()
    _cloak_cache[key] = model
    return model


def apply_cloak(image: Image.Image, checkpoint: Path | str | None = None) -> Image.Image:
    """Apply trained LuminaCloakNet perturbation on CUDA (if available) or CPU."""
    try:
        import torch
    except ImportError as error:
        raise ValueError("Cloak mode requires PyTorch. Install torch or run uv sync --extra gpu.") from error

    path = resolve_cloak_path(checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rgba = np.array(image.convert("RGBA"))
    rgb = rgba[..., :3].astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device)
    with _gpu_lock:
        model = _load_cloak_model(path, device)
        with torch.inference_mode():
            cloaked, _ = model(tensor)
    rgba[..., :3] = (cloaked[0].permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
    return Image.fromarray(rgba)


@dataclass(frozen=True)
class Encoder:
    kind: str
    model_id: str
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


_ENCODERS = {
    "clip": Encoder("CLIPVisionModel", "openai/clip-vit-base-patch32", (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)),
    "siglip": Encoder("SiglipVisionModel", "google/siglip-base-patch16-224", (0.5,) * 3, (0.5,) * 3),
    "dinov2": Encoder("Dinov2Model", "facebook/dinov2-small", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "vae": Encoder("AutoencoderKL", "stabilityai/sd-vae-ft-mse", (0.5,) * 3, (0.5,) * 3),
}


def _jpeg_surrogate(value, torch, step: float):
    """Differentiable block quantization with a straight-through rounding gradient."""
    height, width = value.shape[-2:]
    basis_index = torch.arange(8, device=value.device, dtype=value.dtype)
    basis = torch.cos(torch.pi / 8 * basis_index[:, None] * (basis_index[None, :] + 0.5)) * 0.5
    basis[0] *= 2 ** -0.5
    blocks = (value - 0.5).unfold(2, 8, 8).unfold(3, 8, 8)
    coefficients = basis @ blocks @ basis.T
    steps = step * (1 + (basis_index[:, None] + basis_index[None, :]) / 5)
    scaled = coefficients / steps
    quantized = scaled + (scaled.round() - scaled).detach()
    restored = basis.T @ (quantized * steps) @ basis
    return (restored.permute(0, 1, 2, 4, 3, 5).reshape(1, 3, height, width) + 0.5).clamp(0, 1)


def _gpu(image: Image.Image, asset_id: str, encoders: tuple[str, ...], steps: int) -> Image.Image:
    try:
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("GPU mode needs a CUDA-enabled PyTorch build and a GPU with bfloat16 support. Try Fast mode on this machine.")
        import torch.nn.functional as functional
        import transformers
        import diffusers
    except ImportError as error:
        raise ValueError("The GPU lab is optional. Run uv sync --extra gpu to install it.") from error
    if not encoders or set(encoders).difference(_ENCODERS) or steps < 1:
        raise ValueError("Choose one or more of clip, siglip, dinov2 and vae, with at least one step.")

    rgba = np.array(image.convert("RGBA"))
    device = torch.device("cuda")
    source = torch.tensor(rgba[..., :3], device=device, dtype=torch.float32).permute(2, 0, 1)[None] / 255
    mask = torch.tensor(_texture_mask(image), device=device)[None, None]
    generator = torch.Generator(device=device).manual_seed(int(asset_id, 16))
    delta = torch.randn(source.shape, device=device, generator=generator) / 255
    bound = 5 / 255
    chroma = source.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]

    def band_limited(noise):
        smooth = functional.avg_pool2d(noise, 3, stride=1, padding=1, count_include_pad=False)
        band = 0.65 * (noise - smooth) + 0.35 * (smooth - functional.avg_pool2d(
            smooth, 5, stride=1, padding=2, count_include_pad=False,
        ))
        luminance = (band * chroma).sum(dim=1, keepdim=True)
        return (0.72 * luminance + 0.28 * band).clamp(-bound, bound) * mask

    for name in encoders:
        spec = _ENCODERS[name]
        module = diffusers if name == "vae" else transformers
        try:
            model = getattr(module, spec.kind).from_pretrained(spec.model_id, torch_dtype=torch.bfloat16)
            model = model.to(device).eval().requires_grad_(False)
        except (OSError, RuntimeError, ImportError) as error:
            raise ValueError(f"Could not load {name}. Check CUDA memory and access to {spec.model_id}.") from error
        mean = source.new_tensor(spec.mean)[None, :, None, None]
        std = source.new_tensor(spec.std)[None, :, None, None]

        def feature(value, size, quantization):
            resized = functional.interpolate(value, (size, size), mode="bilinear", align_corners=False, antialias=True)
            decoded = _jpeg_surrogate(resized, torch, quantization)
            if size != 224:
                decoded = functional.interpolate(decoded, (224, 224), mode="bilinear", align_corners=False)
            inputs = ((decoded - mean) / std).to(torch.bfloat16)
            representation = model.encode(inputs).latent_dist.mean if name == "vae" else model(inputs).last_hidden_state
            return functional.normalize(representation.float().flatten(1), dim=-1)

        for step in range(steps):
            delta.requires_grad_()
            size = (224, 192, 256)[step % 3]
            quantization = (0.025, 0.045, 0.035)[step % 3]
            with torch.no_grad():
                original = feature(source, size, quantization)
            modified = feature((source + band_limited(delta)).clamp(0, 1), size, quantization)
            distance = (modified - original).square().sum()
            gradient, = torch.autograd.grad(distance, delta)
            delta = (delta.detach() + (2 / 255) * gradient.sign()).clamp(-bound, bound)
        del model
        torch.cuda.empty_cache()

    protected = (source + band_limited(delta)).clamp(0, 1)
    rgba[..., :3] = (protected[0].permute(1, 2, 0) * 255).round().to(torch.uint8).cpu().numpy()
    return Image.fromarray(rgba)


def apply_anti_ai(
    image: Image.Image, asset_id: str, mode: str = "fast", *,
    encoders: tuple[str, ...] = ("clip", "siglip", "dinov2", "vae"), steps: int = 4,
    cloak_path: Path | str | None = None,
) -> Image.Image:
    if mode == "none":
        return image
    if mode == "fast":
        return _fast(image, asset_id)
    if mode == "cloak":
        return apply_cloak(image, cloak_path)
    if mode == "gpu":
        with _gpu_lock:
            return _gpu(image, asset_id, encoders, steps)
    raise ValueError(f"Unknown Anti-AI mode: {mode}.")
