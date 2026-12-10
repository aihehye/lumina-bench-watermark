"""Fast, local texture perturbation and an optional CUDA encoder lab."""

from dataclasses import dataclass
from threading import Lock

import numpy as np
from PIL import Image
from scipy import ndimage

from .ink_shield import stroke_guard

MODES = ("none", "fast", "gpu")
_gpu_lock = Lock()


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
) -> Image.Image:
    if mode == "none":
        return image
    if mode == "fast":
        return _fast(image, asset_id)
    if mode == "gpu":
        with _gpu_lock:
            return _gpu(image, asset_id, encoders, steps)
    raise ValueError(f"Unknown Anti-AI mode: {mode}.")
