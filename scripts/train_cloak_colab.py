"""Headless overnight L4 training script for Google Colab CLI (`colab run` / `colab exec`).

Trains `LuminaCloakNet` on a wide mix of real-world photos (people, everyday scenes),
charts, synthetic LuminaBench screenshots, and optional custom images against 5 frozen
AI vision & diffusion-editor encoders after simulated X/Twitter JPEG + resize + shift.

Usage on Colab L4 (auto-releases VM when finished):
    colab run --gpu L4 -s lumina-l4 scripts/train_cloak_colab.py -- --hours 8
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time


def ensure_deps() -> None:
    needed = ["transformers", "diffusers", "accelerate", "datasets", "lpips", "PIL"]
    missing = []
    for mod in needed:
        try:
            __import__(mod)
        except ImportError:
            missing.append("pillow" if mod == "PIL" else mod)
    if missing:
        print(f"[setup] Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *missing])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LuminaCloakNet overnight on Colab L4.")
    parser.add_argument("--hours", type=float, default=8.0, help="Maximum training duration in hours.")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional hard step cap (0 = time-limited).")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/lumina-run"), help="Output directory on VM.")
    parser.add_argument("--custom-dir", type=Path, default=Path("/content/custom_images"), help="Optional custom image folder.")
    parser.add_argument("--target-psnr", type=float, default=36.5, help="Human quality floor in dB.")
    parser.add_argument("--target-lpips", type=float, default=0.045, help="Human LPIPS ceiling.")
    parser.add_argument("--eps", type=float, default=11.0 / 255.0, help="Hard pixel delta cap.")
    parser.add_argument("--img-size", type=int, default=384, help="Training crop size.")
    args = parser.parse_args()

    ensure_deps()

    import lpips
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from diffusers import AutoencoderKL
    from transformers import AutoModel, CLIPVisionModel, SiglipVisionModel

    assert torch.cuda.is_available(), "No CUDA GPU detected! Launch with --gpu L4 (or A100/T4)."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    batch_size = 8 if vram_gb >= 35 else (4 if vram_gb >= 20 else 2)

    out_dir = args.out_dir
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    args.custom_dir.mkdir(parents=True, exist_ok=True)
    print(f"[init] GPU={gpu_name} ({vram_gb:.1f} GB) | dtype={dtype} | batch={batch_size} | hours={args.hours}", flush=True)

    def make_synthetic_card(rng: random.Random, size: int = 512) -> Image.Image:
        dark = rng.random() < 0.65
        bg = (15, 20, 29) if dark else (246, 248, 251)
        card = (22, 29, 41) if dark else (255, 255, 255)
        fg = (236, 242, 250) if dark else (20, 26, 36)
        dim = (145, 160, 182) if dark else (105, 118, 136)
        accent = rng.choice([(125, 226, 196), (96, 165, 250), (244, 158, 92), (192, 132, 252)])
        img = Image.new("RGB", (size, size), bg)
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((20, 20, size - 20, size - 20), radius=14, fill=card,
                               outline=(55, 68, 88) if dark else (215, 222, 232))
        f_title = ImageFont.load_default(size=22)
        f_row = ImageFont.load_default(size=15)
        draw.text((38, 36), rng.choice(["LuminaBench v2", "Vision Accuracy", "Coding Arena", "Reasoning Eval"]), fill=fg, font=f_title)
        draw.text((38, 66), "Verified benchmark scores across 500 tasks", fill=dim, font=f_row)
        models = ["Aurora-4", "Atlas-3.2", "Prism-Pro", "Nova-Max", "Orchid-Mini", "Helios-V", "Sol-6.2", "Carbon-4"]
        rng.shuffle(models)
        scores = sorted([round(rng.uniform(58.0, 96.8), 1) for _ in range(6)], reverse=True)
        y = 112
        for name, score in zip(models[:6], scores):
            draw.text((38, y), name, fill=fg, font=f_row)
            bar_w = int((size - 250) * (score / 100.0))
            draw.rounded_rectangle((148, y + 4, size - 102, y + 16), radius=5, fill=(38, 48, 64) if dark else (228, 233, 240))
            draw.rounded_rectangle((148, y + 4, 148 + max(12, bar_w), y + 16), radius=5, fill=accent)
            draw.text((size - 90, y), f"{score:.1f}%", fill=accent if score == scores[0] else fg, font=f_row)
            y += 58
        draw.text((38, size - 48), "luminabench.com", fill=dim, font=f_row)
        return img

    def prepare_tensor(img: Image.Image) -> torch.Tensor:
        img = img.convert("RGB")
        w, h = img.size
        target = args.img_size
        scale = max(target / max(1, w), target / max(1, h))
        if scale > 1.0 or min(w, h) > target * 1.6:
            nw = max(target, int(round(w * scale * random.uniform(1.0, 1.25))))
            nh = max(target, int(round(h * scale * random.uniform(1.0, 1.25))))
            img = img.resize((nw, nh), Image.Resampling.BICUBIC)
            w, h = img.size
        left = random.randint(0, max(0, w - target))
        top = random.randint(0, max(0, h - target))
        img = img.crop((left, top, left + target, top + target))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    class MixedImageStream:
        SPECS = [
            ("people_flickr8k", "jxie/flickr8k", "train", "image"),
            ("scenes_food101", "ethz/food101", "train", "image"),
            ("charts_chartqa", "HuggingFaceM4/ChartQA", "train", "image"),
        ]

        def __init__(self, custom_dir: Path, seed: int = 42):
            self.rng = random.Random(seed)
            self.custom_dir = custom_dir
            self.streams: dict[str, tuple[str, str, str, object]] = {}
            for name, repo, split, key in self.SPECS:
                try:
                    ds = load_dataset(repo, split=split, streaming=True).shuffle(seed=seed, buffer_size=256)
                    self.streams[name] = (repo, split, key, iter(ds))
                    print(f"[data] Streaming {name} ({repo})", flush=True)
                except Exception as exc:
                    print(f"[data][warn] Skipped {name}: {exc}", flush=True)
            self.names = list(self.streams.keys())

        def _next_hf(self, name: str) -> Image.Image | None:
            repo, split, key, it = self.streams[name]
            for _ in range(3):
                try:
                    row = next(it)
                    img = row.get(key)
                    if isinstance(img, Image.Image) and min(img.size) >= 64:
                        return img
                except StopIteration:
                    ds = load_dataset(repo, split=split, streaming=True).shuffle(seed=self.rng.randint(0, 99999), buffer_size=256)
                    it = iter(ds)
                    self.streams[name] = (repo, split, key, it)
                except Exception:
                    return None
            return None

        def next_image(self) -> tuple[Image.Image, str]:
            customs = [p for p in self.custom_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
            r = self.rng.random()
            if customs and r < 0.15:
                try:
                    return Image.open(self.rng.choice(customs)).convert("RGB"), "custom"
                except Exception:
                    pass
            if r < 0.30 or not self.names:
                return make_synthetic_card(self.rng), "synthetic_ui"
            choice = self.rng.choice(self.names)
            img = self._next_hf(choice)
            return (img, choice) if img is not None else (make_synthetic_card(self.rng), "synthetic_ui")

        def next_batch(self, n: int) -> torch.Tensor:
            return torch.stack([prepare_tensor(self.next_image()[0]) for _ in range(n)], dim=0)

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
        def __init__(self, base: int = 48, eps_max: float = args.eps):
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

    class DiffJPEG(nn.Module):
        def __init__(self):
            super().__init__()
            dct = torch.zeros(8, 8)
            for k in range(8):
                for n in range(8):
                    a = math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8)
                    dct[k, n] = a * math.cos(math.pi * (2 * n + 1) * k / 16)
            self.register_buffer("dct", dct)
            q_y = torch.tensor([
                [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
                [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
                [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
                [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99],
            ], dtype=torch.float32)
            q_c = torch.tensor([
                [17, 18, 24, 47, 99, 99, 99, 99], [18, 21, 26, 66, 99, 99, 99, 99],
                [24, 26, 56, 99, 99, 99, 99, 99], [47, 66, 99, 99, 99, 99, 99, 99],
                [99, 99, 99, 99, 99, 99, 99, 99], [99, 99, 99, 99, 99, 99, 99, 99],
                [99, 99, 99, 99, 99, 99, 99, 99], [99, 99, 99, 99, 99, 99, 99, 99],
            ], dtype=torch.float32)
            self.register_buffer("q_y", q_y)
            self.register_buffer("q_c", q_c)

        def _quant(self, ch: torch.Tensor, qt: torch.Tensor, scale: float) -> torch.Tensor:
            b, _, h, w = ch.shape
            ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
            if ph or pw:
                ch = F.pad(ch, (0, pw, 0, ph), mode="reflect")
            _, _, hp, wp = ch.shape
            blocks = ch.view(b, hp // 8, 8, wp // 8, 8).permute(0, 1, 3, 2, 4).contiguous()
            coeff = self.dct @ blocks @ self.dct.T
            q = torch.clamp(torch.floor((qt * scale + 50.0) / 100.0), min=1.0)
            s = coeff / q
            rounded = s + (torch.round(s) - s).detach()
            recon = self.dct.T @ (rounded * q) @ self.dct
            return recon.permute(0, 1, 3, 2, 4).contiguous().view(b, 1, hp, wp)[..., :h, :w]

        def forward(self, x: torch.Tensor, quality: float = 78.0) -> torch.Tensor:
            x255 = x.float() * 255.0
            r, g, b = x255[:, 0:1], x255[:, 1:2], x255[:, 2:3]
            y = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
            scale = (5000.0 / quality) if quality < 50 else (200.0 - 2.0 * quality)
            yq = self._quant(y, self.q_y, scale) + 128.0
            cbq = F.interpolate(self._quant(F.avg_pool2d(cb, 2, 2), self.q_c, scale), size=y.shape[-2:], mode="bilinear", align_corners=False)
            crq = F.interpolate(self._quant(F.avg_pool2d(cr, 2, 2), self.q_c, scale), size=y.shape[-2:], mode="bilinear", align_corners=False)
            return torch.clamp(torch.cat([yq + 1.402 * crq, yq - 0.344136 * cbq - 0.714136 * crq, yq + 1.772 * cbq], dim=1) / 255.0, 0.0, 1.0)

    class SocialMediaEoT(nn.Module):
        def __init__(self):
            super().__init__()
            self.jpeg = DiffJPEG()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = x
            if random.random() < 0.8:
                s = random.uniform(0.68, 1.12)
                nh, nw = max(64, int(x.shape[-2] * s)), max(64, int(x.shape[-1] * s))
                out = F.interpolate(out, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)
                out = F.interpolate(out, size=x.shape[-2:], mode="bicubic", align_corners=False, antialias=True)
            if random.random() < 0.85:
                out = self.jpeg(out, quality=random.uniform(68.0, 92.0))
            if random.random() < 0.7:
                out = torch.roll(out, shifts=(random.randint(-7, 7), random.randint(-7, 7)), dims=(-2, -1))
            return torch.clamp(out, 0.0, 1.0)

    class FrozenVision(nn.Module):
        def __init__(self, model: nn.Module, size: int, mean: tuple, std: tuple, kind: str):
            super().__init__()
            self.model = model.eval().requires_grad_(False)
            self.size = size
            self.kind = kind
            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z = F.interpolate(x, size=(self.size, self.size), mode="bicubic", align_corners=False, antialias=True)
            out = self.model(pixel_values=(z - self.mean) / self.std)
            if self.kind == "dinov2":
                return F.normalize(out.last_hidden_state.mean(dim=1), dim=-1)
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                return F.normalize(out.pooler_output, dim=-1)
            return F.normalize(out.last_hidden_state[:, 0], dim=-1)

    class FrozenVAE(nn.Module):
        def __init__(self, vae: AutoencoderKL, size: int):
            super().__init__()
            self.vae = vae.eval().requires_grad_(False)
            self.size = size

        def encode_mean(self, x: torch.Tensor) -> torch.Tensor:
            z = F.interpolate(x, size=(self.size, self.size), mode="bicubic", align_corners=False, antialias=True)
            return self.vae.encode(z * 2.0 - 1.0).latent_dist.mean

    stream = MixedImageStream(args.custom_dir)
    val_chart = make_synthetic_card(random.Random(101), size=args.img_size)
    val_photo = None
    for _ in range(20):
        cand, tag = stream.next_image()
        if tag in {"people_flickr8k", "scenes_food101"}:
            val_photo = cand
            break
    val_photo = val_photo or make_synthetic_card(random.Random(202), size=args.img_size)
    val_batch = torch.stack([prepare_tensor(val_chart), prepare_tensor(val_photo)], dim=0).cuda()

    cloak = LuminaCloakNet(base=48, eps_max=args.eps).cuda()
    eot = SocialMediaEoT().cuda()

    vision_thieves = nn.ModuleDict()
    vae_thieves = nn.ModuleDict()
    for name, loader in [
        ("siglip", lambda: FrozenVision(SiglipVisionModel.from_pretrained("google/siglip-so400m-patch14-384", torch_dtype=dtype), 384, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), "siglip")),
        ("clip", lambda: FrozenVision(CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14-336", torch_dtype=dtype), 336, (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711), "clip")),
        ("dinov2", lambda: FrozenVision(AutoModel.from_pretrained("facebook/dinov2-base", torch_dtype=dtype), 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "dinov2")),
    ]:
        try:
            vision_thieves[name] = loader().cuda()
            print(f"[thief] Loaded {name}", flush=True)
        except Exception as exc:
            print(f"[thief][warn] Skipped {name}: {exc}", flush=True)

    for name, repo in [("sdxl_vae", "madebyollin/sdxl-vae-fp16-fix"), ("sd15_vae", "stabilityai/sd-vae-ft-mse")]:
        try:
            vae_thieves[name] = FrozenVAE(AutoencoderKL.from_pretrained(repo, torch_dtype=dtype), args.img_size).cuda()
            print(f"[thief] Loaded {name}", flush=True)
        except Exception as exc:
            print(f"[thief][warn] Skipped {name}: {exc}", flush=True)

    assert len(vision_thieves) + len(vae_thieves) > 0, "Failed to load any surrogate models."
    lpips_judge = lpips.LPIPS(net="alex").cuda().eval().requires_grad_(False)
    print(f"[vram] Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    optimizer = torch.optim.AdamW(cloak.parameters(), lr=2.5e-4, weight_decay=1e-4)
    start_step, best_score, quality_weight = 0, -1e9, 18.0
    latest_ckpt = out_dir / "latest.pt"
    if latest_ckpt.exists():
        state = torch.load(latest_ckpt, map_location="cuda")
        cloak.load_state_dict(state["cloak"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state.get("step", 0))
        best_score = float(state.get("best_score", -1e9))
        quality_weight = float(state.get("quality_weight", 18.0))
        print(f"[resume] Step {start_step} | best_score={best_score:.4f}", flush=True)

    yy, xx = torch.meshgrid(torch.arange(args.img_size, device="cuda"), torch.arange(args.img_size, device="cuda"), indexing="ij")
    scramble = (((xx // 8) + (yy // 8)) % 2).float()[None, None].repeat(1, 3, 1, 1)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        vae_targets = {name: vae.encode_mean(scramble).detach() for name, vae in vae_thieves.items()}

    @torch.no_grad()
    def checkpoint(step_num: int) -> None:
        nonlocal best_score
        cloak.eval()
        cloaked, delta = cloak(val_batch)
        x_post = eot.jpeg(cloaked, quality=75.0)
        mse = F.mse_loss(cloaked, val_batch).item()
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))
        lp = lpips_judge(cloaked * 2 - 1, val_batch * 2 - 1).mean().item()
        cos_vals = []
        with torch.amp.autocast("cuda", dtype=dtype):
            for v in vision_thieves.values():
                cos_vals.append(F.cosine_similarity(v(x_post), v(val_batch)).mean().item())
        ai_break = 1.0 - (sum(cos_vals) / max(1, len(cos_vals)))
        rows = []
        for idx in range(val_batch.shape[0]):
            o = (val_batch[idx].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            c = (cloaked[idx].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            d = ((delta[idx].permute(1, 2, 0).cpu().numpy() * 12.0 + 0.5) * 255).clip(0, 255).astype(np.uint8)
            rows.append(np.concatenate([o, c, d], axis=1))
        Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / "samples" / f"step_{step_num:06d}.png")
        score = ai_break - max(0.0, args.target_psnr - psnr) * 0.08 - max(0.0, lp - args.target_lpips) * 5.0
        metrics = {"step": step_num, "psnr": round(psnr, 2), "lpips": round(lp, 4), "ai_break_q75": round(ai_break, 4), "score": round(score, 4)}
        torch.save({
            "step": step_num, "cloak": cloak.state_dict(), "optimizer": optimizer.state_dict(),
            "best_score": max(best_score, score), "quality_weight": quality_weight, "eps_max": args.eps, "metrics": metrics,
        }, latest_ckpt)
        if score > best_score:
            best_score = score
            torch.save({"cloak": cloak.state_dict(), "eps_max": args.eps, "step": step_num, "metrics": metrics}, out_dir / "best_cloak.pt")
            tag = "NEW BEST"
        else:
            tag = "CKPT"
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[{tag}] step={step_num} | PSNR={psnr:.1f} dB | LPIPS={lp:.4f} | AI-break(Q75)={ai_break:.3f}", flush=True)
        cloak.train()

    t_start = time.time()
    t_last = t_start
    step = start_step
    cloak.train()

    while (time.time() - t_start) < args.hours * 3600:
        if args.max_steps and step >= start_step + args.max_steps:
            break
        step += 1
        clean = stream.next_batch(batch_size).cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=dtype):
            cloaked, delta = cloak(clean)
            attacked = eot(cloaked)

            vision_loss = torch.tensor(0.0, device="cuda")
            for thief in vision_thieves.values():
                with torch.no_grad():
                    f_clean = thief(clean)
                vision_loss = vision_loss + (1.0 + F.cosine_similarity(thief(attacked), f_clean).mean())
            if len(vision_thieves):
                vision_loss = vision_loss / len(vision_thieves)

            vae_loss = torch.tensor(0.0, device="cuda")
            for name, vae in vae_thieves.items():
                lat = vae.encode_mean(attacked)
                vae_loss = vae_loss + F.mse_loss(lat, vae_targets[name].expand_as(lat))
            if len(vae_thieves):
                vae_loss = vae_loss / len(vae_thieves)

            mse_loss = F.mse_loss(cloaked, clean)
            lp_loss = lpips_judge(cloaked * 2.0 - 1.0, clean * 2.0 - 1.0).mean()
            flat_pen = (delta.pow(2) * (1.0 - LuminaCloakNet.perceptual_mask(clean))).mean()
            loss = vision_loss + 0.12 * vae_loss + quality_weight * (lp_loss + 2.5 * mse_loss + 4.0 * flat_pen)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(cloak.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            batch_psnr = 10.0 * math.log10(1.0 / max(mse_loss.item(), 1e-10))
            if batch_psnr < args.target_psnr or lp_loss.item() > args.target_lpips:
                quality_weight = min(80.0, quality_weight * 1.015)
            else:
                quality_weight = max(4.0, quality_weight * 0.995)

        if step % 25 == 0:
            mins = (time.time() - t_start) / 60.0
            print(f"[train] step={step:05d} | {mins:5.1f}m | PSNR={batch_psnr:4.1f} dB | LPIPS={lp_loss.item():.4f} | sim={vision_loss.item() - 1.0:+.3f} | q={quality_weight:4.1f}", flush=True)

        if step == start_step + 50 or (time.time() - t_last) >= 600:
            t_last = time.time()
            checkpoint(step)

    checkpoint(step)
    print(f"[done] Finished at step {step}. Saved {out_dir / 'best_cloak.pt'}", flush=True)


if __name__ == "__main__":
    main()
