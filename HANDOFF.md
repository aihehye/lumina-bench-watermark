# Local Agent Handoff — Lumina Shield (`lumina-bench-watermark`)

## 1. Current State (Completed in Remote Session)
- **Colab L4 training finished & stopped:** Ran `scripts/train_cloak_colab.py --hours 8` on an NVIDIA L4 (`lumina-l4`) to **step 21,185** against 5 frozen encoders (`SigLIP-SO400M`, `CLIP-ViT-L/14-336`, `DINOv2-base`, `SDXL VAE`, `SD 1.5 VAE`) + `LPIPS (AlexNet)`.
  - `lumina-l4` was stopped immediately after downloading (`0.00 CU/hr`, `0` active sessions, `178.67 CU` remaining on Colab).
- **Trained artifacts committed in `runs/` and `examples/`:**
  - `runs/best_cloak.pt` (8.7 MB — best checkpoint from step 15,975)
  - `runs/metrics.json` (final step 21,185 validation metrics)
  - `runs/step_021185.png` (final 3-column preview: original | cloaked | 12× delta)
  - `runs/sample_original_cloak_only.png` (pure `LuminaCloakNet` output on `examples/sample_original.png`)
  - `examples/sample_cloaked.png` (full `lumina-shield protect --anti-ai cloak` output; verified 100% stamp confidence + valid Ed25519 signature)
- **Code changes wired & tested:**
  - `src/lumina_shield/gpu_shield.py`: Added `LuminaCloakNet`, `resolve_cloak_path`, `apply_cloak`, and `mode="cloak"` in `MODES` (lazy PyTorch import, runs on CUDA or CPU, preserves RGBA alpha, mtime-aware cache).
  - `src/lumina_shield/cli.py`: Added `--anti-ai cloak`.
  - `src/lumina_shield/static/index.html`: Added `Neural cloak` option in studio UI.
  - `tests/test_shield.py`: Added `test_cloak_mode_validation_and_inference` (`18 passed, 1 skipped` with CPU PyTorch; `17 passed, 2 skipped` without PyTorch).

## 2. Measured Findings (Do Not Repeat Past Bottlenecks)

### Part A: Invisible Watermark (SynthID-Style Ownership Proof) — **Primary Next Focus**
- We analyzed 3 real Google Gemini / SynthID-watermarked images (`819×1024`, `743×1024`, `1024×1024`):
  - Real SynthID keeps flat-region high-pass noise under **`0.63–0.75` pixel levels in luma (`Y`) and `0.25–0.28` in chroma (`Cb/Cr`)** — virtually invisible even on pure white borders and solid dark panels, with zero visible overlay.
- By contrast, our current repo's default watermark looks degraded for two reasons:
  1. `lumina-shield protect` enables **visible micro-ink (`--ink`)** by default (drops PSNR to ~31 dB).
  2. Even with `--ink` off, `src/lumina_shield/watermark.py` (`classical`, `DELTA = 52.0`) injects **`3.1–4.3` pixel RMS noise** (max delta `±20`) uniformly into flat regions (`36.8–39.0 dB` PSNR) — ~5× louder than SynthID, creating faint 8×8 grid texture.

### Part B: Anti-AI Cloak ("Unbreakable Image")
- `runs/best_cloak.pt` keeps images clean to human eyes, **but AI-break is too weak (~3–5%)**:
  - Best validation checkpoint (step 15,975): **PSNR 37.13 dB**, **LPIPS 0.0079**, **AI-break(Q75) 0.0508**.
  - On `examples/sample_original.png` (pure cloak): **PSNR 37.75 dB**, **LPIPS 0.0260**, **AI-break(Q75) 0.0291** (`CLIP 0.0523`, `SigLIP 0.0199`, `DINOv2 0.0150`), clean AI-break `0.0221`.
  - On `examples/sample_cloaked.png` (full pipeline with ink + watermark): **PSNR 31.03 dB**, 100% watermark recovery.
- **Root cause of plateau:** `--target-psnr 36.5` + `--eps 11/255` forced adaptive `quality_weight` (`q ≈ 22–34`) to choke gradients across 5 large encoders + overly broad datasets (`food101`, `flickr8k`, `ChartQA`, synthetic cards) + constant LR `2.5e-4`. It plateaued by hour 1.5.

## 3. Recommended Plan for Local Agent

### Priority 1: Build a Truly Invisible SynthID-Style Watermark (No Visible Overlay)
1. **Add an invisible-only mode / preset** (`ink=False`, pure pixel-level watermark) so images keep clean visual quality with zero visible text/wave overlay.
2. **Plug in & benchmark open-source neural invisible watermarkers on CPU/GPU:**
   - **Adobe TrustMark** (`uv sync --extra trustmark` — already stubbed in `src/lumina_shield/watermark.py` as `--engine trustmark`). Test real PSNR, flat-region RMS noise, and full repost survival (`lumina-shield bench`: JPEG Q50/70/90, 50% crop + JPEG, 70% crop, 0.75× resize).
   - **Meta Watermark Anything (WAM)** / **VideoSeal** (closest open-source equivalent to SynthID: handles arbitrary crops, localization, JPEG, resize, ~43–45 dB PSNR).
3. **Optional CPU-only classical upgrade:** If zero-weight CPU fallback is needed, replace uniform `DELTA = 52.0` in `src/lumina_shield/watermark.py` with JND/perceptual texture masking + chroma embedding so flat-region noise drops from `~4.0` to `< 1.0` (`43+ dB` PSNR).
4. **Optional custom neural watermarker:** If private keys / custom robustness are required, train a dedicated Encoder+Decoder on Colab L4 targeting `PSNR >= 43 dB`, `LPIPS < 0.005`, and `>98%` bit accuracy under JPEG/crop/resize/screenshot augmentations.

### Priority 2: Stronger Anti-AI Cloak (When Revisiting Part B)
- **Option A — Fixed 1-shot neural cloak v2 (runs on CPU):**
  - Relax `--target-psnr` from `36.5` → `31–32 dB` and `--eps` from `11/255` → `16/255`.
  - Add cosine LR schedule and focus training data on the actual target domain (drop `food101`/`flickr8k` if protecting screenshots/charts).
  - Run a **15-minute gate test** first — only scale up if AI-break(Q75) passes `0.25+`.
- **Option B — Strong per-image GPU attack (`--anti-ai gpu`):**
  - Upgrade `_gpu()` in `src/lumina_shield/gpu_shield.py` from `steps=4, bound=5/255` to `steps=30–60, bound=12–16/255` with DiffJPEG EoT to reach `0.40–0.70+` AI-break on a local CUDA GPU (~10–15s/image).
