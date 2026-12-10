<img src="assets/icon.svg" width="64" height="64" alt="">

# Lumina Shield

Protect benchmark screenshots before you post them. Add fine branded ink, embed a stamp across the image, and keep a signed local record you can check when a repost turns up.

## Start the studio

With [uv](https://docs.astral.sh/uv/) installed, run this from the project folder.

```sh
uv run lumina-shield serve
```

Open [the local studio](http://127.0.0.1:8765). Drop in a screenshot or click **Try a sample**. Choose a preset, click **Protect image**, and compare before and after. The **390px Phone Preview** shows what survives at feed size. Use **4× Zoom Loupe** to inspect the fine print. Download the PNG, check a repost in **Verify**, or run the **Attack Test** on the current export.

The default workflow runs on CPU and keeps images on your machine. The project pins Python 3.12 for `uv` and supports 3.11 through 3.13. The first run installs the core wheels. The invisible stamp needs at least 256 pixels on each side of the source. The studio accepts files up to 32 MiB and 24 megapixels.

[Original example](examples/sample_original.png) · [Protected example](examples/sample_protected.png) · [Hexagon example](examples/sample_hex.png) · [Clean example](examples/sample_clean.png) · [Ghost Video example](examples/sample_ghost.mp4)

## Use the CLI

```sh
uv run lumina-shield protect chart.png -o chart-protected.png
uv run lumina-shield protect chart.png -o chart-hex.png --pattern hex --preset clean
uv run lumina-shield protect chart.png -o chart-protected.png --creator LuminaBench --preset fortress --border-poison
uv run lumina-shield protect chart.png -o chart-clean.png --preset clean --mp4-out chart-ghost.mp4 --motion-mode ghost
uv run lumina-shield verify repost.jpg
uv run lumina-shield bench --samples 8
```

The default preset is **Balanced**. **Clean** tones down the visible ink. **Fortress** makes it stronger. `--no-x-lock` disables the near-opaque pixel. `--anti-ai none` skips the experimental texture layer. `--canonical-url` records a source link.

The CLI and studio use `~/.lumina-shield/registry.json` by default. Set `LUMINA_SHIELD_REGISTRY` or pass `--registry path/to/registry.json` to `protect`, `verify`, or `serve`. Keep a backup of the registry and its adjacent `.key` file. The `.key` file is private.

## What each layer does

| Layer | What you get | Where it can fail |
| --- | --- | --- |
| Invisible stamp | A repeated tile of frequency-domain changes stores a 40-bit asset ID and a 24-bit checksum. The reader searches pixel phases and tile offsets and tries the tested 0.75× resize. | Tight crops, other scale factors, blur, or full redraws can erase the signal. |
| Signed registry | Ed25519 signs the creator, timestamp, hashes, and export settings. Verify reports whether the repost carries the matching ID and whether the file hash matches the exact export. | Verification of a transformed copy relies on the recovered stamp and your trust in the registry’s signing key. A stamp can be copied. |
| Micro-ink | Chirped engraving, seeded ribbons, repeating creator text, and a small checksum strip. The ink avoids high-contrast strokes. | Downsampling softens the fine print. A redraw can replace it. |
| PNG trick | One pixel uses alpha 254 to encourage PNG handling. The export flags results over 5 MB. | Platforms control their own encoding. [X documents PNG support and a 5 MB photo limit](https://help.x.com/en/using-x/posting-gifs-and-pictures). Lossless delivery was outside the local benchmark. |
| Scraper border | The optional eight-pixel clear edge shows a colored pattern if a script discards alpha and keeps raw RGB. The near-opaque pixel moves inside the clear border. | Normal rendering, proper compositing, or cropping removes the effect. |
| Anti-AI texture | **Fast** applies gentle mid-frequency changes in textured areas. The optional GPU lab optimizes against four vision encoders. | Effectiveness against real image editors remains unmeasured. |
| Motion loop | The optional two-second, 60 fps MP4 adds moving bands for video posts. | Platforms can recompress video or choose their own poster frame. |

## Measured on CPU

`uv run lumina-shield bench --samples 8` used eight synthetic dark and light benchmark tables and charts. Crops kept the specified area at seeded, arbitrary pixel offsets. A pass means exact asset ID recovery, exposure of the scraper border, or rejection of an unmarked control, as appropriate.

| Check | Passed |
| --- | ---: |
| Original PNG | 8/8 |
| JPEG Q90, Q70, and Q50 | 8/8 each |
| 50% area crop | 8/8 |
| 50% area crop plus JPEG Q70 | 8/8 |
| 70% area removed | 8/8 |
| 0.75× resize | 8/8 |
| 15% corner erased | 8/8 |
| Naive alpha strip | 8/8 |
| Scraper border exposed | 8/8 |
| Unmarked control rejected | 8/8 |

P95 was **571 ms** for processing and PNG encoding, **117 ms** for stamp extraction, and **213 ms** for the Fast Anti-AI layer measured separately. The protection time includes ink, Fast mode, the stamp, and the scraper border. These are local synthetic results. Run the Attack Test on your own screenshots before posting.

## Optional modes

```sh
uv run --extra trustmark lumina-shield protect chart.png -o adobe.png --engine trustmark
uv run --extra gpu lumina-shield protect chart.png -o gpu.png --anti-ai gpu
uv run --extra motion lumina-shield protect chart.png -o chart-protected.png --mp4-out chart-loop.mp4
```

- **TrustMark** uses Adobe’s Q model with BCH-4 coding and 256-pixel tiles. Weights download on first use. Use `--engine trustmark` to verify a TrustMark file directly, or let Verify find it in the local registry. [Adobe TrustMark configuration](https://github.com/adobe/trustmark/blob/main/python/CONFIG.md)
- **GPU lab** needs a CUDA-capable NVIDIA GPU with bfloat16 support and a compatible driver. The extra selects CUDA 12.8 PyTorch wheels on Windows and Linux. CLIP, SigLIP, DINOv2, and the VAE run one at a time, with first-use model downloads. RTX 4050 memory use is still unmeasured. [uv PyTorch setup](https://docs.astral.sh/uv/guides/integration/pytorch/)
- **Motion** uses FFmpeg from PATH when available. `--motion-mode ghost` (default) generates a 60 fps complementary noise-cancelling loop (single frozen frames are scrambled; 60 fps playback blends cleanly); `--motion-mode shimmer` uses a lighter drifting shimmer. With FFmpeg already installed, the `motion` extra is optional even for an MP4 export.

## Overnight Colab L4 Cloak Lab

Train a fast, resolution-independent invisible cloak model (`LuminaCloakNet`) overnight on a Google Colab **L4 (24 GB)** GPU against 5 frozen vision & diffusion-editor encoders (`SigLIP`, `CLIP`, `DINOv2`, `SDXL VAE`, `SD 1.5 VAE`) on streamed real-world people, scenes, charts, and synthetic benchmark UI cards:

- **Colab Notebook:** [notebooks/lumina_overnight_l4.ipynb](notebooks/lumina_overnight_l4.ipynb) — upload to Google Colab, select **L4 GPU**, click **Run all** (auto-saves checkpoints to Google Drive every 10 minutes).
- **Headless Colab CLI script:** [scripts/train_cloak_colab.py](scripts/train_cloak_colab.py):
  ```sh
  colab run --gpu L4 -s lumina-l4 scripts/train_cloak_colab.py -- --hours 8
  ```

Run the targeted checks with `uv run pytest -q`.
