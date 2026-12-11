import builtins
from hashlib import sha256
from io import BytesIO
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw
import pytest
from typer.testing import CliRunner

from lumina_shield import gpu_shield, motion_shield, watermark
from lumina_shield.app import create_app
from lumina_shield.bench import crop_area, jpeg, sample_image
from lumina_shield.cli import app as cli
from lumina_shield.ink_shield import apply_ink, stroke_guard
from lumina_shield.packaging import package
from lumina_shield.protect import Options, protect, read_image
from lumina_shield.provenance import verify

ASSET = "7660498ab2"


@pytest.fixture(scope="module")
def original():
    return sample_image()


@pytest.fixture(scope="module")
def original_png(original):
    stream = BytesIO()
    original.save(stream, format="PNG")
    return stream.getvalue()


def test_classical_roundtrip(original):
    marked = watermark.embed(original, ASSET)
    found = watermark.extract(marked)
    assert found and found.asset_id == ASSET and found.confidence > 0.8
    with pytest.raises(ValueError, match="256"):
        watermark.embed(Image.new("RGB", (255, 512)), ASSET)


@pytest.mark.parametrize("index", range(4))
def test_exact_recovery_from_half_area_crop_after_jpeg(index):
    original = sample_image(index)
    asset_id = f"{int(ASSET, 16) + 17 * index:010x}"
    marked = watermark.embed(original, asset_id)
    width, height = (round(side * 0.50**0.5) for side in original.size)
    for x, y in ((5, 3), (14, 27), (77, 62), (103, 93)):
        cropped = marked.crop((x, y, x + width, y + height))
        found = watermark.extract(jpeg(cropped, 70))
        assert found and found.asset_id == asset_id, (index, x, y)


def test_unmarked_images_do_not_match():
    rng = np.random.default_rng(7790)
    sources = [sample_image(index) for index in range(6)]
    sources.extend([
        Image.new("RGB", (512, 512), "white"),
        Image.fromarray(rng.integers(0, 256, (630, 540, 3), dtype=np.uint8)),
        Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (662, 3))),
    ])
    for image in sources:
        assert watermark.extract(image) is None
        assert watermark.extract(jpeg(crop_area(image, 0.5, rng), 70)) is None


def test_registry_signs_source_and_export_detects_tampering(original_png, tmp_path):
    registry = tmp_path / "registry.json"
    result = protect(original_png, Options(creator="LuminaBench", canonical_url="https://example.test/report"), registry)
    marked = read_image(result.packaged.png)
    exact = verify(marked, result.packaged.png, registry)
    assert exact.status == "verified" and exact.signature_valid and exact.exact_file
    assert exact.record["source_sha256"] == sha256(original_png).hexdigest()
    assert exact.record["canonical_url"] == "https://example.test/report"
    transformed = jpeg(crop_area(marked, 0.50, np.random.default_rng(33)), 70)
    stream = BytesIO()
    transformed.save(stream, format="PNG")
    repost = verify(transformed, stream.getvalue(), registry)
    assert repost.status == "verified" and not repost.exact_file
    assert verify(marked, result.packaged.png, tmp_path / "absent.json").status == "unregistered"
    data = json.loads(registry.read_text())
    data["records"][result.asset_id]["creator"] = "Different Creator"
    registry.write_text(json.dumps(data))
    assert verify(marked, result.packaged.png, registry).status == "invalid_signature"


def test_ink_preserves_guarded_edges_and_changes_empty_fill():
    image = Image.new("RGBA", (640, 400), (29, 32, 36, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((100, 100, 174, 244), fill="white")
    draw.rectangle((210, 40, 320, 310), fill=(90, 156, 134, 255))
    original = np.asarray(image)
    protected = np.asarray(apply_ink(image, ASSET))
    guarded, _ = stroke_guard(np.asarray(image.convert("L"), dtype=np.float32))
    assert guarded.any() and np.array_equal(original[guarded], protected[guarded])
    assert np.count_nonzero(original[..., 0] != protected[..., 0]) > 640 * 400 * 0.65
    assert np.array_equal(original[..., 3], protected[..., 3])
    assert not np.array_equal(protected, np.asarray(apply_ink(image, "9a6bc3a032")))


def test_png_lock_and_border_keep_alpha_and_hidden_rgb(original):
    locked = package(original)
    assert locked.lock_pixel == (0, 0) and locked.size_bytes == len(locked.png)
    read = read_image(locked.png)
    assert read.mode == "RGBA" and read.getpixel((0, 0))[-1] == 254
    assert read.getpixel((1, 0))[-1] == 255

    bordered = package(original, border_poison=True)
    read = read_image(bordered.png)
    assert read.size == (original.width + 16, original.height + 16)
    assert bordered.lock_pixel == (8, 8)
    assert read.getpixel((8, 8))[-1] == 254
    alpha = np.asarray(read)[..., 3]
    assert not (alpha[:8].any() or alpha[-8:].any() or alpha[:, :8].any() or alpha[:, -8:].any())
    assert np.unique(np.asarray(read.convert("RGB"))[:8].reshape(-1, 3), axis=0).shape[0] > 3


def test_fast_mode_leaves_flat_background_untouched():
    image = Image.new("RGBA", (512, 400), (29, 32, 36, 255))
    pixels = np.asarray(gpu_shield.apply_anti_ai(image, ASSET, "fast"))
    assert np.array_equal(pixels, np.asarray(image))


def test_optional_dependency_messages(monkeypatch, original):
    monkeypatch.setitem(sys.modules, "trustmark", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    monkeypatch.setattr(motion_shield.shutil, "which", lambda _name: None)
    with pytest.raises(ValueError, match="uv sync --extra trustmark"):
        watermark.embed(original, ASSET, "trustmark")
    with pytest.raises(ValueError, match="uv sync --extra gpu"):
        gpu_shield.apply_anti_ai(original, ASSET, "gpu")
    with pytest.raises(ValueError, match="uv sync --extra motion"):
        motion_shield._ffmpeg()


def test_trustmark_tiled_interface_and_sliding_search(monkeypatch, original):
    class StubModel:
        def __init__(self):
            self.shapes = []
            self.decoded = 0

        def encode(self, tile, secret, MODE):
            self.shapes.append(tile.size)
            assert MODE == "binary" and len(secret) == 68 and tile.mode == "RGB"
            self.secret = secret
            return tile

        def decode(self, tile, MODE):
            assert MODE == "binary" and tile.size == (256, 256)
            self.decoded += 1
            return self.secret, self.decoded > 2, 2

    model = StubModel()
    monkeypatch.setattr(watermark, "_trustmark_model", lambda: model)
    marked = watermark.embed(original, ASSET, "trustmark")
    assert model.shapes == [(256, 256)] * ((original.width // 256) * (original.height // 256))
    found = watermark.extract(marked.crop((32, 29, 432, 429)), "trustmark")
    assert found.asset_id == ASSET and model.decoded == 3


def test_gpu_mode_reports_cpu_pytorch(monkeypatch, original):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    for module in ("torch.nn", "torch.nn.functional", "transformers", "diffusers"):
        monkeypatch.setitem(sys.modules, module, SimpleNamespace())
    with pytest.raises(ValueError, match="CUDA-enabled"):
        gpu_shield.apply_anti_ai(original, ASSET, "gpu")


def test_motion_streams_120_frames(monkeypatch, tmp_path):
    frames = []

    class FakeEncoder:
        def __init__(self, command, **_kwargs):
            assert command[command.index("-r") + 1] == "60"
            assert command[command.index("-s:v") + 1] == "64x48"
            self.stdin = SimpleNamespace(write=frames.append, close=lambda: None)
            self.output = command[-1]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def wait(self):
            with builtins.open(self.output, "wb") as stream:
                stream.write(b"mock-video")
            return 0

    monkeypatch.setattr(motion_shield, "_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(motion_shield.subprocess, "Popen", FakeEncoder)
    path = tmp_path / "loop.mp4"
    motion_shield.export_motion(Image.new("RGB", (65, 49), (26, 29, 42)), path, ASSET)
    assert path.read_bytes() == b"mock-video"
    assert len(frames) == 120 and len(frames[0]) == 64 * 48 * 3 and frames[0] != frames[30]


def test_ffmpeg_loop_when_available(tmp_path):
    binary = shutil.which("ffmpeg")
    if not binary:
        pytest.skip("FFmpeg is optional.")
    path = tmp_path / "real-loop.mp4"
    motion_shield.export_motion(Image.new("RGB", (128, 96), (26, 29, 42)), path, ASSET)
    decoded = subprocess.run(
        [binary, "-hide_banner", "-i", str(path), "-f", "null", "-"],
        capture_output=True, check=True, timeout=10, text=True,
    )
    assert "Duration: 00:00:02.00" in decoded.stderr and "60 fps" in decoded.stderr


def test_fastapi_endpoints(original_png, tmp_path):
    with TestClient(create_app(tmp_path / "studio.json")) as client:
        studio = client.get("/")
        assert studio.status_code == 200 and "4× Zoom Loupe" in studio.text
        assert client.get("/api/sample").headers["content-type"] == "image/png"
        invalid = client.post("/api/protect", files={"image": ("bad.png", b"not-an-image")})
        assert invalid.status_code == 400
        wrong_origin = client.post("/api/protect", headers={"Origin": "https://example.test"})
        assert wrong_origin.status_code == 403
        export = client.post("/api/protect", files={"image": ("original.png", original_png)},
                             data={"border_poison": "true", "creator": "Studio Example"})
        assert export.status_code == 200 and export.headers["content-type"] == "image/png"
        asset_id = export.headers["X-Asset-Id"]
        check = client.post("/api/verify", files={"image": ("protected.png", export.content)})
        assert check.json()["record"]["creator"] == "Studio Example"
        assert check.json()["asset_id"] == asset_id and check.json()["signature_valid"]
        attack = client.post("/api/attack", files={"image": ("protected.png", export.content)}, data={"asset_id": asset_id})
        assert attack.status_code == 200 and len(attack.json()["results"]) == 5
        assert all(result["passed"] for result in attack.json()["results"])


def test_cli_protect_and_verify(original_png, tmp_path):
    runner = CliRunner()
    source, output, registry = (tmp_path / name for name in ("chart.png", "post.png", "posts.json"))
    source.write_bytes(original_png)
    protected = runner.invoke(cli, ["protect", str(source), "-o", str(output), "--registry", str(registry), "--no-x-lock"])
    assert protected.exit_code == 0, protected.output
    assert output.exists() and registry.exists()
    verdict = runner.invoke(cli, ["verify", str(output), "--registry", str(registry)])
    assert verdict.exit_code == 0 and "Exact exported PNG" in verdict.output


def test_hex_pattern_round_trip(original_png, tmp_path):
    runner = CliRunner()
    source, output, registry = (tmp_path / name for name in ("chart.png", "hex.png", "posts.json"))
    source.write_bytes(original_png)
    protected = runner.invoke(cli, ["protect", str(source), "-o", str(output), "--pattern", "hex", "--registry", str(registry)])
    assert protected.exit_code == 0, protected.output
    verdict = runner.invoke(cli, ["verify", str(output), "--registry", str(registry)])
    assert verdict.exit_code == 0 and "Exact exported PNG" in verdict.output


def test_cloak_mode_validation_and_inference(monkeypatch, original, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ValueError, match="PyTorch"):
        gpu_shield.apply_anti_ai(original, ASSET, "cloak")
    monkeypatch.undo()

    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("PyTorch is optional in core CPU install.")

    with pytest.raises(ValueError, match="Trained cloak weights not found"):
        gpu_shield.apply_anti_ai(original, ASSET, "cloak", cloak_path=tmp_path / "missing.pt")

    model = gpu_shield.LuminaCloakNet(base=48, eps_max=11.0 / 255.0)
    ckpt = tmp_path / "best_cloak.pt"
    torch.save({"cloak": model.state_dict(), "eps_max": 11.0 / 255.0, "step": 1}, ckpt)
    cloaked = gpu_shield.apply_anti_ai(original, ASSET, "cloak", cloak_path=ckpt)
    assert cloaked.size == original.size and cloaked.mode == "RGBA"
    assert np.array_equal(np.asarray(cloaked)[..., 3], np.asarray(original.convert("RGBA"))[..., 3])

