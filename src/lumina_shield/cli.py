"""Plain-English command line for all local workflows."""

from enum import Enum
from pathlib import Path
from typing import Annotated

from rich.console import Console
from rich.table import Table
from rich.text import Text
import typer

app = typer.Typer(no_args_is_help=True, help="Protect and verify creator screenshots on your machine.")
console = Console()
errors = Console(stderr=True)
Registry = Annotated[Path | None, typer.Option(help="Use a different signed registry.", envvar="LUMINA_SHIELD_REGISTRY")]


class Preset(str, Enum):
    clean = "clean"
    balanced = "balanced"
    fortress = "fortress"


class Pattern(str, Enum):
    wave = "wave"
    hex = "hex"


class Engine(str, Enum):
    classical = "classical"
    trustmark = "trustmark"


class AntiAI(str, Enum):
    none = "none"
    fast = "fast"
    cloak = "cloak"
    gpu = "gpu"


class MotionMode(str, Enum):
    shimmer = "shimmer"
    ghost = "ghost"


def _fail(error: Exception):
    errors.print(Text(str(error), style="red"))
    raise typer.Exit(1) from error


@app.command()
def serve(
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8765,
    registry: Registry = None,
):
    """Open the local studio in your browser."""
    import uvicorn
    from .app import create_app

    console.print(f"Open [bold]http://127.0.0.1:{port}[/bold] in your browser.")
    uvicorn.run(create_app(registry), host="127.0.0.1", port=port)


@app.command()
def protect(
    source: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option("--output", "-o", help="Where to save the protected PNG.")],
    creator: str = "LuminaBench",
    preset: Preset = Preset.balanced,
    pattern: Pattern = Pattern.wave,
    engine: Engine = Engine.classical,
    x_lock: Annotated[bool, typer.Option("--x-lock/--no-x-lock")] = True,
    border_poison: bool = False,
    anti_ai: AntiAI = AntiAI.fast,
    mp4_out: Path | None = None,
    motion_mode: MotionMode = MotionMode.ghost,
    registry: Registry = None,
    canonical_url: str | None = None,
):
    """Save a protected PNG and record its signed creator details."""
    from .protect import Options, protect as protect_bytes, read_image

    if output.suffix.lower() != ".png" or (mp4_out and mp4_out.suffix.lower() != ".mp4"):
        _fail(ValueError("Use a .png output and, if requested, a .mp4 video path."))
    if source.resolve() in {output.resolve(), mp4_out.resolve() if mp4_out else None}:
        _fail(ValueError("Choose an output path different from the original image."))
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        if mp4_out:
            mp4_out.parent.mkdir(parents=True, exist_ok=True)
        options = Options(creator=creator, preset=preset.value, engine=engine.value, x_lock=x_lock,
                          border_poison=border_poison, anti_ai=anti_ai.value, canonical_url=canonical_url,
                          pattern=pattern.value)
        result = protect_bytes(source.read_bytes(), options, registry)
        output.write_bytes(result.packaged.png)
        console.print(Text(f"Saved {output} · {result.packaged.size_bytes:,} bytes · asset {result.asset_id}", style="green"))
        if result.packaged.exceeds_5mb:
            console.print("[yellow]This PNG is over 5 MB. Your platform may re-encode it.[/yellow]")
        if mp4_out:
            from .motion_shield import export_motion

            export_motion(read_image(result.packaged.png), mp4_out, result.asset_id, mode=motion_mode.value, creator=creator)
            console.print(Text(f"Saved 60 fps {motion_mode.value} loop to {mp4_out}", style="green"))
    except (ValueError, OSError, RuntimeError) as error:
        _fail(error)


@app.command()
def verify(
    source: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    registry: Registry = None,
    engine: Engine | None = None,
):
    """Look for an invisible stamp and verify its signed creator record."""
    from .protect import read_image
    from .provenance import verify as verify_image

    try:
        data = source.read_bytes()
        result = verify_image(read_image(data), data, registry, engine.value if engine else None)
    except (ValueError, OSError, RuntimeError) as error:
        _fail(error)
    messages = {
        "verified": "Verified creator record",
        "no_stamp": "No Lumina stamp found",
        "unregistered": "Stamp found. This registry has no matching record.",
        "invalid_signature": "Stamp found. The creator signature is invalid.",
    }
    console.print(Text(messages[result.status], style="bold green" if result.signature_valid else "bold red"))
    if result.asset_id:
        console.print(f"Asset ID {result.asset_id} · Stamp confidence {result.confidence:.0%}")
    if result.record:
        console.print(Text(f"{result.record['creator']} · {result.record['created_at']}"))
        console.print("Ed25519 signature valid · " + ("Exact exported PNG" if result.exact_file else "Transformed copy"))
    if result.status != "verified":
        raise typer.Exit(1)


@app.command()
def bench(
    samples: Annotated[int, typer.Option(min=1, max=100)] = 10,
    examples: Annotated[Path | None, typer.Option(help="Also save one original and protected example.")] = None,
):
    """Measure exact recovery and speed on synthetic benchmark screenshots."""
    from .bench import benchmark, write_examples

    result = benchmark(samples)
    table = Table(title="Lumina Shield · CPU repost test")
    table.add_column("Change")
    table.add_column("Passed", justify="right")
    table.add_column("Rate", justify="right")
    for name, passed in result["passes"].items():
        table.add_row(name, f"{passed}/{samples}", f"{passed / samples:.0%}")
    console.print(table)
    console.print(f"CPU p95 · protect {result['protect_p95_ms']:.0f} ms · verify {result['verify_p95_ms']:.0f} ms"
                  f" · Fast Anti-AI layer {result['fast_p95_ms']:.0f} ms")
    if examples:
        write_examples(examples)
        console.print(Text(f"Saved examples to {examples}"))
