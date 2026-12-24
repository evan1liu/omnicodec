"""Rich CLI for OmniCodec (`omni compress`, `omni decompress`, `omni inspect`, `omni serve`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from omnicodec import __version__
from omnicodec.codecs.edge_guards import sniff_media_type
from omnicodec.engine import compress_file, decompress_file, inspect_file
from omnicodec.presets import PRESETS, resolve_preset_quality

app = typer.Typer(
    name="omni",
    help="OmniCodec (.omni) — Unified end-to-end neural media codec for Images, Audio, and Video.",
    no_args_is_help=True,
)
console = Console()


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.2f} MB"


def resolve_cli_quality(input_path: Path, preset: str = "balanced", quality: int | None = None) -> int:
    preset_key = preset.strip().lower()
    if preset_key not in PRESETS:
        raise typer.BadParameter(f"Invalid preset {preset!r}. Choose from: {', '.join(PRESETS)}.")
    if quality is not None:
        return max(1, min(100, int(quality)))
    media_type = sniff_media_type(input_path)
    return resolve_preset_quality(media_type, preset_key, PRESETS[preset_key].get(media_type, 32))


@app.command()
def compress(
    input_path: Path = typer.Argument(..., exists=True, help="Input image, audio, or video file."),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output .omni file path."),
    preset: str = typer.Option("balanced", "-p", "--preset", help="Quality preset: compact, balanced, or high."),
    quality: Optional[int] = typer.Option(None, "-q", "--quality", min=1, max=100, help="Explicit quality override (1..100); overrides --preset."),
    route: Optional[str] = typer.Option(None, "--route", help="Optional modality route override."),
    prompt: str = typer.Option("", "--prompt", help="Optional metadata hint."),
) -> None:
    """Compress an image, audio, or video into `.omni` using the unified neural codec."""
    eff_quality = resolve_cli_quality(input_path, preset=preset, quality=quality)
    with console.status(f"[bold cyan]Compressing {input_path.name}...[/bold cyan]"):
        res = compress_file(input_path=input_path, output_path=output, quality=eff_quality, route_override=route, prompt=prompt)

    table = Table(title=f"OmniCodec v{__version__} — Compression Summary", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Input", f"{res.input_path.name} ({_fmt_bytes(res.original_bytes)})")
    table.add_row("Output", f"{res.output_path.name} ({_fmt_bytes(res.omni_bytes)})")
    table.add_row("Size Reduction", f"[bold green]{res.compression_ratio:.1f}x smaller[/bold green]")
    table.add_row("Codec Mode", f"[yellow]{res.route.name}[/yellow]")
    table.add_row("Details", res.router_reason)
    table.add_row("Encode Time", f"{res.encode_seconds:.2f}s")

    layers = " | ".join(f"{k}: {_fmt_bytes(v)}" for k, v in res.layer_breakdown.items())
    if layers:
        table.add_row("Layer Breakdown", layers)

    rois = res.extra.get("roi_boxes", [])
    if rois:
        table.add_row("Protected ROIs", f"{len(rois)} regions (faces/text/high-LPIPS)")

    console.print(table)


@app.command()
def decompress(
    omni_path: Path = typer.Argument(..., exists=True, help="Input .omni file."),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output decoded file (.png, .jpg, .wav, .mp4)."),
) -> None:
    """Decompress a `.omni` file back into a standard image, audio, or video."""
    with console.status(f"[bold cyan]Decoding {omni_path.name}...[/bold cyan]"):
        res = decompress_file(omni_path=omni_path, output_path=output)
    console.print(
        Panel.fit(
            f"[bold green]Decoded![/bold green] {res.input_path.name} -> [bold]{res.output_path}[/bold]\n"
            f"Route: [yellow]{res.route.name}[/yellow] | Time: {res.decode_seconds:.2f}s",
            title="OmniCodec",
        )
    )


@app.command()
def inspect(
    omni_path: Path = typer.Argument(..., exists=True, help="Path to a .omni file."),
    as_json: bool = typer.Option(False, "--json", help="Print raw JSON metadata."),
) -> None:
    """Inspect header metadata, codec mode, and layer-by-layer bytes of a `.omni` file."""
    info = inspect_file(omni_path)
    if as_json:
        console.print_json(json.dumps(info, indent=2))
        return
    table = Table(title=f"Inspect: {omni_path.name}")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="white")
    for k in ["route", "media_type", "quality", "dimensions", "duration_ms", "model_id"]:
        if info.get(k) is not None:
            table.add_row(k, str(info[k]))
    table.add_row("original_size", _fmt_bytes(info["original_bytes"]))
    table.add_row("omni_size", _fmt_bytes(info["omni_bytes"]))
    table.add_row("compression_ratio", f"[bold green]{info['compression_ratio']}x[/bold green]")
    layers = "\n".join(f"{k}: {_fmt_bytes(v)}" for k, v in info["layer_breakdown_bytes"].items())
    table.add_row("layers", layers)
    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", help="Bind port."),
) -> None:
    """Launch the OmniCodec Interactive Web Studio & API server."""
    import uvicorn

    console.print(f"[bold green]Launching OmniCodec Web Studio at http://{host}:{port}[/bold green]")
    uvicorn.run("omnicodec.server.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
