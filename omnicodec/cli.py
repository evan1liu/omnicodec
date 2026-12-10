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
from omnicodec.engine import compress_file, decompress_file, inspect_file

app = typer.Typer(
    name="omni",
    help="OmniCodec (.omni) — Auto-routing semantic neural media codec for Images, Audio, and Video.",
    no_args_is_help=True,
)
console = Console()


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.2f} MB"


@app.command()
def compress(
    input_path: Path = typer.Argument(..., exists=True, help="Input image, audio, or video file."),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output .omni file path."),
    quality: int = typer.Option(50, "-q", "--quality", min=1, max=100, help="Quality knob (1=extreme, 50=balanced, 90=archival)."),
    target_kb: Optional[float] = typer.Option(None, "--target-kb", help="Optional target file size in KB (for photos)."),
    route: Optional[str] = typer.Option(None, "--route", help="Override auto-router: vector|ui|photo|speech|music|talking_head|screen|general."),
    engine: str = typer.Option("auto", "--engine", help="Photo engine: auto | neural-n1 (pure neural student) | neural-n1-diff (pure neural 1-step diffusion) | swin2sr | sd-turbo | hybrid."),
    prompt: str = typer.Option("", "--prompt", help="Optional semantic hint for diffusion decoding."),
    no_roi: bool = typer.Option(False, "--no-roi", help="Disable Layer 2 protected ROI patches (extreme mode)."),
) -> None:
    """Auto-route and compress an image, audio, or video into `.omni`."""
    with console.status(f"[bold cyan]Routing & compressing {input_path.name}...[/bold cyan]"):
        res = compress_file(
            input_path=input_path,
            output_path=output,
            quality=quality,
            target_kb=target_kb,
            route_override=route,
            photo_engine=engine,
            prompt=prompt,
            enable_roi=not no_roi,
        )

    table = Table(title=f"OmniCodec v{__version__} — Compression Summary", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Input", f"{res.input_path.name} ({_fmt_bytes(res.original_bytes)})")
    table.add_row("Output", f"{res.output_path.name} ({_fmt_bytes(res.omni_bytes)})")
    table.add_row("Size Reduction", f"[bold green]{res.compression_ratio:.1f}x smaller[/bold green]")
    table.add_row("Auto-Router", f"[yellow]{res.route.name}[/yellow]")
    table.add_row("Why", res.router_reason)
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
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output decoded file (.png, .svg, .wav, .mp4)."),
    scale: float = typer.Option(1.0, "--scale", help="Output scale factor for vector .omni files (e.g., 2.0 or 4.0)."),
    engine: Optional[str] = typer.Option(None, "--engine", help="Override photo restoration engine on decode."),
    neural_video: bool = typer.Option(False, "--neural-video", help="Run per-frame Swin2SR neural restoration on video decode."),
) -> None:
    """Decompress a `.omni` file back into a standard image, audio, or video."""
    with console.status(f"[bold cyan]Decoding {omni_path.name}...[/bold cyan]"):
        res = decompress_file(
            omni_path=omni_path,
            output_path=output,
            scale=scale,
            photo_engine_override=engine,
            neural_video_frames=neural_video,
        )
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
    """Inspect header metadata, auto-router decision, and layer-by-layer bytes of a `.omni` file."""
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
