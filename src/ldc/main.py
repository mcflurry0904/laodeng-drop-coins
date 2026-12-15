"""Unified `ldc` CLI entrypoint exposing `run`, `serve`, and `smoke`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from ldc.modules.m4a_identity.cli import run_m4a
from ldc.shared.schemas.common import RunMode
from ldc.shared.storage import StorageManager

app = typer.Typer(
    name="ldc",
    help="laodeng-drop-coins: Silicon Video Blogger AIGC Factory CLI.",
    no_args_is_help=True,
)
run_app = typer.Typer(help="Run one-shot module batch pipelines (`unit` | `smoke` | `prod`).")
serve_app = typer.Typer(help="Start long-running module services or GPU engine daemons.")
app.add_typer(run_app, name="run")
app.add_typer(serve_app, name="serve")

console = Console()


@app.command("init-bus")
def init_bus(
    data_root: Annotated[str | None, typer.Option(help="Override LDC_DATA_ROOT")] = None,
) -> None:
    """Initialize the 8-folder asset bus directory layout inside LDC_DATA_ROOT."""
    sm = StorageManager(data_root)
    root = sm.ensure_bus_layout()
    console.print(f"[green]Initialized LDC asset bus at:[/green] {root}")


@app.command("smoke")
def smoke(
    config: Annotated[Path, typer.Option(help="Path to smoke config YAML")] = Path(
        "configs/smoke.yaml"
    ),
    gpu_target: Annotated[str, typer.Option(help="GPU execution target: local | colab | ssh")] = (
        "colab"
    ),
) -> None:
    """Inspect or trigger the end-to-end `--mode smoke` pipeline."""
    from ldc.pipelines.smoke_runner import run_smoke_plan

    summary = run_smoke_plan(config, gpu_target=gpu_target)
    console.print("[cyan]Smoke Orchestrator Plan Ready:[/cyan]")
    console.print(summary)


run_app.command("m4a")(run_m4a)


@serve_app.command("m4a-sculpt")
def serve_m4a_sculpt_cmd(
    host: Annotated[str, typer.Option(help="Bind host")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Bind port")] = 8041,
    mode: Annotated[RunMode, typer.Option(help="Service mode")] = RunMode.PROD,
    data_root: Annotated[str | None, typer.Option(help="Override LDC_DATA_ROOT")] = None,
    comfy_host: Annotated[str, typer.Option(help="ComfyUI host")] = "127.0.0.1",
    comfy_port: Annotated[int, typer.Option(help="ComfyUI port")] = 8188,
) -> None:
    """Start the hot-resident M4-A face sculpting FastAPI server."""
    from ldc.modules.m4a_identity.service import serve_m4a_sculpt

    serve_m4a_sculpt(
        host=host,
        port=port,
        mode=mode,
        data_root=data_root,
        comfy_host=comfy_host,
        comfy_port=comfy_port,
    )


@run_app.command("status")
def run_status() -> None:
    """Show available module slots registered under `ldc run`."""
    console.print(
        "Module slots to register via prompts/01..06: "
        "m1, m2, m3, m4a, m4b, m5"
    )


@serve_app.command("status")
def serve_status() -> None:
    """Show service/daemon slots registered under `ldc serve`."""
    console.print(
        "Service/daemon slots: m3-api, m4a-sculpt, m4b-comfy, m5-webhook"
    )


if __name__ == "__main__":
    app()
