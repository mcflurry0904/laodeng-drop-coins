"""Typer CLI entrypoint for M4-A (`ldc run m4a`)."""

from __future__ import annotations

import time
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console

from ldc.modules.m4a_identity.pipeline import M4AConfig, M4APipeline
from ldc.shared.comfy_client import ComfyClient
from ldc.shared.schemas.common import GenreType, RunMode, utc_now
from ldc.shared.storage import StorageManager

console = Console()


class M4AStep(str, Enum):
    INDEX_SEEDS = "index-seeds"
    SCULPT = "sculpt"
    ANTI_COLLISION = "anti-collision"
    FISSION = "fission"
    TRAIN = "train"
    VERIFY_LOCKED = "verify-locked"
    ALL = "all"


def run_m4a(
    step: Annotated[M4AStep, typer.Option(help="M4-A sub-step to execute")] = M4AStep.ALL,
    mode: Annotated[RunMode, typer.Option(help="Execution mode: unit | smoke | prod")] = RunMode.UNIT,
    blogger_id: Annotated[str, typer.Option(help="Target blogger ID")] = "blogger_smoke_001",
    display_alias: Annotated[str, typer.Option(help="Blogger display alias")] = "晚风小妹儿",
    genre: Annotated[GenreType, typer.Option(help="Blogger genre")] = GenreType.JINGSHEN_XIAOMEI,
    room_id: Annotated[str, typer.Option(help="Locked room ID")] = "room_smoke_001",
    layer: Annotated[
        Literal["l1_style", "l2_identity", "l3_motion"],
        typer.Option(help="LoRA layer for --step train"),
    ] = "l2_identity",
    data_root: Annotated[str | None, typer.Option(help="Override LDC_DATA_ROOT")] = None,
    config: Annotated[Path, typer.Option(help="Path to base config YAML")] = Path("configs/base.yaml"),
    seed_dir: Annotated[Path | None, typer.Option(help="Optional seed frames directory")] = None,
    cache_path: Annotated[Path | None, typer.Option(help="Optional seed_embeddings.npz path")] = None,
    master_face: Annotated[str | None, typer.Option(help="Relative path to Master_Face.png")] = None,
    comfy_host: Annotated[str, typer.Option(help="ComfyUI host")] = "127.0.0.1",
    comfy_port: Annotated[int, typer.Option(help="ComfyUI port")] = 8188,
    run_id: Annotated[str | None, typer.Option(help="Optional run ID")] = None,
) -> None:
    """Run M4-A zero-infringement face sculpting, anti-collision, fission, and LoRA training."""
    storage = StorageManager(data_root)
    storage.ensure_bus_layout()
    cfg = M4AConfig.from_yaml(config)
    comfy = ComfyClient(host=comfy_host, port=comfy_port) if mode != RunMode.UNIT else None
    pipeline = M4APipeline(storage=storage, config=cfg, comfy_client=comfy)

    t0 = time.monotonic()
    started_at = utc_now()
    resolved_master = master_face or f"04_assets_locked/bloggers/{blogger_id}/Master_Face.png"
    rid = run_id or f"m4a_{step.value}_{blogger_id}_{mode.value}"

    try:
        if step == M4AStep.INDEX_SEEDS:
            _cache, report = pipeline.run_index_seeds(
                mode=mode,
                seed_dir=seed_dir,
                cache_path=cache_path,
            )
            console.print(
                f"[green]Indexed {report.valid_faces}/{report.total_images} seed faces[/green] "
                f"(skipped={report.skipped_count}) -> {report.cache_path}"
            )
            return

        if step == M4AStep.ALL:
            bundle, _report = pipeline.run_full(
                blogger_id=blogger_id,
                display_alias=display_alias,
                genre=genre,
                locked_room_id=room_id,
                mode=mode,
                seed_dir=seed_dir,
                run_id=rid,
            )
            console.print(
                f"[green]M4-A full pipeline complete[/green]: blogger={bundle.blogger_id}, "
                f"anti_collision={bundle.anti_collision.max_cosine_similarity:.4f}, "
                f"ortho={bundle.ortho_eval.min_pairwise_cosine if bundle.ortho_eval else 'N/A'}"
            )
            return

        if step == M4AStep.VERIFY_LOCKED:
            bundle, cs_path, _ = pipeline.run_verify_locked(
                blogger_id=blogger_id,
                mode=mode,
                display_alias=display_alias,
                genre=genre,
                locked_room_id=room_id,
                run_id=rid,
            )
            console.print(
                f"[green]M4-A verify-locked passed[/green]: {bundle.blogger_id} -> {cs_path}"
            )
            return

        if step == M4AStep.SCULPT:
            cands, betas_path, cs_path = pipeline.run_sculpt(
                blogger_id=blogger_id,
                genre=genre,
                mode=mode,
            )
            pipeline.write_done_report(
                blogger_id=blogger_id,
                run_id=rid,
                mode=mode,
                status="success",
                started_at=started_at,
                elapsed_sec=time.monotonic() - t0,
                outputs=[c.image_rel_path for c in cands]
                + [str(betas_path.relative_to(storage.root)).replace("\\", "/")],
                contact_sheet_rel_path=str(cs_path.relative_to(storage.root)).replace("\\", "/"),
            )
            console.print(f"[green]Sculpted {len(cands)} candidates[/green] -> {cs_path}")
            return

        if step == M4AStep.ANTI_COLLISION:
            sculpt_dir = storage.resolve(f"04_assets_locked/bloggers/{blogger_id}/work/sculpt")
            has_sculpts = sculpt_dir.exists() and any(sculpt_dir.iterdir())
            if master_face is None and has_sculpts:
                batch, cs_path = pipeline.run_batch_anti_collision(
                    blogger_id=blogger_id,
                    mode=mode,
                    seed_dir=seed_dir,
                )
                pipeline.write_done_report(
                    blogger_id=blogger_id,
                    run_id=rid,
                    mode=mode,
                    status="success" if batch.passed_count >= 1 else "failed",
                    started_at=started_at,
                    elapsed_sec=time.monotonic() - t0,
                    outputs=[
                        f"04_assets_locked/bloggers/{blogger_id}/work/anti_collision_batch.json"
                    ],
                    contact_sheet_rel_path=str(cs_path.relative_to(storage.root)).replace(
                        "\\", "/"
                    ),
                    metrics={
                        "total_candidates": batch.total_candidates,
                        "passed_count": batch.passed_count,
                        "best_candidate_id": batch.best_candidate_id,
                    },
                )
                for r in batch.results:
                    score_str = (
                        f"{r.max_cosine_similarity:.4f}"
                        if r.max_cosine_similarity is not None
                        else "N/A"
                    )
                    console.print(
                        f"  {r.candidate_id}: max_cos={score_str} "
                        f"passed={r.passed} ({r.closest_seed_id or r.error})"
                    )
                console.print(
                    f"Batch anti-collision: {batch.passed_count}/{batch.total_candidates} passed "
                    f"(best={batch.best_candidate_id}) -> {cs_path}"
                )
                if batch.passed_count == 0:
                    raise typer.Exit(code=1)
                return

            ev, cs_path = pipeline.run_anti_collision(
                blogger_id=blogger_id,
                master_face_rel_path=resolved_master,
                mode=mode,
                seed_dir=seed_dir,
            )
            pipeline.write_done_report(
                blogger_id=blogger_id,
                run_id=rid,
                mode=mode,
                status="success" if ev.record.passed else "failed",
                started_at=started_at,
                elapsed_sec=time.monotonic() - t0,
                outputs=[resolved_master],
                contact_sheet_rel_path=str(cs_path.relative_to(storage.root)).replace("\\", "/"),
                metrics={"max_cosine_similarity": ev.record.max_cosine_similarity},
            )
            console.print(
                f"Anti-collision passed={ev.record.passed} "
                f"(max_cos={ev.record.max_cosine_similarity:.4f}) -> {cs_path}"
            )
            if not ev.record.passed:
                raise typer.Exit(code=1)
            return

        if step == M4AStep.FISSION:
            summary, cs_path = pipeline.run_fission(
                blogger_id=blogger_id,
                master_face_rel_path=resolved_master,
                trigger_word=f"ldc_{blogger_id}",
                mode=mode,
            )
            pipeline.write_done_report(
                blogger_id=blogger_id,
                run_id=rid,
                mode=mode,
                status="success",
                started_at=started_at,
                elapsed_sec=time.monotonic() - t0,
                outputs=[summary.dataset_rel_dir],
                contact_sheet_rel_path=str(cs_path.relative_to(storage.root)).replace("\\", "/"),
                metrics={"kept_count": summary.kept_count},
            )
            console.print(
                f"[green]Fission curated {summary.kept_count}/{summary.total_candidates}[/green]"
            )
            return

        if step == M4AStep.TRAIN:
            train_res, ortho_eval, cs_path = pipeline.run_train(
                blogger_id=blogger_id,
                layer=layer,
                mode=mode,
            )
            pipeline.write_done_report(
                blogger_id=blogger_id,
                run_id=rid,
                mode=mode,
                status="success",
                started_at=started_at,
                elapsed_sec=time.monotonic() - t0,
                peak_vram_gb=train_res.detected_vram_gb or None,
                outputs=[train_res.artifact.asset.rel_path, train_res.config_rel_path],
                contact_sheet_rel_path=str(cs_path.relative_to(storage.root)).replace("\\", "/"),
                metrics={"ortho_min_pairwise": ortho_eval.min_pairwise_cosine if ortho_eval else None},
            )
            console.print(f"[green]Trained {layer}[/green] -> {train_res.artifact.asset.rel_path}")
    except typer.Exit:
        raise
    except Exception as exc:
        pipeline.write_done_report(
            blogger_id=blogger_id,
            run_id=rid,
            mode=mode,
            status="failed",
            started_at=started_at,
            elapsed_sec=time.monotonic() - t0,
            outputs=[],
            error_message=str(exc),
        )
        console.print(f"[red]M4-A failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
