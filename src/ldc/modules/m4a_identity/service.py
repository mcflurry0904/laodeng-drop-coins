"""Optional hot-resident FastAPI service for M4-A face sculpting (`ldc serve m4a-sculpt`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

import typer
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ldc.modules.m4a_identity.anti_collision import EmbeddingProvider
from ldc.modules.m4a_identity.face_sculpt import SculptCandidate
from ldc.modules.m4a_identity.pipeline import M4AConfig, M4APipeline
from ldc.shared.comfy_client import ComfyClient
from ldc.shared.schemas.common import GenreType, RunMode
from ldc.shared.schemas.m4a import AntiCollisionRecord
from ldc.shared.storage import StorageManager


class HealthResponse(BaseModel):
    status: str = "ok"
    module: str = "m4a_identity"
    mode: RunMode


class SculptServiceRequest(BaseModel):
    blogger_id: str
    genre: GenreType = GenreType.JINGSHEN_XIAOMEI
    count: int = Field(default=4, ge=1, le=16)
    seed: int = 1001
    extra_defects: list[str] = Field(default_factory=list)
    prompt_override: str = ""


class SculptServiceResponse(BaseModel):
    blogger_id: str
    candidates: list[SculptCandidate]
    body_betas_rel_path: str
    contact_sheet_rel_path: str


class AntiCollisionServiceRequest(BaseModel):
    blogger_id: str
    master_face_rel_path: str


def create_m4a_sculpt_app(
    *,
    storage: StorageManager | None = None,
    comfy_client: ComfyClient | None = None,
    mode: RunMode = RunMode.PROD,
    embedding_provider: EmbeddingProvider | None = None,
    vram_probe: Callable[[], float | None] | None = None,
) -> FastAPI:
    """Create FastAPI app for hot-resident face sculpting on Colab L4/A100."""
    sm = storage or StorageManager()
    sm.ensure_bus_layout()
    pipeline = M4APipeline(
        storage=sm,
        config=M4AConfig(),
        comfy_client=comfy_client,
        embedding_provider=embedding_provider,
        vram_probe=vram_probe,
    )

    app = FastAPI(title="LDC M4-A Sculpt Service", version="0.1.0")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(mode=mode)

    @app.post("/sculpt", response_model=SculptServiceResponse)
    def sculpt(req: SculptServiceRequest) -> SculptServiceResponse:
        try:
            cands, betas_path, cs_path = pipeline.run_sculpt(
                blogger_id=req.blogger_id,
                genre=req.genre,
                mode=mode,
                count=req.count,
                seed=req.seed,
                extra_defects=req.extra_defects,
                prompt_override=req.prompt_override,
            )
            return SculptServiceResponse(
                blogger_id=req.blogger_id,
                candidates=cands,
                body_betas_rel_path=str(betas_path.relative_to(sm.root)).replace("\\", "/"),
                contact_sheet_rel_path=str(cs_path.relative_to(sm.root)).replace("\\", "/"),
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/anti-collision", response_model=AntiCollisionRecord)
    def anti_collision(req: AntiCollisionServiceRequest) -> AntiCollisionRecord:
        try:
            ev, _ = pipeline.run_anti_collision(
                blogger_id=req.blogger_id,
                master_face_rel_path=req.master_face_rel_path,
                mode=mode,
            )
            return ev.record
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/free-vram")
    def free_vram() -> dict[str, str]:
        if comfy_client is not None and mode != RunMode.UNIT:
            comfy_client.free_vram()
        return {"status": "vram_freed"}

    return app


def serve_m4a_sculpt(
    host: Annotated[str, typer.Option(help="Bind host")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Bind port")] = 8041,
    mode: Annotated[RunMode, typer.Option(help="Service mode")] = RunMode.PROD,
    data_root: Annotated[str | None, typer.Option(help="Override LDC_DATA_ROOT")] = None,
    comfy_host: Annotated[str, typer.Option(help="ComfyUI host")] = "127.0.0.1",
    comfy_port: Annotated[int, typer.Option(help="ComfyUI port")] = 8188,
) -> None:
    """Start the hot-resident M4-A face sculpting FastAPI server."""
    sm = StorageManager(data_root)
    comfy = ComfyClient(host=comfy_host, port=comfy_port) if mode != RunMode.UNIT else None
    fastapi_app = create_m4a_sculpt_app(storage=sm, comfy_client=comfy, mode=mode)
    uvicorn.run(fastapi_app, host=host, port=port)
