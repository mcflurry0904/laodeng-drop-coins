"""M4-B Fixed Room Asset & 1+N Headless Rendering Candidate contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from ldc.shared.schemas.common import AssetRef, utc_now


class MirrorCalibration(BaseModel):
    """Physical optical constants for mirror-reflection geometry."""

    camera_to_subject_m: float = Field(..., gt=0.0, description="D1: camera to subject distance (m)")
    subject_to_mirror_m: float = Field(..., gt=0.0, description="D2: subject to mirror distance (m)")
    scale_ratio_k: float = Field(..., gt=0.0, le=1.0, description="k = D1 / (D1 + 2 * D2)")
    vertical_offset_px: int = Field(default=0, description="Delta-y from slight camera pitch")
    mirror_blur_radius_px: float = Field(default=2.2, ge=0.0)
    glass_reflectance: float = Field(default=0.88, ge=0.5, le=1.0)


class RoomAssetSpec(BaseModel):
    """Locked fixed-bedroom asset kit stored under 04_assets_locked/rooms/{room_id}/."""

    schema_version: str = "1.0"
    room_id: str
    description: str = ""
    clean_plates: dict[str, AssetRef] = Field(
        ...,
        description="Lighting variant name -> clean background plate path",
    )
    mirror_mask: AssetRef
    foreground_zone_mask: AssetRef
    mirror_surface_map: AssetRef | None = None
    calibration: MirrorCalibration


class CandidateMediaItem(BaseModel):
    candidate_id: str
    media_type: Literal["static_mirror", "closeup_firstframe", "dynamic_i2v"]
    slot_index: int = Field(..., ge=0)
    media_rel_path: str
    seed: int
    workflow_file: str
    elapsed_sec: float = Field(default=0.0, ge=0.0)


class M4BCandidatesManifest(BaseModel):
    schema_version: str = "1.0"
    recipe_id: str
    blogger_id: str
    room_id: str
    created_at: datetime = Field(default_factory=utc_now)
    workflow_git_commit: str
    vram_cleared_between_passes: bool = True
    static_candidates: list[CandidateMediaItem] = Field(default_factory=list)
    dynamic_candidates: list[CandidateMediaItem] = Field(default_factory=list)
    contact_sheet_rel_path: str | None = None
