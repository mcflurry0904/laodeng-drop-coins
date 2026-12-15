"""M4-A Zero-Infringement Identity Sculpting, Anti-Collision & Layered LoRA contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from ldc.shared.schemas.common import AssetRef, GenreType, utc_now


class AntiCollisionRecord(BaseModel):
    """Mathematical proof that Master_Face does not collide with any real seed face."""

    model_name: str = "insightface_buffalo_l"
    checked_seed_count: int = Field(..., ge=1)
    max_cosine_similarity: float = Field(..., ge=0.0, le=1.0)
    threshold: float = 0.35
    passed: bool
    closest_seed_id: str = ""
    verified_at: datetime = Field(default_factory=utc_now)


class OrthoEvalResult(BaseModel):
    """Cross-lighting/cross-scene identity consistency validation for L2 LoRA."""

    test_scene_count: int = Field(..., ge=1)
    min_pairwise_cosine: float = Field(..., ge=0.0, le=1.0)
    mean_pairwise_cosine: float = Field(..., ge=0.0, le=1.0)
    threshold: float = 0.62
    passed: bool


class LoraArtifact(BaseModel):
    layer: Literal["l1_style", "l2_identity", "l3_motion"]
    asset: AssetRef
    base_model: str
    trigger_word: str = ""
    train_image_or_clip_count: int = Field(..., ge=1)
    trainer_backend: str = "ai-toolkit"


class BloggerAssetBundle(BaseModel):
    """Locked per-blogger digital identity bundle stored under 04_assets_locked/bloggers/{id}/."""

    schema_version: str = "1.0"
    blogger_id: str
    display_alias: str
    genre: GenreType
    locked_room_id: str
    master_face: AssetRef
    body_betas_path: AssetRef = Field(..., description="10-dim SMPL-X petite body shape vector (.npy)")
    anti_collision: AntiCollisionRecord
    l2_identity_lora: LoraArtifact
    l1_style_lora: LoraArtifact | None = None
    l3_motion_lora: LoraArtifact | None = None
    ortho_eval: OrthoEvalResult | None = None
    locked_at: datetime = Field(default_factory=utc_now)
