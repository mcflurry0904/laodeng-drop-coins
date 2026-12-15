"""M2 Cleaner, 1+N Shot Splitter & Feature Tagger Pydantic v2 contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from ldc.shared.schemas.common import GenreType, utc_now


class OpticalDefects(BaseModel):
    light_source: str
    lens_trait: str
    surface_artifact: str


class StylingAndPose(BaseModel):
    makeup_hair: str
    outfit: str
    occlusion_trick: str = ""


class RiskFlags(BaseModel):
    over_polished_netphoto_score: float = Field(..., ge=0.0, le=1.0)
    nsfw_edge_risk_score: float = Field(..., ge=0.0, le=1.0)


class CameraMotionTemplate(BaseModel):
    template_id: str
    label: str
    pitch_range_deg: tuple[float, float] = (-5.0, 5.0)
    yaw_range_deg: tuple[float, float] = (-8.0, 8.0)
    roll_range_deg: tuple[float, float] = (-4.0, 4.0)
    micro_jitter_hz: float = Field(default=0.8, ge=0.0)


class CleanedFeatureItem(BaseModel):
    feature_id: str
    source_aweme_id: str
    source_sec_uid: str
    shot_type: Literal["mirror_full_body", "closeup_dynamic", "selfie_static"]
    genre_fit: GenreType
    media_rel_path: str
    optical_defects: OpticalDefects
    environment_clutter: list[str] = Field(default_factory=list)
    styling_and_pose: StylingAndPose
    dynamic_timeline: str = ""
    camera_template_id: str | None = None
    training_caption: str = Field(..., description="Physical-cause caption for L1/L3 fine-tuning")
    risk_flags: RiskFlags
    weight_score: float = Field(default=1.0, ge=0.0)


class DatasetPackManifest(BaseModel):
    """Orthogonal fine-tuning dataset packing manifest (L1 & L3 only; L2 never uses real faces)."""

    l1_style_dir: str
    l1_image_count: int = Field(default=0, ge=0)
    l1_max_per_blogger_enforced: int = 5
    l3_motion_dir: str
    l3_clip_count: int = Field(default=0, ge=0)
    l3_resolution: tuple[int, int] = (720, 1280)
    l3_fps: int = 16
    edge_review_queue_paths: list[str] = Field(
        default_factory=list,
        description="High-purity samples rejected by hard filters sent to Label Studio anti-overclean review",
    )


class FeaturesPool(BaseModel):
    schema_version: str = "1.0"
    run_id: str
    created_at: datetime = Field(default_factory=utc_now)
    items: list[CleanedFeatureItem] = Field(default_factory=list)
    camera_templates: list[CameraMotionTemplate] = Field(default_factory=list)
    dataset_pack: DatasetPackManifest
