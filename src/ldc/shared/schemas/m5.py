"""M5 QC Gate, FFmpeg Phone Degradation, Label Studio Mill & Lineage Plate contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from ldc.shared.schemas.common import GenreType, utc_now


class QCGateResult(BaseModel):
    candidate_id: str
    media_rel_path: str
    mirror_face_confidence: float | None = Field(
        default=None,
        description="Hard fuse triggers if > 0.25 inside mirror region",
    )
    mirror_fuse_triggered: bool = False
    vlm_reject_score: float | None = Field(default=None, ge=0.0, le=1.0)
    vlm_reason: str = ""
    passed: bool


class HitlEvalLog(BaseModel):
    """Structured review record returned via Label Studio Webhook (with honeypot tracking)."""

    eval_id: str
    project_name: str
    task_id: str
    annotator_id: str
    is_honeypot: bool = False
    honeypot_expected: str | None = None
    annotator_choice: str
    defect_tags: list[str] = Field(default_factory=list)
    batch_honeypot_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    batch_valid: bool = True
    submitted_at: datetime = Field(default_factory=utc_now)


class LineagePlate(BaseModel):
    """Immutable factory nameplate linking full generation lineage <-> Douyin video ID."""

    schema_version: str = "1.0"
    delivery_id: str
    recipe_id: str
    blogger_id: str
    room_id: str
    genre: GenreType
    workflow_git_commit: str
    l1_lora_version: str
    l2_lora_version: str
    l3_lora_version: str
    selected_dynamic_candidate_id: str
    selected_static_candidate_ids: list[str]
    degrade_preset: str = "douyin_frontcam_v1"
    ai_disclosure_required: Literal[True] = True
    final_video_rel_path: str
    created_at: datetime = Field(default_factory=utc_now)
    # Filled manually or via M1 pullback after physical-isolated device publishing:
    douyin_video_id: str | None = None
    published_at: datetime | None = None


class DeliveryPackageManifest(BaseModel):
    """Final physical-isolation delivery bundle manifest under 06_m5_delivery/{rcp_id}/."""

    schema_version: str = "1.0"
    recipe_id: str
    created_at: datetime = Field(default_factory=utc_now)
    qc_results: list[QCGateResult] = Field(default_factory=list)
    lineage: LineagePlate
    suggested_caption: str = ""
    bgm_hint: str = ""
    ai_label_reminder: str = "请在独立真机发布页主动勾选『内容由AI生成』合规声明"
