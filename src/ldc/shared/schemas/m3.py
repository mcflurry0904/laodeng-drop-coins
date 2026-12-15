"""M3 Deterministic 1+N Recipe Machine & Async Audience Insight contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from ldc.shared.schemas.common import GenreType, utc_now


class RecipeStaticSlot(BaseModel):
    slot_index: int = Field(..., ge=1)
    shot_mode: Literal["mirror_front_outfit", "mirror_back_reflection", "selfie_closeup"]
    outfit_prompt: str
    pose_prompt: str
    lighting_variant: str = "warm_bedroom_ceiling"
    positive_prompt: str
    negative_prompt: str
    source_feature_ids: list[str] = Field(default_factory=list)
    seed: int = Field(..., ge=0)


class RecipeDynamicSlot(BaseModel):
    duration_sec: int = Field(default=5, ge=5, le=10)
    resolution: tuple[int, int] = (720, 1280)
    fps: int = 16
    camera_template_id: str
    micro_expression_script: str
    positive_prompt: str
    negative_prompt: str
    zero_hand_enforced: Literal[True] = True
    seed: int = Field(..., ge=0)


class ProductionRecipe(BaseModel):
    schema_version: str = "1.0"
    recipe_id: str
    created_at: datetime = Field(default_factory=utc_now)
    genre: GenreType
    blogger_id: str
    room_id: str
    workflow_git_commit: str = Field(..., description="Git commit hash pinning workflows/*.json")
    l1_lora_version: str
    l2_lora_version: str
    l3_lora_version: str
    dynamic_slot: RecipeDynamicSlot
    static_slots: list[RecipeStaticSlot] = Field(..., min_length=1)
    bgm_hint: str = ""
    minimal_caption_draft: str = ""
    blacklist_verified: Literal[True] = True
    sampling_bucket: Literal["exploit_80", "explore_20"] = "exploit_80"


class CooldownState(BaseModel):
    """Tracks recently used feature IDs to enforce 7-day anti-repetition cooldown."""

    updated_at: datetime = Field(default_factory=utc_now)
    cooldown_days: int = 7
    feature_last_used: dict[str, datetime] = Field(default_factory=dict)


class AudienceInsightReport(BaseModel):
    """Offline slow-cycle async branch output: List A (positive) & List B (negative)."""

    report_id: str
    created_at: datetime = Field(default_factory=utc_now)
    genre: GenreType
    positive_feature_combos_a: list[str] = Field(
        default_factory=list,
        description="List A: visual/vibe combinations triggering genuine emotional comments",
    )
    negative_fake_triggers_b: list[str] = Field(
        default_factory=list,
        description="List B: visual artifacts triggering fake/AI/netphoto callouts",
    )
    review_status: Literal["pending", "approved", "rejected"] = "pending"
