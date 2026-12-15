"""M1 Collector & Purity Funnel Pydantic v2 contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from ldc.shared.schemas.common import GenreType, utc_now


class SeedAccount(BaseModel):
    sec_uid: str
    nickname: str = ""
    genre: GenreType
    follower_count: int = Field(default=0, ge=0)
    source: Literal["manual_seed", "wild_cooccurrence"] = "manual_seed"
    profile_url: str = ""


class CommentItem(BaseModel):
    cid: str
    aweme_id: str
    user_sec_uid: str
    text: str
    digg_count: int = 0
    sentiment_label: Literal["genuine_emotion", "call_fake", "spam_bot", "neutral"] = "neutral"
    score_delta: int = 0


class CommentPurityResult(BaseModel):
    aweme_id: str
    total_sampled: int = Field(..., ge=0)
    genuine_emotion_count: int = Field(..., ge=0)
    call_fake_count: int = Field(..., ge=0)
    spam_bot_count: int = Field(..., ge=0)
    video_purity: float = Field(..., ge=0.0, le=1.0)
    passed_threshold: bool
    top_commenter_sec_uids: list[str] = Field(default_factory=list)


class RawVideoItem(BaseModel):
    aweme_id: str
    sec_uid: str
    genre: GenreType
    duration_sec: float = Field(..., gt=0.0)
    comment_count: int = Field(..., ge=0)
    digg_count: int = Field(default=0, ge=0)
    has_shopping_cart: bool = False
    bgm_id: str = ""
    caption: str = ""
    video_rel_path: str | None = Field(default=None, description="Watermark-free mp4 path under LDC_DATA_ROOT")
    purity: CommentPurityResult | None = None


class WildSeedCandidate(BaseModel):
    sec_uid: str
    nickname: str = ""
    follower_count: int = Field(..., ge=0)
    cooccurrence_count: int = Field(..., ge=1)
    wild_seed_score: float = Field(..., ge=0.0)
    review_status: Literal["pending", "approved", "rejected"] = "pending"


class DownstreamTrace(BaseModel):
    """Cross-vertical audience life traces (depth=1 only) fed to M3 async branch."""

    commenter_sec_uid: str
    privacy_public: bool
    ip_location: str = ""
    signature: str = ""
    cross_vertical_tags: list[str] = Field(default_factory=list)
    followed_sample_uids: list[str] = Field(default_factory=list)


class M1Manifest(BaseModel):
    schema_version: str = "1.0"
    run_id: str
    created_at: datetime = Field(default_factory=utc_now)
    downstream_depth: Literal[1] = 1
    seeds: list[SeedAccount] = Field(default_factory=list)
    qualified_videos: list[RawVideoItem] = Field(default_factory=list)
    wild_seed_candidates: list[WildSeedCandidate] = Field(default_factory=list)
    downstream_traces: list[DownstreamTrace] = Field(default_factory=list)
    cost_per_qualified_video_cny: float | None = None
