"""Common Pydantic v2 enums and shared contract models."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RunMode(str, Enum):
    UNIT = "unit"
    SMOKE = "smoke"
    PROD = "prod"


class GenreType(str, Enum):
    JINGSHEN_XIAOMEI = "jingshen_xiaomei"
    JINGZHI_GIRL = "jingzhi_girl"


class AssetRef(BaseModel):
    """Relative asset reference inside LDC_DATA_ROOT (OSS/Drive agnostic)."""

    rel_path: str = Field(..., description="Relative path inside LDC_DATA_ROOT")
    sha256: str | None = Field(default=None, description="Optional integrity digest")
    version: str = Field(default="v1", description="Semantic or tag version")


class BudgetEntry(BaseModel):
    """Atomic spend entry stored in 99_ledger/budget_ledger.json."""

    timestamp: datetime = Field(default_factory=utc_now)
    module: str
    provider: str  # tikhub | llm | vlm | gpu
    operation: str
    cost_cny: float = Field(..., ge=0.0)
    units: int = Field(default=1, ge=0)
    note: str = ""


class ContactSheetItem(BaseModel):
    """Single tile metadata rendered onto a verification contact_sheet.jpg."""

    item_id: str
    image_rel_path: str
    label: str
    score: float | None = None
    passed: bool = True


class DoneReport(BaseModel):
    """Standard completion marker written as _DONE.json by every batch run."""

    module: str
    run_id: str
    mode: RunMode
    status: str = Field(..., pattern="^(success|partial|failed|budget_halted)$")
    started_at: datetime
    finished_at: datetime = Field(default_factory=utc_now)
    elapsed_sec: float = Field(..., ge=0.0)
    peak_vram_gb: float | None = None
    outputs: list[str] = Field(default_factory=list, description="Relative output paths under LDC_DATA_ROOT")
    contact_sheet_rel_path: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    budget_spent_cny: float = Field(default=0.0, ge=0.0)
    error_message: str | None = None
