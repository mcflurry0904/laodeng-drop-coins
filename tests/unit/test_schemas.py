"""Contract validation tests for all shared schemas, mock fixtures, storage and budget."""

from __future__ import annotations

from pathlib import Path

import pytest

from ldc.shared.budget import BudgetExceededError, BudgetLedger
from ldc.shared.schemas import (
    BloggerAssetBundle,
    FeaturesPool,
    M1Manifest,
    M4BCandidatesManifest,
    ProductionRecipe,
    RoomAssetSpec,
)
from ldc.shared.storage import StorageManager

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def test_all_mock_fixtures_validate() -> None:
    M1Manifest.model_validate_json((FIXTURES_DIR / "mock_m1_manifest.json").read_text(encoding="utf-8"))
    FeaturesPool.model_validate_json((FIXTURES_DIR / "mock_features_pool.json").read_text(encoding="utf-8"))
    BloggerAssetBundle.model_validate_json((FIXTURES_DIR / "mock_blogger_asset.json").read_text(encoding="utf-8"))
    RoomAssetSpec.model_validate_json((FIXTURES_DIR / "mock_room_asset.json").read_text(encoding="utf-8"))
    ProductionRecipe.model_validate_json((FIXTURES_DIR / "mock_recipe.json").read_text(encoding="utf-8"))
    M4BCandidatesManifest.model_validate_json((FIXTURES_DIR / "mock_m4b_candidates.json").read_text(encoding="utf-8"))


def test_storage_bus_and_budget_hard_fuse(tmp_path: Path) -> None:
    sm = StorageManager(tmp_path)
    sm.ensure_bus_layout()
    assert (tmp_path / "99_ledger").is_dir()

    ledger = BudgetLedger(sm, total_cap_cny=10.0, module_caps={"m1": 6.0})
    ledger.check_and_reserve(module="m1", provider="tikhub", operation="probe", estimated_cost_cny=4.0)
    assert ledger.total_spent("m1") == 4.0

    with pytest.raises(BudgetExceededError):
        ledger.check_and_reserve(module="m1", provider="tikhub", operation="overflow", estimated_cost_cny=3.0)
