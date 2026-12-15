"""End-to-end smoke test orchestrator (`ldc smoke`).

To be wired once M1~M5 pass independent verification (see prompts/07_dev_smoke_integration.md).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ldc.shared.storage import StorageManager
from runtime.adapters.colab_cli import ColabRuntimeAdapter
from runtime.adapters.local import LocalRuntimeAdapter


def load_smoke_config(config_path: Path) -> dict[str, Any]:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def run_smoke_plan(config_path: Path, gpu_target: str = "colab") -> dict[str, Any]:
    """Validate smoke configuration and ensure LDC_DATA_ROOT layout exists."""
    cfg = load_smoke_config(config_path)
    storage = StorageManager()
    storage.ensure_bus_layout()
    local_adapter = LocalRuntimeAdapter()
    gpu_adapter = ColabRuntimeAdapter() if gpu_target == "colab" else local_adapter
    return {
        "run_id": cfg.get("run_id", "smoke_001"),
        "data_root": str(storage.root),
        "local_ready": local_adapter.health_check(),
        "gpu_target": gpu_adapter.name,
        "stages": ["m1_collector", "m2_cleaner", "m3_recipe", "m4a_identity", "m4b_renderer", "m5_delivery"],
    }
