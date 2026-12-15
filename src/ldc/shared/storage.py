"""Unified storage abstraction over LDC_DATA_ROOT (MVP: Local/Drive; Prod: OSS/S3)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

BUS_DIRS = (
    "00_models_cache",
    "01_m1_raw",
    "02_m2_features",
    "03_m3_recipes",
    "04_assets_locked",
    "05_m4_candidates",
    "06_m5_delivery",
    "99_ledger",
)


class StorageManager:
    """Path resolver and typed JSON I/O over LDC_DATA_ROOT."""

    def __init__(self, root: str | Path | None = None) -> None:
        raw_root = root or os.environ.get("LDC_DATA_ROOT") or "./data_local"
        self.root = Path(raw_root).expanduser().resolve()

    def ensure_bus_layout(self) -> Path:
        """Initialize the standard 8-folder asset bus under LDC_DATA_ROOT."""
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in BUS_DIRS:
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        return self.root

    def resolve(self, rel_path: str | Path) -> Path:
        """Resolve a relative bus path safely inside LDC_DATA_ROOT."""
        target = (self.root / rel_path).resolve()
        if not str(target).startswith(str(self.root)):
            raise ValueError(f"Path escapes LDC_DATA_ROOT: {rel_path}")
        return target

    def write_model(self, rel_path: str | Path, model: BaseModel) -> Path:
        target = self.resolve(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(model.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(target)
        return target

    def read_model(self, rel_path: str | Path, model_cls: type[T]) -> T:
        target = self.resolve(rel_path)
        return model_cls.model_validate_json(target.read_text(encoding="utf-8"))

    def append_jsonl(self, rel_path: str | Path, model: BaseModel) -> Path:
        target = self.resolve(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(model.model_dump_json() + "\n")
        return target

    def write_json_cache(self, rel_path: str | Path, payload: dict | list) -> Path:
        target = self.resolve(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    def read_json_cache(self, rel_path: str | Path) -> dict | list | None:
        target = self.resolve(rel_path)
        if not target.exists():
            return None
        return json.loads(target.read_text(encoding="utf-8"))
