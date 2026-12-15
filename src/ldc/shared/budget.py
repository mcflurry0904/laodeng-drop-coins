"""Global budget ledger with atomic hard circuit-breaker (MVP JSON -> Prod PG)."""

from __future__ import annotations

import json
from pathlib import Path

from ldc.shared.schemas.common import BudgetEntry
from ldc.shared.storage import StorageManager


class BudgetExceededError(RuntimeError):
    """Raised when a paid API/GPU operation would exceed configured cap."""


class BudgetLedger:
    """File-backed budget tracker enforcing hard spend caps before any paid API call."""

    LEDGER_REL_PATH = "99_ledger/budget_ledger.json"

    def __init__(self, storage: StorageManager, total_cap_cny: float = 300.0, module_caps: dict[str, float] | None = None) -> None:
        self.storage = storage
        self.total_cap_cny = total_cap_cny
        self.module_caps = module_caps or {}

    @property
    def ledger_path(self) -> Path:
        return self.storage.resolve(self.LEDGER_REL_PATH)

    def _load_entries(self) -> list[BudgetEntry]:
        if not self.ledger_path.exists():
            return []
        raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        return [BudgetEntry.model_validate(item) for item in raw]

    def _save_entries(self, entries: list[BudgetEntry]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps([e.model_dump(mode="json") for e in entries], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.ledger_path)

    def total_spent(self, module: str | None = None) -> float:
        entries = self._load_entries()
        if module is None:
            return round(sum(e.cost_cny for e in entries), 6)
        return round(sum(e.cost_cny for e in entries if e.module == module), 6)

    def check_and_reserve(
        self,
        *,
        module: str,
        provider: str,
        operation: str,
        estimated_cost_cny: float,
        units: int = 1,
        note: str = "",
    ) -> BudgetEntry:
        """Check global & module caps and atomically append spend record."""
        if estimated_cost_cny < 0:
            raise ValueError("estimated_cost_cny must be >= 0")

        entries = self._load_entries()
        current_total = sum(e.cost_cny for e in entries)
        if current_total + estimated_cost_cny > self.total_cap_cny:
            raise BudgetExceededError(
                f"Global budget cap exceeded: spent={current_total:.2f}, "
                f"requested={estimated_cost_cny:.2f}, cap={self.total_cap_cny:.2f} CNY"
            )

        mod_cap = self.module_caps.get(module)
        if mod_cap is not None:
            current_mod = sum(e.cost_cny for e in entries if e.module == module)
            if current_mod + estimated_cost_cny > mod_cap:
                raise BudgetExceededError(
                    f"Module `{module}` cap exceeded: spent={current_mod:.2f}, "
                    f"requested={estimated_cost_cny:.2f}, cap={mod_cap:.2f} CNY"
                )

        entry = BudgetEntry(
            module=module,
            provider=provider,
            operation=operation,
            cost_cny=estimated_cost_cny,
            units=units,
            note=note,
        )
        entries.append(entry)
        self._save_entries(entries)
        return entry
