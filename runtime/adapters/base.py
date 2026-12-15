"""Agent-agnostic compute runtime adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class JobSpec:
    """Standardized job specification dispatched to any compute target."""

    module: str
    command: list[str]
    mode: str = "smoke"
    gpu_tier: str = "cpu"  # cpu | l4 | a100
    expected_done_file: Path | None = None
    env_overrides: dict[str, str] = field(default_factory=dict)
    timeout_sec: int = 3600


@dataclass(slots=True)
class JobResult:
    """Result returned by a RuntimeAdapter."""

    success: bool
    return_code: int
    stdout: str = ""
    stderr: str = ""
    done_report: dict[str, Any] | None = None
    instructions: str = ""


class RuntimeAdapter(ABC):
    """Abstract base class decoupling business modules from execution environments."""

    name: str = "base"

    @abstractmethod
    def submit(self, job: JobSpec) -> JobResult:
        """Run or dispatch the job and return its execution result."""

    @abstractmethod
    def health_check(self) -> bool:
        """Verify whether the target runtime is reachable and ready."""
