"""Local subprocess runtime adapter (zero GPU / local CPU modules)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from runtime.adapters.base import JobResult, JobSpec, RuntimeAdapter


class LocalRuntimeAdapter(RuntimeAdapter):
    """Executes `ldc` commands directly on the local machine."""

    name = "local"

    def __init__(self, cwd: Path | None = None) -> None:
        self.cwd = cwd or Path.cwd()

    def health_check(self) -> bool:
        return self.cwd.exists()

    def submit(self, job: JobSpec) -> JobResult:
        env = os.environ.copy()
        env.update(job.env_overrides)
        proc = subprocess.run(
            job.command,
            cwd=str(self.cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=job.timeout_sec,
            check=False,
        )
        done_report = None
        if job.expected_done_file and job.expected_done_file.exists():
            done_report = json.loads(job.expected_done_file.read_text(encoding="utf-8"))
        return JobResult(
            success=proc.returncode == 0,
            return_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            done_report=done_report,
        )
