"""Remote SSH GPU runtime adapter (for future migration to AutoDL / RunPod)."""

from __future__ import annotations

import shlex
import subprocess

from runtime.adapters.base import JobResult, JobSpec, RuntimeAdapter


class SshGpuRuntimeAdapter(RuntimeAdapter):
    """Dispatches `ldc` commands to a remote GPU host over SSH."""

    name = "ssh"

    def __init__(self, host: str, user: str = "root", port: int = 22, remote_workdir: str = "/root/laodeng-drop-coins") -> None:
        self.host = host
        self.user = user
        self.port = port
        self.remote_workdir = remote_workdir

    def health_check(self) -> bool:
        if not self.host:
            return False
        proc = subprocess.run(
            ["ssh", "-p", str(self.port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", f"{self.user}@{self.host}", "echo ok"],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0

    def submit(self, job: JobSpec) -> JobResult:
        env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in job.env_overrides.items())
        cmd_str = " ".join(shlex.quote(arg) for arg in job.command)
        remote_cmd = f"cd {shlex.quote(self.remote_workdir)} && {env_prefix} {cmd_str}".strip()
        proc = subprocess.run(
            ["ssh", "-p", str(self.port), f"{self.user}@{self.host}", remote_cmd],
            capture_output=True,
            text=True,
            timeout=job.timeout_sec,
            check=False,
        )
        return JobResult(
            success=proc.returncode == 0,
            return_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
