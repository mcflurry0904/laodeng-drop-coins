"""Agent-agnostic Colab adapter supporting CLI dispatch or stateless notebook handoff."""

from __future__ import annotations

import shlex

from runtime.adapters.base import JobResult, JobSpec, RuntimeAdapter


class ColabRuntimeAdapter(RuntimeAdapter):
    """Generates reproducible Colab execution payloads without coupling to any specific Agent."""

    name = "colab"

    def __init__(self, repo_url: str = "", branch: str = "main", data_root: str = "/content/drive/MyDrive/laodeng_drop_coins") -> None:
        self.repo_url = repo_url
        self.branch = branch
        self.data_root = data_root

    def health_check(self) -> bool:
        return True

    def render_colab_command(self, job: JobSpec) -> str:
        """Render a single copy-paste or CLI-invocable shell command for Colab."""
        joined_cmd = " ".join(shlex.quote(arg) for arg in job.command)
        extra_group = job.module.split("_", 1)[0]
        return (
            f"LDC_DATA_ROOT={shlex.quote(self.data_root)} "
            f"bash runtime/colab/entrypoint.sh --extra {shlex.quote(extra_group)} "
            f"-- {joined_cmd}"
        )

    def submit(self, job: JobSpec) -> JobResult:
        """In generic mode, returns the exact Colab bootstrap instructions for any Agent/user."""
        if job.gpu_tier in {"l4", "a100"}:
            hardware_note = f"Required Colab GPU Tier: {job.gpu_tier.upper()} (DO NOT run on 12G RAM T4)."
        else:
            hardware_note = "Colab CPU or lightweight GPU is sufficient."
        cmd_str = self.render_colab_command(job)
        instructions = (
            f"[{hardware_note}]\n"
            f"1. Open runtime/colab/bootstrap.ipynb in Colab (or dispatch via your Agent's Colab CLI/MCP).\n"
            f"2. Mount Google Drive to /content/drive and sync branch `{self.branch}`.\n"
            f"3. Execute:\n   {cmd_str}\n"
            f"4. Verify _DONE.json & contact_sheet.jpg in {self.data_root} and disconnect runtime."
        )
        return JobResult(
            success=True,
            return_code=0,
            instructions=instructions,
        )
