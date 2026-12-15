"""Headless ComfyUI HTTP client with explicit VRAM cleanup (POST /free)."""

from __future__ import annotations

import time
import uuid
from typing import Any

import httpx


class ComfyClient:
    """Thin headless client for driving ComfyUI API workflows without Web UI."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8188, timeout_sec: float = 30.0) -> None:
        self.base_url = f"http://{host}:{port}"
        self.client_id = str(uuid.uuid4())
        self.timeout_sec = timeout_sec

    def health_check(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/system_stats", timeout=5.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def free_vram(self, unload_models: bool = True, free_memory: bool = True) -> None:
        """Mandatory VRAM purge between static portrait pass and Wan 2.2 dynamic pass."""
        resp = httpx.post(
            f"{self.base_url}/free",
            json={"unload_models": unload_models, "free_memory": free_memory},
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()

    def queue_prompt(self, workflow_api_json: dict[str, Any]) -> str:
        resp = httpx.post(
            f"{self.base_url}/prompt",
            json={"prompt": workflow_api_json, "client_id": self.client_id},
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        return resp.json()["prompt_id"]

    def wait_for_history(self, prompt_id: str, poll_interval: float = 2.0, max_wait_sec: float = 1800.0) -> dict[str, Any]:
        deadline = time.monotonic() + max_wait_sec
        while time.monotonic() < deadline:
            resp = httpx.get(f"{self.base_url}/history/{prompt_id}", timeout=self.timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            if prompt_id in data:
                return data[prompt_id]
            time.sleep(poll_interval)
        raise TimeoutError(f"ComfyUI prompt `{prompt_id}` did not finish within {max_wait_sec}s")
