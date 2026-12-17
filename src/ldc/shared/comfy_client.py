"""Headless ComfyUI HTTP client with explicit VRAM cleanup (POST /free)."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import httpx


class ComfyExecutionError(RuntimeError):
    """Raised when ComfyUI rejects a workflow or fails during node execution."""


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

    def free_memory(self, unload_models: bool = True, free_memory: bool = True) -> None:
        """Alias for `free_vram` (`POST /free`) to unload models and reclaim GPU memory."""
        self.free_vram(unload_models=unload_models, free_memory=free_memory)

    def get_object_info(self, node_type: str | None = None) -> dict[str, Any]:
        """Fetch `/object_info` (or `/object_info/{node_type}`) from ComfyUI."""
        suffix = f"/object_info/{node_type}" if node_type else "/object_info"
        resp = httpx.get(f"{self.base_url}{suffix}", timeout=self.timeout_sec)
        if resp.status_code >= 400:
            raise ComfyExecutionError(
                f"ComfyUI {suffix} failed (HTTP {resp.status_code}): {resp.text}"
            )
        return dict(resp.json())

    @staticmethod
    def validate_workflow_against_object_info(
        workflow: dict[str, Any],
        object_info: dict[str, Any],
    ) -> None:
        """Validate node types, required inputs, and enum choices against `/object_info`."""
        for node_id, node in workflow.items():
            if not isinstance(node, dict):
                continue
            ctype = str(node.get("class_type", ""))
            if ctype not in object_info:
                raise ComfyExecutionError(
                    f"Node {node_id} uses `{ctype}` which is missing from ComfyUI /object_info."
                )
            schema = object_info[ctype]
            input_spec = schema.get("input", {})
            required = input_spec.get("required", {})
            optional = input_spec.get("optional", {})
            node_inputs = node.get("inputs", {})

            for req_key in required:
                if req_key not in node_inputs:
                    raise ComfyExecutionError(
                        f"Node {node_id}({ctype}) missing required input `{req_key}`."
                    )

            all_specs = {**required, **optional}
            for key, val in node_inputs.items():
                if isinstance(val, list):
                    continue  # link ["node_id", slot]
                spec = all_specs.get(key)
                if isinstance(spec, list) and spec and isinstance(spec[0], list):
                    allowed = spec[0]
                    if val not in allowed:
                        raise ComfyExecutionError(
                            f"Node {node_id}({ctype}) input `{key}`={val!r} not in allowed "
                            f"choices {allowed}."
                        )

    def queue_prompt(self, workflow_api_json: dict[str, Any]) -> str:
        resp = httpx.post(
            f"{self.base_url}/prompt",
            json={"prompt": workflow_api_json, "client_id": self.client_id},
            timeout=self.timeout_sec,
        )
        if resp.status_code >= 400:
            detail = resp.text
            try:
                err_json = resp.json()
                err_obj = err_json.get("error", {})
                node_errs = err_json.get("node_errors", {})
                detail = (
                    f"error={json.dumps(err_obj, ensure_ascii=False)} | "
                    f"node_errors={json.dumps(node_errs, ensure_ascii=False)}"
                )
            except ValueError:
                pass
            raise ComfyExecutionError(
                f"ComfyUI /prompt rejected workflow (HTTP {resp.status_code}): {detail}"
            )

        data = resp.json()
        if data.get("node_errors"):
            raise ComfyExecutionError(
                "ComfyUI /prompt reported node_errors: "
                f"{json.dumps(data['node_errors'], ensure_ascii=False)}"
            )
        return str(data["prompt_id"])

    def wait_for_history(
        self,
        prompt_id: str,
        poll_interval: float = 2.0,
        max_wait_sec: float = 1800.0,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + max_wait_sec
        while time.monotonic() < deadline:
            resp = httpx.get(f"{self.base_url}/history/{prompt_id}", timeout=self.timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            if prompt_id in data:
                entry = data[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    msgs = status.get("messages", [])
                    err_details: list[str] = []
                    for msg in msgs:
                        if (
                            isinstance(msg, list)
                            and len(msg) >= 2
                            and msg[0] == "execution_error"
                            and isinstance(msg[1], dict)
                        ):
                            info = msg[1]
                            err_details.append(
                                f"node={info.get('node_id')}({info.get('node_type')}) "
                                f"{info.get('exception_type')}: {info.get('exception_message')}"
                            )
                    detail_txt = "; ".join(err_details) if err_details else json.dumps(
                        msgs, ensure_ascii=False
                    )
                    raise ComfyExecutionError(
                        f"ComfyUI execution failed for prompt `{prompt_id}`: {detail_txt}"
                    )
                return entry
            time.sleep(poll_interval)
        raise TimeoutError(f"ComfyUI prompt `{prompt_id}` did not finish within {max_wait_sec}s")

    def extract_output_images(self, history_entry: dict[str, Any]) -> list[dict[str, str]]:
        """Extract output image descriptors from a ComfyUI history entry."""
        images: list[dict[str, str]] = []
        outputs = history_entry.get("outputs", {})
        if isinstance(outputs, dict):
            for node_out in outputs.values():
                if isinstance(node_out, dict):
                    for img in node_out.get("images", []):
                        if isinstance(img, dict) and "filename" in img:
                            images.append(
                                {
                                    "filename": str(img["filename"]),
                                    "subfolder": str(img.get("subfolder", "")),
                                    "type": str(img.get("type", "output")),
                                }
                            )
        if not images:
            raise ComfyExecutionError("ComfyUI execution produced no output images.")
        return images

    def download_image(
        self,
        filename: str,
        dest_path: Path,
        subfolder: str = "",
        folder_type: str = "output",
    ) -> Path:
        """Download a rendered image from ComfyUI `/view` to `dest_path`."""
        resp = httpx.get(
            f"{self.base_url}/view",
            params={"filename": filename, "subfolder": subfolder, "type": folder_type},
            timeout=self.timeout_sec,
        )
        if resp.status_code >= 400 or not resp.content:
            raise ComfyExecutionError(
                f"Failed to download ComfyUI image `{filename}` (HTTP {resp.status_code})"
            )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_path.with_suffix(dest_path.suffix + ".tmp")
        tmp.write_bytes(resp.content)
        tmp.replace(dest_path)
        return dest_path

    def upload_image(self, local_path: Path, overwrite: bool = True) -> str:
        """Upload a local image to ComfyUI `/upload/image` and return its input reference name."""
        if not local_path.exists():
            raise FileNotFoundError(f"Cannot upload missing image to ComfyUI: {local_path}")
        raw = local_path.read_bytes()
        resp = httpx.post(
            f"{self.base_url}/upload/image",
            files={"image": (local_path.name, raw, "image/png")},
            data={"overwrite": "true" if overwrite else "false", "type": "input"},
            timeout=self.timeout_sec,
        )
        if resp.status_code >= 400:
            raise ComfyExecutionError(
                f"ComfyUI /upload/image failed (HTTP {resp.status_code}): {resp.text}"
            )
        data = resp.json()
        name = str(data.get("name", local_path.name))
        subfolder = str(data.get("subfolder", ""))
        return f"{subfolder}/{name}" if subfolder else name

    def run_and_download_first_image(
        self,
        workflow_api_json: dict[str, Any],
        dest_path: Path,
        poll_interval: float = 2.0,
        max_wait_sec: float = 1800.0,
    ) -> Path:
        """Queue workflow, wait for completion, and download the first output image."""
        prompt_id = self.queue_prompt(workflow_api_json)
        history = self.wait_for_history(
            prompt_id,
            poll_interval=poll_interval,
            max_wait_sec=max_wait_sec,
        )
        images = self.extract_output_images(history)
        first = images[0]
        return self.download_image(
            filename=first["filename"],
            dest_path=dest_path,
            subfolder=first.get("subfolder", ""),
            folder_type=first.get("type", "output"),
        )
