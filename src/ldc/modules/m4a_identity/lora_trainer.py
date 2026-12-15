"""Layered LoRA training (L1 style, L2 identity, L3 motion) with <20GB VRAM hard gate."""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field
from safetensors.numpy import save_file as save_safetensors_numpy

from ldc.shared.schemas.common import AssetRef, RunMode
from ldc.shared.schemas.m4a import LoraArtifact
from ldc.shared.storage import StorageManager

MIN_L1_L2_VRAM_GB = 20.0
MIN_TRAINING_VRAM_GB = MIN_L1_L2_VRAM_GB
MIN_L3_VRAM_GB = 38.0

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}


class InsufficientVRAMError(RuntimeError):
    """Raised when GPU VRAM is below 20GB in non-unit mode."""


def detect_gpu_vram_gb() -> float | None:
    """Detect available GPU VRAM in GB via torch.cuda or nvidia-smi."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return round(props.total_memory / (1024**3), 2)
    except (ImportError, RuntimeError, OSError):
        pass

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        first_line = proc.stdout.strip().splitlines()[0].strip()
        return round(float(first_line) / 1024.0, 2)
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return None


def min_vram_for_layer(
    layer: Literal["l1_style", "l2_identity", "l3_motion"],
) -> tuple[float, str]:
    """Return (min_vram_gb, recommended_gpu_hint) for the requested training layer."""
    if layer == "l3_motion":
        return MIN_L3_VRAM_GB, "Colab A100"
    return MIN_L1_L2_VRAM_GB, "Colab L4/A100"


def ensure_vram_sufficient(
    mode: RunMode,
    min_vram_gb: float = MIN_TRAINING_VRAM_GB,
    vram_probe: Callable[[], float | None] | None = None,
    recommended_gpu: str = "Colab L4/A100",
) -> float:
    """Enforce hardware VRAM redline in smoke/prod modes."""
    if mode == RunMode.UNIT:
        return 0.0

    probe = vram_probe or detect_gpu_vram_gb
    vram_gb = probe()
    if vram_gb is None or vram_gb < min_vram_gb:
        detected = "未检测到 GPU" if vram_gb is None else f"{vram_gb:.1f}GB"
        raise InsufficientVRAMError(
            f"当前显存 ({detected}) 低于最低要求 {min_vram_gb:.0f}GB，拒绝启动重型推理/训练。"
            f"请切换 {recommended_gpu}（禁止在免费 T4 上硬扛 OOM）。"
        )
    return float(vram_gb)


class LoraTrainRequest(BaseModel):
    """Input specification for generating YAML config and running layered LoRA training."""

    layer: Literal["l1_style", "l2_identity", "l3_motion"]
    blogger_id: str
    dataset_rel_dir: str
    trigger_word: str
    base_model: str | None = None
    version: str = "v1"
    steps: int | None = None
    rank: int | None = None
    learning_rate: float | None = None
    resolution: list[int] | None = None
    fps: int = 16


class LoraTrainResult(BaseModel):
    """Output bundle from a LoRA training run."""

    artifact: LoraArtifact
    config_rel_path: str
    command: list[str] = Field(default_factory=list)
    detected_vram_gb: float = 0.0


def default_output_rel_path(
    layer: Literal["l1_style", "l2_identity", "l3_motion"],
    blogger_id: str,
    version: str = "v1",
) -> str:
    """Return canonical LDC_DATA_ROOT relative path for a trained LoRA artifact."""
    if layer == "l2_identity":
        return f"04_assets_locked/bloggers/{blogger_id}/l2_identity_{version}.safetensors"
    if layer == "l1_style":
        return f"04_assets_locked/shared_loras/l1_phone_rough_{version}.safetensors"
    return f"04_assets_locked/shared_loras/l3_selfie_motion_{version}.safetensors"


def build_training_config(
    request: LoraTrainRequest,
    storage: StorageManager,
) -> dict[str, Any]:
    """Build standard `ai-toolkit` (L1/L2) or `musubi-tuner` (L3) training config dict."""
    dataset_dir = storage.resolve(request.dataset_rel_dir)
    output_rel = default_output_rel_path(request.layer, request.blogger_id, request.version)
    output_file = storage.resolve(output_rel)

    if request.layer in ("l1_style", "l2_identity"):
        base_model = request.base_model or str(storage.resolve("00_models_cache/flux1-dev.safetensors"))
        steps = request.steps or (1200 if request.layer == "l2_identity" else 900)
        rank = request.rank or (16 if request.layer == "l2_identity" else 8)
        lr = request.learning_rate or 1e-4
        res = request.resolution or [768, 1024]
        return {
            "job": "extension",
            "config": {
                "name": f"{request.blogger_id}_{request.layer}_{request.version}",
                "process": [
                    {
                        "type": "sd_trainer",
                        "training_folder": str(output_file.parent),
                        "device": "cuda:0",
                        "trigger_word": request.trigger_word,
                        "network": {
                            "type": "lora",
                            "linear": rank,
                            "linear_alpha": rank,
                        },
                        "save": {
                            "dtype": "float16",
                            "save_every": max(200, steps // 3),
                            "max_step_saves_to_keep": 2,
                        },
                        "datasets": [
                            {
                                "folder_path": str(dataset_dir),
                                "caption_ext": "txt",
                                "caption_dropout_rate": 0.05,
                                "resolution": res,
                            }
                        ],
                        "train": {
                            "batch_size": 1,
                            "steps": steps,
                            "gradient_accumulation_steps": 2,
                            "train_unet": True,
                            "train_text_encoder": False,
                            "lr": lr,
                            "optimizer": "adamw8bit",
                            "dtype": "bf16",
                        },
                        "model": {
                            "name_or_path": base_model,
                            "is_flux": True,
                            "quantize": True,
                        },
                    }
                ],
            },
        }

    # L3 motion -> musubi-tuner (Wan 2.2 I2V 14B)
    base_model = request.base_model or str(storage.resolve("00_models_cache/wan2.2-i2v-14b"))
    steps = request.steps or 1000
    rank = request.rank or 16
    lr = request.learning_rate or 5e-5
    res = request.resolution or [720, 1280]
    return {
        "trainer_backend": "musubi-tuner",
        "task": "i2v-14B",
        "model": {
            "base_model": base_model,
            "dit": str(storage.resolve("00_models_cache/wan2.2_i2v_high_noise_14B_fp16.safetensors")),
            "vae": str(storage.resolve("00_models_cache/wan_2.1_vae.safetensors")),
            "t5": str(storage.resolve("00_models_cache/models_t5_umt5-xxl-enc-bf16.pth")),
            "dit_dtype": "bf16",
        },
        "network": {
            "module": "networks.lora_wan",
            "dim": rank,
            "alpha": rank,
        },
        "dataset": {
            "video_dir": str(dataset_dir),
            "resolution": res,
            "target_fps": request.fps,
            "trigger_word": request.trigger_word,
        },
        "train": {
            "max_train_steps": steps,
            "learning_rate": lr,
            "optimizer_type": "AdamW8bit",
            "mixed_precision": "bf16",
            "output_dir": str(output_file.parent),
            "output_name": output_file.stem,
        },
    }


def write_training_config(config: dict[str, Any], output_path: Path) -> Path:
    """Persist training config dictionary as YAML."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return output_path


def build_trainer_command(
    layer: Literal["l1_style", "l2_identity", "l3_motion"],
    config_path: Path,
) -> list[str]:
    """Return subprocess command for `ai-toolkit` (L1/L2) or `musubi-tuner` (L3)."""
    if layer in ("l1_style", "l2_identity"):
        return ["python", "-m", "toolkit.run", str(config_path)]
    return ["accelerate", "launch", "-m", "musubi_tuner.wan_train_network", "--config", str(config_path)]


def _count_dataset_items(
    dataset_dir: Path,
    layer: Literal["l1_style", "l2_identity", "l3_motion"],
) -> int:
    if not dataset_dir.exists():
        return 0
    exts = VIDEO_EXTS if layer == "l3_motion" else IMAGE_EXTS
    return sum(1 for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def train_lora(
    request: LoraTrainRequest,
    storage: StorageManager,
    mode: RunMode,
    vram_probe: Callable[[], float | None] | None = None,
    command_runner: Callable[[list[str]], Any] | None = None,
) -> LoraTrainResult:
    """Enforce tiered VRAM gate, generate YAML config, and execute LoRA training."""
    min_vram, rec_gpu = min_vram_for_layer(request.layer)
    detected_vram = ensure_vram_sufficient(
        mode=mode,
        min_vram_gb=min_vram,
        vram_probe=vram_probe,
        recommended_gpu=rec_gpu,
    )

    config_dict = build_training_config(request, storage)
    config_rel = f"04_assets_locked/bloggers/{request.blogger_id}/work/train/train_{request.layer}.yaml"
    config_path = write_training_config(config_dict, storage.resolve(config_rel))
    cmd = build_trainer_command(request.layer, config_path)

    output_rel = default_output_rel_path(request.layer, request.blogger_id, request.version)
    output_path = storage.resolve(output_rel)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_dir = storage.resolve(request.dataset_rel_dir)
    item_count = _count_dataset_items(dataset_dir, request.layer)

    if mode == RunMode.UNIT:
        item_count = max(1, item_count)
        save_safetensors_numpy(
            {"lora_unet_down_blocks_0.lora_down.weight": np.zeros((4, 4), dtype=np.float32)},
            str(output_path),
        )
    else:
        if item_count < 1:
            raise ValueError(f"Training dataset directory has no valid media files: {dataset_dir}")
        runner = command_runner or (lambda c: subprocess.run(c, check=True))
        runner(cmd)
        if not output_path.exists():
            raise FileNotFoundError(f"Expected trained LoRA weights not found at: {output_path}")

    backend = "musubi-tuner" if request.layer == "l3_motion" else "ai-toolkit"
    base_model = request.base_model or (
        "wan2.2-i2v-14b" if request.layer == "l3_motion" else "flux-dev"
    )
    artifact = LoraArtifact(
        layer=request.layer,
        asset=AssetRef(
            rel_path=output_rel,
            sha256=_sha256_file(output_path),
            version=request.version,
        ),
        base_model=base_model,
        trigger_word=request.trigger_word,
        train_image_or_clip_count=item_count,
        trainer_backend=backend,
    )
    return LoraTrainResult(
        artifact=artifact,
        config_rel_path=config_rel,
        command=cmd,
        detected_vram_gb=detected_vram,
    )
