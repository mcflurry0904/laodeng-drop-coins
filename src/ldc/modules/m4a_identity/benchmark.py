"""M4-A multi-model quality benchmark (`ldc run m4a --step benchmark`)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from ldc.modules.m4a_identity.anti_collision import (
    EmbeddingProvider,
    InsightFaceEmbeddingProvider,
    MockEmbeddingProvider,
    NoFaceDetectedError,
    SeedEmbeddingsCache,
    check_anti_collision_against_cache,
    load_seed_embeddings_cache,
)
from ldc.modules.m4a_identity.face_sculpt import inject_workflow_params
from ldc.shared.comfy_client import ComfyClient
from ldc.shared.schemas.common import DoneReport, RunMode, utc_now
from ldc.shared.storage import StorageManager

SUPPORTED_BENCHMARK_MODELS = ("z_image_turbo", "qwen_image", "flux_krea")

DEFAULT_BENCHMARK_WORKFLOWS: dict[str, Path] = {
    "z_image_turbo": Path("workflows/wf_bench_z_image_turbo.json"),
    "qwen_image": Path("workflows/wf_bench_qwen_image.json"),
    "flux_krea": Path("workflows/wf_bench_flux_krea.json"),
}

DEFAULT_PROMPTS_CONFIG = Path("configs/benchmark_prompts.yaml")


class BenchmarkPromptConfig(BaseModel):
    """Unified benchmark prompt & per-model sampling defaults."""

    version: str = "1.0"
    width: int = 768
    height: int = 1024
    default_seeds: list[int] = Field(default_factory=lambda: [1001, 1002, 1003, 1004])
    positive_prompt: str
    negative_prompt: str = ""
    model_params: dict[str, dict[str, Any]] = Field(default_factory=dict)


class BenchmarkSampleRecord(BaseModel):
    """Single (model_id, seed) generation & scoring record."""

    model_id: str
    seed: int
    status: str  # ok | failed
    image_rel_path: str | None = None
    elapsed_sec: float = 0.0
    musiq: float | None = None
    nima: float | None = None
    max_sim: float | None = None
    anti_collision_passed: bool | None = None
    closest_seed_id: str = ""
    error: str = ""
    metric_errors: dict[str, str] = Field(default_factory=dict)
    workflow_params: dict[str, Any] = Field(default_factory=dict)


class BenchmarkModelSummary(BaseModel):
    """Aggregated metrics for one model across all benchmark seeds."""

    model_id: str
    total_seeds: int
    succeeded: int
    failed: int
    mean_elapsed_sec: float | None = None
    mean_musiq: float | None = None
    mean_nima: float | None = None
    mean_max_sim: float | None = None
    anti_collision_pass_count: int = 0


class BenchmarkReport(BaseModel):
    """Full multi-model benchmark report written as `benchmark_report.json`."""

    schema_version: str = "1.0"
    run_id: str
    mode: RunMode
    git_commit: str = "unknown"
    created_at: datetime = Field(default_factory=utc_now)
    models: list[str]
    seeds: list[int]
    anti_collision_threshold: float = 0.35
    prompt_config: BenchmarkPromptConfig
    summaries: list[BenchmarkModelSummary] = Field(default_factory=list)
    samples: list[BenchmarkSampleRecord] = Field(default_factory=list)


class QualityScorer(Protocol):
    """Protocol for no-reference image quality & aesthetics scorers."""

    def score(self, image_path: Path) -> tuple[dict[str, float | None], dict[str, str]]: ...


class MockQualityScorer:
    """Deterministic zero-GPU quality scorer for `--mode unit`."""

    def score(self, image_path: Path) -> tuple[dict[str, float | None], dict[str, str]]:
        digest = hashlib.sha256(f"{image_path.parent.name}/{image_path.name}".encode()).digest()
        a = int.from_bytes(digest[:4], "little") / 2**32
        b = int.from_bytes(digest[4:8], "little") / 2**32
        return {"musiq": round(55.0 + 25.0 * a, 2), "nima": round(4.8 + 1.8 * b, 2)}, {}


class PyIQAQualityScorer:
    """Lazy-loaded `pyiqa` scorer (`musiq` + `nima`) with CPU fallback on CUDA OOM."""

    def __init__(self, device: str | None = None) -> None:
        self._requested_device = device
        self._metrics: dict[str, Any] = {}

    def _get_metric(self, name: str) -> Any:
        if name in self._metrics:
            return self._metrics[name]
        import pyiqa  # type: ignore[import-not-found]
        import torch

        dev = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            metric = pyiqa.create_metric(name, device=dev)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and dev != "cpu":
                torch.cuda.empty_cache()
                metric = pyiqa.create_metric(name, device="cpu")
            else:
                raise
        self._metrics[name] = metric
        return metric

    def score(self, image_path: Path) -> tuple[dict[str, float | None], dict[str, str]]:
        scores: dict[str, float | None] = {"musiq": None, "nima": None}
        errors: dict[str, str] = {}
        for metric_name in ("musiq", "nima"):
            try:
                metric = self._get_metric(metric_name)
                val = metric(str(image_path))
                scores[metric_name] = round(float(val.item() if hasattr(val, "item") else val), 4)
            except (ImportError, RuntimeError, ValueError, OSError) as exc:
                errors[metric_name] = str(exc)
        return scores, errors


def _current_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        return proc.stdout.strip() or "unknown"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _probe_peak_vram_gb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    except (ImportError, RuntimeError):
        pass
    return None


def load_benchmark_prompts(config_path: Path | None = None) -> BenchmarkPromptConfig:
    """Load `configs/benchmark_prompts.yaml` with safe defaults."""
    path = config_path or DEFAULT_PROMPTS_CONFIG
    if not path.exists():
        return BenchmarkPromptConfig(
            positive_prompt=(
                "candid front-facing smartphone selfie portrait of a natural 20-year-old "
                "Chinese young woman, warm bedroom ceiling light, subtle natural skin texture"
            ),
            negative_prompt="studio lighting, 8k, masterpiece, airbrushed, plastic skin",
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return BenchmarkPromptConfig.model_validate(raw)


def build_benchmark_workflow_payload(
    model_id: str,
    prompt_cfg: BenchmarkPromptConfig,
    seed: int,
    filename_prefix: str,
    workflows_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Render a benchmark workflow JSON with typed numeric parameters."""
    if model_id not in SUPPORTED_BENCHMARK_MODELS:
        raise ValueError(
            f"Unsupported benchmark model `{model_id}`. "
            f"Supported: {SUPPORTED_BENCHMARK_MODELS}"
        )

    wf_path = (
        workflows_dir / f"wf_bench_{model_id}.json"
        if workflows_dir is not None
        else DEFAULT_BENCHMARK_WORKFLOWS[model_id]
    )
    template = json.loads(wf_path.read_text(encoding="utf-8"))
    mp = prompt_cfg.model_params.get(model_id, {})

    params: dict[str, Any] = {
        "POSITIVE_PROMPT": prompt_cfg.positive_prompt,
        "NEGATIVE_PROMPT": prompt_cfg.negative_prompt,
        "WIDTH": prompt_cfg.width,
        "HEIGHT": prompt_cfg.height,
        "SEED": seed,
        "FILENAME_PREFIX": filename_prefix,
    }
    if model_id == "z_image_turbo":
        params.update(
            {
                "UNET_NAME": mp.get("unet_name", "z_image_turbo_bf16.safetensors"),
                "CLIP_NAME": mp.get("clip_name", "qwen_3_4b.safetensors"),
                "VAE_NAME": mp.get("vae_name", "ae.safetensors"),
                "STEPS": mp.get("steps", 9),
                "CFG": mp.get("cfg", 1.0),
                "SHIFT": mp.get("shift", 3.0),
            }
        )
    elif model_id == "qwen_image":
        params.update(
            {
                "UNET_NAME": mp.get("unet_name", "qwen_image_2512_fp8_e4m3fn.safetensors"),
                "CLIP_NAME": mp.get("clip_name", "qwen_2.5_vl_7b_fp8_scaled.safetensors"),
                "VAE_NAME": mp.get("vae_name", "qwen_image_vae.safetensors"),
                "STEPS": mp.get("steps", 24),
                "CFG": mp.get("cfg", 3.5),
                "SHIFT": mp.get("shift", 3.1),
            }
        )
    else:  # flux_krea
        params.update(
            {
                "UNET_NAME": mp.get("unet_name", "flux1-krea-dev_fp8_scaled.safetensors"),
                "CLIP_NAME1": mp.get("clip_name1", "t5xxl_fp8_e4m3fn.safetensors"),
                "CLIP_NAME2": mp.get("clip_name2", "clip_l.safetensors"),
                "VAE_NAME": mp.get("vae_name", "ae.safetensors"),
                "STEPS": mp.get("steps", 24),
                "GUIDANCE": mp.get("guidance", 2.0),
            }
        )

    payload = inject_workflow_params(template, params, strict=True)
    return payload, params


def _render_unit_benchmark_png(output_path: Path, model_id: str, seed: int) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + abs(hash(model_id)) % 1000)
    bg = tuple(int(c) for c in rng.integers(130, 215, size=3))
    im = Image.new("RGB", (384, 512), bg)
    draw = ImageDraw.Draw(im)
    draw.ellipse([96, 92, 288, 384], fill=(230, 200, 180), outline=(80, 65, 55))
    draw.text((12, 12), f"{model_id} | seed={seed}", fill=(20, 20, 25))
    im.save(output_path)
    return output_path


def render_benchmark_contact_sheet(
    report: BenchmarkReport,
    output_dir: Path,
    output_path: Path,
    thumb_size: tuple[int, int] = (300, 400),
    header_px: int = 56,
) -> Path:
    """Render a `models (rows) x seeds (cols)` matrix contact sheet with scores."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = max(1, len(report.models))
    cols = max(1, len(report.seeds))
    cell_w, cell_h = thumb_size[0], thumb_size[1] + header_px
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    by_key = {(s.model_id, s.seed): s for s in report.samples}
    for r, model_id in enumerate(report.models):
        for c, seed in enumerate(report.seeds):
            x0, y0 = c * cell_w, r * cell_h
            rec = by_key.get((model_id, seed))
            passed = bool(rec and rec.status == "ok" and rec.anti_collision_passed is not False)
            badge_color = (46, 160, 67) if passed else (218, 54, 51)

            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + header_px - 1], fill=(32, 34, 40))
            draw.rectangle([x0, y0, x0 + 8, y0 + header_px - 1], fill=badge_color)
            draw.text((x0 + 14, y0 + 6), f"{model_id} | {seed}", fill=(240, 240, 245))

            if rec is None or rec.status != "ok" or not rec.image_rel_path:
                draw.text((x0 + 14, y0 + 26), "FAILED", fill=(240, 110, 110))
                draw.rectangle(
                    [x0 + 8, y0 + header_px + 8, x0 + cell_w - 8, y0 + cell_h - 8],
                    outline=(200, 60, 60),
                    width=2,
                )
                err_msg = (rec.error if rec else "missing")[:34]
                draw.text((x0 + 16, y0 + header_px + 28), f"FAILED: {err_msg}", fill=(235, 130, 130))
                continue

            musiq_s = f"M:{rec.musiq:.1f}" if rec.musiq is not None else "M:-"
            nima_s = f"N:{rec.nima:.2f}" if rec.nima is not None else "N:-"
            if rec.max_sim is not None:
                tag = "PASS" if rec.anti_collision_passed else "BLOCK"
                sim_s = f"S:{rec.max_sim:.2f} {tag}"
            else:
                sim_s = "S:-"
            draw.text((x0 + 14, y0 + 26), f"{musiq_s} {nima_s} {sim_s}", fill=(185, 195, 205))

            img_path = output_dir / rec.image_rel_path
            if img_path.exists():
                with Image.open(img_path) as im:
                    im_rgb = im.convert("RGB")
                    im_rgb.thumbnail(thumb_size)
                    px = x0 + (thumb_size[0] - im_rgb.width) // 2
                    py = y0 + header_px + (thumb_size[1] - im_rgb.height) // 2
                    canvas.paste(im_rgb, (px, py))

    canvas.save(output_path, quality=92)
    return output_path


def _summarize_model(model_id: str, records: list[BenchmarkSampleRecord]) -> BenchmarkModelSummary:
    ok_recs = [r for r in records if r.status == "ok"]
    musiqs = [r.musiq for r in ok_recs if r.musiq is not None]
    nimas = [r.nima for r in ok_recs if r.nima is not None]
    sims = [r.max_sim for r in ok_recs if r.max_sim is not None]
    return BenchmarkModelSummary(
        model_id=model_id,
        total_seeds=len(records),
        succeeded=len(ok_recs),
        failed=len(records) - len(ok_recs),
        mean_elapsed_sec=round(sum(r.elapsed_sec for r in ok_recs) / len(ok_recs), 3)
        if ok_recs
        else None,
        mean_musiq=round(sum(musiqs) / len(musiqs), 3) if musiqs else None,
        mean_nima=round(sum(nimas) / len(nimas), 3) if nimas else None,
        mean_max_sim=round(sum(sims) / len(sims), 4) if sims else None,
        anti_collision_pass_count=sum(1 for r in ok_recs if r.anti_collision_passed is True),
    )


def run_benchmark(
    *,
    storage: StorageManager,
    mode: RunMode,
    models: list[str] | None = None,
    seeds: list[int] | None = None,
    prompts_config: Path | None = None,
    cache_path: Path | None = None,
    output_dir: Path | None = None,
    run_id: str | None = None,
    continue_on_error: bool = True,
    anti_collision_threshold: float = 0.35,
    comfy_client: ComfyClient | None = None,
    quality_scorer: QualityScorer | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    workflows_dir: Path | None = None,
) -> tuple[BenchmarkReport, Path, DoneReport]:
    """Run multi-model quality benchmark, purge VRAM between models & before scoring."""
    t0 = time.monotonic()
    started_at = utc_now()
    prompt_cfg = load_benchmark_prompts(prompts_config)
    model_list = models or list(SUPPORTED_BENCHMARK_MODELS)
    seed_list = seeds or list(prompt_cfg.default_seeds)
    rid = run_id or f"bench_{started_at.strftime('%Y%m%d_%H%M%S')}"

    bench_dir = (
        output_dir.resolve()
        if output_dir is not None
        else storage.resolve(f"04_assets_locked/benchmarks/{rid}")
    )
    bench_dir.mkdir(parents=True, exist_ok=True)

    client = comfy_client or (ComfyClient() if mode != RunMode.UNIT else None)
    object_info: dict[str, Any] | None = None
    if mode != RunMode.UNIT:
        if client is None or not client.health_check():
            raise ConnectionError("ComfyUI is not reachable on 127.0.0.1:8188.")
        object_info = client.get_object_info()

    samples: list[BenchmarkSampleRecord] = []
    for model_id in model_list:
        for seed in seed_list:
            img_rel = f"{model_id}/seed_{seed}.png"
            img_abs = bench_dir / img_rel
            t_img = time.monotonic()
            try:
                payload, eff_params = build_benchmark_workflow_payload(
                    model_id=model_id,
                    prompt_cfg=prompt_cfg,
                    seed=seed,
                    filename_prefix=f"bench_{model_id}_{seed}",
                    workflows_dir=workflows_dir,
                )
                if mode == RunMode.UNIT:
                    _render_unit_benchmark_png(img_abs, model_id=model_id, seed=seed)
                else:
                    assert client is not None and object_info is not None
                    client.validate_workflow_against_object_info(payload, object_info)
                    client.run_and_download_first_image(payload, img_abs)

                samples.append(
                    BenchmarkSampleRecord(
                        model_id=model_id,
                        seed=seed,
                        status="ok",
                        image_rel_path=img_rel,
                        elapsed_sec=round(time.monotonic() - t_img, 3),
                        workflow_params=eff_params,
                    )
                )
            except Exception as exc:
                if not continue_on_error:
                    raise
                samples.append(
                    BenchmarkSampleRecord(
                        model_id=model_id,
                        seed=seed,
                        status="failed",
                        elapsed_sec=round(time.monotonic() - t_img, 3),
                        error=str(exc),
                    )
                )

        # Mandatory VRAM purge after each model before loading the next model
        if client is not None and mode != RunMode.UNIT:
            client.free_memory(unload_models=True, free_memory=True)

    # Mandatory VRAM purge after all generation finishes & BEFORE pyiqa/InsightFace scoring
    if client is not None and mode != RunMode.UNIT:
        client.free_memory(unload_models=True, free_memory=True)

    scorer: QualityScorer = quality_scorer or (
        MockQualityScorer() if mode == RunMode.UNIT else PyIQAQualityScorer()
    )
    provider: EmbeddingProvider = embedding_provider or (
        MockEmbeddingProvider() if mode == RunMode.UNIT else InsightFaceEmbeddingProvider()
    )

    resolved_cache = cache_path or storage.resolve("01_m1_raw/seed_embeddings.npz")
    seed_cache: SeedEmbeddingsCache | None = (
        load_seed_embeddings_cache(resolved_cache) if resolved_cache.exists() else None
    )

    for rec in samples:
        if rec.status != "ok" or not rec.image_rel_path:
            continue
        img_abs = bench_dir / rec.image_rel_path
        q_scores, q_errors = scorer.score(img_abs)
        rec.musiq = q_scores.get("musiq")
        rec.nima = q_scores.get("nima")
        rec.metric_errors.update(q_errors)

        if seed_cache is not None and seed_cache.embeddings.shape[0] > 0:
            try:
                ev = check_anti_collision_against_cache(
                    candidate_path=img_abs,
                    cache=seed_cache,
                    provider=provider,
                    threshold=anti_collision_threshold,
                )
                rec.max_sim = ev.record.max_cosine_similarity
                rec.anti_collision_passed = ev.record.passed
                rec.closest_seed_id = ev.record.closest_seed_id
            except (NoFaceDetectedError, ValueError) as exc:
                rec.metric_errors["anti_collision"] = str(exc)

    summaries = [
        _summarize_model(mid, [s for s in samples if s.model_id == mid]) for mid in model_list
    ]
    report = BenchmarkReport(
        run_id=rid,
        mode=mode,
        git_commit=_current_git_commit(),
        models=model_list,
        seeds=seed_list,
        anti_collision_threshold=anti_collision_threshold,
        prompt_config=prompt_cfg,
        summaries=summaries,
        samples=samples,
    )

    report_path = bench_dir / "benchmark_report.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    cs_path = bench_dir / "benchmark_contact_sheet.jpg"
    render_benchmark_contact_sheet(report, bench_dir, cs_path)

    ok_count = sum(1 for s in samples if s.status == "ok")
    fail_count = len(samples) - ok_count
    done_status = "success" if fail_count == 0 else ("partial" if ok_count > 0 else "failed")
    done = DoneReport(
        module="m4a_identity",
        run_id=rid,
        mode=mode,
        status=done_status,
        started_at=started_at,
        elapsed_sec=round(time.monotonic() - t0, 3),
        peak_vram_gb=_probe_peak_vram_gb(),
        outputs=[str(report_path), str(cs_path)],
        contact_sheet_rel_path=str(cs_path),
        metrics={"ok_count": ok_count, "failed_count": fail_count},
    )
    (bench_dir / "_DONE.json").write_text(done.model_dump_json(indent=2), encoding="utf-8")
    return report, cs_path, done
