"""Original face sculpting (ComfyUI + micro-defect injection) and SMPL-X petite body_betas.npy."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from ldc.modules.m4a_identity.lora_trainer import ensure_vram_sufficient
from ldc.shared.comfy_client import ComfyClient
from ldc.shared.schemas.common import GenreType, RunMode
from ldc.shared.storage import StorageManager

DEFAULT_CONFIGS_DIR = Path("configs")
DEFAULT_WORKFLOW_SCULPT = Path("workflows/wf_face_sculpt.json")

DEFAULT_MODEL_FILENAMES: dict[str, str] = {
    "UNET_NAME": "flux1-dev.safetensors",
    "CLIP_NAME1": "t5xxl_fp8_e4m3fn.safetensors",
    "CLIP_NAME2": "clip_l.safetensors",
    "VAE_NAME": "ae.safetensors",
    "PULID_MODEL_NAME": "pulid_flux_v0.9.1.safetensors",
}

TYPED_PLACEHOLDER_COERCERS: dict[str, type[int | float]] = {
    "WIDTH": int,
    "HEIGHT": int,
    "SEED": int,
    "STEPS": int,
    "GUIDANCE": float,
    "PULID_WEIGHT": float,
    "CFG": float,
    "SHIFT": float,
}

DEFAULT_MICRO_DEFECTS: dict[GenreType, list[str]] = {
    GenreType.JINGSHEN_XIAOMEI: [
        "subtle skin pores and natural oil sheen on T-zone",
        "slight asymmetric eyebrow arch and baby hairs",
        "minor under-eye tear trough, warm indoor ceiling light",
    ],
    GenreType.JINGZHI_GIRL: [
        "natural fine baby hairs around hairline",
        "subtle realistic skin texture with minimal pores",
        "soft natural daylight, slight asymmetric smile",
    ],
}

FALLBACK_FORBIDDEN_TERMS = [
    "电影感",
    "电影级",
    "大片",
    "棚拍",
    "影楼",
    "8K",
    "4K",
    "超高清",
    "极致细节",
    "商业摄影",
    "单反虚化",
    "奶油肌",
    "无瑕皮肤",
    "九头身",
    "超模身材",
    "cinematic",
    "masterpiece",
    "studio lighting",
    "hyperrealistic",
    "8k uhd",
    "flawless skin",
    "magazine cover",
]


class SculptParams(BaseModel):
    """Parameters for sculpting candidate Master_Face portraits."""

    genre: GenreType
    count: int = Field(default=4, ge=1, le=32)
    base_seed: int = 1001
    steps: int = 24
    cfg: float = 1.0
    width: int = 768
    height: int = 1024
    extra_defects: list[str] = Field(default_factory=list)
    prompt_override: str = ""


class SculptCandidate(BaseModel):
    """Single sculpted candidate face image metadata."""

    candidate_id: str
    image_rel_path: str
    seed: int
    positive_prompt: str
    negative_prompt: str
    micro_defects: list[str] = Field(default_factory=list)


def load_genre_profile(
    genre: GenreType,
    configs_dir: Path | None = None,
) -> dict[str, Any]:
    """Load genre YAML profile from configs/genres/{genre}.yaml with safe fallback."""
    base_dir = configs_dir or DEFAULT_CONFIGS_DIR
    genre_path = base_dir / "genres" / f"{genre.value}.yaml"
    if genre_path.exists():
        data = yaml.safe_load(genre_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {
        "genre_id": genre.value,
        "optical_defaults": {
            "lighting": "natural indoor casual phone lighting",
            "lens": "front phone camera slight wide-angle",
        },
    }


def load_forbidden_terms(configs_dir: Path | None = None) -> list[str]:
    """Load anti-polish and compliance forbidden terms from configs/blacklists.yaml."""
    base_dir = configs_dir or DEFAULT_CONFIGS_DIR
    bl_path = base_dir / "blacklists.yaml"
    if bl_path.exists():
        data = yaml.safe_load(bl_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            terms: list[str] = []
            for key in ("anti_polish_words", "compliance_forbidden_terms"):
                vals = data.get(key)
                if isinstance(vals, list):
                    terms.extend(str(v) for v in vals)
            if terms:
                return terms
    return list(FALLBACK_FORBIDDEN_TERMS)


def sanitize_prompt(prompt: str, forbidden_terms: list[str]) -> str:
    """Remove forbidden anti-polish or compliance terms from prompt text."""
    cleaned = prompt
    for term in sorted(forbidden_terms, key=len, reverse=True):
        if not term:
            continue
        cleaned = re.sub(re.escape(term), "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" ,")


def inject_workflow_params(
    template: dict[str, Any],
    params: dict[str, Any],
    strict: bool = True,
) -> dict[str, Any]:
    """Recursively substitute `{{KEY}}` placeholders with typed numeric coercion."""
    cloned = copy.deepcopy(template)
    unresolved: set[str] = set()

    def _coerce(key: str, val: Any) -> Any:
        coercer = TYPED_PLACEHOLDER_COERCERS.get(key)
        if coercer is not None:
            return coercer(val)
        return val

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(v) for v in node]
        if isinstance(node, str):
            exact_match = re.fullmatch(r"\{\{([A-Z0-9_]+)\}\}", node)
            if exact_match:
                key = exact_match.group(1)
                if key in params:
                    return _coerce(key, params[key])
                unresolved.add(key)
                return node
            out = node
            for key, val in params.items():
                out = out.replace(f"{{{{{key}}}}}", str(val))
            for rem in re.findall(r"\{\{([A-Z0-9_]+)\}\}", out):
                unresolved.add(rem)
            return out
        return node

    rendered = _walk(cloned)
    if strict and unresolved:
        raise ValueError(f"Unresolved workflow placeholders: {sorted(unresolved)}")
    return rendered


def validate_workflow_topology(
    workflow: dict[str, Any],
    *,
    require_flux_guidance: bool = True,
    require_pulid: bool = False,
) -> None:
    """Validate ComfyUI API graph references, no orphan LoadImage, and Flux/PuLID wiring."""
    referenced_ids: set[str] = set()
    by_type: dict[str, list[tuple[str, dict[str, Any]]]] = {}

    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        ctype = str(node.get("class_type", ""))
        by_type.setdefault(ctype, []).append((node_id, node))
        inputs = node.get("inputs", {})
        if isinstance(inputs, dict):
            for val in inputs.values():
                if (
                    isinstance(val, list)
                    and len(val) == 2
                    and isinstance(val[0], str)
                    and isinstance(val[1], int)
                ):
                    if val[0] not in workflow:
                        raise ValueError(f"Node {node_id} references missing node {val[0]}")
                    referenced_ids.add(val[0])

    for load_id, _ in by_type.get("LoadImage", []):
        if load_id not in referenced_ids:
            raise ValueError(f"Orphan LoadImage node {load_id}: output is not referenced")

    ksampler_nodes = by_type.get("KSampler", [])
    if not ksampler_nodes:
        raise ValueError("Workflow missing KSampler node")
    _, ksampler = ksampler_nodes[0]
    ks_inputs = ksampler.get("inputs", {})

    if require_flux_guidance:
        for _, unet_node in by_type.get("UNETLoader", []):
            wdtype = unet_node.get("inputs", {}).get("weight_dtype")
            if wdtype not in {"default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"}:
                raise ValueError(f"Invalid UNETLoader.weight_dtype: {wdtype!r}")
        for _, clip_node in by_type.get("DualCLIPLoader", []):
            ctype_val = clip_node.get("inputs", {}).get("type")
            if ctype_val != "flux":
                raise ValueError(f"DualCLIPLoader.type must be 'flux', got {ctype_val!r}")

        cfg_val = ks_inputs.get("cfg")
        if not isinstance(cfg_val, (int, float)) or isinstance(cfg_val, bool) or cfg_val != 1.0:
            raise ValueError(f"Flux KSampler cfg must be numeric 1.0, got {cfg_val!r}")
        for int_key in ("seed", "steps"):
            iv = ks_inputs.get(int_key)
            if not isinstance(iv, int) or isinstance(iv, bool):
                raise TypeError(f"KSampler.{int_key} must be int, got {iv!r}")

        pos_ref = ks_inputs.get("positive")
        if not (isinstance(pos_ref, list) and pos_ref and pos_ref[0] in workflow):
            raise ValueError("KSampler.positive must reference FluxGuidance")
        pos_node = workflow[pos_ref[0]]
        if pos_node.get("class_type") != "FluxGuidance":
            raise ValueError(
                f"KSampler.positive must come from FluxGuidance, got {pos_node.get('class_type')}"
            )
        guid_val = pos_node.get("inputs", {}).get("guidance")
        if not isinstance(guid_val, (int, float)) or isinstance(guid_val, bool):
            raise ValueError(f"FluxGuidance.guidance must be numeric, got {guid_val!r}")

        neg_ref = ks_inputs.get("negative")
        if not (isinstance(neg_ref, list) and neg_ref and neg_ref[0] in workflow):
            raise ValueError("KSampler.negative must reference ConditioningZeroOut")
        neg_node = workflow[neg_ref[0]]
        if neg_node.get("class_type") != "ConditioningZeroOut":
            raise ValueError(
                "KSampler.negative must come from ConditioningZeroOut, "
                f"got {neg_node.get('class_type')}"
            )

    if require_pulid:
        for _, ins_node in by_type.get("PulidFluxInsightFaceLoader", []):
            prov = ins_node.get("inputs", {}).get("provider")
            if prov not in {"CPU", "CUDA", "ROCM"}:
                raise ValueError(f"Invalid PulidFluxInsightFaceLoader.provider: {prov!r}")
        pulid_nodes = by_type.get("ApplyPulidFlux", [])
        if not pulid_nodes:
            raise ValueError("Workflow missing ApplyPulidFlux node")
        pulid_id, pulid_node = pulid_nodes[0]
        p_inputs = pulid_node.get("inputs", {})
        for fkey in ("weight", "start_at", "end_at"):
            fv = p_inputs.get(fkey)
            if not isinstance(fv, (int, float)) or isinstance(fv, bool):
                raise TypeError(f"ApplyPulidFlux.{fkey} must be numeric, got {fv!r}")
        img_ref = p_inputs.get("image")
        if not (
            isinstance(img_ref, list)
            and img_ref
            and workflow.get(img_ref[0], {}).get("class_type") == "LoadImage"
        ):
            raise ValueError("ApplyPulidFlux.image must reference LoadImage")
        model_ref = ks_inputs.get("model")
        if not (isinstance(model_ref, list) and model_ref and model_ref[0] == pulid_id):
            raise ValueError("KSampler.model must reference ApplyPulidFlux")


def build_sculpt_workflow_payload(
    template: dict[str, Any],
    *,
    positive_prompt: str,
    seed: int,
    filename_prefix: str,
    steps: int = 24,
    guidance: float = 3.5,
    width: int = 768,
    height: int = 1024,
    model_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Render and validate `wf_face_sculpt.json` payload with typed numeric fields."""
    models = dict(DEFAULT_MODEL_FILENAMES)
    if model_overrides:
        for k, v in model_overrides.items():
            models[k.upper()] = v
    payload = inject_workflow_params(
        template,
        {
            **models,
            "POSITIVE_PROMPT": positive_prompt,
            "GUIDANCE": guidance,
            "WIDTH": width,
            "HEIGHT": height,
            "SEED": seed,
            "STEPS": steps,
            "FILENAME_PREFIX": filename_prefix,
        },
        strict=True,
    )
    validate_workflow_topology(payload, require_flux_guidance=True, require_pulid=False)
    return payload


def generate_petite_body_betas(
    genre: GenreType,
    seed: int = 42,
    jitter_scale: float = 0.04,
) -> np.ndarray:
    """Generate a 10-dim SMPL-X petite body shape vector (eliminating 9-head supermodel look)."""
    rng = np.random.default_rng(seed)
    base = (
        np.array([-1.35, -0.45, -0.25, 0.15, -0.10, 0.05, -0.05, 0.02, -0.02, 0.0], dtype=np.float32)
        if genre == GenreType.JINGSHEN_XIAOMEI
        else np.array(
            [-1.15, -0.35, -0.20, 0.10, -0.05, 0.05, -0.03, 0.02, -0.01, 0.0], dtype=np.float32
        )
    )
    noise = rng.normal(0.0, jitter_scale, size=10).astype(np.float32)
    betas = (base + noise).astype(np.float32)
    # Guarantee negative beta[0] (petite stature)
    betas[0] = min(-0.8, float(betas[0]))
    return betas


def save_body_betas(betas: np.ndarray, output_path: Path) -> Path:
    """Validate and persist 10-dim SMPL-X body_betas.npy."""
    arr = np.asarray(betas, dtype=np.float32).reshape(-1)
    if arr.shape != (10,):
        raise ValueError(f"body_betas must have shape (10,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("body_betas contains non-finite values.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, arr)
    return output_path


def load_body_betas(path: Path) -> np.ndarray:
    """Load and validate 10-dim SMPL-X body_betas.npy."""
    arr = np.load(path)
    if arr.shape != (10,):
        raise ValueError(f"Invalid body_betas shape at {path}: expected (10,), got {arr.shape}")
    return arr.astype(np.float32)


def build_sculpt_prompts(
    genre: GenreType,
    extra_defects: list[str] | None = None,
    prompt_override: str = "",
    configs_dir: Path | None = None,
) -> tuple[str, str, list[str]]:
    """Construct positive/negative prompts with realistic micro-defects & anti-polish filtering."""
    profile = load_genre_profile(genre, configs_dir=configs_dir)
    optical = profile.get("optical_defaults", {})
    defects = list(DEFAULT_MICRO_DEFECTS[genre])
    if extra_defects:
        defects.extend(extra_defects)

    if prompt_override:
        raw_pos = f"{prompt_override}, {', '.join(defects)}"
    else:
        lighting = optical.get("lighting", "casual indoor lighting")
        lens = optical.get("lens", "front smartphone camera")
        raw_pos = (
            f"close-up front-facing smartphone selfie portrait of a young Chinese woman, "
            f"original unique face, {lighting}, {lens}, {', '.join(defects)}"
        )

    forbidden = load_forbidden_terms(configs_dir=configs_dir)
    positive = sanitize_prompt(raw_pos, forbidden)
    negative = (
        "studio lighting, 8k, masterpiece, flawless skin, supermodel, airbrushed, "
        "celebrity lookalike, plastic skin, heavy makeup, bokeh, dslr"
    )
    return positive, negative, defects


def _render_synthetic_portrait(
    output_path: Path,
    label: str,
    seed: int,
    size: tuple[int, int] = (384, 512),
) -> Path:
    """Render a deterministic placeholder portrait PNG for `--mode unit`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    bg = tuple(int(c) for c in rng.integers(140, 210, size=3))
    im = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(im)
    w, h = size
    # Simple face oval + eyes + mouth for visual inspection
    draw.ellipse([w * 0.25, h * 0.18, w * 0.75, h * 0.75], fill=(235, 205, 185), outline=(90, 70, 60))
    draw.ellipse([w * 0.36, h * 0.38, w * 0.43, h * 0.43], fill=(40, 35, 35))
    draw.ellipse([w * 0.57, h * 0.38, w * 0.64, h * 0.43], fill=(40, 35, 35))
    draw.arc([w * 0.42, h * 0.53, w * 0.58, h * 0.62], start=10, end=170, fill=(140, 70, 70), width=2)
    draw.text((12, 12), label, fill=(25, 25, 30))
    im.save(output_path)
    return output_path


def sculpt_master_face_candidates(
    blogger_id: str,
    genre: GenreType,
    storage: StorageManager,
    mode: RunMode,
    count: int = 4,
    base_seed: int = 1001,
    extra_defects: list[str] | None = None,
    prompt_override: str = "",
    comfy_client: ComfyClient | None = None,
    workflow_path: Path | None = None,
    vram_probe: Callable[[], float | None] | None = None,
) -> list[SculptCandidate]:
    """Generate candidate Master_Face portraits (synthetic in unit mode, ComfyUI in smoke/prod)."""
    ensure_vram_sufficient(mode=mode, vram_probe=vram_probe)
    positive, negative, defects = build_sculpt_prompts(
        genre=genre,
        extra_defects=extra_defects,
        prompt_override=prompt_override,
    )

    out_rel_dir = f"04_assets_locked/bloggers/{blogger_id}/work/sculpt"
    candidates: list[SculptCandidate] = []

    if mode == RunMode.UNIT:
        for idx in range(count):
            seed = base_seed + idx
            cand_id = f"sculpt_{idx + 1:02d}"
            rel_path = f"{out_rel_dir}/{cand_id}.png"
            _render_synthetic_portrait(
                storage.resolve(rel_path),
                label=f"{blogger_id} | {cand_id} | seed={seed}",
                seed=seed,
            )
            candidates.append(
                SculptCandidate(
                    candidate_id=cand_id,
                    image_rel_path=rel_path,
                    seed=seed,
                    positive_prompt=positive,
                    negative_prompt=negative,
                    micro_defects=defects,
                )
            )
        return candidates

    wf_file = workflow_path or DEFAULT_WORKFLOW_SCULPT
    template = json.loads(wf_file.read_text(encoding="utf-8"))
    client = comfy_client or ComfyClient()
    if not client.health_check():
        raise ConnectionError(f"ComfyUI is not reachable at {client.base_url}")

    for idx in range(count):
        seed = base_seed + idx
        cand_id = f"sculpt_{idx + 1:02d}"
        rel_path = f"{out_rel_dir}/{cand_id}.png"
        payload = build_sculpt_workflow_payload(
            template,
            positive_prompt=positive,
            seed=seed,
            filename_prefix=f"{blogger_id}_{cand_id}",
            steps=24,
            guidance=3.5,
            width=768,
            height=1024,
        )
        target = storage.resolve(rel_path)
        client.run_and_download_first_image(payload, target)
        candidates.append(
            SculptCandidate(
                candidate_id=cand_id,
                image_rel_path=rel_path,
                seed=seed,
                positive_prompt=positive,
                negative_prompt=negative,
                micro_defects=defects,
            )
        )
    return candidates
