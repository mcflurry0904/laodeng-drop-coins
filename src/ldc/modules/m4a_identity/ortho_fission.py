"""Orthogonal multi-angle fission ('平光、纯底、杂衣、多角'), 0.65~0.85 filtering, and stripped captions."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from ldc.modules.m4a_identity.anti_collision import EmbeddingProvider, cosine_similarity
from ldc.modules.m4a_identity.face_sculpt import (
    DEFAULT_MODEL_FILENAMES,
    inject_workflow_params,
    validate_workflow_topology,
)
from ldc.modules.m4a_identity.lora_trainer import ensure_vram_sufficient
from ldc.shared.comfy_client import ComfyClient
from ldc.shared.schemas.common import RunMode
from ldc.shared.storage import StorageManager

DEFAULT_WORKFLOW_FISSION = Path("workflows/wf_ortho_fission.json")

ANGLES = [
    "front view at eye level",
    "slight 15-degree left turn",
    "slight 15-degree right turn",
    "3/4 left profile",
    "3/4 right profile",
    "slight high-angle selfie perspective",
    "slight low-angle casual perspective",
]

EXPRESSIONS = [
    "neutral relaxed expression",
    "soft closed-lip smile",
    "subtle curious gaze",
    "slight chin tilt",
    "relaxed candid look",
]

OUTFITS = [
    "oversized grey cotton hoodie",
    "black ribbed knit cardigan",
    "white crew-neck t-shirt",
    "washed denim jacket over tee",
    "beige casual sweatshirt",
    "striped long-sleeve pullover",
    "dark green zip-up fleece",
]

LIGHTING_PROFILES = [
    "flat even diffused indoor lighting, no harsh shadows",
    "flat overcast window daylight, soft uniform illumination",
    "flat neutral ceiling light, even skin illumination",
]

# Stripped caption rule: remove facial identity descriptors & anti-polish words
FACIAL_IDENTITY_STRIP_PATTERNS = [
    re.compile(r"\b(big|large|almond|round|narrow|phoenix|monolid|double[- ]eyelid)\s+eyes\b", re.IGNORECASE),
    re.compile(r"\b(high|tall|button|flat|aquiline)\s+nose(\s+bridge)?\b", re.IGNORECASE),
    re.compile(r"\b(full|thin|plump|cherry)\s+lips\b", re.IGNORECASE),
    re.compile(r"\b(oval|round|square|heart[- ]shaped|v[- ]shaped|sharp)\s+(face|jaw|jawline|chin)\b", re.IGNORECASE),
    re.compile(r"\b(fair|pale|tan|porcelain|flawless|creamy)\s+skin\b", re.IGNORECASE),
    re.compile(r"\b(long|short|curly|straight|wavy|black|brown|blonde)\s+hair\b", re.IGNORECASE),
    re.compile(r"\b(beauty\s+mark|mole|dimples?|freckles?|tear\s+trough)\b", re.IGNORECASE),
    re.compile(r"\b(8k|4k|uhd|masterpiece|cinematic|studio\s+lighting|hyperrealistic)\b", re.IGNORECASE),
    re.compile(r"(双眼皮|单眼皮|大眼睛|高鼻梁|瓜子脸|鹅蛋脸|樱桃嘴|奶油肌|无瑕皮肤|棚拍|影楼|电影感|8K|4K)"),
]


class FissionSpec(BaseModel):
    """Single planned fission variation."""

    sample_id: str
    angle: str
    expression: str
    outfit: str
    lighting: str
    background: str = "plain off-white wall background"
    seed: int


class FissionCandidate(BaseModel):
    """Generated candidate fission image before similarity filtering."""

    spec: FissionSpec
    image_rel_path: str


class FissionEvaluatedSample(BaseModel):
    """Similarity-evaluated fission sample."""

    sample_id: str
    image_rel_path: str
    similarity: float
    kept: bool
    reject_reason: str = ""
    caption_rel_path: str | None = None
    caption_text: str = ""


class FissionSummary(BaseModel):
    """Summary of ortho fission generation, 0.65~0.85 filtering, and captioning."""

    total_candidates: int
    kept_count: int
    dropped_drift_count: int
    dropped_clone_count: int
    sim_min: float = 0.65
    sim_max: float = 0.85
    target_count: int = 40
    dataset_rel_dir: str
    samples: list[FissionEvaluatedSample] = Field(default_factory=list)


def strip_facial_identity_terms(text: str) -> str:
    """Strip facial identity descriptors and anti-polish buzzwords from a caption."""
    cleaned = text
    for pattern in FACIAL_IDENTITY_STRIP_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" ,")


def generate_stripped_caption(
    trigger_word: str,
    outfit: str,
    lighting: str,
    angle: str,
    expression: str,
    background: str = "plain off-white wall background",
) -> str:
    """Generate a stripped L2 LoRA caption describing only outfit, lighting, angle, and backdrop."""
    raw = f"{trigger_word}, {angle}, {expression}, wearing {outfit}, {lighting}, {background}"
    return strip_facial_identity_terms(raw)


def build_fission_plan(count: int = 60, base_seed: int = 2001) -> list[FissionSpec]:
    """Build a balanced multi-angle, flat-lit, plain-backdrop, varied-outfit plan."""
    specs: list[FissionSpec] = []
    for idx in range(count):
        specs.append(
            FissionSpec(
                sample_id=f"fis_{idx + 1:03d}",
                angle=ANGLES[idx % len(ANGLES)],
                expression=EXPRESSIONS[(idx // len(ANGLES)) % len(EXPRESSIONS)],
                outfit=OUTFITS[idx % len(OUTFITS)],
                lighting=LIGHTING_PROFILES[idx % len(LIGHTING_PROFILES)],
                seed=base_seed + idx,
            )
        )
    return specs


def _render_fission_placeholder(output_path: Path, spec: FissionSpec) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (384, 512), (225, 224, 220))
    draw = ImageDraw.Draw(im)
    draw.rectangle([96, 120, 288, 390], fill=(205, 185, 170), outline=(90, 90, 90))
    draw.text((12, 12), f"{spec.sample_id} | seed={spec.seed}", fill=(30, 30, 35))
    draw.text((12, 32), spec.angle[:40], fill=(60, 60, 65))
    im.save(output_path)
    return output_path


def build_fission_workflow_payload(
    template: dict[str, Any],
    *,
    master_face_image: str,
    positive_prompt: str,
    seed: int,
    filename_prefix: str,
    steps: int = 22,
    guidance: float = 3.5,
    pulid_weight: float = 0.85,
    width: int = 768,
    height: int = 1024,
    model_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Render and validate `wf_ortho_fission.json` payload with PuLID-Flux & FluxGuidance."""
    models = dict(DEFAULT_MODEL_FILENAMES)
    if model_overrides:
        for k, v in model_overrides.items():
            models[k.upper()] = v
    payload = inject_workflow_params(
        template,
        {
            **models,
            "MASTER_FACE_IMAGE": master_face_image,
            "POSITIVE_PROMPT": positive_prompt,
            "GUIDANCE": guidance,
            "PULID_WEIGHT": pulid_weight,
            "WIDTH": width,
            "HEIGHT": height,
            "SEED": seed,
            "STEPS": steps,
            "FILENAME_PREFIX": filename_prefix,
        },
        strict=True,
    )
    validate_workflow_topology(payload, require_flux_guidance=True, require_pulid=True)
    return payload


def generate_fission_candidates(
    blogger_id: str,
    master_face_rel_path: str,
    storage: StorageManager,
    mode: RunMode,
    count: int = 60,
    base_seed: int = 2001,
    comfy_client: ComfyClient | None = None,
    workflow_path: Path | None = None,
    vram_probe: Callable[[], float | None] | None = None,
    pulid_weight: float = 0.85,
    guidance: float = 3.5,
    model_overrides: dict[str, str] | None = None,
) -> list[FissionCandidate]:
    """Generate multi-angle fission candidates (synthetic in unit mode, ComfyUI in smoke/prod)."""
    ensure_vram_sufficient(mode=mode, vram_probe=vram_probe)
    specs = build_fission_plan(count=count, base_seed=base_seed)
    raw_rel_dir = f"04_assets_locked/bloggers/{blogger_id}/work/fission_raw"
    candidates: list[FissionCandidate] = []

    if mode == RunMode.UNIT:
        for spec in specs:
            rel_path = f"{raw_rel_dir}/{spec.sample_id}.png"
            _render_fission_placeholder(storage.resolve(rel_path), spec)
            candidates.append(FissionCandidate(spec=spec, image_rel_path=rel_path))
        return candidates

    wf_file = workflow_path or DEFAULT_WORKFLOW_FISSION
    template = json.loads(wf_file.read_text(encoding="utf-8"))
    client = comfy_client or ComfyClient()
    if not client.health_check():
        raise ConnectionError(f"ComfyUI is not reachable at {client.base_url}")

    master_face_abs = str(storage.resolve(master_face_rel_path))
    for spec in specs:
        rel_path = f"{raw_rel_dir}/{spec.sample_id}.png"
        pos_prompt = (
            f"{spec.angle}, {spec.expression}, wearing {spec.outfit}, "
            f"{spec.lighting}, {spec.background}"
        )
        payload = build_fission_workflow_payload(
            template,
            master_face_image=master_face_abs,
            positive_prompt=pos_prompt,
            seed=spec.seed,
            filename_prefix=f"{blogger_id}_{spec.sample_id}",
            steps=22,
            guidance=guidance,
            pulid_weight=pulid_weight,
            model_overrides=model_overrides,
        )
        prompt_id = client.queue_prompt(payload)
        client.wait_for_history(prompt_id)
        target = storage.resolve(rel_path)
        if not target.exists():
            _render_fission_placeholder(target, spec)
        candidates.append(FissionCandidate(spec=spec, image_rel_path=rel_path))
    return candidates


def filter_and_caption_fission(
    master_face_path: Path,
    candidates: list[FissionCandidate],
    provider: EmbeddingProvider,
    storage: StorageManager,
    blogger_id: str,
    trigger_word: str,
    sim_min: float = 0.65,
    sim_max: float = 0.85,
    target_max: int = 45,
) -> FissionSummary:
    """Filter candidates to [sim_min, sim_max] and emit stripped `.txt` captions."""
    master_vec = provider.extract(master_face_path)
    curated_rel_dir = f"04_assets_locked/bloggers/{blogger_id}/work/fission_curated"
    curated_dir = storage.resolve(curated_rel_dir)
    curated_dir.mkdir(parents=True, exist_ok=True)

    evaluated: list[tuple[FissionCandidate, float]] = []
    for cand in candidates:
        cand_vec = provider.extract(storage.resolve(cand.image_rel_path))
        sim = cosine_similarity(master_vec, cand_vec)
        evaluated.append((cand, sim))

    in_range = [(c, s) for c, s in evaluated if sim_min <= s <= sim_max]
    midpoint = (sim_min + sim_max) / 2.0
    if len(in_range) > target_max:
        in_range_sorted = sorted(in_range, key=lambda item: abs(item[1] - midpoint))
        kept_ids = {c.spec.sample_id for c, _ in in_range_sorted[:target_max]}
    else:
        kept_ids = {c.spec.sample_id for c, _ in in_range}

    samples: list[FissionEvaluatedSample] = []
    dropped_drift = 0
    dropped_clone = 0
    kept_count = 0

    for cand, sim in evaluated:
        sid = cand.spec.sample_id
        if sid in kept_ids:
            kept_count += 1
            src = storage.resolve(cand.image_rel_path)
            dst_img_rel = f"{curated_rel_dir}/{src.name}"
            dst_img = storage.resolve(dst_img_rel)
            if src != dst_img:
                shutil.copy2(src, dst_img)

            caption_text = generate_stripped_caption(
                trigger_word=trigger_word,
                outfit=cand.spec.outfit,
                lighting=cand.spec.lighting,
                angle=cand.spec.angle,
                expression=cand.spec.expression,
                background=cand.spec.background,
            )
            dst_txt_rel = f"{curated_rel_dir}/{src.stem}.txt"
            storage.resolve(dst_txt_rel).write_text(caption_text, encoding="utf-8")
            samples.append(
                FissionEvaluatedSample(
                    sample_id=sid,
                    image_rel_path=dst_img_rel,
                    similarity=round(sim, 6),
                    kept=True,
                    caption_rel_path=dst_txt_rel,
                    caption_text=caption_text,
                )
            )
        else:
            if sim < sim_min:
                reason = "identity_drift"
                dropped_drift += 1
            elif sim > sim_max:
                reason = "over_similar_clone"
                dropped_clone += 1
            else:
                reason = "over_target_cap"
            samples.append(
                FissionEvaluatedSample(
                    sample_id=sid,
                    image_rel_path=cand.image_rel_path,
                    similarity=round(sim, 6),
                    kept=False,
                    reject_reason=reason,
                )
            )

    return FissionSummary(
        total_candidates=len(candidates),
        kept_count=kept_count,
        dropped_drift_count=dropped_drift,
        dropped_clone_count=dropped_clone,
        sim_min=sim_min,
        sim_max=sim_max,
        target_count=target_max,
        dataset_rel_dir=curated_rel_dir,
        samples=samples,
    )
