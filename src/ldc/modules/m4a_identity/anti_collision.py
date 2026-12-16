"""InsightFace buffalo_l identity embedding, anti-collision (<0.35), ortho (>0.62) & npz cache."""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from ldc.shared.schemas.m4a import AntiCollisionRecord, OrthoEvalResult
from ldc.shared.storage import StorageManager

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class NoFaceDetectedError(ValueError):
    """Raised when no face is detected in a candidate or seed image."""


class IdentityGateError(RuntimeError):
    """Raised when anti-collision (<0.35) or ortho-consistency (>0.62) gate fails."""


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector.")
    return (arr / norm).astype(np.float32)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two embedding vectors."""
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    return float(np.dot(a, b))


def clamp_unit_interval(val: float) -> float:
    """Clamp a cosine similarity value to [0.0, 1.0] for schema bounds."""
    return max(0.0, min(1.0, float(val)))


def make_vector_with_cosine(base: np.ndarray, target_cosine: float, seed: int = 0) -> np.ndarray:
    """Deterministically construct a unit vector with exact cosine similarity to `base`."""
    if not -1.0 <= target_cosine <= 1.0:
        raise ValueError(f"target_cosine must be in [-1.0, 1.0], got {target_cosine}")
    b = l2_normalize(base)
    rng = np.random.default_rng(seed)
    rand_vec = rng.standard_normal(b.shape[0]).astype(np.float32)
    ortho = rand_vec - float(np.dot(rand_vec, b)) * b
    ortho_norm = float(np.linalg.norm(ortho))
    if ortho_norm <= 1e-8:
        ortho = np.roll(b, 1) - float(np.dot(np.roll(b, 1), b)) * b
        ortho_norm = float(np.linalg.norm(ortho))
    u = ortho / ortho_norm
    sin_theta = float(np.sqrt(max(0.0, 1.0 - target_cosine * target_cosine)))
    return l2_normalize(target_cosine * b + sin_theta * u)


def read_image_bgr(image_path: Path) -> np.ndarray:
    """Read image as BGR uint8 ndarray, safely supporting Windows Unicode/space/emoji paths."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        import cv2  # type: ignore[import-not-found]

        raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if bgr is not None:
            return bgr
    except ImportError:
        pass

    try:
        with Image.open(image_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        return np.ascontiguousarray(rgb[:, :, ::-1])
    except OSError as exc:
        raise ValueError(f"Failed to decode image at {image_path}: {exc}") from exc


def resolve_insightface_root(model_root: Path | None = None) -> Path:
    """Resolve InsightFace model cache root, preferring $LDC_DATA_ROOT/00_models_cache/insightface."""
    if model_root is not None:
        return model_root.expanduser().resolve()
    data_root = os.environ.get("LDC_DATA_ROOT")
    if data_root:
        return Path(data_root).expanduser().resolve() / "00_models_cache" / "insightface"
    return Path.home() / ".insightface"


class EmbeddingProvider(Protocol):
    """Protocol for face identity embedding extractors."""

    model_name: str

    def extract(self, image_path: Path) -> np.ndarray: ...


class MockEmbeddingProvider:
    """Deterministic zero-GPU embedding provider for `--mode unit` and unit tests."""

    model_name: str = "insightface_buffalo_l"

    def __init__(
        self,
        overrides: dict[str, np.ndarray] | None = None,
        dim: int = 512,
    ) -> None:
        self.overrides: dict[str, np.ndarray] = {}
        if overrides:
            for k, v in overrides.items():
                self.overrides[k] = l2_normalize(v)
        self.dim = dim

    def extract(self, image_path: Path) -> np.ndarray:
        candidates = [
            str(image_path),
            str(image_path.resolve()),
            image_path.name,
            image_path.stem,
        ]
        for key in candidates:
            if key in self.overrides:
                return self.overrides[key]

        digest = hashlib.sha256(image_path.name.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)
        return l2_normalize(rng.standard_normal(self.dim).astype(np.float32))


class InsightFaceEmbeddingProvider:
    """Lazy-loaded InsightFace `buffalo_l` embedding extractor for GPU/CPU execution."""

    model_name: str = "insightface_buffalo_l"

    def __init__(
        self,
        pack_name: str = "buffalo_l",
        det_size: tuple[int, int] = (640, 640),
        providers: list[str] | None = None,
        model_root: Path | None = None,
    ) -> None:
        self.pack_name = pack_name
        self.det_size = det_size
        self.providers = providers
        self.model_root = model_root
        self._app: object | None = None

    def _resolve_providers_and_ctx(self) -> tuple[list[str], int]:
        if self.providers is not None:
            ctx_id = 0 if "CUDAExecutionProvider" in self.providers else -1
            return self.providers, ctx_id
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            avail = ort.get_available_providers()
            if "CUDAExecutionProvider" in avail:
                return ["CUDAExecutionProvider", "CPUExecutionProvider"], 0
        except ImportError:
            pass
        return ["CPUExecutionProvider"], -1

    def _ensure_app(self) -> object:
        if self._app is not None:
            return self._app
        try:
            from insightface.app import FaceAnalysis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "insightface is required for non-unit anti-collision/ortho evaluation. "
                "Install with `pip install -e '.[m4a]'` on Colab L4/A100."
            ) from exc

        root = resolve_insightface_root(self.model_root)
        root.mkdir(parents=True, exist_ok=True)
        providers, ctx_id = self._resolve_providers_and_ctx()
        app = FaceAnalysis(name=self.pack_name, root=str(root), providers=providers)
        app.prepare(ctx_id=ctx_id, det_size=self.det_size)
        self._app = app
        return app

    def extract(self, image_path: Path) -> np.ndarray:
        app = self._ensure_app()
        bgr = read_image_bgr(image_path)
        faces = app.get(bgr)  # type: ignore[attr-defined]
        if not faces:
            raise NoFaceDetectedError(f"No face detected in image: {image_path}")

        def _bbox_area(face: object) -> float:
            bbox = getattr(face, "bbox", [0.0, 0.0, 0.0, 0.0])
            return float(max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1]))

        if len(faces) > 1:
            logger.info(
                "Detected %d faces in %s; selecting largest bounding box.",
                len(faces),
                image_path.name,
            )

        primary = max(faces, key=_bbox_area)
        emb = getattr(primary, "normed_embedding", None)
        if emb is None:
            emb = primary.embedding
        return l2_normalize(np.asarray(emb, dtype=np.float32))


class SeedSimilarityMatch(BaseModel):
    """Per-seed similarity detail for auditability and contact sheet rendering."""

    seed_id: str
    seed_path: str
    cosine_similarity: float


class AntiCollisionEvaluation(BaseModel):
    """Full anti-collision evaluation result including per-seed match details."""

    record: AntiCollisionRecord
    matches: list[SeedSimilarityMatch] = Field(default_factory=list)


class CandidateAntiCollisionItem(BaseModel):
    """Per-candidate anti-collision summary for batch sculpt screening."""

    candidate_id: str
    image_rel_path: str
    max_cosine_similarity: float | None = None
    closest_seed_id: str = ""
    passed: bool = False
    error: str = ""


class AntiCollisionBatchReport(BaseModel):
    """Batch anti-collision report across all sculpted candidate portraits."""

    blogger_id: str
    threshold: float = 0.35
    total_candidates: int
    passed_count: int
    best_candidate_id: str | None = None
    best_candidate_rel_path: str | None = None
    results: list[CandidateAntiCollisionItem] = Field(default_factory=list)


class SeedDirScanStats(BaseModel):
    """Per-directory face extraction statistics for seed_frames indexing."""

    dir_name: str
    blogger_code: str
    total_images: int
    valid_faces: int
    skipped_images: list[str] = Field(default_factory=list)


class SeedIndexReport(BaseModel):
    """Summary report produced by `index-seeds`."""

    model_name: str = "insightface_buffalo_l"
    cache_path: str
    total_images: int
    valid_faces: int
    skipped_count: int
    directories: list[SeedDirScanStats] = Field(default_factory=list)


@dataclass
class SeedEmbeddingsCache:
    """In-memory representation of persisted `seed_embeddings.npz`."""

    embeddings: np.ndarray
    seed_ids: list[str]
    rel_paths: list[str]
    dir_names: list[str]
    blogger_codes: list[str]
    model_name: str = "insightface_buffalo_l"


def save_seed_embeddings_cache(cache_path: Path, cache: SeedEmbeddingsCache) -> Path:
    """Persist seed embeddings and metadata indices to compressed `.npz`."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        embeddings=np.asarray(cache.embeddings, dtype=np.float32),
        seed_ids=np.asarray(cache.seed_ids, dtype=np.str_),
        rel_paths=np.asarray(cache.rel_paths, dtype=np.str_),
        dir_names=np.asarray(cache.dir_names, dtype=np.str_),
        blogger_codes=np.asarray(cache.blogger_codes, dtype=np.str_),
        model_name=np.asarray([cache.model_name], dtype=np.str_),
    )
    return cache_path


def load_seed_embeddings_cache(cache_path: Path) -> SeedEmbeddingsCache:
    """Load `seed_embeddings.npz` safely without pickle."""
    with np.load(cache_path, allow_pickle=False) as data:
        return SeedEmbeddingsCache(
            embeddings=np.asarray(data["embeddings"], dtype=np.float32),
            seed_ids=[str(x) for x in data["seed_ids"].tolist()],
            rel_paths=[str(x) for x in data["rel_paths"].tolist()],
            dir_names=[str(x) for x in data["dir_names"].tolist()],
            blogger_codes=[str(x) for x in data["blogger_codes"].tolist()],
            model_name=str(data["model_name"][0]),
        )


def _extract_blogger_code(dir_name: str) -> str:
    return dir_name.split("_", 1)[0] if "_" in dir_name else dir_name


def build_seed_embedding_index(
    storage: StorageManager,
    provider: EmbeddingProvider,
    seed_dir: Path | None = None,
    cache_path: Path | None = None,
) -> tuple[SeedEmbeddingsCache, SeedIndexReport]:
    """Scan seed_frames, skip 0-face images safely, and persist `seed_embeddings.npz`."""
    root = seed_dir.resolve() if seed_dir is not None else storage.resolve("01_m1_raw/seed_frames")
    if not root.exists():
        raise FileNotFoundError(f"Seed frames directory not found: {root}")

    resolved_cache = cache_path or storage.resolve("01_m1_raw/seed_embeddings.npz")

    dir_stats: list[SeedDirScanStats] = []
    vectors: list[np.ndarray] = []
    seed_ids: list[str] = []
    rel_paths: list[str] = []
    dir_names: list[str] = []
    blogger_codes: list[str] = []

    subdirs = sorted(p for p in root.iterdir() if p.is_dir())
    scan_groups: list[tuple[str, list[Path]]] = []
    for sub in subdirs:
        imgs = sorted(
            p for p in sub.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        scan_groups.append((sub.name, imgs))

    top_imgs = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if top_imgs:
        scan_groups.append((".", top_imgs))

    total_images = 0
    total_valid = 0
    total_skipped = 0

    for dname, imgs in scan_groups:
        bcode = _extract_blogger_code(dname)
        skipped: list[str] = []
        valid_in_dir = 0
        for img_path in imgs:
            total_images += 1
            try:
                vec = provider.extract(img_path)
            except (NoFaceDetectedError, ValueError, OSError) as exc:
                logger.warning("Skipping seed image %s: %s", img_path, exc)
                skipped.append(img_path.name)
                total_skipped += 1
                continue

            vectors.append(l2_normalize(vec))
            sid = f"{dname}/{img_path.name}" if dname != "." else img_path.name
            seed_ids.append(sid)
            rel_paths.append(str(img_path.relative_to(root)).replace("\\", "/"))
            dir_names.append(dname)
            blogger_codes.append(bcode)
            valid_in_dir += 1
            total_valid += 1

        dir_stats.append(
            SeedDirScanStats(
                dir_name=dname,
                blogger_code=bcode,
                total_images=len(imgs),
                valid_faces=valid_in_dir,
                skipped_images=skipped,
            )
        )

    emb_matrix = (
        np.stack(vectors, axis=0).astype(np.float32)
        if vectors
        else np.zeros((0, 512), dtype=np.float32)
    )
    cache = SeedEmbeddingsCache(
        embeddings=emb_matrix,
        seed_ids=seed_ids,
        rel_paths=rel_paths,
        dir_names=dir_names,
        blogger_codes=blogger_codes,
        model_name=provider.model_name,
    )
    save_seed_embeddings_cache(resolved_cache, cache)

    report = SeedIndexReport(
        model_name=provider.model_name,
        cache_path=str(resolved_cache),
        total_images=total_images,
        valid_faces=total_valid,
        skipped_count=total_skipped,
        directories=dir_stats,
    )
    return cache, report


def discover_seed_frames(
    storage: StorageManager,
    seed_dir: Path | None = None,
) -> list[tuple[str, Path]]:
    """Discover seed reference frames under 01_m1_raw/seed_frames or a custom directory."""
    root = seed_dir.resolve() if seed_dir is not None else storage.resolve("01_m1_raw/seed_frames")
    if not root.exists():
        return []
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    entries: list[tuple[str, Path]] = []
    for path in files:
        rel = path.relative_to(root)
        seed_id = rel.parent.name if rel.parent != Path(".") else path.stem
        entries.append((f"{seed_id}/{path.name}", path))
    return entries


def check_anti_collision_against_cache(
    candidate_path: Path,
    cache: SeedEmbeddingsCache,
    provider: EmbeddingProvider,
    threshold: float = 0.35,
    exclude_seed_ids: set[str] | None = None,
) -> AntiCollisionEvaluation:
    """Compare candidate Master_Face against cached `seed_embeddings.npz`; pass iff max < threshold."""
    if cache.embeddings.shape[0] == 0:
        raise ValueError("Seed embeddings cache is empty.")

    cand_vec = l2_normalize(provider.extract(candidate_path))
    sims = cache.embeddings @ cand_vec

    matches: list[SeedSimilarityMatch] = []
    max_sim = -1.0
    closest_seed_id = ""

    for idx, sid in enumerate(cache.seed_ids):
        if exclude_seed_ids and sid in exclude_seed_ids:
            continue
        sim = float(sims[idx])
        matches.append(
            SeedSimilarityMatch(
                seed_id=sid,
                seed_path=cache.rel_paths[idx],
                cosine_similarity=round(sim, 6),
            )
        )
        if sim > max_sim:
            max_sim = sim
            closest_seed_id = sid

    if not matches:
        raise ValueError("No eligible seed embeddings remain after exclusions.")

    record = AntiCollisionRecord(
        model_name=provider.model_name,
        checked_seed_count=len(matches),
        max_cosine_similarity=round(clamp_unit_interval(max_sim), 6),
        threshold=threshold,
        passed=max_sim < threshold,
        closest_seed_id=closest_seed_id,
    )
    return AntiCollisionEvaluation(record=record, matches=matches)


def check_anti_collision(
    candidate_path: Path,
    seed_entries: list[tuple[str, Path]],
    provider: EmbeddingProvider,
    threshold: float = 0.35,
) -> AntiCollisionEvaluation:
    """Compare candidate Master_Face against all seed frames; pass iff max_sim < threshold."""
    if not seed_entries:
        raise ValueError("seed_entries must not be empty for anti-collision check.")

    cand_vec = provider.extract(candidate_path)
    matches: list[SeedSimilarityMatch] = []
    max_sim = -1.0
    closest_seed_id = ""

    for seed_id, seed_path in seed_entries:
        try:
            seed_vec = provider.extract(seed_path)
        except (NoFaceDetectedError, ValueError, OSError) as exc:
            logger.warning("Skipping seed frame %s during anti-collision: %s", seed_path, exc)
            continue
        sim = cosine_similarity(cand_vec, seed_vec)
        matches.append(
            SeedSimilarityMatch(
                seed_id=seed_id,
                seed_path=str(seed_path),
                cosine_similarity=round(sim, 6),
            )
        )
        if sim > max_sim:
            max_sim = sim
            closest_seed_id = seed_id

    if not matches:
        raise ValueError("No valid face embeddings could be extracted from seed_entries.")

    passed = max_sim < threshold
    record = AntiCollisionRecord(
        model_name=provider.model_name,
        checked_seed_count=len(matches),
        max_cosine_similarity=round(clamp_unit_interval(max_sim), 6),
        threshold=threshold,
        passed=passed,
        closest_seed_id=closest_seed_id,
    )
    return AntiCollisionEvaluation(record=record, matches=matches)


def evaluate_ortho_consistency(
    scene_image_paths: list[Path],
    provider: EmbeddingProvider,
    threshold: float = 0.62,
) -> OrthoEvalResult:
    """Cross-lighting/cross-scene pairwise identity check; pass iff min_pairwise > threshold."""
    if len(scene_image_paths) < 2:
        raise ValueError("At least 2 scene images are required for pairwise ortho evaluation.")

    embeddings = [provider.extract(p) for p in scene_image_paths]
    pairwise_sims = [
        cosine_similarity(embeddings[i], embeddings[j])
        for i, j in combinations(range(len(embeddings)), 2)
    ]
    raw_min = min(pairwise_sims)
    raw_mean = sum(pairwise_sims) / len(pairwise_sims)

    return OrthoEvalResult(
        test_scene_count=len(scene_image_paths),
        min_pairwise_cosine=round(clamp_unit_interval(raw_min), 6),
        mean_pairwise_cosine=round(clamp_unit_interval(raw_mean), 6),
        threshold=threshold,
        passed=raw_min > threshold,
    )
