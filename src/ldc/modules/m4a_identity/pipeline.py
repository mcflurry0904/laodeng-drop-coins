"""M4-A pure business pipeline: sculpt, anti-collision, fission, train, verify & lock."""

from __future__ import annotations

import hashlib
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from ldc.modules.m4a_identity.anti_collision import (
    IMAGE_EXTENSIONS,
    AntiCollisionBatchReport,
    AntiCollisionEvaluation,
    CandidateAntiCollisionItem,
    EmbeddingProvider,
    IdentityGateError,
    InsightFaceEmbeddingProvider,
    MockEmbeddingProvider,
    NoFaceDetectedError,
    SeedEmbeddingsCache,
    SeedIndexReport,
    build_seed_embedding_index,
    check_anti_collision,
    check_anti_collision_against_cache,
    discover_seed_frames,
    evaluate_ortho_consistency,
    l2_normalize,
    load_seed_embeddings_cache,
    make_vector_with_cosine,
)
from ldc.modules.m4a_identity.face_sculpt import (
    SculptCandidate,
    generate_petite_body_betas,
    load_body_betas,
    save_body_betas,
    sculpt_master_face_candidates,
)
from ldc.modules.m4a_identity.lora_trainer import (
    LoraTrainRequest,
    LoraTrainResult,
    train_lora,
)
from ldc.modules.m4a_identity.ortho_fission import (
    FissionSummary,
    filter_and_caption_fission,
    generate_fission_candidates,
)
from ldc.shared.comfy_client import ComfyClient
from ldc.shared.contact_sheet import render_contact_sheet
from ldc.shared.schemas.common import (
    AssetRef,
    ContactSheetItem,
    DoneReport,
    GenreType,
    RunMode,
    utc_now,
)
from ldc.shared.schemas.m4a import (
    AntiCollisionRecord,
    BloggerAssetBundle,
    LoraArtifact,
    OrthoEvalResult,
)
from ldc.shared.storage import StorageManager


class M4AConfig(BaseModel):
    """M4-A thresholds and runtime configuration."""

    anti_collision_max_cosine: float = 0.35
    fission_sim_range: tuple[float, float] = (0.65, 0.85)
    fission_target_count: int = 40
    ortho_eval_min_cosine: float = 0.62
    guidance: float = 3.5
    pulid_weight: float = 0.85
    l1_l2_min_vram_gb: float = 20.0
    l3_min_vram_gb: float = 38.0
    models: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path) -> M4AConfig:
        if not path.exists():
            return cls()
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        sec = raw.get("m4a", {}) if isinstance(raw, dict) else {}
        return cls.model_validate(sec)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class M4APipeline:
    """Core M4-A orchestrator (pure business logic, no CLI/HTTP coupling)."""

    def __init__(
        self,
        storage: StorageManager,
        config: M4AConfig | None = None,
        comfy_client: ComfyClient | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        vram_probe: Callable[[], float | None] | None = None,
        command_runner: Callable[[list[str]], Any] | None = None,
    ) -> None:
        self.storage = storage
        self.config = config or M4AConfig()
        self.comfy_client = comfy_client
        self.embedding_provider = embedding_provider
        self.vram_probe = vram_probe
        self.command_runner = command_runner

    def _get_provider(
        self,
        mode: RunMode,
        unit_overrides: dict[str, np.ndarray] | None = None,
    ) -> EmbeddingProvider:
        if self.embedding_provider is not None:
            return self.embedding_provider
        if mode == RunMode.UNIT:
            return MockEmbeddingProvider(overrides=unit_overrides)
        return InsightFaceEmbeddingProvider()

    def _bootstrap_unit_seeds(self, count: int = 4) -> list[tuple[str, Path]]:
        seed_dir = self.storage.resolve("01_m1_raw/seed_frames/unit_seed_01")
        seed_dir.mkdir(parents=True, exist_ok=True)
        entries: list[tuple[str, Path]] = []
        for idx in range(count):
            p = seed_dir / f"seed_{idx + 1:02d}.jpg"
            if not p.exists():
                im = Image.new("RGB", (256, 256), (120 + idx * 20, 140, 160))
                ImageDraw.Draw(im).text((12, 12), f"unit_seed_{idx + 1}", fill=(255, 255, 255))
                im.save(p)
            entries.append((f"unit_seed_01/{p.name}", p))
        return entries

    def write_done_report(
        self,
        *,
        blogger_id: str,
        run_id: str,
        mode: RunMode,
        status: str,
        started_at: Any,
        elapsed_sec: float,
        outputs: list[str],
        contact_sheet_rel_path: str | None = None,
        metrics: dict[str, Any] | None = None,
        peak_vram_gb: float | None = None,
        error_message: str | None = None,
    ) -> DoneReport:
        report = DoneReport(
            module="m4a_identity",
            run_id=run_id,
            mode=mode,
            status=status,
            started_at=started_at,
            elapsed_sec=round(elapsed_sec, 3),
            peak_vram_gb=peak_vram_gb,
            outputs=outputs,
            contact_sheet_rel_path=contact_sheet_rel_path,
            metrics=metrics or {},
            error_message=error_message,
        )
        self.storage.write_model(f"04_assets_locked/bloggers/{blogger_id}/_DONE.json", report)
        return report

    def run_sculpt(
        self,
        blogger_id: str,
        genre: GenreType,
        mode: RunMode,
        count: int = 4,
        seed: int = 1001,
        extra_defects: list[str] | None = None,
        prompt_override: str = "",
    ) -> tuple[list[SculptCandidate], Path, Path]:
        candidates = sculpt_master_face_candidates(
            blogger_id=blogger_id,
            genre=genre,
            storage=self.storage,
            mode=mode,
            count=count,
            base_seed=seed,
            extra_defects=extra_defects,
            prompt_override=prompt_override,
            comfy_client=self.comfy_client,
            vram_probe=self.vram_probe,
        )
        betas = generate_petite_body_betas(genre=genre, seed=seed)
        betas_rel = f"04_assets_locked/bloggers/{blogger_id}/body_betas.npy"
        betas_path = save_body_betas(betas, self.storage.resolve(betas_rel))

        items = [
            ContactSheetItem(
                item_id=c.candidate_id,
                image_rel_path=c.image_rel_path,
                label=f"seed={c.seed}",
                passed=True,
            )
            for c in candidates
        ]
        cs_rel = f"04_assets_locked/bloggers/{blogger_id}/contact_sheet.jpg"
        cs_path = render_contact_sheet(items, self.storage.root, self.storage.resolve(cs_rel))
        return candidates, betas_path, cs_path

    def run_index_seeds(
        self,
        mode: RunMode,
        seed_dir: Path | None = None,
        cache_path: Path | None = None,
    ) -> tuple[SeedEmbeddingsCache, SeedIndexReport]:
        """Extract & cache `seed_embeddings.npz` from seed_frames (skipping 0-face images)."""
        if mode == RunMode.UNIT and seed_dir is None:
            existing = discover_seed_frames(self.storage)
            if not existing:
                self._bootstrap_unit_seeds()
        provider = self._get_provider(mode)
        cache, report = build_seed_embedding_index(
            storage=self.storage,
            provider=provider,
            seed_dir=seed_dir,
            cache_path=cache_path,
        )
        self.storage.write_model("01_m1_raw/seed_index_report.json", report)
        return cache, report

    def run_anti_collision(
        self,
        blogger_id: str,
        master_face_rel_path: str,
        mode: RunMode,
        seed_dir: Path | None = None,
        unit_overrides: dict[str, np.ndarray] | None = None,
    ) -> tuple[AntiCollisionEvaluation, Path]:
        provider = self._get_provider(mode, unit_overrides=unit_overrides)
        cand_path = self.storage.resolve(master_face_rel_path)
        cache_file = self.storage.resolve("01_m1_raw/seed_embeddings.npz")

        if seed_dir is None and cache_file.exists() and unit_overrides is None:
            cache = load_seed_embeddings_cache(cache_file)
            evaluation = check_anti_collision_against_cache(
                candidate_path=cand_path,
                cache=cache,
                provider=provider,
                threshold=self.config.anti_collision_max_cosine,
            )
        else:
            entries = discover_seed_frames(self.storage, seed_dir=seed_dir)
            if not entries and mode == RunMode.UNIT:
                entries = self._bootstrap_unit_seeds()
            if not entries:
                raise FileNotFoundError("No seed reference frames found for anti-collision check.")
            evaluation = check_anti_collision(
                candidate_path=cand_path,
                seed_entries=entries,
                provider=provider,
                threshold=self.config.anti_collision_max_cosine,
            )

        self.storage.write_model(
            f"04_assets_locked/bloggers/{blogger_id}/work/anti_collision_record.json",
            evaluation.record,
        )

        items = [
            ContactSheetItem(
                item_id=f"seed_{idx + 1:02d}",
                image_rel_path=master_face_rel_path,
                label=m.seed_id[:30],
                score=m.cosine_similarity,
                passed=m.cosine_similarity < self.config.anti_collision_max_cosine,
            )
            for idx, m in enumerate(evaluation.matches[:12])
        ]
        cs_rel = f"04_assets_locked/bloggers/{blogger_id}/contact_sheet.jpg"
        cs_path = render_contact_sheet(items, self.storage.root, self.storage.resolve(cs_rel))
        return evaluation, cs_path

    def run_batch_anti_collision(
        self,
        blogger_id: str,
        mode: RunMode,
        seed_dir: Path | None = None,
        unit_overrides: dict[str, np.ndarray] | None = None,
    ) -> tuple[AntiCollisionBatchReport, Path]:
        """Evaluate all sculpted candidates under `work/sculpt/` and render scored contact sheet."""
        sculpt_dir = self.storage.resolve(f"04_assets_locked/bloggers/{blogger_id}/work/sculpt")
        cand_paths = (
            sorted(
                p
                for p in sculpt_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if sculpt_dir.exists()
            else []
        )
        if not cand_paths:
            raise FileNotFoundError(f"No sculpted candidate images found in: {sculpt_dir}")

        provider = self._get_provider(mode, unit_overrides=unit_overrides)
        cache_file = self.storage.resolve("01_m1_raw/seed_embeddings.npz")
        cache: SeedEmbeddingsCache | None = None
        entries: list[tuple[str, Path]] = []

        if seed_dir is None and cache_file.exists() and unit_overrides is None:
            cache = load_seed_embeddings_cache(cache_file)
        else:
            entries = discover_seed_frames(self.storage, seed_dir=seed_dir)
            if not entries and mode == RunMode.UNIT:
                entries = self._bootstrap_unit_seeds()
            if not entries:
                raise FileNotFoundError("No seed reference frames found for anti-collision check.")

        results: list[CandidateAntiCollisionItem] = []
        passing_evals: list[tuple[CandidateAntiCollisionItem, AntiCollisionEvaluation]] = []
        items: list[ContactSheetItem] = []

        for cand_path in cand_paths:
            cand_id = cand_path.stem
            rel_path = str(cand_path.relative_to(self.storage.root)).replace("\\", "/")
            try:
                if cache is not None:
                    ev = check_anti_collision_against_cache(
                        candidate_path=cand_path,
                        cache=cache,
                        provider=provider,
                        threshold=self.config.anti_collision_max_cosine,
                    )
                else:
                    ev = check_anti_collision(
                        candidate_path=cand_path,
                        seed_entries=entries,
                        provider=provider,
                        threshold=self.config.anti_collision_max_cosine,
                    )
            except NoFaceDetectedError as exc:
                item = CandidateAntiCollisionItem(
                    candidate_id=cand_id,
                    image_rel_path=rel_path,
                    passed=False,
                    error=str(exc),
                )
                results.append(item)
                items.append(
                    ContactSheetItem(
                        item_id=cand_id,
                        image_rel_path=rel_path,
                        label="NO FACE",
                        score=None,
                        passed=False,
                    )
                )
                continue

            rec = ev.record
            item = CandidateAntiCollisionItem(
                candidate_id=cand_id,
                image_rel_path=rel_path,
                max_cosine_similarity=rec.max_cosine_similarity,
                closest_seed_id=rec.closest_seed_id,
                passed=rec.passed,
            )
            results.append(item)
            if rec.passed:
                passing_evals.append((item, ev))

            status_tag = "PASS" if rec.passed else "BLOCK"
            closest_short = rec.closest_seed_id.split("/", 1)[0][:18]
            items.append(
                ContactSheetItem(
                    item_id=cand_id,
                    image_rel_path=rel_path,
                    label=f"{status_tag} | {closest_short}",
                    score=rec.max_cosine_similarity,
                    passed=rec.passed,
                )
            )

        best_item: CandidateAntiCollisionItem | None = None
        if passing_evals:
            best_item, best_ev = min(
                passing_evals,
                key=lambda pair: pair[0].max_cosine_similarity or 1.0,
            )
            self.storage.write_model(
                f"04_assets_locked/bloggers/{blogger_id}/work/anti_collision_record.json",
                best_ev.record,
            )

        report = AntiCollisionBatchReport(
            blogger_id=blogger_id,
            threshold=self.config.anti_collision_max_cosine,
            total_candidates=len(cand_paths),
            passed_count=len(passing_evals),
            best_candidate_id=best_item.candidate_id if best_item else None,
            best_candidate_rel_path=best_item.image_rel_path if best_item else None,
            results=results,
        )
        self.storage.write_model(
            f"04_assets_locked/bloggers/{blogger_id}/work/anti_collision_batch.json",
            report,
        )

        cs_rel = f"04_assets_locked/bloggers/{blogger_id}/contact_sheet.jpg"
        cs_path = render_contact_sheet(items, self.storage.root, self.storage.resolve(cs_rel))
        return report, cs_path

    def run_fission(
        self,
        blogger_id: str,
        master_face_rel_path: str,
        trigger_word: str,
        mode: RunMode,
        count: int | None = None,
        unit_overrides: dict[str, np.ndarray] | None = None,
    ) -> tuple[FissionSummary, Path]:
        total = count or (12 if mode == RunMode.UNIT else 60)
        candidates = generate_fission_candidates(
            blogger_id=blogger_id,
            master_face_rel_path=master_face_rel_path,
            storage=self.storage,
            mode=mode,
            count=total,
            comfy_client=self.comfy_client,
            vram_probe=self.vram_probe,
        )
        provider = self._get_provider(mode, unit_overrides=unit_overrides)
        sim_min, sim_max = self.config.fission_sim_range
        summary = filter_and_caption_fission(
            master_face_path=self.storage.resolve(master_face_rel_path),
            candidates=candidates,
            provider=provider,
            storage=self.storage,
            blogger_id=blogger_id,
            trigger_word=trigger_word,
            sim_min=sim_min,
            sim_max=sim_max,
            target_max=self.config.fission_target_count,
        )

        items = [
            ContactSheetItem(
                item_id=s.sample_id,
                image_rel_path=s.image_rel_path,
                label="KEPT" if s.kept else s.reject_reason,
                score=s.similarity,
                passed=s.kept,
            )
            for s in summary.samples[:16]
        ]
        cs_rel = f"04_assets_locked/bloggers/{blogger_id}/contact_sheet.jpg"
        cs_path = render_contact_sheet(items, self.storage.root, self.storage.resolve(cs_rel))
        return summary, cs_path

    def run_train(
        self,
        blogger_id: str,
        layer: Literal["l1_style", "l2_identity", "l3_motion"],
        mode: RunMode,
        trigger_word: str = "",
        dataset_rel_dir: str | None = None,
        unit_overrides: dict[str, np.ndarray] | None = None,
    ) -> tuple[LoraTrainResult, OrthoEvalResult | None, Path]:
        resolved_trigger = trigger_word or (
            f"ldc_{blogger_id}" if layer == "l2_identity" else f"ldc_{layer}"
        )
        if dataset_rel_dir is None:
            if layer == "l2_identity":
                dataset_rel_dir = f"04_assets_locked/bloggers/{blogger_id}/work/fission_curated"
            elif layer == "l1_style":
                dataset_rel_dir = "02_m2_features/datasets/l1_style"
            else:
                dataset_rel_dir = "02_m2_features/datasets/l3_motion"

        req = LoraTrainRequest(
            layer=layer,
            blogger_id=blogger_id,
            dataset_rel_dir=dataset_rel_dir,
            trigger_word=resolved_trigger,
        )
        train_res = train_lora(
            request=req,
            storage=self.storage,
            mode=mode,
            vram_probe=self.vram_probe,
            command_runner=self.command_runner,
        )

        ortho_eval: OrthoEvalResult | None = None
        items: list[ContactSheetItem] = []
        if layer == "l2_identity":
            scene_paths = self._prepare_ortho_eval_scenes(blogger_id, mode)
            provider = self._get_provider(mode, unit_overrides=unit_overrides)
            ortho_eval = evaluate_ortho_consistency(
                scene_image_paths=scene_paths,
                provider=provider,
                threshold=self.config.ortho_eval_min_cosine,
            )
            for idx, sp in enumerate(scene_paths):
                rel = str(sp.relative_to(self.storage.root)).replace("\\", "/")
                items.append(
                    ContactSheetItem(
                        item_id=f"ortho_{idx + 1}",
                        image_rel_path=rel,
                        label="3-light eval",
                        score=ortho_eval.min_pairwise_cosine,
                        passed=ortho_eval.passed,
                    )
                )

        cs_rel = f"04_assets_locked/bloggers/{blogger_id}/contact_sheet.jpg"
        cs_path = render_contact_sheet(items, self.storage.root, self.storage.resolve(cs_rel))
        return train_res, ortho_eval, cs_path

    def _prepare_ortho_eval_scenes(self, blogger_id: str, mode: RunMode) -> list[Path]:
        eval_dir = self.storage.resolve(f"04_assets_locked/bloggers/{blogger_id}/work/ortho_eval")
        eval_dir.mkdir(parents=True, exist_ok=True)
        light_names = ["warm_indoor", "cool_window", "flat_ceiling"]
        paths: list[Path] = []
        for idx, name in enumerate(light_names):
            p = eval_dir / f"scene_{idx + 1}_{name}.png"
            if not p.exists():
                if mode != RunMode.UNIT:
                    raise FileNotFoundError(
                        f"Missing 3-lighting ortho eval scene image: {p}"
                    )
                im = Image.new("RGB", (256, 320), (180 + idx * 15, 175, 170))
                ImageDraw.Draw(im).text((10, 10), f"ortho_{name}", fill=(20, 20, 25))
                im.save(p)
            paths.append(p)
        return paths

    def lock_blogger_asset(
        self,
        *,
        blogger_id: str,
        display_alias: str,
        genre: GenreType,
        locked_room_id: str,
        master_face_rel_path: str,
        body_betas_rel_path: str,
        anti_collision: AntiCollisionRecord,
        l2_lora: LoraArtifact,
        ortho_eval: OrthoEvalResult | None,
        l1_lora: LoraArtifact | None = None,
        l3_lora: LoraArtifact | None = None,
    ) -> BloggerAssetBundle:
        """Enforce anti-collision & ortho gates, then persist locked BloggerAssetBundle."""
        if not anti_collision.passed or (
            anti_collision.max_cosine_similarity >= self.config.anti_collision_max_cosine
        ):
            raise IdentityGateError(
                f"Anti-collision gate failed: max_cosine={anti_collision.max_cosine_similarity:.4f} "
                f">= {self.config.anti_collision_max_cosine:.2f}. Locking forbidden."
            )
        if (
            ortho_eval is None
            or not ortho_eval.passed
            or ortho_eval.min_pairwise_cosine <= self.config.ortho_eval_min_cosine
        ):
            score_txt = "None" if ortho_eval is None else f"{ortho_eval.min_pairwise_cosine:.4f}"
            raise IdentityGateError(
                f"Ortho 3-lighting gate failed: min_pairwise={score_txt} "
                f"<= {self.config.ortho_eval_min_cosine:.2f}. Locking forbidden."
            )

        master_abs = self.storage.resolve(master_face_rel_path)
        betas_abs = self.storage.resolve(body_betas_rel_path)
        l2_abs = self.storage.resolve(l2_lora.asset.rel_path)
        for req_path in (master_abs, betas_abs, l2_abs):
            if not req_path.exists():
                raise FileNotFoundError(f"Required locked asset missing: {req_path}")
        load_body_betas(betas_abs)

        bundle = BloggerAssetBundle(
            blogger_id=blogger_id,
            display_alias=display_alias,
            genre=genre,
            locked_room_id=locked_room_id,
            master_face=AssetRef(
                rel_path=master_face_rel_path,
                sha256=_sha256_file(master_abs),
                version="v1",
            ),
            body_betas_path=AssetRef(
                rel_path=body_betas_rel_path,
                sha256=_sha256_file(betas_abs),
                version="v1",
            ),
            anti_collision=anti_collision,
            l2_identity_lora=l2_lora,
            l1_style_lora=l1_lora,
            l3_motion_lora=l3_lora,
            ortho_eval=ortho_eval,
        )
        self.storage.write_model(f"04_assets_locked/bloggers/{blogger_id}/asset.json", bundle)
        return bundle

    def _build_unit_overrides(
        self,
        master_face_rel_path: str,
        seed_entries: list[tuple[str, Path]],
    ) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(777)
        base_vec = l2_normalize(rng.standard_normal(512).astype(np.float32))
        overrides: dict[str, np.ndarray] = {
            str(self.storage.resolve(master_face_rel_path)): base_vec,
        }
        for idx, (_, sp) in enumerate(seed_entries):
            overrides[str(sp.resolve())] = make_vector_with_cosine(base_vec, 0.24, seed=10 + idx)

        # Fission samples: include drift (<0.65), golden (0.65..0.85), and clone (>0.85)
        fission_sims = [0.50, 0.68, 0.72, 0.75, 0.78, 0.82, 0.93, 0.74, 0.76, 0.71, 0.79, 0.80]
        for idx, sim in enumerate(fission_sims):
            fname = f"fis_{idx + 1:03d}.png"
            overrides[fname] = make_vector_with_cosine(base_vec, sim, seed=100 + idx)

        # 3-lighting ortho eval scenes: high pairwise similarity (>0.62)
        for idx in range(3):
            overrides[f"scene_{idx + 1}_{['warm_indoor', 'cool_window', 'flat_ceiling'][idx]}.png"] = (
                make_vector_with_cosine(base_vec, 0.88, seed=200 + idx)
            )
        return overrides

    def run_full(
        self,
        *,
        blogger_id: str,
        display_alias: str,
        genre: GenreType,
        locked_room_id: str,
        mode: RunMode,
        seed_dir: Path | None = None,
        run_id: str | None = None,
    ) -> tuple[BloggerAssetBundle, DoneReport]:
        t0 = time.monotonic()
        started_at = utc_now()
        rid = run_id or f"m4a_{blogger_id}_{mode.value}"

        candidates, betas_path, _ = self.run_sculpt(
            blogger_id=blogger_id,
            genre=genre,
            mode=mode,
            count=4,
        )
        master_rel = f"04_assets_locked/bloggers/{blogger_id}/Master_Face.png"
        master_abs = self.storage.resolve(master_rel)
        shutil.copy2(self.storage.resolve(candidates[0].image_rel_path), master_abs)

        seed_entries = discover_seed_frames(self.storage, seed_dir=seed_dir)
        if not seed_entries and mode == RunMode.UNIT:
            seed_entries = self._bootstrap_unit_seeds()

        unit_overrides = (
            self._build_unit_overrides(master_rel, seed_entries)
            if mode == RunMode.UNIT and self.embedding_provider is None
            else None
        )

        anti_eval, _ = self.run_anti_collision(
            blogger_id=blogger_id,
            master_face_rel_path=master_rel,
            mode=mode,
            seed_dir=seed_dir,
            unit_overrides=unit_overrides,
        )
        if not anti_eval.record.passed:
            raise IdentityGateError(
                f"Anti-collision failed: max_cosine={anti_eval.record.max_cosine_similarity:.4f}"
            )

        fission_summary, _ = self.run_fission(
            blogger_id=blogger_id,
            master_face_rel_path=master_rel,
            trigger_word=f"ldc_{blogger_id}",
            mode=mode,
            count=12 if mode == RunMode.UNIT else 60,
            unit_overrides=unit_overrides,
        )

        l2_res, ortho_eval, _ = self.run_train(
            blogger_id=blogger_id,
            layer="l2_identity",
            mode=mode,
            trigger_word=f"ldc_{blogger_id}",
            dataset_rel_dir=fission_summary.dataset_rel_dir,
            unit_overrides=unit_overrides,
        )

        l1_artifact: LoraArtifact | None = None
        l3_artifact: LoraArtifact | None = None
        if mode == RunMode.UNIT:
            l1_res, _, _ = self.run_train(blogger_id=blogger_id, layer="l1_style", mode=mode)
            l3_res, _, _ = self.run_train(blogger_id=blogger_id, layer="l3_motion", mode=mode)
            l1_artifact = l1_res.artifact
            l3_artifact = l3_res.artifact

        betas_rel = str(betas_path.relative_to(self.storage.root)).replace("\\", "/")
        bundle = self.lock_blogger_asset(
            blogger_id=blogger_id,
            display_alias=display_alias,
            genre=genre,
            locked_room_id=locked_room_id,
            master_face_rel_path=master_rel,
            body_betas_rel_path=betas_rel,
            anti_collision=anti_eval.record,
            l2_lora=l2_res.artifact,
            ortho_eval=ortho_eval,
            l1_lora=l1_artifact,
            l3_lora=l3_artifact,
        )

        cs_items = [
            ContactSheetItem(
                item_id="master_face",
                image_rel_path=master_rel,
                label=f"anti_coll<{self.config.anti_collision_max_cosine}",
                score=anti_eval.record.max_cosine_similarity,
                passed=anti_eval.record.passed,
            ),
            ContactSheetItem(
                item_id="ortho_eval",
                image_rel_path=master_rel,
                label=f"ortho>{self.config.ortho_eval_min_cosine}",
                score=ortho_eval.min_pairwise_cosine if ortho_eval else None,
                passed=ortho_eval.passed if ortho_eval else False,
            ),
        ]
        cs_rel = f"04_assets_locked/bloggers/{blogger_id}/contact_sheet.jpg"
        render_contact_sheet(cs_items, self.storage.root, self.storage.resolve(cs_rel))

        report = self.write_done_report(
            blogger_id=blogger_id,
            run_id=rid,
            mode=mode,
            status="success",
            started_at=started_at,
            elapsed_sec=time.monotonic() - t0,
            peak_vram_gb=l2_res.detected_vram_gb or None,
            outputs=[
                f"04_assets_locked/bloggers/{blogger_id}/asset.json",
                master_rel,
                betas_rel,
                l2_res.artifact.asset.rel_path,
            ],
            contact_sheet_rel_path=cs_rel,
            metrics={
                "anti_collision_max_cosine": anti_eval.record.max_cosine_similarity,
                "fission_kept_count": fission_summary.kept_count,
                "ortho_min_pairwise": ortho_eval.min_pairwise_cosine if ortho_eval else None,
            },
        )
        return bundle, report

    def run_verify_locked(
        self,
        *,
        blogger_id: str,
        mode: RunMode,
        display_alias: str = "晚风小妹儿",
        genre: GenreType = GenreType.JINGSHEN_XIAOMEI,
        locked_room_id: str = "room_smoke_001",
        run_id: str | None = None,
    ) -> tuple[BloggerAssetBundle, Path, DoneReport]:
        """Verify locked BloggerAssetBundle on disk, bootstrapping in unit mode if absent."""
        t0 = time.monotonic()
        started_at = utc_now()
        asset_rel = f"04_assets_locked/bloggers/{blogger_id}/asset.json"
        asset_abs = self.storage.resolve(asset_rel)

        if not asset_abs.exists():
            if mode == RunMode.UNIT:
                self.run_full(
                    blogger_id=blogger_id,
                    display_alias=display_alias,
                    genre=genre,
                    locked_room_id=locked_room_id,
                    mode=RunMode.UNIT,
                    run_id=run_id,
                )
            else:
                raise FileNotFoundError(f"Locked blogger asset not found: {asset_abs}")

        bundle = self.storage.read_model(asset_rel, BloggerAssetBundle)
        for ref in (bundle.master_face, bundle.body_betas_path, bundle.l2_identity_lora.asset):
            p = self.storage.resolve(ref.rel_path)
            if not p.exists():
                raise FileNotFoundError(f"Locked asset file missing: {p}")
        load_body_betas(self.storage.resolve(bundle.body_betas_path.rel_path))

        if (
            not bundle.anti_collision.passed
            or bundle.anti_collision.max_cosine_similarity >= self.config.anti_collision_max_cosine
        ):
            raise IdentityGateError("Locked asset failed anti-collision threshold check.")

        if (
            bundle.ortho_eval is None
            or not bundle.ortho_eval.passed
            or bundle.ortho_eval.min_pairwise_cosine <= self.config.ortho_eval_min_cosine
        ):
            raise IdentityGateError("Locked asset failed ortho-eval threshold check.")

        cs_rel = f"04_assets_locked/bloggers/{blogger_id}/contact_sheet.jpg"
        cs_path = render_contact_sheet(
            [
                ContactSheetItem(
                    item_id=bundle.blogger_id,
                    image_rel_path=bundle.master_face.rel_path,
                    label=f"LOCKED | {bundle.genre.value}",
                    score=bundle.anti_collision.max_cosine_similarity,
                    passed=True,
                )
            ],
            self.storage.root,
            self.storage.resolve(cs_rel),
        )
        report = self.write_done_report(
            blogger_id=blogger_id,
            run_id=run_id or f"m4a_verify_{blogger_id}_{mode.value}",
            mode=mode,
            status="success",
            started_at=started_at,
            elapsed_sec=time.monotonic() - t0,
            outputs=[asset_rel, bundle.master_face.rel_path, bundle.body_betas_path.rel_path],
            contact_sheet_rel_path=cs_rel,
            metrics={
                "anti_collision_max_cosine": bundle.anti_collision.max_cosine_similarity,
                "ortho_min_pairwise": bundle.ortho_eval.min_pairwise_cosine,
            },
        )
        return bundle, cs_path, report
