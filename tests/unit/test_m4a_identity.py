"""Unit tests for M4-A: anti-collision, ortho fission, LoRA trainer, VRAM gate, CLI & service."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from ldc.main import app
from ldc.modules.m4a_identity.anti_collision import (
    IdentityGateError,
    MockEmbeddingProvider,
    NoFaceDetectedError,
    build_seed_embedding_index,
    check_anti_collision,
    check_anti_collision_against_cache,
    evaluate_ortho_consistency,
    l2_normalize,
    load_seed_embeddings_cache,
    make_vector_with_cosine,
    read_image_bgr,
    resolve_insightface_root,
)
from ldc.modules.m4a_identity.benchmark import (
    SUPPORTED_BENCHMARK_MODELS,
    BenchmarkReport,
    build_benchmark_workflow_payload,
    load_benchmark_prompts,
    run_benchmark,
)
from ldc.modules.m4a_identity.face_sculpt import (
    build_sculpt_workflow_payload,
    generate_petite_body_betas,
    inject_workflow_params,
    load_body_betas,
    save_body_betas,
    sculpt_master_face_candidates,
    validate_workflow_topology,
)
from ldc.modules.m4a_identity.lora_trainer import (
    InsufficientVRAMError,
    LoraTrainRequest,
    build_training_config,
    train_lora,
)
from ldc.modules.m4a_identity.ortho_fission import (
    FissionCandidate,
    FissionSpec,
    build_fission_workflow_payload,
    filter_and_caption_fission,
    generate_fission_candidates,
)
from ldc.modules.m4a_identity.pipeline import M4AConfig, M4APipeline
from ldc.modules.m4a_identity.service import create_m4a_sculpt_app
from ldc.shared.comfy_client import ComfyClient, ComfyExecutionError
from ldc.shared.schemas.common import DoneReport, GenreType, RunMode
from ldc.shared.schemas.m4a import BloggerAssetBundle
from ldc.shared.storage import StorageManager

runner = CliRunner()


def _touch_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (180, 170, 160)).save(path)
    return path


def test_anti_collision_hard_redline(tmp_path: Path) -> None:
    base = l2_normalize(np.ones(512, dtype=np.float32))
    cand_path = _touch_png(tmp_path / "cand.png")
    seed_path = _touch_png(tmp_path / "seed_01.jpg")

    # 0.42 >= 0.35 -> MUST be blocked
    provider_block = MockEmbeddingProvider(
        overrides={
            "cand.png": base,
            "seed_01.jpg": make_vector_with_cosine(base, 0.42, seed=1),
        }
    )
    ev_block = check_anti_collision(cand_path, [("seed_01", seed_path)], provider_block, 0.35)
    assert ev_block.record.passed is False
    assert ev_block.record.max_cosine_similarity == pytest.approx(0.42, abs=1e-4)

    # 0.35 == 0.35 -> boundary MUST be blocked (strict < 0.35)
    provider_edge = MockEmbeddingProvider(
        overrides={
            "cand.png": base,
            "seed_01.jpg": make_vector_with_cosine(base, 0.35, seed=2),
        }
    )
    ev_edge = check_anti_collision(cand_path, [("seed_01", seed_path)], provider_edge, 0.35)
    assert ev_edge.record.passed is False

    # 0.26 < 0.35 -> MUST pass
    provider_pass = MockEmbeddingProvider(
        overrides={
            "cand.png": base,
            "seed_01.jpg": make_vector_with_cosine(base, 0.26, seed=3),
        }
    )
    ev_pass = check_anti_collision(cand_path, [("seed_01", seed_path)], provider_pass, 0.35)
    assert ev_pass.record.passed is True
    assert ev_pass.record.max_cosine_similarity == pytest.approx(0.26, abs=1e-4)


def test_ortho_consistency_three_lighting_redline(tmp_path: Path) -> None:
    base = l2_normalize(np.arange(1, 513, dtype=np.float32))
    s1 = _touch_png(tmp_path / "s1.png")
    s2 = _touch_png(tmp_path / "s2.png")
    s3 = _touch_png(tmp_path / "s3.png")

    # Low pairwise similarity (0.58 <= 0.62) -> fail
    prov_fail = MockEmbeddingProvider(
        overrides={
            "s1.png": base,
            "s2.png": make_vector_with_cosine(base, 0.58, seed=11),
            "s3.png": make_vector_with_cosine(base, 0.75, seed=12),
        }
    )
    res_fail = evaluate_ortho_consistency([s1, s2, s3], prov_fail, threshold=0.62)
    assert res_fail.passed is False
    assert res_fail.min_pairwise_cosine <= 0.62

    # High pairwise similarity (> 0.62) -> pass
    prov_pass = MockEmbeddingProvider(
        overrides={
            "s1.png": base,
            "s2.png": make_vector_with_cosine(base, 0.88, seed=21),
            "s3.png": make_vector_with_cosine(base, 0.89, seed=22),
        }
    )
    res_pass = evaluate_ortho_consistency([s1, s2, s3], prov_pass, threshold=0.62)
    assert res_pass.passed is True
    assert res_pass.min_pairwise_cosine > 0.62


def test_ortho_fission_golden_range_and_stripped_captions(tmp_path: Path) -> None:
    sm = StorageManager(tmp_path)
    sm.ensure_bus_layout()
    master_path = _touch_png(sm.resolve("04_assets_locked/bloggers/b01/Master_Face.png"))

    base = l2_normalize(np.ones(512, dtype=np.float32))
    sims = {"fis_001.png": 0.50, "fis_002.png": 0.72, "fis_003.png": 0.93}
    overrides = {str(master_path.resolve()): base}
    candidates: list[FissionCandidate] = []

    for idx, (fname, sim) in enumerate(sims.items(), start=1):
        rel = f"04_assets_locked/bloggers/b01/work/fission_raw/{fname}"
        _touch_png(sm.resolve(rel))
        overrides[fname] = make_vector_with_cosine(base, sim, seed=30 + idx)
        candidates.append(
            FissionCandidate(
                spec=FissionSpec(
                    sample_id=f"fis_{idx:03d}",
                    angle="slight 15-degree left turn, big eyes",
                    expression="soft closed-lip smile",
                    outfit="grey cotton hoodie, 8K, studio lighting",
                    lighting="flat even diffused indoor lighting",
                    seed=2000 + idx,
                ),
                image_rel_path=rel,
            )
        )

    provider = MockEmbeddingProvider(overrides=overrides)
    summary = filter_and_caption_fission(
        master_face_path=master_path,
        candidates=candidates,
        provider=provider,
        storage=sm,
        blogger_id="b01",
        trigger_word="ldc_b01",
        sim_min=0.65,
        sim_max=0.85,
        target_max=40,
    )

    assert summary.total_candidates == 3
    assert summary.kept_count == 1
    assert summary.dropped_drift_count == 1
    assert summary.dropped_clone_count == 1

    kept = [s for s in summary.samples if s.kept]
    assert len(kept) == 1
    assert kept[0].sample_id == "fis_002"
    assert kept[0].caption_rel_path is not None

    cap_text = sm.resolve(kept[0].caption_rel_path).read_text(encoding="utf-8")
    assert cap_text.startswith("ldc_b01")
    assert "grey cotton hoodie" in cap_text
    assert "big eyes" not in cap_text.lower()
    assert "studio lighting" not in cap_text.lower()
    assert "8k" not in cap_text.lower()


def test_lora_config_generation_and_vram_hard_redline(tmp_path: Path) -> None:
    sm = StorageManager(tmp_path)
    sm.ensure_bus_layout()

    for layer, ds_dir in (
        ("l1_style", "02_m2_features/datasets/l1_style"),
        ("l2_identity", "04_assets_locked/bloggers/b01/work/fission_curated"),
        ("l3_motion", "02_m2_features/datasets/l3_motion"),
    ):
        req = LoraTrainRequest(
            layer=layer,  # type: ignore[arg-type]
            blogger_id="b01",
            dataset_rel_dir=ds_dir,
            trigger_word=f"ldc_{layer}",
        )
        cfg = build_training_config(req, sm)
        if layer == "l3_motion":
            assert cfg["trainer_backend"] == "musubi-tuner"
            assert cfg["dataset"]["resolution"] == [720, 1280]
        else:
            assert cfg["job"] == "extension"
            assert cfg["config"]["process"][0]["type"] == "sd_trainer"

        # Unit mode succeeds without GPU
        res = train_lora(req, sm, mode=RunMode.UNIT)
        assert res.artifact.layer == layer
        assert sm.resolve(res.artifact.asset.rel_path).exists()
        assert yaml.safe_load(sm.resolve(res.config_rel_path).read_text(encoding="utf-8"))

    # Non-unit mode MUST reject < 20GB VRAM (e.g. 15GB T4)
    req_l2 = LoraTrainRequest(
        layer="l2_identity",
        blogger_id="b01",
        dataset_rel_dir="04_assets_locked/bloggers/b01/work/fission_curated",
        trigger_word="ldc_b01",
    )
    with pytest.raises(InsufficientVRAMError, match="请切换 Colab L4/A100"):
        train_lora(req_l2, sm, mode=RunMode.PROD, vram_probe=lambda: 15.0)
    with pytest.raises(InsufficientVRAMError, match="请切换 Colab L4/A100"):
        train_lora(req_l2, sm, mode=RunMode.SMOKE, vram_probe=lambda: None)


def test_body_betas_and_workflow_templates(tmp_path: Path) -> None:
    betas = generate_petite_body_betas(GenreType.JINGSHEN_XIAOMEI, seed=42)
    assert betas.shape == (10,)
    assert betas[0] < -0.8
    out = save_body_betas(betas, tmp_path / "body_betas.npy")
    loaded = load_body_betas(out)
    assert np.allclose(betas, loaded)

    for wf_name in ("wf_face_sculpt.json", "wf_ortho_fission.json"):
        wf_path = Path("workflows") / wf_name
        assert wf_path.exists()
        tpl = json.loads(wf_path.read_text(encoding="utf-8"))
        injected = inject_workflow_params(
            tpl,
            {"POSITIVE_PROMPT": "test prompt", "SEED": 1234, "STEPS": 20, "WIDTH": 768, "HEIGHT": 1024},
            strict=False,
        )
        assert injected != tpl


def test_cli_verify_locked_and_full_unit_outputs(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        [
            "run",
            "m4a",
            "--step",
            "verify-locked",
            "--mode",
            "unit",
            "--blogger-id",
            "blogger_unit_01",
            "--data-root",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output

    bdir = tmp_path / "04_assets_locked" / "bloggers" / "blogger_unit_01"
    cs_path = bdir / "contact_sheet.jpg"
    done_path = bdir / "_DONE.json"
    asset_path = bdir / "asset.json"

    assert cs_path.exists()
    with Image.open(cs_path) as im:
        assert im.format == "JPEG"

    done = DoneReport.model_validate_json(done_path.read_text(encoding="utf-8"))
    assert done.status == "success"
    assert done.module == "m4a_identity"

    bundle = BloggerAssetBundle.model_validate_json(asset_path.read_text(encoding="utf-8"))
    assert bundle.anti_collision.passed is True
    assert bundle.anti_collision.max_cosine_similarity < 0.35
    assert bundle.ortho_eval is not None and bundle.ortho_eval.passed is True

    # Lock gate must reject failed anti-collision
    sm = StorageManager(tmp_path)
    pipeline = M4APipeline(storage=sm, config=M4AConfig())
    bad_anti = bundle.anti_collision.model_copy(update={"passed": False, "max_cosine_similarity": 0.45})
    with pytest.raises(IdentityGateError):
        pipeline.lock_blogger_asset(
            blogger_id="blogger_unit_01",
            display_alias=bundle.display_alias,
            genre=bundle.genre,
            locked_room_id=bundle.locked_room_id,
            master_face_rel_path=bundle.master_face.rel_path,
            body_betas_rel_path=bundle.body_betas_path.rel_path,
            anti_collision=bad_anti,
            l2_lora=bundle.l2_identity_lora,
            ortho_eval=bundle.ortho_eval,
        )


def test_m4a_sculpt_fastapi_service(tmp_path: Path) -> None:
    sm = StorageManager(tmp_path)
    fastapi_app = create_m4a_sculpt_app(storage=sm, mode=RunMode.UNIT)
    client = TestClient(fastapi_app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    resp = client.post(
        "/sculpt",
        json={"blogger_id": "srv_01", "genre": "jingzhi_girl", "count": 2, "seed": 500},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["candidates"]) == 2
    assert sm.resolve(data["contact_sheet_rel_path"]).exists()


def test_comfy_payload_types_and_topology_validation() -> None:
    sculpt_tpl = json.loads(Path("workflows/wf_face_sculpt.json").read_text(encoding="utf-8"))
    sculpt_payload = build_sculpt_workflow_payload(
        sculpt_tpl,
        positive_prompt="casual selfie",
        seed=1001,
        filename_prefix="b01_01",
    )
    assert isinstance(sculpt_payload["5"]["inputs"]["guidance"], float)
    assert isinstance(sculpt_payload["7"]["inputs"]["width"], int)
    assert isinstance(sculpt_payload["7"]["inputs"]["height"], int)
    assert isinstance(sculpt_payload["8"]["inputs"]["seed"], int)
    assert isinstance(sculpt_payload["8"]["inputs"]["steps"], int)
    assert sculpt_payload["8"]["inputs"]["cfg"] == 1.0

    fission_tpl = json.loads(Path("workflows/wf_ortho_fission.json").read_text(encoding="utf-8"))
    fission_payload = build_fission_workflow_payload(
        fission_tpl,
        master_face_image="/tmp/Master_Face.png",
        positive_prompt="front view, grey hoodie",
        seed=2001,
        filename_prefix="b01_fis_001",
    )
    assert isinstance(fission_payload["8"]["inputs"]["weight"], float)
    assert isinstance(fission_payload["10"]["inputs"]["guidance"], float)
    assert isinstance(fission_payload["12"]["inputs"]["width"], int)
    assert isinstance(fission_payload["13"]["inputs"]["seed"], int)
    assert fission_payload["13"]["inputs"]["cfg"] == 1.0

    # Orphan LoadImage must be caught
    broken = json.loads(Path("workflows/wf_ortho_fission.json").read_text(encoding="utf-8"))
    broken["8"]["inputs"]["image"] = ["999", 0]
    with pytest.raises(ValueError, match="missing node|Orphan LoadImage"):
        validate_workflow_topology(broken, require_flux_guidance=True, require_pulid=True)


def test_unicode_emoji_path_and_zero_face_index_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_root = tmp_path / "seed_frames"
    dir_b05 = seed_root / "B05_绵绵柔 🧸"
    dir_b10 = seed_root / "B10_哈尼不会哈 🥝"
    img_ok = _touch_png(dir_b05 / "rank01_sharp.jpg")
    _touch_png(dir_b10 / "no_face.jpg")

    bgr = read_image_bgr(img_ok)
    assert bgr.ndim == 3 and bgr.shape[2] == 3

    class _ZeroFaceMock(MockEmbeddingProvider):
        def extract(self, image_path: Path) -> np.ndarray:
            if image_path.name == "no_face.jpg":
                raise NoFaceDetectedError("No face")
            return super().extract(image_path)

    sm = StorageManager(tmp_path / "bus")
    sm.ensure_bus_layout()
    cache, report = build_seed_embedding_index(
        storage=sm,
        provider=_ZeroFaceMock(),
        seed_dir=seed_root,
    )
    assert report.total_images == 2
    assert report.valid_faces == 1
    assert report.skipped_count == 1
    assert cache.embeddings.shape[0] == 1

    reloaded = load_seed_embeddings_cache(Path(report.cache_path))
    assert reloaded.seed_ids == cache.seed_ids

    ev = check_anti_collision_against_cache(
        candidate_path=img_ok,
        cache=reloaded,
        provider=_ZeroFaceMock(),
        threshold=0.35,
    )
    assert ev.record.passed is False

    monkeypatch.setenv("LDC_DATA_ROOT", str(tmp_path / "bus"))
    assert resolve_insightface_root() == (tmp_path / "bus" / "00_models_cache" / "insightface").resolve()
    monkeypatch.delenv("LDC_DATA_ROOT", raising=False)
    assert resolve_insightface_root() == Path.home() / ".insightface"


def test_l3_vram_gate_38gb_and_models_cache_yaml(tmp_path: Path) -> None:
    sm = StorageManager(tmp_path)
    sm.ensure_bus_layout()
    req_l3 = LoraTrainRequest(
        layer="l3_motion",
        blogger_id="b01",
        dataset_rel_dir="02_m2_features/datasets/l3_motion",
        trigger_word="ldc_selfie_cam",
    )
    cfg = build_training_config(req_l3, sm)
    assert "00_models_cache" in cfg["model"]["base_model"]

    with pytest.raises(InsufficientVRAMError, match="请切换 Colab A100"):
        train_lora(req_l3, sm, mode=RunMode.PROD, vram_probe=lambda: 24.0)


def test_cli_index_seeds_unit(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        [
            "run",
            "m4a",
            "--step",
            "index-seeds",
            "--mode",
            "unit",
            "--data-root",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "01_m1_raw" / "seed_embeddings.npz").exists()
    assert (tmp_path / "01_m1_raw" / "seed_index_report.json").exists()


def test_cli_run_m4a_without_web_dependencies() -> None:
    import subprocess
    import sys

    code = (
        "import sys; "
        "sys.modules['fastapi'] = None; "
        "sys.modules['uvicorn'] = None; "
        "from typer.testing import CliRunner; "
        "from ldc.main import app; "
        "res = CliRunner().invoke(app, ['run', 'm4a', '--help']); "
        "assert res.exit_code == 0, res.output"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_comfy_client_error_extraction_and_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    client = ComfyClient(host="127.0.0.1", port=8188)

    class _Resp:
        def __init__(self, status_code: int, json_data=None, content: bytes = b"", text: str = ""):
            self.status_code = status_code
            self._json = json_data
            self.content = content
            self.text = text

        def json(self):
            return self._json

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=self)

    # 1. HTTP 400 node_errors extraction
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: _Resp(
            400,
            {"error": {"message": "Prompt outputs failed validation"}, "node_errors": {"1": "bad"}},
        ),
    )
    with pytest.raises(ComfyExecutionError, match="node_errors"):
        client.queue_prompt({"1": {}})

    # 2. History status_str == "error" extraction
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *a, **kw: _Resp(
            200,
            {
                "pid_1": {
                    "status": {
                        "status_str": "error",
                        "messages": [
                            [
                                "execution_error",
                                {
                                    "node_id": "8",
                                    "node_type": "KSampler",
                                    "exception_type": "RuntimeError",
                                    "exception_message": "CUDA OOM",
                                },
                            ]
                        ],
                    }
                }
            },
        ),
    )
    with pytest.raises(ComfyExecutionError, match="CUDA OOM"):
        client.wait_for_history("pid_1", poll_interval=0.01)

    # 3. Upload & download round-trip
    src = _touch_png(tmp_path / "master.png")
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: _Resp(200, {"name": "master.png", "subfolder": ""}),
    )
    assert client.upload_image(src) == "master.png"

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _Resp(200, content=b"REAL_COMFY_PNG_BYTES"))
    out = client.download_image("out.png", tmp_path / "downloaded.png")
    assert out.read_bytes() == b"REAL_COMFY_PNG_BYTES"


def test_smoke_mode_never_falls_back_to_pil_placeholder(tmp_path: Path) -> None:
    sm = StorageManager(tmp_path)
    sm.ensure_bus_layout()
    master_rel = "04_assets_locked/bloggers/b01/Master_Face.png"
    _touch_png(sm.resolve(master_rel))

    class _FailingComfy:
        base_url = "http://127.0.0.1:8188"

        def health_check(self) -> bool:
            return True

        def upload_image(self, local_path: Path, overwrite: bool = True) -> str:
            return local_path.name

        def run_and_download_first_image(self, workflow_api_json, dest_path: Path) -> Path:
            raise ComfyExecutionError("node=1(UNETLoader) Value not in list")

    with pytest.raises(ComfyExecutionError, match="UNETLoader"):
        sculpt_master_face_candidates(
            blogger_id="b01",
            genre=GenreType.JINGSHEN_XIAOMEI,
            storage=sm,
            mode=RunMode.SMOKE,
            count=1,
            comfy_client=_FailingComfy(),  # type: ignore[arg-type]
            vram_probe=lambda: 24.0,
        )
    assert not sm.resolve("04_assets_locked/bloggers/b01/work/sculpt/sculpt_01.png").exists()

    with pytest.raises(ComfyExecutionError, match="UNETLoader"):
        generate_fission_candidates(
            blogger_id="b01",
            master_face_rel_path=master_rel,
            storage=sm,
            mode=RunMode.SMOKE,
            count=1,
            comfy_client=_FailingComfy(),  # type: ignore[arg-type]
            vram_probe=lambda: 24.0,
        )
    assert not sm.resolve("04_assets_locked/bloggers/b01/work/fission_raw/fis_001.png").exists()

    class _SuccessComfy:
        base_url = "http://127.0.0.1:8188"

        def __init__(self) -> None:
            self.uploaded: list[str] = []

        def health_check(self) -> bool:
            return True

        def upload_image(self, local_path: Path, overwrite: bool = True) -> str:
            self.uploaded.append(local_path.name)
            return f"uploaded_{local_path.name}"

        def run_and_download_first_image(self, workflow_api_json, dest_path: Path) -> Path:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"REAL_PNG_FROM_COMFY")
            return dest_path

    ok_client = _SuccessComfy()
    cands = sculpt_master_face_candidates(
        blogger_id="b01",
        genre=GenreType.JINGSHEN_XIAOMEI,
        storage=sm,
        mode=RunMode.SMOKE,
        count=1,
        comfy_client=ok_client,  # type: ignore[arg-type]
        vram_probe=lambda: 24.0,
    )
    assert sm.resolve(cands[0].image_rel_path).read_bytes() == b"REAL_PNG_FROM_COMFY"

    fis = generate_fission_candidates(
        blogger_id="b01",
        master_face_rel_path=master_rel,
        storage=sm,
        mode=RunMode.SMOKE,
        count=1,
        comfy_client=ok_client,  # type: ignore[arg-type]
        vram_probe=lambda: 24.0,
    )
    assert ok_client.uploaded == ["Master_Face.png"]
    assert sm.resolve(fis[0].image_rel_path).read_bytes() == b"REAL_PNG_FROM_COMFY"


def test_workflow_049_node_signature_validation() -> None:
    sculpt_tpl = json.loads(Path("workflows/wf_face_sculpt.json").read_text(encoding="utf-8"))
    bad_unet = build_sculpt_workflow_payload(
        sculpt_tpl,
        positive_prompt="test",
        seed=1,
        filename_prefix="p",
    )
    bad_unet["1"]["inputs"]["weight_dtype"] = "invalid_dtype"
    with pytest.raises(ValueError, match="weight_dtype"):
        validate_workflow_topology(bad_unet, require_flux_guidance=True)

    fission_tpl = json.loads(Path("workflows/wf_ortho_fission.json").read_text(encoding="utf-8"))
    bad_prov = build_fission_workflow_payload(
        fission_tpl,
        master_face_image="m.png",
        positive_prompt="test",
        seed=1,
        filename_prefix="p",
    )
    bad_prov["6"]["inputs"]["provider"] = "TPU"
    with pytest.raises(ValueError, match="provider"):
        validate_workflow_topology(bad_prov, require_flux_guidance=True, require_pulid=True)


def test_batch_anti_collision_over_sculpt_candidates(tmp_path: Path) -> None:
    sm = StorageManager(tmp_path)
    sm.ensure_bus_layout()
    seed_img = _touch_png(sm.resolve("01_m1_raw/seed_frames/B01/seed_01.jpg"))
    c1 = _touch_png(sm.resolve("04_assets_locked/bloggers/b01/work/sculpt/sculpt_01.png"))
    c2 = _touch_png(sm.resolve("04_assets_locked/bloggers/b01/work/sculpt/sculpt_02.png"))
    c3 = _touch_png(sm.resolve("04_assets_locked/bloggers/b01/work/sculpt/sculpt_03.png"))

    base = l2_normalize(np.ones(512, dtype=np.float32))
    provider = MockEmbeddingProvider(
        overrides={
            str(seed_img.resolve()): base,
            str(c1.resolve()): make_vector_with_cosine(base, 0.24, seed=1),
            str(c2.resolve()): make_vector_with_cosine(base, 0.48, seed=2),
            str(c3.resolve()): make_vector_with_cosine(base, 0.19, seed=3),
        }
    )
    pipeline = M4APipeline(storage=sm, config=M4AConfig(), embedding_provider=provider)
    report, cs_path = pipeline.run_batch_anti_collision(blogger_id="b01", mode=RunMode.UNIT)
    assert report.total_candidates == 3
    assert report.passed_count == 2
    assert report.best_candidate_id == "sculpt_03"
    assert cs_path.exists()
    assert sm.resolve("04_assets_locked/bloggers/b01/work/anti_collision_batch.json").exists()

    # Also verify CLI `--step anti-collision` auto-runs batch mode when work/sculpt exists
    res = runner.invoke(
        app,
        [
            "run",
            "m4a",
            "--step",
            "anti-collision",
            "--mode",
            "unit",
            "--blogger-id",
            "b01",
            "--data-root",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output


def test_benchmark_workflows_schema_and_object_info_validation() -> None:
    prompt_cfg = load_benchmark_prompts(Path("configs/benchmark_prompts.yaml"))
    fake_object_info = {
        "UNETLoader": {
            "input": {
                "required": {
                    "unet_name": [[
                        "z_image_turbo_bf16.safetensors",
                        "qwen_image_2512_fp8_e4m3fn.safetensors",
                        "flux1-krea-dev_fp8_scaled.safetensors",
                    ]],
                    "weight_dtype": [["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"]],
                }
            }
        },
        "CLIPLoader": {
            "input": {
                "required": {
                    "clip_name": [["qwen_3_4b.safetensors", "qwen_2.5_vl_7b_fp8_scaled.safetensors"]],
                    "type": [["lumina2", "qwen_image", "flux"]],
                }
            }
        },
        "DualCLIPLoader": {
            "input": {
                "required": {
                    "clip_name1": [["t5xxl_fp8_e4m3fn.safetensors"]],
                    "clip_name2": [["clip_l.safetensors"]],
                    "type": [["sdxl", "sd3", "flux"]],
                }
            }
        },
        "VAELoader": {
            "input": {"required": {"vae_name": [["ae.safetensors", "qwen_image_vae.safetensors"]]}}
        },
        "ModelSamplingAuraFlow": {"input": {"required": {"model": ["MODEL"], "shift": ["FLOAT"]}}},
        "CLIPTextEncode": {"input": {"required": {"text": ["STRING"], "clip": ["CLIP"]}}},
        "ConditioningZeroOut": {"input": {"required": {"conditioning": ["CONDITIONING"]}}},
        "FluxGuidance": {"input": {"required": {"conditioning": ["CONDITIONING"], "guidance": ["FLOAT"]}}},
        "EmptySD3LatentImage": {
            "input": {"required": {"width": ["INT"], "height": ["INT"], "batch_size": ["INT"]}}
        },
        "KSampler": {
            "input": {
                "required": {
                    "seed": ["INT"],
                    "steps": ["INT"],
                    "cfg": ["FLOAT"],
                    "sampler_name": [["euler"]],
                    "scheduler": [["simple", "beta"]],
                    "denoise": ["FLOAT"],
                    "model": ["MODEL"],
                    "positive": ["CONDITIONING"],
                    "negative": ["CONDITIONING"],
                    "latent_image": ["LATENT"],
                }
            }
        },
        "VAEDecode": {"input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}}},
        "SaveImage": {"input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}}},
    }

    assert prompt_cfg.positive_prompt.isascii()

    for mid in SUPPORTED_BENCHMARK_MODELS:
        payload, _ = build_benchmark_workflow_payload(mid, prompt_cfg, seed=1001, filename_prefix=mid)
        ComfyClient.validate_workflow_against_object_info(payload, fake_object_info)
        assert payload["7"]["inputs"]["width"] == 768
        assert payload["7"]["inputs"]["height"] == 1024
        if mid in ("flux_krea", "z_image_turbo"):
            assert payload["1"]["inputs"]["weight_dtype"] == "default"
        if mid == "qwen_image":
            assert 2.5 <= payload["8"]["inputs"]["cfg"] <= 4.0
            assert payload["6"]["class_type"] == "CLIPTextEncode"
            assert payload["6"]["inputs"]["text"] == ""

    bad_payload, _ = build_benchmark_workflow_payload("z_image_turbo", prompt_cfg, seed=1, filename_prefix="x")
    bad_payload["2"]["inputs"]["type"] = "invalid_clip_type"
    with pytest.raises(ComfyExecutionError, match="not in allowed choices"):
        ComfyClient.validate_workflow_against_object_info(bad_payload, fake_object_info)


def test_benchmark_free_memory_order_and_continue_on_error_smoke(tmp_path: Path) -> None:
    sm = StorageManager(tmp_path)
    sm.ensure_bus_layout()
    events: list[str] = []

    class _MockComfy:
        def health_check(self) -> bool:
            return True

        def get_object_info(self) -> dict:
            return {}

        def validate_workflow_against_object_info(self, workflow, object_info) -> None:
            return None

        def run_and_download_first_image(self, workflow, dest_path: Path) -> Path:
            prefix = workflow["10"]["inputs"]["filename_prefix"]
            if "z_image_turbo" in prefix:
                raise ComfyExecutionError("node=1(UNETLoader) simulated error")
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            _touch_png(dest_path)
            events.append(f"gen:{prefix}")
            return dest_path

        def free_memory(self, unload_models: bool = True, free_memory: bool = True) -> None:
            events.append("free_memory")

    class _MockScorer:
        def score(self, image_path: Path):
            events.append(f"score:{image_path.parent.name}/{image_path.name}")
            return {"musiq": 72.5, "nima": 5.6}, {}

    report, cs_path, done = run_benchmark(
        storage=sm,
        mode=RunMode.SMOKE,
        models=["z_image_turbo", "qwen_image", "flux_krea"],
        seeds=[1001, 1002],
        run_id="bench_smoke_test",
        continue_on_error=True,
        comfy_client=_MockComfy(),  # type: ignore[arg-type]
        quality_scorer=_MockScorer(),
    )
    assert done.status == "partial"
    assert cs_path.exists()
    assert not (tmp_path / "04_assets_locked/benchmarks/bench_smoke_test/z_image_turbo/seed_1001.png").exists()
    assert report.summaries[0].failed == 2
    assert report.summaries[1].succeeded == 2
    assert report.summaries[2].succeeded == 2
    # Must call free_memory after each model + once more before first score
    assert events.count("free_memory") == 4
    first_score_idx = next(i for i, e in enumerate(events) if e.startswith("score:"))
    last_free_idx = max(i for i, e in enumerate(events) if e == "free_memory")
    assert last_free_idx < first_score_idx


def test_cli_benchmark_unit_3x4_outputs(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        [
            "run",
            "m4a",
            "--step",
            "benchmark",
            "--mode",
            "unit",
            "--models",
            "z_image_turbo,qwen_image,flux_krea",
            "--seeds",
            "1001,1002,1003,1004",
            "--run-id",
            "unit_3x4",
            "--data-root",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output
    bdir = tmp_path / "04_assets_locked" / "benchmarks" / "unit_3x4"
    report = BenchmarkReport.model_validate_json((bdir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert len(report.summaries) == 3
    assert len(report.samples) == 12
    assert all(s.status == "ok" and s.musiq is not None and s.nima is not None for s in report.samples)
    done = DoneReport.model_validate_json((bdir / "_DONE.json").read_text(encoding="utf-8"))
    assert done.status == "success"
    with Image.open(bdir / "benchmark_contact_sheet.jpg") as im:
        assert im.format == "JPEG"
        assert im.size == (1200, 1368)  # 4 cols * 300, 3 rows * (400 + 56)


def test_entrypoint_and_pyproject_alignment() -> None:
    pyproj = Path("pyproject.toml").read_text(encoding="utf-8")
    assert "numpy<2" not in pyproj
    assert "pyiqa" in pyproj

    ep = Path("runtime/colab/entrypoint.sh").read_text(encoding="utf-8")
    assert "numpy<2" not in ep
    assert "HF_TOKEN" in ep
    assert "--bench-models" in ep
    assert "pulid_forward_orig" in ep
    assert "ml_dtypes>=0.5.0" in ep
    assert "facenet-pytorch" in ep
