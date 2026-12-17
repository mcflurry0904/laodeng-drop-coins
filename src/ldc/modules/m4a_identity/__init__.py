"""M4-A: Zero-infringement face sculpting, anti-collision (<0.35), ortho fission & layered LoRA."""

from ldc.modules.m4a_identity.anti_collision import (
    AntiCollisionBatchReport,
    CandidateAntiCollisionItem,
    IdentityGateError,
    InsightFaceEmbeddingProvider,
    MockEmbeddingProvider,
    build_seed_embedding_index,
    check_anti_collision,
    check_anti_collision_against_cache,
    evaluate_ortho_consistency,
    read_image_bgr,
    resolve_insightface_root,
)
from ldc.modules.m4a_identity.benchmark import BenchmarkReport, run_benchmark
from ldc.modules.m4a_identity.lora_trainer import InsufficientVRAMError
from ldc.modules.m4a_identity.pipeline import M4AConfig, M4APipeline

__all__ = [
    "AntiCollisionBatchReport",
    "BenchmarkReport",
    "CandidateAntiCollisionItem",
    "IdentityGateError",
    "InsightFaceEmbeddingProvider",
    "InsufficientVRAMError",
    "M4AConfig",
    "M4APipeline",
    "MockEmbeddingProvider",
    "build_seed_embedding_index",
    "check_anti_collision",
    "check_anti_collision_against_cache",
    "evaluate_ortho_consistency",
    "read_image_bgr",
    "resolve_insightface_root",
    "run_benchmark",
]
