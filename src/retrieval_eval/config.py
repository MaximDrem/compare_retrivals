from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class EvalConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    project_root: Path = Path(".")
    chunks_path: Path = Path("var/data/chunks.pkl")
    faiss_index_path: Path = Path("var/data/faiss_index")
    faiss_meta_path: Path = Path("var/data/faiss_index.meta.json")
    lucene_index_path: Path = Path("var/data/lucene_russian")
    questions_path: Path = Path("var/benchmark/final/questions.jsonl")
    coverage_path: Path = Path("var/benchmark/final/coverage.jsonl")
    qrels_path: Path = Path("var/benchmark/final/qrels.jsonl")
    benchmark_manifest_path: Path = Path("var/benchmark/final/manifest.json")
    output_dir: Path = Path("var/benchmark/final/evaluation/retrieval")
    candidate_k: int = Field(default=60, ge=1, le=60)
    rrf_k: int = Field(default=60, ge=0)
    bm25_k1: float = Field(default=0.9, ge=0)
    bm25_b: float = Field(default=0.4, ge=0, le=1)
    dense_model: str = "jinaai/jina-embeddings-v5-text-small"
    dense_revision: str | None = None
    dense_device: str = "cuda"
    reranker_model: str = "jinaai/jina-reranker-v3.5"
    reranker_revision: str | None = None
    reranker_device: str = "cuda"
    reranker_dtype: str = "auto"
    reranker_max_context_tokens: int = Field(default=32768, ge=2048, le=131072)
    local_files_only: bool = False

    def resolved(self, config_path: Path) -> EvalConfig:
        root = (config_path.parent / self.project_root).resolve()
        updates: dict[str, Path] = {"project_root": root}
        for name in (
            "chunks_path",
            "faiss_index_path",
            "faiss_meta_path",
            "lucene_index_path",
            "questions_path",
            "coverage_path",
            "qrels_path",
            "benchmark_manifest_path",
            "output_dir",
        ):
            value = getattr(self, name)
            updates[name] = value if value.is_absolute() else root / value
        return self.model_copy(update=updates)


def load_config(path: str | Path) -> tuple[EvalConfig, bytes]:
    config_path = Path(path).resolve()
    raw = config_path.read_bytes()
    payload = yaml.safe_load(raw) or {}
    if not isinstance(payload, dict):
        raise ValueError("Retrieval evaluation config must be a YAML mapping")
    return EvalConfig.model_validate(payload).resolved(config_path), raw
