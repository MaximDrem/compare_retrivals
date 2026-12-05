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
    rm3_fb_docs: int = Field(default=10, ge=1)
    rm3_fb_terms: int = Field(default=10, ge=1)
    rm3_original_query_weight: float = Field(default=0.5, ge=0, le=1)
    rm3_filter_terms: bool = False
    query2doc_endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    query2doc_model: str = "qwen36-35b"
    query2doc_timeout_seconds: float = Field(default=120.0, gt=0)
    query2doc_num_pseudo_documents: int = Field(default=1, ge=1)
    query2doc_query_repetitions: int = Field(default=5, ge=1)
    query2doc_max_tokens: int = Field(default=2048, ge=1)
    query2doc_temperature: float = Field(default=0.7, ge=0)
    query2doc_top_p: float = Field(default=0.8, gt=0, le=1)
    query2doc_top_k: int = Field(default=20, ge=0)
    query2doc_presence_penalty: float = Field(default=1.5, ge=0, le=2)
    query2doc_dry_multiplier: float = Field(default=0.0, ge=0)
    query2doc_dry_base: float = Field(default=1.75, ge=1)
    query2doc_dry_allowed_length: int = Field(default=2, ge=1)
    query2doc_seed: int = Field(default=0, ge=0)
    query2doc_enable_thinking: bool = False
    query2doc_reasoning_format: str = "deepseek"
    mugi_endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    mugi_model: str = "qwen36-35b"
    mugi_timeout_seconds: float = Field(default=120.0, gt=0)
    mugi_num_pseudo_references: int = Field(default=5, ge=1)
    mugi_repetition_beta: int = Field(default=4, ge=1)
    mugi_max_tokens: int = Field(default=2048, ge=1)
    mugi_temperature: float = Field(default=0.7, ge=0)
    mugi_top_p: float = Field(default=0.8, gt=0, le=1)
    mugi_top_k: int = Field(default=20, ge=0)
    mugi_presence_penalty: float = Field(default=1.5, ge=0, le=2)
    mugi_seed: int = Field(default=0, ge=0)
    mugi_enable_thinking: bool = False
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
