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
    base_seed: int = Field(default=0, ge=0, le=2)
    llm_max_in_flight: int = Field(default=3, ge=1, le=8)
    parallel_query_workers: int = Field(default=1, ge=1, le=8)
    candidate_k: int = Field(default=60, ge=1, le=60)
    rrf_k: int = Field(default=60, ge=0)
    bm25_k1: float = Field(default=0.9, ge=0)
    bm25_b: float = Field(default=0.4, ge=0, le=1)
    rm3_fb_docs: int = Field(default=10, ge=1)
    rm3_fb_terms: int = Field(default=10, ge=1)
    rm3_original_query_weight: float = Field(default=0.5, ge=0, le=1)
    rm3_filter_terms: bool = False
    llm_artifact_path: str | None = None
    llm_artifact_size_bytes: int | None = Field(default=None, gt=0)
    llm_artifact_sha256: str | None = None
    query2doc_endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    query2doc_model: str = "qwen36-35b"
    query2doc_timeout_seconds: float = Field(default=120.0, gt=0)
    query2doc_num_pseudo_documents: int = Field(default=1, ge=1)
    query2doc_query_repetitions: int = Field(default=5, ge=1)
    query2doc_max_tokens: int = Field(default=2048, ge=1)
    query2doc_temperature: float = Field(default=0.7, ge=0)
    query2doc_top_p: float = Field(default=0.8, gt=0, le=1)
    query2doc_top_k: int = Field(default=20, ge=0)
    query2doc_min_p: float = Field(default=0.0, ge=0, le=1)
    query2doc_presence_penalty: float = Field(default=1.5, ge=0, le=2)
    query2doc_repetition_penalty: float = Field(default=1.0, gt=0)
    query2doc_dry_multiplier: float = Field(default=0.0, ge=0)
    query2doc_dry_base: float = Field(default=1.75, ge=1)
    query2doc_dry_allowed_length: int = Field(default=2, ge=1)
    query2doc_seed: int = Field(default=0, ge=0)
    query2doc_enable_thinking: bool = False
    query2doc_reasoning_format: str = "deepseek"
    query2doc_dense_source_run_dir: Path = Path(
        "var/benchmark/final/evaluation/retrieval/query2doc_paired_30"
    )
    mugi_endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    mugi_model: str = "qwen36-35b"
    mugi_timeout_seconds: float = Field(default=120.0, gt=0)
    mugi_num_pseudo_references: int = Field(default=5, ge=1)
    mugi_repetition_beta: int = Field(default=4, ge=1)
    mugi_max_tokens: int = Field(default=2048, ge=1)
    mugi_temperature: float = Field(default=0.7, ge=0)
    mugi_top_p: float = Field(default=0.8, gt=0, le=1)
    mugi_top_k: int = Field(default=20, ge=0)
    mugi_min_p: float = Field(default=0.0, ge=0, le=1)
    mugi_presence_penalty: float = Field(default=1.5, ge=0, le=2)
    mugi_repetition_penalty: float = Field(default=1.0, gt=0)
    mugi_seed: int = Field(default=0, ge=0)
    mugi_enable_thinking: bool = False
    mugi_dense_source_run_dir: Path = Path(
        "var/benchmark/final/evaluation/retrieval/mugi_paired_30"
    )
    mugi_dense_calibration_alpha: float = Field(default=0.2, ge=0)
    mugi_dense_reciprocal_k: int = Field(default=4, ge=1)
    mugi_hybrid_bm25_source_run_dir: Path = Path(
        "var/benchmark/final/evaluation/retrieval/mugi_paired_30"
    )
    mugi_hybrid_dense_source_run_dir: Path = Path(
        "var/benchmark/final/evaluation/retrieval/mugi_dense_jina_native_smoke_30"
    )
    hyde_endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    hyde_model: str = "qwen36-35b"
    hyde_timeout_seconds: float = Field(default=120.0, gt=0)
    hyde_num_hypothetical_documents: int = Field(default=8, ge=1)
    hyde_max_tokens: int = Field(default=512, ge=1)
    hyde_temperature: float = Field(default=0.7, ge=0)
    hyde_top_p: float = Field(default=0.8, gt=0, le=1)
    hyde_top_k: int = Field(default=20, ge=0)
    hyde_min_p: float = Field(default=0.0, ge=0, le=1)
    hyde_presence_penalty: float = Field(default=1.5, ge=0, le=2)
    hyde_repetition_penalty: float = Field(default=1.0, gt=0)
    hyde_seed: int = Field(default=0, ge=0)
    hyde_enable_thinking: bool = False
    csqe_endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    csqe_model: str = "qwen36-35b"
    csqe_timeout_seconds: float = Field(default=120.0, gt=0)
    csqe_initial_k: int = Field(default=10, ge=1)
    csqe_num_expansions_per_type: int = Field(default=2, ge=1)
    csqe_max_document_tokens: int = Field(default=128, ge=1)
    csqe_max_document_characters: int = Field(default=1280, ge=1)
    csqe_max_tokens: int = Field(default=4096, ge=1)
    csqe_temperature: float = Field(default=0.7, ge=0)
    csqe_top_p: float = Field(default=0.8, gt=0, le=1)
    csqe_top_k: int = Field(default=20, ge=0)
    csqe_min_p: float = Field(default=0.0, ge=0, le=1)
    csqe_presence_penalty: float = Field(default=1.5, ge=0, le=2)
    csqe_repetition_penalty: float = Field(default=1.0, gt=0)
    csqe_seed: int = Field(default=0, ge=0)
    csqe_enable_thinking: bool = False
    csqe_dense_source_run_dir: Path = Path(
        "var/benchmark/final/evaluation/retrieval/csqe_paired_32"
    )
    adore_endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    adore_model: str = "qwen36-35b"
    adore_timeout_seconds: float = Field(default=120.0, gt=0)
    adore_max_rounds: int = Field(default=5, ge=1)
    adore_k_pseudo_refs: int = Field(default=5, ge=1)
    adore_alpha_repeat: int = Field(default=5, ge=1)
    adore_retrieval_depth: int = Field(default=1000, ge=10)
    adore_judge_depth: int = Field(default=10, ge=1, le=10)
    adore_evidence_scope: str = "previous_round"
    adore_termination_all_score_3: bool = True
    adore_termination_coverage_saturation: bool = True
    adore_saturation_min_new_docs: int = Field(default=1, ge=0)
    adore_saturation_consecutive_rounds: int = Field(default=2, ge=1)
    adore_reformulator_max_tokens: int = Field(default=512, ge=1)
    adore_judge_max_tokens: int = Field(default=2048, ge=1)
    adore_num_threads: int = Field(default=3, ge=1)
    adore_temperature: float = Field(default=0.7, ge=0)
    adore_top_p: float = Field(default=0.8, gt=0, le=1)
    adore_top_k: int = Field(default=20, ge=0)
    adore_min_p: float = Field(default=0.0, ge=0, le=1)
    adore_presence_penalty: float = Field(default=1.5, ge=0, le=2)
    adore_repetition_penalty: float = Field(default=1.0, gt=0)
    adore_enable_thinking: bool = False
    adore_max_retries: int = Field(default=2, ge=0, le=2)
    ar1_endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    ar1_model: str = "qwen36-35b"
    ar1_timeout_seconds: float = Field(default=120.0, gt=0)
    ar1_max_episode_steps: int = Field(default=6, ge=2)
    ar1_max_searches: int = Field(default=4, ge=1)
    ar1_per_search_depth: int = Field(default=15, ge=1, le=60)
    ar1_backend_raw_hit_budget: int = Field(default=120, ge=2)
    ar1_fused_candidate_budget: int = Field(default=60, ge=1)
    ar1_max_tokens: int = Field(default=2048, ge=1)
    ar1_num_generations: int = Field(default=1, ge=1, le=1)
    ar1_temperature: float = Field(default=0.7, ge=0)
    ar1_top_p: float = Field(default=0.8, gt=0, le=1)
    ar1_top_k: int = Field(default=20, ge=0)
    ar1_min_p: float = Field(default=0.0, ge=0, le=1)
    ar1_presence_penalty: float = Field(default=1.5, ge=0, le=2)
    ar1_repetition_penalty: float = Field(default=1.0, gt=0)
    ar1_seed: int = Field(default=0, ge=0)
    ar1_enable_thinking: bool = False
    ar1_qa_endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    ar1_qa_model: str = "qwen36-35b"
    ar1_qa_timeout_seconds: float = Field(default=120.0, gt=0)
    ar1_qa_max_episode_steps: int = Field(default=6, ge=2)
    ar1_qa_max_searches: int = Field(default=4, ge=1)
    ar1_qa_per_search_depth: int = Field(default=15, ge=1, le=60)
    ar1_qa_backend_raw_hit_budget: int = Field(default=120, ge=2)
    ar1_qa_fused_candidate_budget: int = Field(default=60, ge=1)
    ar1_qa_max_qa_rounds: int = Field(default=4, ge=1)
    ar1_qa_max_tokens: int = Field(default=2048, ge=1)
    ar1_qa_qa_max_tokens: int = Field(default=2048, ge=1)
    ar1_qa_num_generations: int = Field(default=1, ge=1, le=1)
    ar1_qa_temperature: float = Field(default=0.7, ge=0)
    ar1_qa_top_p: float = Field(default=0.8, gt=0, le=1)
    ar1_qa_top_k: int = Field(default=20, ge=0)
    ar1_qa_min_p: float = Field(default=0.0, ge=0, le=1)
    ar1_qa_presence_penalty: float = Field(default=1.5, ge=0, le=2)
    ar1_qa_repetition_penalty: float = Field(default=1.0, gt=0)
    ar1_qa_seed: int = Field(default=0, ge=0)
    ar1_qa_enable_thinking: bool = False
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
            "query2doc_dense_source_run_dir",
            "mugi_dense_source_run_dir",
            "mugi_hybrid_bm25_source_run_dir",
            "mugi_hybrid_dense_source_run_dir",
            "csqe_dense_source_run_dir",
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
