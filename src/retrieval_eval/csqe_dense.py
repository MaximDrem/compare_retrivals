from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from retrieval_eval.csqe import (
    CSQESettings,
    build_expanded_query,
    csqe_call_identities,
    extract_key_sentences,
    validate_csqe_model_artifact,
)
from retrieval_eval.dataset import normalize_query
from retrieval_eval.io import file_sha256, read_jsonl, source_retrieval_latency_ms
from retrieval_eval.types import InRunSource


CSQE_DENSE_INTEGRATION = (
    "arithmetic-mean(original-query,individual-keqe,individual-extracted-corpus)"
)


@dataclass(frozen=True)
class CSQEDenseSettings:
    source_run_dir: Path
    csqe_config: CSQESettings
    prompt_sha256: str
    base_seed: int = 0
@dataclass(frozen=True)
class AcceptedExpansion:
    query: str
    source_retrieval_latency_ms: float
    initial_chunk_ids: tuple[str, ...]
    keqe_responses: tuple[str, ...]
    csqe_responses: tuple[str, ...]
    corpus_expansions: tuple[str, ...]
    expanded_query: str
    call_identities: tuple[dict, ...]
    seeds: tuple[int, ...]


class InitialBM25Retriever(Protocol):
    def initialize(self) -> None: ...

    def retrieve(self, query: str, top_k: int) -> list[str]: ...


class DenseQueryEncoder(Protocol):
    def initialize(self) -> None: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def search_embedding(self, embedding: np.ndarray, top_k: int) -> list[str]: ...


def csqe_generation_configuration(config: CSQESettings) -> dict:
    return {
        "request_count": 2,
        "n_per_request": config.num_expansions_per_type,
        "seed_strategy": "seed for KEQE; seed + 1 for corpus extraction",
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "top_k": config.top_k,
        "min_p": config.min_p,
        "presence_penalty": config.presence_penalty,
        "repetition_penalty": config.repetition_penalty,
        "seed": config.seed,
        "enable_thinking": config.enable_thinking,
    }


def csqe_initial_retrieval_configuration(config: CSQESettings) -> dict:
    return {
        "backend": "shared-lucene-bm25",
        "depth": config.initial_k,
        "document_tokenizer": "spacy-blank-ru",
        "max_document_tokens": config.max_document_tokens,
        "max_document_characters": config.max_document_characters,
        "qrels_used": False,
    }


def csqe_expansion_configuration(config: CSQESettings) -> dict:
    return {
        "keqe_generations": config.num_expansions_per_type,
        "corpus_generations": config.num_expansions_per_type,
        "query_repetitions": config.num_expansions_per_type,
        "key_sentence_extraction": "double-quoted-spans-joined-with-spaces",
        "combination": "query-repetitions-keqe-and-corpus-sentences",
        "lowercase": True,
    }


def build_csqe_dense_inputs(
    query: str, keqe_responses: Sequence[str], corpus_expansions: Sequence[str]
) -> list[str]:
    if not query.strip():
        raise ValueError("CSQE-Dense-Jina query must not be empty")
    if not keqe_responses or any(
        not isinstance(response, str) or not response.strip()
        for response in keqe_responses
    ):
        raise ValueError("CSQE-Dense-Jina KEQE responses must not be empty")
    if any(not isinstance(expansion, str) for expansion in corpus_expansions):
        raise ValueError("CSQE-Dense-Jina corpus expansions must be strings")
    return [
        query.strip(),
        *(response.strip() for response in keqe_responses),
        *(expansion.strip() for expansion in corpus_expansions if expansion.strip()),
    ]


def average_csqe_embeddings(embeddings: np.ndarray) -> np.ndarray:
    vectors = np.asarray(embeddings, dtype="float32")
    if vectors.ndim != 2 or vectors.shape[0] < 1 or vectors.shape[1] < 1:
        raise ValueError("CSQE-Dense-Jina embeddings must be a non-empty 2D array")
    if not np.isfinite(vectors).all():
        raise ValueError("CSQE-Dense-Jina embeddings must be finite")
    averaged = np.mean(vectors, axis=0, dtype="float32").reshape(1, vectors.shape[1])
    if not np.isfinite(averaged).all():
        raise ValueError("CSQE-Dense-Jina averaged embedding must be finite")
    return averaged


class CSQEGenerationArtifact:
    def __init__(self, settings: CSQEDenseSettings):
        self.settings = settings
        self._expansions: dict[str, AcceptedExpansion] | None = None
        self._manifest: dict | None = None

    @property
    def manifest(self) -> dict:
        self.load()
        return dict(self._manifest)

    def _validate_source(self, source_manifest: dict, traces_path: Path) -> None:
        if source_manifest.get("systems") != ["CSQE"]:
            raise ValueError("Expansion artifact must come from a CSQE-only run")
        if source_manifest.get("evaluation", {}).get("base_seed") != self.settings.base_seed:
            raise ValueError("CSQE source base_seed does not match dependent lineage")
        config = self.settings.csqe_config
        expected_artifact = {
            "path": config.llm_artifact_path,
            "size_bytes": config.llm_artifact_size_bytes,
            "sha256": config.llm_artifact_sha256,
        }
        models = source_manifest.get("models", {})
        if models.get("llm_artifact") != expected_artifact:
            raise ValueError("CSQE source model fingerprint does not match config")
        expected_model = {
            "name": config.model,
            "endpoint": config.endpoint,
            "timeout_seconds": config.timeout_seconds,
        }
        if models.get("csqe") != expected_model:
            raise ValueError("CSQE source served model does not match config")
        retrieval = source_manifest.get("retrieval", {}).get("csqe", {})
        if retrieval.get("prompt_sha256") != self.settings.prompt_sha256:
            raise ValueError("CSQE source prompt SHA-256 does not match")
        if retrieval.get("initial_retrieval") != csqe_initial_retrieval_configuration(config):
            raise ValueError("CSQE source initial retrieval does not match config")
        if retrieval.get("expansion") != csqe_expansion_configuration(config):
            raise ValueError("CSQE source expansion configuration does not match")
        if retrieval.get("final_backend") != "shared-lucene-bm25":
            raise ValueError("CSQE source final backend is not BM25")
        if retrieval.get("generation") != csqe_generation_configuration(config):
            raise ValueError("CSQE source sampler or seeds do not match config")
        artifact_hashes = source_manifest.get("artifact_sha256", {})
        for name in ("traces.jsonl", "config.yaml"):
            source_path = self.settings.source_run_dir / name
            if not source_path.is_file():
                raise FileNotFoundError(f"CSQE source artifact is missing: {source_path}")
            if artifact_hashes.get(name) != file_sha256(source_path):
                raise ValueError(f"CSQE source {name} SHA-256 does not match manifest")
        config_path = self.settings.source_run_dir / "config.yaml"
        if source_manifest.get("config_sha256") != file_sha256(config_path):
            raise ValueError("CSQE source config SHA-256 does not match manifest")
        if artifact_hashes.get("traces.jsonl") != file_sha256(traces_path):
            raise ValueError("CSQE source traces SHA-256 does not match manifest")

    def load(self) -> None:
        if self._expansions is not None:
            return
        source_dir = self.settings.source_run_dir
        if not source_dir.is_dir():
            raise FileNotFoundError(
                f"Accepted CSQE expansion artifact not found: {source_dir}"
            )
        manifest_path = source_dir / "manifest.json"
        traces_path = source_dir / "traces.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"CSQE source manifest not found: {manifest_path}")
        if not traces_path.is_file():
            raise FileNotFoundError(f"CSQE source traces not found: {traces_path}")
        source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self._validate_source(source_manifest, traces_path)
        config = self.settings.csqe_config
        expansions: dict[str, AcceptedExpansion] = {}
        for row in read_jsonl(traces_path):
            if row.get("system") != "CSQE" or row.get("technical_failure") is not None:
                raise ValueError("CSQE source traces contain a failed or foreign system row")
            trace = row.get("retriever_trace")
            if not isinstance(trace, dict):
                raise ValueError("CSQE source trace has no accepted expansions")
            query = trace.get("original_query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("CSQE source trace has invalid query identity")
            normalized = normalize_query(query)
            group_id = "query_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
            if row.get("group_id") != group_id:
                raise ValueError("CSQE source group ID does not match query identity")
            if normalized in expansions:
                raise ValueError("CSQE source contains duplicate query identities")
            initial_chunk_ids = trace.get("initial_chunk_ids")
            if (
                not isinstance(initial_chunk_ids, list)
                or not initial_chunk_ids
                or len(initial_chunk_ids) > config.initial_k
                or len(initial_chunk_ids) != len(set(initial_chunk_ids))
                or any(
                    not isinstance(chunk_id, str) or not chunk_id
                    for chunk_id in initial_chunk_ids
                )
            ):
                raise ValueError("CSQE source has invalid initial document IDs")
            expected_count = config.num_expansions_per_type
            keqe_responses = trace.get("keqe_responses")
            csqe_responses = trace.get("csqe_responses")
            for responses in (keqe_responses, csqe_responses):
                if (
                    not isinstance(responses, list)
                    or len(responses) != expected_count
                    or any(
                        not isinstance(response, str) or not response.strip()
                        for response in responses
                    )
                ):
                    raise ValueError("CSQE source has incomplete expansions")
            corpus_expansions = trace.get("corpus_expansions")
            expected_corpus = [extract_key_sentences(response) for response in csqe_responses]
            if corpus_expansions != expected_corpus:
                raise ValueError("CSQE source corpus extraction does not match responses")
            expected_expanded = build_expanded_query(query, keqe_responses, csqe_responses)
            if trace.get("expanded_query") != expected_expanded:
                raise ValueError("CSQE source expanded query does not match generations")
            identities = trace.get("call_identities")
            if identities != csqe_call_identities(query) or trace.get("llm_calls") != 2:
                raise ValueError("CSQE source call identities do not match")
            seeds = trace.get("seeds")
            if seeds != [config.seed, config.seed + 1]:
                raise ValueError("CSQE source call seeds do not match config")
            expansions[normalized] = AcceptedExpansion(
                query=query,
                source_retrieval_latency_ms=source_retrieval_latency_ms(row, "CSQE"),
                initial_chunk_ids=tuple(initial_chunk_ids),
                keqe_responses=tuple(keqe_responses),
                csqe_responses=tuple(csqe_responses),
                corpus_expansions=tuple(corpus_expansions),
                expanded_query=expected_expanded,
                call_identities=tuple(identities),
                seeds=tuple(seeds),
            )
        if not expansions:
            raise ValueError("CSQE source artifact contains no expansions")
        self._expansions = expansions
        self._manifest = {
            "paired_system": "CSQE",
            "run_dir": str(source_dir),
            "query_count": len(expansions),
            "manifest_sha256": file_sha256(manifest_path),
            "traces_sha256": file_sha256(traces_path),
            "config_sha256": file_sha256(source_dir / "config.yaml"),
            "prompt_sha256": self.settings.prompt_sha256,
            "model_artifact_sha256": config.llm_artifact_sha256,
        }

    def get(self, query: str) -> AcceptedExpansion:
        self.load()
        expansion = self._expansions.get(normalize_query(query))
        if expansion is None:
            raise ValueError(f"No accepted CSQE expansion for query: {query}")
        return expansion

    def validate_queries(self, queries: Sequence[str]) -> None:
        self.load()
        missing = [query for query in queries if normalize_query(query) not in self._expansions]
        if missing:
            raise ValueError(
                "Accepted CSQE expansion artifact is incomplete: "
                f"missing {len(missing)} queries; first missing query: {missing[0]}"
            )


class CSQEDenseJinaRetriever:
    def __init__(
        self,
        bm25: InitialBM25Retriever,
        dense: DenseQueryEncoder,
        settings: CSQEDenseSettings,
    ):
        self.bm25 = bm25
        self.dense = dense
        self.settings = settings
        self.expansions = CSQEGenerationArtifact(settings)
        self.in_run_source: InRunSource | None = None
        self.last_trace = None

    @property
    def source_artifact_manifest(self) -> dict:
        if self.in_run_source is not None:
            return {
                **self.in_run_source.manifest(),
                "prompt_sha256": self.settings.prompt_sha256,
                "model_artifact_sha256": self.settings.csqe_config.llm_artifact_sha256,
            }
        return self.expansions.manifest

    def bind_in_run_source(self, source: InRunSource) -> None:
        if source.system != "CSQE":
            raise ValueError("CSQE-Dense-Jina requires an in-run CSQE source")
        if source.base_seed != self.settings.base_seed:
            raise ValueError("CSQE-Dense-Jina cannot reuse a different base_seed")
        self.in_run_source = source

    def _expansion(self, query: str) -> AcceptedExpansion:
        if self.in_run_source is None:
            return self.expansions.get(query)
        record = self.in_run_source.get(query)
        trace = record.retriever_trace
        return AcceptedExpansion(
            query=record.query,
            source_retrieval_latency_ms=record.retrieval_latency_ms,
            initial_chunk_ids=tuple(trace["initial_chunk_ids"]),
            keqe_responses=tuple(trace["keqe_responses"]),
            csqe_responses=tuple(trace["csqe_responses"]),
            corpus_expansions=tuple(trace["corpus_expansions"]),
            expanded_query=trace["expanded_query"],
            call_identities=tuple(trace["call_identities"]),
            seeds=tuple(trace["seeds"]),
        )

    def validate_queries(self, queries: Sequence[str]) -> None:
        if self.in_run_source is None:
            self.expansions.validate_queries(queries)

    def initialize(self) -> None:
        if self.in_run_source is None:
            self.expansions.load()
            validate_csqe_model_artifact(self.settings.csqe_config)
        self.bm25.initialize()
        self.dense.initialize()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        expansion = self._expansion(query)
        initial_chunk_ids = self.bm25.retrieve(query, self.settings.csqe_config.initial_k)
        if initial_chunk_ids != list(expansion.initial_chunk_ids):
            raise ValueError("CSQE-Dense-Jina initial document IDs do not match paired CSQE run")
        encoder_inputs = build_csqe_dense_inputs(
            query, expansion.keqe_responses, expansion.corpus_expansions
        )
        embeddings = np.asarray(
            self.dense.encode_queries(encoder_inputs), dtype="float32"
        )
        if (
            embeddings.ndim != 2
            or embeddings.shape[0] != len(encoder_inputs)
            or embeddings.shape[1] < 1
        ):
            raise ValueError("CSQE-Dense-Jina encoder returned an unexpected embedding shape")
        embedding = average_csqe_embeddings(embeddings)
        limit = min(top_k, 60)
        result = self.dense.search_embedding(embedding, limit)
        self.last_trace = {
            "original_query": query,
            "source_query": expansion.query,
            "initial_chunk_ids": initial_chunk_ids,
            "source_initial_chunk_ids": list(expansion.initial_chunk_ids),
            "keqe_responses": list(expansion.keqe_responses),
            "csqe_responses": list(expansion.csqe_responses),
            "corpus_expansions": list(expansion.corpus_expansions),
            "source_expanded_query": expansion.expanded_query,
            "encoder_inputs": encoder_inputs,
            "integration": CSQE_DENSE_INTEGRATION,
            "embedding_shape": list(embedding.shape),
            "post_aggregation_normalization": False,
            "source_call_identities": list(expansion.call_identities),
            "source_seeds": list(expansion.seeds),
            "source_generation_traces_sha256": (
                None
                if self.in_run_source is not None
                else self.expansions.manifest["traces_sha256"]
            ),
            "source_run_mode": "in-run" if self.in_run_source is not None else "artifact",
            "source_retrieval_latency_ms": expansion.source_retrieval_latency_ms,
            "initial_bm25_calls": 1,
            "llm_calls": 0,
        }
        return result[:limit]
