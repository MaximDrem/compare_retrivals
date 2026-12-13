from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from common.chunk_store import ChunkDatabase
from retrieval_eval.dataset import normalize_query
from retrieval_eval.io import file_sha256, read_jsonl, source_retrieval_latency_ms
from retrieval_eval.types import InRunSource
from retrieval_eval.mugi import (
    MuGISettings,
    integrate_query,
    mugi_call_identities,
    mugi_generation_configuration,
    validate_mugi_model_artifact,
)


MUGI_OFFICIAL_CODE_REVISION = "51985aa09a05cfefb3f2098b3eedd8b08283307f"
MUGI_DENSE_INTEGRATION = (
    "e_contex=mean_i(f(concat(q,r_i))); "
    "e_cal=(sum_{r in R+}f(concat(q,r))-alpha*sum_{n in N}f(n))/(|R+|+|N|)"
)


@dataclass(frozen=True)
class MuGIDenseSettings:
    source_run_dir: Path
    mugi_config: MuGISettings
    prompt_sha256: str
    calibration_alpha: float = 0.2
    reciprocal_k: int = 4
    base_seed: int = 0


@dataclass(frozen=True)
class AcceptedMuGIGeneration:
    query: str
    source_retrieval_latency_ms: float
    pseudo_references: tuple[str, ...]
    call_identities: tuple[dict, ...]
    seeds: tuple[int, ...]


class DenseMuGIEncoder(Protocol):
    def initialize(self) -> None: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def search_embedding(self, embedding: np.ndarray, top_k: int) -> list[str]: ...

    def document_embeddings(self, chunk_ids: Sequence[str]) -> np.ndarray: ...


def _embedding_matrix(
    values: np.ndarray, name: str, allow_empty: bool = False
) -> np.ndarray:
    embedding = np.asarray(values, dtype="float32")
    if embedding.ndim != 2 or embedding.shape[1] < 1:
        raise ValueError(f"{name} must be a two-dimensional embedding matrix")
    if embedding.shape[0] == 0 and not allow_empty:
        raise ValueError(f"{name} must contain at least one embedding")
    if not np.isfinite(embedding).all():
        raise ValueError(f"{name} contains non-finite values")
    return embedding


def contextual_query_inputs(query: str, references: Sequence[str]) -> list[str]:
    if not query.strip():
        raise ValueError("MuGI-Dense-Jina query must not be empty")
    if not references or any(
        not isinstance(reference, str) or not reference.strip()
        for reference in references
    ):
        raise ValueError("MuGI-Dense-Jina references must not be empty")
    normalized_query = query.strip()
    return [normalized_query + reference for reference in references]


def contextual_feature_pool(embeddings: np.ndarray) -> np.ndarray:
    matrix = _embedding_matrix(embeddings, "Contextual embeddings")
    pooled = matrix.mean(axis=0, keepdims=True, dtype=np.float32)
    return _embedding_matrix(pooled, "Contextual pooled embedding")


def reciprocal_feedback_ids(
    baseline_ids: Sequence[str], dense_ids: Sequence[str], reciprocal_k: int
) -> list[str]:
    if reciprocal_k < 1:
        raise ValueError("reciprocal_k must be positive")
    if len(set(baseline_ids)) != len(baseline_ids) or len(set(dense_ids)) != len(dense_ids):
        raise ValueError("Reciprocal feedback rankings must not contain duplicates")
    dense_top = set(dense_ids[:reciprocal_k])
    return [
        chunk_id
        for chunk_id in baseline_ids[:reciprocal_k]
        if chunk_id in dense_top
    ]


def calibrate_contextual_embedding(
    generated_reference_embeddings: np.ndarray,
    reciprocal_document_embeddings: np.ndarray,
    negative_document_embeddings: np.ndarray,
    alpha: float,
) -> np.ndarray:
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Calibration alpha must be finite and non-negative")
    generated = _embedding_matrix(
        generated_reference_embeddings, "Generated reference embeddings"
    )
    reciprocal = _embedding_matrix(
        reciprocal_document_embeddings,
        "Reciprocal document embeddings",
        allow_empty=True,
    )
    negative = _embedding_matrix(
        negative_document_embeddings,
        "Negative document embeddings",
        allow_empty=True,
    )
    dimension = generated.shape[1]
    if reciprocal.shape[1] != dimension or negative.shape[1] != dimension:
        raise ValueError("Calibration embedding dimensions do not match")
    positive_count = generated.shape[0] + reciprocal.shape[0]
    total_count = positive_count + negative.shape[0]
    calibrated = (
        generated.sum(axis=0, dtype=np.float32)
        + reciprocal.sum(axis=0, dtype=np.float32)
        - np.float32(alpha) * negative.sum(axis=0, dtype=np.float32)
    ) / np.float32(total_count)
    calibrated = calibrated.reshape(1, dimension)
    return _embedding_matrix(calibrated, "Calibrated query embedding")


class MuGIGenerationArtifact:
    REQUIRED_ARTIFACTS = (
        "config.yaml",
        "predictions.jsonl",
        "traces.jsonl",
        "per_query_metrics.jsonl",
        "metrics.json",
    )

    def __init__(self, settings: MuGIDenseSettings):
        self.settings = settings
        self._generations: dict[str, AcceptedMuGIGeneration] | None = None
        self._manifest: dict | None = None

    @property
    def manifest(self) -> dict:
        self.load()
        return dict(self._manifest)

    def _validate_source(self, source_manifest: dict) -> None:
        if source_manifest.get("systems") != ["MuGI"]:
            raise ValueError("Generation artifact must come from a MuGI-only run")
        if source_manifest.get("evaluation", {}).get("base_seed") != self.settings.base_seed:
            raise ValueError("MuGI source base_seed does not match dependent lineage")
        config = self.settings.mugi_config
        expected_artifact = {
            "path": config.llm_artifact_path,
            "size_bytes": config.llm_artifact_size_bytes,
            "sha256": config.llm_artifact_sha256,
        }
        if source_manifest.get("models", {}).get("llm_artifact") != expected_artifact:
            raise ValueError("MuGI source model fingerprint does not match config")
        expected_model = {
            "name": config.model,
            "endpoint": config.endpoint,
            "timeout_seconds": config.timeout_seconds,
        }
        if source_manifest.get("models", {}).get("mugi") != expected_model:
            raise ValueError("MuGI source served model does not match config")
        retrieval = source_manifest.get("retrieval", {}).get("mugi", {})
        if retrieval.get("prompt_sha256") != self.settings.prompt_sha256:
            raise ValueError("MuGI source prompt SHA-256 does not match")
        if retrieval.get("num_pseudo_references") != config.num_pseudo_references:
            raise ValueError("MuGI source pseudo-reference count does not match")
        if retrieval.get("repetition_beta") != config.repetition_beta:
            raise ValueError("MuGI source repetition beta does not match")
        if retrieval.get("generation") != mugi_generation_configuration(config):
            raise ValueError("MuGI source sampler or seeds do not match config")
        artifact_hashes = source_manifest.get("artifact_sha256", {})
        for name in self.REQUIRED_ARTIFACTS:
            path = self.settings.source_run_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"MuGI source artifact is missing: {path}")
            if artifact_hashes.get(name) != file_sha256(path):
                raise ValueError(f"MuGI source {name} SHA-256 does not match manifest")
        config_path = self.settings.source_run_dir / "config.yaml"
        if source_manifest.get("config_sha256") != file_sha256(config_path):
            raise ValueError("MuGI source config SHA-256 does not match manifest")

    def load(self) -> None:
        if self._generations is not None:
            return
        source_dir = self.settings.source_run_dir
        if not source_dir.is_dir():
            raise FileNotFoundError(
                f"Accepted MuGI generation artifact not found: {source_dir}"
            )
        manifest_path = source_dir / "manifest.json"
        traces_path = source_dir / "traces.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"MuGI source manifest not found: {manifest_path}")
        if not traces_path.is_file():
            raise FileNotFoundError(f"MuGI source traces not found: {traces_path}")
        source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self._validate_source(source_manifest)
        config = self.settings.mugi_config
        generations: dict[str, AcceptedMuGIGeneration] = {}
        for row in read_jsonl(traces_path):
            if row.get("system") != "MuGI" or row.get("technical_failure") is not None:
                raise ValueError("MuGI source traces contain a failed or foreign system row")
            trace = row.get("retriever_trace")
            if not isinstance(trace, dict):
                raise ValueError("MuGI source trace has no accepted pseudo-references")
            query = trace.get("original_query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("MuGI source trace has invalid query identity")
            normalized = normalize_query(query)
            group_id = "query_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
            if row.get("group_id") != group_id:
                raise ValueError("MuGI source group ID does not match query identity")
            if normalized in generations:
                raise ValueError("MuGI source contains duplicate query identities")
            references = trace.get("pseudo_references")
            if (
                not isinstance(references, list)
                or len(references) != config.num_pseudo_references
                or any(
                    not isinstance(reference, str) or not reference.strip()
                    for reference in references
                )
            ):
                raise ValueError("MuGI source has incomplete pseudo-references")
            expected_expanded = integrate_query(query, references, config.repetition_beta)
            if trace.get("expanded_query") != expected_expanded:
                raise ValueError("MuGI source expanded query does not match generations")
            identities = trace.get("call_identities")
            expected_identities = mugi_call_identities(query, config.num_pseudo_references)
            if identities != expected_identities or trace.get("llm_calls") != len(expected_identities):
                raise ValueError("MuGI source call identities do not match")
            seeds = trace.get("seeds")
            expected_seeds = [
                config.seed + reference_index
                for reference_index in range(config.num_pseudo_references)
            ]
            if seeds != expected_seeds:
                raise ValueError("MuGI source call seeds do not match config")
            generations[normalized] = AcceptedMuGIGeneration(
                query=query,
                source_retrieval_latency_ms=source_retrieval_latency_ms(row, "MuGI"),
                pseudo_references=tuple(references),
                call_identities=tuple(identities),
                seeds=tuple(seeds),
            )
        if not generations:
            raise ValueError("MuGI source artifact contains no generations")
        self._generations = generations
        self._manifest = {
            "paired_system": "MuGI",
            "run_dir": str(source_dir),
            "query_count": len(generations),
            "manifest_sha256": file_sha256(manifest_path),
            "traces_sha256": file_sha256(traces_path),
            "config_sha256": file_sha256(source_dir / "config.yaml"),
            "prompt_sha256": self.settings.prompt_sha256,
            "model_artifact_sha256": config.llm_artifact_sha256,
            "sampler": mugi_generation_configuration(config),
            "source_seeds": {
                generation.query: list(generation.seeds)
                for generation in generations.values()
            },
            "source_call_identities": {
                generation.query: list(generation.call_identities)
                for generation in generations.values()
            },
        }

    def get(self, query: str) -> AcceptedMuGIGeneration:
        self.load()
        generation = self._generations.get(normalize_query(query))
        if generation is None:
            raise ValueError(f"No accepted MuGI generation for query: {query}")
        return generation

    def validate_queries(self, queries: Sequence[str]) -> None:
        self.load()
        missing = [query for query in queries if normalize_query(query) not in self._generations]
        if missing:
            raise ValueError(
                "Accepted MuGI generation artifact is incomplete: "
                f"missing {len(missing)} queries; first missing query: {missing[0]}"
            )


class MuGIDenseJinaRetriever:
    def __init__(
        self,
        dense: DenseMuGIEncoder,
        store: ChunkDatabase,
        settings: MuGIDenseSettings,
    ):
        self.dense = dense
        self.store = store
        self.settings = settings
        self.generations = MuGIGenerationArtifact(settings)
        self.in_run_source: InRunSource | None = None
        self.last_trace = None

    @property
    def source_artifact_manifest(self) -> dict:
        if self.in_run_source is not None:
            return {
                **self.in_run_source.manifest(),
                "prompt_sha256": self.settings.prompt_sha256,
                "model_artifact_sha256": self.settings.mugi_config.llm_artifact_sha256,
            }
        return self.generations.manifest

    def bind_in_run_source(self, source: InRunSource) -> None:
        if source.system != "MuGI":
            raise ValueError("MuGI-Dense-Jina requires an in-run MuGI source")
        if source.base_seed != self.settings.base_seed:
            raise ValueError("MuGI-Dense-Jina cannot reuse a different base_seed")
        self.in_run_source = source

    def _generation(self, query: str) -> AcceptedMuGIGeneration:
        if self.in_run_source is None:
            return self.generations.get(query)
        record = self.in_run_source.get(query)
        trace = record.retriever_trace
        return AcceptedMuGIGeneration(
            query=record.query,
            source_retrieval_latency_ms=record.retrieval_latency_ms,
            pseudo_references=tuple(trace["pseudo_references"]),
            call_identities=tuple(trace["call_identities"]),
            seeds=tuple(trace["seeds"]),
        )

    def validate_queries(self, queries: Sequence[str]) -> None:
        if self.in_run_source is None:
            self.generations.validate_queries(queries)

    def initialize(self) -> None:
        if self.in_run_source is None:
            self.generations.load()
            validate_mugi_model_artifact(self.settings.mugi_config)
        self.dense.initialize()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        generation = self._generation(query)
        references = generation.pseudo_references
        limit = min(top_k, 60)
        baseline_embedding = _embedding_matrix(
            self.dense.encode_queries([query]),
            "Dense-Jina baseline embedding",
        )
        baseline_dense_ids = self.dense.search_embedding(baseline_embedding, limit)
        if not baseline_dense_ids:
            raise ValueError("MuGI-Dense-Jina baseline feedback pool is empty")
        contextual_inputs = contextual_query_inputs(query, references)
        generated_embeddings = _embedding_matrix(
            self.dense.encode_queries(contextual_inputs),
            "Dense-Jina contextual embeddings",
        )
        initial_embedding = contextual_feature_pool(generated_embeddings)
        initial_dense_ids = self.dense.search_embedding(initial_embedding, limit)
        reciprocal_ids = reciprocal_feedback_ids(
            baseline_dense_ids, initial_dense_ids, self.settings.reciprocal_k
        )
        reciprocal_inputs = contextual_query_inputs(
            query, [self.store.get_by_id(chunk_id).text for chunk_id in reciprocal_ids]
        ) if reciprocal_ids else []
        reciprocal_embeddings = (
            _embedding_matrix(
                self.dense.encode_queries(reciprocal_inputs),
                "Dense-Jina reciprocal embeddings",
            )
            if reciprocal_inputs
            else np.empty((0, generated_embeddings.shape[1]), dtype="float32")
        )
        negative_count = min(len(references), len(baseline_dense_ids))
        negative_ids = baseline_dense_ids[-negative_count:]
        negative_embeddings = self.dense.document_embeddings(negative_ids)
        calibrated = calibrate_contextual_embedding(
            generated_embeddings,
            reciprocal_embeddings,
            negative_embeddings,
            self.settings.calibration_alpha,
        )
        result = self.dense.search_embedding(calibrated, limit)
        self.last_trace = {
            "original_query": query,
            "source_query": generation.query,
            "pseudo_references": list(references),
            "contextual_inputs": contextual_inputs + reciprocal_inputs,
            "integration": MUGI_DENSE_INTEGRATION,
            "baseline_dense_chunk_ids": baseline_dense_ids,
            "initial_dense_chunk_ids": initial_dense_ids,
            "final_dense_chunk_ids": result,
            "reciprocal_chunk_ids": reciprocal_ids,
            "negative_chunk_ids": negative_ids,
            "reciprocal_k": self.settings.reciprocal_k,
            "calibration_alpha": self.settings.calibration_alpha,
            "generated_embedding_shape": list(generated_embeddings.shape),
            "calibrated_embedding_shape": list(calibrated.shape),
            "source_call_identities": list(generation.call_identities),
            "source_seeds": list(generation.seeds),
            "source_generation_traces_sha256": (
                None
                if self.in_run_source is not None
                else self.generations.manifest["traces_sha256"]
            ),
            "source_run_mode": "in-run" if self.in_run_source is not None else "artifact",
            "source_retrieval_latency_ms": generation.source_retrieval_latency_ms,
            "bm25_used": False,
            "llm_calls": 0,
        }
        return result[:limit]
