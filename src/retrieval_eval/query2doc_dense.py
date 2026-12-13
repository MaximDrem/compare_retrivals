from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from retrieval_eval.dataset import normalize_query
from retrieval_eval.io import file_sha256, read_jsonl, source_retrieval_latency_ms
from retrieval_eval.query2doc import Query2docSettings, expand_query
from retrieval_eval.types import InRunSource


@dataclass(frozen=True)
class Query2docDenseSettings:
    source_run_dir: Path
    query2doc_config: Query2docSettings
    prompt_sha256: str
    llm_artifact_path: str | None
    llm_artifact_size_bytes: int | None
    llm_artifact_sha256: str | None
    base_seed: int = 0

@dataclass(frozen=True)
class AcceptedGeneration:
    query: str
    source_retrieval_latency_ms: float
    pseudo_documents: tuple[str, ...]
    call_identities: tuple[dict, ...]
    seeds: tuple[int, ...]


class DenseQueryEncoder(Protocol):
    def initialize(self) -> None: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def search_embedding(self, embedding: np.ndarray, top_k: int) -> list[str]: ...


def query2doc_generation_configuration(config: Query2docSettings) -> dict:
    return {
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "top_k": config.top_k,
        "min_p": config.min_p,
        "presence_penalty": config.presence_penalty,
        "repetition_penalty": config.repetition_penalty,
        "dry_multiplier": config.dry_multiplier,
        "dry_base": config.dry_base,
        "dry_allowed_length": config.dry_allowed_length,
        "seed": config.seed,
        "enable_thinking": config.enable_thinking,
        "reasoning_format": config.reasoning_format,
    }


def build_dense_query2doc_query(query: str, pseudo_documents: Sequence[str]) -> str:
    if not query.strip():
        raise ValueError("Query2doc-Dense-Jina query must not be empty")
    if not pseudo_documents or any(
        not isinstance(document, str) or not document.strip()
        for document in pseudo_documents
    ):
        raise ValueError("Query2doc-Dense-Jina pseudo-documents must not be empty")
    return " [SEP] ".join([query.strip(), *pseudo_documents])


class Query2docGenerationArtifact:
    def __init__(self, settings: Query2docDenseSettings):
        self.settings = settings
        self._generations: dict[str, AcceptedGeneration] | None = None
        self._manifest: dict | None = None

    @property
    def manifest(self) -> dict:
        self.load()
        return dict(self._manifest)

    def _validate_source(self, source_manifest: dict, traces_path: Path) -> None:
        if source_manifest.get("systems") != ["Query2doc"]:
            raise ValueError("Generation artifact must come from a Query2doc-only run")
        if source_manifest.get("evaluation", {}).get("base_seed") != self.settings.base_seed:
            raise ValueError("Query2doc source base_seed does not match dependent lineage")
        models = source_manifest.get("models", {})
        expected_artifact = {
            "path": self.settings.llm_artifact_path,
            "size_bytes": self.settings.llm_artifact_size_bytes,
            "sha256": self.settings.llm_artifact_sha256,
        }
        if models.get("llm_artifact") != expected_artifact:
            raise ValueError("Query2doc source model fingerprint does not match config")
        config = self.settings.query2doc_config
        expected_model = {
            "name": config.model,
            "endpoint": config.endpoint,
            "timeout_seconds": config.timeout_seconds,
        }
        if models.get("query2doc") != expected_model:
            raise ValueError("Query2doc source served model does not match config")
        retrieval = source_manifest.get("retrieval", {}).get("query2doc", {})
        if retrieval.get("prompt_sha256") != self.settings.prompt_sha256:
            raise ValueError("Query2doc source prompt SHA-256 does not match")
        if retrieval.get("num_pseudo_documents") != config.num_pseudo_documents:
            raise ValueError("Query2doc source pseudo-document count does not match")
        if retrieval.get("query_repetitions") != config.query_repetitions:
            raise ValueError("Query2doc source query repetitions do not match")
        if retrieval.get("generation") != query2doc_generation_configuration(config):
            raise ValueError("Query2doc source sampler or seeds do not match config")
        artifact_hashes = source_manifest.get("artifact_sha256", {})
        for name in ("traces.jsonl", "config.yaml"):
            source_path = self.settings.source_run_dir / name
            if not source_path.is_file():
                raise FileNotFoundError(f"Query2doc source artifact is missing: {source_path}")
            if artifact_hashes.get(name) != file_sha256(source_path):
                raise ValueError(f"Query2doc source {name} SHA-256 does not match manifest")
        config_path = self.settings.source_run_dir / "config.yaml"
        if source_manifest.get("config_sha256") != file_sha256(config_path):
            raise ValueError("Query2doc source config SHA-256 does not match manifest")
        if source_manifest.get("artifact_sha256", {}).get("traces.jsonl") != file_sha256(
            traces_path
        ):
            raise ValueError("Query2doc source traces SHA-256 does not match manifest")

    def load(self) -> None:
        if self._generations is not None:
            return
        source_dir = self.settings.source_run_dir
        if not source_dir.is_dir():
            raise FileNotFoundError(
                f"Accepted Query2doc generation artifact not found: {source_dir}"
            )
        manifest_path = source_dir / "manifest.json"
        traces_path = source_dir / "traces.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Query2doc source manifest not found: {manifest_path}")
        if not traces_path.is_file():
            raise FileNotFoundError(f"Query2doc source traces not found: {traces_path}")
        source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self._validate_source(source_manifest, traces_path)
        config = self.settings.query2doc_config
        generations: dict[str, AcceptedGeneration] = {}
        for row in read_jsonl(traces_path):
            if row.get("system") != "Query2doc" or row.get("technical_failure") is not None:
                raise ValueError("Query2doc source traces contain a failed or foreign system row")
            trace = row.get("retriever_trace")
            if not isinstance(trace, dict):
                raise ValueError("Query2doc source trace has no accepted pseudo-documents")
            query = trace.get("original_query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("Query2doc source trace has invalid query identity")
            normalized = normalize_query(query)
            group_id = "query_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
            if row.get("group_id") != group_id:
                raise ValueError("Query2doc source group ID does not match query identity")
            if normalized in generations:
                raise ValueError("Query2doc source contains duplicate query identities")
            documents = trace.get("pseudo_documents")
            if (
                not isinstance(documents, list)
                or len(documents) != config.num_pseudo_documents
                or any(not isinstance(document, str) or not document.strip() for document in documents)
            ):
                raise ValueError("Query2doc source has incomplete pseudo-documents")
            expected_expanded = expand_query(query, documents, config.query_repetitions)
            if trace.get("expanded_query") != expected_expanded:
                raise ValueError("Query2doc source expanded query does not match generations")
            identities = trace.get("call_identities")
            expected_identities = [
                {
                    "query": query,
                    "step": "generation",
                    "role": "query2doc",
                    "call_index": 0,
                    "retry": 0,
                }
            ]
            if identities != expected_identities or trace.get("llm_calls") != 1:
                raise ValueError("Query2doc source call identities do not match")
            seeds = trace.get("seeds")
            if seeds != [config.seed]:
                raise ValueError("Query2doc source call seeds do not match config")
            generations[normalized] = AcceptedGeneration(
                query=query,
                source_retrieval_latency_ms=source_retrieval_latency_ms(row, "Query2doc"),
                pseudo_documents=tuple(documents),
                call_identities=tuple(identities),
                seeds=tuple(seeds),
            )
        if not generations:
            raise ValueError("Query2doc source artifact contains no generations")
        self._generations = generations
        self._manifest = {
            "paired_system": "Query2doc",
            "run_dir": str(source_dir),
            "query_count": len(generations),
            "manifest_sha256": file_sha256(manifest_path),
            "traces_sha256": file_sha256(traces_path),
            "config_sha256": file_sha256(source_dir / "config.yaml"),
            "prompt_sha256": self.settings.prompt_sha256,
            "model_artifact_sha256": self.settings.llm_artifact_sha256,
        }

    def get(self, query: str) -> AcceptedGeneration:
        self.load()
        generation = self._generations.get(normalize_query(query))
        if generation is None:
            raise ValueError(f"No accepted Query2doc generation for query: {query}")
        return generation

    def validate_queries(self, queries: Sequence[str]) -> None:
        self.load()
        missing = [query for query in queries if normalize_query(query) not in self._generations]
        if missing:
            raise ValueError(
                "Accepted Query2doc generation artifact is incomplete: "
                f"missing {len(missing)} queries; first missing query: {missing[0]}"
            )


class Query2docDenseRetriever:
    def __init__(self, dense: DenseQueryEncoder, settings: Query2docDenseSettings):
        self.dense = dense
        self.settings = settings
        self.generations = Query2docGenerationArtifact(settings)
        self.in_run_source: InRunSource | None = None
        self.last_trace = None

    @property
    def source_artifact_manifest(self) -> dict:
        if self.in_run_source is not None:
            return {
                **self.in_run_source.manifest(),
                "prompt_sha256": self.settings.prompt_sha256,
                "model_artifact_sha256": self.settings.llm_artifact_sha256,
            }
        return self.generations.manifest

    def bind_in_run_source(self, source: InRunSource) -> None:
        if source.system != "Query2doc":
            raise ValueError("Query2doc-Dense-Jina requires an in-run Query2doc source")
        if source.base_seed != self.settings.base_seed:
            raise ValueError("Query2doc-Dense-Jina cannot reuse a different base_seed")
        self.in_run_source = source

    def _generation(self, query: str) -> AcceptedGeneration:
        if self.in_run_source is None:
            return self.generations.get(query)
        record = self.in_run_source.get(query)
        trace = record.retriever_trace
        return AcceptedGeneration(
            query=record.query,
            source_retrieval_latency_ms=record.retrieval_latency_ms,
            pseudo_documents=tuple(trace["pseudo_documents"]),
            call_identities=tuple(trace["call_identities"]),
            seeds=tuple(trace["seeds"]),
        )

    def _validate_model_artifact(self) -> None:
        path_value = self.settings.llm_artifact_path
        expected_size = self.settings.llm_artifact_size_bytes
        expected_hash = self.settings.llm_artifact_sha256
        if not path_value or expected_size is None or not expected_hash:
            raise ValueError("Query2doc-Dense-Jina requires a fixed LLM artifact fingerprint")
        path = Path(path_value)
        if not path.is_file():
            raise FileNotFoundError(f"Configured LLM artifact not found: {path}")
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"LLM artifact size mismatch: expected {expected_size}, got {actual_size}"
            )
        actual_hash = file_sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"LLM artifact SHA-256 mismatch: expected {expected_hash}, got {actual_hash}"
            )

    def validate_queries(self, queries: Sequence[str]) -> None:
        if self.in_run_source is None:
            self.generations.validate_queries(queries)

    def initialize(self) -> None:
        if self.in_run_source is None:
            self.generations.load()
            self._validate_model_artifact()
        self.dense.initialize()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        generation = self._generation(query)
        encoder_input = build_dense_query2doc_query(query, generation.pseudo_documents)
        embedding = self.dense.encode_queries([encoder_input])
        result = self.dense.search_embedding(embedding, min(top_k, 60))
        self.last_trace = {
            "original_query": query,
            "source_query": generation.query,
            "pseudo_documents": list(generation.pseudo_documents),
            "encoder_input": encoder_input,
            "integration": "original-query[SEP]accepted-pseudo-document",
            "source_call_identities": list(generation.call_identities),
            "source_seeds": list(generation.seeds),
            "source_generation_traces_sha256": (
                None
                if self.in_run_source is not None
                else self.generations.manifest["traces_sha256"]
            ),
            "source_run_mode": "in-run" if self.in_run_source is not None else "artifact",
            "source_retrieval_latency_ms": generation.source_retrieval_latency_ms,
            "llm_calls": 0,
        }
        return result
