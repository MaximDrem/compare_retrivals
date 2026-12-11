from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from retrieval_eval.dataset import normalize_query
from retrieval_eval.io import file_sha256, read_jsonl
from retrieval_eval.mugi import MuGISettings, mugi_generation_configuration
from retrieval_eval.mugi_dense import (
    AcceptedMuGIGeneration,
    MuGIDenseSettings,
    MuGIGenerationArtifact,
)


@dataclass(frozen=True)
class MuGIHybridSettings:
    bm25_source_run_dir: Path
    dense_source_run_dir: Path
    mugi_config: MuGISettings
    prompt_sha256: str
    rrf_k: int = 60


@dataclass(frozen=True)
class SavedRanking:
    query: str
    chunk_ids: tuple[str, ...]
    trace: dict


@dataclass(frozen=True)
class SourceRankingRun:
    system: str
    run_dir: Path
    manifest: dict
    rankings: dict[str, SavedRanking]
    summary: dict


def _group_id(query: str) -> str:
    normalized = normalize_query(query)
    return "query_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _pool_sizes(rankings: dict[str, SavedRanking]) -> dict:
    sizes = [len(ranking.chunk_ids) for ranking in rankings.values()]
    return {
        "min": min(sizes),
        "max": max(sizes),
        "mean": sum(sizes) / len(sizes),
        "total": sum(sizes),
    }


class MuGIHybridArtifacts:
    def __init__(self, settings: MuGIHybridSettings):
        self.settings = settings
        self.generations = MuGIGenerationArtifact(
            MuGIDenseSettings(
                source_run_dir=settings.bm25_source_run_dir,
                mugi_config=settings.mugi_config,
                prompt_sha256=settings.prompt_sha256,
            )
        )
        self._rankings: dict[str, tuple[SavedRanking, SavedRanking]] | None = None
        self._manifest: dict | None = None

    @property
    def manifest(self) -> dict:
        self.load()
        return dict(self._manifest)

    def _read_manifest(self, run_dir: Path, system: str) -> dict:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"MuGI-Hybrid source run not found: {run_dir}")
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"MuGI-Hybrid source manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("systems") != [system]:
            raise ValueError(f"MuGI-Hybrid source must be a {system}-only run")
        config = self.settings.mugi_config
        expected_fingerprint = {
            "path": config.llm_artifact_path,
            "size_bytes": config.llm_artifact_size_bytes,
            "sha256": config.llm_artifact_sha256,
        }
        if manifest.get("models", {}).get("llm_artifact") != expected_fingerprint:
            raise ValueError(f"{system} source model fingerprint does not match config")
        retrieval_key = "mugi" if system == "MuGI" else "mugi_dense_jina"
        retrieval = manifest.get("retrieval", {}).get(retrieval_key, {})
        if retrieval.get("prompt_sha256") != self.settings.prompt_sha256:
            raise ValueError(f"{system} source prompt SHA-256 does not match")
        if retrieval.get("generation") != mugi_generation_configuration(config):
            raise ValueError(f"{system} source sampler or seeds do not match")
        if system == "MuGI-Dense-Jina":
            if retrieval.get("new_llm_calls") != 0 or retrieval.get("bm25_used") is not False:
                raise ValueError("Dense source is not the native dense-only MuGI configuration")
        artifact_hashes = manifest.get("artifact_sha256", {})
        for name in MuGIGenerationArtifact.REQUIRED_ARTIFACTS:
            path = run_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"MuGI-Hybrid source artifact is missing: {path}")
            if artifact_hashes.get(name) != file_sha256(path):
                raise ValueError(f"{system} source {name} SHA-256 does not match manifest")
        if manifest.get("config_sha256") != file_sha256(run_dir / "config.yaml"):
            raise ValueError(f"{system} source config SHA-256 does not match manifest")
        return manifest

    def _load_rankings(
        self,
        run_dir: Path,
        system: str,
        manifest: dict,
    ) -> SourceRankingRun:
        traces = {}
        for row in read_jsonl(run_dir / "traces.jsonl"):
            if row.get("system") != system or row.get("technical_failure") is not None:
                raise ValueError(f"{system} source traces contain a failed or foreign row")
            group_id = row.get("group_id")
            if not isinstance(group_id, str) or group_id in traces:
                raise ValueError(f"{system} source traces contain invalid query identities")
            traces[group_id] = row.get("retriever_trace")
        rankings: dict[str, SavedRanking] = {}
        for row in read_jsonl(run_dir / "predictions.jsonl"):
            if row.get("system") != system:
                raise ValueError(f"{system} source predictions contain a foreign system")
            query = row.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"{system} source prediction has invalid query identity")
            normalized = normalize_query(query)
            if row.get("group_id") != _group_id(query) or normalized in rankings:
                raise ValueError(f"{system} source prediction group ID does not match query")
            chunk_ids = row.get("candidate_chunk_ids")
            if (
                not isinstance(chunk_ids, list)
                or not 1 <= len(chunk_ids) <= 60
                or any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in chunk_ids)
                or len(chunk_ids) != len(set(chunk_ids))
            ):
                raise ValueError(f"{system} source ranking is not a valid saved top-60 pool")
            trace = traces.get(row["group_id"])
            if not isinstance(trace, dict) or trace.get("original_query") != query:
                raise ValueError(f"{system} source prediction/trace query identities differ")
            rankings[normalized] = SavedRanking(
                query=query,
                chunk_ids=tuple(chunk_ids),
                trace=trace,
            )
        if not rankings or set(rankings) != {normalize_query(item.query) for item in rankings.values()}:
            raise ValueError(f"{system} source rankings are empty or inconsistent")
        if len(traces) != len(rankings):
            raise ValueError(f"{system} source predictions and traces have different pool counts")
        summary = {
            "paired_system": system,
            "run_dir": str(run_dir),
            "query_count": len(rankings),
            "pool_sizes": _pool_sizes(rankings),
            "manifest_sha256": file_sha256(run_dir / "manifest.json"),
            "predictions_sha256": file_sha256(run_dir / "predictions.jsonl"),
            "traces_sha256": file_sha256(run_dir / "traces.jsonl"),
            "config_sha256": file_sha256(run_dir / "config.yaml"),
            "artifact_sha256": dict(manifest.get("artifact_sha256", {})),
            "prompt_sha256": self.settings.prompt_sha256,
            "model_artifact_sha256": self.settings.mugi_config.llm_artifact_sha256,
        }
        if system == "MuGI-Dense-Jina":
            summary["dense_revision"] = manifest.get("models", {}).get("dense", {}).get("revision")
        return SourceRankingRun(system, run_dir, manifest, rankings, summary)

    def load(self) -> None:
        if self._rankings is not None:
            return
        self.generations.load()
        bm25_dir = self.settings.bm25_source_run_dir
        dense_dir = self.settings.dense_source_run_dir
        bm25_manifest = self._read_manifest(bm25_dir, "MuGI")
        dense_manifest = self._read_manifest(dense_dir, "MuGI-Dense-Jina")
        dense_retrieval = dense_manifest.get("retrieval", {}).get("mugi_dense_jina", {})
        if dense_retrieval.get("source_generation_artifact") != self.generations.manifest:
            raise ValueError("Dense source is not paired with the saved MuGI generations")
        bm25 = self._load_rankings(bm25_dir, "MuGI", bm25_manifest)
        dense = self._load_rankings(dense_dir, "MuGI-Dense-Jina", dense_manifest)
        if set(bm25.rankings) != set(dense.rankings):
            raise ValueError("MuGI-Hybrid source runs contain different query groups")
        paired = {}
        for normalized, bm25_ranking in bm25.rankings.items():
            dense_ranking = dense.rankings[normalized]
            generation: AcceptedMuGIGeneration = self.generations.get(bm25_ranking.query)
            if dense_ranking.query != bm25_ranking.query:
                raise ValueError("MuGI-Hybrid paired query strings do not match")
            dense_trace = dense_ranking.trace
            if (
                dense_trace.get("pseudo_references") != list(generation.pseudo_references)
                or dense_trace.get("source_call_identities") != list(generation.call_identities)
                or dense_trace.get("source_seeds") != list(generation.seeds)
                or dense_trace.get("llm_calls") != 0
            ):
                raise ValueError("MuGI-Hybrid accepted generations or call identities differ")
            paired[normalized] = (bm25_ranking, dense_ranking)
        self._rankings = paired
        self._manifest = {
            "ablation": "fusion-of-two-existing-mugi-configurations-not-a-new-published-method",
            "query_count": len(paired),
            "bm25_source": bm25.summary,
            "dense_source": dense.summary,
            "accepted_generations": {
                "manifest_sha256": self.generations.manifest["manifest_sha256"],
                "traces_sha256": self.generations.manifest["traces_sha256"],
                "config_sha256": self.generations.manifest["config_sha256"],
                "prompt_sha256": self.settings.prompt_sha256,
                "model_artifact_sha256": self.settings.mugi_config.llm_artifact_sha256,
                "query_count": self.generations.manifest["query_count"],
                "identities_and_seeds_match": True,
            },
        }

    def get(self, query: str) -> tuple[SavedRanking, SavedRanking]:
        self.load()
        rankings = self._rankings.get(normalize_query(query))
        if rankings is None:
            raise ValueError(f"No saved paired MuGI rankings for query: {query}")
        return rankings

    def validate_queries(self, queries: Sequence[str]) -> None:
        self.load()
        missing = [query for query in queries if normalize_query(query) not in self._rankings]
        if missing:
            raise ValueError(
                "MuGI-Hybrid saved rankings are incomplete: "
                f"missing {len(missing)} queries; first missing query: {missing[0]}"
            )


class MuGIHybridRRFRetriever:
    def __init__(
        self,
        settings: MuGIHybridSettings,
        fusion: Callable[..., list[str]],
    ):
        self.settings = settings
        self.fusion = fusion
        self.artifacts = MuGIHybridArtifacts(settings)
        self.last_trace = None

    @property
    def source_artifact_manifest(self) -> dict:
        return self.artifacts.manifest

    def validate_queries(self, queries: Sequence[str]) -> None:
        self.artifacts.validate_queries(queries)

    def initialize(self) -> None:
        self.artifacts.load()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        bm25, dense = self.artifacts.get(query)
        generation = self.artifacts.generations.get(query)
        limit = min(top_k, 60)
        result = self.fusion(
            [bm25.chunk_ids, dense.chunk_ids],
            k=self.settings.rrf_k,
            limit=limit,
        )
        bm25_ids = set(bm25.chunk_ids)
        dense_ids = set(dense.chunk_ids)
        self.last_trace = {
            "original_query": query,
            "source_query": bm25.query,
            "bm25_pool_size": len(bm25.chunk_ids),
            "dense_pool_size": len(dense.chunk_ids),
            "candidate_intersection_size": len(bm25_ids & dense_ids),
            "pre_fusion_union_size": len(bm25_ids | dense_ids),
            "fused_pool_size": len(result),
            "rrf_k": self.settings.rrf_k,
            "limit": limit,
            "tie_breaking": "canonical-chunk-id",
            "source_call_identities": list(generation.call_identities),
            "source_seeds": list(generation.seeds),
            "source_predictions_sha256": {
                "bm25": self.artifacts.manifest["bm25_source"]["predictions_sha256"],
                "dense": self.artifacts.manifest["dense_source"]["predictions_sha256"],
            },
            "bm25_search_calls": 0,
            "dense_search_calls": 0,
            "internal_reranker_calls": 0,
            "llm_calls": 0,
        }
        return result
