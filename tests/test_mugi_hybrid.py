from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from common.chunk_store import ChunkDatabase
from retrieval_eval.dataset import normalize_query
from retrieval_eval.io import file_sha256, write_json, write_jsonl
from retrieval_eval.mugi import (
    MuGISettings,
    integrate_query,
    mugi_call_identities,
    mugi_generation_configuration,
    mugi_prompt_sha256,
)
from retrieval_eval.mugi_dense import MuGIDenseSettings, MuGIGenerationArtifact
from retrieval_eval.mugi_hybrid import (
    MuGIHybridArtifacts,
    MuGIHybridRRFRetriever,
    MuGIHybridSettings,
)
from retrieval_eval.runner import SYSTEM_NAMES, run_evaluation
from retrieval_eval.systems import build_systems, reciprocal_rank_fusion
from retrieval_eval.types import DocumentScore


def group_id(query: str) -> str:
    normalized = normalize_query(query)
    return "query_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def write_standard_artifacts(run_dir: Path, system: str, predictions, traces) -> None:
    write_jsonl(run_dir / "predictions.jsonl", predictions)
    write_jsonl(run_dir / "traces.jsonl", traces)
    write_jsonl(
        run_dir / "per_query_metrics.jsonl",
        [{"group_id": row["group_id"], "system": system} for row in predictions],
    )
    write_json(run_dir / "metrics.json", {"systems": {system: {}}})
    (run_dir / "config.yaml").write_bytes(b"fixed: config\n")


def artifact_hashes(run_dir: Path) -> dict:
    return {
        name: file_sha256(run_dir / name)
        for name in MuGIGenerationArtifact.REQUIRED_ARTIFACTS
    }


def make_paired_sources(
    tmp_path: Path,
    queries=("запрос",),
    bm25_rankings=None,
    dense_rankings=None,
):
    bm25_dir = tmp_path / "bm25_source"
    dense_dir = tmp_path / "dense_source"
    bm25_dir.mkdir()
    dense_dir.mkdir()
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"fixed-test-model")
    fingerprint = {
        "path": str(model_path),
        "size_bytes": model_path.stat().st_size,
        "sha256": file_sha256(model_path),
    }
    mugi_config = MuGISettings(
        llm_artifact_path=fingerprint["path"],
        llm_artifact_size_bytes=fingerprint["size_bytes"],
        llm_artifact_sha256=fingerprint["sha256"],
    )
    bm25_rankings = bm25_rankings or [["a", "b", "c"] for _ in queries]
    dense_rankings = dense_rankings or [["b", "c", "d"] for _ in queries]
    generations = {}
    bm25_predictions = []
    bm25_traces = []
    dense_predictions = []
    dense_traces = []
    for query, bm25_ids, dense_ids in zip(queries, bm25_rankings, dense_rankings):
        references = [f"Псевдоссылка {index} для {query}" for index in range(5)]
        identities = mugi_call_identities(query, 5)
        seeds = [mugi_config.seed + index for index in range(5)]
        generation = {
            "query": query,
            "references": references,
            "identities": identities,
            "seeds": seeds,
        }
        generations[query] = generation
        gid = group_id(query)
        bm25_predictions.append(
            {
                "group_id": gid,
                "system": "MuGI",
                "query": query,
                "candidate_chunk_ids": bm25_ids,
                "final_chunks": [],
            }
        )
        bm25_traces.append(
            {
                "group_id": gid,
                "system": "MuGI",
                "technical_failure": None,
                "latency_ms": {"retrieval": 250.0},
                "retriever_trace": {
                    "original_query": query,
                    "pseudo_references": references,
                    "expanded_query": integrate_query(
                        query, references, mugi_config.repetition_beta
                    ),
                    "call_identities": identities,
                    "seeds": seeds,
                    "llm_calls": 5,
                },
            }
        )
        dense_predictions.append(
            {
                "group_id": gid,
                "system": "MuGI-Dense-Jina",
                "query": query,
                "candidate_chunk_ids": dense_ids,
                "final_chunks": [],
            }
        )
        dense_traces.append(
            {
                "group_id": gid,
                "system": "MuGI-Dense-Jina",
                "technical_failure": None,
                "latency_ms": {"retrieval": 375.0},
                "retriever_trace": {
                    "original_query": query,
                    "pseudo_references": references,
                    "source_retrieval_latency_ms": 250.0,
                    "source_call_identities": identities,
                    "source_seeds": seeds,
                    "llm_calls": 0,
                    "bm25_used": False,
                },
            }
        )
    write_standard_artifacts(bm25_dir, "MuGI", bm25_predictions, bm25_traces)
    bm25_manifest = {
        "systems": ["MuGI"],
        "models": {
            "llm_artifact": fingerprint,
            "mugi": {
                "name": mugi_config.model,
                "endpoint": mugi_config.endpoint,
                "timeout_seconds": mugi_config.timeout_seconds,
            },
        },
        "retrieval": {
            "mugi": {
                "prompt_sha256": mugi_prompt_sha256(),
                "num_pseudo_references": mugi_config.num_pseudo_references,
                "repetition_beta": mugi_config.repetition_beta,
                "generation": mugi_generation_configuration(mugi_config),
            }
        },
        "config_sha256": file_sha256(bm25_dir / "config.yaml"),
        "artifact_sha256": artifact_hashes(bm25_dir),
    }
    write_json(bm25_dir / "manifest.json", bm25_manifest)
    generation_artifact = MuGIGenerationArtifact(
        MuGIDenseSettings(
            source_run_dir=bm25_dir,
            mugi_config=mugi_config,
            prompt_sha256=mugi_prompt_sha256(),
        )
    )
    generation_manifest = generation_artifact.manifest
    write_standard_artifacts(
        dense_dir, "MuGI-Dense-Jina", dense_predictions, dense_traces
    )
    dense_manifest = {
        "systems": ["MuGI-Dense-Jina"],
        "models": {
            "llm_artifact": fingerprint,
            "dense": {"revision": "fixed-dense-revision"},
        },
        "retrieval": {
            "mugi_dense_jina": {
                "prompt_sha256": mugi_prompt_sha256(),
                "generation": mugi_generation_configuration(mugi_config),
                "source_generation_artifact": generation_manifest,
                "new_llm_calls": 0,
                "bm25_used": False,
            }
        },
        "config_sha256": file_sha256(dense_dir / "config.yaml"),
        "artifact_sha256": artifact_hashes(dense_dir),
    }
    write_json(dense_dir / "manifest.json", dense_manifest)
    settings = MuGIHybridSettings(
        bm25_source_run_dir=bm25_dir,
        dense_source_run_dir=dense_dir,
        mugi_config=mugi_config,
        prompt_sha256=mugi_prompt_sha256(),
        rrf_k=60,
    )
    return settings, bm25_manifest, dense_manifest


class IdentityReranker:
    def rerank(self, query, documents):
        return [DocumentScore(index, float(-index)) for index in range(len(documents))]


def test_rrf_uses_saved_positions_and_sums_shared_chunk_contributions(tmp_path: Path) -> None:
    settings, _, _ = make_paired_sources(
        tmp_path,
        bm25_rankings=[["a", "b", "c"]],
        dense_rankings=[["b", "d", "a"]],
    )
    retriever = MuGIHybridRRFRetriever(settings, reciprocal_rank_fusion)
    retriever.initialize()

    assert retriever.retrieve("запрос", 60) == ["b", "a", "d", "c"]
    assert retriever.last_trace["bm25_pool_size"] == 3
    assert retriever.last_trace["dense_pool_size"] == 3
    assert retriever.last_trace["candidate_intersection_size"] == 2
    assert retriever.last_trace["pre_fusion_union_size"] == 4
    assert retriever.last_trace["fused_pool_size"] == 4
    assert retriever.last_trace["rrf_k"] == 60
    assert retriever.last_trace["source_retrieval_latency_ms"] == 375.0


def test_rrf_uses_canonical_id_for_deterministic_ties(tmp_path: Path) -> None:
    settings, _, _ = make_paired_sources(
        tmp_path,
        bm25_rankings=[["a", "b"]],
        dense_rankings=[["b", "a"]],
    )
    retriever = MuGIHybridRRFRetriever(settings, reciprocal_rank_fusion)

    assert retriever.retrieve("запрос", 60) == ["a", "b"]
    assert retriever.last_trace["tie_breaking"] == "canonical-chunk-id"


def test_rrf_caps_up_to_120_unique_ids_at_sixty(tmp_path: Path) -> None:
    bm25 = [f"a{index:02d}" for index in range(60)]
    dense = [f"d{index:02d}" for index in range(60)]
    settings, _, _ = make_paired_sources(
        tmp_path, bm25_rankings=[bm25], dense_rankings=[dense]
    )
    retriever = MuGIHybridRRFRetriever(settings, reciprocal_rank_fusion)

    result = retriever.retrieve("запрос", 100)
    assert len(result) == len(set(result)) == 60
    assert retriever.last_trace["pre_fusion_union_size"] == 120
    assert retriever.last_trace["fused_pool_size"] == 60
    assert retriever.last_trace["limit"] == 60


def test_hybrid_makes_no_llm_search_or_internal_reranker_calls(
    tmp_path: Path, monkeypatch
) -> None:
    settings, _, _ = make_paired_sources(tmp_path)
    retriever = MuGIHybridRRFRetriever(settings, reciprocal_rank_fusion)

    def fail_call(*args, **kwargs):
        raise AssertionError("Unexpected model or retriever call")

    monkeypatch.setattr("requests.post", fail_call)
    retriever.initialize()
    retriever.retrieve("запрос", 60)

    assert not hasattr(retriever, "generator")
    assert not hasattr(retriever, "bm25")
    assert not hasattr(retriever, "dense")
    assert not hasattr(retriever, "reranker")
    assert retriever.last_trace["llm_calls"] == 0
    assert retriever.last_trace["bm25_search_calls"] == 0
    assert retriever.last_trace["dense_search_calls"] == 0
    assert retriever.last_trace["internal_reranker_calls"] == 0


def test_artifact_validates_query_coverage_and_pool_sizes(tmp_path: Path) -> None:
    settings, _, _ = make_paired_sources(tmp_path, ("Первый вопрос", "Второй вопрос"))
    artifacts = MuGIHybridArtifacts(settings)
    artifacts.validate_queries(["первый   вопрос", "Второй вопрос"])

    assert artifacts.manifest["query_count"] == 2
    assert artifacts.manifest["bm25_source"]["pool_sizes"] == {
        "min": 3,
        "max": 3,
        "mean": 3.0,
        "total": 6,
    }
    assert artifacts.manifest["dense_source"]["pool_sizes"]["total"] == 6
    assert artifacts.manifest["accepted_generations"]["identities_and_seeds_match"] is True
    with pytest.raises(ValueError, match="incomplete: missing 1 queries"):
        artifacts.validate_queries(["Первый вопрос", "Отсутствующий вопрос"])


def test_artifact_rejects_source_hash_mismatch(tmp_path: Path) -> None:
    settings, _, _ = make_paired_sources(tmp_path)
    predictions_path = settings.dense_source_run_dir / "predictions.jsonl"
    rows = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["candidate_chunk_ids"] = ["a", "b", "c"]
    write_jsonl(predictions_path, rows)

    with pytest.raises(ValueError, match="predictions.jsonl SHA-256"):
        MuGIHybridArtifacts(settings).load()


def test_artifact_rejects_query_identity_mismatch(tmp_path: Path) -> None:
    settings, _, dense_manifest = make_paired_sources(tmp_path)
    predictions_path = settings.dense_source_run_dir / "predictions.jsonl"
    rows = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["group_id"] = "query_wrong"
    write_jsonl(predictions_path, rows)
    dense_manifest["artifact_sha256"]["predictions.jsonl"] = file_sha256(predictions_path)
    write_json(settings.dense_source_run_dir / "manifest.json", dense_manifest)

    with pytest.raises(ValueError, match="group ID does not match query"):
        MuGIHybridArtifacts(settings).load()


def test_artifact_rejects_accepted_generation_identity_mismatch(tmp_path: Path) -> None:
    settings, _, dense_manifest = make_paired_sources(tmp_path)
    traces_path = settings.dense_source_run_dir / "traces.jsonl"
    rows = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["retriever_trace"]["source_seeds"] = [0, 1, 2, 3, 5]
    write_jsonl(traces_path, rows)
    dense_manifest["artifact_sha256"]["traces.jsonl"] = file_sha256(traces_path)
    write_json(settings.dense_source_run_dir / "manifest.json", dense_manifest)

    with pytest.raises(ValueError, match="accepted generations or call identities differ"):
        MuGIHybridArtifacts(settings).load()


def test_missing_source_stops_before_fusion(tmp_path: Path) -> None:
    settings, _, _ = make_paired_sources(tmp_path)
    settings = MuGIHybridSettings(
        bm25_source_run_dir=tmp_path / "missing",
        dense_source_run_dir=settings.dense_source_run_dir,
        mugi_config=settings.mugi_config,
        prompt_sha256=settings.prompt_sha256,
    )

    with pytest.raises(FileNotFoundError, match="generation artifact not found"):
        MuGIHybridArtifacts(settings).load()


def test_registration_has_no_qrels_or_retriever_backends(benchmark_config) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    target = systems["MuGI-Hybrid-RRF"]

    assert "MuGI-Hybrid-RRF" in SYSTEM_NAMES
    assert target.settings.mugi_config is systems["MuGI"].mugi_config
    assert target.settings.rrf_k == benchmark_config.rrf_k
    assert target.fusion is reciprocal_rank_fusion
    assert not hasattr(target.settings, "qrels_path")
    assert not hasattr(target, "bm25")
    assert not hasattr(target, "dense")
    assert not hasattr(target, "reranker")


def test_target_only_runner_integration_and_source_manifest(
    benchmark_config, tmp_path: Path
) -> None:
    queries = ("Одинаковый вопрос", "Второй вопрос")
    settings, _, _ = make_paired_sources(
        tmp_path,
        queries,
        bm25_rankings=[["a", "b"], ["c", "a"]],
        dense_rankings=[["b", "c"], ["a", "b"]],
    )
    retriever = MuGIHybridRRFRetriever(settings, reciprocal_rank_fusion)
    benchmark_config = benchmark_config.model_copy(
        update={
            "mugi_hybrid_bm25_source_run_dir": settings.bm25_source_run_dir,
            "mugi_hybrid_dense_source_run_dir": settings.dense_source_run_dir,
            "llm_artifact_path": settings.mugi_config.llm_artifact_path,
            "llm_artifact_size_bytes": settings.mugi_config.llm_artifact_size_bytes,
            "llm_artifact_sha256": settings.mugi_config.llm_artifact_sha256,
        }
    )

    destination = run_evaluation(
        benchmark_config,
        system_names=["MuGI-Hybrid-RRF"],
        run_dir=tmp_path / "hybrid_smoke",
        system_registry={"MuGI-Hybrid-RRF": retriever},
        reranker=IdentityReranker(),
    )

    predictions = [
        json.loads(line)
        for line in (destination / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(predictions) == 2
    assert all(row["system"] == "MuGI-Hybrid-RRF" for row in predictions)
    assert all(len(row["candidate_chunk_ids"]) == 3 for row in predictions)
    traces = [
        json.loads(line)
        for line in (destination / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(row["technical_failure"] is None for row in traces)
    assert all(row["retriever_trace"]["llm_calls"] == 0 for row in traces)
    assert all(row["retriever_trace"]["internal_reranker_calls"] == 0 for row in traces)
    assert all(row["latency_ms"]["retrieval_source"] == 375.0 for row in traces)
    assert all(
        row["latency_ms"]["retrieval"]
        == pytest.approx(
            row["latency_ms"]["retrieval_own"]
            + row["latency_ms"]["retrieval_source"]
        )
        for row in traces
    )
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    hybrid = manifest["retrieval"]["mugi_hybrid_rrf"]
    assert hybrid["rrf_k"] == 60
    assert hybrid["limit"] == 60
    assert hybrid["tie_breaking"] == "canonical-chunk-id"
    assert hybrid["new_llm_calls"] == 0
    assert hybrid["internal_reranker"] is False
    assert hybrid["union_recall_used_for_comparison"] is False
    sources = hybrid["source_artifacts"]
    assert sources["query_count"] == 2
    assert sources["bm25_source"]["pool_sizes"]["mean"] == 2.0
    assert sources["dense_source"]["pool_sizes"]["mean"] == 2.0
    assert sources["bm25_source"]["predictions_sha256"] == file_sha256(
        settings.bm25_source_run_dir / "predictions.jsonl"
    )
    assert sources["dense_source"]["manifest_sha256"] == file_sha256(
        settings.dense_source_run_dir / "manifest.json"
    )
    assert sources["dense_source"]["dense_revision"] == "fixed-dense-revision"
    assert sources["accepted_generations"]["identities_and_seeds_match"] is True
