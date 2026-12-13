from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from common.chunk_store import ChunkDatabase
from common.models import Chunk
from retrieval_eval.dataset import normalize_query
from retrieval_eval.io import file_sha256, write_json, write_jsonl
from retrieval_eval.mugi import (
    MuGISettings,
    integrate_query,
    mugi_call_identities,
    mugi_generation_configuration,
    mugi_prompt_sha256,
)
from retrieval_eval.mugi_dense import (
    MUGI_DENSE_INTEGRATION,
    MuGIDenseJinaRetriever,
    MuGIDenseSettings,
    MuGIGenerationArtifact,
    calibrate_contextual_embedding,
    contextual_feature_pool,
    contextual_query_inputs,
    reciprocal_feedback_ids,
)
from retrieval_eval.mugi_hybrid import MuGIHybridRRFRetriever, MuGIHybridSettings
from retrieval_eval.runner import SYSTEM_NAMES, run_evaluation
from retrieval_eval.systems import build_systems, reciprocal_rank_fusion
from retrieval_eval.types import DocumentScore


def make_chunks(count=70):
    return ChunkDatabase(
        [
            Chunk(
                id=f"c{index:02d}",
                doc_path=f"c{index:02d}.md",
                title=f"c{index:02d}",
                text=f"  Полный raw text {index}\n",
                token_count=4,
            )
            for index in range(count)
        ]
    )


def make_source_artifact(tmp_path: Path, queries=("запрос",)):
    source_dir = tmp_path / "paired_mugi"
    source_dir.mkdir()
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
    traces = []
    predictions = []
    per_query = []
    for query in queries:
        references = [f"Псевдоссылка {index} для {query}" for index in range(5)]
        normalized = normalize_query(query)
        group_id = "query_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
        traces.append(
            {
                "group_id": group_id,
                "system": "MuGI",
                "technical_failure": None,
                "latency_ms": {"retrieval": 250.0},
                "retriever_trace": {
                    "original_query": query,
                    "pseudo_references": references,
                    "expanded_query": integrate_query(
                        query, references, mugi_config.repetition_beta
                    ),
                    "call_identities": mugi_call_identities(query, 5),
                    "seeds": [mugi_config.seed + index for index in range(5)],
                    "llm_calls": 5,
                },
            }
        )
        predictions.append({"group_id": group_id, "system": "MuGI"})
        per_query.append({"group_id": group_id, "system": "MuGI"})
    config_path = source_dir / "config.yaml"
    config_path.write_bytes(b"fixed: config\n")
    write_jsonl(source_dir / "traces.jsonl", traces)
    write_jsonl(source_dir / "predictions.jsonl", predictions)
    write_jsonl(source_dir / "per_query_metrics.jsonl", per_query)
    write_json(source_dir / "metrics.json", {"systems": {"MuGI": {}}})
    source_manifest = {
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
        "config_sha256": file_sha256(config_path),
        "artifact_sha256": {
            name: file_sha256(source_dir / name)
            for name in MuGIGenerationArtifact.REQUIRED_ARTIFACTS
        },
    }
    write_json(source_dir / "manifest.json", source_manifest)
    settings = MuGIDenseSettings(
        source_run_dir=source_dir,
        mugi_config=mugi_config,
        prompt_sha256=mugi_prompt_sha256(),
        calibration_alpha=0.2,
        reciprocal_k=4,
    )
    return settings, source_manifest


class FakeDense:
    def __init__(self, store, rankings=None):
        self.store = store
        default = [chunk.id for chunk in store.chunks]
        self.rankings = [list(ranking) for ranking in (rankings or [default])]
        self.encoded = []
        self.searches = []
        self.document_requests = []
        self.initializations = 0

    def initialize(self):
        self.initializations += 1

    def encode_queries(self, texts):
        self.encoded.append(list(texts))
        return np.asarray([[1.0, 0.0] for _ in texts], dtype="float32")

    def search_embedding(self, embedding, top_k):
        search_index = len(self.searches)
        self.searches.append((embedding.copy(), top_k))
        ranking = self.rankings[min(search_index, len(self.rankings) - 1)]
        return ranking[:top_k]

    def document_embeddings(self, chunk_ids):
        self.document_requests.append(list(chunk_ids))
        return np.asarray(
            [[1.0, float(chunk_id == "c01")] for chunk_id in chunk_ids],
            dtype="float32",
        )


class FakeMuGISource:
    def __init__(self, rows):
        self.rows = {row["retriever_trace"]["original_query"]: row for row in rows}
        self.last_trace = None

    def retrieve(self, query, top_k):
        self.last_trace = self.rows[query]["retriever_trace"]
        return ["a", "b"]


class IdentityReranker:
    def rerank(self, query, documents):
        return [DocumentScore(index, float(-index)) for index in range(len(documents))]


def test_contextual_inputs_preserve_accepted_references_and_raw_text() -> None:
    assert contextual_query_inputs("  Вопрос?  ", ["  Псевдоссылка\n"]) == [
        "Вопрос?  Псевдоссылка\n"
    ]


def test_contextual_feature_pool_is_equation_seven_mean() -> None:
    pooled = contextual_feature_pool(
        np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    )

    np.testing.assert_allclose(pooled, [[2.0, 3.0]])
    assert pooled.shape == (1, 2)


def test_calibration_is_equation_nine_with_alpha_point_two() -> None:
    calibrated = calibrate_contextual_embedding(
        np.asarray([[1.0, 0.0], [3.0, 0.0]], dtype="float32"),
        np.asarray([[0.0, 2.0]], dtype="float32"),
        np.asarray([[1.0, 1.0], [0.0, 2.0]], dtype="float32"),
        alpha=0.2,
    )

    np.testing.assert_allclose(calibrated, [[0.76, 0.28]])
    assert calibrated.shape == (1, 2)


def test_reciprocal_feedback_uses_ordered_top_k_intersection() -> None:
    assert reciprocal_feedback_ids(
        ["a", "b", "c", "d", "e"],
        ["d", "c", "b", "x", "a"],
        reciprocal_k=4,
    ) == ["b", "c", "d"]


@pytest.mark.parametrize(
    "values, message",
    [
        (np.asarray([1.0, 2.0]), "two-dimensional"),
        (np.empty((0, 2)), "at least one"),
        (np.asarray([[np.nan, 0.0]]), "non-finite"),
        (np.asarray([[np.inf, 0.0]]), "non-finite"),
    ],
)
def test_pooling_rejects_invalid_shapes_and_non_finite_values(values, message) -> None:
    with pytest.raises(ValueError, match=message):
        contextual_feature_pool(values)


def test_calibration_rejects_dimension_and_finite_failures() -> None:
    with pytest.raises(ValueError, match="dimensions do not match"):
        calibrate_contextual_embedding(
            np.ones((1, 2), dtype="float32"),
            np.ones((1, 3), dtype="float32"),
            np.empty((0, 2), dtype="float32"),
            alpha=0.2,
        )
    with pytest.raises(ValueError, match="non-finite"):
        calibrate_contextual_embedding(
            np.ones((1, 2), dtype="float32"),
            np.empty((0, 2), dtype="float32"),
            np.asarray([[np.inf, 0.0]], dtype="float32"),
            alpha=0.2,
        )
    with pytest.raises(ValueError, match="alpha"):
        calibrate_contextual_embedding(
            np.ones((1, 2), dtype="float32"),
            np.empty((0, 2), dtype="float32"),
            np.empty((0, 2), dtype="float32"),
            alpha=np.nan,
        )


def test_paired_artifact_validates_query_identity_and_coverage(tmp_path: Path) -> None:
    settings, _ = make_source_artifact(tmp_path, ("Одинаковый вопрос", "Второй вопрос"))
    artifact = MuGIGenerationArtifact(settings)

    generation = artifact.get("  одинаковый   вопрос ")
    assert generation.query == "Одинаковый вопрос"
    assert generation.source_retrieval_latency_ms == 250.0
    assert generation.pseudo_references == tuple(
        f"Псевдоссылка {index} для Одинаковый вопрос" for index in range(5)
    )
    assert generation.seeds == (0, 1, 2, 3, 4)
    assert generation.call_identities[3]["call_index"] == 3
    artifact.validate_queries(["Одинаковый вопрос", "Второй вопрос"])
    with pytest.raises(ValueError, match="incomplete: missing 1 queries"):
        artifact.validate_queries(["Одинаковый вопрос", "Отсутствующий вопрос"])


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("retrieval", "mugi", "prompt_sha256"), "wrong", "prompt SHA-256"),
        (("models", "llm_artifact", "sha256"), "wrong", "model fingerprint"),
        (("retrieval", "mugi", "generation", "temperature"), 0.1, "sampler or seeds"),
        (("models", "mugi", "name"), "other-model", "served model"),
        (("retrieval", "mugi", "generation", "seed"), 10, "sampler or seeds"),
    ],
)
def test_paired_artifact_rejects_metadata_mismatch(
    tmp_path: Path, path, value, message
) -> None:
    settings, source_manifest = make_source_artifact(tmp_path)
    target = source_manifest
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    write_json(settings.source_run_dir / "manifest.json", source_manifest)

    with pytest.raises(ValueError, match=message):
        MuGIGenerationArtifact(settings).load()


def test_paired_artifact_rejects_seed_identity_and_failed_source(tmp_path: Path) -> None:
    settings, source_manifest = make_source_artifact(tmp_path)
    traces_path = settings.source_run_dir / "traces.jsonl"
    rows = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["retriever_trace"]["seeds"] = [0, 1, 2, 3, 5]
    write_jsonl(traces_path, rows)
    source_manifest["artifact_sha256"]["traces.jsonl"] = file_sha256(traces_path)
    write_json(settings.source_run_dir / "manifest.json", source_manifest)
    with pytest.raises(ValueError, match="call seeds"):
        MuGIGenerationArtifact(settings).load()

    rows[0]["retriever_trace"]["seeds"] = [0, 1, 2, 3, 4]
    rows[0]["technical_failure"] = {"stage": "retrieval"}
    write_jsonl(traces_path, rows)
    source_manifest["artifact_sha256"]["traces.jsonl"] = file_sha256(traces_path)
    write_json(settings.source_run_dir / "manifest.json", source_manifest)
    with pytest.raises(ValueError, match="failed or foreign"):
        MuGIGenerationArtifact(settings).load()


def test_missing_paired_artifact_stops_before_dense_or_generation(tmp_path: Path) -> None:
    settings, _ = make_source_artifact(tmp_path)
    settings = MuGIDenseSettings(
        source_run_dir=tmp_path / "missing",
        mugi_config=settings.mugi_config,
        prompt_sha256=settings.prompt_sha256,
    )

    with pytest.raises(FileNotFoundError, match="generation artifact not found"):
        MuGIGenerationArtifact(settings).load()


def test_dense_adapter_reuses_generations_without_llm_or_expanded_text_embedding(
    tmp_path: Path, monkeypatch
) -> None:
    settings, _ = make_source_artifact(tmp_path)
    store = make_chunks()
    chunk_ids = [chunk.id for chunk in store.chunks]
    initial_ids = [
        "c03",
        "c09",
        "c01",
        "c08",
        *[chunk_id for chunk_id in chunk_ids if chunk_id not in {"c03", "c09", "c01", "c08"}],
    ]
    final_ids = list(reversed(chunk_ids))
    dense = FakeDense(store, rankings=[chunk_ids, initial_ids, final_ids])
    retriever = MuGIDenseJinaRetriever(dense, store, settings)

    def fail_post(*args, **kwargs):
        raise AssertionError("A new LLM call was made")

    monkeypatch.setattr("requests.post", fail_post)
    retriever.initialize()
    result = retriever.retrieve("запрос", 100)

    accepted = [f"Псевдоссылка {index} для запрос" for index in range(5)]
    assert dense.encoded[0] == ["запрос"]
    assert dense.encoded[1] == ["запрос" + reference for reference in accepted]
    assert len(dense.encoded[1]) == 5
    assert [search[1] for search in dense.searches] == [60, 60, 60]
    assert result == final_ids[:60]
    assert len(result) == len(set(result)) == 60
    assert set(result) != set(chunk_ids[:60])
    assert all(store.get_by_id(chunk_id) is not None for chunk_id in result)
    expanded = integrate_query("запрос", accepted, 4)
    assert all(text != expanded for batch in dense.encoded for text in batch)
    assert retriever.last_trace["llm_calls"] == 0
    assert retriever.last_trace["source_retrieval_latency_ms"] == 250.0
    assert retriever.last_trace["bm25_used"] is False
    assert retriever.last_trace["source_seeds"] == [0, 1, 2, 3, 4]
    assert retriever.last_trace["source_call_identities"][4]["call_index"] == 4
    assert retriever.last_trace["generated_embedding_shape"] == [5, 2]
    assert retriever.last_trace["calibrated_embedding_shape"] == [1, 2]
    assert retriever.last_trace["baseline_dense_chunk_ids"] == chunk_ids[:60]
    assert retriever.last_trace["negative_chunk_ids"] == chunk_ids[55:60]
    assert retriever.last_trace["reciprocal_chunk_ids"] == ["c01", "c03"]
    assert dense.document_requests == [chunk_ids[55:60]]
    reciprocal_batch = dense.encoded[2]
    assert reciprocal_batch == [
        "запрос" + store.get_by_id(chunk_id).text
        for chunk_id in ("c01", "c03")
    ]
    assert dense.initializations == 1


def test_registration_shares_paired_mugi_and_dense_without_qrels(benchmark_config) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    target = systems["MuGI-Dense-Jina"]

    assert "MuGI-Dense-Jina" in SYSTEM_NAMES
    assert not hasattr(target, "sparse")
    assert target.dense is systems["Dense-Jina"]
    assert target.dense is systems["HyDE"].dense
    assert target.settings.mugi_config is systems["MuGI"].mugi_config
    assert target.settings.calibration_alpha == 0.2
    assert target.settings.reciprocal_k == 4
    assert not hasattr(target.settings, "qrels_path")
    assert not hasattr(target.settings, "coverage_path")


def test_target_only_runner_integration_and_dense_manifest(
    benchmark_config, tmp_path: Path
) -> None:
    queries = ("Одинаковый вопрос", "Второй вопрос")
    settings, _ = make_source_artifact(tmp_path, queries)
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    dense = FakeDense(store)
    retriever = MuGIDenseJinaRetriever(dense, store, settings)
    benchmark_config = benchmark_config.model_copy(
        update={
            "mugi_dense_source_run_dir": settings.source_run_dir,
            "llm_artifact_path": settings.mugi_config.llm_artifact_path,
            "llm_artifact_size_bytes": settings.mugi_config.llm_artifact_size_bytes,
            "llm_artifact_sha256": settings.mugi_config.llm_artifact_sha256,
        }
    )

    destination = run_evaluation(
        benchmark_config,
        system_names=["MuGI-Dense-Jina"],
        run_dir=tmp_path / "mugi_dense_smoke",
        system_registry={"MuGI-Dense-Jina": retriever},
        reranker=IdentityReranker(),
    )

    predictions = [
        json.loads(line)
        for line in (destination / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(predictions) == 2
    assert all(row["system"] == "MuGI-Dense-Jina" for row in predictions)
    assert all(len(row["candidate_chunk_ids"]) == len(store.chunks) for row in predictions)
    traces = [
        json.loads(line)
        for line in (destination / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(row["technical_failure"] is None for row in traces)
    assert all(row["retriever_trace"]["llm_calls"] == 0 for row in traces)
    assert all(row["retriever_trace"]["bm25_used"] is False for row in traces)
    assert all(row["latency_ms"]["retrieval_source"] == 250.0 for row in traces)
    assert all(
        row["latency_ms"]["retrieval"]
        == pytest.approx(
            row["latency_ms"]["retrieval_own"]
            + row["latency_ms"]["retrieval_source"]
        )
        for row in traces
    )
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    dense_manifest = manifest["retrieval"]["mugi_dense_jina"]
    assert dense_manifest["formula"] == MUGI_DENSE_INTEGRATION
    assert dense_manifest["calibration_alpha"] == 0.2
    assert dense_manifest["reciprocal_k"] == 4
    assert dense_manifest["candidate_k"] == 60
    assert dense_manifest["candidate_pool"] == "full-existing-faiss-index"
    assert dense_manifest["backend"] == "shared-dense-jina-faiss-only"
    assert dense_manifest["bm25_used"] is False
    assert dense_manifest["sparse_backend_calls"] == 0
    assert dense_manifest["dense_revision"] == benchmark_config.dense_revision
    assert dense_manifest["new_llm_calls"] == 0
    source = dense_manifest["source_generation_artifact"]
    assert source["paired_system"] == "MuGI"
    assert source["query_count"] == 2
    assert source["prompt_sha256"] == mugi_prompt_sha256()
    assert source["model_artifact_sha256"] == settings.mugi_config.llm_artifact_sha256
    assert source["source_seeds"]["Одинаковый вопрос"] == [0, 1, 2, 3, 4]
    assert source["source_call_identities"]["Второй вопрос"][2] == {
        "query": "Второй вопрос",
        "step": "generation",
        "role": "mugi",
        "call_index": 2,
        "retry": 0,
    }
    assert manifest["models"]["llm_artifact"]["sha256"] == settings.mugi_config.llm_artifact_sha256


def test_common_run_reuses_mugi_generations_and_rankings_without_disk_runs(
    benchmark_config, tmp_path: Path
) -> None:
    queries = ("Одинаковый вопрос", "Второй вопрос")
    disk_settings, _ = make_source_artifact(tmp_path, queries)
    source_rows = [
        json.loads(line)
        for line in (disk_settings.source_run_dir / "traces.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    missing_mugi = tmp_path / "missing_mugi"
    missing_dense = tmp_path / "missing_dense"
    dense_settings = MuGIDenseSettings(
        source_run_dir=missing_mugi,
        mugi_config=disk_settings.mugi_config,
        prompt_sha256=disk_settings.prompt_sha256,
        calibration_alpha=0.2,
        reciprocal_k=4,
    )
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    dense = MuGIDenseJinaRetriever(FakeDense(store), store, dense_settings)
    hybrid = MuGIHybridRRFRetriever(
        MuGIHybridSettings(
            bm25_source_run_dir=missing_mugi,
            dense_source_run_dir=missing_dense,
            mugi_config=disk_settings.mugi_config,
            prompt_sha256=disk_settings.prompt_sha256,
        ),
        reciprocal_rank_fusion,
    )
    benchmark_config = benchmark_config.model_copy(
        update={
            "mugi_dense_source_run_dir": missing_mugi,
            "mugi_hybrid_bm25_source_run_dir": missing_mugi,
            "mugi_hybrid_dense_source_run_dir": missing_dense,
            "llm_artifact_path": disk_settings.mugi_config.llm_artifact_path,
            "llm_artifact_size_bytes": disk_settings.mugi_config.llm_artifact_size_bytes,
            "llm_artifact_sha256": disk_settings.mugi_config.llm_artifact_sha256,
        }
    )

    destination = run_evaluation(
        benchmark_config,
        system_names=["MuGI", "MuGI-Dense-Jina", "MuGI-Hybrid-RRF"],
        run_dir=tmp_path / "in_run_mugi_family",
        system_registry={
            "MuGI": FakeMuGISource(source_rows),
            "MuGI-Dense-Jina": dense,
            "MuGI-Hybrid-RRF": hybrid,
        },
        reranker=IdentityReranker(),
    )

    traces = [
        json.loads(line)
        for line in (destination / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(traces) == 6
    assert all(row["technical_failure"] is None for row in traces)
    source_traces = [row for row in traces if row["system"] == "MuGI"]
    dense_traces = [row for row in traces if row["system"] == "MuGI-Dense-Jina"]
    hybrid_traces = [row for row in traces if row["system"] == "MuGI-Hybrid-RRF"]
    for source_row, dense_row in zip(source_traces, dense_traces):
        assert dense_row["latency_ms"]["retrieval_source"] == pytest.approx(
            source_row["latency_ms"]["retrieval"]
        )
    for dense_row, hybrid_row in zip(dense_traces, hybrid_traces):
        assert hybrid_row["latency_ms"]["retrieval_source"] == pytest.approx(
            dense_row["latency_ms"]["retrieval"]
        )
        assert hybrid_row["retriever_trace"]["source_run_mode"] == "in-run"
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    dense_source = manifest["retrieval"]["mugi_dense_jina"]["source_generation_artifact"]
    hybrid_sources = manifest["retrieval"]["mugi_hybrid_rrf"]["source_artifacts"]
    assert dense_source["mode"] == "in-run"
    assert hybrid_sources["mode"] == "in-run"
    assert hybrid_sources["query_count"] == 2
