from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from common.chunk_store import ChunkDatabase
from common.models import Chunk
from retrieval_eval.csqe import (
    CSQESettings,
    build_expanded_query,
    csqe_call_identities,
    csqe_prompt_sha256,
    extract_key_sentences,
)
from retrieval_eval.csqe_dense import (
    CSQE_DENSE_INTEGRATION,
    CSQEDenseJinaRetriever,
    CSQEDenseSettings,
    CSQEGenerationArtifact,
    average_csqe_embeddings,
    build_csqe_dense_inputs,
    csqe_expansion_configuration,
    csqe_generation_configuration,
    csqe_initial_retrieval_configuration,
)
from retrieval_eval.dataset import normalize_query
from retrieval_eval.io import file_sha256, write_json, write_jsonl
from retrieval_eval.runner import SYSTEM_NAMES, run_evaluation
from retrieval_eval.systems import build_systems
from retrieval_eval.types import DocumentScore


class FakeBM25:
    def __init__(self, chunk_ids=("a", "b")):
        self.chunk_ids = list(chunk_ids)
        self.calls = []
        self.initializations = 0

    def initialize(self):
        self.initializations += 1

    def retrieve(self, query, top_k):
        self.calls.append((query, top_k))
        return list(self.chunk_ids)


class FakeCSQESource:
    def __init__(self, rows):
        self.rows = {row["retriever_trace"]["original_query"]: row for row in rows}
        self.last_trace = None

    def retrieve(self, query, top_k):
        row = self.rows[query]
        self.last_trace = row["retriever_trace"]
        return list(self.last_trace["initial_chunk_ids"])


class FakeDense:
    def __init__(self, chunk_ids):
        self.chunk_ids = list(chunk_ids)
        self.encoded = []
        self.searches = []
        self.initializations = 0

    def initialize(self):
        self.initializations += 1

    def encode_queries(self, texts):
        self.encoded.append(list(texts))
        return np.asarray(
            [[float(index + 1), float(index + 2)] for index in range(len(texts))],
            dtype="float32",
        )

    def search_embedding(self, embedding, top_k):
        self.searches.append((embedding.copy(), top_k))
        return self.chunk_ids[:top_k]


class IdentityReranker:
    def rerank(self, query, documents):
        return [DocumentScore(index, float(-index)) for index in range(len(documents))]


def make_chunks(count=70):
    return ChunkDatabase(
        [
            Chunk(
                id=f"c{index:02d}",
                doc_path=f"c{index:02d}.md",
                title=f"c{index:02d}",
                text=f"Текст {index}",
                token_count=2,
            )
            for index in range(count)
        ]
    )


def make_source_artifact(tmp_path: Path, queries=("запрос",)):
    source_dir = tmp_path / "paired_csqe"
    source_dir.mkdir()
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"fixed-test-model")
    model_fingerprint = {
        "path": str(model_path),
        "size_bytes": model_path.stat().st_size,
        "sha256": file_sha256(model_path),
    }
    csqe_config = CSQESettings(
        llm_artifact_path=model_fingerprint["path"],
        llm_artifact_size_bytes=model_fingerprint["size_bytes"],
        llm_artifact_sha256=model_fingerprint["sha256"],
    )
    traces = []
    for query in queries:
        initial_chunk_ids = ["a", "b"]
        keqe_responses = [f"KEQE один {query}", f"KEQE два {query}"]
        csqe_responses = [
            f'Документ 1:\n"Корпус один {query}"',
            f'Документ 2:\n"Корпус два {query}"',
        ]
        corpus_expansions = [extract_key_sentences(row) for row in csqe_responses]
        normalized = normalize_query(query)
        group_id = "query_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
        traces.append(
            {
                "group_id": group_id,
                "system": "CSQE",
                "technical_failure": None,
                "latency_ms": {"retrieval": 125.0},
                "retriever_trace": {
                    "original_query": query,
                    "initial_chunk_ids": initial_chunk_ids,
                    "keqe_responses": keqe_responses,
                    "csqe_responses": csqe_responses,
                    "corpus_expansions": corpus_expansions,
                    "expanded_query": build_expanded_query(
                        query, keqe_responses, csqe_responses
                    ),
                    "call_identities": csqe_call_identities(query),
                    "seeds": [csqe_config.seed, csqe_config.seed + 1],
                    "llm_calls": 2,
                },
            }
        )
    config_path = source_dir / "config.yaml"
    config_path.write_bytes(b"fixed: config\n")
    traces_path = source_dir / "traces.jsonl"
    write_jsonl(traces_path, traces)
    source_manifest = {
        "systems": ["CSQE"],
        "models": {
            "llm_artifact": model_fingerprint,
            "csqe": {
                "name": csqe_config.model,
                "endpoint": csqe_config.endpoint,
                "timeout_seconds": csqe_config.timeout_seconds,
            },
        },
        "retrieval": {
            "csqe": {
                "prompt_sha256": csqe_prompt_sha256(),
                "initial_retrieval": csqe_initial_retrieval_configuration(csqe_config),
                "expansion": csqe_expansion_configuration(csqe_config),
                "final_backend": "shared-lucene-bm25",
                "generation": csqe_generation_configuration(csqe_config),
            }
        },
        "config_sha256": file_sha256(config_path),
        "artifact_sha256": {
            "config.yaml": file_sha256(config_path),
            "traces.jsonl": file_sha256(traces_path),
        },
    }
    write_json(source_dir / "manifest.json", source_manifest)
    settings = CSQEDenseSettings(
        source_run_dir=source_dir,
        csqe_config=csqe_config,
        prompt_sha256=csqe_prompt_sha256(),
    )
    return settings, source_manifest


def test_dense_inputs_keep_query_and_each_accepted_expansion_separate() -> None:
    assert build_csqe_dense_inputs(
        "  Запрос  ", [" KEQE один ", "KEQE два"], [" Корпус один ", "Корпус два"]
    ) == ["Запрос", "KEQE один", "KEQE два", "Корпус один", "Корпус два"]


def test_average_uses_unweighted_arithmetic_mean_and_preserves_shape() -> None:
    embeddings = np.asarray([[1.0, 2.0], [3.0, 6.0], [8.0, 4.0]], dtype="float32")

    averaged = average_csqe_embeddings(embeddings)

    assert averaged.shape == (1, 2)
    assert averaged.dtype == np.float32
    np.testing.assert_allclose(averaged, [[4.0, 4.0]])
    np.testing.assert_allclose(
        averaged, np.mean(embeddings, axis=0, keepdims=True), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "embeddings",
    [
        np.asarray([], dtype="float32"),
        np.asarray([1.0, 2.0], dtype="float32"),
        np.asarray([[1.0, np.nan]], dtype="float32"),
        np.asarray([[1.0, np.inf]], dtype="float32"),
    ],
)
def test_average_rejects_invalid_embedding_shapes_and_values(embeddings) -> None:
    with pytest.raises(ValueError, match="embeddings|embedding"):
        average_csqe_embeddings(embeddings)


def test_paired_artifact_validates_query_identity_and_coverage(tmp_path: Path) -> None:
    settings, _ = make_source_artifact(tmp_path, ("Одинаковый вопрос", "Второй вопрос"))
    artifact = CSQEGenerationArtifact(settings)

    expansion = artifact.get("  одинаковый   вопрос ")
    assert expansion.query == "Одинаковый вопрос"
    assert expansion.source_retrieval_latency_ms == 125.0
    assert expansion.initial_chunk_ids == ("a", "b")
    assert expansion.keqe_responses == (
        "KEQE один Одинаковый вопрос",
        "KEQE два Одинаковый вопрос",
    )
    assert expansion.corpus_expansions == (
        "Корпус один Одинаковый вопрос",
        "Корпус два Одинаковый вопрос",
    )
    assert expansion.seeds == (0, 1)
    artifact.validate_queries(["Одинаковый вопрос", "Второй вопрос"])
    with pytest.raises(ValueError, match="incomplete: missing 1 queries"):
        artifact.validate_queries(["Одинаковый вопрос", "Отсутствующий вопрос"])
    with pytest.raises(ValueError, match="No accepted CSQE expansion"):
        artifact.get("Отсутствующий вопрос")


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("retrieval", "csqe", "prompt_sha256"), "wrong", "prompt SHA-256"),
        (("models", "llm_artifact", "sha256"), "wrong", "model fingerprint"),
        (("retrieval", "csqe", "generation", "temperature"), 0.1, "sampler or seeds"),
        (("models", "csqe", "name"), "other-model", "served model"),
        (("retrieval", "csqe", "initial_retrieval", "depth"), 5, "initial retrieval"),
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
        CSQEGenerationArtifact(settings).load()


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("seeds", [0, 2], "call seeds"),
        ("initial_chunk_ids", ["a", "a"], "initial document IDs"),
        ("keqe_responses", ["Неполное расширение"], "incomplete expansions"),
    ],
)
def test_paired_artifact_rejects_trace_identity_mismatch(
    tmp_path: Path, field, value, message
) -> None:
    settings, source_manifest = make_source_artifact(tmp_path)
    traces_path = settings.source_run_dir / "traces.jsonl"
    rows = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["retriever_trace"][field] = value
    write_jsonl(traces_path, rows)
    source_manifest["artifact_sha256"]["traces.jsonl"] = file_sha256(traces_path)
    write_json(settings.source_run_dir / "manifest.json", source_manifest)

    with pytest.raises(ValueError, match=message):
        CSQEGenerationArtifact(settings).load()


def test_missing_paired_artifact_stops_before_dense_retrieval(tmp_path: Path) -> None:
    settings, _ = make_source_artifact(tmp_path)
    missing_settings = CSQEDenseSettings(
        source_run_dir=tmp_path / "missing",
        csqe_config=settings.csqe_config,
        prompt_sha256=settings.prompt_sha256,
    )

    with pytest.raises(FileNotFoundError, match="expansion artifact not found"):
        CSQEGenerationArtifact(missing_settings).load()


def test_dense_adapter_reuses_expansions_averages_and_caps_without_llm(
    tmp_path: Path, monkeypatch
) -> None:
    settings, _ = make_source_artifact(tmp_path)
    store = make_chunks()
    bm25 = FakeBM25()
    dense = FakeDense([chunk.id for chunk in store.chunks])
    retriever = CSQEDenseJinaRetriever(bm25, dense, settings)

    def fail_post(*args, **kwargs):
        raise AssertionError("A new LLM call was made")

    monkeypatch.setattr("requests.post", fail_post)
    retriever.initialize()
    result = retriever.retrieve("запрос", 100)

    expected_inputs = [
        "запрос",
        "KEQE один запрос",
        "KEQE два запрос",
        "Корпус один запрос",
        "Корпус два запрос",
    ]
    assert dense.encoded == [expected_inputs]
    assert bm25.calls == [("запрос", 10)]
    assert dense.searches[0][1] == 60
    assert dense.searches[0][0].shape == (1, 2)
    np.testing.assert_allclose(dense.searches[0][0], [[3.0, 4.0]])
    assert result == [chunk.id for chunk in store.chunks[:60]]
    assert len(result) == len(set(result)) == 60
    assert all(store.get_by_id(chunk_id) is not None for chunk_id in result)
    assert settings.csqe_config.seed == 0
    assert retriever.last_trace["llm_calls"] == 0
    assert retriever.last_trace["source_retrieval_latency_ms"] == 125.0
    assert retriever.last_trace["source_seeds"] == [0, 1]
    assert retriever.last_trace["source_call_identities"] == csqe_call_identities("запрос")
    assert retriever.last_trace["source_expanded_query"] not in dense.encoded[0]
    assert retriever.last_trace["embedding_shape"] == [1, 2]
    assert retriever.last_trace["post_aggregation_normalization"] is False
    assert bm25.initializations == dense.initializations == 1


def test_dense_adapter_stops_when_current_initial_ids_differ(tmp_path: Path) -> None:
    settings, _ = make_source_artifact(tmp_path)
    dense = FakeDense(["a", "b"])
    retriever = CSQEDenseJinaRetriever(FakeBM25(["b", "a"]), dense, settings)

    with pytest.raises(ValueError, match="initial document IDs do not match"):
        retriever.retrieve("запрос", 60)
    assert dense.encoded == []


def test_registration_shares_bm25_dense_and_csqe_config_without_qrels(
    benchmark_config,
) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    target = systems["CSQE-Dense-Jina"]

    assert "CSQE-Dense-Jina" in SYSTEM_NAMES
    assert target.bm25 is systems["BM25"]
    assert target.dense is systems["Dense-Jina"]
    assert target.dense is systems["HyDE"].dense
    assert target.settings.csqe_config is systems["CSQE"].csqe_config
    assert target.bm25.config is systems["CSQE"].config
    assert not hasattr(target.settings, "qrels_path")
    assert not hasattr(target.settings, "coverage_path")


def test_target_only_runner_integration_and_source_manifest(
    benchmark_config, tmp_path: Path
) -> None:
    queries = ("Одинаковый вопрос", "Второй вопрос")
    settings, _ = make_source_artifact(tmp_path, queries)
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    dense = FakeDense([chunk.id for chunk in store.chunks])
    retriever = CSQEDenseJinaRetriever(FakeBM25(), dense, settings)
    benchmark_config = benchmark_config.model_copy(
        update={
            "csqe_dense_source_run_dir": settings.source_run_dir,
            "llm_artifact_path": settings.csqe_config.llm_artifact_path,
            "llm_artifact_size_bytes": settings.csqe_config.llm_artifact_size_bytes,
            "llm_artifact_sha256": settings.csqe_config.llm_artifact_sha256,
        }
    )

    destination = run_evaluation(
        benchmark_config,
        system_names=["CSQE-Dense-Jina"],
        run_dir=tmp_path / "dense_smoke",
        system_registry={"CSQE-Dense-Jina": retriever},
        reranker=IdentityReranker(),
    )

    predictions = [
        json.loads(line)
        for line in (destination / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(predictions) == 2
    assert all(row["system"] == "CSQE-Dense-Jina" for row in predictions)
    assert all(len(row["candidate_chunk_ids"]) == len(store.chunks) for row in predictions)
    traces = [
        json.loads(line)
        for line in (destination / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(row["technical_failure"] is None for row in traces)
    assert all(row["retriever_trace"]["llm_calls"] == 0 for row in traces)
    assert all(row["latency_ms"]["retrieval_source"] == 125.0 for row in traces)
    assert all(
        row["latency_ms"]["retrieval"]
        == pytest.approx(
            row["latency_ms"]["retrieval_own"]
            + row["latency_ms"]["retrieval_source"]
        )
        for row in traces
    )
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    dense_manifest = manifest["retrieval"]["csqe_dense_jina"]
    assert dense_manifest["backend"] == {
        "initial": "shared-lucene-bm25",
        "final": "shared-dense-jina-faiss",
    }
    assert dense_manifest["integration"] == CSQE_DENSE_INTEGRATION
    assert dense_manifest["new_llm_calls"] == 0
    assert dense_manifest["dense_revision"] == benchmark_config.dense_revision
    assert dense_manifest["source_generation_artifact"] == {
        "paired_system": "CSQE",
        "run_dir": str(settings.source_run_dir),
        "query_count": 2,
        "manifest_sha256": file_sha256(settings.source_run_dir / "manifest.json"),
        "traces_sha256": file_sha256(settings.source_run_dir / "traces.jsonl"),
        "config_sha256": file_sha256(settings.source_run_dir / "config.yaml"),
        "prompt_sha256": csqe_prompt_sha256(),
        "model_artifact_sha256": settings.csqe_config.llm_artifact_sha256,
    }
    assert dense_manifest["generation"]["seed"] == 0
    assert manifest["models"]["llm_artifact"]["sha256"] == settings.csqe_config.llm_artifact_sha256


def test_common_run_reuses_csqe_generations_without_paired_disk_run(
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
    missing_dir = tmp_path / "missing_paired_csqe"
    settings = CSQEDenseSettings(
        source_run_dir=missing_dir,
        csqe_config=disk_settings.csqe_config,
        prompt_sha256=disk_settings.prompt_sha256,
    )
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    dense = CSQEDenseJinaRetriever(
        FakeBM25(), FakeDense([chunk.id for chunk in store.chunks]), settings
    )
    benchmark_config = benchmark_config.model_copy(
        update={
            "csqe_dense_source_run_dir": missing_dir,
            "llm_artifact_path": settings.csqe_config.llm_artifact_path,
            "llm_artifact_size_bytes": settings.csqe_config.llm_artifact_size_bytes,
            "llm_artifact_sha256": settings.csqe_config.llm_artifact_sha256,
        }
    )

    destination = run_evaluation(
        benchmark_config,
        system_names=["CSQE", "CSQE-Dense-Jina"],
        run_dir=tmp_path / "in_run_csqe_dense",
        system_registry={
            "CSQE": FakeCSQESource(source_rows),
            "CSQE-Dense-Jina": dense,
        },
        reranker=IdentityReranker(),
    )

    traces = [
        json.loads(line)
        for line in (destination / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    source_traces = [row for row in traces if row["system"] == "CSQE"]
    dense_traces = [row for row in traces if row["system"] == "CSQE-Dense-Jina"]
    assert len(dense_traces) == 2
    assert all(row["technical_failure"] is None for row in dense_traces)
    for source_row, dense_row in zip(source_traces, dense_traces):
        assert dense_row["latency_ms"]["retrieval_source"] == pytest.approx(
            source_row["latency_ms"]["retrieval"]
        )
    assert all(
        row["retriever_trace"]["source_run_mode"] == "in-run" for row in dense_traces
    )
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    source = manifest["retrieval"]["csqe_dense_jina"]["source_generation_artifact"]
    assert source["mode"] == "in-run"
    assert source["paired_system"] == "CSQE"
    assert source["query_count"] == 2
