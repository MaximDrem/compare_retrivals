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
from retrieval_eval.query2doc import (
    Query2docSettings,
    expand_query,
    query2doc_prompt_sha256,
)
from retrieval_eval.query2doc_dense import (
    Query2docDenseRetriever,
    Query2docDenseSettings,
    Query2docGenerationArtifact,
    build_dense_query2doc_query,
    query2doc_generation_configuration,
)
from retrieval_eval.runner import SYSTEM_NAMES, run_evaluation
from retrieval_eval.systems import build_systems
from retrieval_eval.types import DocumentScore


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
        return np.asarray([[1.0, 0.0]], dtype="float32")

    def search_embedding(self, embedding, top_k):
        self.searches.append((embedding.copy(), top_k))
        return self.chunk_ids[:top_k]


class FakeQuery2docSource:
    def __init__(self, rows):
        self.rows = {row["retriever_trace"]["original_query"]: row for row in rows}
        self.last_trace = None

    def retrieve(self, query, top_k):
        self.last_trace = self.rows[query]["retriever_trace"]
        return ["a", "b"]


class IdentityReranker:
    def rerank(self, query, documents):
        return [DocumentScore(index, float(-index)) for index in range(len(documents))]


def make_chunks(count=3):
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
    source_dir = tmp_path / "paired_query2doc"
    source_dir.mkdir()
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"fixed-test-model")
    query2doc_config = Query2docSettings()
    traces = []
    for query in queries:
        documents = [f"Псевдодокумент для {query}"]
        normalized = normalize_query(query)
        group_id = "query_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
        traces.append(
            {
                "group_id": group_id,
                "system": "Query2doc",
                "technical_failure": None,
                "latency_ms": {"retrieval": 75.0},
                "retriever_trace": {
                    "original_query": query,
                    "pseudo_documents": documents,
                    "expanded_query": expand_query(
                        query, documents, query2doc_config.query_repetitions
                    ),
                    "call_identities": [
                        {
                            "query": query,
                            "step": "generation",
                            "role": "query2doc",
                            "call_index": 0,
                            "retry": 0,
                        }
                    ],
                    "seeds": [query2doc_config.seed],
                    "llm_calls": 1,
                },
            }
        )
    config_path = source_dir / "config.yaml"
    config_path.write_bytes(b"fixed: config\n")
    traces_path = source_dir / "traces.jsonl"
    write_jsonl(traces_path, traces)
    model_fingerprint = {
        "path": str(model_path),
        "size_bytes": model_path.stat().st_size,
        "sha256": file_sha256(model_path),
    }
    source_manifest = {
        "systems": ["Query2doc"],
        "models": {
            "llm_artifact": model_fingerprint,
            "query2doc": {
                "name": query2doc_config.model,
                "endpoint": query2doc_config.endpoint,
                "timeout_seconds": query2doc_config.timeout_seconds,
            },
        },
        "retrieval": {
            "query2doc": {
                "prompt_sha256": query2doc_prompt_sha256(),
                "num_pseudo_documents": query2doc_config.num_pseudo_documents,
                "query_repetitions": query2doc_config.query_repetitions,
                "generation": query2doc_generation_configuration(query2doc_config),
            }
        },
        "config_sha256": file_sha256(config_path),
        "artifact_sha256": {
            "config.yaml": file_sha256(config_path),
            "traces.jsonl": file_sha256(traces_path),
        },
    }
    write_json(source_dir / "manifest.json", source_manifest)
    settings = Query2docDenseSettings(
        source_run_dir=source_dir,
        query2doc_config=query2doc_config,
        prompt_sha256=query2doc_prompt_sha256(),
        llm_artifact_path=str(model_path),
        llm_artifact_size_bytes=model_path.stat().st_size,
        llm_artifact_sha256=file_sha256(model_path),
    )
    return settings, source_manifest


def test_sep_integration_uses_original_query_and_accepted_document() -> None:
    query = "Что завершает проект?"
    document = "Проект завершается актом."

    assert build_dense_query2doc_query(query, [document]) == (
        "Что завершает проект? [SEP] Проект завершается актом."
    )


def test_paired_artifact_validates_query_identity_and_coverage(tmp_path: Path) -> None:
    settings, _ = make_source_artifact(tmp_path, ("Одинаковый вопрос", "Второй вопрос"))
    artifact = Query2docGenerationArtifact(settings)

    generation = artifact.get("  одинаковый   вопрос ")
    assert generation.query == "Одинаковый вопрос"
    assert generation.source_retrieval_latency_ms == 75.0
    assert generation.pseudo_documents == ("Псевдодокумент для Одинаковый вопрос",)
    assert generation.seeds == (0,)
    artifact.validate_queries(["Одинаковый вопрос", "Второй вопрос"])
    with pytest.raises(ValueError, match="incomplete: missing 1 queries"):
        artifact.validate_queries(["Одинаковый вопрос", "Отсутствующий вопрос"])
    with pytest.raises(ValueError, match="No accepted Query2doc generation"):
        artifact.get("Отсутствующий вопрос")


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("retrieval", "query2doc", "prompt_sha256"), "wrong", "prompt SHA-256"),
        (("models", "llm_artifact", "sha256"), "wrong", "model fingerprint"),
        (("retrieval", "query2doc", "generation", "temperature"), 0.1, "sampler or seeds"),
        (("models", "query2doc", "name"), "other-model", "served model"),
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
        Query2docGenerationArtifact(settings).load()


def test_paired_artifact_rejects_seed_mismatch(tmp_path: Path) -> None:
    settings, source_manifest = make_source_artifact(tmp_path)
    traces_path = settings.source_run_dir / "traces.jsonl"
    rows = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["retriever_trace"]["seeds"] = [1]
    write_jsonl(traces_path, rows)
    source_manifest["artifact_sha256"]["traces.jsonl"] = file_sha256(traces_path)
    write_json(settings.source_run_dir / "manifest.json", source_manifest)

    with pytest.raises(ValueError, match="call seeds"):
        Query2docGenerationArtifact(settings).load()


def test_missing_paired_artifact_stops_before_generation(tmp_path: Path) -> None:
    settings, _ = make_source_artifact(tmp_path)
    settings = Query2docDenseSettings(
        source_run_dir=tmp_path / "missing",
        query2doc_config=settings.query2doc_config,
        prompt_sha256=settings.prompt_sha256,
        llm_artifact_path=settings.llm_artifact_path,
        llm_artifact_size_bytes=settings.llm_artifact_size_bytes,
        llm_artifact_sha256=settings.llm_artifact_sha256,
    )

    with pytest.raises(FileNotFoundError, match="generation artifact not found"):
        Query2docGenerationArtifact(settings).load()


def test_dense_adapter_makes_no_llm_calls_and_returns_canonical_id_cap(
    tmp_path: Path, monkeypatch
) -> None:
    settings, _ = make_source_artifact(tmp_path)
    store = make_chunks(70)
    dense = FakeDense([chunk.id for chunk in store.chunks])
    retriever = Query2docDenseRetriever(dense, settings)

    def fail_post(*args, **kwargs):
        raise AssertionError("A new LLM call was made")

    monkeypatch.setattr("requests.post", fail_post)
    retriever.initialize()
    result = retriever.retrieve("запрос", 100)

    expected_text = "запрос [SEP] Псевдодокумент для запрос"
    assert dense.encoded == [[expected_text]]
    assert dense.searches[0][1] == 60
    assert result == [chunk.id for chunk in store.chunks[:60]]
    assert len(result) == len(set(result)) == 60
    assert all(store.get_by_id(chunk_id) is not None for chunk_id in result)
    assert "запрос запрос" not in dense.encoded[0][0]
    assert retriever.last_trace["llm_calls"] == 0
    assert retriever.last_trace["source_retrieval_latency_ms"] == 75.0
    assert retriever.last_trace["source_seeds"] == [0]
    assert retriever.last_trace["source_call_identities"][0]["query"] == "запрос"
    assert dense.initializations == 1


def test_registration_shares_dense_jina_without_qrels(benchmark_config) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    target = systems["Query2doc-Dense-Jina"]

    assert "Query2doc-Dense-Jina" in SYSTEM_NAMES
    assert target.dense is systems["Dense-Jina"]
    assert target.dense is systems["HyDE"].dense
    assert target.settings.query2doc_config is systems["Query2doc"].query2doc_config
    assert not hasattr(target.settings, "qrels_path")
    assert not hasattr(target.settings, "coverage_path")


def test_target_only_runner_integration_and_source_manifest(
    benchmark_config, tmp_path: Path
) -> None:
    queries = ("Одинаковый вопрос", "Второй вопрос")
    settings, _ = make_source_artifact(tmp_path, queries)
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    dense = FakeDense([chunk.id for chunk in store.chunks])
    retriever = Query2docDenseRetriever(dense, settings)
    benchmark_config = benchmark_config.model_copy(
        update={
            "query2doc_dense_source_run_dir": settings.source_run_dir,
            "llm_artifact_path": settings.llm_artifact_path,
            "llm_artifact_size_bytes": settings.llm_artifact_size_bytes,
            "llm_artifact_sha256": settings.llm_artifact_sha256,
        }
    )

    destination = run_evaluation(
        benchmark_config,
        system_names=["Query2doc-Dense-Jina"],
        run_dir=tmp_path / "dense_smoke",
        system_registry={"Query2doc-Dense-Jina": retriever},
        reranker=IdentityReranker(),
    )

    predictions = [
        json.loads(line)
        for line in (destination / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(predictions) == 2
    assert all(row["system"] == "Query2doc-Dense-Jina" for row in predictions)
    assert all(len(row["candidate_chunk_ids"]) == len(store.chunks) for row in predictions)
    traces = [
        json.loads(line)
        for line in (destination / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(row["technical_failure"] is None for row in traces)
    assert all(row["retriever_trace"]["llm_calls"] == 0 for row in traces)
    assert all(row["latency_ms"]["retrieval_source"] == 75.0 for row in traces)
    assert all(
        row["latency_ms"]["retrieval"]
        == pytest.approx(
            row["latency_ms"]["retrieval_own"]
            + row["latency_ms"]["retrieval_source"]
        )
        for row in traces
    )
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    dense_manifest = manifest["retrieval"]["query2doc_dense_jina"]
    assert dense_manifest["backend"] == "shared-dense-jina-faiss"
    assert dense_manifest["new_llm_calls"] == 0
    assert dense_manifest["source_generation_artifact"] == {
        "paired_system": "Query2doc",
        "run_dir": str(settings.source_run_dir),
        "query_count": 2,
        "manifest_sha256": file_sha256(settings.source_run_dir / "manifest.json"),
        "traces_sha256": file_sha256(settings.source_run_dir / "traces.jsonl"),
        "config_sha256": file_sha256(settings.source_run_dir / "config.yaml"),
        "prompt_sha256": query2doc_prompt_sha256(),
        "model_artifact_sha256": settings.llm_artifact_sha256,
    }
    assert dense_manifest["generation"]["seed"] == 0
    assert manifest["models"]["llm_artifact"]["sha256"] == settings.llm_artifact_sha256


def test_common_run_reuses_query2doc_generation_without_paired_disk_run(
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
    missing_dir = tmp_path / "missing_paired_query2doc"
    settings = Query2docDenseSettings(
        source_run_dir=missing_dir,
        query2doc_config=disk_settings.query2doc_config,
        prompt_sha256=disk_settings.prompt_sha256,
        llm_artifact_path=disk_settings.llm_artifact_path,
        llm_artifact_size_bytes=disk_settings.llm_artifact_size_bytes,
        llm_artifact_sha256=disk_settings.llm_artifact_sha256,
    )
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    dense = Query2docDenseRetriever(
        FakeDense([chunk.id for chunk in store.chunks]), settings
    )
    benchmark_config = benchmark_config.model_copy(
        update={
            "query2doc_dense_source_run_dir": missing_dir,
            "llm_artifact_path": settings.llm_artifact_path,
            "llm_artifact_size_bytes": settings.llm_artifact_size_bytes,
            "llm_artifact_sha256": settings.llm_artifact_sha256,
        }
    )

    destination = run_evaluation(
        benchmark_config,
        system_names=["Query2doc", "Query2doc-Dense-Jina"],
        run_dir=tmp_path / "in_run_query2doc_dense",
        system_registry={
            "Query2doc": FakeQuery2docSource(source_rows),
            "Query2doc-Dense-Jina": dense,
        },
        reranker=IdentityReranker(),
    )

    traces = [
        json.loads(line)
        for line in (destination / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    source_traces = [row for row in traces if row["system"] == "Query2doc"]
    dense_traces = [row for row in traces if row["system"] == "Query2doc-Dense-Jina"]
    assert len(dense_traces) == 2
    assert all(row["technical_failure"] is None for row in dense_traces)
    for source_row, dense_row in zip(source_traces, dense_traces):
        assert dense_row["latency_ms"]["retrieval_source"] == pytest.approx(
            source_row["latency_ms"]["retrieval"]
        )
        assert dense_row["retriever_trace"]["source_run_mode"] == "in-run"
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    source = manifest["retrieval"]["query2doc_dense_jina"]["source_generation_artifact"]
    assert source["mode"] == "in-run"
    assert source["paired_system"] == "Query2doc"
    assert source["query_count"] == 2
