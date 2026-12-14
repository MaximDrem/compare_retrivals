from __future__ import annotations

import json
from pathlib import Path

import pytest

from retrieval_eval.dataset import load_benchmark
from retrieval_eval.io import file_sha256
from retrieval_eval.runner import run_evaluation
from retrieval_eval.types import DocumentScore


class FakeRetriever:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []
        self.initializations = 0

    def initialize(self):
        self.initializations += 1

    def retrieve(self, query, top_k):
        self.calls.append((query, top_k))
        return list(self.mapping.get(query, []))


class SourceLatencyRetriever(FakeRetriever):
    def retrieve(self, query, top_k):
        self.last_trace = {"source_retrieval_latency_ms": 1000.0}
        return super().retrieve(query, top_k)


class ReverseReranker:
    def __init__(self):
        self.calls = []
        self.initializations = 0

    def initialize(self):
        self.initializations += 1

    def rerank(self, query, documents):
        self.calls.append((query, tuple(documents)))
        return [
            DocumentScore(index, float(index + 1))
            for index in reversed(range(len(documents)))
        ]


def semantic_metrics(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    value.pop("performance", None)
    for system in value["systems"].values():
        system.pop("latency_ms")
    return value


def test_repeat_macro_scoring_and_qrels_isolation(benchmark_config, tmp_path: Path) -> None:
    benchmark = load_benchmark(benchmark_config)
    assert len(benchmark.groups) == 2
    first = benchmark.groups[0]
    assert first.question_ids == ("q1", "q2")
    assert benchmark.relevance[first.group_id] == {"a": 2, "b": 1}

    retriever = FakeRetriever({first.query: ["a"], "Второй вопрос": ["c"]})
    reranker = ReverseReranker()
    before = file_sha256(benchmark_config.qrels_path)
    first_dir = run_evaluation(
        benchmark_config,
        system_names=["BM25"],
        run_dir=tmp_path / "repeat_a",
        system_registry={"BM25": retriever},
        reranker=reranker,
    )
    second_dir = run_evaluation(
        benchmark_config,
        system_names=["BM25"],
        run_dir=tmp_path / "repeat_b",
        system_registry={"BM25": retriever},
        reranker=reranker,
    )
    assert file_sha256(benchmark_config.qrels_path) == before
    assert (first_dir / "predictions.jsonl").read_bytes() == (second_dir / "predictions.jsonl").read_bytes()
    assert (first_dir / "per_query_metrics.jsonl").read_bytes() == (second_dir / "per_query_metrics.jsonl").read_bytes()
    assert semantic_metrics(first_dir / "metrics.json") == semantic_metrics(second_dir / "metrics.json")
    assert len(retriever.calls) == 4
    assert retriever.initializations == 2
    assert {query for query, _ in retriever.calls} == {first.query, "Второй вопрос"}
    assert len(reranker.calls) == 4
    assert reranker.initializations == 2
    metrics = json.loads((first_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["systems"]["BM25"]["Final_Recall@60"] == 0.75
    assert metrics["systems"]["BM25"]["technical_failures"] == 0
    assert (first_dir / "config.yaml").is_file()
    assert (first_dir / "manifest.json").is_file()


def test_source_retrieval_latency_is_added_once_to_retrieval_and_total(
    benchmark_config, tmp_path: Path
) -> None:
    benchmark = load_benchmark(benchmark_config)
    retriever = SourceLatencyRetriever(
        {benchmark.groups[0].query: ["a"], "Второй вопрос": ["c"]}
    )
    destination = run_evaluation(
        benchmark_config,
        system_names=["BM25"],
        run_dir=tmp_path / "source_latency",
        system_registry={"BM25": retriever},
        reranker=ReverseReranker(),
    )

    traces = [
        json.loads(line)
        for line in (destination / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for row in traces:
        latency = row["latency_ms"]
        assert latency["retrieval_source"] == 1000.0
        assert latency["retrieval"] == pytest.approx(
            latency["retrieval_own"] + latency["retrieval_source"]
        )
        assert latency["total"] >= latency["retrieval"] + latency["rerank"]
    metrics = json.loads((destination / "metrics.json").read_text(encoding="utf-8"))
    latency = metrics["systems"]["BM25"]["latency_ms"]
    assert latency["retrieval_source"]["mean"] == 1000.0
    assert latency["retrieval"]["mean"] == pytest.approx(
        latency["retrieval_own"]["mean"] + latency["retrieval_source"]["mean"]
    )


def test_tqdm_progress_reports_system_and_completed_groups(
    benchmark_config, tmp_path: Path, capsys
) -> None:
    benchmark = load_benchmark(benchmark_config)
    retriever = FakeRetriever({benchmark.groups[0].query: ["a"], "Второй вопрос": ["c"]})
    run_evaluation(
        benchmark_config,
        system_names=["BM25"],
        run_dir=tmp_path / "progress",
        system_registry={"BM25": retriever},
        reranker=ReverseReranker(),
        progress=True,
    )
    captured = capsys.readouterr()
    assert "Systems" in captured.err
    assert "BM25" in captured.err
    assert "2/2" in captured.err


def test_invalid_output_is_a_technical_failure_and_run_continues(benchmark_config, tmp_path: Path) -> None:
    benchmark = load_benchmark(benchmark_config)
    retriever = FakeRetriever({benchmark.groups[0].query: ["a", "a"], "Второй вопрос": ["c"]})
    destination = run_evaluation(
        benchmark_config,
        system_names=["BM25"],
        run_dir=tmp_path / "failure",
        system_registry={"BM25": retriever},
        reranker=ReverseReranker(),
    )
    metrics = json.loads((destination / "metrics.json").read_text(encoding="utf-8"))
    summary = metrics["systems"]["BM25"]
    assert summary["technical_failures"] == 1
    assert summary["technical_failure_rate"] == 0.5
    assert summary["Final_Recall@60"] == 0.5
    traces = [json.loads(line) for line in (destination / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    assert traces[0]["technical_failure"]["stage"] == "retrieval"
    assert traces[0]["output_sizes"] == {"candidate": 2, "accepted_candidate": 0, "final": 0}
    assert traces[1]["technical_failure"] is None


def test_limit_is_applied_to_unique_answerable_groups(benchmark_config) -> None:
    benchmark = load_benchmark(benchmark_config, limit=1)
    assert len(benchmark.groups) == 1
    assert benchmark.groups[0].question_ids == ("q1", "q2")


def test_bm25_rm3_is_registered_and_records_fixed_configuration(
    benchmark_config, tmp_path: Path
) -> None:
    retriever = FakeRetriever({"Одинаковый вопрос": ["a"], "Второй вопрос": ["c"]})
    destination = run_evaluation(
        benchmark_config,
        system_names=["BM25+RM3"],
        run_dir=tmp_path / "rm3",
        system_registry={"BM25+RM3": retriever},
        reranker=ReverseReranker(),
    )

    metrics = json.loads((destination / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert list(metrics["systems"]) == ["BM25+RM3"]
    assert metrics["systems"]["BM25+RM3"]["technical_failures"] == 0
    assert manifest["systems"] == ["BM25+RM3"]
    assert manifest["retrieval"]["rm3"] == {
        "implementation": "pyserini-python",
        "fb_docs": 10,
        "fb_terms": 10,
        "original_query_weight": 0.5,
        "filter_terms": False,
    }
