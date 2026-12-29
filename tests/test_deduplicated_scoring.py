from pathlib import Path

import pytest

from retrieval_eval.dataset import load_benchmark
from retrieval_eval.deduplicated_scoring import (
    _load_llm_call_counts,
    deduplicate_query,
    score_deduplicated_run,
    write_deduplicated_report,
)
from retrieval_eval.io import write_jsonl
from retrieval_eval.runner import run_evaluation
from retrieval_eval.types import DocumentScore, QueryGroup


class Retriever:
    def retrieve(self, query, top_k):
        return ["a", "b", "c"]


class Reranker:
    def rerank(self, query, documents):
        return [DocumentScore(index, float(len(documents) - index)) for index in range(len(documents))]


def test_deduplicate_query_merges_punctuation_variants() -> None:
    assert deduplicate_query("Что такое прокси-показатель?") == "что такое прокси показатель"
    assert deduplicate_query("Что такое проект") == deduplicate_query("Что такое проект?")


def test_direct_scoring_uses_raw_representative_metrics_and_latency(
    benchmark_config, tmp_path: Path
) -> None:
    benchmark = load_benchmark(benchmark_config)
    source = run_evaluation(
        benchmark_config,
        system_names=["BM25"],
        run_dir=tmp_path / "source",
        system_registry={"BM25": Retriever()},
        reranker=Reranker(),
    )
    first, second = benchmark.groups
    groups = [
        {
            "group": QueryGroup(
                "deduplicated group", first.query, first.question_ids + second.question_ids
            ),
            "representative_current_group_id": first.group_id,
            "current_group_ids": [first.group_id, second.group_id],
            "qrels_equal_across_current_groups": False,
            "current_qrel_counts": {
                first.group_id: len(benchmark.relevance[first.group_id]),
                second.group_id: len(benchmark.relevance[second.group_id]),
            },
            "union_relevance": {
                **benchmark.relevance[first.group_id],
                **benchmark.relevance[second.group_id],
            },
        }
    ]
    before = {path.name for path in tmp_path.iterdir()}
    result = score_deduplicated_run(source, groups)
    assert {path.name for path in tmp_path.iterdir()} == before
    assert result["query_groups"] == 1
    assert result["source_query_groups"] == 2
    assert result["system_summaries"]["BM25"]["metrics"]["Final_Recall@60"] == 1.0
    row = result["per_query"][0]
    assert row["group_id"] == "deduplicated group"
    assert row["source_current_group_id"] == first.group_id
    assert row["metrics"]["Final_Recall@60"] == 1.0
    assert row["latency_ms"]["total"] > 0
    assert row["calls"]["llm_calls"] == 0


def test_llm_provenance_is_counted_by_query_and_retry(tmp_path: Path) -> None:
    run_dir = tmp_path / "source"
    run_dir.mkdir()
    predictions = {
        ("ADORE", "g1"): {"query": "q1"},
        ("ADORE", "g2"): {"query": "q2"},
    }
    rows = [
        {
            "system": "ADORE",
            "base_seed": 0,
            "call_identity": {"query": "q1", "retry": 0},
        },
        {
            "system": "ADORE",
            "base_seed": 0,
            "call_identity": {"query": "q1", "retry": 1},
        },
        {
            "system": "ADORE",
            "base_seed": 0,
            "call_identity": {"query": "q2", "retry": 0},
        },
    ]
    write_jsonl(run_dir / "llm_calls.jsonl", rows)
    counts, retries, total = _load_llm_call_counts(
        run_dir, predictions, ["ADORE"], 0, expected_total=3
    )
    assert total == 3
    assert counts["ADORE", "g1"] == 2
    assert counts["ADORE", "g2"] == 1
    assert retries["ADORE", "g1"] == {"0": 1, "1": 1}
    with pytest.raises(ValueError, match="count mismatch"):
        _load_llm_call_counts(run_dir, predictions, ["ADORE"], 0, expected_total=4)


def test_single_file_report_never_creates_parent_or_overwrites(tmp_path: Path) -> None:
    output = tmp_path / "deduplicated.json"
    write_deduplicated_report(output, {"schema_version": 1})
    assert output.is_file()
    assert not list(tmp_path.glob("deduplicated/**/*"))
    with pytest.raises(FileExistsError):
        write_deduplicated_report(output, {})
    with pytest.raises(FileNotFoundError):
        write_deduplicated_report(tmp_path / "new-directory" / "report.json", {})
