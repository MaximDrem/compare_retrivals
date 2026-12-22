import json
from pathlib import Path

from retrieval_eval.dataset import load_benchmark
from retrieval_eval.legacy_grouping import legacy_normalize_query, rescore_legacy_run
from retrieval_eval.runner import run_evaluation
from retrieval_eval.types import DocumentScore, QueryGroup


class Retriever:
    def retrieve(self, query, top_k):
        return ["a", "b", "c"]


class Reranker:
    def rerank(self, query, documents):
        return [DocumentScore(index, float(len(documents) - index)) for index in range(len(documents))]


def test_legacy_normalization_restores_punctuation_merging() -> None:
    assert legacy_normalize_query("Что такое прокси-показатель?") == (
        "что такое прокси показатель"
    )
    assert legacy_normalize_query("Что такое проект") == legacy_normalize_query(
        "Что такое проект?"
    )


def test_saved_representative_is_rescored_against_union_qrels_without_llm_calls(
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
    legacy = [
        {
            "group": QueryGroup(
                "legacy group", first.query, (first.question_ids + second.question_ids)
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
    output = rescore_legacy_run(source, tmp_path / "legacy", legacy)
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["evaluation"]["query_groups"] == 1
    assert metrics["derived_scoring"]["new_llm_calls"] == 0
    assert metrics["systems"]["BM25"]["Final_Recall@60"] == 1.0
    prediction = json.loads((output / "predictions.jsonl").read_text().splitlines()[0])
    assert prediction["group_id"] == "legacy group"
    assert prediction["source_current_group_id"] == first.group_id
    assert len(prediction["final_chunks"]) == 3
