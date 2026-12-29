import pytest

from retrieval_eval.audit50 import (
    _mean_effects,
    _paired_statistics,
    _relevance,
    _score_independent,
)
from retrieval_eval.metrics import score_ranking
from retrieval_eval.runner import METRIC_NAMES


def test_independent_scorer_matches_primary_formula() -> None:
    relevance = {"a": 2, "b": 1, "c": 2}
    ranking = ["x", "a", "b", "d"]
    actual = _score_independent(ranking, relevance)
    expected = score_ranking(ranking, relevance)
    for metric in METRIC_NAMES:
        assert actual[metric] == pytest.approx(expected[metric], abs=1e-12)


def test_relevance_validation_rejects_missing_and_question_mark() -> None:
    with pytest.raises(Exception, match="Invalid expert relevance"):
        _relevance(None, "expert relevance", "P1")
    with pytest.raises(Exception, match="Invalid expert relevance"):
        _relevance("?", "expert relevance", "P1")
    assert _relevance(None, "old LLM relevance", "P1", optional=True) == 0


def test_old_effects_average_seeds_inside_each_group() -> None:
    rows = []
    for seed in (0, 1, 2):
        for group, delta in (("g0", 1.0), ("g1", -1.0)):
            for system, value in (("ADORE", delta), ("B1W", 0.0)):
                rows.append(
                    {
                        "base_seed": seed,
                        "system": system,
                        "group_id": group,
                        "metrics": {metric: value for metric in METRIC_NAMES},
                    }
                )
    result = _mean_effects(rows, comparisons=(("adore_vs_b1w", "ADORE", "B1W"),))
    assert result["adore_vs_b1w"]["Final_Recall@60"] == 0.0
    assert result["adore_vs_b1w"]["Recall@10"] == 0.0


def test_paired_statistics_supports_actual_scoring_group_count() -> None:
    rows = []
    for seed in (0, 1, 2):
        for group, delta in (("g0", 1.0), ("g1", 0.0)):
            for system, value in (("ADORE", delta), ("B1W", 0.0)):
                rows.append(
                    {
                        "base_seed": seed,
                        "system": system,
                        "group_id": group,
                        "metrics": {metric: value for metric in METRIC_NAMES},
                    }
                )
    result = _paired_statistics(
        rows,
        seed=20261229,
        bootstrap=100,
        permutations=100,
        comparisons=(("adore_vs_b1w", "ADORE", "B1W"),),
    )
    metric = result["comparisons"][0]["metrics"]["Final_Recall@60"]
    assert metric["query_wins"] == 1
    assert metric["query_ties"] == 1
    assert metric["query_losses"] == 0
    assert len(metric["bootstrap_95_ci"]) == 2
