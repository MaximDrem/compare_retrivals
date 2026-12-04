import math

import pytest

from retrieval_eval.metrics import macro_metrics, score_ranking


def test_scorer_uses_graded_relevance_and_all_qrels() -> None:
    result = score_ranking(["x", "a"], {"a": 2, "b": 1})
    expected_dcg = 3 / math.log2(3)
    expected_ideal = 3 + 1 / math.log2(3)
    assert result["Final_Recall@60"] == 0.5
    assert result["Recall@10"] == 0.5
    assert result["Hit@10"] == 1.0
    assert result["nDCG@10"] == pytest.approx(expected_dcg / expected_ideal)


def test_scorer_rejects_duplicate_rankings_and_empty_qrels() -> None:
    with pytest.raises(ValueError, match="unique"):
        score_ranking(["a", "a"], {"a": 1})
    with pytest.raises(ValueError, match="without positive"):
        score_ranking(["a"], {})


def test_macro_gives_every_query_equal_weight() -> None:
    first = score_ranking(["a"], {"a": 1, "b": 1})
    second = score_ranking(["c"], {"c": 1})
    result = macro_metrics([first, second])
    assert result["Final_Recall@60"] == 0.75
    assert result["Recall@10"] == 0.75
    assert result["Hit@10"] == 1.0
