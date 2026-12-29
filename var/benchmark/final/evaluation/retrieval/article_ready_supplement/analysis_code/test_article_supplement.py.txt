import pytest

from retrieval_eval.article_supplement import (
    PRIMARY_RRF_K,
    RRF_GRID,
    RRF_POOL_CONTROLS,
    RerankerInvariantError,
    _date_from_name,
    _source_format,
    round_robin_mugi_first,
    score_pre_post,
    top30_plus_top30,
)
from retrieval_eval.systems import reciprocal_rank_fusion


def test_pre_post_analysis_preserves_candidate_recall() -> None:
    relevance = {"a": 2, "b": 1}
    result = score_pre_post(["a", "c", "b"], ["c", "a", "b"], relevance)
    assert result["pre"]["Final_Recall@60"] == result["post"]["Final_Recall@60"] == 1.0
    assert result["pre"]["Recall@10"] == result["post"]["Recall@10"] == 1.0


def test_pre_post_analysis_rejects_candidate_set_change() -> None:
    with pytest.raises(RerankerInvariantError, match="changed the candidate set"):
        score_pre_post(["a", "b"], ["a", "c"], {"a": 2})


def test_rrf_grid_keeps_primary_configuration_and_canonical_ties() -> None:
    assert RRF_GRID == (0, 10, 20, 40, 60, 80, 100)
    assert PRIMARY_RRF_K == 60
    assert reciprocal_rank_fusion([["b", "a"], ["a", "b"]], k=60, limit=60) == ["a", "b"]
    assert reciprocal_rank_fusion([["a", "b"], ["c", "d"]], k=0, limit=3) == ["a", "c", "b"]


def test_pool_controls_are_deterministic_unique_and_capped() -> None:
    assert RRF_POOL_CONTROLS == ("top30_plus_top30", "round_robin_mugi_first")
    assert top30_plus_top30(["a", "b"], ["b", "c", "a"]) == ["a", "b", "c"]
    assert round_robin_mugi_first(["a", "b", "c"], ["b", "d", "e"], limit=5) == [
        "a", "b", "d", "c", "e",
    ]
    mugi = [f"m{index}" for index in range(60)]
    dense = [f"d{index}" for index in range(60)]
    assert len(top30_plus_top30(mugi, dense)) == 60
    assert len(round_robin_mugi_first(mugi, dense)) == 60
    assert len(set(round_robin_mugi_first(mugi, dense))) == 60


def test_top30_control_does_not_fill_beyond_branch_depth() -> None:
    result = top30_plus_top30(
        [f"m{index}" for index in range(40)],
        [f"m{index}" for index in range(40)],
    )
    assert len(result) == 30


def test_source_format_uses_only_actual_extensions() -> None:
    assert _source_format("Документ от 31.07.1998 (ред. 28.12.2025).docx") == "docx"
    assert _source_format("Документ.docx.pdf") == "docx.pdf"
    assert _source_format("Документ.xlsx") == "xlsx"


def test_filename_dates_are_conservative_and_revision_aware() -> None:
    assert _date_from_name("Документ от 01.02.2020 (ред. от 03.04.2025).docx") == (
        "2025-04-03",
        "2020-02-01",
    )
    assert _date_from_name("Приказ № 1 13 июня 2024 г.docx") == (
        "not_in_filename",
        "2024-06-13",
    )
    assert _date_from_name("Документ 0702.2025.docx") == (
        "not_in_filename",
        "not_in_filename",
    )
