import pytest

from common.chunk_store import ChunkDatabase
from retrieval_eval.systems import build_systems, reciprocal_rank_fusion


def test_rrf_combines_ranks_and_uses_stable_ties() -> None:
    assert reciprocal_rank_fusion([["a", "b"], ["b", "c"]]) == ["b", "a", "c"]
    assert reciprocal_rank_fusion([["b"], ["a"]]) == ["a", "b"]


def test_rrf_limits_output_and_rejects_duplicates() -> None:
    ranking = [f"c{index:02d}" for index in range(70)]
    assert len(reciprocal_rank_fusion([ranking], limit=60)) == 60
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank_fusion([["a", "a"]])


def test_b1w_shares_reference_retrievers(benchmark_config) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    assert systems["B1W"].bm25 is systems["BM25"]
    assert systems["B1W"].dense is systems["Dense-Jina"]
    assert systems["BM25+RM3"] is not systems["BM25"]
    assert systems["BM25+RM3"].config.lucene_index_path == systems["BM25"].config.lucene_index_path
    assert systems["BM25+RM3"].config.bm25_k1 == systems["BM25"].config.bm25_k1
    assert systems["BM25+RM3"].config.bm25_b == systems["BM25"].config.bm25_b
    assert not hasattr(systems["BM25"].config, "qrels_path")
    assert not hasattr(systems["BM25+RM3"].config, "qrels_path")
    assert not hasattr(systems["Dense-Jina"].config, "qrels_path")
