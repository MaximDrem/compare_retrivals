from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace

from common.chunk_store import ChunkDatabase
from common.models import Chunk
from retrieval_eval.io import corpus_sha256, write_json
from retrieval_eval.systems import BM25RM3Retriever, RM3Settings


class FakeIndexReader:
    def get_term_counts(self, term, analyzer=None):
        assert analyzer is None
        return 0, 1


class FakeSearcher:
    def __init__(self, path):
        self.path = path
        self.num_docs = 4
        self.index_reader = FakeIndexReader()
        self.calls = []

    def set_analyzer(self, analyzer):
        self.calls.append(("set_analyzer", analyzer))

    def set_bm25(self, k1, b):
        self.calls.append(("set_bm25", k1, b))

    def search(self, query, k):
        self.calls.append(("search", query, k))
        if query == "expanded":
            return [
                SimpleNamespace(docid="b", score=3.0),
                SimpleNamespace(docid="a", score=2.0),
            ]
        return [
            SimpleNamespace(docid="a", score=2.0),
            SimpleNamespace(docid="c", score=1.0),
        ]


def install_fake_pyserini(monkeypatch, searcher):
    languages = []
    rm3_instances = []

    class FakeAnalyzer:
        def __init__(self, analyzer):
            self.analyzer = analyzer

        def compute_document_vector(self, text):
            return dict(Counter(text.casefold().split()))

    class FakeRM3Reranker:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.analyzer = None
            self.call = None
            rm3_instances.append(self)

        def __call__(self, **kwargs):
            self.call = kwargs
            return "expanded"

    def get_lucene_analyzer(language):
        languages.append(language)
        return ("analyzer", language)

    pyserini = ModuleType("pyserini")
    pyserini.__path__ = []
    analysis = ModuleType("pyserini.analysis")
    analysis.Analyzer = FakeAnalyzer
    analysis.get_lucene_analyzer = get_lucene_analyzer
    search = ModuleType("pyserini.search")
    search.__path__ = []
    lucene = ModuleType("pyserini.search.lucene")
    lucene.__path__ = []
    lucene.LuceneSearcher = lambda path: searcher
    rerank = ModuleType("pyserini.search.lucene.rerank")
    rerank.__path__ = []
    rm3_module = ModuleType("pyserini.search.lucene.rerank.rm3_reranker")
    rm3_module.RM3Reranker = FakeRM3Reranker
    modules = {
        "pyserini": pyserini,
        "pyserini.analysis": analysis,
        "pyserini.search": search,
        "pyserini.search.lucene": lucene,
        "pyserini.search.lucene.rerank": rerank,
        "pyserini.search.lucene.rerank.rm3_reranker": rm3_module,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return languages, rm3_instances


def test_rm3_uses_shared_bm25_configuration_and_two_lucene_searches(
    benchmark_config, monkeypatch
) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    benchmark_config.lucene_index_path.mkdir()
    write_json(
        benchmark_config.lucene_index_path / "retrieval_eval.json",
        {
            "analyzer": "org.apache.lucene.analysis.ru.RussianAnalyzer",
            "corpus_sha256": corpus_sha256(store.chunks),
        },
    )
    searcher = FakeSearcher(str(benchmark_config.lucene_index_path))
    languages, rm3_instances = install_fake_pyserini(monkeypatch, searcher)
    settings = RM3Settings(
        benchmark_config.lucene_index_path,
        benchmark_config.bm25_k1,
        benchmark_config.bm25_b,
        benchmark_config.rm3_fb_docs,
        benchmark_config.rm3_fb_terms,
        benchmark_config.rm3_original_query_weight,
        benchmark_config.rm3_filter_terms,
    )
    retriever = BM25RM3Retriever(settings, store)

    assert retriever.retrieve("запрос", 60) == ["b", "a"]
    assert languages == ["ru", "ru"]
    assert searcher.calls[:2] == [
        ("set_analyzer", ("analyzer", "ru")),
        ("set_bm25", 0.9, 0.4),
    ]
    assert searcher.calls[2:] == [
        ("search", "запрос", 10),
        ("search", "expanded", 60),
    ]
    rm3 = rm3_instances[0]
    assert rm3.kwargs == {
        "fb_docs": 10,
        "fb_terms": 10,
        "original_query_weight": 0.5,
    }
    assert rm3.analyzer is retriever.analyzer
    assert rm3.call == {
        "query": "запрос",
        "rel_vectors": [{"текст": 1}, {"текст": 1}],
        "document_scores": [2.0, 1.0],
    }


def test_rm3_returns_at_most_sixty_ranked_ids(tmp_path: Path) -> None:
    chunks = [
        Chunk(
            id=f"c{index:02d}",
            doc_path=f"c{index:02d}.md",
            title=f"c{index:02d}",
            text=f"Текст {index}",
            token_count=2,
        )
        for index in range(70)
    ]
    settings = RM3Settings(tmp_path / "unused", 0.9, 0.4, 10, 10, 0.5, False)
    retriever = BM25RM3Retriever(settings, ChunkDatabase(chunks))
    final_hits = [
        SimpleNamespace(docid=chunk.id, score=float(70 - index))
        for index, chunk in enumerate(chunks)
    ]
    calls = []

    def search(query, k):
        calls.append((query, k))
        return [] if query == "запрос" else final_hits

    retriever.searcher = SimpleNamespace(search=search)
    retriever.rm3 = lambda **kwargs: "expanded"

    result = retriever.retrieve("запрос", 100)

    assert result == [chunk.id for chunk in chunks[:60]]
    assert calls == [("запрос", 10), ("expanded", 60)]
