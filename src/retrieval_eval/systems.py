from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from common.chunk_store import ChunkDatabase
from retrieval_eval.config import EvalConfig
from retrieval_eval.io import corpus_sha256, write_json
from retrieval_eval.mugi import (
    LlamaCppMuGIGenerator,
    MuGISettings,
    integrate_query,
)
from retrieval_eval.query2doc import (
    LlamaCppQuery2docGenerator,
    Query2docSettings,
    expand_query,
)


@dataclass(frozen=True)
class BM25Settings:
    lucene_index_path: Path
    bm25_k1: float
    bm25_b: float


@dataclass(frozen=True)
class RM3Settings(BM25Settings):
    fb_docs: int
    fb_terms: int
    original_query_weight: float
    filter_terms: bool


@dataclass(frozen=True)
class DenseSettings:
    faiss_index_path: Path
    faiss_meta_path: Path
    dense_model: str
    dense_revision: str | None
    dense_device: str
    local_files_only: bool


class BM25Retriever:
    def __init__(self, config: BM25Settings, store: ChunkDatabase):
        self.config = config
        self.store = store
        self.positions = {chunk.id: index for index, chunk in enumerate(store.chunks)}
        self.searcher = None

    def _build_index(self) -> None:
        if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
            raise RuntimeError("Pyserini/Lucene requires JDK 21; java was not found")
        from pyserini.index.lucene import LuceneIndexer

        target = self.config.lucene_index_path
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing Lucene path: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.building")
        if temporary.exists():
            raise FileExistsError(f"Incomplete Lucene build already exists: {temporary}")
        indexer = None
        try:
            indexer = LuceneIndexer(
                args=["-index", str(temporary), "-language", "ru"], threads=1
            )
            documents = [
                {"id": chunk.id, "contents": chunk.text}
                for chunk in self.store.chunks
            ]
            for start in range(0, len(documents), 128):
                indexer.add_batch_dict(documents[start : start + 128])
            indexer.close()
            indexer = None
            write_json(
                temporary / "retrieval_eval.json",
                {
                    "schema_version": 1,
                    "analyzer": "org.apache.lucene.analysis.ru.RussianAnalyzer",
                    "chunk_count": len(self.store.chunks),
                    "corpus_sha256": corpus_sha256(self.store.chunks),
                },
            )
            temporary.rename(target)
        except Exception:
            if indexer is not None:
                indexer.close()
            if temporary.exists():
                shutil.rmtree(temporary)
            raise

    def _initialize(self) -> None:
        if self.searcher is not None:
            return
        if not self.config.lucene_index_path.exists():
            self._build_index()
        from pyserini.analysis import get_lucene_analyzer
        from pyserini.search.lucene import LuceneSearcher

        searcher = LuceneSearcher(str(self.config.lucene_index_path))
        metadata_path = self.config.lucene_index_path / "retrieval_eval.json"
        if not metadata_path.is_file():
            raise ValueError(f"Lucene index has no retrieval_eval.json: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_hash = corpus_sha256(self.store.chunks)
        if metadata.get("corpus_sha256") != expected_hash:
            raise ValueError("Lucene index does not match the loaded chunk store")
        if metadata.get("analyzer") != "org.apache.lucene.analysis.ru.RussianAnalyzer":
            raise ValueError("Lucene index was not built with RussianAnalyzer")
        if searcher.num_docs != len(self.store.chunks):
            raise ValueError("Lucene index size does not match the chunk store")
        searcher.set_analyzer(get_lucene_analyzer(language="ru"))
        searcher.set_bm25(self.config.bm25_k1, self.config.bm25_b)
        self._configure_searcher(searcher)
        self.searcher = searcher

    def _configure_searcher(self, searcher) -> None:
        pass

    def initialize(self) -> None:
        self._initialize()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
        hits = self.searcher.search(query, k=top_k)
        return self._rank_hits(hits, top_k)

    def _rank_hits(self, hits, top_k: int) -> list[str]:
        ordered = []
        seen = set()
        for hit in hits:
            chunk_id = str(hit.docid)
            score = float(hit.score)
            if chunk_id not in self.positions:
                raise ValueError(f"Lucene returned unknown chunk ID: {chunk_id}")
            if not math.isfinite(score):
                raise ValueError(f"Lucene returned non-finite score for {chunk_id}")
            if chunk_id not in seen:
                seen.add(chunk_id)
                ordered.append((chunk_id, score))
        ordered.sort(key=lambda item: (-item[1], self.positions[item[0]]))
        return [chunk_id for chunk_id, _ in ordered[:top_k]]


class BM25RM3Retriever(BM25Retriever):
    def _configure_searcher(self, searcher) -> None:
        from pyserini.analysis import Analyzer, get_lucene_analyzer
        from pyserini.search.lucene.rerank.rm3_reranker import RM3Reranker

        self.analyzer = Analyzer(get_lucene_analyzer(language="ru"))
        self.rm3 = RM3Reranker(
            fb_docs=self.config.fb_docs,
            fb_terms=self.config.fb_terms,
            original_query_weight=self.config.original_query_weight,
        )
        self.rm3.analyzer = self.analyzer

    def _document_vector(self, chunk_id: str) -> dict[str, int]:
        chunk = self.store.get_by_id(chunk_id)
        if chunk is None:
            raise ValueError(f"Lucene returned unknown chunk ID: {chunk_id}")
        vector = self.analyzer.compute_document_vector(chunk.text)
        filtered = {}
        for term, frequency in vector.items():
            if self.config.filter_terms and not term.isalnum():
                continue
            document_frequency, _ = self.searcher.index_reader.get_term_counts(
                term, analyzer=None
            )
            if (
                2 <= len(term) <= 20
                and document_frequency / self.searcher.num_docs <= 0.1
            ):
                filtered[term] = frequency
        return filtered

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
        limit = min(top_k, 60)
        feedback_hits = self.searcher.search(query, k=self.config.fb_docs)
        document_scores = [float(hit.score) for hit in feedback_hits]
        if any(not math.isfinite(score) for score in document_scores):
            raise ValueError("Lucene returned non-finite BM25 feedback score")
        expanded_query = self.rm3(
            query=query,
            rel_vectors=[
                self._document_vector(str(hit.docid)) for hit in feedback_hits
            ],
            document_scores=document_scores,
        )
        hits = self.searcher.search(expanded_query, k=limit)
        return self._rank_hits(hits, limit)


class Query2docRetriever(BM25Retriever):
    def __init__(
        self,
        config: BM25Settings,
        query2doc_config: Query2docSettings,
        store: ChunkDatabase,
        generator=None,
    ):
        super().__init__(config, store)
        self.query2doc_config = query2doc_config
        self.generator = generator or LlamaCppQuery2docGenerator(query2doc_config)

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
        pseudo_documents = self.generator.generate(query)
        if len(pseudo_documents) != self.query2doc_config.num_pseudo_documents:
            raise ValueError("Query2doc generator returned an unexpected document count")
        expanded_query = expand_query(
            query,
            pseudo_documents,
            self.query2doc_config.query_repetitions,
        )
        limit = min(top_k, 60)
        hits = self.searcher.search(expanded_query, k=limit)
        return self._rank_hits(hits, limit)


class MuGIRetriever(BM25Retriever):
    def __init__(
        self,
        config: BM25Settings,
        mugi_config: MuGISettings,
        store: ChunkDatabase,
        generator=None,
    ):
        super().__init__(config, store)
        self.mugi_config = mugi_config
        self.generator = generator or LlamaCppMuGIGenerator(mugi_config)

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
        pseudo_references = self.generator.generate(query)
        if len(pseudo_references) != self.mugi_config.num_pseudo_references:
            raise ValueError("MuGI generator returned an unexpected reference count")
        expanded_query = integrate_query(
            query,
            pseudo_references,
            self.mugi_config.repetition_beta,
        )
        limit = min(top_k, 60)
        hits = self.searcher.search(expanded_query, k=limit)
        return self._rank_hits(hits, limit)


class DenseJinaRetriever:
    def __init__(self, config: DenseSettings, store: ChunkDatabase):
        self.config = config
        self.store = store
        self.index = None
        self.model = None

    def _initialize(self) -> None:
        if self.index is not None:
            return
        import faiss
        from sentence_transformers import SentenceTransformer

        metadata = json.loads(self.config.faiss_meta_path.read_text(encoding="utf-8"))
        if metadata.get("model") != self.config.dense_model:
            raise ValueError("FAISS model metadata does not match dense_model")
        index = faiss.read_index(str(self.config.faiss_index_path))
        if index.ntotal != len(self.store.chunks) or index.ntotal != metadata.get("ntotal"):
            raise ValueError("FAISS index size does not match the chunk store")
        if index.d != metadata.get("dim"):
            raise ValueError("FAISS dimension does not match its metadata")
        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("Dense-Jina requires a FAISS inner-product index")
        if metadata.get("model_revision") not in (None, self.config.dense_revision):
            raise ValueError("FAISS model revision does not match dense_revision")
        if metadata.get("corpus_sha256") not in (None, corpus_sha256(self.store.chunks)):
            raise ValueError("FAISS corpus hash does not match the chunk store")
        model = SentenceTransformer(
            self.config.dense_model,
            revision=self.config.dense_revision,
            device=self.config.dense_device,
            trust_remote_code=True,
            local_files_only=self.config.local_files_only,
        )
        model.eval()
        self.index = index
        self.model = model

    def initialize(self) -> None:
        self._initialize()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
        embedding = self.model.encode(
            [query],
            task="retrieval",
            prompt_name="query",
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        embedding = np.asarray(embedding, dtype="float32")
        scores, indices = self.index.search(embedding, min(top_k, self.index.ntotal))
        ordered = []
        for index, score in zip(indices[0], scores[0]):
            index = int(index)
            score = float(score)
            if index < 0:
                continue
            if index >= len(self.store.chunks):
                raise ValueError(f"FAISS returned out-of-range position: {index}")
            if not math.isfinite(score):
                raise ValueError(f"FAISS returned non-finite score at position {index}")
            ordered.append((index, score))
        ordered.sort(key=lambda item: (-item[1], item[0]))
        return [self.store.chunks[index].id for index, _ in ordered[:top_k]]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60, limit: int = 60
) -> list[str]:
    if k < 0 or limit < 1:
        raise ValueError("RRF requires k >= 0 and limit >= 1")
    scores: dict[str, float] = {}
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise ValueError("RRF input contains duplicate chunk IDs")
        for rank, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return ordered[:limit]


class B1WRetriever:
    def __init__(self, bm25: BM25Retriever, dense: DenseJinaRetriever, rrf_k: int = 60):
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k

    def initialize(self) -> None:
        self.bm25.initialize()
        self.dense.initialize()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        bm25_ids = self.bm25.retrieve(query, top_k)
        dense_ids = self.dense.retrieve(query, top_k)
        return reciprocal_rank_fusion(
            [bm25_ids, dense_ids], k=self.rrf_k, limit=top_k
        )


def build_systems(config: EvalConfig, store: ChunkDatabase) -> dict[str, object]:
    bm25 = BM25Retriever(
        BM25Settings(config.lucene_index_path, config.bm25_k1, config.bm25_b), store
    )
    bm25_rm3 = BM25RM3Retriever(
        RM3Settings(
            config.lucene_index_path,
            config.bm25_k1,
            config.bm25_b,
            config.rm3_fb_docs,
            config.rm3_fb_terms,
            config.rm3_original_query_weight,
            config.rm3_filter_terms,
        ),
        store,
    )
    query2doc = Query2docRetriever(
        bm25.config,
        Query2docSettings(
            endpoint=config.query2doc_endpoint,
            model=config.query2doc_model,
            timeout_seconds=config.query2doc_timeout_seconds,
            num_pseudo_documents=config.query2doc_num_pseudo_documents,
            query_repetitions=config.query2doc_query_repetitions,
            max_tokens=config.query2doc_max_tokens,
            temperature=config.query2doc_temperature,
            top_p=config.query2doc_top_p,
            top_k=config.query2doc_top_k,
            presence_penalty=config.query2doc_presence_penalty,
            dry_multiplier=config.query2doc_dry_multiplier,
            dry_base=config.query2doc_dry_base,
            dry_allowed_length=config.query2doc_dry_allowed_length,
            seed=config.query2doc_seed,
            enable_thinking=config.query2doc_enable_thinking,
            reasoning_format=config.query2doc_reasoning_format,
        ),
        store,
    )
    mugi = MuGIRetriever(
        bm25.config,
        MuGISettings(
            endpoint=config.mugi_endpoint,
            model=config.mugi_model,
            timeout_seconds=config.mugi_timeout_seconds,
            num_pseudo_references=config.mugi_num_pseudo_references,
            repetition_beta=config.mugi_repetition_beta,
            max_tokens=config.mugi_max_tokens,
            temperature=config.mugi_temperature,
            top_p=config.mugi_top_p,
            top_k=config.mugi_top_k,
            presence_penalty=config.mugi_presence_penalty,
            seed=config.mugi_seed,
            enable_thinking=config.mugi_enable_thinking,
        ),
        store,
    )
    dense = DenseJinaRetriever(
        DenseSettings(
            config.faiss_index_path,
            config.faiss_meta_path,
            config.dense_model,
            config.dense_revision,
            config.dense_device,
            config.local_files_only,
        ),
        store,
    )
    return {
        "BM25": bm25,
        "BM25+RM3": bm25_rm3,
        "Query2doc": query2doc,
        "MuGI": mugi,
        "Dense-Jina": dense,
        "B1W": B1WRetriever(bm25, dense, config.rrf_k),
    }
