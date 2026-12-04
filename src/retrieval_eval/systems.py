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


@dataclass(frozen=True)
class BM25Settings:
    lucene_index_path: Path
    bm25_k1: float
    bm25_b: float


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
        self.searcher = searcher

    def initialize(self) -> None:
        self._initialize()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
        hits = self.searcher.search(query, k=top_k)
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
        "Dense-Jina": dense,
        "B1W": B1WRetriever(bm25, dense, config.rrf_k),
    }
