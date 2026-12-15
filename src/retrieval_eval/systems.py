from __future__ import annotations

import json
import math
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from common.chunk_store import ChunkDatabase
from retrieval_eval.adore import (
    ADOREDocument,
    ADOREJudgeResult,
    ADORERelevanceAssessor,
    ADOREReformulator,
    ADORERound,
    ADORESettings,
    LlamaCppADOREClient,
    build_adore_query,
)
from retrieval_eval.ar1 import AR1Retriever, AR1SearchResult, AR1Settings
from retrieval_eval.ar1_qa import AR1QARetriever, AR1QASettings
from retrieval_eval.config import EvalConfig
from retrieval_eval.csqe import (
    CSQESettings,
    LlamaCppCSQEGenerator,
    build_expanded_query,
    csqe_call_identities,
    csqe_prompt_sha256,
    extract_key_sentences,
    validate_csqe_model_artifact,
)
from retrieval_eval.csqe_dense import CSQEDenseJinaRetriever, CSQEDenseSettings
from retrieval_eval.io import corpus_sha256, write_json
from retrieval_eval.hyde import (
    HyDESettings,
    LlamaCppHyDEGenerator,
    average_hyde_embeddings,
)
from retrieval_eval.mugi import (
    LlamaCppMuGIGenerator,
    MuGISettings,
    integrate_query,
    mugi_call_identities,
    mugi_prompt_sha256,
    validate_mugi_model_artifact,
)
from retrieval_eval.mugi_dense import MuGIDenseJinaRetriever, MuGIDenseSettings
from retrieval_eval.mugi_hybrid import MuGIHybridRRFRetriever, MuGIHybridSettings
from retrieval_eval.query2doc import (
    LlamaCppQuery2docGenerator,
    Query2docSettings,
    expand_query,
    query2doc_prompt_sha256,
)
from retrieval_eval.query2doc_dense import (
    Query2docDenseRetriever,
    Query2docDenseSettings,
)
from retrieval_eval.provenance import LLMScheduler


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
        scheduler: LLMScheduler | None = None,
    ):
        super().__init__(config, store)
        self.query2doc_config = query2doc_config
        self.generator = generator or LlamaCppQuery2docGenerator(
            query2doc_config, scheduler=scheduler
        )
        self.llm_scheduler = getattr(self.generator, "scheduler", scheduler)
        self._trace_local = threading.local()
        self.last_trace = None

    @property
    def last_trace(self):
        return getattr(self._trace_local, "value", None)

    @last_trace.setter
    def last_trace(self, value) -> None:
        self._trace_local.value = value

    @property
    def provenance_records(self) -> list[dict]:
        return list(getattr(self.generator, "provenance_records", []))

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
        self.last_trace = {
            "original_query": query,
            "pseudo_documents": [],
            "call_identities": [
                {
                    "query": query,
                    "step": "generation",
                    "role": "query2doc",
                    "call_index": 0,
                    "retry": 0,
                }
            ],
            "seeds": [self.query2doc_config.seed],
            "llm_calls": 1,
        }
        pseudo_documents = self.generator.generate(query)
        if len(pseudo_documents) != self.query2doc_config.num_pseudo_documents:
            raise ValueError("Query2doc generator returned an unexpected document count")
        expanded_query = expand_query(
            query,
            pseudo_documents,
            self.query2doc_config.query_repetitions,
        )
        self.last_trace.update(
            {"pseudo_documents": list(pseudo_documents), "expanded_query": expanded_query}
        )
        limit = min(top_k, 60)
        hits = self.searcher.search(expanded_query, k=limit)
        return self._rank_hits(hits, limit)


class CSQERetriever(BM25Retriever):
    def __init__(
        self,
        config: BM25Settings,
        csqe_config: CSQESettings,
        store: ChunkDatabase,
        generator=None,
        scheduler: LLMScheduler | None = None,
    ):
        super().__init__(config, store)
        self.csqe_config = csqe_config
        self.generator = generator or LlamaCppCSQEGenerator(
            csqe_config, scheduler=scheduler
        )
        self.llm_scheduler = getattr(self.generator, "scheduler", scheduler)
        self.last_trace = None

    @property
    def provenance_records(self) -> list[dict]:
        return list(getattr(self.generator, "provenance_records", []))

    def initialize(self) -> None:
        validate_csqe_model_artifact(self.csqe_config)
        self._initialize()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
        self.last_trace = {
            "original_query": query,
            "initial_chunk_ids": [],
            "keqe_responses": [],
            "csqe_responses": [],
            "corpus_expansions": [],
            "call_identities": csqe_call_identities(query),
            "seeds": [self.csqe_config.seed, self.csqe_config.seed + 1],
            "llm_calls": 2,
        }
        initial_hits = self.searcher.search(query, k=self.csqe_config.initial_k)
        initial_ids = self._rank_hits(initial_hits, self.csqe_config.initial_k)
        if not initial_ids:
            raise ValueError("CSQE initial retrieval returned no documents")
        self.last_trace["initial_chunk_ids"] = initial_ids
        documents = [self.store.get_by_id(chunk_id).text for chunk_id in initial_ids]
        keqe_responses, csqe_responses = self.generator.generate(query, documents)
        expected_count = self.csqe_config.num_expansions_per_type
        if len(keqe_responses) != expected_count or len(csqe_responses) != expected_count:
            raise ValueError("CSQE generator returned an unexpected expansion count")
        expanded_query = build_expanded_query(query, keqe_responses, csqe_responses)
        self.last_trace.update(
            {
                "keqe_responses": list(keqe_responses),
                "csqe_responses": list(csqe_responses),
                "corpus_expansions": [
                    extract_key_sentences(response) for response in csqe_responses
                ],
                "expanded_query": expanded_query,
            }
        )
        limit = min(top_k, 60)
        hits = self.searcher.search(expanded_query, k=limit)
        return self._rank_hits(hits, limit)


class ADORERetriever(BM25Retriever):
    def __init__(
        self,
        config: BM25Settings,
        adore_config: ADORESettings,
        store: ChunkDatabase,
        client=None,
        reformulator=None,
        assessor=None,
        scheduler: LLMScheduler | None = None,
    ):
        super().__init__(config, store)
        self.adore_config = adore_config
        self.client = client or LlamaCppADOREClient(adore_config, scheduler=scheduler)
        self.llm_scheduler = getattr(self.client, "scheduler", scheduler)
        self.reformulator = reformulator or ADOREReformulator(
            adore_config, self.client
        )
        self.assessor = assessor or ADORERelevanceAssessor(adore_config, self.client)
        self._trace_local = threading.local()
        self.last_trace = None

    @property
    def last_trace(self):
        return getattr(self._trace_local, "value", None)

    @last_trace.setter
    def last_trace(self, value) -> None:
        self._trace_local.value = value

    @property
    def call_records(self) -> list[dict]:
        return list(getattr(self.client, "call_records", []))

    @property
    def provenance_records(self) -> list[dict]:
        return list(getattr(self.client, "provenance_records", []))

    def _search_documents(self, query: str, top_k: int) -> list[ADOREDocument]:
        hits = self.searcher.search(query, k=top_k)
        documents = []
        seen = set()
        for hit in hits:
            chunk_id = str(hit.docid)
            chunk = self.store.get_by_id(chunk_id)
            if chunk is None:
                raise ValueError(f"Lucene returned unknown chunk ID: {chunk_id}")
            score = float(hit.score)
            if not math.isfinite(score):
                raise ValueError(f"Lucene returned non-finite score for {chunk_id}")
            if chunk_id not in seen:
                seen.add(chunk_id)
                documents.append(ADOREDocument(chunk_id, chunk.text, score))
        documents.sort(
            key=lambda document: (
                -document.bm25_score,
                self.positions[document.chunk_id],
            )
        )
        return documents[:top_k]

    def _evidence(
        self,
        rounds: list[ADORERound],
        documents: dict[str, str],
        scores: dict[str, int],
    ) -> tuple[dict[str, str], dict[str, int]]:
        scope = self.adore_config.evidence_scope
        if scope == "all":
            return documents, scores
        if not rounds:
            return {}, {}
        if scope == "previous_round":
            ids = set(rounds[-1].retrieved_doc_ids)
        elif scope == "previous_round_new":
            ids = set(rounds[-1].new_doc_ids)
        else:
            raise ValueError(f"Unknown ADORE evidence_scope: {scope}")
        return (
            {chunk_id: text for chunk_id, text in documents.items() if chunk_id in ids},
            {chunk_id: score for chunk_id, score in scores.items() if chunk_id in ids},
        )

    def _use_completed_round_fallback(
        self,
        rounds: list[ADORERound],
        completed_rankings: list[list[ADOREDocument]],
        failed_round: int,
        failure_stage: str,
        error: Exception,
        top_k: int,
        judge_scores: dict[str, int],
        best_bm25: dict[str, float],
        parse_failed: set[str],
    ) -> list[str]:
        if not rounds:
            raise error
        source = rounds[-1]
        final_documents = completed_rankings[-1][: min(top_k, 60)]
        self.last_trace.update(
            {
                "termination_reason": f"{failure_stage}_failure",
                "judge_scores": judge_scores,
                "judge_parse_failures": sorted(parse_failed),
                "doc_best_bm25": {
                    chunk_id: best_bm25[chunk_id] for chunk_id in judge_scores
                },
                "final_query": source.expanded_query,
                "final_ranking": [
                    {
                        "chunk_id": document.chunk_id,
                        "bm25_score": document.bm25_score,
                    }
                    for document in final_documents
                ],
                "fallback": {
                    "used": True,
                    "reason": f"{failure_stage}_failure",
                    "source_round": source.round_idx,
                    "failed_round": failed_round,
                    "failure_stage": failure_stage,
                    "error_type": type(error).__name__,
                    "message": str(error),
                },
            }
        )
        return [document.chunk_id for document in final_documents]

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
        config = self.adore_config
        rounds: list[ADORERound] = []
        completed_rankings: list[list[ADOREDocument]] = []
        seen_doc_ids: set[str] = set()
        documents: dict[str, str] = {}
        judge_scores: dict[str, int] = {}
        best_bm25: dict[str, float] = {}
        parse_failed: set[str] = set()
        low_new_streak = 0
        termination_reason = None
        self.last_trace = {
            "original_query": query,
            "rounds": [],
            "termination_reason": None,
            "final_query": "",
            "final_ranking": [],
            "bm25_calls": 0,
            "fallback": {"used": False},
        }
        for round_idx in range(1, config.max_rounds + 1):
            try:
                if round_idx == 1:
                    expanded, refs, meta = self.reformulator.reformulate_round1(query)
                else:
                    scope_documents, scope_scores = self._evidence(
                        rounds, documents, judge_scores
                    )
                    expanded, refs, meta = self.reformulator.reformulate_iter(
                        query, scope_documents, scope_scores, round_idx
                    )
            except Exception as error:
                return self._use_completed_round_fallback(
                    rounds,
                    completed_rankings,
                    round_idx,
                    "generation",
                    error,
                    top_k,
                    judge_scores,
                    best_bm25,
                    parse_failed,
                )
            current = ADORERound(
                round_idx=round_idx,
                pseudo_refs=refs,
                expanded_query=expanded,
                reformulator_meta=meta,
            )
            retrieved = self._search_documents(expanded, config.retrieval_depth)
            self.last_trace["bm25_calls"] += 1
            current.retrieved_doc_ids = [document.chunk_id for document in retrieved]
            current.bm25_scores = {
                document.chunk_id: document.bm25_score for document in retrieved
            }
            for document in retrieved:
                best_bm25[document.chunk_id] = max(
                    document.bm25_score,
                    best_bm25.get(document.chunk_id, float("-inf")),
                )
            new_pool = [
                document
                for document in retrieved
                if document.chunk_id not in seen_doc_ids
            ]
            current.n_new_docs_pool = len(new_pool)
            current.duplicate_count = len(retrieved) - len(new_pool)
            new_in_top = [
                document
                for document in retrieved[:10]
                if document.chunk_id not in seen_doc_ids
            ]
            current.new_doc_ids = [document.chunk_id for document in new_in_top]
            docs_to_judge = sorted(
                new_in_top, key=lambda document: document.bm25_score, reverse=True
            )[: config.judge_depth]
            judged = []
            if docs_to_judge:
                try:
                    judged = self.assessor.judge_batch(
                        query, docs_to_judge, round_idx
                    )
                    if len(judged) != len(docs_to_judge) or any(
                        result.chunk_id != document.chunk_id
                        for result, document in zip(judged, docs_to_judge)
                    ):
                        raise ValueError("ADORE judge returned an invalid result sequence")
                except Exception as error:
                    judged = [
                        ADOREJudgeResult(
                            document.chunk_id,
                            None,
                            f"ERROR: {error}",
                            parse_failed=True,
                        )
                        for document in docs_to_judge
                    ]
            failed_judgments = [result for result in judged if result.parse_failed]
            if failed_judgments:
                failed_ids = ",".join(result.chunk_id for result in failed_judgments)
                parse_failed.update(result.chunk_id for result in failed_judgments)
                return self._use_completed_round_fallback(
                    rounds,
                    completed_rankings,
                    round_idx,
                    "parse",
                    RuntimeError(
                        f"ADORE relevance parse failure for chunks: {failed_ids}"
                    ),
                    top_k,
                    judge_scores,
                    best_bm25,
                    parse_failed,
                )
            for document, result in zip(docs_to_judge, judged):
                chunk_id = document.chunk_id
                current.judge_results[chunk_id] = result
                seen_doc_ids.add(chunk_id)
                documents[chunk_id] = document.text
                effective_score = result.score if result.score is not None else 0
                judge_scores[chunk_id] = max(
                    effective_score, judge_scores.get(chunk_id, -1)
                )
                if result.parse_failed:
                    parse_failed.add(chunk_id)
            completed_rankings.append(retrieved)
            rounds.append(current)
            self.last_trace["rounds"] = [item.to_dict() for item in rounds]
            if (
                config.termination_all_score_3
                and current.judge_results
                and all(
                    (result.score or 0) == 3
                    for result in current.judge_results.values()
                )
            ):
                termination_reason = "quality_saturation"
                break
            if config.termination_coverage_saturation:
                low_new_streak = (
                    low_new_streak + 1
                    if len(current.new_doc_ids) < config.saturation_min_new_docs
                    else 0
                )
                if low_new_streak >= config.saturation_consecutive_rounds:
                    termination_reason = "coverage_saturation"
                    break
        if termination_reason is None:
            termination_reason = "round_budget"
        final_query, _ = build_adore_query(
            query, rounds[-1].pseudo_refs, alpha=config.alpha_repeat
        )
        final_documents = self._search_documents(final_query, min(top_k, 60))
        self.last_trace.update(
            {
                "termination_reason": termination_reason,
                "judge_scores": judge_scores,
                "judge_parse_failures": sorted(parse_failed),
                "doc_best_bm25": {
                    chunk_id: best_bm25[chunk_id] for chunk_id in judge_scores
                },
                "final_query": final_query,
                "final_ranking": [
                    {
                        "chunk_id": document.chunk_id,
                        "bm25_score": document.bm25_score,
                    }
                    for document in final_documents
                ],
                "bm25_calls": self.last_trace["bm25_calls"] + 1,
            }
        )
        return [document.chunk_id for document in final_documents]


class MuGIRetriever(BM25Retriever):
    def __init__(
        self,
        config: BM25Settings,
        mugi_config: MuGISettings,
        store: ChunkDatabase,
        generator=None,
        scheduler: LLMScheduler | None = None,
    ):
        super().__init__(config, store)
        self.mugi_config = mugi_config
        self.generator = generator or LlamaCppMuGIGenerator(
            mugi_config, scheduler=scheduler
        )
        self.llm_scheduler = getattr(self.generator, "scheduler", scheduler)
        self.last_trace = None

    @property
    def provenance_records(self) -> list[dict]:
        return list(getattr(self.generator, "provenance_records", []))

    def initialize(self) -> None:
        validate_mugi_model_artifact(self.mugi_config)
        self._initialize()

    def retrieve_with_references(
        self, query: str, pseudo_references: Sequence[str], top_k: int
    ) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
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

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
        self.last_trace = {
            "original_query": query,
            "pseudo_references": [],
            "call_identities": mugi_call_identities(
                query, self.mugi_config.num_pseudo_references
            ),
            "seeds": [
                self.mugi_config.seed + reference_index
                for reference_index in range(self.mugi_config.num_pseudo_references)
            ],
            "llm_calls": self.mugi_config.num_pseudo_references,
        }
        pseudo_references = self.generator.generate(query)
        result = self.retrieve_with_references(query, pseudo_references, top_k)
        self.last_trace.update(
            {
                "pseudo_references": list(pseudo_references),
                "expanded_query": integrate_query(
                    query,
                    pseudo_references,
                    self.mugi_config.repetition_beta,
                ),
            }
        )
        return result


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

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError("Dense-Jina texts must be a sequence of strings")
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Dense-Jina texts must be non-empty strings")
        self._initialize()
        embedding = self.model.encode(
            list(texts),
            task="retrieval",
            prompt_name="query",
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        embedding = np.asarray(embedding, dtype="float32")
        if embedding.shape != (len(texts), self.index.d):
            raise ValueError("Dense-Jina encoder returned an unexpected embedding shape")
        if not np.isfinite(embedding).all():
            raise ValueError("Dense-Jina encoder returned non-finite embeddings")
        return embedding

    def document_embeddings(self, chunk_ids: Sequence[str]) -> np.ndarray:
        if isinstance(chunk_ids, (str, bytes)) or not isinstance(chunk_ids, Sequence):
            raise TypeError("Dense-Jina chunk IDs must be a sequence of strings")
        self._initialize()
        positions = {chunk.id: index for index, chunk in enumerate(self.store.chunks)}
        unknown = [chunk_id for chunk_id in chunk_ids if chunk_id not in positions]
        if unknown:
            raise ValueError(f"Unknown Dense-Jina chunk IDs: {unknown[:5]}")
        if not chunk_ids:
            return np.empty((0, self.index.d), dtype="float32")
        embedding = np.asarray(
            [self.index.reconstruct(positions[chunk_id]) for chunk_id in chunk_ids],
            dtype="float32",
        )
        if embedding.shape != (len(chunk_ids), self.index.d):
            raise ValueError("Dense-Jina document embeddings have an unexpected shape")
        if not np.isfinite(embedding).all():
            raise ValueError("Dense-Jina document embeddings contain non-finite values")
        return embedding

    def search_embedding(self, embedding: np.ndarray, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._initialize()
        embedding = np.asarray(embedding, dtype="float32")
        if embedding.shape != (1, self.index.d) or not np.isfinite(embedding).all():
            raise ValueError("Dense-Jina search embedding has an invalid shape or values")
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

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        embedding = self.encode_queries([query])
        return self.search_embedding(embedding, top_k)


class HyDERetriever:
    def __init__(
        self,
        dense: DenseJinaRetriever,
        hyde_config: HyDESettings,
        generator=None,
        scheduler: LLMScheduler | None = None,
    ):
        self.dense = dense
        self.hyde_config = hyde_config
        self.generator = generator or LlamaCppHyDEGenerator(
            hyde_config, scheduler=scheduler
        )
        self.llm_scheduler = getattr(self.generator, "scheduler", scheduler)
        self.last_trace = None

    @property
    def provenance_records(self) -> list[dict]:
        return list(getattr(self.generator, "provenance_records", []))

    def initialize(self) -> None:
        self.dense.initialize()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        hypothetical_documents = self.generator.generate(query)
        if len(hypothetical_documents) != self.hyde_config.num_hypothetical_documents:
            raise ValueError("HyDE generator returned an unexpected document count")
        self.last_trace = {
            "original_query": query,
            "hypothetical_documents": list(hypothetical_documents),
            "call_identities": [
                {
                    "query": query,
                    "step": "generation",
                    "role": "hyde",
                    "call_index": index,
                    "retry": 0,
                    "chunk_id": None,
                }
                for index in range(len(hypothetical_documents))
            ],
            "seeds": [
                self.hyde_config.seed + index
                for index in range(len(hypothetical_documents))
            ],
            "llm_calls": len(hypothetical_documents),
        }
        embeddings = self.dense.encode_queries([query, *hypothetical_documents])
        hyde_embedding = average_hyde_embeddings(embeddings)
        return self.dense.search_embedding(hyde_embedding, min(top_k, 60))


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

    def retrieve_with_accounting(self, query: str, top_k: int) -> AR1SearchResult:
        bm25_ids = self.bm25.retrieve(query, top_k)
        dense_ids = self.dense.retrieve(query, top_k)
        fused_ids = reciprocal_rank_fusion(
            [bm25_ids, dense_ids], k=self.rrf_k, limit=top_k
        )
        return AR1SearchResult(
            chunk_ids=tuple(fused_ids),
            backend_raw_hits={"bm25": len(bm25_ids), "dense": len(dense_ids)},
        )

    def retrieve(self, query: str, top_k: int) -> list[str]:
        return list(self.retrieve_with_accounting(query, top_k).chunk_ids)


def build_systems(config: EvalConfig, store: ChunkDatabase) -> dict[str, object]:
    llm_scheduler = LLMScheduler(config.llm_max_in_flight)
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
            min_p=config.query2doc_min_p,
            presence_penalty=config.query2doc_presence_penalty,
            repetition_penalty=config.query2doc_repetition_penalty,
            dry_multiplier=config.query2doc_dry_multiplier,
            dry_base=config.query2doc_dry_base,
            dry_allowed_length=config.query2doc_dry_allowed_length,
            seed=config.query2doc_seed + config.base_seed,
            enable_thinking=config.query2doc_enable_thinking,
            reasoning_format=config.query2doc_reasoning_format,
            base_seed=config.base_seed,
        ),
        store,
        scheduler=llm_scheduler,
    )
    csqe = CSQERetriever(
        bm25.config,
        CSQESettings(
            endpoint=config.csqe_endpoint,
            model=config.csqe_model,
            timeout_seconds=config.csqe_timeout_seconds,
            initial_k=config.csqe_initial_k,
            num_expansions_per_type=config.csqe_num_expansions_per_type,
            max_document_tokens=config.csqe_max_document_tokens,
            max_document_characters=config.csqe_max_document_characters,
            max_tokens=config.csqe_max_tokens,
            temperature=config.csqe_temperature,
            top_p=config.csqe_top_p,
            top_k=config.csqe_top_k,
            min_p=config.csqe_min_p,
            presence_penalty=config.csqe_presence_penalty,
            repetition_penalty=config.csqe_repetition_penalty,
            seed=config.csqe_seed + config.base_seed,
            enable_thinking=config.csqe_enable_thinking,
            llm_artifact_path=config.llm_artifact_path,
            llm_artifact_size_bytes=config.llm_artifact_size_bytes,
            llm_artifact_sha256=config.llm_artifact_sha256,
            base_seed=config.base_seed,
        ),
        store,
        scheduler=llm_scheduler,
    )
    adore = ADORERetriever(
        bm25.config,
        ADORESettings(
            endpoint=config.adore_endpoint,
            model=config.adore_model,
            timeout_seconds=config.adore_timeout_seconds,
            max_rounds=config.adore_max_rounds,
            k_pseudo_refs=config.adore_k_pseudo_refs,
            alpha_repeat=config.adore_alpha_repeat,
            retrieval_depth=config.adore_retrieval_depth,
            judge_depth=config.adore_judge_depth,
            evidence_scope=config.adore_evidence_scope,
            termination_all_score_3=config.adore_termination_all_score_3,
            termination_coverage_saturation=config.adore_termination_coverage_saturation,
            saturation_min_new_docs=config.adore_saturation_min_new_docs,
            saturation_consecutive_rounds=config.adore_saturation_consecutive_rounds,
            reformulator_max_tokens=config.adore_reformulator_max_tokens,
            judge_max_tokens=config.adore_judge_max_tokens,
            num_threads=config.adore_num_threads,
            temperature=config.adore_temperature,
            top_p=config.adore_top_p,
            top_k=config.adore_top_k,
            min_p=config.adore_min_p,
            presence_penalty=config.adore_presence_penalty,
            repetition_penalty=config.adore_repetition_penalty,
            enable_thinking=config.adore_enable_thinking,
            base_seed=config.base_seed,
            max_retries=config.adore_max_retries,
        ),
        store,
        scheduler=llm_scheduler,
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
            min_p=config.mugi_min_p,
            presence_penalty=config.mugi_presence_penalty,
            repetition_penalty=config.mugi_repetition_penalty,
            seed=config.mugi_seed + config.base_seed,
            enable_thinking=config.mugi_enable_thinking,
            llm_artifact_path=config.llm_artifact_path,
            llm_artifact_size_bytes=config.llm_artifact_size_bytes,
            llm_artifact_sha256=config.llm_artifact_sha256,
            base_seed=config.base_seed,
        ),
        store,
        scheduler=llm_scheduler,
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
    query2doc_dense = Query2docDenseRetriever(
        dense,
        Query2docDenseSettings(
            source_run_dir=config.query2doc_dense_source_run_dir,
            query2doc_config=query2doc.query2doc_config,
            prompt_sha256=query2doc_prompt_sha256(),
            llm_artifact_path=config.llm_artifact_path,
            llm_artifact_size_bytes=config.llm_artifact_size_bytes,
            llm_artifact_sha256=config.llm_artifact_sha256,
            base_seed=config.base_seed,
        ),
    )
    csqe_dense = CSQEDenseJinaRetriever(
        bm25,
        dense,
        CSQEDenseSettings(
            source_run_dir=config.csqe_dense_source_run_dir,
            csqe_config=csqe.csqe_config,
            prompt_sha256=csqe_prompt_sha256(),
            base_seed=config.base_seed,
        ),
    )
    mugi_dense = MuGIDenseJinaRetriever(
        dense,
        store,
        MuGIDenseSettings(
            source_run_dir=config.mugi_dense_source_run_dir,
            mugi_config=mugi.mugi_config,
            prompt_sha256=mugi_prompt_sha256(),
            calibration_alpha=config.mugi_dense_calibration_alpha,
            reciprocal_k=config.mugi_dense_reciprocal_k,
            base_seed=config.base_seed,
        ),
    )
    mugi_hybrid = MuGIHybridRRFRetriever(
        MuGIHybridSettings(
            bm25_source_run_dir=config.mugi_hybrid_bm25_source_run_dir,
            dense_source_run_dir=config.mugi_hybrid_dense_source_run_dir,
            mugi_config=mugi.mugi_config,
            prompt_sha256=mugi_prompt_sha256(),
            rrf_k=config.rrf_k,
            base_seed=config.base_seed,
        ),
        reciprocal_rank_fusion,
    )
    hyde = HyDERetriever(
        dense,
        HyDESettings(
            endpoint=config.hyde_endpoint,
            model=config.hyde_model,
            timeout_seconds=config.hyde_timeout_seconds,
            num_hypothetical_documents=config.hyde_num_hypothetical_documents,
            max_tokens=config.hyde_max_tokens,
            temperature=config.hyde_temperature,
            top_p=config.hyde_top_p,
            top_k=config.hyde_top_k,
            min_p=config.hyde_min_p,
            presence_penalty=config.hyde_presence_penalty,
            repetition_penalty=config.hyde_repetition_penalty,
            seed=config.hyde_seed + config.base_seed,
            enable_thinking=config.hyde_enable_thinking,
            base_seed=config.base_seed,
        ),
        scheduler=llm_scheduler,
    )
    b1w = B1WRetriever(bm25, dense, config.rrf_k)
    ar1 = AR1Retriever(
        b1w,
        store,
        AR1Settings(
            endpoint=config.ar1_endpoint,
            model=config.ar1_model,
            timeout_seconds=config.ar1_timeout_seconds,
            max_episode_steps=config.ar1_max_episode_steps,
            max_searches=config.ar1_max_searches,
            per_search_depth=config.ar1_per_search_depth,
            backend_raw_hit_budget=config.ar1_backend_raw_hit_budget,
            fused_candidate_budget=config.ar1_fused_candidate_budget,
            max_tokens=config.ar1_max_tokens,
            num_generations=config.ar1_num_generations,
            temperature=config.ar1_temperature,
            top_p=config.ar1_top_p,
            top_k=config.ar1_top_k,
            min_p=config.ar1_min_p,
            presence_penalty=config.ar1_presence_penalty,
            repetition_penalty=config.ar1_repetition_penalty,
            seed=config.ar1_seed + config.base_seed,
            enable_thinking=config.ar1_enable_thinking,
            llm_artifact_path=config.llm_artifact_path,
            llm_artifact_size_bytes=config.llm_artifact_size_bytes,
            llm_artifact_sha256=config.llm_artifact_sha256,
        ),
    )
    ar1_qa = AR1QARetriever(
        b1w,
        store,
        AR1QASettings(
            endpoint=config.ar1_qa_endpoint,
            model=config.ar1_qa_model,
            timeout_seconds=config.ar1_qa_timeout_seconds,
            max_episode_steps=config.ar1_qa_max_episode_steps,
            max_searches=config.ar1_qa_max_searches,
            per_search_depth=config.ar1_qa_per_search_depth,
            backend_raw_hit_budget=config.ar1_qa_backend_raw_hit_budget,
            fused_candidate_budget=config.ar1_qa_fused_candidate_budget,
            max_qa_rounds=config.ar1_qa_max_qa_rounds,
            max_tokens=config.ar1_qa_max_tokens,
            qa_max_tokens=config.ar1_qa_qa_max_tokens,
            num_generations=config.ar1_qa_num_generations,
            temperature=config.ar1_qa_temperature,
            top_p=config.ar1_qa_top_p,
            top_k=config.ar1_qa_top_k,
            min_p=config.ar1_qa_min_p,
            presence_penalty=config.ar1_qa_presence_penalty,
            repetition_penalty=config.ar1_qa_repetition_penalty,
            seed=config.ar1_qa_seed + config.base_seed,
            enable_thinking=config.ar1_qa_enable_thinking,
            llm_artifact_path=config.llm_artifact_path,
            llm_artifact_size_bytes=config.llm_artifact_size_bytes,
            llm_artifact_sha256=config.llm_artifact_sha256,
        ),
    )
    return {
        "BM25": bm25,
        "BM25+RM3": bm25_rm3,
        "Query2doc": query2doc,
        "Query2doc-Dense-Jina": query2doc_dense,
        "CSQE": csqe,
        "CSQE-Dense-Jina": csqe_dense,
        "ADORE": adore,
        "MuGI": mugi,
        "MuGI-Dense-Jina": mugi_dense,
        "MuGI-Hybrid-RRF": mugi_hybrid,
        "Dense-Jina": dense,
        "HyDE": hyde,
        "B1W": b1w,
        "AR-1": ar1,
        "AR-1-QA": ar1_qa,
    }
