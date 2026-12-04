from __future__ import annotations

from pathlib import Path

import pytest

from common.chunk_store import ChunkDatabase
from common.models import Chunk
from retrieval_eval.config import EvalConfig
from retrieval_eval.io import corpus_sha256, file_sha256, write_json, write_jsonl


@pytest.fixture
def benchmark_config(tmp_path: Path) -> EvalConfig:
    chunks = [
        Chunk(
            id=chunk_id,
            doc_path=f"{chunk_id}.md",
            title=f"{chunk_id}.md",
            text=f"Текст {chunk_id}",
            token_count=2,
        )
        for chunk_id in ("a", "b", "c", "x")
    ]
    chunks_path = tmp_path / "chunks.pkl"
    store = ChunkDatabase(chunks)
    store.save(chunks_path)
    questions_path = tmp_path / "questions.jsonl"
    coverage_path = tmp_path / "coverage.jsonl"
    qrels_path = tmp_path / "qrels.jsonl"
    manifest_path = tmp_path / "manifest.json"
    questions = [
        {"question_id": "q1", "query": "Одинаковый вопрос"},
        {"question_id": "q2", "query": "  одинаковый   вопрос "},
        {"question_id": "q3", "query": "Второй вопрос"},
        {"question_id": "q4", "query": "Без ответа"},
    ]
    coverage = [
        {
            "question_id": row["question_id"],
            "question_status": "unanswerable" if row["question_id"] == "q4" else "answerable",
        }
        for row in questions
    ]
    qrels = [
        {"question_id": "q1", "chunk_id": "a", "relevance": 2},
        {"question_id": "q2", "chunk_id": "b", "relevance": 1},
        {"question_id": "q3", "chunk_id": "c", "relevance": 2},
    ]
    write_jsonl(questions_path, questions)
    write_jsonl(coverage_path, coverage)
    write_jsonl(qrels_path, qrels)
    write_json(
        manifest_path,
        {
            "corpus_sha256": corpus_sha256(chunks),
            "questions_sha256": file_sha256(questions_path),
            "coverage_sha256": file_sha256(coverage_path),
            "qrels_sha256": file_sha256(qrels_path),
        },
    )
    faiss_path = tmp_path / "faiss.index"
    faiss_path.write_bytes(b"test-index")
    faiss_meta_path = tmp_path / "faiss.json"
    write_json(faiss_meta_path, {"model": "jinaai/jina-embeddings-v5-text-small", "ntotal": 4, "dim": 2})
    return EvalConfig(
        project_root=tmp_path,
        chunks_path=chunks_path,
        faiss_index_path=faiss_path,
        faiss_meta_path=faiss_meta_path,
        lucene_index_path=tmp_path / "lucene",
        questions_path=questions_path,
        coverage_path=coverage_path,
        qrels_path=qrels_path,
        benchmark_manifest_path=manifest_path,
        output_dir=tmp_path / "runs",
    )
