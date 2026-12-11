from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.chunk_store import ChunkDatabase
from common.models import Chunk
from retrieval_eval.query2doc import (
    QUERY2DOC_FEW_SHOT_EXAMPLES,
    QUERY2DOC_INSTRUCTION,
    QUERY2DOC_SYSTEM_PROMPT,
    LlamaCppQuery2docGenerator,
    Query2docSettings,
    build_query2doc_prompt,
    expand_query,
    query2doc_prompt_sha256,
)
from retrieval_eval.runner import run_evaluation
from retrieval_eval.systems import BM25Settings, Query2docRetriever, build_systems
from retrieval_eval.types import DocumentScore


def test_prompt_fixes_four_paper_examples_and_target_query() -> None:
    prompt = build_query2doc_prompt("  Когда принят закон?  ")

    assert prompt.startswith(f"{QUERY2DOC_INSTRUCTION}\n\nQuery: ")
    assert len(QUERY2DOC_FEW_SHOT_EXAMPLES) == 4
    assert prompt.count("Query: ") == 5
    assert prompt.count("Passage:") == 5
    for query, passage in QUERY2DOC_FEW_SHOT_EXAMPLES:
        assert f"Query: {query}\nPassage: {passage}" in prompt
    assert prompt.endswith("Query: Когда принят закон?\nPassage:")
    assert QUERY2DOC_INSTRUCTION == (
        "Напиши связный фрагмент нормативного документа на русском языке, "
        "который мог бы содержать ответ на заданный вопрос."
    )
    assert "Сохраняй исходные сокращения" in QUERY2DOC_SYSTEM_PROMPT
    assert "не выдумывай их расшифровки" in QUERY2DOC_SYSTEM_PROMPT
    assert "однозначный смысл" in QUERY2DOC_SYSTEM_PROMPT
    assert "Query/Passage" in QUERY2DOC_SYSTEM_PROMPT


def test_llama_cpp_generator_fixes_model_and_generation_parameters() -> None:
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "choices": [
                    {
                        "message": {
                            "content": "  Текст псевдодокумента.  ",
                            "reasoning_content": "hidden reasoning",
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    settings = Query2docSettings()
    documents = LlamaCppQuery2docGenerator(settings, post=post).generate("Вопрос")

    assert documents == ["Текст псевдодокумента."]
    assert len(calls) == 1
    url, request = calls[0]
    assert url == "http://127.0.0.1:8070/v1/chat/completions"
    assert request["timeout"] == 120.0
    assert request["json"] == {
        "model": "qwen36-35b",
        "messages": [
            {"role": "system", "content": QUERY2DOC_SYSTEM_PROMPT},
            {"role": "user", "content": build_query2doc_prompt("Вопрос")},
        ],
        "n": 1,
        "max_tokens": 2048,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_penalty": 1.0,
        "dry_multiplier": 0.0,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "seed": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }


def test_llama_cpp_generator_rejects_empty_or_missing_documents() -> None:
    response = SimpleNamespace(
        status_code=200,
        text="",
        json=lambda: {"choices": [{"message": {"content": "  "}}]},
    )
    generator = LlamaCppQuery2docGenerator(
        Query2docSettings(), post=lambda *args, **kwargs: response
    )

    with pytest.raises(RuntimeError, match="no pseudo-document"):
        generator.generate("Вопрос")


def test_truncated_generation_fails_case() -> None:
    response = SimpleNamespace(
        status_code=200,
        text="",
        json=lambda: {
            "choices": [
                {
                    "message": {"content": "Незавершённый текст"},
                    "finish_reason": "length",
                }
            ]
        },
    )
    generator = LlamaCppQuery2docGenerator(
        Query2docSettings(), post=lambda *args, **kwargs: response
    )

    with pytest.raises(RuntimeError, match="truncated"):
        generator.generate("Вопрос")


def test_query_repetition_and_concat_follow_sparse_query2doc() -> None:
    assert expand_query("запрос", ["первый", "второй"], 5) == (
        "запрос запрос запрос запрос запрос первый второй"
    )


def test_adapter_searches_shared_bm25_with_expanded_query(tmp_path: Path) -> None:
    store = ChunkDatabase(
        [
            Chunk(
                id=chunk_id,
                doc_path=f"{chunk_id}.md",
                title=chunk_id,
                text=f"Текст {chunk_id}",
                token_count=2,
            )
            for chunk_id in ("a", "b", "c")
        ]
    )
    generator = SimpleNamespace(generate=lambda query: ["pseudo document"])
    retriever = Query2docRetriever(
        BM25Settings(tmp_path / "lucene", 0.9, 0.4),
        Query2docSettings(),
        store,
        generator=generator,
    )
    searches = []

    def search(query, k):
        searches.append((query, k))
        return [
            SimpleNamespace(docid="a", score=2.0),
            SimpleNamespace(docid="b", score=3.0),
            SimpleNamespace(docid="a", score=1.0),
        ]

    retriever.searcher = SimpleNamespace(search=search)

    assert retriever.retrieve("запрос", 60) == ["b", "a"]
    assert searches == [
        ("запрос запрос запрос запрос запрос pseudo document", 60)
    ]
    assert retriever.last_trace == {
        "original_query": "запрос",
        "pseudo_documents": ["pseudo document"],
        "call_identities": [
            {
                "query": "запрос",
                "step": "generation",
                "role": "query2doc",
                "call_index": 0,
                "retry": 0,
            }
        ],
        "seeds": [0],
        "llm_calls": 1,
        "expanded_query": "запрос запрос запрос запрос запрос pseudo document",
    }


def test_adapter_returns_at_most_sixty_ranked_ids(tmp_path: Path) -> None:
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
    retriever = Query2docRetriever(
        BM25Settings(tmp_path / "unused", 0.9, 0.4),
        Query2docSettings(),
        ChunkDatabase(chunks),
        generator=SimpleNamespace(generate=lambda query: ["pseudo"]),
    )
    hits = [
        SimpleNamespace(docid=chunk.id, score=float(70 - index))
        for index, chunk in enumerate(chunks)
    ]
    searches = []

    def search(query, k):
        searches.append((query, k))
        return hits

    retriever.searcher = SimpleNamespace(search=search)

    assert retriever.retrieve("запрос", 100) == [chunk.id for chunk in chunks[:60]]
    assert searches == [("запрос запрос запрос запрос запрос pseudo", 60)]


def test_query2doc_uses_shared_index_settings_without_qrels(benchmark_config) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    query2doc = systems["Query2doc"]

    assert query2doc.config is systems["BM25"].config
    assert query2doc.config.lucene_index_path == benchmark_config.lucene_index_path
    assert query2doc.config.bm25_k1 == benchmark_config.bm25_k1
    assert query2doc.config.bm25_b == benchmark_config.bm25_b
    assert not hasattr(query2doc.config, "qrels_path")
    assert not hasattr(query2doc.query2doc_config, "qrels_path")


def test_query2doc_target_only_smoke_and_manifest(
    benchmark_config, tmp_path: Path
) -> None:
    class TargetRetriever:
        def retrieve(self, query, top_k):
            assert query == "Одинаковый вопрос"
            assert top_k == 60
            return ["a", "b"]

    class IdentityReranker:
        def rerank(self, query, documents):
            return [DocumentScore(index, float(-index)) for index in range(len(documents))]

    benchmark_config = benchmark_config.model_copy(update={
        "llm_artifact_path": "/models/fixed.gguf",
        "llm_artifact_size_bytes": 123,
        "llm_artifact_sha256": "abc123",
    })
    destination = run_evaluation(
        benchmark_config,
        system_names=["Query2doc"],
        limit=1,
        run_dir=tmp_path / "query2doc_smoke",
        system_registry={"Query2doc": TargetRetriever()},
        reranker=IdentityReranker(),
    )

    predictions = [
        json.loads(line)
        for line in (destination / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(predictions) == 1
    assert predictions[0]["system"] == "Query2doc"
    assert predictions[0]["candidate_chunk_ids"] == ["a", "b"]
    assert len(predictions[0]["final_chunks"]) <= 60
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["systems"] == ["Query2doc"]
    assert manifest["models"]["llm_artifact"] == {
        "path": "/models/fixed.gguf",
        "size_bytes": 123,
        "sha256": "abc123",
    }
    assert manifest["models"]["query2doc"] == {
        "name": "qwen36-35b",
        "endpoint": "http://127.0.0.1:8070/v1/chat/completions",
        "timeout_seconds": 120.0,
    }
    assert manifest["retrieval"]["query2doc"] == {
        "paper": "https://aclanthology.org/2023.emnlp-main.585/",
        "few_shot_source": (
            "Wang et al. (2023), Table 11; four fixed MS-MARCO training examples"
        ),
        "few_shot_count": 4,
        "prompt_sha256": query2doc_prompt_sha256(),
        "num_pseudo_documents": 1,
        "query_repetitions": 5,
        "generation": {
            "max_tokens": 2048,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "dry_multiplier": 0.0,
            "dry_base": 1.75,
            "dry_allowed_length": 2,
            "seed": 0,
            "enable_thinking": False,
            "reasoning_format": "deepseek",
        },
    }
