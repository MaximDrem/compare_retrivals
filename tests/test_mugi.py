from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.chunk_store import ChunkDatabase
from common.models import Chunk
from retrieval_eval.mugi import (
    MUGI_SYSTEM_PROMPT,
    MUGI_USER_PROMPT_TEMPLATE,
    LlamaCppMuGIGenerator,
    MuGISettings,
    build_mugi_messages,
    integrate_query,
    mugi_prompt_sha256,
)
from retrieval_eval.runner import run_evaluation
from retrieval_eval.systems import BM25Settings, MuGIRetriever, build_systems
from retrieval_eval.types import DocumentScore


def make_chunks(count: int) -> list[Chunk]:
    return [
        Chunk(
            id=f"c{index:02d}",
            doc_path=f"c{index:02d}.md",
            title=f"c{index:02d}",
            text=f"Текст {index}",
            token_count=2,
        )
        for index in range(count)
    ]


def test_prompt_is_fixed_russian_domain_adaptation() -> None:
    assert build_mugi_messages("  Когда принят закон?  ") == [
        {"role": "system", "content": MUGI_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Напиши один связный фрагмент нормативного документа на русском языке, "
                "релевантный запросу: «Когда принят закон?». Сохраняй термины и сокращения запроса. "
                "Не выдумывай названия, номера, даты, полномочия и расшифровки сокращений; "
                "если смысл сокращения неизвестен, используй его без расшифровки. "
                "Выведи только текст фрагмента, без вступлений, пояснений и вопросов."
            ),
        },
    ]
    assert MUGI_SYSTEM_PROMPT == (
        "Ты — PassageGenGPT. Пиши краткие, информативные и ясные псевдодокументы "
        "на русском языке для поиска по российским нормативным правовым актам "
        "и документам об управлении национальными проектами."
    )
    assert MUGI_USER_PROMPT_TEMPLATE == (
        "Напиши один связный фрагмент нормативного документа на русском языке, "
        "релевантный запросу: «{query}». Сохраняй термины и сокращения запроса. "
        "Не выдумывай названия, номера, даты, полномочия и расшифровки сокращений; "
        "если смысл сокращения неизвестен, используй его без расшифровки. "
        "Выведи только текст фрагмента, без вступлений, пояснений и вопросов."
    )


def test_llama_cpp_generator_fixes_count_model_and_generation_parameters() -> None:
    calls = []

    def post(url, **kwargs):
        reference_index = len(calls)
        calls.append((url, kwargs))
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "choices": [
                    {"message": {"content": f"  Reference {reference_index}.  "}}
                ]
            },
        )

    settings = MuGISettings()
    references = LlamaCppMuGIGenerator(settings, post=post).generate("Вопрос")

    assert references == [f"Reference {index}." for index in range(5)]
    assert len(calls) == 5
    expected_payload = {
        "model": "qwen36-35b",
        "messages": build_mugi_messages("Вопрос"),
        "n": 1,
        "max_tokens": 2048,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    for reference_index, (url, request) in enumerate(calls):
        assert url == "http://127.0.0.1:8070/v1/chat/completions"
        assert request["timeout"] == 120.0
        assert request["json"] == {
            **expected_payload,
            "seed": reference_index,
        }


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"choices": []}, "unexpected number of choices"),
        (
            {"choices": [{"message": {"content": "  "}}]},
            "no pseudo-reference text",
        ),
    ],
)
def test_llama_cpp_generator_rejects_invalid_responses(payload, message) -> None:
    response = SimpleNamespace(status_code=200, text="", json=lambda: payload)
    generator = LlamaCppMuGIGenerator(
        MuGISettings(), post=lambda *args, **kwargs: response
    )

    with pytest.raises(RuntimeError, match=message):
        generator.generate("Вопрос")


def test_sparse_integration_uses_character_length_and_beta_four() -> None:
    references = ["12345678", "abcdefgh"]

    assert integrate_query("abcd", references, 4) == "abcd 12345678 abcdefgh"
    assert integrate_query("abcd", ["short", "refs"], 4) == "short refs"
    assert integrate_query("  abcd  ", ["  12345678  ", " abcdefgh "], 4) == (
        "abcd 12345678 abcdefgh"
    )


def test_adapter_searches_shared_bm25_with_integrated_query(tmp_path: Path) -> None:
    chunks = make_chunks(3)
    references = ["12345678"] * 5
    retriever = MuGIRetriever(
        BM25Settings(tmp_path / "lucene", 0.9, 0.4),
        MuGISettings(),
        ChunkDatabase(chunks),
        generator=SimpleNamespace(generate=lambda query: references),
    )
    searches = []

    def search(query, k):
        searches.append((query, k))
        return [
            SimpleNamespace(docid="c00", score=2.0),
            SimpleNamespace(docid="c01", score=3.0),
            SimpleNamespace(docid="c00", score=1.0),
        ]

    retriever.searcher = SimpleNamespace(search=search)

    assert retriever.retrieve("запрос", 60) == ["c01", "c00"]
    assert searches == [(integrate_query("запрос", references, 4), 60)]
    assert retriever.last_trace == {
        "original_query": "запрос",
        "pseudo_references": references,
        "call_identities": [
            {
                "query": "запрос",
                "step": "generation",
                "role": "mugi",
                "call_index": index,
                "retry": 0,
            }
            for index in range(5)
        ],
        "seeds": [0, 1, 2, 3, 4],
        "llm_calls": 5,
        "expanded_query": integrate_query("запрос", references, 4),
    }


def test_adapter_returns_at_most_sixty_ranked_ids(tmp_path: Path) -> None:
    chunks = make_chunks(70)
    references = ["pseudo reference"] * 5
    retriever = MuGIRetriever(
        BM25Settings(tmp_path / "unused", 0.9, 0.4),
        MuGISettings(),
        ChunkDatabase(chunks),
        generator=SimpleNamespace(generate=lambda query: references),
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
    assert searches == [(integrate_query("запрос", references, 4), 60)]


def test_adapter_rejects_unexpected_reference_count(tmp_path: Path) -> None:
    retriever = MuGIRetriever(
        BM25Settings(tmp_path / "unused", 0.9, 0.4),
        MuGISettings(),
        ChunkDatabase(make_chunks(1)),
        generator=SimpleNamespace(generate=lambda query: ["only one"]),
    )
    retriever.searcher = SimpleNamespace(search=lambda query, k: [])

    with pytest.raises(ValueError, match="unexpected reference count"):
        retriever.retrieve("запрос", 60)


def test_mugi_uses_shared_index_settings_without_qrels(benchmark_config) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    mugi = systems["MuGI"]

    assert mugi.config is systems["BM25"].config
    assert mugi.config.lucene_index_path == benchmark_config.lucene_index_path
    assert mugi.config.bm25_k1 == benchmark_config.bm25_k1
    assert mugi.config.bm25_b == benchmark_config.bm25_b
    assert mugi.mugi_config.num_pseudo_references == 5
    assert mugi.mugi_config.repetition_beta == 4
    assert not hasattr(mugi.config, "qrels_path")
    assert not hasattr(mugi.mugi_config, "qrels_path")


def test_mugi_target_only_smoke_and_manifest(benchmark_config, tmp_path: Path) -> None:
    class TargetRetriever:
        def retrieve(self, query, top_k):
            assert query == "Одинаковый вопрос"
            assert top_k == 60
            return ["a", "b"]

    class IdentityReranker:
        def rerank(self, query, documents):
            return [DocumentScore(index, float(-index)) for index in range(len(documents))]

    destination = run_evaluation(
        benchmark_config,
        system_names=["MuGI"],
        limit=1,
        run_dir=tmp_path / "mugi_smoke",
        system_registry={"MuGI": TargetRetriever()},
        reranker=IdentityReranker(),
    )

    predictions = [
        json.loads(line)
        for line in (destination / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(predictions) == 1
    assert predictions[0]["system"] == "MuGI"
    assert predictions[0]["candidate_chunk_ids"] == ["a", "b"]
    assert len(predictions[0]["final_chunks"]) <= 60
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["systems"] == ["MuGI"]
    assert manifest["models"]["mugi"] == {
        "name": "qwen36-35b",
        "endpoint": "http://127.0.0.1:8070/v1/chat/completions",
        "timeout_seconds": 120.0,
    }
    assert manifest["retrieval"]["mugi"] == {
        "paper": "https://aclanthology.org/2024.findings-emnlp.103/",
        "prompt_sha256": mugi_prompt_sha256(),
        "prompt_adaptation": "russian-npa-no-assistant-prefix",
        "num_pseudo_references": 5,
        "integration": "adaptive-query-repetition-concatenation",
        "repetition_beta": 4,
        "generation": {
            "n_per_request": 1,
            "seed_strategy": "seed + reference_index",
            "max_tokens": 2048,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "seed": 0,
            "enable_thinking": False,
        },
    }
