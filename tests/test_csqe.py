from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.chunk_store import ChunkDatabase
from common.models import Chunk
from retrieval_eval.csqe import (
    CSQE_EXAMPLE_ASSISTANT_PROMPT,
    CSQE_EXAMPLE_USER_PROMPT,
    CSQE_INSTRUCTION,
    CSQE_ONE_SHOT_SOURCE,
    CSQE_SYSTEM_PROMPT,
    KEQE_SYSTEM_PROMPT,
    CSQESettings,
    LlamaCppCSQEGenerator,
    build_csqe_messages,
    build_expanded_query,
    build_keqe_messages,
    csqe_call_identities,
    csqe_prompt_sha256,
    extract_key_sentences,
    truncate_document,
)
from retrieval_eval.runner import SYSTEM_NAMES, run_evaluation
from retrieval_eval.systems import BM25Settings, CSQERetriever, build_systems
from retrieval_eval.types import DocumentScore


def make_chunks(count: int) -> list[Chunk]:
    return [
        Chunk(
            id=f"c{index:02d}",
            doc_path=f"c{index:02d}.md",
            title=f"c{index:02d}",
            text=f"Текст документа {index}",
            token_count=3,
        )
        for index in range(count)
    ]


def test_prompts_keep_original_keqe_and_one_shot_csqe_structure() -> None:
    assert build_keqe_messages("  Когда принят закон?  ") == [
        {"role": "system", "content": "Ты — полезный помощник."},
        {
            "role": "user",
            "content": (
                "Напиши связный фрагмент текста, который отвечает на вопрос.\n"
                "Вопрос: Когда принят закон?\n"
                "Фрагмент:"
            ),
        },
    ]
    messages = build_csqe_messages(
        "  Когда принят закон?  ", ["Первый документ.", "Второй документ."]
    )

    assert messages == [
        {"role": "system", "content": CSQE_SYSTEM_PROMPT},
        {"role": "user", "content": CSQE_EXAMPLE_USER_PROMPT},
        {"role": "assistant", "content": CSQE_EXAMPLE_ASSISTANT_PROMPT},
        {
            "role": "user",
            "content": (
                'Запрос: "Когда принят закон?"\n'
                "Найденные документы:\n"
                "1. Первый документ.\n"
                "2. Второй документ.\n\n"
                f"{CSQE_INSTRUCTION}"
            ),
        },
    ]
    assert "почему некоторые акулы теплокровные" in CSQE_EXAMPLE_USER_PROMPT
    assert CSQE_EXAMPLE_ASSISTANT_PROMPT.count("Документ ") == 3
    assert "Отвечай только на русском языке" in CSQE_SYSTEM_PROMPT
    assert "Не добавляй рассуждения" in CSQE_SYSTEM_PROMPT
    assert "Цитируй дословно" in CSQE_SYSTEM_PROMPT
    assert "TREC DL19" in CSQE_ONE_SHOT_SOURCE
    assert len(csqe_prompt_sha256()) == 64


def test_document_truncation_uses_token_and_character_limits() -> None:
    text = " ".join(f"слово{index}" for index in range(130))

    truncated = truncate_document(text)
    assert len(truncated.split()) == 128
    assert truncated.startswith("слово0 слово1")
    assert "слово128" not in truncated
    assert len(truncate_document("я" * 1300)) == 1280


def test_llama_cpp_generator_fixes_two_stages_and_sampling_parameters() -> None:
    calls = []

    def post(url, **kwargs):
        stage = len(calls)
        calls.append((url, kwargs))
        contents = (
            ["  Первый ответ.  ", "Второй ответ."]
            if stage == 0
            else ['Document 1:\n"Первое предложение."', 'Document 2:\n"Второе предложение."']
        )
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "choices": [
                    {
                        "message": {
                            "content": content,
                            "reasoning_content": "hidden reasoning",
                        },
                        "finish_reason": "stop",
                    }
                    for content in contents
                ]
            },
        )

    settings = CSQESettings()
    documents = ["Найденный документ."]
    keqe, csqe = LlamaCppCSQEGenerator(settings, post=post).generate(
        "Вопрос", documents
    )

    assert keqe == ["Первый ответ.", "Второй ответ."]
    assert csqe == [
        'Document 1:\n"Первое предложение."',
        'Document 2:\n"Второе предложение."',
    ]
    assert len(calls) == 2
    expected_messages = [
        build_keqe_messages("Вопрос"),
        build_csqe_messages("Вопрос", documents),
    ]
    for stage, (url, request) in enumerate(calls):
        assert url == "http://127.0.0.1:8070/v1/chat/completions"
        assert request["timeout"] == 120.0
        assert request["json"] == {
            "model": "qwen36-35b",
            "messages": expected_messages[stage],
            "n": 2,
            "max_tokens": 4096,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repeat_penalty": 1.0,
            "seed": stage,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }


@pytest.mark.parametrize(
    "choices, message",
    [
        ([], "unexpected choice count"),
        (
            [
                {"message": {"content": "Ответ"}, "finish_reason": "stop"},
                {"message": {"content": "Ответ"}, "finish_reason": "stop"},
                {"message": {"content": "Ответ"}, "finish_reason": "stop"},
            ],
            "unexpected choice count",
        ),
        (
            [
                {"message": {"content": "  "}, "finish_reason": "stop"},
                {"message": {"content": "Ответ"}, "finish_reason": "stop"},
            ],
            "no generation text",
        ),
        (
            [
                {"message": {"content": "Обрезано"}, "finish_reason": "length"},
                {"message": {"content": "Ответ"}, "finish_reason": "stop"},
            ],
            "truncated",
        ),
    ],
)
def test_llama_cpp_generator_rejects_invalid_responses(choices, message) -> None:
    response = SimpleNamespace(
        status_code=200,
        text="",
        json=lambda: {"choices": choices},
    )
    generator = LlamaCppCSQEGenerator(
        CSQESettings(), post=lambda *args, **kwargs: response
    )

    with pytest.raises(RuntimeError, match=message):
        generator.generate("Вопрос", ["Документ"])


def test_query_expansion_extracts_quoted_corpus_sentences_and_repeats_query() -> None:
    response = 'Document 1:\n"Первое предложение."\n"Второе предложение."'
    assert extract_key_sentences(response) == "Первое предложение. Второе предложение."

    expanded = build_expanded_query(
        "Запрос",
        ["Первый ОТВЕТ", "Второй ответ"],
        ['"Корпус ОДИН."', 'Document 2:\n"Корпус два."'],
    )
    assert expanded == (
        "запрос\nзапрос\nпервый ответ\nвторой ответ\n"
        "корпус один.\nкорпус два."
    )


def test_adapter_runs_initial_then_final_shared_bm25_retrieval(tmp_path: Path) -> None:
    chunks = make_chunks(12)
    generator_calls = []

    def generate(query, documents):
        generator_calls.append((query, documents))
        return ["KEQE ONE", "KEQE TWO"], ['"CORPUS ONE"', '"CORPUS TWO"']

    retriever = CSQERetriever(
        BM25Settings(tmp_path / "lucene", 0.9, 0.4),
        CSQESettings(),
        ChunkDatabase(chunks),
        generator=SimpleNamespace(generate=generate),
    )
    searches = []

    def search(query, k):
        searches.append((query, k))
        if len(searches) == 1:
            return [
                SimpleNamespace(docid=chunk.id, score=float(100 - index))
                for index, chunk in enumerate(chunks)
            ]
        return [
            SimpleNamespace(docid="c00", score=2.0),
            SimpleNamespace(docid="c01", score=3.0),
            SimpleNamespace(docid="c00", score=1.0),
        ]

    retriever.searcher = SimpleNamespace(search=search)

    assert retriever.retrieve("Запрос", 60) == ["c01", "c00"]
    assert generator_calls == [
        ("Запрос", [chunk.text for chunk in chunks[:10]])
    ]
    expected_query = build_expanded_query(
        "Запрос", ["KEQE ONE", "KEQE TWO"], ['"CORPUS ONE"', '"CORPUS TWO"']
    )
    assert searches == [("Запрос", 10), (expected_query, 60)]
    assert retriever.last_trace == {
        "original_query": "Запрос",
        "initial_chunk_ids": [chunk.id for chunk in chunks[:10]],
        "keqe_responses": ["KEQE ONE", "KEQE TWO"],
        "csqe_responses": ['"CORPUS ONE"', '"CORPUS TWO"'],
        "corpus_expansions": ["CORPUS ONE", "CORPUS TWO"],
        "call_identities": csqe_call_identities("Запрос"),
        "seeds": [0, 1],
        "llm_calls": 2,
        "expanded_query": expected_query,
    }


def test_adapter_returns_at_most_sixty_ranked_ids(tmp_path: Path) -> None:
    chunks = make_chunks(70)
    retriever = CSQERetriever(
        BM25Settings(tmp_path / "unused", 0.9, 0.4),
        CSQESettings(),
        ChunkDatabase(chunks),
        generator=SimpleNamespace(
            generate=lambda query, documents: (
                ["first", "second"],
                ['"corpus first"', '"corpus second"'],
            )
        ),
    )
    searches = []

    def search(query, k):
        searches.append((query, k))
        if len(searches) == 1:
            return [SimpleNamespace(docid="c00", score=1.0)]
        return [
            SimpleNamespace(docid=chunk.id, score=float(70 - index))
            for index, chunk in enumerate(chunks)
        ]

    retriever.searcher = SimpleNamespace(search=search)

    assert retriever.retrieve("запрос", 100) == [chunk.id for chunk in chunks[:60]]
    assert searches[0] == ("запрос", 10)
    assert searches[1][1] == 60


def test_adapter_fails_when_initial_bm25_has_no_feedback_documents(tmp_path: Path) -> None:
    retriever = CSQERetriever(
        BM25Settings(tmp_path / "unused", 0.9, 0.4),
        CSQESettings(),
        ChunkDatabase(make_chunks(1)),
        generator=SimpleNamespace(
            generate=lambda query, documents: pytest.fail("generator must not be called")
        ),
    )
    retriever.searcher = SimpleNamespace(search=lambda query, k: [])

    with pytest.raises(ValueError, match="initial retrieval returned no documents"):
        retriever.retrieve("запрос", 60)


def test_csqe_uses_shared_index_settings_without_qrels(benchmark_config) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    csqe = systems["CSQE"]

    assert csqe.config is systems["BM25"].config
    assert csqe.config.lucene_index_path == benchmark_config.lucene_index_path
    assert csqe.config.bm25_k1 == benchmark_config.bm25_k1
    assert csqe.config.bm25_b == benchmark_config.bm25_b
    assert csqe.csqe_config.initial_k == 10
    assert csqe.csqe_config.num_expansions_per_type == 2
    assert not hasattr(csqe.config, "qrels_path")
    assert not hasattr(csqe.csqe_config, "qrels_path")


def test_csqe_systems_are_registered() -> None:
    assert "CSQE" in SYSTEM_NAMES
    assert "CSQE-Dense-Jina" in SYSTEM_NAMES
    assert sum(name.startswith("CSQE") for name in SYSTEM_NAMES) == 2


def test_csqe_target_only_smoke_and_manifest(benchmark_config, tmp_path: Path) -> None:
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
        system_names=["CSQE"],
        limit=1,
        run_dir=tmp_path / "csqe_smoke",
        system_registry={"CSQE": TargetRetriever()},
        reranker=IdentityReranker(),
    )

    predictions = [
        json.loads(line)
        for line in (destination / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(predictions) == 1
    assert predictions[0]["system"] == "CSQE"
    assert predictions[0]["candidate_chunk_ids"] == ["a", "b"]
    assert len(predictions[0]["final_chunks"]) <= 60
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["systems"] == ["CSQE"]
    assert manifest["models"]["csqe"] == {
        "name": "qwen36-35b",
        "endpoint": "http://127.0.0.1:8070/v1/chat/completions",
        "timeout_seconds": 120.0,
    }
    assert manifest["retrieval"]["csqe"] == {
        "paper": "https://aclanthology.org/2024.eacl-short.34/",
        "code": "https://github.com/Yibin-Lei/CSQE",
        "reproduction_status": "adaptation-not-exact-reproduction",
        "prompt_sha256": csqe_prompt_sha256(),
        "one_shot_source": CSQE_ONE_SHOT_SOURCE,
        "prompt_adaptation": "russian-translation-russian-only-verbatim-extraction",
        "initial_retrieval": {
            "backend": "shared-lucene-bm25",
            "depth": 10,
            "document_tokenizer": "spacy-blank-ru",
            "max_document_tokens": 128,
            "max_document_characters": 1280,
            "qrels_used": False,
        },
        "expansion": {
            "keqe_generations": 2,
            "corpus_generations": 2,
            "query_repetitions": 2,
            "key_sentence_extraction": "double-quoted-spans-joined-with-spaces",
            "combination": "query-repetitions-keqe-and-corpus-sentences",
            "lowercase": True,
        },
        "final_backend": "shared-lucene-bm25",
        "adaptations": [
            "GPT-3.5-Turbo-0301 replaced by configured local LLM via llama.cpp",
            "temperature changed from 1.0 to 0.7 and fixed llama.cpp sampling parameters added",
            "English spaCy tokenizer replaced by Russian tokenizer",
            "prompts and one-shot translated to Russian with Russian-only verbatim output instructions",
            "shared RussianAnalyzer BM25 and common 60-ID reranking pipeline",
        ],
        "generation": {
            "request_count": 2,
            "n_per_request": 2,
            "seed_strategy": "seed for KEQE; seed + 1 for corpus extraction",
            "max_tokens": 4096,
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
