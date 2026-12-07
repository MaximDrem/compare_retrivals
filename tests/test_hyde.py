from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from common.chunk_store import ChunkDatabase
from common.models import Chunk
from retrieval_eval.hyde import (
    HYDE_SYSTEM_PROMPT,
    HYDE_USER_PROMPT_TEMPLATE,
    HyDESettings,
    LlamaCppHyDEGenerator,
    average_hyde_embeddings,
    build_hyde_messages,
    hyde_prompt_sha256,
)
from retrieval_eval.runner import run_evaluation
from retrieval_eval.systems import DenseJinaRetriever, DenseSettings, HyDERetriever, build_systems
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


class FakeJinaModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return np.asarray([[1.0, 0.0]] + [[0.0, 1.0]] * (len(texts) - 1))


class FakeFaissIndex:
    def __init__(self, size: int):
        self.ntotal = size
        self.d = 2
        self.calls = []

    def search(self, embedding, k):
        self.calls.append((embedding.copy(), k))
        indices = np.arange(k, dtype="int64").reshape(1, k)
        scores = np.arange(k, 0, -1, dtype="float32").reshape(1, k)
        return scores, indices


def make_dense(tmp_path: Path, count: int = 70) -> DenseJinaRetriever:
    dense = DenseJinaRetriever(
        DenseSettings(
            tmp_path / "unused.faiss",
            tmp_path / "unused.json",
            "jinaai/jina-embeddings-v5-text-small",
            None,
            "cpu",
            True,
        ),
        ChunkDatabase(make_chunks(count)),
    )
    dense.index = FakeFaissIndex(count)
    dense.model = FakeJinaModel()
    return dense


def test_prompt_is_fixed_russian_domain_adaptation() -> None:
    assert build_hyde_messages("  Когда принят закон?  ") == [
        {"role": "system", "content": HYDE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Напиши один связный фрагмент нормативного документа на русском языке, "
                "который мог бы содержать ответ на вопрос: «Когда принят закон?». "
                "Сохраняй термины, названия, номера, даты и сокращения запроса. "
                "Выведи только текст гипотетического фрагмента, без вступлений и пояснений."
            ),
        },
    ]
    assert "только на русском языке" in HYDE_SYSTEM_PROMPT
    assert HYDE_USER_PROMPT_TEMPLATE.count("{query}") == 1


def test_llama_cpp_generator_fixes_eight_documents_and_generation_parameters() -> None:
    calls = []

    def post(url, **kwargs):
        document_index = len(calls)
        calls.append((url, kwargs))
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "choices": [
                    {
                        "message": {
                            "content": f"  Гипотетический документ {document_index}.  ",
                            "reasoning_content": "hidden reasoning",
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    settings = HyDESettings()
    documents = LlamaCppHyDEGenerator(settings, post=post).generate("Вопрос")

    assert documents == [f"Гипотетический документ {index}." for index in range(8)]
    assert len(calls) == 8
    expected_payload = {
        "model": "qwen36-35b",
        "messages": build_hyde_messages("Вопрос"),
        "n": 1,
        "max_tokens": 512,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    for document_index, (url, request) in enumerate(calls):
        assert url == "http://127.0.0.1:8070/v1/chat/completions"
        assert request["timeout"] == 120.0
        assert request["json"] == {
            **expected_payload,
            "seed": document_index,
        }


@pytest.mark.parametrize(
    "choices, message",
    [
        ([], "unexpected number of choices"),
        (
            [{"message": {"content": "  "}, "finish_reason": "stop"}],
            "no hypothetical document text",
        ),
        (
            [
                {"message": {"content": "Незавершённый текст"}, "finish_reason": "length"}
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
    generator = LlamaCppHyDEGenerator(
        HyDESettings(), post=lambda *args, **kwargs: response
    )

    with pytest.raises(RuntimeError, match=message):
        generator.generate("Вопрос")


def test_aggregation_is_arithmetic_mean_without_post_normalization() -> None:
    result = average_hyde_embeddings(
        np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype="float32")
    )

    np.testing.assert_allclose(result, np.asarray([[2 / 3, 2 / 3]]))
    assert np.linalg.norm(result[0]) != pytest.approx(1.0)


@pytest.mark.parametrize(
    "embeddings",
    [np.asarray([]), np.asarray([1.0, 2.0]), np.asarray([[np.nan, 0.0]])],
)
def test_aggregation_rejects_invalid_embeddings(embeddings) -> None:
    with pytest.raises(ValueError, match="HyDE embeddings"):
        average_hyde_embeddings(embeddings)


def test_adapter_encodes_query_and_eight_documents_with_shared_dense_jina(
    tmp_path: Path,
) -> None:
    dense = make_dense(tmp_path)
    documents = [f"Гипотеза {index}" for index in range(8)]
    retriever = HyDERetriever(
        dense,
        HyDESettings(),
        generator=SimpleNamespace(generate=lambda query: documents),
    )

    assert retriever.retrieve("запрос", 100) == [f"c{index:02d}" for index in range(60)]
    assert len(dense.model.calls) == 1
    texts, parameters = dense.model.calls[0]
    assert texts == ["запрос", *documents]
    assert parameters == {
        "task": "retrieval",
        "prompt_name": "query",
        "show_progress_bar": False,
        "convert_to_numpy": True,
        "normalize_embeddings": True,
    }
    assert len(dense.index.calls) == 1
    embedding, k = dense.index.calls[0]
    np.testing.assert_allclose(embedding, np.asarray([[1 / 9, 8 / 9]]))
    assert k == 60


def test_adapter_rejects_unexpected_document_count(tmp_path: Path) -> None:
    dense = make_dense(tmp_path, 1)
    retriever = HyDERetriever(
        dense,
        HyDESettings(),
        generator=SimpleNamespace(generate=lambda query: ["only one"]),
    )

    with pytest.raises(ValueError, match="unexpected document count"):
        retriever.retrieve("запрос", 60)
    assert dense.model.calls == []
    assert dense.index.calls == []


def test_hyde_shares_dense_jina_and_faiss_settings_without_qrels(benchmark_config) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    hyde = systems["HyDE"]

    assert hyde.dense is systems["Dense-Jina"]
    assert hyde.dense is systems["B1W"].dense
    assert hyde.dense.config is systems["Dense-Jina"].config
    assert hyde.dense.config.faiss_index_path == benchmark_config.faiss_index_path
    assert hyde.hyde_config.num_hypothetical_documents == 8
    assert not hasattr(hyde.dense.config, "qrels_path")
    assert not hasattr(hyde.hyde_config, "qrels_path")


def test_hyde_target_only_smoke_and_manifest(benchmark_config, tmp_path: Path) -> None:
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
        system_names=["HyDE"],
        limit=1,
        run_dir=tmp_path / "hyde_smoke",
        system_registry={"HyDE": TargetRetriever()},
        reranker=IdentityReranker(),
    )

    predictions = [
        json.loads(line)
        for line in (destination / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(predictions) == 1
    assert predictions[0]["system"] == "HyDE"
    assert predictions[0]["candidate_chunk_ids"] == ["a", "b"]
    assert len(predictions[0]["final_chunks"]) <= 60
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["systems"] == ["HyDE"]
    assert manifest["models"]["hyde"] == {
        "name": "qwen36-35b",
        "endpoint": "http://127.0.0.1:8070/v1/chat/completions",
        "timeout_seconds": 120.0,
    }
    assert manifest["retrieval"]["hyde"] == {
        "paper": "https://aclanthology.org/2023.acl-long.99/",
        "code": "https://github.com/texttron/hyde",
        "prompt_sha256": hyde_prompt_sha256(),
        "prompt_adaptation": "russian-npa-zero-shot",
        "num_hypothetical_documents": 8,
        "embedding_aggregation": "mean-of-query-and-hypothetical-document-embeddings",
        "include_query_embedding": True,
        "post_aggregation_normalization": False,
        "encoder_prompt": "query",
        "generation": {
            "request_count": 8,
            "n_per_request": 1,
            "seed_strategy": "seed + document_index",
            "max_tokens": 512,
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
