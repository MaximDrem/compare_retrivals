from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.chunk_store import ChunkDatabase
from common.models import Chunk
from retrieval_eval.adore import (
    ADORE_ITERATIVE_USER_PROMPT_TEMPLATE,
    ADORE_JUDGE_USER_PROMPT_TEMPLATE,
    ADORE_PROMPT_CONFIGURATION,
    ADOREDocument,
    ADOREJudgeResult,
    ADORERelevanceAssessor,
    ADOREReformulator,
    ADORESettings,
    LlamaCppADOREClient,
    adore_call_seed,
    adore_prompt_manifest,
    adore_prompt_sha256,
    build_adore_iterative_messages,
    build_adore_judge_messages,
    build_adore_query,
    build_adore_zero_shot_messages,
    parse_adore_score,
)
from retrieval_eval.runner import SYSTEM_NAMES, run_evaluation
from retrieval_eval.systems import ADORERetriever, BM25Settings, build_systems
from retrieval_eval.types import DocumentScore


def make_chunks(count: int = 12) -> list[Chunk]:
    return [
        Chunk(
            id=f"c{index:02d}",
            doc_path=f"c{index:02d}.md",
            title=f"c{index:02d}",
            text=f"Raw chunk {index}.\nФЗ № 282-ФЗ; исходный текст.",
            token_count=8,
        )
        for index in range(count)
    ]


def make_retriever(
    tmp_path: Path,
    reformulator,
    assessor,
    chunks: list[Chunk] | None = None,
    **settings_updates,
) -> ADORERetriever:
    settings = ADORESettings(
        k_pseudo_refs=1,
        num_threads=1,
        retrieval_depth=10,
        **settings_updates,
    )
    return ADORERetriever(
        BM25Settings(tmp_path / "unused", 0.9, 0.4),
        settings,
        ChunkDatabase(chunks or make_chunks()),
        reformulator=reformulator,
        assessor=assessor,
    )


class FakeReformulator:
    def __init__(self):
        self.round1_calls = []
        self.iter_calls = []

    def reformulate_round1(self, query):
        self.round1_calls.append(query)
        refs = ["Первичный русский фрагмент."]
        expanded, meta = build_adore_query(query, refs)
        return expanded, refs, {"mode": "zero_shot", "expansion": meta}

    def reformulate_iter(self, query, documents, judge_scores, round_idx):
        self.iter_calls.append((query, dict(documents), dict(judge_scores)))
        refs = [f"Уточнение {len(self.iter_calls)} на русском языке."]
        expanded, meta = build_adore_query(query, refs)
        return expanded, refs, {"mode": "feedback_conditioned", "expansion": meta}


class FakeAssessor:
    def __init__(self, batches):
        self.batches = list(batches)
        self.calls = []

    def judge_batch(self, query, documents, round_idx):
        self.calls.append((query, [document.chunk_id for document in documents]))
        if not documents:
            return []
        scores = self.batches.pop(0)
        return [
            ADOREJudgeResult(document.chunk_id, score, f"##final score: {score}")
            for document, score in zip(documents, scores)
        ]


def test_russian_prompts_preserve_reference_labels_schema_and_hashes() -> None:
    zero_shot = build_adore_zero_shot_messages("  Когда принят ФЗ № 282-ФЗ?  ")
    assert [message["role"] for message in zero_shot] == [
        "system",
        "user",
        "assistant",
    ]
    assert "ФЗ № 282-ФЗ" in zero_shot[1]["content"]
    assert "русском языке" in zero_shot[0]["content"]
    assert "[score 3]" in ADORE_ITERATIVE_USER_PROMPT_TEMPLATE
    assert "[score 2]" in ADORE_ITERATIVE_USER_PROMPT_TEMPLATE
    assert "[score 1, intent-drifted]" in ADORE_ITERATIVE_USER_PROMPT_TEMPLATE
    assert "[score 0, irrelevant]" in ADORE_ITERATIVE_USER_PROMPT_TEMPLATE
    assert "##final score: score" in ADORE_JUDGE_USER_PROMPT_TEMPLATE
    assert "ORIGINAL QUERY" in ADORE_ITERATIVE_USER_PROMPT_TEMPLATE
    assert ADORE_PROMPT_CONFIGURATION == "russian-reference-v1"
    manifest = adore_prompt_manifest()
    assert len(manifest) == 6
    for prompt in manifest.values():
        assert prompt["sha256"] == hashlib.sha256(
            prompt["text"].encode("utf-8")
        ).hexdigest()
    assert adore_prompt_sha256() == (
        "bbe660f00290dcdbc2980a40a598ad33bcb99401ea187e5d254e3092c3d69944"
    )


def test_observations_contain_ids_and_unmodified_full_raw_text_without_bm25() -> None:
    raw_text = '  НПА "ФЗ № 282-ФЗ"\nВторая строка   без изменений.\n'
    documents = {"chunk:canonical/01": raw_text, "chunk:canonical/02": "Другой текст"}
    scores = {"chunk:canonical/01": 3, "chunk:canonical/02": 0}
    iterative = build_adore_iterative_messages("Запрос", documents, scores)[1]["content"]
    judge = build_adore_judge_messages(
        "Запрос", ADOREDocument("chunk:canonical/01", raw_text, 987.25)
    )[0]["content"]
    for prompt in (iterative, judge):
        assert "[doc_id chunk:canonical/01]" in prompt
        assert raw_text in prompt
        assert "987.25" not in prompt
    assert "[score 3]" in iterative
    assert "[score 0, irrelevant]" in iterative


def test_alpha_repetition_matches_reference_formula() -> None:
    expanded, meta = build_adore_query("q", ["abcdefghij", "kl"], alpha=5)
    assert expanded == "q q abcdefghij kl"
    assert meta == {
        "alpha": 5,
        "query_chars": 1,
        "docs_chars": 13,
        "repetition_times": 2,
        "num_pseudo_refs": 2,
    }
    short, short_meta = build_adore_query("Длинный запрос", ["Коротко"], alpha=5)
    assert short == "Длинный запрос Коротко"
    assert short_meta["repetition_times"] == 1


def test_llama_cpp_client_uses_fixed_local_qwen_sampling() -> None:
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
                            "content": "  Русский фрагмент.  ",
                            "reasoning_content": "hidden",
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    settings = ADORESettings(k_pseudo_refs=1, num_threads=1)
    client = LlamaCppADOREClient(settings, post=post)
    reformulator = ADOREReformulator(settings, client)
    expanded, refs, meta = reformulator.reformulate_round1("Вопрос")

    assert refs == ["Русский фрагмент."]
    assert expanded.endswith("Русский фрагмент.")
    assert meta["mode"] == "zero_shot"
    assert len(calls) == 1
    url, request = calls[0]
    assert url == "http://127.0.0.1:8070/v1/chat/completions"
    assert request["timeout"] == 120.0
    assert request["json"] == {
        "model": "qwen36-35b",
        "messages": build_adore_zero_shot_messages("Вопрос"),
        "n": 1,
        "max_tokens": 512,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_penalty": 1.0,
        "seed": adore_call_seed("Вопрос", 1, "reformulator", 0),
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    assert client.call_records == [
        {
            "query": "Вопрос",
            "round_idx": 1,
            "role": "reformulator",
            "call_index": 0,
            "retry": 0,
            "chunk_id": None,
            "seed": adore_call_seed("Вопрос", 1, "reformulator", 0),
        }
    ]


def test_length_truncation_gets_two_bounded_deterministic_retries() -> None:
    responses = [
        ("unfinished", "length"),
        ("Русский фрагмент.", "stop"),
    ]
    posts = []

    def post(url, **kwargs):
        posts.append(kwargs)
        text, finish_reason = responses[len(posts) - 1]
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "choices": [
                    {"message": {"content": text}, "finish_reason": finish_reason}
                ]
            },
        )

    settings = ADORESettings(k_pseudo_refs=1, num_threads=1, max_retries=2)
    client = LlamaCppADOREClient(settings, post=post)
    reformulator = ADOREReformulator(settings, client)
    _, refs, _ = reformulator.reformulate_round1("Вопрос")
    assert refs == ["Русский фрагмент."]
    assert len(posts) == 2
    assert [row["retry"] for row in client.call_records] == [0, 1]
    assert client.call_records[0]["seed"] != client.call_records[1]["seed"]
    first_payload = dict(posts[0]["json"])
    second_payload = dict(posts[1]["json"])
    first_payload.pop("seed")
    second_payload.pop("seed")
    assert first_payload == second_payload
    assert [
        row["raw_response"]["choices"][0]["finish_reason"]
        for row in client.provenance_records
    ] == ["length", "stop"]


def test_length_retries_are_exhausted_without_fallback() -> None:
    def post(url, **kwargs):
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "choices": [
                    {"message": {"content": "unfinished"}, "finish_reason": "length"}
                ]
            },
        )

    settings = ADORESettings(max_retries=2)
    client = LlamaCppADOREClient(settings, post=post)
    with pytest.raises(RuntimeError, match="generation was truncated"):
        client.complete(
            [],
            512,
            "judge",
            {
                "query": "q",
                "round_idx": 1,
                "role": "judge",
                "call_index": 0,
                "retry": 0,
                "chunk_id": "c0",
            },
        )
    assert [row["retry"] for row in client.call_records] == [0, 1, 2]
    assert len({row["seed"] for row in client.call_records}) == 3
    assert client.scheduler.snapshot()["completed_calls"] == 3


def test_length_and_parse_retries_share_monotonic_identity_sequence() -> None:
    responses = [
        ("unfinished", "length"),
        ("not a score", "stop"),
        ("##final score: 3", "stop"),
    ]

    def post(url, **kwargs):
        text, finish_reason = responses[len(client.call_records) - 1]
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "choices": [
                    {"message": {"content": text}, "finish_reason": finish_reason}
                ]
            },
        )

    settings = ADORESettings(num_threads=1, max_retries=2)
    client = LlamaCppADOREClient(settings, post=post)
    assessor = ADORERelevanceAssessor(settings, client)
    result = assessor.judge_batch(
        "Запрос", [ADOREDocument("c0", "Текст", 1.0)], 1
    )[0]
    assert result.score == 3
    assert result.parse_failed is False
    assert [row["retry"] for row in client.call_records] == [0, 1, 2]
    assert len({row["seed"] for row in client.call_records}) == 3
    assert client.scheduler.snapshot()["duplicate_rejections"] == 0


def test_per_call_seed_is_stable_and_bound_to_full_call_identity() -> None:
    identity = ("Вопрос", 2, "judge", 3)
    seed = adore_call_seed(*identity, retry=0, chunk_id="c00")
    assert seed == adore_call_seed(*identity, retry=0, chunk_id="c00")
    assert 0 <= seed <= 0x7FFFFFFF
    assert seed != adore_call_seed(*identity, retry=1, chunk_id="c00")
    assert seed != adore_call_seed(*identity, retry=0, chunk_id="c01")
    assert seed != adore_call_seed("Вопрос", 3, "judge", 3, chunk_id="c00")


def test_reformulator_uses_three_concurrent_llama_cpp_requests() -> None:
    lock = threading.Lock()
    active = 0
    max_active = 0

    class ConcurrentClient:
        def complete(self, messages, max_tokens, stage, identity):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return f"Фрагмент {stage}."

    settings = ADORESettings(k_pseudo_refs=3, num_threads=3)
    reformulator = ADOREReformulator(settings, ConcurrentClient())
    _, refs, _ = reformulator.reformulate_round1("Запрос")

    assert len(refs) == 3
    assert max_active == 3


def test_judge_retries_only_parse_failure_and_keeps_output_schema() -> None:
    class RetryClient:
        def __init__(self):
            self.calls = []

        def complete(self, messages, max_tokens, stage, identity):
            self.calls.append((messages, max_tokens, stage))
            if len(self.calls) == 1:
                return "Оценка не получена"
            return "##final score: 2"

    client = RetryClient()
    settings = ADORESettings(num_threads=1)
    assessor = ADORERelevanceAssessor(settings, client)
    document = ADOREDocument("c00", "Полный raw text", 12.5)
    result = assessor.judge_batch("Запрос", [document], 1)[0]

    assert result.score == 2
    assert not result.parse_failed
    assert "----RETRY----" in result.raw_output
    assert len(client.calls) == 2
    assert all(call[1] == 2048 for call in client.calls)
    assert parse_adore_score("## final score: 3") == 3
    assert parse_adore_score("##final score: 4") is None
    assert parse_adore_score("2") is None


def test_quality_saturation_stops_after_round_one_and_reruns_final_query(
    tmp_path: Path,
) -> None:
    reformulator = FakeReformulator()
    assessor = FakeAssessor([[3, 3]])
    retriever = make_retriever(tmp_path, reformulator, assessor)
    searches = []

    def search(query, k):
        searches.append((query, k))
        if len(searches) == 1:
            return [
                SimpleNamespace(docid="c00", score=10.0),
                SimpleNamespace(docid="c01", score=9.0),
            ]
        return [
            SimpleNamespace(docid="c00", score=8.0),
            SimpleNamespace(docid="c01", score=11.0),
        ]

    retriever.searcher = SimpleNamespace(search=search)
    assert retriever.retrieve("Запрос", 60) == ["c01", "c00"]
    assert reformulator.iter_calls == []
    assert len(searches) == 2
    assert searches[0][0] == searches[1][0]
    assert searches[0][1] == 10
    assert searches[1][1] == 60
    assert retriever.last_trace["termination_reason"] == "quality_saturation"
    assert len(retriever.last_trace["rounds"]) == 1
    assert retriever.last_trace["bm25_calls"] == 2
    assert retriever.last_trace["rounds"][0]["bm25_scores"] == {
        "c00": 10.0,
        "c01": 9.0,
    }


def test_feedback_round_uses_only_new_judged_documents_and_previous_raw_evidence(
    tmp_path: Path,
) -> None:
    reformulator = FakeReformulator()
    assessor = FakeAssessor([[3, 0], [3]])
    retriever = make_retriever(tmp_path, reformulator, assessor)
    searches = []

    def search(query, k):
        searches.append(query)
        if len(searches) == 1:
            return [
                SimpleNamespace(docid="c00", score=10.0),
                SimpleNamespace(docid="c01", score=9.0),
            ]
        if len(searches) == 2:
            return [
                SimpleNamespace(docid="c01", score=8.0),
                SimpleNamespace(docid="c02", score=7.0),
            ]
        return [SimpleNamespace(docid="c02", score=12.0)]

    retriever.searcher = SimpleNamespace(search=search)
    assert retriever.retrieve("Запрос", 60) == ["c02"]
    assert assessor.calls == [
        ("Запрос", ["c00", "c01"]),
        ("Запрос", ["c02"]),
    ]
    assert len(reformulator.iter_calls) == 1
    _, documents, scores = reformulator.iter_calls[0]
    assert list(scores.items()) == [("c00", 3), ("c01", 0)]
    assert documents["c00"] == retriever.store.get_by_id("c00").text
    assert documents["c01"] == retriever.store.get_by_id("c01").text
    assert len(retriever.last_trace["rounds"]) == 2
    assert retriever.last_trace["termination_reason"] == "quality_saturation"


def test_coverage_saturation_requires_two_consecutive_rounds_without_new_top10(
    tmp_path: Path,
) -> None:
    reformulator = FakeReformulator()
    assessor = FakeAssessor([[0]])
    retriever = make_retriever(tmp_path, reformulator, assessor)
    retriever.searcher = SimpleNamespace(
        search=lambda query, k: [SimpleNamespace(docid="c00", score=1.0)]
    )

    assert retriever.retrieve("Запрос", 60) == ["c00"]
    assert len(retriever.last_trace["rounds"]) == 3
    assert len(reformulator.iter_calls) == 2
    assert assessor.calls == [("Запрос", ["c00"])]
    assert retriever.last_trace["termination_reason"] == "coverage_saturation"
    assert retriever.last_trace["bm25_calls"] == 4


def test_generation_failure_uses_last_completed_round_ranking(tmp_path: Path) -> None:
    class FailingReformulator(FakeReformulator):
        def reformulate_iter(self, query, documents, judge_scores, round_idx):
            raise RuntimeError("generation failed")

    reformulator = FailingReformulator()
    assessor = FakeAssessor([[0, 0]])
    retriever = make_retriever(tmp_path, reformulator, assessor)
    searches = []

    def search(query, k):
        searches.append((query, k))
        return [
            SimpleNamespace(docid="c00", score=1.0),
            SimpleNamespace(docid="c01", score=2.0),
        ]

    retriever.searcher = SimpleNamespace(search=search)
    assert retriever.retrieve("Запрос", 60) == ["c01", "c00"]
    assert len(searches) == 1
    assert retriever.last_trace["fallback"] == {
        "used": True,
        "reason": "generation_failure",
        "source_round": 1,
        "failed_round": 2,
        "failure_stage": "generation",
        "error_type": "RuntimeError",
        "message": "generation failed",
    }
    assert retriever.last_trace["termination_reason"] == "generation_failure"
    assert retriever.last_trace["bm25_calls"] == 1


def test_parse_failure_uses_last_completed_round_without_new_final_search(
    tmp_path: Path,
) -> None:
    class ParseFailureAssessor:
        def __init__(self):
            self.calls = 0

        def judge_batch(self, query, documents, round_idx):
            self.calls += 1
            if self.calls == 1:
                return [
                    ADOREJudgeResult(document.chunk_id, 0, "##final score: 0")
                    for document in documents
                ]
            return [
                ADOREJudgeResult(
                    document.chunk_id, None, "invalid", parse_failed=True
                )
                for document in documents
            ]

    retriever = make_retriever(
        tmp_path, FakeReformulator(), ParseFailureAssessor()
    )
    searches = []

    def search(query, k):
        searches.append((query, k))
        if len(searches) == 1:
            return [SimpleNamespace(docid="c00", score=3.0)]
        return [SimpleNamespace(docid="c01", score=4.0)]

    retriever.searcher = SimpleNamespace(search=search)
    assert retriever.retrieve("Запрос", 60) == ["c00"]
    assert len(searches) == 2
    assert retriever.last_trace["fallback"]["used"] is True
    assert retriever.last_trace["fallback"]["reason"] == "parse_failure"
    assert retriever.last_trace["fallback"]["source_round"] == 1
    assert retriever.last_trace["fallback"]["failed_round"] == 2
    assert retriever.last_trace["judge_parse_failures"] == ["c01"]
    assert retriever.last_trace["bm25_calls"] == 2


def test_generation_failure_without_completed_round_remains_technical_failure(
    tmp_path: Path,
) -> None:
    class FailingReformulator:
        def reformulate_round1(self, query):
            raise RuntimeError("no completed round")

    retriever = make_retriever(
        tmp_path,
        FailingReformulator(),
        FakeAssessor([]),
    )
    retriever.searcher = SimpleNamespace(
        search=lambda query, k: pytest.fail("search must not be called")
    )

    with pytest.raises(RuntimeError, match="no completed round"):
        retriever.retrieve("Запрос", 60)
    assert retriever.last_trace["rounds"] == []
    assert retriever.last_trace["fallback"] == {"used": False}


def test_parse_failure_without_completed_round_remains_technical_failure(
    tmp_path: Path,
) -> None:
    class ParseFailureAssessor:
        def judge_batch(self, query, documents, round_idx):
            return [
                ADOREJudgeResult(
                    document.chunk_id, None, "invalid", parse_failed=True
                )
                for document in documents
            ]

    retriever = make_retriever(
        tmp_path, FakeReformulator(), ParseFailureAssessor()
    )
    retriever.searcher = SimpleNamespace(
        search=lambda query, k: [SimpleNamespace(docid="c00", score=1.0)]
    )

    with pytest.raises(RuntimeError, match="relevance parse failure"):
        retriever.retrieve("Запрос", 60)
    assert retriever.last_trace["rounds"] == []
    assert retriever.last_trace["fallback"] == {"used": False}


def test_adore_uses_shared_bm25_and_has_no_qrels_configuration(
    benchmark_config,
) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    adore = systems["ADORE"]

    assert adore.config is systems["BM25"].config
    assert adore.config.lucene_index_path == benchmark_config.lucene_index_path
    assert adore.adore_config.max_rounds == 5
    assert adore.adore_config.k_pseudo_refs == 5
    assert adore.adore_config.retrieval_depth == 1000
    assert adore.adore_config.judge_depth == 10
    assert adore.adore_config.evidence_scope == "previous_round"
    assert adore.adore_config.num_threads == 3
    assert not hasattr(adore.config, "qrels_path")
    assert not hasattr(adore.adore_config, "qrels_path")
    assert sum(name == "ADORE" for name in SYSTEM_NAMES) == 1


def test_adore_target_only_diagnostic_smoke_and_manifest(
    benchmark_config, tmp_path: Path
) -> None:
    class TargetRetriever:
        last_trace = {
            "rounds": [{"round_idx": 1, "bm25_scores": {"a": 2.5}}],
            "termination_reason": "quality_saturation",
        }

        def retrieve(self, query, top_k):
            assert query == "Одинаковый вопрос"
            assert top_k == 60
            return ["a", "b"]

    class IdentityReranker:
        def rerank(self, query, documents):
            return [DocumentScore(index, float(-index)) for index in range(len(documents))]

    destination = run_evaluation(
        benchmark_config,
        system_names=["ADORE"],
        limit=1,
        run_dir=tmp_path / "adore_smoke",
        system_registry={"ADORE": TargetRetriever()},
        reranker=IdentityReranker(),
    )

    predictions = [
        json.loads(line)
        for line in (destination / "predictions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    traces = [
        json.loads(line)
        for line in (destination / "traces.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert len(predictions) == 1
    assert predictions[0]["system"] == "ADORE"
    assert [item["chunk_id"] for item in predictions[0]["final_chunks"]] == ["a", "b"]
    assert traces[0]["retriever_trace"]["rounds"][0]["bm25_scores"] == {"a": 2.5}
    assert manifest["systems"] == ["ADORE"]
    assert manifest["models"]["adore"] == {
        "name": "qwen36-35b",
        "endpoint": "http://127.0.0.1:8070/v1/chat/completions",
        "timeout_seconds": 120.0,
        "quantization": "IQ4_XS",
    }
    adore = manifest["retrieval"]["adore"]
    assert adore["prompt_configuration"] == "russian-reference-v1"
    assert adore["prompt_selection"] == "single-fixed-primary-no-smoke-tuning"
    assert adore["prompt_sha256"] == adore_prompt_sha256()
    assert adore["prompts"] == adore_prompt_manifest()
    assert adore["algorithm"]["loop"] == ["Adapt", "Observe", "Relevance Evaluate"]
    assert adore["qrels_used"] is False
    assert adore["observations"] == {
        "canonical_chunk_ids": True,
        "raw_chunk_text": "full-unmodified",
        "numeric_retrieval_scores_exposed_to_llm": False,
        "read_tool": False,
    }
    assert adore["generation"]["temperature"] == 0.7
    assert adore["generation"]["top_p"] == 0.8
    assert adore["generation"]["presence_penalty"] == 1.5
    assert adore["generation"]["seed_strategy"] == (
        "sha256-json-call-identity-first-8-bytes-plus-base-seed-masked-to-31-bits"
    )
    assert adore["generation"]["call_seeds"] == []
    assert adore["generation"]["extra_body"] == {
        "top_k": 20,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
