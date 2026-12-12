from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.chunk_store import ChunkDatabase
from common.models import Chunk
from retrieval_eval.ar1 import AR1SearchResult, ar1_call_seed
from retrieval_eval.ar1_qa import (
    AR1_QA_ACTION_SCHEMA,
    AR1_QA_FINISH_ACTION_SCHEMA,
    AR1_QA_PROMPT_CONFIGURATION,
    AR1_QA_SUFFICIENCY_SCHEMA,
    AR1_QA_SUFFICIENCY_SYSTEM_PROMPT,
    AR1_QA_SYSTEM_PROMPT,
    AR1QARetriever,
    AR1QASettings,
    LlamaCppAR1QAClient,
    ar1_qa_prompt_manifest,
    ar1_qa_prompt_sha256,
    ar1_qa_response_format,
    ar1_qa_schema_sha256,
    build_ar1_qa_sufficiency_messages,
    parse_ar1_qa_action,
    parse_ar1_qa_assessment,
    validate_ar1_qa_model_artifact,
)
from retrieval_eval.config import load_config
from retrieval_eval.runner import SYSTEM_NAMES, run_evaluation
from retrieval_eval.systems import build_systems
from retrieval_eval.types import DocumentScore


BASE_SETTINGS = AR1QASettings(
    endpoint="http://127.0.0.1:8070/v1/chat/completions",
    model="qwen36-35b",
    timeout_seconds=120.0,
    max_episode_steps=6,
    max_searches=4,
    per_search_depth=10,
    backend_raw_hit_budget=80,
    fused_candidate_budget=40,
    max_qa_rounds=4,
    max_tokens=2048,
    qa_max_tokens=2048,
    num_generations=1,
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    min_p=0.0,
    presence_penalty=1.5,
    repetition_penalty=1.0,
    seed=0,
    enable_thinking=False,
    llm_artifact_path=None,
    llm_artifact_size_bytes=None,
    llm_artifact_sha256=None,
)


def make_chunks(count: int = 6) -> list[Chunk]:
    return [
        Chunk(
            id=f"c{index:02d}",
            doc_path=f"c{index:02d}.md",
            title=f"c{index:02d}",
            text=f'  Raw chunk {index}.\nФЗ № 282-ФЗ;  исходный текст "без изменений".\n',
            token_count=10,
        )
        for index in range(count)
    ]


def action(name: str, **payload) -> str:
    return json.dumps(
        {"thought": "Краткое обоснование на русском.", "action": name, **payload},
        ensure_ascii=False,
    )


def assessment(sufficient: bool, **payload) -> str:
    if sufficient:
        value = {
            "thought": "Все существенные аспекты покрыты.",
            "sufficient": True,
            "missing_facets": [],
            "follow_up_query": None,
        }
    else:
        value = {
            "thought": "Не покрыт существенный аспект.",
            "sufficient": False,
            "missing_facets": ["срок применения"],
            "follow_up_query": "срок применения исходного вопроса",
        }
    value.update(payload)
    return json.dumps(value, ensure_ascii=False)


class FakeHybrid:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []
        self.initializations = 0

    def initialize(self):
        self.initializations += 1

    def retrieve_with_accounting(self, query, top_k):
        self.calls.append((query, top_k))
        value = self.mapping.get(query, AR1SearchResult((), {"bm25": 0, "dense": 0}))
        if isinstance(value, AR1SearchResult):
            return value
        chunk_ids = tuple(value)
        return AR1SearchResult(
            chunk_ids, {"bm25": len(chunk_ids), "dense": len(chunk_ids)}
        )


class FakeClient:
    def __init__(self, outputs, settings=BASE_SETTINGS):
        self.outputs = list(outputs)
        self.settings = settings
        self.calls = []
        self.call_records = []

    def complete(self, messages, identity, response_format):
        self.calls.append((messages, identity, response_format))
        seed = ar1_call_seed(self.settings.seed, **identity)
        self.call_records.append({**identity, "seed": seed, "latency_ms": 0.0})
        output = self.outputs[len(self.calls) - 1]
        return output(messages) if callable(output) else output


class IdentityReranker:
    def rerank(self, query, documents):
        return [DocumentScore(index, float(-index)) for index in range(len(documents))]


def make_retriever(outputs, mapping, chunks=None, **settings_updates):
    settings = replace(BASE_SETTINGS, **settings_updates)
    store = ChunkDatabase(chunks or make_chunks())
    hybrid = FakeHybrid(mapping)
    client = FakeClient(outputs, settings)
    retriever = AR1QARetriever(hybrid, store, settings, client=client)
    return retriever, hybrid, client


def test_fixed_configuration_is_loaded_from_yaml() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "retrieval_eval.yaml"
    config, _ = load_config(config_path)
    assert config.ar1_qa_model == "qwen36-35b"
    assert config.ar1_qa_endpoint == "http://127.0.0.1:8070/v1/chat/completions"
    assert config.ar1_qa_max_episode_steps == 6
    assert config.ar1_qa_max_searches == 4
    assert config.ar1_qa_per_search_depth == 15
    assert config.ar1_qa_backend_raw_hit_budget == 120
    assert config.ar1_qa_fused_candidate_budget == 60
    assert config.ar1_qa_max_qa_rounds == 4
    assert config.ar1_qa_max_tokens == 2048
    assert config.ar1_qa_qa_max_tokens == 2048
    assert config.ar1_qa_num_generations == 1
    assert config.ar1_qa_seed == 0
    assert config.ar1_qa_temperature == 0.7
    assert config.ar1_qa_top_p == 0.8
    assert config.ar1_qa_top_k == 20
    assert config.ar1_qa_min_p == 0.0
    assert config.ar1_qa_presence_penalty == 1.5
    assert config.ar1_qa_repetition_penalty == 1.0
    assert config.ar1_qa_enable_thinking is False


def test_prompt_manifest_schemas_and_parsers() -> None:
    assert AR1_QA_PROMPT_CONFIGURATION == "russian-react-external-qa-json-v1"
    assert "русском языке" in AR1_QA_SYSTEM_PROMPT
    assert "Не генерируй эталонный ответ" in AR1_QA_SUFFICIENCY_SYSTEM_PROMPT
    assert "Не своди проверку" in AR1_QA_SUFFICIENCY_SYSTEM_PROMPT
    assert "Не требуй просмотра или исчерпания" in AR1_QA_SUFFICIENCY_SYSTEM_PROMPT
    expected_payload = ar1_qa_prompt_manifest()
    assert ar1_qa_prompt_sha256() == hashlib.sha256(
        json.dumps(
            {name: value["text"] for name, value in expected_payload.items()},
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    assert set(expected_payload) == {
        "system",
        "user_template",
        "finalize_user_template",
        "qa_system",
        "qa_user_template",
    }
    for prompt in expected_payload.values():
        assert prompt["sha256"] == hashlib.sha256(
            prompt["text"].encode("utf-8")
        ).hexdigest()
    assert ar1_qa_response_format(AR1_QA_ACTION_SCHEMA, "action")["json_schema"][
        "strict"
    ] is True
    assert AR1_QA_FINISH_ACTION_SCHEMA["properties"]["action"] == {"const": "finish"}
    assert ar1_qa_schema_sha256(AR1_QA_ACTION_SCHEMA) != ar1_qa_schema_sha256(
        AR1_QA_SUFFICIENCY_SCHEMA
    )
    assert parse_ar1_qa_action(action("finish", selected_chunk_ids=["c00"])).selected_chunk_ids == ("c00",)
    assert parse_ar1_qa_assessment(assessment(True)).sufficient is True
    insufficient = parse_ar1_qa_assessment(assessment(False))
    assert insufficient.missing_facets == ("срок применения",)
    assert insufficient.follow_up_query == "срок применения исходного вопроса"
    with pytest.raises(ValueError):
        parse_ar1_qa_action(action("read", query="c00"))
    with pytest.raises(ValueError):
        parse_ar1_qa_assessment("не JSON")


@pytest.mark.parametrize(
    "payload",
    [
        {"thought": "x", "sufficient": True, "missing_facets": ["срок"], "follow_up_query": None},
        {"thought": "x", "sufficient": True, "missing_facets": [], "follow_up_query": "запрос"},
        {"thought": "x", "sufficient": False, "missing_facets": [], "follow_up_query": "запрос"},
        {"thought": "x", "sufficient": False, "missing_facets": ["срок"], "follow_up_query": ""},
        {"thought": "x", "sufficient": False, "missing_facets": ["срок"], "follow_up_query": "запрос", "selected_chunk_ids": ["qa-only"]},
        {"thought": "x", "sufficient": False, "missing_facets": ["срок"], "follow_up_query": "запрос", "chunk_ids": ["qa-only"]},
    ],
)
def test_qa_schema_forbids_inconsistent_fields_and_qa_only_ids(payload) -> None:
    with pytest.raises(ValueError):
        parse_ar1_qa_assessment(json.dumps(payload, ensure_ascii=False))


def test_one_round_finish_without_additional_search() -> None:
    retriever, hybrid, client = make_retriever(
        [
            action("search", query="первичный русский запрос"),
            action("finish", selected_chunk_ids=["c01"]),
            assessment(True),
        ],
        {"первичный русский запрос": ["c00", "c01"]},
    )

    assert retriever.retrieve("Простой вопрос", 60) == ["c01"]
    assert hybrid.calls == [("первичный русский запрос", 10)]
    assert len(client.calls) == 3
    trace = retriever.last_trace
    assert trace["stop_reason"] == "qa_sufficient_finish"
    assert trace["searches"] == 1
    assert trace["qa_rounds"] == 1
    assert trace["qa_llm_calls"] == 1
    assert trace["qa_follow_ups"] == []
    assert trace["selected_chunk_ids"] == ["c01"]
    assert trace["candidate_selected_chunk_ids_by_round"] == [["c01"]]


def test_zero_search_finish_is_allowed_when_qa_is_sufficient() -> None:
    retriever, hybrid, _ = make_retriever(
        [action("finish", selected_chunk_ids=[]), assessment(True)], {}
    )
    assert retriever.retrieve("Вопрос без доказательств", 60) == []
    assert hybrid.calls == []
    assert retriever.last_trace["stop_reason"] == "qa_sufficient_finish"
    assert retriever.last_trace["qa_assessments"][0]["evaluated_chunk_ids"] == []


def test_missing_facet_follow_up_full_qa_history_and_agent_reselection() -> None:
    chunks = make_chunks()
    retriever, hybrid, client = make_retriever(
        [
            action("search", query="первичный запрос"),
            action("finish", selected_chunk_ids=["c00"]),
            assessment(
                False,
                missing_facets=["условия исключения"],
                follow_up_query="условия исключения ФЗ № 282-ФЗ",
            ),
            action("finish", selected_chunk_ids=["c00", "c02"]),
            assessment(True),
        ],
        {
            "первичный запрос": ["c00", "c01"],
            "условия исключения ФЗ № 282-ФЗ": ["c02", "c03"],
        },
        chunks,
    )

    assert retriever.retrieve("Каковы условия и исключения?", 60) == ["c00", "c02"]
    assert hybrid.calls == [
        ("первичный запрос", 10),
        ("условия исключения ФЗ № 282-ФЗ", 10),
    ]
    first_qa_user = client.calls[2][0][1]["content"]
    second_qa_user = client.calls[4][0][1]["content"]
    first_qa_payload = json.loads(
        first_qa_user.split("\n\n", 1)[1].rsplit("\n\n", 1)[0]
    )
    second_qa_payload = json.loads(
        second_qa_user.split("\n\n", 1)[1].rsplit("\n\n", 1)[0]
    )
    assert first_qa_payload["agent_selected_chunks"] == [
        {"chunk_id": "c00", "text": chunks[0].text}
    ]
    assert second_qa_payload["agent_selected_chunks"] == [
        {"chunk_id": "c00", "text": chunks[0].text},
        {"chunk_id": "c02", "text": chunks[2].text},
    ]
    assert '"qa_history": [{' in second_qa_user
    assert '"missing_facets_history": [["условия исключения"]]' in second_qa_user
    assert '"previous_follow_ups": ["условия исключения ФЗ № 282-ФЗ"]' in second_qa_user
    assert '"evaluated_chunk_ids": ["c00"]' in second_qa_user
    resumed_agent_user = client.calls[3][0][1]["content"]
    assert "QA feedback" in resumed_agent_user
    assert "условия исключения" in resumed_agent_user
    assert json.dumps(chunks[2].text, ensure_ascii=False) in resumed_agent_user
    assert "Текущий шаг: 3 из 6" in resumed_agent_user
    trace = retriever.last_trace
    assert trace["stop_reason"] == "qa_sufficient_finish"
    assert trace["qa_rounds"] == 2
    assert trace["qa_follow_ups"] == [
        {"round": 1, "query": "условия исключения ФЗ № 282-ФЗ"}
    ]
    assert trace["search_history"][1]["origin"] == "qa_follow_up"
    assert trace["search_history"][1]["qa_round"] == 1
    assert trace["candidate_selected_chunk_ids_by_round"] == [["c00"], ["c00", "c02"]]
    assert [row["sufficient"] for row in trace["qa_assessments"]] == [False, True]


def test_no_scores_or_read_tool_and_only_selected_raw_chunks_reach_qa() -> None:
    retriever, _, client = make_retriever(
        [
            action("search", query="запрос"),
            action("finish", selected_chunk_ids=["c01"]),
            assessment(True),
        ],
        {"запрос": ["c00", "c01", "c02"]},
    )
    retriever.retrieve("Вопрос", 60)
    for messages, _, response_format in client.calls:
        assert response_format["json_schema"]["strict"] is True
        serialized = json.dumps(messages, ensure_ascii=False)
        assert '"bm25_score"' not in serialized
        assert '"dense_score"' not in serialized
        assert '"rrf_score"' not in serialized
        assert '"qrels"' not in serialized
        assert '"coverage"' not in serialized
        assert '"action": "read"' not in serialized
    qa_payload = client.calls[2][0][1]["content"]
    assert "Raw chunk 1." in qa_payload
    assert "Raw chunk 0." not in qa_payload
    assert "Raw chunk 2." not in qa_payload
    action_properties = AR1_QA_ACTION_SCHEMA["anyOf"][0]["properties"]
    assert set(action_properties) == {"thought", "action", "query"}


def test_unobserved_agent_ids_are_rejected_without_discovered_backfill() -> None:
    retriever, _, client = make_retriever(
        [
            action("search", query="запрос"),
            action("finish", selected_chunk_ids=["c01", "qa-only", "c01", "c00"]),
            assessment(True),
        ],
        {"запрос": ["c00", "c01", "c02"]},
    )
    assert retriever.retrieve("Вопрос", 60) == ["c01", "c00"]
    qa_user = client.calls[2][0][1]["content"]
    assert "qa-only" not in qa_user
    assert "Raw chunk 2." not in qa_user
    trace = retriever.last_trace
    assert trace["rejected_selected_chunk_ids"] == ["qa-only"]
    assert trace["duplicate_selected_chunk_ids"] == ["c01"]
    assert trace["selected_chunk_ids"] == ["c01", "c00"]


def test_qa_round_budget_returns_last_agent_selection_without_follow_up() -> None:
    retriever, hybrid, _ = make_retriever(
        [
            action("search", query="запрос"),
            action("finish", selected_chunk_ids=["c01"]),
            assessment(False, follow_up_query="новый запрос"),
        ],
        {"запрос": ["c00", "c01", "c02"], "новый запрос": ["c03"]},
        max_qa_rounds=1,
    )
    assert retriever.retrieve("Вопрос", 60) == ["c01"]
    assert hybrid.calls == [("запрос", 10)]
    assert retriever.last_trace["stop_reason"] == "qa_round_budget"
    assert retriever.last_trace["qa_follow_ups"] == []


def test_finalize_selection_still_receives_external_qa() -> None:
    retriever, hybrid, client = make_retriever(
        [
            action("search", query="запрос"),
            action("finish", selected_chunk_ids=["c00"]),
            assessment(True),
        ],
        {"запрос": ["c00", "c01"]},
        max_searches=1,
    )
    assert retriever.retrieve("Вопрос", 60) == ["c00"]
    assert hybrid.calls == [("запрос", 10)]
    assert client.calls[1][1]["role"] == "finalize"
    assert client.calls[2][1]["role"] == "qa_sufficiency"
    assert retriever.last_trace["finalization"] == {
        "used": True,
        "trigger": "max_searches",
        "status": "completed",
        "llm_calls": 1,
        "retries": 0,
    }
    assert retriever.last_trace["stop_reason"] == "qa_sufficient_finish"


def test_deterministic_per_call_identities_seeds_and_qa_retry() -> None:
    outputs = [
        action("search", query="запрос"),
        action("finish", selected_chunk_ids=["c00"]),
        "malformed QA",
        assessment(True),
    ]
    first, _, first_client = make_retriever(outputs, {"запрос": ["c00"]})
    second, _, second_client = make_retriever(outputs, {"запрос": ["c00"]})
    assert first.retrieve("Вопрос", 60) == ["c00"]
    assert second.retrieve("Вопрос", 60) == ["c00"]
    trace = first.last_trace
    assert trace["call_identities"] == second.last_trace["call_identities"]
    assert trace["seeds"] == second.last_trace["seeds"]
    assert len(set(trace["seeds"])) == 4
    assert trace["retry_count"] == 1
    assert trace["qa_retry_count"] == 1
    assert trace["qa_llm_calls"] == 2
    assert len(trace["qa_attempts"]) == 2
    assert "parse_error" in trace["qa_attempts"][0]
    assert trace["call_identities"][-2:] == [
        {
            "query": "Вопрос",
            "step": 1,
            "role": "qa_sufficiency",
            "call_index": 2,
            "chunk_id": None,
            "retry": 0,
        },
        {
            "query": "Вопрос",
            "step": 1,
            "role": "qa_sufficiency",
            "call_index": 2,
            "chunk_id": None,
            "retry": 1,
        },
    ]
    assert first_client.call_records == second_client.call_records


def test_repeated_invalid_qa_is_a_technical_failure() -> None:
    retriever, _, _ = make_retriever(
        [
            action("search", query="запрос"),
            action("finish", selected_chunk_ids=["c00"]),
            "malformed QA first",
            "malformed QA second",
        ],
        {"запрос": ["c00"]},
    )
    with pytest.raises(ValueError):
        retriever.retrieve("Вопрос", 60)
    assert retriever.last_trace["stop_reason"] == "invalid_qa_assessment"
    assert retriever.last_trace["qa_rounds"] == 0
    assert retriever.last_trace["qa_retry_count"] == 1


def test_llama_client_uses_fixed_sampling_and_role_specific_token_limits() -> None:
    posts = []

    def post(url, **kwargs):
        posts.append((url, kwargs))
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": assessment(True)},
                        "reasoning_content": "ignored",
                    }
                ],
                "usage": {"total_tokens": 12},
            },
        )

    client = LlamaCppAR1QAClient(BASE_SETTINGS, post=post)
    base_identity = {
        "query": "Вопрос",
        "step": 1,
        "call_index": 0,
        "retry": 0,
        "chunk_id": None,
    }
    client.complete(
        [{"role": "user", "content": "agent"}],
        {**base_identity, "role": "react_agent"},
        ar1_qa_response_format(AR1_QA_ACTION_SCHEMA, "action"),
    )
    client.complete(
        [{"role": "user", "content": "qa"}],
        {**base_identity, "call_index": 1, "role": "qa_sufficiency"},
        ar1_qa_response_format(AR1_QA_SUFFICIENCY_SCHEMA, "qa"),
    )
    assert posts[0][1]["json"]["max_tokens"] == 2048
    assert posts[1][1]["json"]["max_tokens"] == 2048
    for _, request in posts:
        payload = request["json"]
        assert payload["model"] == "qwen36-35b"
        assert payload["n"] == 1
        assert payload["temperature"] == 0.7
        assert payload["top_p"] == 0.8
        assert payload["top_k"] == 20
        assert payload["min_p"] == 0.0
        assert payload["presence_penalty"] == 1.5
        assert payload["repeat_penalty"] == 1.0
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert payload["stream"] is False
        assert request["timeout"] == 120.0
    assert posts[0][1]["json"]["seed"] != posts[1][1]["json"]["seed"]
    assert client.call_records[0]["usage"] == {"total_tokens": 12}


def test_model_artifact_size_and_sha256_are_enforced(tmp_path: Path) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"model")
    settings = replace(
        BASE_SETTINGS,
        llm_artifact_path=str(artifact),
        llm_artifact_size_bytes=5,
        llm_artifact_sha256=hashlib.sha256(b"model").hexdigest(),
    )
    validate_ar1_qa_model_artifact(settings)
    with pytest.raises(ValueError, match="size mismatch"):
        validate_ar1_qa_model_artifact(replace(settings, llm_artifact_size_bytes=4))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_ar1_qa_model_artifact(replace(settings, llm_artifact_sha256="0" * 64))


def test_ar1_qa_is_registered_with_shared_b1w_components(benchmark_config) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    ar1_qa = systems["AR-1-QA"]
    assert SYSTEM_NAMES.count("AR-1-QA") == 1
    assert ar1_qa is not systems["AR-1"]
    assert ar1_qa.hybrid is systems["B1W"]
    assert ar1_qa.hybrid.bm25 is systems["BM25"]
    assert ar1_qa.hybrid.dense is systems["Dense-Jina"]
    assert ar1_qa.ar1_qa_config.per_search_depth == 15
    assert ar1_qa.ar1_qa_config.backend_raw_hit_budget == 120
    assert ar1_qa.ar1_qa_config.fused_candidate_budget == 60
    assert ar1_qa.ar1_qa_config.max_searches == 4
    assert ar1_qa.ar1_qa_config.max_qa_rounds == 4
    assert not hasattr(ar1_qa.ar1_qa_config, "qrels_path")


def test_ar1_qa_common_runner_integration_manifest_and_diagnostics(
    benchmark_config, tmp_path: Path, monkeypatch
) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    settings = replace(BASE_SETTINGS)
    hybrid = FakeHybrid(
        {
            "первый поиск": AR1SearchResult(("a", "b"), {"bm25": 2, "dense": 2}),
            "второй поиск": AR1SearchResult(("c",), {"bm25": 1, "dense": 1}),
        }
    )
    client = FakeClient(
        [
            action("search", query="первый поиск"),
            action("finish", selected_chunk_ids=["a"]),
            assessment(True),
            action("search", query="второй поиск"),
            action("finish", selected_chunk_ids=["c"]),
            assessment(True),
        ],
        settings,
    )
    retriever = AR1QARetriever(hybrid, store, settings, client=client)
    monkeypatch.setattr(
        "retrieval_eval.ar1_qa.validate_ar1_qa_model_artifact", lambda config: None
    )

    destination = run_evaluation(
        benchmark_config,
        system_names=["AR-1-QA"],
        run_dir=tmp_path / "ar1_qa_integration",
        system_registry={"AR-1-QA": retriever},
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
    metrics = json.loads((destination / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert [row["candidate_chunk_ids"] for row in predictions] == [["a"], ["c"]]
    assert metrics["systems"]["AR-1-QA"]["Final_Recall@60"] == 0.75
    assert metrics["systems"]["AR-1-QA"]["technical_failures"] == 0
    diagnostics = metrics["systems"]["AR-1-QA"]["diagnostics"]
    assert diagnostics["searches"]["mean"] == 1.0
    assert diagnostics["llm_calls"]["mean"] == 3.0
    assert diagnostics["stop_reasons"] == {"qa_sufficient_finish": 2}
    assert diagnostics["qa"]["rounds"]["mean"] == 1.0
    assert diagnostics["qa"]["llm_calls"]["mean"] == 1.0
    assert diagnostics["qa"]["follow_ups"]["mean"] == 0.0
    assert diagnostics["qa"]["sufficient_finishes"] == 2
    assert all(row["retriever_trace"]["qa_assessments"] for row in traces)
    assert all(row["retriever_trace"]["call_identities"] for row in traces)
    assert manifest["systems"] == ["AR-1-QA"]
    assert manifest["models"]["ar1_qa"] == {
        "name": "qwen36-35b",
        "endpoint": "http://127.0.0.1:8070/v1/chat/completions",
        "timeout_seconds": 120.0,
        "quantization": "IQ4_XS",
        "backend": "llama.cpp-chat-completions",
    }
    ar1_qa = manifest["retrieval"]["ar1_qa"]
    assert ar1_qa["prompt_sha256"] == ar1_qa_prompt_sha256()
    assert ar1_qa["prompts"] == ar1_qa_prompt_manifest()
    assert ar1_qa["structured_output"]["qa_sufficiency_schema_sha256"] == ar1_qa_schema_sha256(AR1_QA_SUFFICIENCY_SCHEMA)
    assert ar1_qa["algorithm"]["qa_agents"] == 1
    assert ar1_qa["observations"]["qa_evidence_scope"] == "current-agent-selected-chunks-only"
    assert ar1_qa["observations"]["numeric_retrieval_scores_exposed_to_llm"] is False
    assert ar1_qa["observations"]["read_tool"] is False
    assert ar1_qa["selection"]["qa_can_add_ids"] is False
    assert ar1_qa["selection"]["automatic_discovered_backfill"] is False
    assert ar1_qa["generation"]["call_seeds"] == sorted(
        client.call_records,
        key=lambda record: json.dumps(record, sort_keys=True, ensure_ascii=False),
    )
    for name in (
        "config.yaml",
        "manifest.json",
        "predictions.jsonl",
        "traces.jsonl",
        "per_query_metrics.jsonl",
        "metrics.json",
    ):
        assert (destination / name).is_file()


def test_invalid_qa_has_strict_zero_in_common_runner(
    benchmark_config, tmp_path: Path, monkeypatch
) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    hybrid = FakeHybrid(
        {"первый поиск": AR1SearchResult(("a", "b"), {"bm25": 2, "dense": 2})}
    )
    client = FakeClient(
        [
            action("search", query="первый поиск"),
            action("finish", selected_chunk_ids=["a"]),
            "malformed QA first",
            "malformed QA second",
        ]
    )
    retriever = AR1QARetriever(hybrid, store, BASE_SETTINGS, client=client)
    monkeypatch.setattr(
        "retrieval_eval.ar1_qa.validate_ar1_qa_model_artifact", lambda config: None
    )
    destination = run_evaluation(
        benchmark_config,
        system_names=["AR-1-QA"],
        limit=1,
        run_dir=tmp_path / "ar1_qa_invalid_qa",
        system_registry={"AR-1-QA": retriever},
        reranker=IdentityReranker(),
    )
    metrics = json.loads((destination / "metrics.json").read_text(encoding="utf-8"))
    trace = json.loads((destination / "traces.jsonl").read_text(encoding="utf-8").strip())
    per_query = json.loads(
        (destination / "per_query_metrics.jsonl").read_text(encoding="utf-8").strip()
    )
    assert metrics["systems"]["AR-1-QA"]["Final_Recall@60"] == 0.0
    assert metrics["systems"]["AR-1-QA"]["technical_failures"] == 1
    assert per_query["metrics"] == {
        "Final_Recall@60": 0.0,
        "Recall@10": 0.0,
        "nDCG@10": 0.0,
        "Hit@10": 0.0,
    }
    assert trace["technical_failure"]["stage"] == "retrieval"
    assert trace["retriever_trace"]["stop_reason"] == "invalid_qa_assessment"
    assert len(trace["retriever_trace"]["qa_attempts"]) == 2


def test_sufficiency_message_builder_drops_non_payload_scores() -> None:
    messages = build_ar1_qa_sufficiency_messages(
        "Вопрос",
        [{"chunk_id": "c00", "text": "raw", "bm25_score": 999.0}],
        [],
        1,
        4,
    )
    serialized = json.dumps(messages, ensure_ascii=False)
    assert "999.0" not in serialized
    assert "bm25_score" not in serialized
    payload = json.loads(
        messages[1]["content"].split("\n\n", 1)[1].rsplit("\n\n", 1)[0]
    )
    assert payload["agent_selected_chunks"] == [{"chunk_id": "c00", "text": "raw"}]
