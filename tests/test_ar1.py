from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.chunk_store import ChunkDatabase
from common.models import Chunk
from retrieval_eval.ar1 import (
    AR1_ACTION_SCHEMA,
    AR1_FINISH_ACTION_SCHEMA,
    AR1_FINALIZE_USER_PROMPT_TEMPLATE,
    AR1_PROMPT_CONFIGURATION,
    AR1_SYSTEM_PROMPT,
    AR1_USER_PROMPT_TEMPLATE,
    AR1Agent,
    AR1Retriever,
    AR1SearchResult,
    AR1Settings,
    LlamaCppAR1Client,
    ar1_call_seed,
    ar1_prompt_manifest,
    ar1_prompt_sha256,
    ar1_response_format,
    ar1_schema_sha256,
    build_ar1_messages,
    parse_ar1_action,
    validate_ar1_model_artifact,
)
from retrieval_eval.config import load_config
from retrieval_eval.runner import SYSTEM_NAMES, run_evaluation
from retrieval_eval.systems import B1WRetriever, build_systems
from retrieval_eval.types import DocumentScore


BASE_SETTINGS = AR1Settings(
    endpoint="http://127.0.0.1:8070/v1/chat/completions",
    model="qwen36-35b",
    timeout_seconds=120.0,
    max_episode_steps=6,
    max_searches=4,
    per_search_depth=15,
    backend_raw_hit_budget=120,
    fused_candidate_budget=60,
    max_tokens=2048,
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
SELECTION_OBJECTIVE = "Выбирай все observed chunks, релевантные вопросу или его существенным аспектам, включая определения, условия, исключения, сроки и связанные положения. Не ограничивай результат минимальным набором, достаточным для краткого ответа. Не добавляй нерелевантные chunks и не стремись к заданному числу IDs."


def make_chunks(count: int = 5) -> list[Chunk]:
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
    retriever = AR1Retriever(hybrid, store, settings, client=client)
    return retriever, hybrid, client


def test_fixed_configuration_is_loaded_from_yaml() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "retrieval_eval.yaml"
    config, _ = load_config(config_path)
    assert config.ar1_model == "qwen36-35b"
    assert config.ar1_endpoint == "http://127.0.0.1:8070/v1/chat/completions"
    assert config.ar1_max_episode_steps == 6
    assert config.ar1_max_searches == 4
    assert config.ar1_per_search_depth == 15
    assert config.ar1_backend_raw_hit_budget == 120
    assert config.ar1_fused_candidate_budget == 60
    assert config.ar1_max_tokens == 2048
    assert config.ar1_num_generations == 1
    assert config.ar1_seed == 0
    assert config.ar1_temperature == 0.7
    assert config.ar1_top_p == 0.8
    assert config.ar1_top_k == 20
    assert config.ar1_min_p == 0.0
    assert config.ar1_presence_penalty == 1.5
    assert config.ar1_repetition_penalty == 1.0
    assert config.ar1_enable_thinking is False


def test_prompt_manifest_schemas_and_retrieval_selection_objective() -> None:
    assert AR1_PROMPT_CONFIGURATION == "russian-react-json-v3"
    assert "русском языке" in AR1_SYSTEM_PROMPT
    assert AR1_SYSTEM_PROMPT.count(SELECTION_OBJECTIVE) == 1
    assert '"action":"search"' in AR1_SYSTEM_PROMPT
    assert '"action":"finish"' in AR1_SYSTEM_PROMPT
    assert ar1_prompt_sha256() == hashlib.sha256(
        json.dumps(
            {
                "system": AR1_SYSTEM_PROMPT,
                "user_template": AR1_USER_PROMPT_TEMPLATE,
                "finalize_user_template": AR1_FINALIZE_USER_PROMPT_TEMPLATE,
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    manifest = ar1_prompt_manifest()
    assert set(manifest) == {"system", "user_template", "finalize_user_template"}
    for prompt in manifest.values():
        assert prompt["sha256"] == hashlib.sha256(
            prompt["text"].encode("utf-8")
        ).hexdigest()
    action_format = ar1_response_format(AR1_ACTION_SCHEMA, "ar1_action")
    finish_format = ar1_response_format(
        AR1_FINISH_ACTION_SCHEMA, "ar1_finish_action"
    )
    assert action_format["type"] == "json_schema"
    assert action_format["json_schema"]["strict"] is True
    assert action_format["json_schema"]["schema"]["anyOf"][0]["properties"][
        "action"
    ] == {"const": "search"}
    assert finish_format["json_schema"]["schema"]["properties"]["action"] == {
        "const": "finish"
    }
    assert ar1_schema_sha256(AR1_ACTION_SCHEMA) != ar1_schema_sha256(
        AR1_FINISH_ACTION_SCHEMA
    )
    parsed = parse_ar1_action(action("finish", selected_chunk_ids=["c00"]))
    assert parsed.selected_chunk_ids == ("c00",)
    with pytest.raises(ValueError):
        parse_ar1_action(action("read", query="c00"))
    with pytest.raises(ValueError):
        parse_ar1_action("не JSON")


def test_one_search_finish_and_filtered_selection() -> None:
    retriever, hybrid, client = make_retriever(
        [
            action("search", query="первичный русский запрос"),
            action("finish", selected_chunk_ids=["c01"]),
        ],
        {"первичный русский запрос": ["c00", "c01"]},
    )

    assert retriever.retrieve("Вопрос", 60) == ["c01"]
    assert hybrid.calls == [("первичный русский запрос", 15)]
    assert len(client.calls) == 2
    trace = retriever.last_trace
    assert trace["stop_reason"] == "agent_finish"
    assert trace["searches"] == 1
    assert trace["llm_calls"] == 2
    assert trace["backend_raw_hits"] == 4
    assert trace["backend_raw_hits_by_backend"] == {"bm25": 2, "dense": 2}
    assert trace["fused_candidate_positions"] == 2
    assert trace["fused_candidate_chunk_ids"] == ["c00", "c01"]
    assert trace["discovered_chunk_ids"] == ["c00", "c01"]
    assert trace["observed_chunk_ids"] == ["c00", "c01"]
    assert trace["selected_chunk_ids"] == ["c01"]
    assert trace["selected_chunk_ids"] != trace["discovered_chunk_ids"]
    assert trace["finalization"]["used"] is False
    assert trace["retry_count"] == 0
    assert trace["latency_ms"] >= 0
    assert len(trace["history"]) == 2


def test_targeted_follow_up_preserves_full_history_and_raw_text() -> None:
    retriever, hybrid, client = make_retriever(
        [
            action("search", query="первый аспект"),
            action("search", query="targeted follow-up второй аспект"),
            action("finish", selected_chunk_ids=["c02", "c00"]),
        ],
        {
            "первый аспект": ["c00", "c01"],
            "targeted follow-up второй аспект": ["c02"],
        },
    )

    assert retriever.retrieve("Двухаспектный вопрос", 60) == ["c02", "c00"]
    assert [query for query, _ in hybrid.calls] == [
        "первый аспект",
        "targeted follow-up второй аспект",
    ]
    history = retriever.last_trace["history"]
    assert len(history) == 3
    raw_text = retriever.store.get_by_id("c00").text
    assert history[0]["observation"]["chunks"][0]["text"] == raw_text
    second_prompt = client.calls[1][0][1]["content"]
    third_prompt = client.calls[2][0][1]["content"]
    assert "первый аспект" in second_prompt
    assert json.dumps(raw_text, ensure_ascii=False) in second_prompt
    assert "targeted follow-up второй аспект" in third_prompt
    assert json.dumps(
        retriever.store.get_by_id("c02").text, ensure_ascii=False
    ) in third_prompt


def test_observations_have_no_read_tool_or_numeric_retrieval_scores() -> None:
    settings = replace(BASE_SETTINGS, per_search_depth=2, backend_raw_hit_budget=4)
    store = ChunkDatabase(make_chunks(1))
    raw_text = store.get_by_id("c00").text
    history = [
        {
            "step": 1,
            "thought": "Оценка текста.",
            "action": {"action": "search", "query": "запрос"},
            "observation": {"chunks": [{"chunk_id": "c00", "text": raw_text}]},
        }
    ]
    messages = build_ar1_messages("Вопрос", history, settings, 1, 2)
    combined = "\n".join(message["content"] for message in messages)
    assert json.dumps(raw_text, ensure_ascii=False) in combined
    assert "987.25" not in combined
    assert '"bm25_score"' not in combined
    assert '"dense_score"' not in combined
    assert '"action":"read"' not in combined
    assert set(history[0]["observation"]["chunks"][0]) == {"chunk_id", "text"}


def test_invalid_unobserved_duplicate_ids_are_rejected_without_backfill() -> None:
    retriever, _, _ = make_retriever(
        [
            action("search", query="поиск"),
            action(
                "finish", selected_chunk_ids=["c00", "unknown", "c01", "c00"]
            ),
        ],
        {"поиск": ["c00", "c01"]},
    )

    assert retriever.retrieve("Вопрос", 1) == ["c00"]
    trace = retriever.last_trace
    assert trace["rejected_selected_chunk_ids"] == ["unknown"]
    assert trace["duplicate_selected_chunk_ids"] == ["c00"]
    assert trace["truncated_selected_chunk_ids"] == ["c01"]
    assert trace["selected_chunk_ids"] == ["c00"]


def test_output_cap_preserves_agent_order() -> None:
    retriever, _, _ = make_retriever(
        [
            action("search", query="поиск"),
            action("finish", selected_chunk_ids=["c02", "c00", "c01"]),
        ],
        {"поиск": ["c00", "c01", "c02"]},
    )

    assert retriever.retrieve("Вопрос", 2) == ["c02", "c00"]
    assert retriever.last_trace["truncated_selected_chunk_ids"] == ["c01"]


def test_zero_selection_and_zero_search_are_allowed() -> None:
    retriever, hybrid, _ = make_retriever(
        [action("finish", selected_chunk_ids=[])], {}
    )
    assert retriever.retrieve("Вопрос", 60) == []
    assert hybrid.calls == []
    assert retriever.last_trace["searches"] == 0
    assert retriever.last_trace["selected_chunk_ids"] == []


def test_invalid_action_retries_once_with_raw_outputs_and_distinct_seed() -> None:
    retriever, hybrid, client = make_retriever(
        [
            "malformed first response",
            action("search", query="поиск после retry"),
            action("finish", selected_chunk_ids=["c00"]),
        ],
        {"поиск после retry": ["c00"]},
    )

    assert retriever.retrieve("Вопрос", 60) == ["c00"]
    trace = retriever.last_trace
    assert hybrid.calls == [("поиск после retry", 15)]
    assert trace["retry_count"] == 1
    assert trace["llm_calls"] == 3
    assert trace["action_attempts"][0]["raw_output"] == "malformed first response"
    assert "parse_error" in trace["action_attempts"][0]
    assert trace["action_attempts"][1]["raw_output"] == action(
        "search", query="поиск после retry"
    )
    first_identity, retry_identity = trace["call_identities"][:2]
    assert first_identity["retry"] == 0
    assert retry_identity["retry"] == 1
    assert first_identity["query"] == retry_identity["query"]
    assert first_identity["step"] == retry_identity["step"] == 1
    assert trace["seeds"][0] != trace["seeds"][1]
    assert client.calls[0][2]["type"] == "json_schema"


def test_repeated_invalid_action_is_technical_failure_and_saves_both_raw_outputs() -> None:
    retriever, hybrid, _ = make_retriever(
        ["malformed first", "malformed second"], {}
    )

    with pytest.raises(ValueError, match="one JSON object"):
        retriever.retrieve("Вопрос", 60)
    trace = retriever.last_trace
    assert hybrid.calls == []
    assert trace["stop_reason"] == "invalid_action"
    assert trace["retry_count"] == 1
    assert trace["llm_calls"] == 2
    assert [
        attempt["raw_output"] for attempt in trace["action_attempts"]
    ] == ["malformed first", "malformed second"]
    assert trace["selected_chunk_ids"] == []


def test_max_searches_triggers_finalize_only_with_current_observed_chunks() -> None:
    retriever, hybrid, client = make_retriever(
        [
            action("search", query="единственный поиск"),
            action("finish", selected_chunk_ids=["c01"]),
        ],
        {"единственный поиск": ["c00", "c01"]},
        max_searches=1,
        per_search_depth=2,
        backend_raw_hit_budget=40,
    )

    assert retriever.retrieve("Вопрос", 60) == ["c01"]
    trace = retriever.last_trace
    assert len(hybrid.calls) == 1
    assert trace["stop_reason"] == "finalize_finish"
    assert trace["finalization"] == {
        "used": True,
        "trigger": "max_searches",
        "status": "completed",
        "llm_calls": 1,
        "retries": 0,
    }
    assert trace["selected_chunk_ids"] == ["c01"]
    finalize_messages, finalize_identity, finalize_format = client.calls[1]
    assert finalize_identity["role"] == "finalize"
    assert finalize_identity["retry"] == 0
    assert finalize_format["json_schema"]["schema"] == AR1_FINISH_ACTION_SCHEMA
    finalize_prompt = finalize_messages[1]["content"]
    assert "Новый search запрещён" in finalize_prompt
    assert json.dumps(
        retriever.store.get_by_id("c00").text, ensure_ascii=False
    ) in finalize_prompt
    assert json.dumps(
        retriever.store.get_by_id("c01").text, ensure_ascii=False
    ) in finalize_prompt


def test_backend_raw_hit_budget_triggers_finalize_without_additional_search() -> None:
    retriever, hybrid, _ = make_retriever(
        [
            action("search", query="поиск"),
            action("finish", selected_chunk_ids=["c00", "c01"]),
        ],
        {"поиск": ["c00", "c01"]},
        max_episode_steps=4,
        max_searches=4,
        per_search_depth=2,
        backend_raw_hit_budget=4,
    )

    assert retriever.retrieve("Вопрос", 60) == ["c00", "c01"]
    trace = retriever.last_trace
    assert len(hybrid.calls) == 1
    assert trace["backend_raw_hits"] == 4
    assert trace["fused_candidate_positions"] == 2
    assert trace["finalization"]["trigger"] == "backend_raw_hit_budget"
    assert trace["stop_reason"] == "finalize_finish"


def test_fused_candidate_budget_independently_triggers_finalize() -> None:
    retriever, hybrid, _ = make_retriever(
        [
            action("search", query="поиск"),
            action("finish", selected_chunk_ids=["c00"]),
        ],
        {"поиск": ["c00", "c01"]},
        per_search_depth=2,
        backend_raw_hit_budget=40,
        fused_candidate_budget=2,
    )

    assert retriever.retrieve("Вопрос", 60) == ["c00"]
    trace = retriever.last_trace
    assert len(hybrid.calls) == 1
    assert trace["backend_raw_hits"] == 4
    assert trace["fused_candidate_positions"] == 2
    assert trace["finalization"]["trigger"] == "fused_candidate_budget"
    assert trace["stop_reason"] == "finalize_finish"


def test_four_full_depth_hybrid_searches_fit_restored_budgets() -> None:
    chunk_ids = tuple(f"c{index:02d}" for index in range(15))
    mapping = {
        f"поиск {index}": AR1SearchResult(
            chunk_ids, {"bm25": 15, "dense": 15}
        )
        for index in range(4)
    }
    retriever, hybrid, _ = make_retriever(
        [
            *(action("search", query=f"поиск {index}") for index in range(4)),
            action("finish", selected_chunk_ids=["c00"]),
        ],
        mapping,
        chunks=make_chunks(15),
    )

    assert retriever.retrieve("Вопрос", 60) == ["c00"]
    trace = retriever.last_trace
    assert len(hybrid.calls) == 4
    assert trace["searches"] == 4
    assert trace["backend_raw_hits"] == 120
    assert trace["fused_candidate_positions"] == 60
    assert trace["safety_limits"]["backend_raw_hit_budget"] == 120
    assert trace["safety_limits"]["fused_candidate_budget"] == 60
    assert trace["finalization"]["trigger"] == "max_searches"
    assert trace["stop_reason"] == "finalize_finish"


def test_episode_limit_forbids_last_step_search_and_finalizes() -> None:
    retriever, hybrid, client = make_retriever(
        [
            action("search", query="первый поиск"),
            action("search", query="запрещённый второй поиск"),
            action("finish", selected_chunk_ids=["c00"]),
        ],
        {
            "первый поиск": ["c00"],
            "запрещённый второй поиск": ["c01"],
        },
        max_episode_steps=2,
        per_search_depth=2,
        backend_raw_hit_budget=40,
    )

    assert retriever.retrieve("Вопрос", 60) == ["c00"]
    assert [query for query, _ in hybrid.calls] == ["первый поиск"]
    assert retriever.last_trace["finalization"]["trigger"] == "max_episode_steps"
    assert client.calls[1][1]["role"] == "react_agent"
    assert client.calls[2][1]["role"] == "finalize"
    assert client.calls[2][2]["json_schema"]["schema"] == AR1_FINISH_ACTION_SCHEMA


def test_failed_finalize_retries_once_and_remains_technical_failure() -> None:
    retriever, hybrid, _ = make_retriever(
        [
            action("search", query="поиск"),
            "malformed finalize first",
            "malformed finalize second",
        ],
        {"поиск": ["c00"]},
        max_searches=1,
        per_search_depth=2,
        backend_raw_hit_budget=40,
    )

    with pytest.raises(ValueError, match="one JSON object"):
        retriever.retrieve("Вопрос", 60)
    trace = retriever.last_trace
    assert len(hybrid.calls) == 1
    assert trace["stop_reason"] == "finalization_failure"
    assert trace["finalization"]["status"] == "failed"
    assert trace["finalization"]["llm_calls"] == 2
    assert trace["finalization"]["retries"] == 1
    assert trace["retry_count"] == 1
    assert trace["selected_chunk_ids"] == []
    assert [
        attempt["raw_output"] for attempt in trace["action_attempts"][1:]
    ] == ["malformed finalize first", "malformed finalize second"]
    finalize_identities = trace["call_identities"][1:]
    assert [identity["retry"] for identity in finalize_identities] == [0, 1]
    assert trace["seeds"][1] != trace["seeds"][2]


def test_deterministic_seeds_bind_full_call_identity() -> None:
    first, _, first_client = make_retriever(
        [
            action("search", query="поиск"),
            action("finish", selected_chunk_ids=["c00"]),
        ],
        {"поиск": ["c00"]},
    )
    second, _, second_client = make_retriever(
        [
            action("search", query="поиск"),
            action("finish", selected_chunk_ids=["c00"]),
        ],
        {"поиск": ["c00"]},
    )
    first.retrieve("Вопрос", 60)
    second.retrieve("Вопрос", 60)

    assert first.last_trace["call_identities"] == second.last_trace["call_identities"]
    assert first.last_trace["seeds"] == second.last_trace["seeds"]
    assert [record["seed"] for record in first_client.call_records] == [
        record["seed"] for record in second_client.call_records
    ]
    assert len(set(first.last_trace["seeds"])) == 2
    identity = dict(query="Вопрос", step=1, role="react_agent", call_index=0)
    seed = ar1_call_seed(0, **identity, retry=0, chunk_id=None)
    assert seed == ar1_call_seed(0, **identity, retry=0, chunk_id=None)
    assert 0 <= seed <= 0x7FFFFFFF
    assert seed != ar1_call_seed(0, **identity, retry=1, chunk_id=None)
    assert seed != ar1_call_seed(0, **identity, retry=0, chunk_id="c00")
    assert seed != ar1_call_seed(1, **identity, retry=0, chunk_id=None)


def test_llama_cpp_client_uses_structured_output_and_configured_sampling() -> None:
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
                            "content": action("finish", selected_chunk_ids=[])
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    settings = replace(BASE_SETTINGS, seed=17)
    client = LlamaCppAR1Client(settings, post=post)
    identity = {
        "query": "Вопрос",
        "step": 2,
        "role": "react_agent",
        "call_index": 1,
        "retry": 0,
        "chunk_id": None,
    }
    messages = [{"role": "user", "content": "Русский запрос"}]
    response_format = ar1_response_format(AR1_ACTION_SCHEMA, "ar1_action")
    result = client.complete(messages, identity, response_format)

    assert json.loads(result)["action"] == "finish"
    url, request = calls[0]
    assert url == settings.endpoint
    assert request["timeout"] == 120.0
    assert request["json"] == {
        "model": "qwen36-35b",
        "messages": messages,
        "response_format": response_format,
        "n": 1,
        "max_tokens": 2048,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_penalty": 1.0,
        "seed": ar1_call_seed(17, **identity),
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    assert client.call_records[0]["query"] == "Вопрос"
    assert client.call_records[0]["step"] == 2
    assert client.call_records[0]["seed"] == ar1_call_seed(17, **identity)
    assert client.call_records[0]["usage"]["completion_tokens"] == 5
    assert client.call_records[0]["latency_ms"] >= 0


def test_model_artifact_size_and_sha256_are_enforced(tmp_path: Path) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"fixed-model")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    settings = replace(
        BASE_SETTINGS,
        llm_artifact_path=str(artifact),
        llm_artifact_size_bytes=artifact.stat().st_size,
        llm_artifact_sha256=digest,
    )
    validate_ar1_model_artifact(settings)
    with pytest.raises(ValueError, match="size mismatch"):
        validate_ar1_model_artifact(replace(settings, llm_artifact_size_bytes=100))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_ar1_model_artifact(replace(settings, llm_artifact_sha256="0" * 64))


def test_b1w_accounting_separates_backend_positions_from_rrf_positions() -> None:
    class ListRetriever:
        def __init__(self, ids):
            self.ids = ids
            self.calls = []

        def retrieve(self, query, top_k):
            self.calls.append((query, top_k))
            return list(self.ids[:top_k])

    bm25 = ListRetriever([f"c{index:02d}" for index in range(10)])
    dense = ListRetriever([f"c{index:02d}" for index in reversed(range(10))])
    hybrid = B1WRetriever(bm25, dense, rrf_k=60)

    result = hybrid.retrieve_with_accounting("запрос", 10)

    assert result.backend_raw_hits == {"bm25": 10, "dense": 10}
    assert result.total_backend_raw_hits == 20
    assert len(result.chunk_ids) == 10
    assert hybrid.retrieve("запрос", 10) == list(result.chunk_ids)


def test_ar1_is_registered_with_shared_b1w_components(benchmark_config) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems = build_systems(benchmark_config, store)
    ar1 = systems["AR-1"]
    assert SYSTEM_NAMES.count("AR-1") == 1
    assert ar1.hybrid is systems["B1W"]
    assert ar1.hybrid.bm25 is systems["BM25"]
    assert ar1.hybrid.dense is systems["Dense-Jina"]
    assert ar1.ar1_config.per_search_depth == 15
    assert ar1.ar1_config.backend_raw_hit_budget == 120
    assert ar1.ar1_config.fused_candidate_budget == 60
    assert not hasattr(ar1.ar1_config, "qrels_path")


def test_ar1_common_runner_integration_manifest_and_diagnostics(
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

    def first(messages):
        return action("search", query="первый поиск")

    def second(messages):
        return action("search", query="второй поиск")

    client = FakeClient(
        [
            first,
            action("finish", selected_chunk_ids=["a"]),
            second,
            action("finish", selected_chunk_ids=["c"]),
        ],
        settings,
    )
    retriever = AR1Retriever(hybrid, store, settings, client=client)
    monkeypatch.setattr(
        "retrieval_eval.ar1.validate_ar1_model_artifact", lambda config: None
    )

    destination = run_evaluation(
        benchmark_config,
        system_names=["AR-1"],
        run_dir=tmp_path / "ar1_integration",
        system_registry={"AR-1": retriever},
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
    per_query = [
        json.loads(line)
        for line in (destination / "per_query_metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    metrics = json.loads((destination / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert [row["candidate_chunk_ids"] for row in predictions] == [["a"], ["c"]]
    assert metrics["systems"]["AR-1"]["Final_Recall@60"] == 0.75
    assert metrics["systems"]["AR-1"]["technical_failures"] == 0
    diagnostics = metrics["systems"]["AR-1"]["diagnostics"]
    assert diagnostics["searches"]["mean"] == 1.0
    assert diagnostics["llm_calls"]["mean"] == 2.0
    assert diagnostics["backend_raw_hits"]["mean"] == 3.0
    assert diagnostics["fused_candidate_positions"]["mean"] == 1.5
    assert diagnostics["retry_calls"]["mean"] == 0.0
    assert diagnostics["stop_reasons"] == {"agent_finish": 2}
    assert diagnostics["finalization"]["statuses"] == {}
    assert diagnostics["selection"]["observed_pool_recall"] == 1.0
    assert diagnostics["selection"]["selected_recall"] == 0.75
    assert diagnostics["selection"]["observed_relevant_retained"] == 0.75
    assert diagnostics["selection"]["retention_denominator_groups"] == 2
    assert diagnostics["selection"]["agent_selection_relevant_losses"] == 1.0
    assert diagnostics["selection"]["lost_relevant_chunk_ids"] == ["b"]
    assert per_query[0]["ar1_selection"] == {
        "observed_pool_recall": 1.0,
        "selected_recall": 0.5,
        "observed_relevant_retained": 0.5,
        "agent_selection_relevant_losses": 1,
        "lost_relevant_chunk_ids": ["b"],
    }
    assert all(row["retriever_trace"]["call_identities"] for row in traces)
    assert all(row["retriever_trace"]["seeds"] for row in traces)
    assert manifest["systems"] == ["AR-1"]
    assert manifest["models"]["ar1"]["name"] == "qwen36-35b"
    ar1 = manifest["retrieval"]["ar1"]
    assert ar1["prompt_sha256"] == ar1_prompt_sha256()
    assert ar1["prompts"] == ar1_prompt_manifest()
    assert ar1["structured_output"]["action_schema_sha256"] == ar1_schema_sha256(
        AR1_ACTION_SCHEMA
    )
    assert ar1["structured_output"]["finish_action_schema_sha256"] == ar1_schema_sha256(
        AR1_FINISH_ACTION_SCHEMA
    )
    assert ar1["structured_output"]["invalid_response_retries"] == 1
    assert ar1["backend"]["fusion"] == "existing-b1w-reciprocal-rank-fusion"
    assert ar1["backend"]["backend_raw_hits"] == "pre-rrf-bm25-plus-dense-positions"
    assert ar1["observations"]["raw_chunk_text"] == "full-unmodified"
    assert ar1["observations"]["numeric_retrieval_scores_exposed_to_llm"] is False
    assert ar1["observations"]["read_tool"] is False
    assert ar1["selection"]["automatic_discovered_backfill"] is False
    assert ar1["generation"]["call_seeds"] == sorted(
        client.call_records,
        key=lambda record: json.dumps(record, sort_keys=True, ensure_ascii=False),
    )
    assert (destination / "config.yaml").is_file()
    assert (destination / "per_query_metrics.jsonl").is_file()


def test_failed_finalize_has_strict_zero_and_post_hoc_observed_recall(
    benchmark_config, tmp_path: Path, monkeypatch
) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    settings = replace(
        BASE_SETTINGS, max_searches=1, per_search_depth=2, backend_raw_hit_budget=40
    )
    hybrid = FakeHybrid(
        {"первый поиск": AR1SearchResult(("a", "b"), {"bm25": 2, "dense": 2})}
    )
    client = FakeClient(
        [
            action("search", query="первый поиск"),
            "malformed finalize first",
            "malformed finalize second",
        ],
        settings,
    )
    retriever = AR1Retriever(hybrid, store, settings, client=client)
    monkeypatch.setattr(
        "retrieval_eval.ar1.validate_ar1_model_artifact", lambda config: None
    )

    destination = run_evaluation(
        benchmark_config,
        system_names=["AR-1"],
        limit=1,
        run_dir=tmp_path / "ar1_failed_finalize",
        system_registry={"AR-1": retriever},
        reranker=IdentityReranker(),
    )

    metrics = json.loads((destination / "metrics.json").read_text(encoding="utf-8"))
    per_query = json.loads(
        (destination / "per_query_metrics.jsonl").read_text(encoding="utf-8").strip()
    )
    trace = json.loads((destination / "traces.jsonl").read_text(encoding="utf-8").strip())
    assert metrics["systems"]["AR-1"]["Final_Recall@60"] == 0.0
    assert metrics["systems"]["AR-1"]["technical_failures"] == 1
    assert per_query["metrics"]["Final_Recall@60"] == 0.0
    assert per_query["ar1_selection"]["observed_pool_recall"] == 1.0
    assert per_query["ar1_selection"]["selected_recall"] == 0.0
    assert per_query["ar1_selection"]["observed_relevant_retained"] == 0.0
    assert per_query["ar1_selection"]["agent_selection_relevant_losses"] == 2
    assert trace["retriever_trace"]["finalization"]["status"] == "failed"
    assert len(trace["retriever_trace"]["action_attempts"]) == 3
