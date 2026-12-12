from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import requests

from common.chunk_store import ChunkDatabase
from retrieval_eval.ar1 import AR1Action, AR1SearchResult, ar1_call_seed
from retrieval_eval.io import file_sha256


AR1_QA_PROMPT_CONFIGURATION = "russian-react-external-qa-json-v1"
AR1_QA_SYSTEM_PROMPT = """Ты — одиночный ReAct-агент для поиска доказательств. Работай только с исходным вопросом, наблюдениями search и обратной связью внешнего QA. Доступны ровно два действия: search и finish.

Действие search принимает сформированный тобой поисковый запрос и возвращает canonical chunk IDs вместе с полным исходным текстом найденных chunks. Оценивай релевантность только по вопросу и содержимому chunks. Если доказательств недостаточно, сформулируй targeted follow-up: новый запрос должен восполнять конкретный пробел, а не повторять предыдущий поиск без изменений. Внешний QA может добавить в историю targeted follow-up и его search observation; учитывай указанные missing facets, но финальный выбор всегда выполняй самостоятельно. Простой вопрос можно завершить после одного search.

Выбирай все observed chunks, релевантные вопросу или его существенным аспектам, включая определения, условия, исключения, сроки и связанные положения. Не ограничивай результат минимальным набором, достаточным для краткого ответа. Не добавляй нерелевантные chunks и не стремись к заданному числу IDs.

На finish верни observed canonical IDs в желаемом порядке убывания релевантности. Не включай не наблюдавшиеся ID и дубли. Допускается пустой список. Не требуй и не выдумывай инструмент чтения: полный raw text уже находится в наблюдении. Числовые retrieval scores отсутствуют и не должны выдумываться.

Все рассуждения и генерируемые поисковые запросы пиши на русском языке. Названия, номера, даты, сокращения, идентификаторы, допустимые латинские обозначения и дословные цитаты сохраняй в исходной форме. Не переводи и не изменяй raw text chunks.

Выводи ровно один JSON-объект без markdown и пояснений в одном из двух форматов:
{"thought":"краткое обоснование","action":"search","query":"поисковый запрос"}
{"thought":"краткое обоснование","action":"finish","selected_chunk_ids":["canonical-id-1","canonical-id-2"]}"""
AR1_QA_USER_PROMPT_TEMPLATE = """Исходный вопрос:
{query}

Текущий шаг: {step} из {max_episode_steps}. Выполнено searches: {searches} из не более чем {max_searches}. Получено backend raw hits: {backend_raw_hits} из не более чем {backend_raw_hit_budget}; fused candidate positions после RRF: {fused_candidate_positions} из не более чем {fused_candidate_budget}. Каждый следующий search запрашивает не более {per_search_depth} позиций в BM25 и не более {per_search_depth} позиций в Dense-Jina до RRF и возвращает не более {per_search_depth} fused positions. Это верхние технические ограничения, а не обязательные количества. На последнем шаге новый search запрещён; при выборе search будет выполнен finalize-only вызов.

История actions, observations и QA feedback:
{history}

Выбери search с targeted follow-up или finish и верни один JSON-объект по заданной схеме."""
AR1_QA_FINALIZE_USER_PROMPT_TEMPLATE = """Исходный вопрос:
{query}

Причина finalization: {trigger}. Новый search запрещён. Используй только текущие observed chunks и самостоятельно выбери 0..60 canonical IDs по retrieval-цели из системной инструкции. Это не discovered-pool fallback и не backfill.

Предыдущие thoughts, actions и QA feedback:
{action_history}

Текущие observed chunks с полным raw text:
{observed_chunks}

Верни только finish JSON-объект по finish-only схеме."""
AR1_QA_SUFFICIENCY_SYSTEM_PROMPT = """Ты — внешний QA-ассессор полноты доказательств для retrieval-agent. Оценивай, покрывают ли переданные agent-selected chunks все существенные evidence aspects исходного вопроса: разыскиваемые факты, определения, условия, исключения, сроки, связи и ограничения, необходимые по смыслу вопроса.

Не генерируй эталонный ответ и не оценивай correctness ответа. Не своди проверку к вопросу «можно ли кратко ответить». Не требуй просмотра или исчерпания всех найденных chunks: оценивай только полноту существенных аспектов в переданной selection. Используй original question, canonical IDs, полный raw text оцениваемых chunks и полную историю предыдущих QA assessments, missing facets и follow-ups. Numeric retrieval scores, qrels и benchmark relevance тебе недоступны и не должны выдумываться. Отдельного read tool нет: полный raw text уже передан.

Если существенный аспект не покрыт, верни sufficient=false, перечисли конкретные missing facets и сформулируй один targeted follow-up поисковый запрос, который восполняет пробел и не повторяет предыдущие follow-ups без необходимости. Если покрытие достаточно, верни sufficient=true, пустой missing_facets и follow_up_query=null. Не добавляй chunk IDs, не изменяй agent selection и не подменяй финальный выбор retrieval-agent.

Все рассуждения, missing facets и поисковые запросы пиши на русском языке. Названия, номера, даты, сокращения, идентификаторы, допустимые латинские обозначения и дословные цитаты сохраняй в исходной форме. Не переводи и не изменяй raw text chunks.

Выводи ровно один JSON-объект без markdown и пояснений:
{"thought":"обоснование полноты","sufficient":false,"missing_facets":["конкретный пробел"],"follow_up_query":"targeted поисковый запрос"}
{"thought":"обоснование полноты","sufficient":true,"missing_facets":[],"follow_up_query":null}"""
AR1_QA_SUFFICIENCY_USER_PROMPT_TEMPLATE = """Проверь полноту существенных evidence aspects исходного вопроса по текущей agent selection с учётом всей QA history.

{payload}

Верни один JSON-объект по схеме QA sufficiency assessment."""
AR1_QA_ACTION_SCHEMA = {
    "type": "object",
    "anyOf": [
        {
            "type": "object",
            "properties": {
                "thought": {"type": "string"},
                "action": {"const": "search"},
                "query": {"type": "string", "minLength": 1},
            },
            "required": ["thought", "action", "query"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "thought": {"type": "string"},
                "action": {"const": "finish"},
                "selected_chunk_ids": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "maxItems": 60,
                },
            },
            "required": ["thought", "action", "selected_chunk_ids"],
            "additionalProperties": False,
        },
    ],
}
AR1_QA_FINISH_ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"const": "finish"},
        "selected_chunk_ids": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "maxItems": 60,
        },
    },
    "required": ["thought", "action", "selected_chunk_ids"],
    "additionalProperties": False,
}
AR1_QA_SUFFICIENCY_SCHEMA = {
    "type": "object",
    "anyOf": [
        {
            "type": "object",
            "properties": {
                "thought": {"type": "string"},
                "sufficient": {"const": False},
                "missing_facets": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "minItems": 1,
                },
                "follow_up_query": {"type": "string", "minLength": 1},
            },
            "required": [
                "thought",
                "sufficient",
                "missing_facets",
                "follow_up_query",
            ],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "thought": {"type": "string"},
                "sufficient": {"const": True},
                "missing_facets": {"type": "array", "maxItems": 0},
                "follow_up_query": {"type": "null"},
            },
            "required": [
                "thought",
                "sufficient",
                "missing_facets",
                "follow_up_query",
            ],
            "additionalProperties": False,
        },
    ],
}


@dataclass(frozen=True)
class AR1QASettings:
    endpoint: str
    model: str
    timeout_seconds: float
    max_episode_steps: int
    max_searches: int
    per_search_depth: int
    backend_raw_hit_budget: int
    fused_candidate_budget: int
    max_qa_rounds: int
    max_tokens: int
    qa_max_tokens: int
    num_generations: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repetition_penalty: float
    seed: int
    enable_thinking: bool
    llm_artifact_path: str | None
    llm_artifact_size_bytes: int | None
    llm_artifact_sha256: str | None

    def __post_init__(self) -> None:
        if self.max_episode_steps < 2:
            raise ValueError("AR-1-QA max_episode_steps must allow search and finish")
        if self.max_searches < 1 or self.per_search_depth < 1:
            raise ValueError("AR-1-QA search limits must be positive")
        if self.per_search_depth > 60:
            raise ValueError("AR-1-QA per-search depth cannot exceed 60")
        if self.backend_raw_hit_budget < 2 * self.per_search_depth:
            raise ValueError("AR-1-QA backend raw-hit budget must allow one hybrid search")
        if self.fused_candidate_budget < self.per_search_depth:
            raise ValueError("AR-1-QA fused-candidate budget must allow one hybrid search")
        if self.max_qa_rounds < 1:
            raise ValueError("AR-1-QA max_qa_rounds must be positive")
        if self.num_generations != 1:
            raise ValueError("AR-1-QA uses exactly one generation per decision")


@dataclass(frozen=True)
class AR1QAAssessment:
    thought: str
    sufficient: bool
    missing_facets: tuple[str, ...] = ()
    follow_up_query: str | None = None


def ar1_qa_response_format(schema: Mapping, name: str) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema},
    }


def ar1_qa_prompt_payload() -> dict[str, str]:
    return {
        "system": AR1_QA_SYSTEM_PROMPT,
        "user_template": AR1_QA_USER_PROMPT_TEMPLATE,
        "finalize_user_template": AR1_QA_FINALIZE_USER_PROMPT_TEMPLATE,
        "qa_system": AR1_QA_SUFFICIENCY_SYSTEM_PROMPT,
        "qa_user_template": AR1_QA_SUFFICIENCY_USER_PROMPT_TEMPLATE,
    }


def ar1_qa_prompt_sha256() -> str:
    serialized = json.dumps(
        ar1_qa_prompt_payload(), ensure_ascii=False, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def ar1_qa_prompt_manifest() -> dict[str, dict[str, str]]:
    return {
        name: {
            "text": prompt,
            "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        }
        for name, prompt in ar1_qa_prompt_payload().items()
    }


def ar1_qa_schema_sha256(schema: Mapping) -> str:
    serialized = json.dumps(schema, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def validate_ar1_qa_model_artifact(config: AR1QASettings) -> None:
    path_value = config.llm_artifact_path
    expected_size = config.llm_artifact_size_bytes
    expected_hash = config.llm_artifact_sha256
    if not path_value or expected_size is None or not expected_hash:
        raise ValueError("AR-1-QA requires a fixed LLM artifact fingerprint")
    path = Path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"Configured LLM artifact not found: {path}")
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"LLM artifact size mismatch: expected {expected_size}, got {actual_size}"
        )
    actual_hash = file_sha256(path)
    if actual_hash != expected_hash:
        raise ValueError(
            f"LLM artifact SHA-256 mismatch: expected {expected_hash}, got {actual_hash}"
        )


def parse_ar1_qa_action(text: str) -> AR1Action:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError("AR-1-QA action must be one JSON object") from error
    if not isinstance(payload, dict):
        raise ValueError("AR-1-QA action must be one JSON object")
    thought = payload.get("thought")
    action = payload.get("action")
    if not isinstance(thought, str) or action not in {"search", "finish"}:
        raise ValueError("AR-1-QA action has an invalid thought or action")
    if action == "search":
        if set(payload) != {"thought", "action", "query"}:
            raise ValueError("AR-1-QA search has unexpected fields")
        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("AR-1-QA search requires a non-empty query")
        return AR1Action(thought=thought, action=action, query=query.strip())
    if set(payload) != {"thought", "action", "selected_chunk_ids"}:
        raise ValueError("AR-1-QA finish has unexpected fields")
    selected = payload.get("selected_chunk_ids")
    if (
        not isinstance(selected, list)
        or len(selected) > 60
        or any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in selected)
    ):
        raise ValueError("AR-1-QA finish requires at most 60 non-empty chunk IDs")
    return AR1Action(
        thought=thought, action=action, selected_chunk_ids=tuple(selected)
    )


def parse_ar1_qa_assessment(text: str) -> AR1QAAssessment:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError("AR-1-QA assessment must be one JSON object") from error
    if not isinstance(payload, dict) or set(payload) != {
        "thought",
        "sufficient",
        "missing_facets",
        "follow_up_query",
    }:
        raise ValueError("AR-1-QA assessment has an invalid schema")
    thought = payload["thought"]
    sufficient = payload["sufficient"]
    missing_facets = payload["missing_facets"]
    follow_up_query = payload["follow_up_query"]
    if not isinstance(thought, str) or not isinstance(sufficient, bool):
        raise ValueError("AR-1-QA assessment has an invalid thought or sufficiency")
    if not isinstance(missing_facets, list) or any(
        not isinstance(facet, str) or not facet.strip() for facet in missing_facets
    ):
        raise ValueError("AR-1-QA missing facets must be non-empty strings")
    facets = tuple(facet.strip() for facet in missing_facets)
    if sufficient:
        if facets or follow_up_query is not None:
            raise ValueError("Sufficient AR-1-QA assessment cannot request a follow-up")
        return AR1QAAssessment(thought=thought, sufficient=True)
    if not facets or not isinstance(follow_up_query, str) or not follow_up_query.strip():
        raise ValueError("Insufficient AR-1-QA assessment requires facet and follow-up")
    return AR1QAAssessment(
        thought=thought,
        sufficient=False,
        missing_facets=facets,
        follow_up_query=follow_up_query.strip(),
    )


def _format_history(history: Sequence[Mapping]) -> str:
    if not history:
        return "(действий ещё не было)"
    blocks = []
    for item in history:
        block = (
            f"Шаг {item['step']}\n"
            f"Мысль: {item['thought']}\n"
            f"Действие: {json.dumps(item['action'], ensure_ascii=False, sort_keys=True)}"
        )
        if item.get("qa_feedback") is not None:
            block += "\nQA feedback: " + json.dumps(
                item["qa_feedback"], ensure_ascii=False, sort_keys=True
            )
        observation = item.get("observation")
        if observation is not None:
            block += "\nНаблюдение: " + json.dumps(
                observation, ensure_ascii=False, sort_keys=True
            )
        blocks.append(block)
    return "\n\n".join(blocks)


def build_ar1_qa_messages(
    query: str,
    history: Sequence[Mapping],
    settings: AR1QASettings,
    searches: int,
    backend_raw_hits: int,
    step: int,
) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("AR-1-QA query must not be empty")
    return [
        {"role": "system", "content": AR1_QA_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": AR1_QA_USER_PROMPT_TEMPLATE.format(
                query=query.strip(),
                step=step,
                max_episode_steps=settings.max_episode_steps,
                searches=searches,
                max_searches=settings.max_searches,
                backend_raw_hits=backend_raw_hits,
                backend_raw_hit_budget=settings.backend_raw_hit_budget,
                fused_candidate_positions=sum(
                    len(item.get("observation", {}).get("chunks", []))
                    for item in history
                    if item.get("observation") is not None
                ),
                fused_candidate_budget=settings.fused_candidate_budget,
                per_search_depth=settings.per_search_depth,
                history=_format_history(history),
            ),
        },
    ]


def build_ar1_qa_finalize_messages(
    query: str,
    history: Sequence[Mapping],
    observed_chunks: Sequence[Mapping],
    trigger: str,
) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("AR-1-QA query must not be empty")
    action_history = []
    for item in history:
        action_history.append(
            {
                "step": item["step"],
                "thought": item["thought"],
                "action": item["action"],
                "qa_feedback": item.get("qa_feedback"),
            }
        )
    return [
        {"role": "system", "content": AR1_QA_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": AR1_QA_FINALIZE_USER_PROMPT_TEMPLATE.format(
                query=query.strip(),
                trigger=trigger,
                action_history=json.dumps(
                    action_history, ensure_ascii=False, sort_keys=True
                ),
                observed_chunks=json.dumps(
                    {"chunks": list(observed_chunks)},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            ),
        },
    ]


def build_ar1_qa_sufficiency_messages(
    query: str,
    selected_chunks: Sequence[Mapping],
    qa_history: Sequence[Mapping],
    round_idx: int,
    max_qa_rounds: int,
) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("AR-1-QA query must not be empty")
    chunks = [
        {"chunk_id": item["chunk_id"], "text": item["text"]}
        for item in selected_chunks
    ]
    history = [
        {
            "round": item["round"],
            "evaluated_chunk_ids": list(item["evaluated_chunk_ids"]),
            "thought": item["thought"],
            "sufficient": item["sufficient"],
            "missing_facets": list(item["missing_facets"]),
            "follow_up_query": item["follow_up_query"],
        }
        for item in qa_history
    ]
    payload = {
        "original_question": query.strip(),
        "round": round_idx,
        "max_qa_rounds": max_qa_rounds,
        "agent_selected_chunks": chunks,
        "qa_history": history,
        "missing_facets_history": [list(item["missing_facets"]) for item in history],
        "previous_follow_ups": [item["follow_up_query"] for item in history],
    }
    return [
        {"role": "system", "content": AR1_QA_SUFFICIENCY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": AR1_QA_SUFFICIENCY_USER_PROMPT_TEMPLATE.format(
                payload=json.dumps(payload, ensure_ascii=False, sort_keys=True)
            ),
        },
    ]


class LlamaCppAR1QAClient:
    def __init__(self, config: AR1QASettings, post=None):
        self.config = config
        self._post = post or requests.post
        self.call_records: list[dict] = []

    def complete(
        self,
        messages: list[dict[str, str]],
        identity: dict,
        response_format: Mapping,
    ) -> str:
        seed = ar1_call_seed(self.config.seed, **identity)
        record = {**identity, "seed": seed}
        self.call_records.append(record)
        started = time.perf_counter()
        max_tokens = (
            self.config.qa_max_tokens
            if identity["role"] == "qa_sufficiency"
            else self.config.max_tokens
        )
        try:
            response = self._post(
                self.config.endpoint,
                headers={"Content-Type": "application/json"},
                json={
                    "model": self.config.model,
                    "messages": messages,
                    "response_format": response_format,
                    "n": self.config.num_generations,
                    "max_tokens": max_tokens,
                    "temperature": self.config.temperature,
                    "top_p": self.config.top_p,
                    "top_k": self.config.top_k,
                    "min_p": self.config.min_p,
                    "presence_penalty": self.config.presence_penalty,
                    "repeat_penalty": self.config.repetition_penalty,
                    "seed": seed,
                    "chat_template_kwargs": {
                        "enable_thinking": self.config.enable_thinking
                    },
                    "stream": False,
                },
                timeout=self.config.timeout_seconds,
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"AR-1-QA HTTP {response.status_code}: {response.text[:500]}"
                )
            payload = response.json()
            choices = payload.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                raise RuntimeError("AR-1-QA response has an unexpected choice count")
            choice = choices[0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("AR-1-QA generation was truncated")
            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("AR-1-QA response has no structured output text")
            usage = payload.get("usage")
            if isinstance(usage, dict):
                record["usage"] = usage
            return content.strip()
        except Exception as error:
            record["technical_failure"] = type(error).__name__
            raise
        finally:
            record["latency_ms"] = (time.perf_counter() - started) * 1000


class AR1QASufficiencyJudge:
    def __init__(self, settings: AR1QASettings, client):
        self.settings = settings
        self.client = client

    def assess(
        self,
        query: str,
        selected_chunks: Sequence[Mapping],
        qa_history: Sequence[Mapping],
        round_idx: int,
        call_index: int,
        request: Callable,
    ) -> tuple[AR1QAAssessment, str]:
        messages = build_ar1_qa_sufficiency_messages(
            query,
            selected_chunks,
            qa_history,
            round_idx,
            self.settings.max_qa_rounds,
        )
        identity = {
            "query": query,
            "step": round_idx,
            "role": "qa_sufficiency",
            "call_index": call_index,
            "chunk_id": None,
        }
        return request(
            messages,
            identity,
            ar1_qa_response_format(
                AR1_QA_SUFFICIENCY_SCHEMA, "ar1_qa_sufficiency_assessment"
            ),
            parse_ar1_qa_assessment,
        )


class AR1QAAgent:
    def __init__(
        self,
        settings: AR1QASettings,
        store: ChunkDatabase,
        search: Callable[[str, int], AR1SearchResult],
        client,
        qa_judge=None,
    ):
        self.settings = settings
        self.store = store
        self.search = search
        self.client = client
        self.qa_judge = qa_judge or AR1QASufficiencyJudge(settings, client)
        self.last_trace: dict = {}

    def _validate_hits(self, raw_hits: Sequence[str]) -> list[str]:
        if isinstance(raw_hits, (str, bytes)) or not isinstance(raw_hits, Sequence):
            raise TypeError("AR-1-QA search must return a sequence of chunk IDs")
        hits = list(raw_hits)
        if len(hits) > self.settings.per_search_depth:
            raise ValueError("AR-1-QA search exceeded the configured per-search depth")
        if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in hits):
            raise TypeError("AR-1-QA search returned an invalid chunk ID")
        if len(hits) != len(set(hits)):
            raise ValueError("AR-1-QA search returned duplicate IDs within one observation")
        unknown = [
            chunk_id for chunk_id in hits if self.store.get_by_id(chunk_id) is None
        ]
        if unknown:
            raise ValueError(f"AR-1-QA search returned unknown chunk IDs: {unknown[:5]}")
        return hits

    def _request(
        self,
        messages: list[dict[str, str]],
        identity: dict,
        response_format: dict,
        parser: Callable,
    ) -> tuple[object, str]:
        is_qa = identity["role"] == "qa_sufficiency"
        for retry in (0, 1):
            attempt_identity = {**identity, "retry": retry}
            seed = ar1_call_seed(self.settings.seed, **attempt_identity)
            self.last_trace["call_identities"].append(attempt_identity)
            self.last_trace["seeds"].append(seed)
            self.last_trace["llm_calls"] = len(self.last_trace["call_identities"])
            if is_qa:
                self.last_trace["qa_llm_calls"] += 1
            if identity["role"] == "finalize":
                self.last_trace["finalization"]["llm_calls"] += 1
            raw_output = self.client.complete(
                messages, attempt_identity, response_format
            )
            attempt = {
                "identity": attempt_identity,
                "seed": seed,
                "raw_output": raw_output,
            }
            target = (
                self.last_trace["qa_attempts"]
                if is_qa
                else self.last_trace["action_attempts"]
            )
            target.append(attempt)
            try:
                parsed = parser(raw_output)
                if identity["role"] == "finalize" and parsed.action != "finish":
                    raise ValueError("AR-1-QA finalize-only response must be finish")
            except ValueError as error:
                attempt["parse_error"] = str(error)
                if retry == 0:
                    self.last_trace["retry_count"] += 1
                    if is_qa:
                        self.last_trace["qa_retry_count"] += 1
                    if identity["role"] == "finalize":
                        self.last_trace["finalization"]["retries"] += 1
                    continue
                raise
            attempt["parsed_output"] = (
                "sufficient" if is_qa and parsed.sufficient else
                "insufficient" if is_qa else parsed.action
            )
            return parsed, raw_output
        raise RuntimeError("AR-1-QA retry state is unreachable")

    def _select(self, action: AR1Action, top_k: int) -> list[str]:
        observed = set(self.last_trace["observed_chunk_ids"])
        selected: list[str] = []
        requested = set()
        for chunk_id in action.selected_chunk_ids:
            if chunk_id in requested:
                self.last_trace["duplicate_selected_chunk_ids"].append(chunk_id)
                continue
            requested.add(chunk_id)
            if chunk_id not in observed:
                self.last_trace["rejected_selected_chunk_ids"].append(chunk_id)
                continue
            if len(selected) >= top_k:
                self.last_trace["truncated_selected_chunk_ids"].append(chunk_id)
                continue
            selected.append(chunk_id)
        self.last_trace["selected_chunk_ids"] = selected
        return selected

    def _record_finish(
        self,
        history: list[dict],
        step: int,
        action: AR1Action,
        raw_output: str,
        role: str = "react_agent",
        trigger: str | None = None,
    ) -> None:
        item = {
            "step": step,
            "thought": action.thought,
            "action": {
                "action": "finish",
                "selected_chunk_ids": list(action.selected_chunk_ids),
            },
            "observation": None,
            "raw_output": raw_output,
            "role": role,
        }
        if trigger is not None:
            item["trigger"] = trigger
        history.append(item)

    def _finalize(
        self,
        query: str,
        history: list[dict],
        top_k: int,
        step: int,
        trigger: str,
    ) -> list[str]:
        self.last_trace["finalization"].update(
            {"used": True, "trigger": trigger, "status": "running"}
        )
        observed_chunks = [
            {
                "chunk_id": chunk_id,
                "text": self.store.get_by_id(chunk_id).text,
            }
            for chunk_id in self.last_trace["observed_chunk_ids"]
        ]
        messages = build_ar1_qa_finalize_messages(
            query, history, observed_chunks, trigger
        )
        identity = {
            "query": query,
            "step": step,
            "role": "finalize",
            "call_index": len(self.last_trace["call_identities"]),
            "chunk_id": None,
        }
        try:
            action, raw_output = self._request(
                messages,
                identity,
                ar1_qa_response_format(
                    AR1_QA_FINISH_ACTION_SCHEMA, "ar1_qa_finish_action"
                ),
                parse_ar1_qa_action,
            )
        except Exception:
            self.last_trace["finalization"]["status"] = "failed"
            self.last_trace["stop_reason"] = "finalization_failure"
            raise
        self._record_finish(
            history, step, action, raw_output, role="finalize", trigger=trigger
        )
        selected = self._select(action, top_k)
        self.last_trace["finalization"]["status"] = "completed"
        return selected

    def _budget_trigger(self) -> str | None:
        if self.last_trace["searches"] >= self.settings.max_searches:
            return "max_searches"
        next_backend_hits = 2 * self.settings.per_search_depth
        if (
            self.last_trace["backend_raw_hits"] + next_backend_hits
            > self.settings.backend_raw_hit_budget
        ):
            return "backend_raw_hit_budget"
        if (
            self.last_trace["fused_candidate_positions"]
            + self.settings.per_search_depth
            > self.settings.fused_candidate_budget
        ):
            return "fused_candidate_budget"
        return None

    def _perform_search(
        self,
        history: list[dict],
        step: int,
        thought: str,
        search_query: str,
        raw_output: str,
        role: str,
        qa_assessment: AR1QAAssessment | None = None,
    ) -> None:
        search_result = self.search(search_query, self.settings.per_search_depth)
        if not isinstance(search_result, AR1SearchResult):
            raise TypeError("AR-1-QA hybrid search must return AR1SearchResult")
        if any(
            count > self.settings.per_search_depth
            for count in search_result.backend_raw_hits.values()
        ):
            raise ValueError("AR-1-QA backend exceeded the configured per-search depth")
        hits = self._validate_hits(search_result.chunk_ids)
        self.last_trace["searches"] += 1
        self.last_trace["backend_raw_hits"] += search_result.total_backend_raw_hits
        for backend, count in search_result.backend_raw_hits.items():
            self.last_trace["backend_raw_hits_by_backend"][backend] += count
        self.last_trace["fused_candidate_positions"] += len(hits)
        self.last_trace["fused_candidate_chunk_ids"].extend(hits)
        discovered = set(self.last_trace["discovered_chunk_ids"])
        observed = set(self.last_trace["observed_chunk_ids"])
        new_chunk_ids = []
        observation_chunks = []
        for chunk_id in hits:
            if chunk_id not in discovered:
                discovered.add(chunk_id)
                self.last_trace["discovered_chunk_ids"].append(chunk_id)
                new_chunk_ids.append(chunk_id)
            if chunk_id not in observed:
                observed.add(chunk_id)
                self.last_trace["observed_chunk_ids"].append(chunk_id)
            observation_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": self.store.get_by_id(chunk_id).text,
                }
            )
        observation = {"chunks": observation_chunks}
        origin = "qa_follow_up" if qa_assessment is not None else "react_agent"
        item = {
            "step": step,
            "thought": thought,
            "action": {"action": "search", "query": search_query, "origin": origin},
            "observation": observation,
            "raw_output": raw_output,
            "role": role,
        }
        if qa_assessment is not None:
            item["qa_feedback"] = {
                "sufficient": qa_assessment.sufficient,
                "missing_facets": list(qa_assessment.missing_facets),
                "follow_up_query": qa_assessment.follow_up_query,
            }
        history.append(item)
        search_record = {
            "step": step,
            "query": search_query,
            "origin": origin,
            "backend_raw_hits": {
                **search_result.backend_raw_hits,
                "total": search_result.total_backend_raw_hits,
            },
            "fused_candidate_positions": len(hits),
            "fused_candidate_chunk_ids": hits,
            "new_chunk_ids": new_chunk_ids,
        }
        if qa_assessment is not None:
            search_record["qa_round"] = self.last_trace["qa_rounds"]
        self.last_trace["search_history"].append(search_record)

    def _qa_or_follow_up(
        self,
        query: str,
        history: list[dict],
        selected: list[str],
        step: int,
        blocked_reason: str | None = None,
    ) -> list[str] | None:
        round_idx = self.last_trace["qa_rounds"] + 1
        selected_chunks = [
            {"chunk_id": chunk_id, "text": self.store.get_by_id(chunk_id).text}
            for chunk_id in selected
        ]
        try:
            assessment, raw_output = self.qa_judge.assess(
                query,
                selected_chunks,
                self.last_trace["qa_assessments"],
                round_idx,
                len(self.last_trace["call_identities"]),
                self._request,
            )
        except Exception:
            self.last_trace["stop_reason"] = "invalid_qa_assessment"
            raise
        self.last_trace["qa_rounds"] = round_idx
        record = {
            "round": round_idx,
            "evaluated_chunk_ids": list(selected),
            "thought": assessment.thought,
            "sufficient": assessment.sufficient,
            "missing_facets": list(assessment.missing_facets),
            "follow_up_query": assessment.follow_up_query,
            "raw_output": raw_output,
        }
        self.last_trace["qa_assessments"].append(record)
        self.last_trace["candidate_selected_chunk_ids_by_round"].append(list(selected))
        if assessment.sufficient:
            self.last_trace["stop_reason"] = "qa_sufficient_finish"
            return selected
        if round_idx >= self.settings.max_qa_rounds:
            self.last_trace["stop_reason"] = "qa_round_budget"
            return selected
        budget_trigger = self._budget_trigger()
        if blocked_reason is not None or budget_trigger is not None:
            self.last_trace["stop_reason"] = blocked_reason or "qa_search_budget"
            self.last_trace["stop_details"] = {"search_budget_trigger": budget_trigger}
            return selected
        if step >= self.settings.max_episode_steps:
            self.last_trace["stop_reason"] = "qa_episode_budget"
            return selected
        follow_up_query = assessment.follow_up_query
        assert follow_up_query is not None
        self.last_trace["qa_follow_ups"].append(
            {"round": round_idx, "query": follow_up_query}
        )
        self._perform_search(
            history,
            step,
            assessment.thought,
            follow_up_query,
            raw_output,
            "qa_sufficiency",
            assessment,
        )
        return None

    def run(self, query: str, top_k: int) -> list[str]:
        if not query.strip():
            raise ValueError("AR-1-QA query must not be empty")
        if not 1 <= top_k <= 60:
            raise ValueError("AR-1-QA output cap must be between 1 and 60")
        history: list[dict] = []
        self.last_trace = {
            "schema_version": 1,
            "original_query": query,
            "history": history,
            "search_history": [],
            "backend_raw_hits": 0,
            "backend_raw_hits_by_backend": {"bm25": 0, "dense": 0},
            "fused_candidate_positions": 0,
            "fused_candidate_chunk_ids": [],
            "discovered_chunk_ids": [],
            "observed_chunk_ids": [],
            "selected_chunk_ids": [],
            "candidate_selected_chunk_ids_by_round": [],
            "rejected_selected_chunk_ids": [],
            "duplicate_selected_chunk_ids": [],
            "truncated_selected_chunk_ids": [],
            "stop_reason": None,
            "stop_details": {},
            "searches": 0,
            "llm_calls": 0,
            "retry_count": 0,
            "action_attempts": [],
            "call_identities": [],
            "seeds": [],
            "qa_rounds": 0,
            "qa_assessments": [],
            "qa_attempts": [],
            "qa_follow_ups": [],
            "qa_llm_calls": 0,
            "qa_retry_count": 0,
            "finalization": {
                "used": False,
                "trigger": None,
                "status": "not_used",
                "llm_calls": 0,
                "retries": 0,
            },
            "safety_limits": {
                "max_episode_steps": self.settings.max_episode_steps,
                "max_searches": self.settings.max_searches,
                "per_search_depth": self.settings.per_search_depth,
                "backend_raw_hit_budget": self.settings.backend_raw_hit_budget,
                "backend_raw_hit_budget_unit": "pre-rrf-bm25-plus-dense-positions",
                "fused_candidate_budget": self.settings.fused_candidate_budget,
                "fused_candidate_budget_unit": "post-rrf-fused-positions",
                "max_qa_rounds": self.settings.max_qa_rounds,
            },
        }
        for step in range(1, self.settings.max_episode_steps + 1):
            budget_trigger = self._budget_trigger()
            if budget_trigger is not None:
                selected = self._finalize(query, history, top_k, step, budget_trigger)
                result = self._qa_or_follow_up(
                    query, history, selected, step, "qa_search_budget"
                )
                assert result is not None
                return result
            messages = build_ar1_qa_messages(
                query,
                history,
                self.settings,
                self.last_trace["searches"],
                self.last_trace["backend_raw_hits"],
                step,
            )
            identity = {
                "query": query,
                "step": step,
                "role": "react_agent",
                "call_index": len(self.last_trace["call_identities"]),
                "chunk_id": None,
            }
            try:
                action, raw_output = self._request(
                    messages,
                    identity,
                    ar1_qa_response_format(AR1_QA_ACTION_SCHEMA, "ar1_qa_action"),
                    parse_ar1_qa_action,
                )
            except Exception:
                self.last_trace["stop_reason"] = "invalid_action"
                raise
            if action.action == "finish":
                self._record_finish(history, step, action, raw_output)
                selected = self._select(action, top_k)
                result = self._qa_or_follow_up(query, history, selected, step)
                if result is not None:
                    return result
                continue
            if step == self.settings.max_episode_steps:
                selected = self._finalize(
                    query, history, top_k, step, "max_episode_steps"
                )
                result = self._qa_or_follow_up(
                    query, history, selected, step, "qa_episode_budget"
                )
                assert result is not None
                return result
            search_query = action.query
            assert search_query is not None
            self._perform_search(
                history, step, action.thought, search_query, raw_output, "react_agent"
            )
        raise RuntimeError("AR-1-QA episode state is unreachable")


class AR1QARetriever:
    def __init__(
        self,
        hybrid,
        store: ChunkDatabase,
        settings: AR1QASettings,
        client=None,
        qa_judge=None,
    ):
        self.hybrid = hybrid
        self.store = store
        self.ar1_qa_config = settings
        self.client = client or LlamaCppAR1QAClient(settings)
        self.agent = AR1QAAgent(
            settings,
            store,
            hybrid.retrieve_with_accounting,
            self.client,
            qa_judge=qa_judge,
        )
        self.last_trace = None

    @property
    def call_records(self) -> list[dict]:
        return list(getattr(self.client, "call_records", []))

    def initialize(self) -> None:
        validate_ar1_qa_model_artifact(self.ar1_qa_config)
        self.hybrid.initialize()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        started = time.perf_counter()
        try:
            return self.agent.run(query, top_k)
        finally:
            self.last_trace = self.agent.last_trace
            self.last_trace["latency_ms"] = (time.perf_counter() - started) * 1000
