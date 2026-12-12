from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import requests

from common.chunk_store import ChunkDatabase
from retrieval_eval.io import file_sha256


AR1_PROMPT_CONFIGURATION = "russian-react-json-v3"
AR1_SYSTEM_PROMPT = """Ты — одиночный ReAct-агент для поиска доказательств. Работай только с исходным вопросом и наблюдениями search. Доступны ровно два действия: search и finish.

Действие search принимает сформированный тобой поисковый запрос и возвращает canonical chunk IDs вместе с полным исходным текстом найденных chunks. Оценивай релевантность только по вопросу и содержимому chunks. Если доказательств недостаточно, сформулируй targeted follow-up: новый запрос должен восполнять конкретный пробел, а не повторять предыдущий поиск без изменений. Когда доказательства достаточны или дальнейший поиск не нужен, выбери finish. Простой вопрос можно завершить после одного search.

Выбирай все observed chunks, релевантные вопросу или его существенным аспектам, включая определения, условия, исключения, сроки и связанные положения. Не ограничивай результат минимальным набором, достаточным для краткого ответа. Не добавляй нерелевантные chunks и не стремись к заданному числу IDs.

На finish верни observed canonical IDs в желаемом порядке убывания релевантности. Не включай не наблюдавшиеся ID и дубли. Допускается пустой список. Не требуй и не выдумывай инструмент чтения: полный raw text уже находится в наблюдении. Числовые retrieval scores отсутствуют и не должны выдумываться.

Все рассуждения и генерируемые поисковые запросы пиши на русском языке. Названия, номера, даты, сокращения, идентификаторы, допустимые латинские обозначения и дословные цитаты сохраняй в исходной форме. Не переводи и не изменяй raw text chunks.

Выводи ровно один JSON-объект без markdown и пояснений в одном из двух форматов:
{"thought":"краткое обоснование","action":"search","query":"поисковый запрос"}
{"thought":"краткое обоснование","action":"finish","selected_chunk_ids":["canonical-id-1","canonical-id-2"]}"""
AR1_USER_PROMPT_TEMPLATE = """Исходный вопрос:
{query}

Текущий шаг: {step} из {max_episode_steps}. Выполнено searches: {searches} из не более чем {max_searches}. Получено backend raw hits: {backend_raw_hits} из не более чем {backend_raw_hit_budget}; fused candidate positions после RRF: {fused_candidate_positions} из не более чем {fused_candidate_budget}. Каждый следующий search запрашивает не более {per_search_depth} позиций в BM25 и не более {per_search_depth} позиций в Dense-Jina до RRF и возвращает не более {per_search_depth} fused positions. Это верхние технические ограничения, а не обязательные количества. На последнем шаге новый search запрещён; при выборе search будет выполнен finalize-only вызов.

История actions и observations:
{history}

Выбери search с targeted follow-up или finish и верни один JSON-объект по заданной схеме."""
AR1_FINALIZE_USER_PROMPT_TEMPLATE = """Исходный вопрос:
{query}

Причина finalization: {trigger}. Новый search запрещён. Используй только текущие observed chunks и самостоятельно выбери 0..60 canonical IDs по retrieval-цели из системной инструкции. Это не discovered-pool fallback и не backfill.

Предыдущие thoughts и actions:
{action_history}

Текущие observed chunks с полным raw text:
{observed_chunks}

Верни только finish JSON-объект по finish-only схеме."""
AR1_ACTION_SCHEMA = {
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
AR1_FINISH_ACTION_SCHEMA = {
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


@dataclass(frozen=True)
class AR1Settings:
    endpoint: str
    model: str
    timeout_seconds: float
    max_episode_steps: int
    max_searches: int
    per_search_depth: int
    backend_raw_hit_budget: int
    fused_candidate_budget: int
    max_tokens: int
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
            raise ValueError("AR-1 max_episode_steps must allow search and finish")
        if self.max_searches < 1 or self.per_search_depth < 1:
            raise ValueError("AR-1 search limits must be positive")
        if self.per_search_depth > 60:
            raise ValueError("AR-1 per-search depth cannot exceed 60")
        if self.backend_raw_hit_budget < 2 * self.per_search_depth:
            raise ValueError("AR-1 backend raw-hit budget must allow one hybrid search")
        if self.fused_candidate_budget < self.per_search_depth:
            raise ValueError("AR-1 fused-candidate budget must allow one hybrid search")
        if self.num_generations != 1:
            raise ValueError("AR-1 uses exactly one generation per decision")


@dataclass(frozen=True)
class AR1Action:
    thought: str
    action: str
    query: str | None = None
    selected_chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class AR1SearchResult:
    chunk_ids: tuple[str, ...]
    backend_raw_hits: dict[str, int]

    def __post_init__(self) -> None:
        if set(self.backend_raw_hits) != {"bm25", "dense"}:
            raise ValueError("AR-1 requires BM25 and Dense-Jina raw-hit accounting")
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in self.backend_raw_hits.values()
        ):
            raise ValueError("AR-1 backend raw-hit counts must be non-negative integers")

    @property
    def total_backend_raw_hits(self) -> int:
        return sum(self.backend_raw_hits.values())


def ar1_response_format(schema: Mapping, name: str) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema},
    }


def ar1_prompt_payload() -> dict[str, str]:
    return {
        "system": AR1_SYSTEM_PROMPT,
        "user_template": AR1_USER_PROMPT_TEMPLATE,
        "finalize_user_template": AR1_FINALIZE_USER_PROMPT_TEMPLATE,
    }


def ar1_prompt_sha256() -> str:
    serialized = json.dumps(
        ar1_prompt_payload(), ensure_ascii=False, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def ar1_prompt_manifest() -> dict[str, dict[str, str]]:
    return {
        name: {
            "text": prompt,
            "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        }
        for name, prompt in ar1_prompt_payload().items()
    }


def ar1_schema_sha256(schema: Mapping) -> str:
    serialized = json.dumps(schema, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def validate_ar1_model_artifact(config: AR1Settings) -> None:
    path_value = config.llm_artifact_path
    expected_size = config.llm_artifact_size_bytes
    expected_hash = config.llm_artifact_sha256
    if not path_value or expected_size is None or not expected_hash:
        raise ValueError("AR-1 requires a fixed LLM artifact fingerprint")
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


def ar1_call_seed(
    seed: int,
    query: str,
    step: int,
    role: str,
    call_index: int,
    retry: int = 0,
    chunk_id: str | None = None,
) -> int:
    identity = {
        "query": query,
        "step": step,
        "role": role,
        "call_index": call_index,
        "retry": retry,
        "chunk_id": chunk_id,
    }
    serialized = json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    digest = int.from_bytes(hashlib.sha256(serialized).digest()[:8], "big")
    return (seed + digest) & 0x7FFFFFFF


def parse_ar1_action(text: str) -> AR1Action:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError("AR-1 action must be one JSON object") from error
    if not isinstance(payload, dict):
        raise ValueError("AR-1 action must be one JSON object")
    thought = payload.get("thought")
    action = payload.get("action")
    if not isinstance(thought, str) or action not in {"search", "finish"}:
        raise ValueError("AR-1 action has an invalid thought or action")
    if action == "search":
        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("AR-1 search requires a non-empty query")
        return AR1Action(thought=thought, action=action, query=query.strip())
    selected = payload.get("selected_chunk_ids")
    if not isinstance(selected, list) or any(
        not isinstance(chunk_id, str) or not chunk_id for chunk_id in selected
    ):
        raise ValueError("AR-1 finish requires a list of non-empty chunk IDs")
    return AR1Action(
        thought=thought, action=action, selected_chunk_ids=tuple(selected)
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
        observation = item.get("observation")
        if observation is not None:
            block += "\nНаблюдение: " + json.dumps(
                observation, ensure_ascii=False, sort_keys=True
            )
        blocks.append(block)
    return "\n\n".join(blocks)


def build_ar1_messages(
    query: str,
    history: Sequence[Mapping],
    settings: AR1Settings,
    searches: int,
    backend_raw_hits: int,
) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("AR-1 query must not be empty")
    return [
        {"role": "system", "content": AR1_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": AR1_USER_PROMPT_TEMPLATE.format(
                query=query.strip(),
                step=len(history) + 1,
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


def build_ar1_finalize_messages(
    query: str,
    history: Sequence[Mapping],
    observed_chunks: Sequence[Mapping],
    trigger: str,
) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("AR-1 query must not be empty")
    action_history = [
        {
            "step": item["step"],
            "thought": item["thought"],
            "action": item["action"],
        }
        for item in history
    ]
    return [
        {"role": "system", "content": AR1_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": AR1_FINALIZE_USER_PROMPT_TEMPLATE.format(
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


class LlamaCppAR1Client:
    def __init__(self, config: AR1Settings, post=None):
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
        try:
            response = self._post(
                self.config.endpoint,
                headers={"Content-Type": "application/json"},
                json={
                    "model": self.config.model,
                    "messages": messages,
                    "response_format": response_format,
                    "n": self.config.num_generations,
                    "max_tokens": self.config.max_tokens,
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
                    f"AR-1 HTTP {response.status_code}: {response.text[:500]}"
                )
            payload = response.json()
            choices = payload.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                raise RuntimeError("AR-1 response has an unexpected choice count")
            choice = choices[0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("AR-1 generation was truncated")
            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("AR-1 response has no action text")
            usage = payload.get("usage")
            if isinstance(usage, dict):
                record["usage"] = usage
            return content.strip()
        except Exception as error:
            record["technical_failure"] = type(error).__name__
            raise
        finally:
            record["latency_ms"] = (time.perf_counter() - started) * 1000


class AR1Agent:
    def __init__(
        self,
        settings: AR1Settings,
        store: ChunkDatabase,
        search: Callable[[str, int], AR1SearchResult],
        client,
    ):
        self.settings = settings
        self.store = store
        self.search = search
        self.client = client
        self.last_trace: dict = {}

    def _validate_hits(self, raw_hits: Sequence[str]) -> list[str]:
        if isinstance(raw_hits, (str, bytes)) or not isinstance(raw_hits, Sequence):
            raise TypeError("AR-1 search must return a sequence of chunk IDs")
        hits = list(raw_hits)
        if len(hits) > self.settings.per_search_depth:
            raise ValueError("AR-1 search exceeded the configured per-search depth")
        if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in hits):
            raise TypeError("AR-1 search returned an invalid chunk ID")
        if len(hits) != len(set(hits)):
            raise ValueError("AR-1 search returned duplicate IDs within one observation")
        unknown = [
            chunk_id for chunk_id in hits if self.store.get_by_id(chunk_id) is None
        ]
        if unknown:
            raise ValueError(f"AR-1 search returned unknown chunk IDs: {unknown[:5]}")
        return hits

    def _request_action(
        self,
        messages: list[dict[str, str]],
        identity: dict,
        response_format: dict,
    ) -> tuple[AR1Action, str]:
        for retry in (0, 1):
            attempt_identity = {**identity, "retry": retry}
            seed = ar1_call_seed(self.settings.seed, **attempt_identity)
            self.last_trace["call_identities"].append(attempt_identity)
            self.last_trace["seeds"].append(seed)
            self.last_trace["llm_calls"] = len(self.last_trace["call_identities"])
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
            self.last_trace["action_attempts"].append(attempt)
            try:
                action = parse_ar1_action(raw_output)
                if identity["role"] == "finalize" and action.action != "finish":
                    raise ValueError("AR-1 finalize-only response must be finish")
            except ValueError as error:
                attempt["parse_error"] = str(error)
                if retry == 0:
                    self.last_trace["retry_count"] += 1
                    if identity["role"] == "finalize":
                        self.last_trace["finalization"]["retries"] += 1
                    continue
                raise
            attempt["parsed_action"] = action.action
            return action, raw_output
        raise RuntimeError("AR-1 retry state is unreachable")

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
        messages = build_ar1_finalize_messages(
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
            action, raw_output = self._request_action(
                messages,
                identity,
                ar1_response_format(AR1_FINISH_ACTION_SCHEMA, "ar1_finish_action"),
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
        self.last_trace["stop_reason"] = "finalize_finish"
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

    def run(self, query: str, top_k: int) -> list[str]:
        if not query.strip():
            raise ValueError("AR-1 query must not be empty")
        if not 1 <= top_k <= 60:
            raise ValueError("AR-1 output cap must be between 1 and 60")
        history: list[dict] = []
        self.last_trace = {
            "schema_version": 2,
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
            "rejected_selected_chunk_ids": [],
            "duplicate_selected_chunk_ids": [],
            "truncated_selected_chunk_ids": [],
            "stop_reason": None,
            "searches": 0,
            "llm_calls": 0,
            "retry_count": 0,
            "action_attempts": [],
            "call_identities": [],
            "seeds": [],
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
            },
        }
        discovered = set()
        observed = set()
        for step in range(1, self.settings.max_episode_steps + 1):
            budget_trigger = self._budget_trigger()
            if budget_trigger is not None:
                return self._finalize(query, history, top_k, step, budget_trigger)
            messages = build_ar1_messages(
                query,
                history,
                self.settings,
                self.last_trace["searches"],
                self.last_trace["backend_raw_hits"],
            )
            identity = {
                "query": query,
                "step": step,
                "role": "react_agent",
                "call_index": step - 1,
                "chunk_id": None,
            }
            try:
                action, raw_output = self._request_action(
                    messages,
                    identity,
                    ar1_response_format(AR1_ACTION_SCHEMA, "ar1_action"),
                )
            except Exception:
                self.last_trace["stop_reason"] = "invalid_action"
                raise
            if action.action == "finish":
                self._record_finish(history, step, action, raw_output)
                selected = self._select(action, top_k)
                self.last_trace["stop_reason"] = "agent_finish"
                return selected
            if step == self.settings.max_episode_steps:
                return self._finalize(
                    query, history, top_k, step, "max_episode_steps"
                )
            search_query = action.query
            assert search_query is not None
            search_result = self.search(search_query, self.settings.per_search_depth)
            if not isinstance(search_result, AR1SearchResult):
                raise TypeError("AR-1 hybrid search must return AR1SearchResult")
            if any(
                count > self.settings.per_search_depth
                for count in search_result.backend_raw_hits.values()
            ):
                raise ValueError("AR-1 backend exceeded the configured per-search depth")
            hits = self._validate_hits(search_result.chunk_ids)
            self.last_trace["searches"] += 1
            self.last_trace["backend_raw_hits"] += search_result.total_backend_raw_hits
            for backend, count in search_result.backend_raw_hits.items():
                self.last_trace["backend_raw_hits_by_backend"][backend] += count
            self.last_trace["fused_candidate_positions"] += len(hits)
            self.last_trace["fused_candidate_chunk_ids"].extend(hits)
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
            history.append(
                {
                    "step": step,
                    "thought": action.thought,
                    "action": {"action": "search", "query": search_query},
                    "observation": observation,
                    "raw_output": raw_output,
                    "role": "react_agent",
                }
            )
            self.last_trace["search_history"].append(
                {
                    "step": step,
                    "query": search_query,
                    "backend_raw_hits": {
                        **search_result.backend_raw_hits,
                        "total": search_result.total_backend_raw_hits,
                    },
                    "fused_candidate_positions": len(hits),
                    "fused_candidate_chunk_ids": hits,
                    "new_chunk_ids": new_chunk_ids,
                }
            )
        return self._finalize(
            query,
            history,
            top_k,
            self.settings.max_episode_steps,
            "max_episode_steps",
        )


class AR1Retriever:
    def __init__(
        self,
        hybrid,
        store: ChunkDatabase,
        settings: AR1Settings,
        client=None,
    ):
        self.hybrid = hybrid
        self.store = store
        self.ar1_config = settings
        self.client = client or LlamaCppAR1Client(settings)
        self.agent = AR1Agent(
            settings, store, hybrid.retrieve_with_accounting, self.client
        )
        self.last_trace = None

    @property
    def call_records(self) -> list[dict]:
        return list(getattr(self.client, "call_records", []))

    def initialize(self) -> None:
        validate_ar1_model_artifact(self.ar1_config)
        self.hybrid.initialize()

    def retrieve(self, query: str, top_k: int) -> list[str]:
        started = time.perf_counter()
        try:
            return self.agent.run(query, top_k)
        finally:
            self.last_trace = self.agent.last_trace
            self.last_trace["latency_ms"] = (time.perf_counter() - started) * 1000
