from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import requests

from retrieval_eval.provenance import (
    LLMScheduler,
    finish_call_record,
    start_call_record,
)

from retrieval_eval.io import file_sha256


MUGI_SYSTEM_PROMPT = (
    "Ты — PassageGenGPT. Пиши краткие, информативные и ясные псевдодокументы "
    "на русском языке для поиска по российским нормативным правовым актам "
    "и документам об управлении национальными проектами."
)
MUGI_USER_PROMPT_TEMPLATE = (
    "Напиши один связный фрагмент нормативного документа на русском языке, "
    "релевантный запросу: «{query}». Сохраняй термины и сокращения запроса. "
    "Не выдумывай названия, номера, даты, полномочия и расшифровки сокращений; "
    "если смысл сокращения неизвестен, используй его без расшифровки. "
    "Выведи только текст фрагмента, без вступлений, пояснений и вопросов."
)


@dataclass(frozen=True)
class MuGISettings:
    endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    model: str = "qwen36-35b"
    timeout_seconds: float = 120.0
    num_pseudo_references: int = 5
    repetition_beta: int = 4
    max_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    repetition_penalty: float = 1.0
    seed: int = 0
    enable_thinking: bool = False
    llm_artifact_path: str | None = None
    llm_artifact_size_bytes: int | None = None
    llm_artifact_sha256: str | None = None
    base_seed: int = 0


def build_mugi_messages(query: str) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("MuGI query must not be empty")
    return [
        {"role": "system", "content": MUGI_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": MUGI_USER_PROMPT_TEMPLATE.format(query=query.strip()),
        },
    ]


def integrate_query(
    query: str, pseudo_references: Sequence[str], repetition_beta: int
) -> str:
    if not query.strip():
        raise ValueError("MuGI query must not be empty")
    if repetition_beta < 1:
        raise ValueError("repetition_beta must be positive")
    if not pseudo_references or any(
        not reference.strip() for reference in pseudo_references
    ):
        raise ValueError("MuGI pseudo-references must not be empty")
    normalized_query = query.strip()
    combined_references = " ".join(
        reference.strip() for reference in pseudo_references
    )
    repetitions = (len(combined_references) // len(normalized_query)) // repetition_beta
    return " ".join(
        [normalized_query] * repetitions + [combined_references]
    )


def mugi_prompt_sha256() -> str:
    payload = {
        "system": MUGI_SYSTEM_PROMPT,
        "user_template": MUGI_USER_PROMPT_TEMPLATE,
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def mugi_generation_configuration(config: MuGISettings) -> dict:
    return {
        "n_per_request": 1,
        "seed_strategy": "seed + reference_index",
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "top_k": config.top_k,
        "min_p": config.min_p,
        "presence_penalty": config.presence_penalty,
        "repetition_penalty": config.repetition_penalty,
        "seed": config.seed,
        "enable_thinking": config.enable_thinking,
    }


def mugi_call_identities(query: str, count: int) -> list[dict]:
    return [
        {
            "query": query,
            "step": "generation",
            "role": "mugi",
            "call_index": reference_index,
            "retry": 0,
        }
        for reference_index in range(count)
    ]


def validate_mugi_model_artifact(config: MuGISettings) -> None:
    path_value = config.llm_artifact_path
    expected_size = config.llm_artifact_size_bytes
    expected_hash = config.llm_artifact_sha256
    if not path_value or expected_size is None or not expected_hash:
        raise ValueError("MuGI requires a fixed LLM artifact fingerprint")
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


class LlamaCppMuGIGenerator:
    def __init__(self, config: MuGISettings, post=None, scheduler: LLMScheduler | None = None):
        self.config = config
        self._post = post or requests.post
        self.scheduler = scheduler or LLMScheduler(1)
        self.provenance_records: list[dict] = []

    def generate(self, query: str) -> list[str]:
        messages = build_mugi_messages(query)
        def generate_one(reference_index: int) -> str:
            request_payload = {
                "model": self.config.model,
                "messages": messages,
                "n": 1,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "top_k": self.config.top_k,
                "min_p": self.config.min_p,
                "presence_penalty": self.config.presence_penalty,
                "repeat_penalty": self.config.repetition_penalty,
                "seed": self.config.seed + reference_index,
                "chat_template_kwargs": {
                    "enable_thinking": self.config.enable_thinking
                },
                "stream": False,
            }
            identity = {
                "query": query,
                "step": "generation",
                "role": "mugi",
                "call_index": reference_index,
                "retry": 0,
                "chunk_id": None,
            }
            record = start_call_record(
                "MuGI", identity, request_payload, base_seed=self.config.base_seed
            )
            self.provenance_records.append(record)
            with self.scheduler.slot("MuGI", identity):
                response = self._post(
                    self.config.endpoint,
                    headers={"Content-Type": "application/json"},
                    json=request_payload,
                    timeout=self.config.timeout_seconds,
                )
            record["http_status"] = response.status_code
            if response.status_code != 200:
                raise RuntimeError(
                    f"MuGI HTTP {response.status_code}: {response.text[:500]}"
                )
            payload = response.json()
            finish_call_record(record, response.status_code, payload)
            choices = payload.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                raise RuntimeError("MuGI response has an unexpected number of choices")
            message = choices[0].get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("MuGI response has no pseudo-reference text")
            return content.strip()
        return self.scheduler.map(
            generate_one, range(self.config.num_pseudo_references)
        )
