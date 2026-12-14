from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import requests

from retrieval_eval.provenance import (
    LLMScheduler,
    finish_call_record,
    start_call_record,
)


HYDE_SYSTEM_PROMPT = (
    "Ты создаёшь гипотетические документы для dense retrieval. "
    "Пиши краткие, информативные и связные фрагменты только на русском языке "
    "для поиска по российским нормативным правовым актам и документам "
    "об управлении национальными проектами."
)
HYDE_USER_PROMPT_TEMPLATE = (
    "Напиши один связный фрагмент нормативного документа на русском языке, "
    "который мог бы содержать ответ на вопрос: «{query}». "
    "Сохраняй термины, названия, номера, даты и сокращения запроса. "
    "Выведи только текст гипотетического фрагмента, без вступлений и пояснений."
)


@dataclass(frozen=True)
class HyDESettings:
    endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    model: str = "qwen36-35b"
    timeout_seconds: float = 120.0
    num_hypothetical_documents: int = 8
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    repetition_penalty: float = 1.0
    seed: int = 0
    enable_thinking: bool = False
    base_seed: int = 0


def build_hyde_messages(query: str) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("HyDE query must not be empty")
    return [
        {"role": "system", "content": HYDE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": HYDE_USER_PROMPT_TEMPLATE.format(query=query.strip()),
        },
    ]


def average_hyde_embeddings(embeddings: np.ndarray) -> np.ndarray:
    vectors = np.asarray(embeddings, dtype="float32")
    if vectors.ndim != 2 or vectors.shape[0] < 1 or vectors.shape[1] < 1:
        raise ValueError("HyDE embeddings must be a non-empty two-dimensional array")
    if not np.isfinite(vectors).all():
        raise ValueError("HyDE embeddings must be finite")
    return np.mean(vectors, axis=0).reshape(1, vectors.shape[1])


def hyde_prompt_sha256() -> str:
    payload = {
        "system": HYDE_SYSTEM_PROMPT,
        "user_template": HYDE_USER_PROMPT_TEMPLATE,
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


class LlamaCppHyDEGenerator:
    def __init__(self, config: HyDESettings, post=None, scheduler: LLMScheduler | None = None):
        self.config = config
        self._post = post or requests.post
        self.scheduler = scheduler or LLMScheduler(1)
        self.provenance_records: list[dict] = []

    def generate(self, query: str) -> list[str]:
        messages = build_hyde_messages(query)
        def generate_one(document_index: int) -> str:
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
                "seed": self.config.seed + document_index,
                "chat_template_kwargs": {
                    "enable_thinking": self.config.enable_thinking
                },
                "stream": False,
            }
            identity = {
                "query": query,
                "step": "generation",
                "role": "hyde",
                "call_index": document_index,
                "retry": 0,
                "chunk_id": None,
            }
            record = start_call_record(
                "HyDE", identity, request_payload, base_seed=self.config.base_seed
            )
            self.provenance_records.append(record)
            with self.scheduler.slot("HyDE", identity):
                response = self._post(
                    self.config.endpoint,
                    headers={"Content-Type": "application/json"},
                    json=request_payload,
                    timeout=self.config.timeout_seconds,
                )
            record["http_status"] = response.status_code
            if response.status_code != 200:
                raise RuntimeError(f"HyDE HTTP {response.status_code}: {response.text[:500]}")
            payload = response.json()
            finish_call_record(record, response.status_code, payload)
            choices = payload.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                raise RuntimeError("HyDE response has an unexpected number of choices")
            choice = choices[0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("HyDE hypothetical document was truncated")
            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("HyDE response has no hypothetical document text")
            return content.strip()
        return self.scheduler.map(
            generate_one, range(self.config.num_hypothetical_documents)
        )
