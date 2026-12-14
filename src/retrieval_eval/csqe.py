from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import requests

from retrieval_eval.provenance import (
    LLMScheduler,
    finish_call_record,
    start_call_record,
)

from retrieval_eval.io import file_sha256


KEQE_SYSTEM_PROMPT = "Ты — полезный помощник."
KEQE_USER_PROMPT_TEMPLATE = (
    "Напиши связный фрагмент текста, который отвечает на вопрос.\n"
    "Вопрос: {query}\n"
    "Фрагмент:"
)
CSQE_SYSTEM_PROMPT = (
    "Ты — эффективный поисковый ассистент. Я дам тебе запрос и документы, найденные "
    "при первоначальном поиске. Сначала определи документы, которые релевантны запросу "
    "полностью или частично. Затем извлеки из каждого релевантного документа ключевые "
    "предложения, которые обеспечивают его релевантность. Отвечай только на русском языке. "
    "Цитируй дословно, не переводи и не изменяй исходный текст. Не добавляй рассуждения, "
    "оценки релевантности, переводы, пояснения или заключения."
)
CSQE_INSTRUCTION = (
    "Сначала определи документы, которые релевантны запросу полностью или частично. "
    "Затем извлеки из каждого релевантного документа ключевые предложения, которые "
    "обеспечивают его релевантность. Выведи только записи в формате:\n"
    "Документ N:\n\"Дословная ключевая фраза из документа\""
)
CSQE_EXAMPLE_USER_PROMPT = f"""Запрос: "почему некоторые акулы теплокровные"
Найденные документы:
1. Большинство акул хладнокровны. Некоторые, такие как мако и большая белая акула, частично теплокровны (они эндотермы). Хотя, если бы вы видели, как большая белая акула охотится на морских львов, вы бы подумали, что она теплокровная. На самом деле лососёвая акула — теплокровная акула.
2. Акулы хладнокровные или теплокровные? У акул репутация хладнокровных существ, и, несмотря на негативный оттенок этого термина, это не совсем неверно. Акулы отнюдь не злые и не жестокие убийцы, как гласит эта цитата. Тем не менее акулы, по большей части, являются эффективными эктотермными хищниками. Эндотермия и эктотермия.
3. Большие белые акулы — одни из немногих теплокровных акул. Это позволяет им плавать в более холодных водах в дополнение к тёплым тропическим водам. Больших белых акул можно встретить на севере вплоть до Аляски и на юге до южной оконечности Южной Америки. Они распространены по всему миру в промежутке между этими территориями. 5 человек сочли это полезным.
4. Кровь акул придаёт им турбоскорость. У нескольких видов акул и тунцов есть особенность внутреннего строения. Учёные давно знают, что некоторые виды рыб кажутся теплокровными. Например, лососёвые акулы могут поднимать температуру тела до 20 градусов по сравнению с температурой окружающей воды.

{CSQE_INSTRUCTION}"""
CSQE_EXAMPLE_ASSISTANT_PROMPT = """Документ 1:
"Большинство акул хладнокровны. Некоторые, такие как мако и большая белая акула, частично теплокровны (они эндотермы)."
"На самом деле лососёвая акула — теплокровная акула."

Документ 3:
"Большие белые акулы — одни из немногих теплокровных акул."
"Это позволяет им плавать в более холодных водах в дополнение к тёплым тропическим водам."

Документ 4:
"Например, лососёвые акулы могут поднимать температуру тела до 20 градусов по сравнению с температурой окружающей воды.\""""
CSQE_ONE_SHOT_SOURCE = (
    "Russian translation and verbatim-output adaptation of Lei et al. (2024), "
    "Appendix A.1 and reference csqe.py; fixed TREC DL19 example"
)


@dataclass(frozen=True)
class CSQESettings:
    endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    model: str = "qwen36-35b"
    timeout_seconds: float = 120.0
    initial_k: int = 10
    num_expansions_per_type: int = 2
    max_document_tokens: int = 128
    max_document_characters: int = 1280
    max_tokens: int = 4096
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


def csqe_call_identities(query: str) -> list[dict]:
    return [
        {
            "query": query,
            "step": "KEQE",
            "role": "keqe",
            "call_index": 0,
            "retry": 0,
        },
        {
            "query": query,
            "step": "corpus_extraction",
            "role": "csqe",
            "call_index": 1,
            "retry": 0,
        },
    ]


def validate_csqe_model_artifact(config: CSQESettings) -> None:
    path_value = config.llm_artifact_path
    expected_size = config.llm_artifact_size_bytes
    expected_hash = config.llm_artifact_sha256
    if not path_value or expected_size is None or not expected_hash:
        raise ValueError("CSQE requires a fixed LLM artifact fingerprint")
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


@lru_cache(maxsize=1)
def _russian_tokenizer():
    import spacy

    return spacy.blank("ru")


def truncate_document(
    text: str, max_tokens: int = 128, max_characters: int = 1280
) -> str:
    if not text.strip():
        raise ValueError("CSQE retrieved documents must not be empty")
    if max_tokens < 1 or max_characters < 1:
        raise ValueError("CSQE document truncation limits must be positive")
    document = _russian_tokenizer()(text.strip())
    return document[:max_tokens].text[:max_characters]


def build_keqe_messages(query: str) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("CSQE query must not be empty")
    return [
        {"role": "system", "content": KEQE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": KEQE_USER_PROMPT_TEMPLATE.format(query=query.strip()),
        },
    ]


def build_csqe_messages(
    query: str, documents: Sequence[str], settings: CSQESettings = CSQESettings()
) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("CSQE query must not be empty")
    if isinstance(documents, (str, bytes)) or not documents:
        raise ValueError("CSQE requires a non-empty sequence of retrieved documents")
    truncated = [
        truncate_document(
            document, settings.max_document_tokens, settings.max_document_characters
        )
        for document in documents
    ]
    retrieved_documents = "\n".join(
        f"{index}. {document}" for index, document in enumerate(truncated, 1)
    )
    target_prompt = (
        f'Запрос: "{query.strip()}"\n'
        f"Найденные документы:\n{retrieved_documents}\n\n{CSQE_INSTRUCTION}"
    )
    return [
        {"role": "system", "content": CSQE_SYSTEM_PROMPT},
        {"role": "user", "content": CSQE_EXAMPLE_USER_PROMPT},
        {"role": "assistant", "content": CSQE_EXAMPLE_ASSISTANT_PROMPT},
        {"role": "user", "content": target_prompt},
    ]


def extract_key_sentences(response: str) -> str:
    return " ".join(re.findall(r'"([^"]*)"', response))


def build_expanded_query(
    query: str, keqe_responses: Sequence[str], csqe_responses: Sequence[str]
) -> str:
    if not query.strip():
        raise ValueError("CSQE query must not be empty")
    if not keqe_responses or len(keqe_responses) != len(csqe_responses):
        raise ValueError("CSQE requires equally many non-empty KEQE and CSQE responses")
    if any(not response.strip() for response in (*keqe_responses, *csqe_responses)):
        raise ValueError("CSQE responses must not be empty")
    normalized_query = query.strip()
    corpus_expansions = [extract_key_sentences(response) for response in csqe_responses]
    return "\n".join(
        [normalized_query] * len(keqe_responses)
        + [response.strip() for response in keqe_responses]
        + corpus_expansions
    ).lower()


def csqe_prompt_sha256() -> str:
    payload = {
        "keqe_system": KEQE_SYSTEM_PROMPT,
        "keqe_user_template": KEQE_USER_PROMPT_TEMPLATE,
        "csqe_system": CSQE_SYSTEM_PROMPT,
        "csqe_instruction": CSQE_INSTRUCTION,
        "csqe_example_user": CSQE_EXAMPLE_USER_PROMPT,
        "csqe_example_assistant": CSQE_EXAMPLE_ASSISTANT_PROMPT,
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


class LlamaCppCSQEGenerator:
    def __init__(self, config: CSQESettings, post=None, scheduler: LLMScheduler | None = None):
        self.config = config
        self._post = post or requests.post
        self.scheduler = scheduler or LLMScheduler(1)
        self.provenance_records: list[dict] = []

    def _complete(
        self, messages: list[dict[str, str]], seed: int, stage: str, identity: dict
    ) -> list[str]:
        request_payload = {
            "model": self.config.model,
            "messages": messages,
            "n": self.config.num_expansions_per_type,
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
        }
        record = start_call_record(
            "CSQE", identity, request_payload, base_seed=self.config.base_seed
        )
        self.provenance_records.append(record)
        with self.scheduler.slot("CSQE", identity):
            response = self._post(
                self.config.endpoint,
                headers={"Content-Type": "application/json"},
                json=request_payload,
                timeout=self.config.timeout_seconds,
            )
        record["http_status"] = response.status_code
        if response.status_code != 200:
            raise RuntimeError(
                f"CSQE {stage} HTTP {response.status_code}: {response.text[:500]}"
            )
        payload = response.json()
        finish_call_record(record, response.status_code, payload)
        choices = payload.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) != self.config.num_expansions_per_type
        ):
            raise RuntimeError(f"CSQE {stage} response has an unexpected choice count")
        generations = []
        for choice in choices:
            if choice.get("finish_reason") == "length":
                raise RuntimeError(f"CSQE {stage} generation was truncated")
            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError(f"CSQE {stage} response has no generation text")
            generations.append(content.strip())
        return generations

    def generate(
        self, query: str, documents: Sequence[str]
    ) -> tuple[list[str], list[str]]:
        identities = csqe_call_identities(query)
        jobs = [
            (
                build_keqe_messages(query),
                self.config.seed,
                "KEQE",
                identities[0],
            ),
            (
                build_csqe_messages(query, documents, self.config),
                self.config.seed + 1,
                "corpus extraction",
                identities[1],
            ),
        ]
        keqe_responses, csqe_responses = self.scheduler.map(
            lambda job: self._complete(*job), jobs
        )
        return keqe_responses, csqe_responses
