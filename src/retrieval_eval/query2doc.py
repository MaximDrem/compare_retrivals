from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Sequence

import requests

from retrieval_eval.provenance import (
    LLMScheduler,
    finish_call_record,
    start_call_record,
)


QUERY2DOC_SYSTEM_PROMPT = (
    "Сохраняй названия, номера, даты, термины и сокращения из вопроса. "
    "Сохраняй исходные сокращения и не выдумывай их расшифровки. "
    "Если сокращение имеет однозначный смысл, можно добавить полную форму. "
    "Не добавляй рассуждения, служебные префиксы Query/Passage или пояснения."
)
QUERY2DOC_INSTRUCTION = (
    "Напиши связный фрагмент нормативного документа на русском языке, "
    "который мог бы содержать ответ на заданный вопрос."
)
QUERY2DOC_FEW_SHOT_SOURCE = (
    "Wang et al. (2023), Table 11; four fixed MS-MARCO training examples"
)
QUERY2DOC_FEW_SHOT_EXAMPLES = (
    (
        "what state is this zip code 85282",
        "Welcome to TEMPE, AZ 85282. 85282 is a rural zip code in Tempe, Arizona. "
        "The population is primarily white, and mostly single. At $200,200 the average "
        "home value here is a bit higher than average for the Phoenix-Mesa-Scottsdale "
        "metro area, so this probably isn’t the place to look for housing bargains.5282 "
        "Zip code is located in the Mountain time zone at 33 degrees latitude (Fun Fact: "
        "this is the same latitude as Damascus, Syria!) and -112 degrees longitude.",
    ),
    (
        "why is gibbs model of reflection good",
        "In this reflection, I am going to use Gibbs (1988) Reflective Cycle. This model "
        "is a recognised framework for my reflection. Gibbs (1988) consists of six stages "
        "to complete one cycle which is able to improve my nursing practice continuously "
        "and learning from the experience for better practice in the future.n conclusion "
        "of my reflective assignment, I mention the model that I chose, Gibbs (1988) "
        "Reflective Cycle as my framework of my reflective. I state the reasons why I am "
        "choosing the model as well as some discussion on the important of doing reflection "
        "in nursing practice.",
    ),
    (
        "what does a thousand pardons means",
        "Oh, that’s all right, that’s all right, give us a rest; never mind about the "
        "direction, hang the direction - I beg pardon, I beg a thousand pardons, I am not "
        "well to-day; pay no attention when I soliloquize, it is an old habit, an old, bad "
        "habit, and hard to get rid of when one’s digestion is all disordered with eating "
        "food that was raised forever and ever before he was born; good land! a man can’t "
        "keep his functions regular on spring chickens thirteen hundred years old.",
    ),
    (
        "what is a macro warning",
        "Macro virus warning appears when no macros exist in the file in Word. When you "
        "open a Microsoft Word 2002 document or template, you may receive the following "
        "macro virus warning, even though the document or template does not contain macros: "
        r"C:\<path>\<file name>contains macros. Macros may contain viruses.",
    ),
)


@dataclass(frozen=True)
class Query2docSettings:
    endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    model: str = "qwen36-35b"
    timeout_seconds: float = 120.0
    num_pseudo_documents: int = 1
    query_repetitions: int = 5
    max_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    repetition_penalty: float = 1.0
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    seed: int = 0
    enable_thinking: bool = False
    reasoning_format: str = "deepseek"
    base_seed: int = 0


def build_query2doc_prompt(query: str) -> str:

    if not query.strip():
        raise ValueError("Query2doc query must not be empty")
    sections = [QUERY2DOC_INSTRUCTION]
    sections.extend(
        f"Query: {example_query}\nPassage: {passage}"
        for example_query, passage in QUERY2DOC_FEW_SHOT_EXAMPLES
    )
    sections.append(f"Query: {query.strip()}\nPassage:")
    return "\n\n".join(sections)


def expand_query(
    query: str, pseudo_documents: Sequence[str], query_repetitions: int
) -> str:
    if query_repetitions < 1:
        raise ValueError("query_repetitions must be positive")
    if not query.strip():
        raise ValueError("Query2doc query must not be empty")
    if not pseudo_documents or any(not document.strip() for document in pseudo_documents):
        raise ValueError("Query2doc pseudo-documents must not be empty")
    return " ".join(
        [query.strip()] * query_repetitions
        + [document.strip() for document in pseudo_documents]
    )


def query2doc_prompt_sha256() -> str:
    payload = {
        "system": QUERY2DOC_SYSTEM_PROMPT,
        "instruction": QUERY2DOC_INSTRUCTION,
        "few_shot_examples": QUERY2DOC_FEW_SHOT_EXAMPLES,
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


class LlamaCppQuery2docGenerator:
    def __init__(self, config: Query2docSettings, post=None, scheduler: LLMScheduler | None = None):
        self.config = config
        self._post = post or requests.post
        self.scheduler = scheduler or LLMScheduler(1)
        self.provenance_records: list[dict] = []

    def generate(self, query: str) -> list[str]:
        request_payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": QUERY2DOC_SYSTEM_PROMPT},
                {"role": "user", "content": build_query2doc_prompt(query)},
            ],
            "n": self.config.num_pseudo_documents,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "top_k": self.config.top_k,
            "min_p": self.config.min_p,
            "presence_penalty": self.config.presence_penalty,
            "repeat_penalty": self.config.repetition_penalty,
            "dry_multiplier": self.config.dry_multiplier,
            "dry_base": self.config.dry_base,
            "dry_allowed_length": self.config.dry_allowed_length,
            "seed": self.config.seed,
            "chat_template_kwargs": {
                "enable_thinking": self.config.enable_thinking
            },
            "stream": False,
        }
        identity = {
            "query": query,
            "step": "generation",
            "role": "query2doc",
            "call_index": 0,
            "retry": 0,
            "chunk_id": None,
        }
        record = start_call_record(
            "Query2doc",
            identity,
            request_payload,
            base_seed=self.config.base_seed,
            reasoning_format=self.config.reasoning_format,
        )
        self.provenance_records.append(record)
        with self.scheduler.slot("Query2doc", identity):
            response = self._post(
                self.config.endpoint,
                headers={"Content-Type": "application/json"},
                json=request_payload,
                timeout=self.config.timeout_seconds,
            )
        record["http_status"] = response.status_code
        if response.status_code != 200:
            raise RuntimeError(
                f"Query2doc HTTP {response.status_code}: {response.text[:500]}"
            )
        payload = response.json()
        finish_call_record(record, response.status_code, payload)
        choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) != self.config.num_pseudo_documents:
            raise RuntimeError("Query2doc response has an unexpected number of choices")
        documents = []
        for choice in choices:
            if choice.get("finish_reason") == "length":
                raise RuntimeError("Query2doc pseudo-document was truncated")
            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("Query2doc response has no pseudo-document text")
            documents.append(content.strip())
        return documents
