from __future__ import annotations

import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import requests

from retrieval_eval.provenance import (
    LLMScheduler,
    finish_call_record,
    start_call_record,
)


ADORE_REFERENCE_COMMIT = "288e9897af910f18934adb924034318406ea680e"
ADORE_QUERYGYM_COMMIT = "e355bdd26dc43aba90c4440d5c14ad6c9748a2f8"
ADORE_PROMPT_CONFIGURATION = "russian-reference-v1"
ADORE_ZERO_SHOT_SYSTEM_PROMPT = (
    "Ты — PassageGenGPT, ИИ, способный генерировать краткие, информативные и ясные "
    "псевдофрагменты на определённые темы. Генерируй фрагменты на русском языке. "
    "Названия, номера, даты, сокращения и идентификаторы сохраняй в исходной форме."
)
ADORE_ZERO_SHOT_USER_PROMPT_TEMPLATE = (
    "Сгенерируй один фрагмент, релевантный следующему запросу: '{query}'. "
    "Фрагмент должен быть кратким, информативным и ясным."
)
ADORE_ZERO_SHOT_ASSISTANT_PROMPT = "Вот фрагмент, релевантный запросу:"
ADORE_ITERATIVE_SYSTEM_PROMPT = (
    "Ты пишешь основанные на корпусе фрагменты, которые расширяют поисковый запрос "
    "для нахождения более релевантных документов. Ретривер сопоставляет точное "
    "лексическое содержимое, поэтому дословно используй отличительные лексические "
    "опорные элементы релевантных доказательств — синонимы и перефразировки не совпадут. "
    "Генерируй фрагмент на русском языке. Названия, номера, даты, сокращения, "
    "идентификаторы и дословные цитаты из chunks сохраняй в исходной форме."
)
ADORE_ITERATIVE_USER_PROMPT_TEMPLATE = """ORIGINAL QUERY: {q0}

RELEVANT EVIDENCE (оценено относительно ORIGINAL QUERY; лексический профиль релевантной области корпуса — дословно используй его именованные сущности, числа, единицы измерения, сокращения и короткие технические формулировки):
  [score 3] {score3_block}
  [score 2] {score2_block}

AVOID EVIDENCE (ложные срабатывания ретривера; их отличительные фразы являются шумом — НЕ используй их повторно):
  [score 1, intent-drifted] {score1_block}
  [score 0, irrelevant]     {score0_block}

Напиши один новый фрагмент, который:
  1. Дословно использует отличительные лексические опорные элементы из RELEVANT EVIDENCE (не заменяй синонимами редкие технические термины, именованные сущности, единицы измерения и числа).
  2. Раскрывает тот аспект ORIGINAL QUERY, который ещё не исчерпан релевантными доказательствами.
  3. Выглядит как настоящий документ из того же корпуса и в том же стиле, что и релевантные доказательства (без списков, markdown и метакомментариев).
  4. Избегает отличительной лексики из AVOID EVIDENCE.
  5. Остаётся фактически обоснованным релевантными доказательствами; не выдумывай сущности или статистику, которую они не подтверждают.

Выведи ТОЛЬКО текст фрагмента на русском языке, ничего больше."""
ADORE_JUDGE_USER_PROMPT_TEMPLATE = """По запросу и фрагменту выставь оценку по целочисленной шкале от 0 до 3 со следующими значениями:
0 = фрагмент не имеет никакого отношения к запросу,
1 = фрагмент кажется связанным с запросом, но не отвечает на него,
2 = фрагмент содержит некоторый ответ на запрос, но ответ может быть немного неясным или скрытым среди посторонней информации,
3 = фрагмент посвящён запросу и содержит точный ответ.

Важная инструкция: присваивай категорию 1, если фрагмент в некоторой степени связан с темой, но не полностью, категорию 2, если фрагмент содержит что-то очень важное, относящееся ко всей теме, но также содержит дополнительную информацию, и категорию 3, если фрагмент относится только и целиком к теме. Если ничто из перечисленного не подходит, присваивай категорию 0.

Query: {query}
Passage: {passage}

Раздели эту задачу на шаги:
Определи основное намерение поиска.
Оцени, насколько содержимое соответствует вероятному намерению запроса (M).
Оцени, насколько фрагмент заслуживает доверия (T).
Учитывая указанные аспекты и относительную важность каждого из них, определи итоговую оценку (O). Итоговая оценка должна быть только целым числом.
Не включай код в результат. Все пояснения должны быть на русском языке. Выведи оценку в формате: ##final score: score без каких-либо рассуждений."""
ADORE_SCORE_RE = re.compile(r"##\s*final\s+score\s*:\s*([0-3])", re.IGNORECASE)
ADORE_OBSERVATION_DEPTH = 10


@dataclass(frozen=True)
class ADORESettings:
    endpoint: str = "http://127.0.0.1:8070/v1/chat/completions"
    model: str = "qwen36-35b"
    timeout_seconds: float = 120.0
    max_rounds: int = 5
    k_pseudo_refs: int = 5
    alpha_repeat: int = 5
    retrieval_depth: int = 1000
    judge_depth: int = 10
    evidence_scope: str = "previous_round"
    termination_all_score_3: bool = True
    termination_coverage_saturation: bool = True
    saturation_min_new_docs: int = 1
    saturation_consecutive_rounds: int = 2
    reformulator_max_tokens: int = 512
    judge_max_tokens: int = 2048
    num_threads: int = 3
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    repetition_penalty: float = 1.0
    enable_thinking: bool = False
    base_seed: int = 0
    max_retries: int = 0


@dataclass(frozen=True)
class ADOREDocument:
    chunk_id: str
    text: str
    bm25_score: float


@dataclass(frozen=True)
class ADOREJudgeResult:
    chunk_id: str
    score: int | None
    raw_output: str = ""
    parse_failed: bool = False


@dataclass
class ADORERound:
    round_idx: int
    pseudo_refs: list[str] = field(default_factory=list)
    expanded_query: str = ""
    retrieved_doc_ids: list[str] = field(default_factory=list)
    new_doc_ids: list[str] = field(default_factory=list)
    n_new_docs_pool: int = 0
    duplicate_count: int = 0
    judge_results: dict[str, ADOREJudgeResult] = field(default_factory=dict)
    bm25_scores: dict[str, float] = field(default_factory=dict)
    reformulator_meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        top_ids = self.retrieved_doc_ids[:ADORE_OBSERVATION_DEPTH]
        top_id_set = set(top_ids)
        return {
            "round_idx": self.round_idx,
            "expanded_query": self.expanded_query,
            "pseudo_refs": self.pseudo_refs,
            "retrieved_doc_ids": top_ids,
            "new_doc_ids": self.new_doc_ids,
            "n_new_docs_pool": self.n_new_docs_pool,
            "duplicate_count": self.duplicate_count,
            "judge_results": {
                chunk_id: {
                    "score": result.score,
                    "raw_output": result.raw_output,
                    "parse_failed": result.parse_failed,
                }
                for chunk_id, result in self.judge_results.items()
            },
            "bm25_scores": {
                chunk_id: score
                for chunk_id, score in self.bm25_scores.items()
                if chunk_id in top_id_set
            },
            "reformulator_meta": self.reformulator_meta,
        }


def adore_prompt_payload() -> dict[str, str]:
    return {
        "zero_shot_system": ADORE_ZERO_SHOT_SYSTEM_PROMPT,
        "zero_shot_user_template": ADORE_ZERO_SHOT_USER_PROMPT_TEMPLATE,
        "zero_shot_assistant": ADORE_ZERO_SHOT_ASSISTANT_PROMPT,
        "iterative_system": ADORE_ITERATIVE_SYSTEM_PROMPT,
        "iterative_user_template": ADORE_ITERATIVE_USER_PROMPT_TEMPLATE,
        "judge_user_template": ADORE_JUDGE_USER_PROMPT_TEMPLATE,
    }


def adore_prompt_sha256() -> str:
    serialized = json.dumps(
        adore_prompt_payload(), ensure_ascii=False, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def adore_prompt_manifest() -> dict[str, dict[str, str]]:
    return {
        name: {
            "text": prompt,
            "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        }
        for name, prompt in adore_prompt_payload().items()
    }


def build_adore_zero_shot_messages(query: str) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("ADORE query must not be empty")
    return [
        {"role": "system", "content": ADORE_ZERO_SHOT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": ADORE_ZERO_SHOT_USER_PROMPT_TEMPLATE.format(query=query.strip()),
        },
        {"role": "assistant", "content": ADORE_ZERO_SHOT_ASSISTANT_PROMPT},
    ]


def format_adore_document_block(documents: Sequence[tuple[str, str]]) -> str:
    if not documents:
        return "    (none)\n"
    return "\n".join(
        f'    [doc_id {chunk_id}] "{text}"' for chunk_id, text in documents
    ) + "\n"


def build_adore_iterative_messages(
    query: str, documents: Mapping[str, str], judge_scores: Mapping[str, int]
) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("ADORE query must not be empty")
    by_score: dict[int, list[tuple[str, str]]] = {0: [], 1: [], 2: [], 3: []}
    for chunk_id, score in judge_scores.items():
        if score not in by_score:
            raise ValueError(f"ADORE relevance score is outside 0-3: {score}")
        if chunk_id not in documents:
            raise ValueError(f"ADORE evidence has no raw chunk text: {chunk_id}")
        by_score[score].append((chunk_id, documents[chunk_id]))
    prompt = ADORE_ITERATIVE_USER_PROMPT_TEMPLATE.format(
        q0=query.strip(),
        score3_block=format_adore_document_block(by_score[3]),
        score2_block=format_adore_document_block(by_score[2]),
        score1_block=format_adore_document_block(by_score[1]),
        score0_block=format_adore_document_block(by_score[0]),
    )
    return [
        {"role": "system", "content": ADORE_ITERATIVE_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def build_adore_judge_messages(
    query: str, document: ADOREDocument
) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("ADORE query must not be empty")
    passage = f"[doc_id {document.chunk_id}]\n{document.text}"
    return [
        {
            "role": "user",
            "content": ADORE_JUDGE_USER_PROMPT_TEMPLATE.format(
                query=query.strip(), passage=passage
            ),
        }
    ]


def parse_adore_score(text: str) -> int | None:
    match = ADORE_SCORE_RE.search(text or "")
    return int(match.group(1)) if match else None


def build_adore_query(
    query: str, pseudo_refs: Sequence[str], alpha: int = 5
) -> tuple[str, dict[str, int | None]]:
    normalized_query = query.strip()
    if not normalized_query:
        raise ValueError("ADORE query must not be empty")
    if not pseudo_refs or any(not ref or not ref.strip() for ref in pseudo_refs):
        raise ValueError("ADORE pseudo-passages must not be empty")
    all_pseudo_docs = " ".join(ref.strip() for ref in pseudo_refs)
    query_chars = len(normalized_query)
    docs_chars = len(all_pseudo_docs)
    repetition_times = max(1, (docs_chars // query_chars) // max(alpha, 1))
    expanded_query = (normalized_query + " ") * repetition_times + all_pseudo_docs
    return expanded_query, {
        "alpha": alpha,
        "query_chars": query_chars,
        "docs_chars": docs_chars,
        "repetition_times": repetition_times,
        "num_pseudo_refs": len(pseudo_refs),
    }


def adore_call_seed(
    query: str,
    round_idx: int,
    role: str,
    call_index: int,
    retry: int = 0,
    chunk_id: str | None = None,
    base_seed: int = 0,
) -> int:
    identity = {
        "query": query,
        "round_idx": round_idx,
        "role": role,
        "call_index": call_index,
        "retry": retry,
        "chunk_id": chunk_id,
    }
    serialized = json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    digest = int.from_bytes(hashlib.sha256(serialized).digest()[:8], "big")
    return (digest + base_seed) & 0x7FFFFFFF


class ADOREGenerationTruncated(RuntimeError):
    pass


class LlamaCppADOREClient:
    def __init__(self, config: ADORESettings, post=None, scheduler: LLMScheduler | None = None):
        self.config = config
        self._post = post or requests.post
        self.scheduler = scheduler or LLMScheduler(1)
        self.call_records: list[dict] = []
        self.provenance_records: list[dict] = []
        self._records_lock = threading.Lock()
        self._next_retries: dict[str, int] = {}

    @staticmethod
    def _retry_key(identity: dict) -> str:
        return json.dumps(
            {key: value for key, value in identity.items() if key != "retry"},
            ensure_ascii=False,
            sort_keys=True,
        )

    def next_retry(self, identity: dict) -> int:
        with self._records_lock:
            return self._next_retries.get(
                self._retry_key(identity), identity.get("retry", 0)
            )

    def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        stage: str,
        identity: dict,
    ) -> str:
        initial_retry = identity.get("retry", 0)
        for retry in range(initial_retry, initial_retry + self.config.max_retries + 1):
            try:
                return self._complete_attempt(
                    messages, max_tokens, stage, {**identity, "retry": retry}
                )
            except ADOREGenerationTruncated:
                if retry == initial_retry + self.config.max_retries:
                    raise
        raise AssertionError("Unreachable ADORE retry state")

    def _complete_attempt(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        stage: str,
        identity: dict,
    ) -> str:
        seed = adore_call_seed(**identity, base_seed=self.config.base_seed)
        request_payload = {
            "model": self.config.model,
            "messages": messages,
            "n": 1,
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
        }
        provenance = start_call_record(
            "ADORE", identity, request_payload, base_seed=self.config.base_seed
        )
        with self._records_lock:
            self.call_records.append({**identity, "seed": seed})
            self.provenance_records.append(provenance)
            self._next_retries[self._retry_key(identity)] = identity["retry"] + 1
        with self.scheduler.slot("ADORE", identity):
            response = self._post(
                self.config.endpoint,
                headers={"Content-Type": "application/json"},
                json=request_payload,
                timeout=self.config.timeout_seconds,
            )
        provenance["http_status"] = response.status_code
        if response.status_code != 200:
            raise RuntimeError(
                f"ADORE {stage} HTTP {response.status_code}: {response.text[:500]}"
            )
        payload = response.json()
        finish_call_record(provenance, response.status_code, payload)
        choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise RuntimeError(f"ADORE {stage} response has an unexpected choice count")
        choice = choices[0]
        if choice.get("finish_reason") == "length":
            raise ADOREGenerationTruncated(f"ADORE {stage} generation was truncated")
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"ADORE {stage} response has no generation text")
        return content.strip()


class ADOREReformulator:
    def __init__(self, config: ADORESettings, client: LlamaCppADOREClient):
        self.config = config
        self.client = client

    def _generate(
        self,
        messages: list[dict[str, str]],
        stage: str,
        query: str,
        round_idx: int,
    ) -> list[str]:
        def generate_one(index: int) -> tuple[int, str]:
            text = self.client.complete(
                messages,
                self.config.reformulator_max_tokens,
                f"{stage} {index}",
                identity={
                    "query": query,
                    "round_idx": round_idx,
                    "role": "reformulator",
                    "call_index": index,
                    "retry": 0,
                    "chunk_id": None,
                },
            )
            return index, text.strip().strip('"').strip("'")

        workers = max(1, min(self.config.num_threads, self.config.k_pseudo_refs))
        if workers == 1:
            results = [generate_one(index) for index in range(self.config.k_pseudo_refs)]
        else:
            results = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(generate_one, index)
                    for index in range(self.config.k_pseudo_refs)
                ]
                for future in as_completed(futures):
                    results.append(future.result())
        passages = [text for _, text in sorted(results)]
        if len(passages) != self.config.k_pseudo_refs or any(
            not passage for passage in passages
        ):
            raise RuntimeError("ADORE reformulator returned an empty pseudo-passage")
        return passages

    def reformulate_round1(self, query: str) -> tuple[str, list[str], dict]:
        passages = self._generate(
            build_adore_zero_shot_messages(query), "round 1", query, 1
        )
        expanded, meta = build_adore_query(
            query, passages, alpha=self.config.alpha_repeat
        )
        return expanded, passages, {"mode": "zero_shot", "expansion": meta}

    def reformulate_iter(
        self,
        query: str,
        documents: Mapping[str, str],
        judge_scores: Mapping[str, int],
        round_idx: int,
    ) -> tuple[str, list[str], dict]:
        messages = build_adore_iterative_messages(query, documents, judge_scores)
        passages = self._generate(
            messages, "feedback-conditioned reformulation", query, round_idx
        )
        expanded, meta = build_adore_query(
            query, passages, alpha=self.config.alpha_repeat
        )
        return expanded, passages, {"mode": "feedback_conditioned", "expansion": meta}


class ADORERelevanceAssessor:
    def __init__(self, config: ADORESettings, client: LlamaCppADOREClient):
        self.config = config
        self.client = client

    def _judge_one(
        self,
        query: str,
        document: ADOREDocument,
        round_idx: int,
        call_index: int,
    ) -> ADOREJudgeResult:
        messages = build_adore_judge_messages(query, document)
        identity = {
            "query": query,
            "round_idx": round_idx,
            "role": "judge",
            "call_index": call_index,
            "chunk_id": document.chunk_id,
        }
        first = self.client.complete(
            messages,
            self.config.judge_max_tokens,
            "judge",
            identity={**identity, "retry": 0},
        )
        score = parse_adore_score(first)
        if score is not None:
            return ADOREJudgeResult(document.chunk_id, score, first)
        next_retry = getattr(self.client, "next_retry", None)
        parse_retry = next_retry(identity) if callable(next_retry) else 1
        second = self.client.complete(
            messages,
            self.config.judge_max_tokens,
            "judge parse retry",
            identity={**identity, "retry": parse_retry},
        )
        score = parse_adore_score(second)
        return ADOREJudgeResult(
            document.chunk_id,
            score,
            first + "\n----RETRY----\n" + second,
            parse_failed=score is None,
        )

    def judge_batch(
        self,
        query: str,
        documents: Sequence[ADOREDocument],
        round_idx: int,
    ) -> list[ADOREJudgeResult]:
        if not documents:
            return []

        def judge_one(
            call_index: int, document: ADOREDocument
        ) -> ADOREJudgeResult:
            try:
                return self._judge_one(query, document, round_idx, call_index)
            except Exception as error:
                return ADOREJudgeResult(
                    document.chunk_id,
                    None,
                    f"ERROR: {error}",
                    parse_failed=True,
                )

        workers = max(1, min(self.config.num_threads, len(documents)))
        if workers == 1:
            return [
                judge_one(call_index, document)
                for call_index, document in enumerate(documents)
            ]
        results: dict[str, ADOREJudgeResult] = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(judge_one, call_index, document)
                for call_index, document in enumerate(documents)
            ]
            for future in as_completed(futures):
                result = future.result()
                results[result.chunk_id] = result
        return [results[document.chunk_id] for document in documents]
