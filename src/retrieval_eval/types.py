from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class QueryGroup:
    group_id: str
    query: str
    question_ids: tuple[str, ...]


@dataclass(frozen=True)
class Benchmark:
    groups: tuple[QueryGroup, ...]
    relevance: dict[str, dict[str, int]]
    manifest: dict
    hashes: dict[str, str]


@dataclass(frozen=True)
class DocumentScore:
    index: int
    score: float


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int) -> Sequence[str]: ...


class Reranker(Protocol):
    def rerank(self, query: str, documents: Sequence[str]) -> Sequence[DocumentScore]: ...


@dataclass(frozen=True)
class EvaluationRecord:
    query: str
    candidate_chunk_ids: tuple[str, ...]
    retriever_trace: dict
    retrieval_latency_ms: float


class InRunSource:
    def __init__(self, system: str, base_seed: int = 0):
        self.system = system
        self.base_seed = base_seed
        self._records: dict[str, EvaluationRecord] = {}

    @property
    def query_count(self) -> int:
        return len(self._records)

    def record(self, record: EvaluationRecord) -> None:
        if record.query in self._records:
            raise ValueError(f"Duplicate in-run record for {self.system}: {record.query}")
        self._records[record.query] = record

    def get(self, query: str) -> EvaluationRecord:
        record = self._records.get(query)
        if record is None:
            raise ValueError(f"No successful in-run {self.system} record for query: {query}")
        return record

    def manifest(self) -> dict:
        return {
            "mode": "in-run",
            "paired_system": self.system,
            "base_seed": self.base_seed,
            "query_count": self.query_count,
        }
