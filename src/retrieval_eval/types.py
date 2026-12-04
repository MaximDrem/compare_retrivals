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
