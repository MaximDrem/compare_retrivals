from __future__ import annotations

import hashlib
import json
from collections import OrderedDict

from retrieval_eval.config import EvalConfig
from retrieval_eval.io import file_sha256, read_jsonl
from retrieval_eval.types import Benchmark, QueryGroup


def normalize_query(query: str) -> str:
    return " ".join(query.casefold().split())


def _unique_rows(rows: list[dict], key: str, source: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{source}: missing string {key}")
        if value in result:
            raise ValueError(f"{source}: duplicate {key}={value}")
        result[value] = row
    return result


def load_benchmark(config: EvalConfig, limit: int | None = None) -> Benchmark:
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    manifest = json.loads(config.benchmark_manifest_path.read_text(encoding="utf-8"))
    hashes = {
        name: file_sha256(getattr(config, f"{name}_path"))
        for name in ("questions", "coverage", "qrels")
    }
    for name, actual in hashes.items():
        expected = manifest.get(f"{name}_sha256")
        if expected != actual:
            raise ValueError(
                f"Frozen benchmark hash mismatch for {name}: expected {expected}, got {actual}"
            )

    question_rows = read_jsonl(config.questions_path)
    coverage_rows = read_jsonl(config.coverage_path)
    questions = _unique_rows(question_rows, "question_id", str(config.questions_path))
    coverage = _unique_rows(coverage_rows, "question_id", str(config.coverage_path))
    if questions.keys() != coverage.keys():
        raise ValueError("Questions and coverage contain different question IDs")

    grouped: OrderedDict[str, dict] = OrderedDict()
    question_groups: dict[str, str] = {}
    for question in question_rows:
        question_id = question["question_id"]
        if coverage[question_id].get("question_status") != "answerable":
            continue
        query = question.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Empty query for {question_id}")
        normalized = normalize_query(query)
        group_id = "query_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
        if group_id not in grouped:
            grouped[group_id] = {"query": query, "question_ids": []}
        elif normalize_query(grouped[group_id]["query"]) != normalized:
            raise ValueError(f"Query group collision: {group_id}")
        grouped[group_id]["question_ids"].append(question_id)
        question_groups[question_id] = group_id

    relevance: dict[str, dict[str, int]] = {group_id: {} for group_id in grouped}
    seen_pairs = set()
    for row in read_jsonl(config.qrels_path):
        question_id = row.get("question_id")
        if question_id not in questions:
            raise ValueError(f"Qrel references unknown question_id={question_id}")
        pair = (question_id, row.get("chunk_id"))
        if pair in seen_pairs:
            raise ValueError(f"Duplicate qrel: {pair}")
        seen_pairs.add(pair)
        group_id = question_groups.get(question_id)
        if group_id is None:
            continue
        chunk_id = row.get("chunk_id")
        value = row.get("relevance")
        if not isinstance(chunk_id, str) or not isinstance(value, int):
            raise ValueError(f"Invalid qrel for {question_id}")
        if value <= 0:
            continue
        previous = relevance[group_id].get(chunk_id)
        if previous is not None and previous != value:
            raise ValueError(f"Conflicting relevance for {group_id}, {chunk_id}")
        relevance[group_id][chunk_id] = value

    groups = []
    for group_id, value in grouped.items():
        if not relevance[group_id]:
            raise ValueError(f"Answerable query group has no positive qrels: {group_id}")
        groups.append(
            QueryGroup(group_id, value["query"], tuple(value["question_ids"]))
        )
    if limit is not None:
        groups = groups[:limit]
        selected = {group.group_id for group in groups}
        relevance = {group_id: relevance[group_id] for group_id in selected}
    return Benchmark(tuple(groups), relevance, manifest, hashes)
