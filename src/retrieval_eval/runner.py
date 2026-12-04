from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import random
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from common.chunk_store import ChunkDatabase
from retrieval_eval.config import EvalConfig
from retrieval_eval.dataset import load_benchmark
from retrieval_eval.io import (
    corpus_sha256,
    file_sha256,
    write_json,
    write_jsonl,
)
from retrieval_eval.metrics import macro_metrics, score_ranking
from retrieval_eval.reranker import JinaReranker
from retrieval_eval.systems import build_systems
from retrieval_eval.types import Benchmark, QueryGroup, Reranker, Retriever


SYSTEM_NAMES = ("BM25", "Dense-Jina", "B1W")
METRIC_NAMES = ("Final_Recall@60", "Recall@10", "nDCG@10", "Hit@10")


def _set_deterministic_seed() -> None:
    random.seed(0)
    np.random.seed(0)
    try:
        import torch

        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        torch.set_num_threads(1)
    except ImportError:
        pass


def _load_store(config: EvalConfig, benchmark: Benchmark) -> ChunkDatabase:
    store = ChunkDatabase.load(config.chunks_path)
    if not store.chunks:
        raise ValueError("Chunk store is empty")
    ids = [chunk.id for chunk in store.chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Chunk store contains duplicate IDs")
    actual_hash = corpus_sha256(store.chunks)
    expected_hash = benchmark.manifest.get("corpus_sha256")
    if actual_hash != expected_hash:
        raise ValueError("Chunk store does not match frozen benchmark corpus_sha256")
    known = set(ids)
    for relevance in benchmark.relevance.values():
        unknown = relevance.keys() - known
        if unknown:
            raise ValueError(f"Qrels reference unknown chunks: {sorted(unknown)[:5]}")
    return store


def _validate_candidates(
    candidates: Sequence[str], candidate_k: int, store: ChunkDatabase
) -> list[str]:
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise TypeError("Retriever must return a sequence of chunk IDs")
    result = list(candidates)
    if len(result) > candidate_k:
        raise ValueError(f"Retriever returned {len(result)} IDs; limit is {candidate_k}")
    if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in result):
        raise TypeError("Every returned chunk ID must be a non-empty string")
    if len(result) != len(set(result)):
        raise ValueError("Retriever returned duplicate chunk IDs")
    unknown = [chunk_id for chunk_id in result if store.get_by_id(chunk_id) is None]
    if unknown:
        raise ValueError(f"Retriever returned unknown chunk IDs: {unknown[:5]}")
    return result


def _distribution(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(float(value) for value in values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "mean": math.fsum(ordered) / len(ordered),
        "p50": statistics.median(ordered),
        "p95": ordered[p95_index],
        "max": ordered[-1],
    }


def _system_summary(rows: Sequence[dict]) -> dict:
    metric_rows = [row["metrics"] for row in rows]
    failures = [row for row in rows if row["technical_failure"] is not None]
    result = macro_metrics(metric_rows)
    result.update(
        {
            "query_groups": len(rows),
            "technical_failures": len(failures),
            "technical_failure_rate": len(failures) / len(rows),
            "latency_ms": {
                name: _distribution(
                    [
                        row["latency_ms"][name]
                        for row in rows
                        if row["latency_ms"][name] is not None
                    ]
                )
                for name in ("retrieval", "rerank", "total")
            },
            "output_sizes": {
                name: _distribution([float(row["output_sizes"][name]) for row in rows])
                for name in ("candidate", "accepted_candidate", "final")
            },
        }
    )
    return result


def _evaluate_group(
    group: QueryGroup,
    retriever: Retriever,
    reranker: Reranker,
    benchmark: Benchmark,
    config: EvalConfig,
    store: ChunkDatabase,
) -> tuple[dict, dict, dict]:
    started = time.perf_counter()
    retrieval_started = started
    retrieval_latency = None
    rerank_latency = None
    candidates: list[str] = []
    candidate_count = 0
    final_chunks: list[dict] = []
    failure = None
    stage = "retrieval"
    try:
        raw_candidates = retriever.retrieve(group.query, config.candidate_k)
        retrieval_latency = (time.perf_counter() - retrieval_started) * 1000
        if isinstance(raw_candidates, Sequence) and not isinstance(raw_candidates, (str, bytes)):
            candidate_count = len(raw_candidates)
        candidates = _validate_candidates(raw_candidates, config.candidate_k, store)
        documents = [store.get_by_id(chunk_id).text for chunk_id in candidates]
        stage = "rerank"
        rerank_started = time.perf_counter()
        scores = list(reranker.rerank(group.query, documents))
        rerank_latency = (time.perf_counter() - rerank_started) * 1000
        if len(scores) != len(candidates):
            raise ValueError("Reranker did not return every candidate")
        indices = [item.index for item in scores]
        if (
            len(indices) != len(set(indices))
            or any(index < 0 or index >= len(candidates) for index in indices)
            or any(not math.isfinite(item.score) for item in scores)
        ):
            raise ValueError("Reranker returned an invalid candidate permutation")
        final_chunks = [
            {"rank": rank, "chunk_id": candidates[item.index], "score": item.score}
            for rank, item in enumerate(scores[:60], 1)
        ]
        final_ids = [item["chunk_id"] for item in final_chunks]
        metrics = score_ranking(final_ids, benchmark.relevance[group.group_id])
    except Exception as error:
        if retrieval_latency is None:
            retrieval_latency = (time.perf_counter() - retrieval_started) * 1000
        failure = {
            "stage": stage,
            "type": type(error).__name__,
            "message": str(error),
        }
        final_chunks = []
        metrics = {name: 0.0 for name in METRIC_NAMES}
    total_latency = (time.perf_counter() - started) * 1000
    prediction = {
        "group_id": group.group_id,
        "question_ids": list(group.question_ids),
        "query": group.query,
        "candidate_chunk_ids": candidates,
        "final_chunks": final_chunks,
    }
    trace = {
        "group_id": group.group_id,
        "technical_failure": failure,
        "latency_ms": {
            "retrieval": retrieval_latency,
            "rerank": rerank_latency,
            "total": total_latency,
        },
        "output_sizes": {
            "candidate": candidate_count,
            "accepted_candidate": len(candidates),
            "final": len(final_chunks),
        },
    }
    per_query = {"group_id": group.group_id, "metrics": metrics}
    return prediction, trace, per_query


def _git_revision(root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _package_versions() -> dict[str, str | None]:
    versions = {}
    for name in (
        "pyserini",
        "faiss-cpu",
        "sentence-transformers",
        "transformers",
        "torch",
        "pydantic",
        "PyYAML",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _initialize_components(
    registry: Mapping[str, Retriever], system_names: Sequence[str], reranker: Reranker
) -> None:
    initialized = set()
    for component in [registry[name] for name in system_names] + [reranker]:
        if id(component) in initialized:
            continue
        initializer = getattr(component, "initialize", None)
        if callable(initializer):
            initializer()
        initialized.add(id(component))


def _git_dirty(root: Path) -> bool | None:
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        return bool(completed.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_hashes(root: Path) -> dict[str, str]:
    paths = [root / "requirements.txt"]
    source_root = root / "src"
    if source_root.exists():
        paths.extend(sorted(source_root.rglob("*.py")))
    return {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in paths
        if path.is_file()
    }


def run_evaluation(
    config: EvalConfig,
    system_names: Sequence[str] = SYSTEM_NAMES,
    limit: int | None = None,
    run_dir: str | Path | None = None,
    raw_config: bytes | None = None,
    system_registry: Mapping[str, Retriever] | None = None,
    reranker: Reranker | None = None,
) -> Path:
    if not system_names or len(system_names) != len(set(system_names)):
        raise ValueError("Systems must be a non-empty unique sequence")
    unknown = set(system_names) - set(SYSTEM_NAMES)
    if unknown:
        raise ValueError(f"Unknown systems: {sorted(unknown)}")
    _set_deterministic_seed()
    benchmark = load_benchmark(config, limit)
    store = _load_store(config, benchmark)
    registry = system_registry or dict(build_systems(config, store))
    missing = set(system_names) - registry.keys()
    if missing:
        raise ValueError(f"Systems missing from registry: {sorted(missing)}")
    common_reranker = reranker or JinaReranker(config)
    _initialize_components(registry, system_names, common_reranker)

    if run_dir is None:
        identity = {
            "config": config.model_dump(mode="json", exclude={"output_dir"}),
            "systems": list(system_names),
            "limit": limit,
            "benchmark": benchmark.hashes,
        }
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        destination = config.output_dir / f"run_{digest}"
    else:
        destination = Path(run_dir)
    if destination.exists():
        raise FileExistsError(f"Run directory already exists: {destination}")
    destination.mkdir(parents=True)

    predictions = []
    traces = []
    per_query = []
    for system_name in system_names:
        retriever = registry[system_name]
        for group in benchmark.groups:
            prediction, trace, query_metrics = _evaluate_group(
                group, retriever, common_reranker, benchmark, config, store
            )
            prediction["system"] = system_name
            trace["system"] = system_name
            query_metrics["system"] = system_name
            predictions.append(prediction)
            traces.append(trace)
            per_query.append(query_metrics)

    predictions_path = destination / "predictions.jsonl"
    traces_path = destination / "traces.jsonl"
    per_query_path = destination / "per_query_metrics.jsonl"
    metrics_path = destination / "metrics.json"
    config_path = destination / "config.yaml"
    write_jsonl(predictions_path, predictions)
    write_jsonl(traces_path, traces)
    write_jsonl(per_query_path, per_query)
    summary = {
        "schema_version": 1,
        "primary_metric": "Final_Recall@60",
        "evaluation": {
            "aggregation": "unique-query macro",
            "question_status": "answerable",
            "query_groups": len(benchmark.groups),
            "limit": limit,
            "final_cutoff": 60,
            "early_cutoff": 10,
        },
        "systems": {},
    }
    system_summaries = {}
    for name in system_names:
        joined = []
        for metrics_row, trace_row in zip(
            (row for row in per_query if row["system"] == name),
            (row for row in traces if row["system"] == name),
        ):
            if metrics_row["group_id"] != trace_row["group_id"]:
                raise RuntimeError("Internal per-query artifact order mismatch")
            joined.append({**metrics_row, **trace_row})
        system_summaries[name] = _system_summary(joined)
    summary["systems"] = system_summaries
    write_json(metrics_path, summary)
    if raw_config is None:
        raw_config = yaml.safe_dump(
            config.model_dump(mode="json"), sort_keys=False, allow_unicode=True
        ).encode("utf-8")
    config_path.write_bytes(raw_config)

    artifact_paths = [predictions_path, traces_path, per_query_path, metrics_path, config_path]
    input_paths = {
        "chunks": config.chunks_path,
        "faiss_index": config.faiss_index_path,
        "faiss_meta": config.faiss_meta_path,
        "questions": config.questions_path,
        "coverage": config.coverage_path,
        "qrels": config.qrels_path,
        "benchmark_manifest": config.benchmark_manifest_path,
    }
    manifest = {
        "schema_version": 1,
        "run_id": destination.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_revision": _git_revision(config.project_root),
        "git_dirty": _git_dirty(config.project_root),
        "source_sha256": _source_hashes(config.project_root),
        "python": platform.python_version(),
        "systems": list(system_names),
        "models": {
            "dense": {
                "name": config.dense_model,
                "revision": config.dense_revision,
                "device": config.dense_device,
            },
            "reranker": {
                "name": config.reranker_model,
                "revision": config.reranker_revision,
                "device": config.reranker_device,
                "dtype": config.reranker_dtype,
                "max_context_tokens": config.reranker_max_context_tokens,
            },
        },
        "retrieval": {
            "candidate_k": config.candidate_k,
            "final_k": 60,
            "rrf_k": config.rrf_k,
            "bm25": {"k1": config.bm25_k1, "b": config.bm25_b},
            "analyzer": "org.apache.lucene.analysis.ru.RussianAnalyzer",
        },
        "benchmark_hashes": benchmark.hashes,
        "corpus_sha256": corpus_sha256(store.chunks),
        "input_sha256": {name: file_sha256(path) for name, path in input_paths.items()},
        "config_sha256": hashlib.sha256(raw_config).hexdigest(),
        "artifact_sha256": {
            path.name: file_sha256(path) for path in artifact_paths
        },
        "package_versions": _package_versions(),
    }
    write_json(destination / "manifest.json", manifest)
    return destination
