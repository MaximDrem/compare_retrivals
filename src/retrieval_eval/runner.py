from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import random
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml
from tqdm import tqdm

from common.chunk_store import ChunkDatabase
from retrieval_eval.adore import (
    ADORE_PROMPT_CONFIGURATION,
    ADORE_QUERYGYM_COMMIT,
    ADORE_REFERENCE_COMMIT,
    adore_prompt_manifest,
    adore_prompt_sha256,
)
from retrieval_eval.ar1 import (
    AR1_ACTION_SCHEMA,
    AR1_FINISH_ACTION_SCHEMA,
    ar1_prompt_manifest,
    ar1_prompt_sha256,
    ar1_schema_sha256,
)
from retrieval_eval.ar1_qa import (
    AR1_QA_ACTION_SCHEMA,
    AR1_QA_FINISH_ACTION_SCHEMA,
    AR1_QA_PROMPT_CONFIGURATION,
    AR1_QA_SUFFICIENCY_SCHEMA,
    ar1_qa_prompt_manifest,
    ar1_qa_prompt_sha256,
    ar1_qa_schema_sha256,
)
from retrieval_eval.config import EvalConfig
from retrieval_eval.csqe import (
    CSQE_ONE_SHOT_SOURCE,
    csqe_prompt_sha256,
)
from retrieval_eval.csqe_dense import CSQE_DENSE_INTEGRATION
from retrieval_eval.dataset import load_benchmark
from retrieval_eval.hyde import hyde_prompt_sha256
from retrieval_eval.io import (
    corpus_sha256,
    file_sha256,
    write_json,
    write_jsonl,
)
from retrieval_eval.metrics import macro_metrics, score_ranking
from retrieval_eval.mugi import mugi_prompt_sha256
from retrieval_eval.mugi_dense import (
    MUGI_DENSE_INTEGRATION,
    MUGI_OFFICIAL_CODE_REVISION,
)
from retrieval_eval.query2doc import (
    QUERY2DOC_FEW_SHOT_EXAMPLES,
    QUERY2DOC_FEW_SHOT_SOURCE,
    query2doc_prompt_sha256,
)
from retrieval_eval.reranker import JinaReranker
from retrieval_eval.systems import build_systems
from retrieval_eval.types import (
    Benchmark,
    EvaluationRecord,
    InRunSource,
    QueryGroup,
    Reranker,
    Retriever,
)


SYSTEM_NAMES = (
    "BM25",
    "BM25+RM3",
    "Query2doc",
    "Query2doc-Dense-Jina",
    "CSQE",
    "CSQE-Dense-Jina",
    "ADORE",
    "MuGI",
    "MuGI-Dense-Jina",
    "MuGI-Hybrid-RRF",
    "Dense-Jina",
    "HyDE",
    "B1W",
    "AR-1",
    "AR-1-QA",
)
PRIMARY_FULL_SYSTEM_NAMES = tuple(
    name for name in SYSTEM_NAMES if name not in {"AR-1", "AR-1-QA"}
)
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


def _source_retrieval_latency_ms(retriever_trace: object) -> float:
    if (
        not isinstance(retriever_trace, dict)
        or "source_retrieval_latency_ms" not in retriever_trace
    ):
        return 0.0
    value = retriever_trace["source_retrieval_latency_ms"]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("Retriever returned invalid source retrieval latency")
    return float(value)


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
                for name in (
                    "retrieval",
                    "retrieval_own",
                    "retrieval_source",
                    "rerank",
                    "total",
                )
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
    reranker_lock: threading.Lock,
) -> tuple[dict, dict, dict]:
    started = time.perf_counter()
    retrieval_started = started
    retrieval_latency = None
    own_retrieval_latency = None
    source_retrieval_latency = 0.0
    retriever_trace = None
    rerank_latency = None
    candidates: list[str] = []
    candidate_count = 0
    final_chunks: list[dict] = []
    failure = None
    stage = "retrieval"
    try:
        raw_candidates = retriever.retrieve(group.query, config.candidate_k)
        own_retrieval_latency = (time.perf_counter() - retrieval_started) * 1000
        retriever_trace = getattr(retriever, "last_trace", None)
        source_retrieval_latency = _source_retrieval_latency_ms(retriever_trace)
        retrieval_latency = own_retrieval_latency + source_retrieval_latency
        if isinstance(raw_candidates, Sequence) and not isinstance(raw_candidates, (str, bytes)):
            candidate_count = len(raw_candidates)
        candidates = _validate_candidates(raw_candidates, config.candidate_k, store)
        documents = [store.get_by_id(chunk_id).text for chunk_id in candidates]
        stage = "rerank"
        rerank_started = time.perf_counter()
        scores = []
        with reranker_lock:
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
        retriever_trace = getattr(retriever, "last_trace", None)
        if own_retrieval_latency is None:
            own_retrieval_latency = (time.perf_counter() - retrieval_started) * 1000
        if retrieval_latency is None:
            retrieval_latency = own_retrieval_latency + source_retrieval_latency
        failure = {
            "stage": stage,
            "type": type(error).__name__,
            "message": str(error),
        }
        final_chunks = []
        metrics = {name: 0.0 for name in METRIC_NAMES}
    total_latency = (time.perf_counter() - started) * 1000 + source_retrieval_latency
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
            "retrieval_own": own_retrieval_latency,
            "retrieval_source": source_retrieval_latency,
            "rerank": rerank_latency,
            "total": total_latency,
        },
        "output_sizes": {
            "candidate": candidate_count,
            "accepted_candidate": len(candidates),
            "final": len(final_chunks),
        },
    }
    if retriever_trace is not None:
        trace["retriever_trace"] = retriever_trace
    per_query = {"group_id": group.group_id, "metrics": metrics}
    if isinstance(retriever_trace, dict) and {
        "observed_chunk_ids",
        "selected_chunk_ids",
        "discovered_chunk_ids",
    } <= retriever_trace.keys():
        relevance = benchmark.relevance[group.group_id]
        observed_ids = list(retriever_trace["observed_chunk_ids"])
        selected_ids = list(retriever_trace["selected_chunk_ids"])
        observed_relevant = set(observed_ids) & relevance.keys()
        selected_relevant = set(selected_ids) & observed_relevant
        lost_relevant = observed_relevant - selected_relevant
        per_query["ar1_selection"] = {
            "observed_pool_recall": score_ranking(observed_ids[:60], relevance)[
                "Final_Recall@60"
            ],
            "selected_recall": score_ranking(selected_ids, relevance)[
                "Final_Recall@60"
            ],
            "observed_relevant_retained": (
                len(selected_relevant) / len(observed_relevant)
                if observed_relevant
                else None
            ),
            "agent_selection_relevant_losses": len(lost_relevant),
            "lost_relevant_chunk_ids": sorted(lost_relevant),
        }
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
        "requests",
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


def _bind_in_run_sources(
    registry: Mapping[str, Retriever],
    system_names: Sequence[str],
    sources: Mapping[str, InRunSource],
) -> None:
    positions = {name: index for index, name in enumerate(system_names)}
    selected = set(system_names)

    def bind(target: str, source: str) -> None:
        if target not in selected or source not in selected:
            return
        if positions[source] >= positions[target]:
            raise ValueError(f"{source} must run before {target} for in-run reuse")
        binder = getattr(registry[target], "bind_in_run_source", None)
        if not callable(binder):
            raise RuntimeError(f"{target} does not support in-run source reuse")
        binder(sources[source])

    bind("Query2doc-Dense-Jina", "Query2doc")
    bind("CSQE-Dense-Jina", "CSQE")
    bind("MuGI-Dense-Jina", "MuGI")
    for target, source in (
        ("Query2doc-Dense-Jina", "Query2doc"),
        ("CSQE-Dense-Jina", "CSQE"),
        ("MuGI-Dense-Jina", "MuGI"),
    ):
        if target in selected and source not in selected:
            raise ValueError(f"{target} requires {source} in the same run; disk reuse is forbidden")
    if "MuGI-Hybrid-RRF" in selected and not {
        "MuGI",
        "MuGI-Dense-Jina",
    } <= selected:
        raise ValueError(
            "MuGI-Hybrid-RRF requires MuGI and MuGI-Dense-Jina in the same run; "
            "disk reuse is forbidden"
        )
    if {"MuGI", "MuGI-Dense-Jina", "MuGI-Hybrid-RRF"} <= selected:
        for source in ("MuGI", "MuGI-Dense-Jina"):
            if positions[source] >= positions["MuGI-Hybrid-RRF"]:
                raise ValueError(f"{source} must run before MuGI-Hybrid-RRF for in-run reuse")
        binder = getattr(registry["MuGI-Hybrid-RRF"], "bind_in_run_sources", None)
        if not callable(binder):
            raise RuntimeError("MuGI-Hybrid-RRF does not support in-run source reuse")
        binder(sources["MuGI"], sources["MuGI-Dense-Jina"])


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
    runtime_metadata: dict | None = None,
    progress: bool = False,
) -> Path:
    run_started = time.perf_counter()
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
    reranker_lock = threading.Lock()
    provenance_offsets = {
        name: len(getattr(registry[name], "provenance_records", []))
        for name in system_names
    }
    in_run_sources = {
        name: InRunSource(name, config.base_seed) for name in system_names
    }
    _bind_in_run_sources(registry, system_names, in_run_sources)
    queries = [group.query for group in benchmark.groups]
    for name in system_names:
        validator = getattr(registry[name], "validate_queries", None)
        if callable(validator):
            validator(queries)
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
    evaluation_started = time.perf_counter()
    systems_progress = (
        tqdm(
            system_names,
            desc="Systems",
            unit="system",
            position=0,
            dynamic_ncols=True,
            mininterval=1.0,
        )
        if progress
        else None
    )
    if progress:
        tqdm.write(f"Run directory: {destination}")
    total_failures = 0
    for system_name in systems_progress if progress else system_names:
        retriever = registry[system_name]
        group_progress = (
            tqdm(
                total=len(benchmark.groups),
                desc=system_name,
                unit="group",
                position=1,
                leave=True,
                dynamic_ncols=True,
                mininterval=1.0,
            )
            if progress
            else None
        )
        system_failures = 0

        def evaluate(group):
            return _evaluate_group(
                group,
                retriever,
                common_reranker,
                benchmark,
                config,
                store,
                reranker_lock,
            )

        executor = None
        if (
            system_name in {"Query2doc", "ADORE"}
            and config.parallel_query_workers > 1
        ):
            executor = ThreadPoolExecutor(max_workers=config.parallel_query_workers)
            group_results = executor.map(evaluate, benchmark.groups)
        else:
            group_results = map(evaluate, benchmark.groups)
        try:
            for group, (prediction, trace, query_metrics) in zip(
                benchmark.groups, group_results
            ):
                prediction["system"] = system_name
                trace["system"] = system_name
                query_metrics["system"] = system_name
                if trace["technical_failure"] is None:
                    in_run_sources[system_name].record(
                        EvaluationRecord(
                            query=group.query,
                            candidate_chunk_ids=tuple(prediction["candidate_chunk_ids"]),
                            retriever_trace=trace.get("retriever_trace", {}),
                            retrieval_latency_ms=trace["latency_ms"]["retrieval"],
                        )
                    )
                else:
                    system_failures += 1
                    total_failures += 1
                predictions.append(prediction)
                traces.append(trace)
                per_query.append(query_metrics)
                if group_progress is not None:
                    scheduler = getattr(retriever, "llm_scheduler", None)
                    postfix = {"failed": system_failures}
                    if scheduler is not None:
                        snapshot = scheduler.snapshot()
                        postfix["llm_done"] = snapshot["completed_calls"]
                        postfix["llm_active"] = snapshot["active_calls"]
                    group_progress.set_postfix(postfix, refresh=False)
                    group_progress.update(1)
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
            if group_progress is not None:
                group_progress.close()
        if systems_progress is not None:
            systems_progress.set_postfix({"failed": total_failures}, refresh=False)

    if systems_progress is not None:
        systems_progress.close()
    predictions_path = destination / "predictions.jsonl"
    traces_path = destination / "traces.jsonl"
    per_query_path = destination / "per_query_metrics.jsonl"
    llm_calls_path = destination / "llm_calls.jsonl"
    metrics_path = destination / "metrics.json"
    config_path = destination / "config.yaml"
    write_jsonl(predictions_path, predictions)
    write_jsonl(traces_path, traces)
    write_jsonl(per_query_path, per_query)
    llm_call_records = [
        record
        for name in system_names
        for record in getattr(registry[name], "provenance_records", [])[
            provenance_offsets[name] :
        ]
    ]
    llm_call_records.sort(
        key=lambda record: json.dumps(record, ensure_ascii=False, sort_keys=True)
    )
    write_jsonl(llm_calls_path, llm_call_records)
    schedulers = {}
    for name in system_names:
        scheduler = getattr(registry[name], "llm_scheduler", None)
        if scheduler is not None:
            schedulers[id(scheduler)] = scheduler
    if len(schedulers) > 1:
        raise RuntimeError("Parallel protocol requires one shared LLM scheduler")
    scheduler_snapshot = (
        next(iter(schedulers.values())).snapshot() if schedulers else None
    )
    evaluation_wall_seconds = time.perf_counter() - evaluation_started
    run_wall_seconds = time.perf_counter() - run_started
    performance = {
        "run_wall_clock_seconds": run_wall_seconds,
        "evaluation_wall_clock_seconds": evaluation_wall_seconds,
        "unique_query_groups": len(benchmark.groups),
        "system_group_evaluations": len(predictions),
        "groups_per_hour": len(benchmark.groups) / evaluation_wall_seconds * 3600,
        "system_group_evaluations_per_hour": len(predictions)
        / evaluation_wall_seconds
        * 3600,
        "parallel_query_workers": config.parallel_query_workers,
        "parallel_query_systems": [
            name for name in system_names if name in {"Query2doc", "ADORE"}
        ],
        "llm_scheduler": scheduler_snapshot,
        "latency_semantics": (
            "per-query wall latency includes queueing; dependent cumulative latency "
            "need not equal concurrent run wall time"
        ),
    }
    summary = {
        "schema_version": 1,
        "primary_metric": "Final_Recall@60",
        "evaluation": {
            "aggregation": "unique-query macro",
            "question_status": "answerable",
            "query_groups": len(benchmark.groups),
            "limit": limit,
            "base_seed": config.base_seed,
            "llm_max_in_flight": config.llm_max_in_flight,
            "parallel_query_workers": config.parallel_query_workers,
            "final_cutoff": 60,
            "early_cutoff": 10,
        },
        "performance": performance,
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
        if name in {"AR-1", "AR-1-QA"}:
            diagnostic_rows = [
                row.get("retriever_trace")
                for row in joined
                if isinstance(row.get("retriever_trace"), dict)
            ]
            stop_reasons: dict[str, int] = {}
            finalization_triggers: dict[str, int] = {}
            finalization_statuses: dict[str, int] = {}
            for row in diagnostic_rows:
                reason = row.get("stop_reason")
                if isinstance(reason, str):
                    stop_reasons[reason] = stop_reasons.get(reason, 0) + 1
                finalization = row.get("finalization", {})
                if finalization.get("used"):
                    trigger = finalization.get("trigger")
                    status = finalization.get("status")
                    if isinstance(trigger, str):
                        finalization_triggers[trigger] = (
                            finalization_triggers.get(trigger, 0) + 1
                        )
                    if isinstance(status, str):
                        finalization_statuses[status] = (
                            finalization_statuses.get(status, 0) + 1
                        )
            diagnostics = {
                diagnostic_name: _distribution(
                    [float(row.get(field, 0)) for row in diagnostic_rows]
                )
                for diagnostic_name, field in (
                    ("searches", "searches"),
                    ("llm_calls", "llm_calls"),
                    ("retry_calls", "retry_count"),
                    ("backend_raw_hits", "backend_raw_hits"),
                    ("fused_candidate_positions", "fused_candidate_positions"),
                )
            }
            diagnostics.update(
                {
                    diagnostic_name: _distribution(
                        [float(len(row.get(field, []))) for row in diagnostic_rows]
                    )
                    for diagnostic_name, field in (
                        ("discovered", "discovered_chunk_ids"),
                        ("observed", "observed_chunk_ids"),
                        ("selected", "selected_chunk_ids"),
                    )
                }
            )
            diagnostics["stop_reasons"] = stop_reasons
            diagnostics["finalization"] = {
                "triggers": finalization_triggers,
                "statuses": finalization_statuses,
                "llm_calls": _distribution(
                    [
                        float(row.get("finalization", {}).get("llm_calls", 0))
                        for row in diagnostic_rows
                    ]
                ),
                "retries": _distribution(
                    [
                        float(row.get("finalization", {}).get("retries", 0))
                        for row in diagnostic_rows
                    ]
                ),
            }
            selection_rows = [
                row["ar1_selection"] for row in joined if "ar1_selection" in row
            ]
            retained = [
                row["observed_relevant_retained"]
                for row in selection_rows
                if row["observed_relevant_retained"] is not None
            ]
            losses = [
                float(row["agent_selection_relevant_losses"])
                for row in selection_rows
            ]
            diagnostics["selection"] = {
                "observed_pool_recall": (
                    math.fsum(row["observed_pool_recall"] for row in selection_rows)
                    / len(selection_rows)
                    if selection_rows
                    else None
                ),
                "selected_recall": (
                    math.fsum(row["selected_recall"] for row in selection_rows)
                    / len(selection_rows)
                    if selection_rows
                    else None
                ),
                "observed_relevant_retained": (
                    math.fsum(retained) / len(retained) if retained else None
                ),
                "retention_denominator_groups": len(retained),
                "agent_selection_relevant_losses": math.fsum(losses),
                "agent_selection_relevant_losses_per_query": (
                    math.fsum(losses) / len(losses) if losses else None
                ),
                "lost_relevant_chunk_ids": sorted(
                    {
                        chunk_id
                        for row in selection_rows
                        for chunk_id in row["lost_relevant_chunk_ids"]
                    }
                ),
            }
            if name == "AR-1-QA":
                diagnostics["qa"] = {
                    "rounds": _distribution(
                        [float(row.get("qa_rounds", 0)) for row in diagnostic_rows]
                    ),
                    "llm_calls": _distribution(
                        [float(row.get("qa_llm_calls", 0)) for row in diagnostic_rows]
                    ),
                    "retry_calls": _distribution(
                        [float(row.get("qa_retry_count", 0)) for row in diagnostic_rows]
                    ),
                    "follow_ups": _distribution(
                        [
                            float(len(row.get("qa_follow_ups", [])))
                            for row in diagnostic_rows
                        ]
                    ),
                    "missing_facets": _distribution(
                        [
                            float(
                                sum(
                                    len(assessment.get("missing_facets", []))
                                    for assessment in row.get("qa_assessments", [])
                                )
                            )
                            for row in diagnostic_rows
                        ]
                    ),
                    "sufficient_finishes": stop_reasons.get(
                        "qa_sufficient_finish", 0
                    ),
                    "round_budget_finishes": stop_reasons.get("qa_round_budget", 0),
                }
            system_summaries[name]["diagnostics"] = diagnostics
    summary["systems"] = system_summaries
    write_json(metrics_path, summary)
    if raw_config is None:
        raw_config = yaml.safe_dump(
            config.model_dump(mode="json"), sort_keys=False, allow_unicode=True
        ).encode("utf-8")
    config_path.write_bytes(raw_config)

    artifact_paths = [
        predictions_path,
        traces_path,
        per_query_path,
        llm_calls_path,
        metrics_path,
        config_path,
    ]
    input_paths = {
        "chunks": config.chunks_path,
        "faiss_index": config.faiss_index_path,
        "faiss_meta": config.faiss_meta_path,
        "questions": config.questions_path,
        "coverage": config.coverage_path,
        "qrels": config.qrels_path,
        "benchmark_manifest": config.benchmark_manifest_path,
    }
    query2doc_dense_source = None
    if "Query2doc-Dense-Jina" in system_names:
        query2doc_dense_source = getattr(
            registry["Query2doc-Dense-Jina"], "source_artifact_manifest", None
        )
        if not isinstance(query2doc_dense_source, dict):
            raise RuntimeError("Query2doc-Dense-Jina did not load its source artifact")
    csqe_dense_source = None
    if "CSQE-Dense-Jina" in system_names:
        csqe_dense_source = getattr(
            registry["CSQE-Dense-Jina"], "source_artifact_manifest", None
        )
        if not isinstance(csqe_dense_source, dict):
            raise RuntimeError("CSQE-Dense-Jina did not load its source artifact")
    mugi_dense_source = None
    if "MuGI-Dense-Jina" in system_names:
        mugi_dense_source = getattr(
            registry["MuGI-Dense-Jina"], "source_artifact_manifest", None
        )
        if not isinstance(mugi_dense_source, dict):
            raise RuntimeError("MuGI-Dense-Jina did not load its source artifact")
    mugi_hybrid_source = None
    if "MuGI-Hybrid-RRF" in system_names:
        mugi_hybrid_source = getattr(
            registry["MuGI-Hybrid-RRF"], "source_artifact_manifest", None
        )
        if not isinstance(mugi_hybrid_source, dict):
            raise RuntimeError("MuGI-Hybrid-RRF did not load its source artifacts")
    adore_call_records = []
    if "ADORE" in registry:
        adore_call_records = sorted(
            getattr(registry["ADORE"], "call_records", []),
            key=lambda record: json.dumps(
                record, sort_keys=True, ensure_ascii=False
            ),
        )
    ar1_call_records = []
    if "AR-1" in system_names:
        ar1_call_records = sorted(
            getattr(registry["AR-1"], "call_records", []),
            key=lambda record: json.dumps(
                record, sort_keys=True, ensure_ascii=False
            ),
        )
    ar1_qa_call_records = []
    if "AR-1-QA" in system_names:
        ar1_qa_call_records = sorted(
            getattr(registry["AR-1-QA"], "call_records", []),
            key=lambda record: json.dumps(
                record, sort_keys=True, ensure_ascii=False
            ),
        )
    manifest = {
        "schema_version": 1,
        "run_id": destination.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_revision": _git_revision(config.project_root),
        "git_dirty": _git_dirty(config.project_root),
        "source_sha256": _source_hashes(config.project_root),
        "python": platform.python_version(),
        "runtime": runtime_metadata or {},
        "performance": performance,
        "evaluation": {
            "base_seed": config.base_seed,
            "frozen_seed_schedule": [0, 1, 2],
            "aggregation_unit": "unique-query macro within each base_seed",
            "llm_max_in_flight": config.llm_max_in_flight,
            "parallel_query_workers": config.parallel_query_workers,
        },
        "systems": list(system_names),
        "models": {
            "llm_artifact": {
                "path": config.llm_artifact_path,
                "size_bytes": config.llm_artifact_size_bytes,
                "sha256": config.llm_artifact_sha256,
            },
            "dense": {
                "name": config.dense_model,
                "revision": config.dense_revision,
                "device": config.dense_device,
            },
            "query2doc": {
                "name": config.query2doc_model,
                "endpoint": config.query2doc_endpoint,
                "timeout_seconds": config.query2doc_timeout_seconds,
            },
            "csqe": {
                "name": config.csqe_model,
                "endpoint": config.csqe_endpoint,
                "timeout_seconds": config.csqe_timeout_seconds,
            },
            "adore": {
                "name": config.adore_model,
                "endpoint": config.adore_endpoint,
                "timeout_seconds": config.adore_timeout_seconds,
                "quantization": "IQ4_XS",
            },
            "ar1": {
                "name": config.ar1_model,
                "endpoint": config.ar1_endpoint,
                "timeout_seconds": config.ar1_timeout_seconds,
                "quantization": "IQ4_XS",
                "backend": "llama.cpp-chat-completions",
            },
            "ar1_qa": {
                "name": config.ar1_qa_model,
                "endpoint": config.ar1_qa_endpoint,
                "timeout_seconds": config.ar1_qa_timeout_seconds,
                "quantization": "IQ4_XS",
                "backend": "llama.cpp-chat-completions",
            },
            "mugi": {
                "name": config.mugi_model,
                "endpoint": config.mugi_endpoint,
                "timeout_seconds": config.mugi_timeout_seconds,
            },
            "hyde": {
                "name": config.hyde_model,
                "endpoint": config.hyde_endpoint,
                "timeout_seconds": config.hyde_timeout_seconds,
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
            "rm3": {
                "implementation": "pyserini-python",
                "fb_docs": config.rm3_fb_docs,
                "fb_terms": config.rm3_fb_terms,
                "original_query_weight": config.rm3_original_query_weight,
                "filter_terms": config.rm3_filter_terms,
            },
            "query2doc": {
                "paper": "https://aclanthology.org/2023.emnlp-main.585/",
                "few_shot_source": QUERY2DOC_FEW_SHOT_SOURCE,
                "few_shot_count": len(QUERY2DOC_FEW_SHOT_EXAMPLES),
                "prompt_sha256": query2doc_prompt_sha256(),
                "num_pseudo_documents": config.query2doc_num_pseudo_documents,
                "query_repetitions": config.query2doc_query_repetitions,
                "generation": {
                    "max_tokens": config.query2doc_max_tokens,
                    "temperature": config.query2doc_temperature,
                    "top_p": config.query2doc_top_p,
                    "top_k": config.query2doc_top_k,
                    "min_p": config.query2doc_min_p,
                    "presence_penalty": config.query2doc_presence_penalty,
                    "repetition_penalty": config.query2doc_repetition_penalty,
                    "dry_multiplier": config.query2doc_dry_multiplier,
                    "dry_base": config.query2doc_dry_base,
                    "dry_allowed_length": config.query2doc_dry_allowed_length,
                    "seed": config.query2doc_seed + config.base_seed,
                    "enable_thinking": config.query2doc_enable_thinking,
                    "reasoning_format": config.query2doc_reasoning_format,
                },
            },
            "query2doc_dense_jina": {
                "paper": "https://aclanthology.org/2023.emnlp-main.585/",
                "paired_system": "Query2doc",
                "source_generation_artifact": query2doc_dense_source,
                "backend": "shared-dense-jina-faiss",
                "integration": "original-query[SEP]accepted-pseudo-document",
                "query_repetitions_for_dense": False,
                "embedding_averaging": False,
                "new_llm_calls": 0,
                "prompt_sha256": query2doc_prompt_sha256(),
                "num_pseudo_documents": config.query2doc_num_pseudo_documents,
                "generation": {
                    "max_tokens": config.query2doc_max_tokens,
                    "temperature": config.query2doc_temperature,
                    "top_p": config.query2doc_top_p,
                    "top_k": config.query2doc_top_k,
                    "min_p": config.query2doc_min_p,
                    "presence_penalty": config.query2doc_presence_penalty,
                    "repetition_penalty": config.query2doc_repetition_penalty,
                    "dry_multiplier": config.query2doc_dry_multiplier,
                    "dry_base": config.query2doc_dry_base,
                    "dry_allowed_length": config.query2doc_dry_allowed_length,
                    "seed": config.query2doc_seed + config.base_seed,
                    "enable_thinking": config.query2doc_enable_thinking,
                    "reasoning_format": config.query2doc_reasoning_format,
                },
                "adaptations": [
                    "accepted Query2doc BM25 pseudo-documents reused without new LLM calls",
                    "original query and pseudo-document joined with [SEP] and encoded once",
                    "shared Dense-Jina encoder and existing FAISS index replace only the BM25 backend",
                    "common canonical-ID validation, Jina reranker and scorer retained",
                ],
            },
            "csqe": {
                "paper": "https://aclanthology.org/2024.eacl-short.34/",
                "code": "https://github.com/Yibin-Lei/CSQE",
                "reproduction_status": "adaptation-not-exact-reproduction",
                "prompt_sha256": csqe_prompt_sha256(),
                "one_shot_source": CSQE_ONE_SHOT_SOURCE,
                "prompt_adaptation": "russian-translation-russian-only-verbatim-extraction",
                "initial_retrieval": {
                    "backend": "shared-lucene-bm25",
                    "depth": config.csqe_initial_k,
                    "document_tokenizer": "spacy-blank-ru",
                    "max_document_tokens": config.csqe_max_document_tokens,
                    "max_document_characters": config.csqe_max_document_characters,
                    "qrels_used": False,
                },
                "expansion": {
                    "keqe_generations": config.csqe_num_expansions_per_type,
                    "corpus_generations": config.csqe_num_expansions_per_type,
                    "query_repetitions": config.csqe_num_expansions_per_type,
                    "key_sentence_extraction": "double-quoted-spans-joined-with-spaces",
                    "combination": "query-repetitions-keqe-and-corpus-sentences",
                    "lowercase": True,
                },
                "final_backend": "shared-lucene-bm25",
                "adaptations": [
                    "GPT-3.5-Turbo-0301 replaced by configured local LLM via llama.cpp",
                    "temperature changed from 1.0 to 0.7 and fixed llama.cpp sampling parameters added",
                    "English spaCy tokenizer replaced by Russian tokenizer",
                    "prompts and one-shot translated to Russian with Russian-only verbatim output instructions",
                    "shared RussianAnalyzer BM25 and common 60-ID reranking pipeline",
                ],
                "generation": {
                    "request_count": 2,
                    "n_per_request": config.csqe_num_expansions_per_type,
                    "seed_strategy": "seed for KEQE; seed + 1 for corpus extraction",
                    "max_tokens": config.csqe_max_tokens,
                    "temperature": config.csqe_temperature,
                    "top_p": config.csqe_top_p,
                    "top_k": config.csqe_top_k,
                    "min_p": config.csqe_min_p,
                    "presence_penalty": config.csqe_presence_penalty,
                    "repetition_penalty": config.csqe_repetition_penalty,
                    "seed": config.csqe_seed + config.base_seed,
                    "enable_thinking": config.csqe_enable_thinking,
                },
            },
            "csqe_dense_jina": {
                "paper": "https://aclanthology.org/2024.eacl-short.34/",
                "paper_sections": ["4.2"],
                "code": "https://github.com/Yibin-Lei/CSQE",
                "reproduction_status": "dense-backend-adaptation-not-exact-reproduction",
                "paired_system": "CSQE",
                "source_generation_artifact": csqe_dense_source,
                "backend": {
                    "initial": "shared-lucene-bm25",
                    "final": "shared-dense-jina-faiss",
                },
                "initial_depth": config.csqe_initial_k,
                "initial_document_ids_match_paired_run": True,
                "integration": CSQE_DENSE_INTEGRATION,
                "separate_query_and_expansion_encoding": True,
                "embedding_aggregation": "unweighted-arithmetic-mean",
                "post_aggregation_normalization": False,
                "bm25_expanded_query_encoded": False,
                "candidate_pool": "full-existing-faiss-index",
                "candidate_k": config.candidate_k,
                "dense_model": config.dense_model,
                "dense_revision": config.dense_revision,
                "faiss_metric": "inner-product",
                "new_llm_calls": 0,
                "prompt_sha256": csqe_prompt_sha256(),
                "generation": {
                    "request_count": 2,
                    "n_per_request": config.csqe_num_expansions_per_type,
                    "seed_strategy": "seed for KEQE; seed + 1 for corpus extraction",
                    "max_tokens": config.csqe_max_tokens,
                    "temperature": config.csqe_temperature,
                    "top_p": config.csqe_top_p,
                    "top_k": config.csqe_top_k,
                    "min_p": config.csqe_min_p,
                    "presence_penalty": config.csqe_presence_penalty,
                    "repetition_penalty": config.csqe_repetition_penalty,
                    "seed": config.csqe_seed + config.base_seed,
                    "enable_thinking": config.csqe_enable_thinking,
                },
                "adaptations": [
                    "accepted CSQE BM25 expansions reused without new LLM calls",
                    "current shared BM25 top-k initial IDs are checked against the paired run",
                    "original Contriever replaced by configured Dense-Jina at its immutable revision",
                    "original query, KEQE responses and extracted corpus expansions encoded separately and averaged without weights",
                    "BM25 concatenated expanded query is not used as dense encoder input",
                    "common canonical-ID validation, Jina reranker and scorer retained",
                ],
            },
            "adore": {
                "paper": "https://arxiv.org/abs/2606.13905",
                "paper_version": "v2",
                "code": "https://github.com/aminbigdeli/ADORE",
                "reference_commit": ADORE_REFERENCE_COMMIT,
                "querygym_commit": ADORE_QUERYGYM_COMMIT,
                "reproduction_status": "published-method-adaptation-not-exact-reproduction",
                "prompt_configuration": ADORE_PROMPT_CONFIGURATION,
                "prompt_selection": "single-fixed-primary-no-smoke-tuning",
                "prompt_sha256": adore_prompt_sha256(),
                "prompts": adore_prompt_manifest(),
                "algorithm": {
                    "loop": ["Adapt", "Observe", "Relevance Evaluate"],
                    "round_1": "zero-shot pseudo-passages",
                    "rounds_2_plus": "previous-round graded retrieval feedback",
                    "relevance_assessor": "local-llm-umbrela-no-qrels",
                    "final_ranking": "one-last-shared-bm25-search-from-last-round-pseudo-passages",
                },
                "max_rounds": config.adore_max_rounds,
                "k_pseudo_refs": config.adore_k_pseudo_refs,
                "alpha_repeat": config.adore_alpha_repeat,
                "retrieval_depth": config.adore_retrieval_depth,
                "judge_depth": config.adore_judge_depth,
                "evidence_scope": config.adore_evidence_scope,
                "termination": {
                    "all_score_3": config.adore_termination_all_score_3,
                    "coverage_saturation": config.adore_termination_coverage_saturation,
                    "min_new_docs": config.adore_saturation_min_new_docs,
                    "consecutive_rounds": config.adore_saturation_consecutive_rounds,
                    "round_budget": config.adore_max_rounds,
                },
                "backend": "shared-lucene-bm25-russian-analyzer",
                "final_candidate_limit": 60,
                "qrels_used": False,
                "observations": {
                    "canonical_chunk_ids": True,
                    "raw_chunk_text": "full-unmodified",
                    "numeric_retrieval_scores_exposed_to_llm": False,
                    "read_tool": False,
                },
                "output_schema": {
                    "reformulator": "plain-text pseudo-passage",
                    "judge": "##final score: [0-3]",
                    "feedback_labels": [
                        "[score 3]",
                        "[score 2]",
                        "[score 1, intent-drifted]",
                        "[score 0, irrelevant]",
                    ],
                },
                "generation": {
                    "reformulator_max_tokens": config.adore_reformulator_max_tokens,
                    "judge_max_tokens": config.adore_judge_max_tokens,
                    "num_threads": config.adore_num_threads,
                    "base_seed": config.base_seed,
                    "seed_strategy": "sha256-json-call-identity-first-8-bytes-plus-base-seed-masked-to-31-bits",
                    "call_identity_fields": [
                        "query",
                        "round_idx",
                        "role",
                        "call_index",
                        "retry",
                        "chunk_id",
                    ],
                    "call_seeds": adore_call_records,
                    "temperature": config.adore_temperature,
                    "top_p": config.adore_top_p,
                    "presence_penalty": config.adore_presence_penalty,
                    "extra_body": {
                        "top_k": config.adore_top_k,
                        "min_p": config.adore_min_p,
                        "repeat_penalty": config.adore_repetition_penalty,
                        "chat_template_kwargs": {
                            "enable_thinking": config.adore_enable_thinking
                        },
                    },
                    "judge_parse_retries": 1,
                    "length_retry_policy": {
                        "trigger": "finish_reason=length",
                        "max_additional_attempts_per_parse_attempt": config.adore_max_retries,
                        "retry_identity": "monotonic across length and judge parse retries",
                        "other_errors": "no_retry",
                    },
                },
                "original_configuration_differences": [
                    "GPT-4.1 reformulator and judge replaced by configured local LLM via llama.cpp port 8070",
                    "reformulator temperature 1.0 and judge temperature 0.0 both fixed to 0.7; top_p=0.8, min_p=0.0, top_k=20, repeat_penalty=1.0 and enable_thinking=false; other sampling parameters are recorded in generation",
                    "reference English prompts translated to Russian; structured labels and judge output schema preserved",
                    "shared RussianAnalyzer BM25 uses the common k1/b and final 60-ID candidate cap instead of a separate index and 1000-ID output",
                    "model-facing evidence uses canonical chunk IDs and full raw chunk text without reference 500-token/320-character truncation or BM25 scores",
                    "benchmark qrels are unavailable to and unused by the LLM relevance assessor",
                    "reformulator max_tokens increased from 128 to 512 and judge max_tokens from 256 to 2048 so local Qwen outputs are not truncated before completion",
                    "within-round LLM fan-out capped at 3 concurrent requests to match the available llama.cpp slots; query groups remain sequential",
                    "deterministic 31-bit per-call seeds are derived from query/round/role/call/retry/chunk identity and recorded with every call",
                    "generation or judge-parse failure uses the last completed-round ranking when available; reference quality/coverage stopping rules are unchanged",
                    "OpenAI disk caching and transient network retries are not enabled; the reference UMBRELA parse retry is preserved",
                ],
            },
            "ar1": {
                "paper": "https://arxiv.org/abs/2210.03629",
                "code": "https://github.com/ysymyth/ReAct",
                "reproduction_status": "react-inspired-retrieval-agent-not-reference-reproduction",
                "prompt_configuration": "russian-react-json-v3",
                "prompt_selection": "single-fixed-primary-no-smoke-tuning",
                "prompt_sha256": ar1_prompt_sha256(),
                "prompts": ar1_prompt_manifest(),
                "model_artifact_sha256": config.llm_artifact_sha256,
                "structured_output": {
                    "response_format": "json_schema",
                    "backend": "llama.cpp-json-schema",
                    "strict": True,
                    "action_schema_sha256": ar1_schema_sha256(AR1_ACTION_SCHEMA),
                    "finish_action_schema_sha256": ar1_schema_sha256(
                        AR1_FINISH_ACTION_SCHEMA
                    ),
                    "invalid_response_retries": 1,
                    "retry_identity_and_seed": "separate-retry-field",
                    "raw_response_persisted_before_parsing": True,
                    "repeated_invalid_response": "technical-failure",
                },
                "algorithm": {
                    "agents": 1,
                    "loop": ["Thought", "Action", "Observation"],
                    "actions": ["search", "finish"],
                    "targeted_follow_up": True,
                    "qa_agents": 0,
                    "additional_agents": 0,
                    "required_searches": None,
                    "required_selected_chunks": None,
                    "budget_exhaustion": "one-finalize-only-call-with-current-observed-chunks",
                    "finalize_only_actions": ["finish"],
                },
                "backend": {
                    "sparse": "shared-lucene-bm25-russian-analyzer",
                    "dense": "shared-dense-jina-faiss",
                    "fusion": "existing-b1w-reciprocal-rank-fusion",
                    "rrf_k": config.rrf_k,
                    "per_search_depth": config.ar1_per_search_depth,
                    "backend_raw_hits": "pre-rrf-bm25-plus-dense-positions",
                    "fused_candidate_positions": "post-rrf-positions",
                    "internal_reranker": False,
                    "common_jina_reranker": True,
                    "common_scorer": True,
                },
                "safety_limits": {
                    "max_episode_steps": config.ar1_max_episode_steps,
                    "max_searches": config.ar1_max_searches,
                    "backend_raw_hit_budget": config.ar1_backend_raw_hit_budget,
                    "backend_raw_hit_budget_unit": "pre-rrf-bm25-plus-dense-positions",
                    "fused_candidate_budget": config.ar1_fused_candidate_budget,
                    "fused_candidate_budget_unit": "post-rrf-fused-positions",
                },
                "observations": {
                    "canonical_chunk_ids": True,
                    "raw_chunk_text": "full-unmodified",
                    "numeric_retrieval_scores_exposed_to_llm": False,
                    "read_tool": False,
                    "history_preserved_within_episode": True,
                },
                "selection": {
                    "source": "agent-observed-canonical-ids-only",
                    "minimum": 0,
                    "maximum": 60,
                    "duplicates": False,
                    "agent_order_preserved_before_common_reranker": True,
                    "automatic_discovered_backfill": False,
                    "unknown_or_unobserved_ids": "rejected-and-recorded-in-trace",
                },
                "generation": {
                    "max_tokens": config.ar1_max_tokens,
                    "n_per_decision": config.ar1_num_generations,
                    "base_seed": config.ar1_seed + config.base_seed,
                    "seed_strategy": "base-seed-plus-sha256-json-call-identity-first-8-bytes-masked-to-31-bits",
                    "call_identity_fields": [
                        "query",
                        "step",
                        "role",
                        "call_index",
                        "retry",
                        "chunk_id",
                    ],
                    "call_seeds": ar1_call_records,
                    "temperature": config.ar1_temperature,
                    "top_p": config.ar1_top_p,
                    "presence_penalty": config.ar1_presence_penalty,
                    "extra_body": {
                        "top_k": config.ar1_top_k,
                        "min_p": config.ar1_min_p,
                        "repeat_penalty": config.ar1_repetition_penalty,
                        "chat_template_kwargs": {
                            "enable_thinking": config.ar1_enable_thinking
                        },
                    },
                    "parse_retries": 1,
                },
                "qrels_used": False,
                "diagnostics": {
                    "selection_qrels_access": "runner-only-post-hoc-common-scorer",
                    "per_query_artifact": "per_query_metrics.jsonl:ar1_selection",
                    "selection_metrics": [
                        "observed_pool_recall",
                        "selected_recall",
                        "observed_relevant_retained",
                        "agent_selection_relevant_losses",
                    ],
                    "finalization_and_retry_statistics": True,
                },
                "adaptations": [
                    "ReAct is used as a design reference for a single retrieval agent, not as a reference implementation",
                    "search uses the existing B1W BM25 and Dense-Jina hybrid with existing RRF at fixed per-search depth",
                    "search observations contain canonical IDs and full raw chunk text with no separate read tool or numeric retrieval scores",
                    "the same agent chooses targeted follow-up searches or finish and filters its own observed IDs without discovered-pool backfill",
                    "llama.cpp strict JSON schemas constrain search/finish actions and finalize-only finish responses; one invalid-response retry uses a distinct identity and seed",
                    "max-search, raw-hit and episode limits trigger one agent finalize-only selection from current observed evidence rather than a discovered-pool fallback",
                    "separate fixed pre-RRF backend and post-RRF fused-position budgets restore four full-depth hybrid searches",
                    "post-hoc selection diagnostics use qrels only in the common runner after retrieval and never enter model-facing payloads",
                    "Russian model-facing prompts and generated queries preserve identifiers and verbatim raw chunk text",
                    "deterministic per-decision seeds bind configured base seed to query/step/role/call/retry/chunk identity",
                    "common candidate validation, Jina reranker, strict technical-failure scoring and common metrics are retained",
                ],
            },
            "ar1_qa": {
                "paper": "https://arxiv.org/abs/2210.03629",
                "completeness_pattern": "https://arxiv.org/abs/2506.16988",
                "reproduction_status": "react-inspired-retrieval-agent-with-external-qa-sufficiency-adaptation",
                "prompt_configuration": AR1_QA_PROMPT_CONFIGURATION,
                "prompt_selection": "single-fixed-primary-no-smoke-tuning",
                "prompt_sha256": ar1_qa_prompt_sha256(),
                "prompts": ar1_qa_prompt_manifest(),
                "model_artifact": {
                    "path": config.llm_artifact_path,
                    "size_bytes": config.llm_artifact_size_bytes,
                    "sha256": config.llm_artifact_sha256,
                    "validation": "path-size-sha256-before-initialization",
                },
                "structured_output": {
                    "response_format": "json_schema",
                    "backend": "llama.cpp-json-schema",
                    "strict": True,
                    "action_schema_sha256": ar1_qa_schema_sha256(
                        AR1_QA_ACTION_SCHEMA
                    ),
                    "finish_action_schema_sha256": ar1_qa_schema_sha256(
                        AR1_QA_FINISH_ACTION_SCHEMA
                    ),
                    "qa_sufficiency_schema_sha256": ar1_qa_schema_sha256(
                        AR1_QA_SUFFICIENCY_SCHEMA
                    ),
                    "invalid_response_retries": 1,
                    "retry_identity_and_seed": "separate-retry-field",
                    "raw_response_persisted_before_parsing": True,
                    "repeated_invalid_response": "technical-failure",
                },
                "algorithm": {
                    "agents": 1,
                    "loop": ["Thought", "Action", "Observation", "QA sufficiency"],
                    "actions": ["search", "finish"],
                    "targeted_follow_up": True,
                    "qa_agents": 1,
                    "qa_role": "external-set-level-evidence-aspect-sufficiency",
                    "qa_answer_generation": False,
                    "qa_answer_correctness_evaluation": False,
                    "qa_follow_up_execution": "shared-hybrid-search-then-agent-continues",
                    "required_searches": None,
                    "required_qa_follow_ups": None,
                    "required_selected_chunks": None,
                    "budget_exhaustion": "one-finalize-only-call-with-current-observed-chunks-then-qa",
                    "finalize_only_actions": ["finish"],
                },
                "backend": {
                    "sparse": "shared-lucene-bm25-russian-analyzer",
                    "dense": "shared-dense-jina-faiss",
                    "fusion": "existing-b1w-reciprocal-rank-fusion",
                    "rrf_k": config.rrf_k,
                    "per_search_depth": config.ar1_qa_per_search_depth,
                    "backend_raw_hits": "pre-rrf-bm25-plus-dense-positions",
                    "fused_candidate_positions": "post-rrf-positions",
                    "internal_reranker": False,
                    "common_jina_reranker": True,
                    "common_scorer": True,
                },
                "safety_limits": {
                    "max_episode_steps": config.ar1_qa_max_episode_steps,
                    "max_searches": config.ar1_qa_max_searches,
                    "max_qa_rounds": config.ar1_qa_max_qa_rounds,
                    "backend_raw_hit_budget": config.ar1_qa_backend_raw_hit_budget,
                    "backend_raw_hit_budget_unit": "pre-rrf-bm25-plus-dense-positions",
                    "fused_candidate_budget": config.ar1_qa_fused_candidate_budget,
                    "fused_candidate_budget_unit": "post-rrf-fused-positions",
                },
                "observations": {
                    "canonical_chunk_ids": True,
                    "raw_chunk_text": "full-unmodified",
                    "numeric_retrieval_scores_exposed_to_llm": False,
                    "read_tool": False,
                    "history_preserved_within_episode": True,
                    "qa_evidence_scope": "current-agent-selected-chunks-only",
                    "qa_history": "all-prior-assessments-missing-facets-and-follow-ups",
                },
                "selection": {
                    "source": "agent-observed-canonical-ids-only",
                    "minimum": 0,
                    "maximum": 60,
                    "duplicates": False,
                    "agent_order_preserved_before_common_reranker": True,
                    "automatic_discovered_backfill": False,
                    "unknown_or_unobserved_ids": "rejected-and-recorded-in-trace",
                    "qa_can_add_ids": False,
                    "qa_can_replace_agent_selection": False,
                },
                "generation": {
                    "agent_max_tokens": config.ar1_qa_max_tokens,
                    "qa_max_tokens": config.ar1_qa_qa_max_tokens,
                    "n_per_decision": config.ar1_qa_num_generations,
                    "base_seed": config.ar1_qa_seed + config.base_seed,
                    "seed_strategy": "base-seed-plus-sha256-json-call-identity-first-8-bytes-masked-to-31-bits",
                    "call_identity_fields": [
                        "query",
                        "step",
                        "role",
                        "call_index",
                        "retry",
                        "chunk_id",
                    ],
                    "call_seeds": ar1_qa_call_records,
                    "temperature": config.ar1_qa_temperature,
                    "top_p": config.ar1_qa_top_p,
                    "top_k": config.ar1_qa_top_k,
                    "min_p": config.ar1_qa_min_p,
                    "presence_penalty": config.ar1_qa_presence_penalty,
                    "repeat_penalty": config.ar1_qa_repetition_penalty,
                    "enable_thinking": config.ar1_qa_enable_thinking,
                    "parse_retries": 1,
                },
                "qrels_used": False,
                "diagnostics": {
                    "selection_qrels_access": "runner-only-post-hoc-common-scorer",
                    "per_query_artifact": "per_query_metrics.jsonl:ar1_selection",
                    "qa_assessments_artifact": "traces.jsonl:retriever_trace.qa_assessments",
                    "stop_reasons_artifact": "traces.jsonl:retriever_trace.stop_reason",
                    "qa_call_and_retry_statistics": True,
                },
                "adaptations": [
                    "ReAct supplies the single-agent Thought/Action/Observation loop and the completeness pattern supplies an external set-level QA sufficiency check",
                    "agent and QA follow-up searches use the existing B1W BM25 and Dense-Jina hybrid with existing RRF at fixed per-search depth",
                    "search observations and QA evidence contain canonical IDs and full raw chunk text with no separate read tool or numeric retrieval scores",
                    "QA evaluates essential evidence aspects rather than generating an answer, judging answer correctness or requiring exhaustion of the discovered pool",
                    "an insufficient QA assessment executes one targeted follow-up search and returns control to the same agent; a sufficient first assessment finishes without extra searches",
                    "QA responses contain no chunk IDs and cannot add IDs or replace the final agent selection; no discovered-pool backfill is used",
                    "all previous QA assessments, missing facets and follow-ups are included in later QA calls and persisted in traces",
                    "llama.cpp strict JSON schemas constrain agent and QA outputs; one invalid-response retry uses a distinct identity and seed",
                    "deterministic per-call seeds bind configured base seed to query/step-or-round/role/call/retry/chunk identity",
                    "Russian model-facing prompts, assessments and generated queries preserve identifiers and verbatim raw chunk text",
                    "common candidate validation, Jina reranker, strict technical-failure scoring and common metrics are retained",
                ],
            },
            "mugi": {
                "paper": "https://aclanthology.org/2024.findings-emnlp.103/",
                "prompt_sha256": mugi_prompt_sha256(),
                "prompt_adaptation": "russian-npa-no-assistant-prefix",
                "num_pseudo_references": config.mugi_num_pseudo_references,
                "integration": "adaptive-query-repetition-concatenation",
                "repetition_beta": config.mugi_repetition_beta,
                "generation": {
                    "n_per_request": 1,
                    "seed_strategy": "seed + reference_index",
                    "max_tokens": config.mugi_max_tokens,
                    "temperature": config.mugi_temperature,
                    "top_p": config.mugi_top_p,
                    "top_k": config.mugi_top_k,
                    "min_p": config.mugi_min_p,
                    "presence_penalty": config.mugi_presence_penalty,
                    "repetition_penalty": config.mugi_repetition_penalty,
                    "seed": config.mugi_seed + config.base_seed,
                    "enable_thinking": config.mugi_enable_thinking,
                },
            },
            "mugi_dense_jina": {
                "paper": "https://aclanthology.org/2024.findings-emnlp.103/",
                "paper_sections": ["3.2.2", "3.3", "4.1"],
                "code": "https://github.com/lezhang7/Retrieval_MuGI",
                "official_code_revision": MUGI_OFFICIAL_CODE_REVISION,
                "reproduction_status": "native-dense-pipeline-with-dense-jina-adaptation",
                "paired_system": "MuGI",
                "source_generation_artifact": mugi_dense_source,
                "backend": "shared-dense-jina-faiss-only",
                "integration": "contextual-feature-pool-with-dense-reciprocal-negative-calibration",
                "formula": MUGI_DENSE_INTEGRATION,
                "contextual_input": "concat(original-query,individual-accepted-pseudo-reference)",
                "generated_reference_pooling": "arithmetic-mean-no-post-normalization",
                "baseline_feedback_ranking": "original-query-dense-jina-full-faiss",
                "initial_mugi_ranking": "context-pooled-query-full-faiss",
                "positive_feedback": "all-generated-references-plus-dense-k-reciprocal-documents",
                "negative_feedback": "last-n-original-query-dense-jina-documents",
                "calibration_alpha": config.mugi_dense_calibration_alpha,
                "reciprocal_k": config.mugi_dense_reciprocal_k,
                "candidate_pool": "full-existing-faiss-index",
                "final_search_scope": "full-existing-faiss-index",
                "candidate_k": config.candidate_k,
                "dense_model": config.dense_model,
                "dense_revision": config.dense_revision,
                "faiss_metric": "inner-product",
                "bm25_used": False,
                "sparse_backend_calls": 0,
                "new_llm_calls": 0,
                "prompt_sha256": mugi_prompt_sha256(),
                "num_pseudo_references": config.mugi_num_pseudo_references,
                "generation": {
                    "n_per_request": 1,
                    "seed_strategy": "seed + reference_index",
                    "max_tokens": config.mugi_max_tokens,
                    "temperature": config.mugi_temperature,
                    "top_p": config.mugi_top_p,
                    "top_k": config.mugi_top_k,
                    "min_p": config.mugi_min_p,
                    "presence_penalty": config.mugi_presence_penalty,
                    "repetition_penalty": config.mugi_repetition_penalty,
                    "seed": config.mugi_seed + config.base_seed,
                    "enable_thinking": config.mugi_enable_thinking,
                },
                "adaptations": [
                    "original dense bi-encoder replaced by configured Dense-Jina at its immutable revision",
                    "accepted MuGI BM25 pseudo-references reused with zero new LLM calls; the BM25 backend itself is not used",
                    "each original-query/pseudo-reference pair is encoded separately and context-pooled; the BM25 expanded query is never embedded or used for retrieval",
                    "original-query Dense-Jina full-FAISS ranking replaces the sparse feedback ranking for dense-only reciprocal and negative calibration",
                    "reference top-100 retrieval depths are capped by the common candidate_k=60 contract",
                    "calibrated embedding performs a final full-existing-FAISS search and can retrieve new canonical chunk IDs",
                    "existing FAISS document vectors are reconstructed for negative feedback",
                    "common canonical-ID validation, Jina reranker and scorer retained",
                ],
            },
            "mugi_hybrid_rrf": {
                "system_type": "fusion-ablation-of-existing-mugi-configurations",
                "reproduction_status": "artifact-backed-ablation-not-a-new-published-method",
                "source_artifacts": mugi_hybrid_source,
                "backend": "saved-paired-rankings-rrf-no-retriever-execution",
                "input_rankings": {
                    "bm25": "saved-mugi-candidate-chunk-ids-at-60",
                    "dense": "saved-native-mugi-dense-jina-candidate-chunk-ids-at-60",
                    "accepted_generations_match": True,
                    "query_groups_match": True,
                },
                "fusion": "existing-reciprocal-rank-fusion",
                "formula": "sum_over_branches(1/(rrf_k+one_based_rank))",
                "rrf_k": config.rrf_k,
                "limit": 60,
                "tie_breaking": "canonical-chunk-id",
                "pre_fusion_union_scored_as_a_system": False,
                "union_recall_used_for_comparison": False,
                "new_llm_calls": 0,
                "bm25_search_calls": 0,
                "dense_search_calls": 0,
                "internal_reranker": False,
                "common_jina_reranker": True,
                "common_scorer": True,
            },
            "hyde": {
                "paper": "https://aclanthology.org/2023.acl-long.99/",
                "code": "https://github.com/texttron/hyde",
                "prompt_sha256": hyde_prompt_sha256(),
                "prompt_adaptation": "russian-npa-zero-shot",
                "num_hypothetical_documents": config.hyde_num_hypothetical_documents,
                "embedding_aggregation": "mean-of-query-and-hypothetical-document-embeddings",
                "include_query_embedding": True,
                "post_aggregation_normalization": False,
                "encoder_prompt": "query",
                "generation": {
                    "request_count": config.hyde_num_hypothetical_documents,
                    "n_per_request": 1,
                    "seed_strategy": "seed + document_index",
                    "max_tokens": config.hyde_max_tokens,
                    "temperature": config.hyde_temperature,
                    "top_p": config.hyde_top_p,
                    "top_k": config.hyde_top_k,
                    "min_p": config.hyde_min_p,
                    "presence_penalty": config.hyde_presence_penalty,
                    "repetition_penalty": config.hyde_repetition_penalty,
                    "seed": config.hyde_seed + config.base_seed,
                    "enable_thinking": config.hyde_enable_thinking,
                },
            },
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
