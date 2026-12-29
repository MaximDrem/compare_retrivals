from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from retrieval_eval.config import EvalConfig, load_config
from retrieval_eval.dataset import load_benchmark, normalize_query
from retrieval_eval.full_protocol import DETERMINISTIC_SYSTEMS, STOCHASTIC_SYSTEMS
from retrieval_eval.io import file_sha256, read_jsonl, write_json
from retrieval_eval.metrics import score_ranking
from retrieval_eval.runner import (
    METRIC_NAMES,
    PRIMARY_FULL_SYSTEM_NAMES,
    _distribution,
    _system_summary,
)
from retrieval_eval.seed_aggregate import _distribution as seed_distribution
from retrieval_eval.types import QueryGroup


DEDUPLICATED_GROUP_COUNT = 544
SOURCE_GROUP_COUNT = 548
LATENCY_FIELDS = ("retrieval", "retrieval_own", "retrieval_source", "rerank", "total")
CALL_FIELDS = (
    "llm_calls",
    "bm25_search_calls",
    "dense_search_calls",
    "internal_reranker_calls",
)


def deduplicate_query(text: str) -> str:
    return re.sub(r"[^a-zа-яё0-9]+", " ", text.casefold()).strip()


def build_deduplicated_groups(config: EvalConfig) -> list[dict]:
    current = load_benchmark(config)
    current_by_id = {group.group_id: group for group in current.groups}
    questions = read_jsonl(config.questions_path)
    coverage = {row["question_id"]: row for row in read_jsonl(config.coverage_path)}
    grouped = {}
    for question in questions:
        question_id = question["question_id"]
        if coverage[question_id].get("question_status") != "answerable":
            continue
        grouped.setdefault(deduplicate_query(question["query"]), []).append(question)
    raw_qrels = {}
    for row in read_jsonl(config.qrels_path):
        if row["relevance"] > 0:
            raw_qrels.setdefault(row["question_id"], {})[row["chunk_id"]] = max(
                raw_qrels.get(row["question_id"], {}).get(row["chunk_id"], 0),
                row["relevance"],
            )
    groups = []
    for key in sorted(grouped):
        rows = grouped[key]
        relevance = {}
        for row in rows:
            for chunk_id, value in raw_qrels.get(row["question_id"], {}).items():
                relevance[chunk_id] = max(relevance.get(chunk_id, 0), value)
        if not relevance:
            continue
        representative = rows[0]
        representative_current_id = "query_" + hashlib.sha256(
            normalize_query(representative["query"]).encode("utf-8")
        ).hexdigest()[:16]
        current_ids = []
        for row in rows:
            current_id = "query_" + hashlib.sha256(
                normalize_query(row["query"]).encode("utf-8")
            ).hexdigest()[:16]
            if current_id not in current_ids:
                current_ids.append(current_id)
        if representative_current_id not in current_by_id:
            raise ValueError(f"Missing representative predictions for {key}")
        qrel_sets = [set(current.relevance[current_id]) for current_id in current_ids]
        groups.append(
            {
                "group": QueryGroup(
                    key,
                    representative["query"],
                    tuple(row["question_id"] for row in rows),
                ),
                "representative_current_group_id": representative_current_id,
                "current_group_ids": current_ids,
                "qrels_equal_across_current_groups": all(
                    qrel_sets[0] == other for other in qrel_sets[1:]
                ),
                "current_qrel_counts": {
                    current_id: len(current.relevance[current_id])
                    for current_id in current_ids
                },
                "union_relevance": relevance,
            }
        )
    if len(groups) != DEDUPLICATED_GROUP_COUNT:
        raise ValueError(f"Expected {DEDUPLICATED_GROUP_COUNT} answerable groups, got {len(groups)}")
    split = [item for item in groups if len(item["current_group_ids"]) > 1]
    if len(split) != 4 or any(len(item["current_group_ids"]) != 2 for item in split):
        raise ValueError("Expected exactly four two-way current-group splits")
    return groups


def _index_rows(rows: list[dict], run_dir: Path) -> dict:
    result = {}
    for row in rows:
        key = (row.get("system"), row.get("group_id"))
        if key in result:
            raise ValueError(f"Duplicate row {key} in {run_dir.name}")
        result[key] = row
    return result


def _validate_source_artifacts(run_dir: Path, manifest: dict) -> dict:
    hashes = {}
    for name in (
        "predictions.jsonl",
        "traces.jsonl",
        "per_query_metrics.jsonl",
        "llm_calls.jsonl",
        "metrics.json",
        "config.yaml",
    ):
        path = run_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing source artifact: {path}")
        digest = file_sha256(path)
        expected = manifest.get("artifact_sha256", {}).get(name)
        if expected is not None and digest != expected:
            raise ValueError(f"Source artifact hash mismatch: {run_dir.name}/{name}")
        hashes[name] = digest
    hashes["manifest.json"] = file_sha256(run_dir / "manifest.json")
    return hashes


def _load_llm_call_counts(
    run_dir: Path,
    predictions: dict,
    systems: list[str],
    base_seed: int,
    expected_total: int,
) -> tuple[Counter, dict, int]:
    query_to_group = {}
    for (system, group_id), prediction in predictions.items():
        if system not in systems:
            continue
        key = (system, prediction["query"])
        if key in query_to_group and query_to_group[key] != group_id:
            raise ValueError(f"Ambiguous LLM-call query mapping for {system}: {prediction['query']}")
        query_to_group[key] = group_id
    counts = Counter()
    retries = defaultdict(Counter)
    total = 0
    with (run_dir / "llm_calls.jsonl").open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            system = row.get("system")
            if system not in systems or row.get("base_seed") != base_seed:
                raise ValueError(f"Foreign LLM-call identity at {run_dir.name}:{line_number}")
            identity = row.get("call_identity", {})
            query = identity.get("query")
            key = (system, query)
            if key not in query_to_group:
                raise ValueError(f"Unmapped LLM-call query at {run_dir.name}:{line_number}")
            retry = identity.get("retry", 0)
            if isinstance(retry, bool) or not isinstance(retry, int) or retry < 0:
                raise ValueError(f"Invalid LLM retry at {run_dir.name}:{line_number}")
            group_key = (system, query_to_group[key])
            counts[group_key] += 1
            retries[group_key][str(retry)] += 1
            total += 1
    if total != expected_total:
        raise ValueError(
            f"LLM provenance count mismatch for {run_dir.name}: {total} != {expected_total}"
        )
    return counts, dict(retries), total


def _operational_counter(trace: dict, name: str, aliases: tuple[str, ...] = ()) -> int:
    value = trace.get(name, 0)
    if value == 0:
        for alias in aliases:
            value = trace.get(alias, 0)
            if value != 0:
                break
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid operational counter {name}")
    return value


def score_deduplicated_run(run_dir: Path, groups: list[dict]) -> dict:
    metrics_document = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if metrics_document.get("derived_scoring") is not None:
        raise ValueError(f"Source must be an original run, not a scoring derivative: {run_dir}")
    source_group_count = metrics_document["evaluation"]["query_groups"]
    current_ids = {
        current_id
        for item in groups
        for current_id in item["current_group_ids"]
    }
    if source_group_count != len(current_ids):
        raise ValueError(
            f"Source run must contain the complete current-group set: {run_dir.name}"
        )
    artifact_hashes = _validate_source_artifacts(run_dir, manifest)
    predictions = _index_rows(read_jsonl(run_dir / "predictions.jsonl"), run_dir)
    traces = _index_rows(read_jsonl(run_dir / "traces.jsonl"), run_dir)
    saved_per_query = _index_rows(read_jsonl(run_dir / "per_query_metrics.jsonl"), run_dir)
    systems = list(metrics_document["systems"])
    scheduler = metrics_document.get("performance", {}).get("llm_scheduler") or {}
    expected_llm_calls = scheduler.get("started_calls", 0)
    llm_call_counts, llm_retry_counts, total_llm_calls = _load_llm_call_counts(
        run_dir,
        predictions,
        systems,
        metrics_document["evaluation"]["base_seed"],
        expected_llm_calls,
    )
    for system in systems:
        expected = {(system, group_id) for group_id in current_ids}
        for rows in (predictions, traces, saved_per_query):
            if {key for key in rows if key[0] == system} != expected:
                raise ValueError(f"Incomplete source rows for {system} in {run_dir.name}")
    output_rows = []
    system_summaries = {}
    for system in systems:
        summary_rows = []
        call_values = {field: [] for field in CALL_FIELDS}
        retry_totals = Counter()
        for item in groups:
            group = item["group"]
            representative_id = item["representative_current_group_id"]
            prediction = predictions.get((system, representative_id))
            trace = traces.get((system, representative_id))
            saved = saved_per_query.get((system, representative_id))
            if prediction is None or trace is None or saved is None:
                raise ValueError(f"Missing saved representative for {system}: {representative_id}")
            failure = trace.get("technical_failure")
            final_ids = [chunk["chunk_id"] for chunk in prediction["final_chunks"]]
            scores = (
                {name: 0.0 for name in METRIC_NAMES}
                if failure is not None
                else score_ranking(final_ids, item["union_relevance"])
            )
            if item["qrels_equal_across_current_groups"]:
                for name in METRIC_NAMES:
                    if not math.isclose(
                        scores[name], saved["metrics"][name], rel_tol=0.0, abs_tol=1e-12
                    ):
                        raise ValueError(
                            f"Representative metric mismatch for {system}/{group.group_id}/{name}"
                        )
            latency = trace.get("latency_ms")
            if not isinstance(latency, dict):
                raise ValueError(f"Missing latency for {system}/{representative_id}")
            for field in LATENCY_FIELDS:
                value = latency.get(field)
                if value is None:
                    continue
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(f"Invalid latency for {system}/{representative_id}/{field}")
            retriever_trace = trace.get("retriever_trace") or {}
            llm_calls = llm_call_counts.get((system, representative_id), 0)
            recorded_llm_calls = retriever_trace.get("llm_calls")
            if recorded_llm_calls is not None and recorded_llm_calls != llm_calls:
                raise ValueError(f"Trace/provenance LLM count mismatch for {system}/{representative_id}")
            calls = {
                "llm_calls": llm_calls,
                "bm25_search_calls": _operational_counter(
                    retriever_trace, "bm25_search_calls", ("bm25_calls",)
                ),
                "dense_search_calls": _operational_counter(retriever_trace, "dense_search_calls"),
                "internal_reranker_calls": _operational_counter(
                    retriever_trace, "internal_reranker_calls"
                ),
            }
            retry_counts = dict(sorted(llm_retry_counts.get((system, representative_id), {}).items()))
            retry_totals.update(retry_counts)
            for field in CALL_FIELDS:
                call_values[field].append(calls[field])
            output_rows.append(
                {
                    "base_seed": metrics_document["evaluation"]["base_seed"],
                    "source_run_id": run_dir.name,
                    "system": system,
                    "group_id": group.group_id,
                    "question_ids": list(group.question_ids),
                    "query": group.query,
                    "source_current_group_id": representative_id,
                    "metrics": scores,
                    "latency_ms": dict(latency),
                    "calls": calls,
                    "llm_retry_counts": retry_counts,
                    "technical_failure": failure,
                }
            )
            summary_rows.append({**prediction, **trace, "metrics": scores})
        summary = _system_summary(summary_rows)
        system_summaries[system] = {
            "metrics": {name: summary[name] for name in METRIC_NAMES},
            "technical_failures": summary["technical_failures"],
            "technical_failure_rate": summary["technical_failure_rate"],
            "latency_ms": summary["latency_ms"],
            "calls": {
                field: {
                    **_distribution(call_values[field]),
                    "sum": math.fsum(call_values[field]),
                }
                for field in CALL_FIELDS
            },
            "llm_retry_counts": dict(sorted(retry_totals.items())),
            "output_sizes": summary["output_sizes"],
            "query_groups": summary["query_groups"],
        }
    output_rows.sort(key=lambda row: (row["system"], row["group_id"]))
    return {
        "run_id": run_dir.name,
        "base_seed": metrics_document["evaluation"]["base_seed"],
        "systems": systems,
        "source_query_groups": source_group_count,
        "query_groups": len(groups),
        "artifact_sha256": artifact_hashes,
        "performance": metrics_document.get("performance"),
        "source_llm_calls": total_llm_calls,
        "per_query": output_rows,
        "system_summaries": system_summaries,
    }


def load_current_group_ids(groups: list[dict]) -> set[str]:
    result = {
        current_id
        for item in groups
        for current_id in item["current_group_ids"]
    }
    if len(result) != SOURCE_GROUP_COUNT:
        raise ValueError(f"Expected {SOURCE_GROUP_COUNT} source groups, got {len(result)}")
    return result


def build_deduplicated_report(
    config: EvalConfig,
    deterministic_dir: Path,
    stochastic_dirs: list[Path],
) -> dict:
    if len(stochastic_dirs) != 3:
        raise ValueError("Exactly three stochastic source runs are required")
    groups = build_deduplicated_groups(config)
    load_current_group_ids(groups)
    deterministic = score_deduplicated_run(deterministic_dir, groups)
    stochastic = [score_deduplicated_run(path, groups) for path in stochastic_dirs]
    if set(deterministic["systems"]) != set(DETERMINISTIC_SYSTEMS):
        raise ValueError("Unexpected deterministic source systems")
    if {run["base_seed"] for run in stochastic} != {0, 1, 2}:
        raise ValueError("Stochastic source seeds must be exactly 0/1/2")
    stochastic.sort(key=lambda run: run["base_seed"])
    for run in stochastic:
        if list(run["systems"]) != list(STOCHASTIC_SYSTEMS):
            raise ValueError(f"Unexpected stochastic systems in {run['run_id']}")
        if any(summary["technical_failures"] != 0 for summary in run["system_summaries"].values()):
            raise ValueError(f"Primary stochastic run has technical failures: {run['run_id']}")
    if any(summary["technical_failures"] != 0 for summary in deterministic["system_summaries"].values()):
        raise ValueError("Deterministic source run has technical failures")
    systems = {}
    for name in PRIMARY_FULL_SYSTEM_NAMES:
        if name in DETERMINISTIC_SYSTEMS:
            summary = deterministic["system_summaries"][name]
            systems[name] = {
                "mode": "single_deterministic_run",
                "source_run": deterministic_dir.as_posix(),
                **summary,
            }
            continue
        seed_rows = {}
        for run in stochastic:
            summary = run["system_summaries"][name]
            seed_rows[str(run["base_seed"])] = {
                "run_dir": next(path for path in stochastic_dirs if path.name == run["run_id"]).as_posix(),
                **summary,
            }
        retry_keys = sorted({
            retry
            for seed_row in seed_rows.values()
            for retry in seed_row["llm_retry_counts"]
        })
        systems[name] = {
            "mode": "stochastic_macro_across_seeds_0_1_2",
            "seeds": seed_rows,
            "aggregate": {
                "metrics": {
                    metric: seed_distribution(
                        [seed_rows[str(seed)]["metrics"][metric] for seed in (0, 1, 2)]
                    )
                    for metric in METRIC_NAMES
                },
                "latency_ms": {
                    field: {
                        statistic: seed_distribution(
                            [
                                seed_rows[str(seed)]["latency_ms"][field][statistic]
                                for seed in (0, 1, 2)
                            ]
                        )
                        for statistic in ("mean", "p50", "p95", "max")
                    }
                    for field in LATENCY_FIELDS
                },
                "technical_failures": seed_distribution(
                    [seed_rows[str(seed)]["technical_failures"] for seed in (0, 1, 2)]
                ),
                "technical_failure_rate": seed_distribution(
                    [seed_rows[str(seed)]["technical_failure_rate"] for seed in (0, 1, 2)]
                ),
                "calls": {
                    field: {
                        statistic: seed_distribution(
                            [
                                seed_rows[str(seed)]["calls"][field][statistic]
                                for seed in (0, 1, 2)
                            ]
                        )
                        for statistic in ("mean", "p50", "p95", "max", "sum")
                    }
                    for field in CALL_FIELDS
                },
                "llm_retry_counts": {
                    retry: seed_distribution(
                        [seed_rows[str(seed)]["llm_retry_counts"].get(retry, 0) for seed in (0, 1, 2)]
                    )
                    for retry in retry_keys
                },
                "output_sizes": {
                    field: {
                        statistic: seed_distribution(
                            [
                                seed_rows[str(seed)]["output_sizes"][field][statistic]
                                for seed in (0, 1, 2)
                            ]
                        )
                        for statistic in ("mean", "p50", "p95", "max")
                    }
                    for field in ("candidate", "accepted_candidate", "final")
                },
            },
        }
    per_query = [
        *deterministic["per_query"],
        *(row for run in stochastic for row in run["per_query"]),
    ]
    per_query.sort(key=lambda row: (row["base_seed"], row["system"], row["group_id"]))
    source_runs = {}
    stochastic_paths = {path.name: path for path in stochastic_dirs}
    for run, path in [
        (deterministic, deterministic_dir),
        *((run, stochastic_paths[run["run_id"]]) for run in stochastic),
    ]:
        source_runs[run["run_id"]] = {
            "path": path.as_posix(),
            "base_seed": run["base_seed"],
            "systems": run["systems"],
            "query_groups": run["source_query_groups"],
            "artifact_sha256": run["artifact_sha256"],
            "performance": run["performance"],
            "source_llm_calls": run["source_llm_calls"],
        }
    return {
        "schema_version": 2,
        "analysis_type": "direct offline deduplicated scoring, latency and operational-call aggregation of original 548-group runs",
        "new_llm_calls": 0,
        "new_retrieval_runs": 0,
        "new_reranker_calls": 0,
        "query_groups": DEDUPLICATED_GROUP_COUNT,
        "source_query_groups": SOURCE_GROUP_COUNT,
        "grouping_protocol": "punctuation-stripped-representative-union-qrels",
        "execution_scope": "Original wall-clock/performance remains 548 groups; 544-group latency is representative-subset per-query latency, not new-run wall clock.",
        "aggregation": {
            "quality": "unique-query macro within each run, then unweighted mean/sample SD/min/max across seeds",
            "latency": "mean/p50/nearest-rank-p95/max within each run, then unweighted mean/sample SD/min/max across seeds",
            "operational_calls": "raw llm_calls.jsonl grouped by system/query; recorded trace search/reranker counters; mean/p50/p95/max/sum and retry totals",
            "seeds_are_not_independent_query_samples": True,
        },
        "groups": [
            {
                "group_id": item["group"].group_id,
                "query": item["group"].query,
                "question_ids": list(item["group"].question_ids),
                "representative_current_group_id": item["representative_current_group_id"],
                "current_group_ids": item["current_group_ids"],
                "qrels_equal_across_current_groups": item["qrels_equal_across_current_groups"],
                "current_qrel_counts": item["current_qrel_counts"],
                "union_qrels_count": len(item["union_relevance"]),
            }
            for item in groups
        ],
        "source_runs": source_runs,
        "systems": systems,
        "per_query": per_query,
    }


def write_deduplicated_report(output: Path, report: dict) -> None:
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"Output parent must already exist: {output.parent}")
    if output.suffix != ".json":
        raise ValueError("Deduplicated report must be a single .json file")
    write_json(output, report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--deterministic-run", required=True)
    parser.add_argument("--stochastic-run", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config, _ = load_config(args.config)
    report = build_deduplicated_report(
        config,
        Path(args.deterministic_run),
        [Path(value) for value in args.stochastic_run],
    )
    write_deduplicated_report(Path(args.output), report)
    print(json.dumps({"status": "complete", "output": args.output, "query_groups": 544}))


if __name__ == "__main__":
    main()
