from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from retrieval_eval.full_protocol import DETERMINISTIC_SYSTEMS
from retrieval_eval.io import read_jsonl, write_json
from retrieval_eval.runner import PRIMARY_FULL_SYSTEM_NAMES


def _aggregate(values: list[float]) -> dict:
    return {
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
    }


def write_efficiency_and_failures(
    base: Path, deterministic_name: str, seed_names: list[str], output_dir: Path
) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Analysis directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    deterministic_dir = base / deterministic_name
    seed_dirs = [base / name for name in seed_names]
    deterministic_metrics = json.loads(
        (deterministic_dir / "metrics.json").read_text(encoding="utf-8")
    )
    seed_metrics = [
        json.loads((path / "metrics.json").read_text(encoding="utf-8")) for path in seed_dirs
    ]
    seed_calls = [read_jsonl(path / "llm_calls.jsonl") for path in seed_dirs]
    efficiency = {
        "schema_version": 1,
        "quality_cost_composite_score": None,
        "runs": {},
        "systems": {},
    }
    for path, metrics, calls in [
        (deterministic_dir, deterministic_metrics, [])
    ] + list(zip(seed_dirs, seed_metrics, seed_calls)):
        performance = metrics["performance"]
        efficiency["runs"][path.name] = {
            "base_seed": metrics["evaluation"]["base_seed"],
            "query_groups": metrics["evaluation"]["query_groups"],
            "systems": list(metrics["systems"]),
            "run_wall_clock_seconds": performance["run_wall_clock_seconds"],
            "evaluation_wall_clock_seconds": performance["evaluation_wall_clock_seconds"],
            "groups_per_hour": performance["groups_per_hour"],
            "system_group_evaluations_per_hour": performance["system_group_evaluations_per_hour"],
            "llm_calls": len(calls),
            "scheduler": performance["llm_scheduler"],
            "composite_wall_clock_note": performance.get("composite_wall_clock"),
        }
    for system in PRIMARY_FULL_SYSTEM_NAMES:
        if system in DETERMINISTIC_SYSTEMS:
            summary = deterministic_metrics["systems"][system]
            latency = summary["latency_ms"]
            efficiency["systems"][system] = {
                "mode": "single_deterministic_run",
                "llm_calls": 0,
                "latency_seconds": {
                    key: {"mean": latency[key]["mean"] / 1000}
                    for key in ("retrieval", "retrieval_own", "retrieval_source", "rerank", "total")
                },
                "total_p95_seconds": latency["total"]["p95"] / 1000,
                "per_seed": None,
            }
            continue
        per_seed = {}
        for seed, metrics, calls in zip((0, 1, 2), seed_metrics, seed_calls):
            summary = metrics["systems"][system]
            latency = summary["latency_ms"]
            system_calls = [row for row in calls if row["system"] == system]
            per_seed[str(seed)] = {
                "retrieval_seconds": latency["retrieval"]["mean"] / 1000,
                "retrieval_own_seconds": latency["retrieval_own"]["mean"] / 1000,
                "retrieval_source_seconds": latency["retrieval_source"]["mean"] / 1000,
                "rerank_seconds": latency["rerank"]["mean"] / 1000,
                "total_seconds": latency["total"]["mean"] / 1000,
                "total_p95_seconds": latency["total"]["p95"] / 1000,
                "llm_calls": len(system_calls),
                "llm_calls_per_query": len(system_calls) / summary["query_groups"],
                "retry_counts": {
                    str(retry): count
                    for retry, count in sorted(
                        Counter(
                            row["call_identity"].get("retry", 0) for row in system_calls
                        ).items()
                    )
                },
            }
        efficiency["systems"][system] = {
            "mode": "unweighted mean of per-seed macro latency/calls",
            "per_seed": per_seed,
            "aggregate": {
                key: _aggregate([row[key] for row in per_seed.values()])
                for key in (
                    "retrieval_seconds",
                    "retrieval_own_seconds",
                    "retrieval_source_seconds",
                    "rerank_seconds",
                    "total_seconds",
                    "total_p95_seconds",
                    "llm_calls",
                    "llm_calls_per_query",
                )
            },
        }
    write_json(output_dir / "efficiency.json", efficiency)

    failures = {
        "schema_version": 1,
        "runs": {},
        "domain_drift_examples": [
            {
                "system": "Query2doc",
                "query": "Какой документ определяет модель взаимодействия ВПО и РПО и перечень инструментов, применяемые в их деятельности?",
                "observed_issue": "generation interpreted ВПО/РПО as education rather than the benchmark domain"
            },
            {
                "system": "MuGI",
                "query": "что такое свпо?",
                "observed_issue": "generation drifted to СУПО and generic project-management terminology"
            },
            {
                "system": "Query2doc",
                "query": "Что должно быть в паспорте СЭ ГП",
                "observed_issue": "generation interpreted the abbreviation as an energy-supply system"
            }
        ],
        "notes": [
            "Pseudo-documents are retrieval inputs, not ground truth; fluent hallucinations may still affect expansion quality.",
            "Raw length attempts may be recovered by the disclosed ADORE retry policy and do not equal final technical failures.",
            "The old strict ADORE seed0 sensitivity outcome is stored separately in adore_retry_analysis.json."
        ],
    }
    for path, metrics, calls in zip(seed_dirs, seed_metrics, seed_calls):
        by_system = {}
        for system in metrics["systems"]:
            rows = [row for row in calls if row["system"] == system]
            choices = [choice for row in rows for choice in row["raw_response"]["choices"]]
            by_system[system] = {
                "technical_failures": metrics["systems"][system]["technical_failures"],
                "empty_generations": sum(
                    not (choice.get("message", {}).get("content") or "").strip()
                    for choice in choices
                ),
                "finish_reasons": dict(
                    Counter(choice.get("finish_reason") for choice in choices)
                ),
                "retry_counts": {
                    str(retry): count
                    for retry, count in sorted(
                        Counter(row["call_identity"].get("retry", 0) for row in rows).items()
                    )
                },
            }
        failures["runs"][path.name] = by_system
    write_json(output_dir / "failure_analysis.json", failures)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--deterministic-name", required=True)
    parser.add_argument("--seed-name", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_efficiency_and_failures(
        Path(args.base), args.deterministic_name, args.seed_name, Path(args.output)
    )
    print(json.dumps({"analysis_dir": args.output}))


if __name__ == "__main__":
    main()
