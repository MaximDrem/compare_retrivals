from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from retrieval_eval.config import EvalConfig, load_config
from retrieval_eval.io import file_sha256, read_jsonl, write_json
from retrieval_eval.provenance import canonical_sha256, capture_llama_runtime
from retrieval_eval.runner import PRIMARY_FULL_SYSTEM_NAMES
from retrieval_eval.seed_aggregate import write_seed_aggregate


DETERMINISTIC_SYSTEMS = ("BM25", "BM25+RM3", "Dense-Jina", "B1W")
STOCHASTIC_SYSTEMS = (
    "Query2doc",
    "Query2doc-Dense-Jina",
    "MuGI",
    "MuGI-Dense-Jina",
    "MuGI-Hybrid-RRF",
    "HyDE",
    "CSQE",
    "CSQE-Dense-Jina",
    "ADORE",
)
FROZEN_SEEDS = (0, 1, 2)
FROZEN_SERVER = {
    "slots": 3,
    "context": "147456",
    "mtp": "2",
    "build_info": "b12977-1579b0254",
}


def _flag(args: list[str], name: str) -> str:
    try:
        return args[args.index(name) + 1]
    except (ValueError, IndexError) as error:
        raise RuntimeError(f"Frozen runtime flag is missing: {name}") from error


def validate_frozen_runtime(config: EvalConfig, runtime: dict) -> None:
    if "capture_error" in runtime:
        raise RuntimeError(f"Cannot capture frozen llama.cpp runtime: {runtime['capture_error']}")
    if config.llm_max_in_flight != 3 or config.parallel_query_workers != 3:
        raise RuntimeError("Frozen client protocol requires three in-flight/query workers")
    if config.adore_num_threads != 3:
        raise RuntimeError("Frozen ADORE protocol requires num_threads=3")
    if config.adore_max_retries != 2:
        raise RuntimeError("Frozen ADORE protocol requires two length retries")
    props = runtime.get("props", {})
    process = runtime.get("server_process") or {}
    args = process.get("argv", [])
    if props.get("total_slots") != FROZEN_SERVER["slots"]:
        raise RuntimeError("Frozen server requires -np 3")
    for name, expected in {
        "-np": "3",
        "-c": FROZEN_SERVER["context"],
        "-b": "4096",
        "-ub": "512",
        "-fa": "on",
        "--reasoning-format": "deepseek",
        "-ctk": "q8_0",
        "-ctv": "q8_0",
        "--spec-type": "draft-mtp",
        "--spec-draft-n-max": FROZEN_SERVER["mtp"],
        "-ctkd": "q8_0",
        "-ctvd": "q8_0",
    }.items():
        if _flag(args, name) != expected:
            raise RuntimeError(f"Frozen server flag {name} must equal {expected}")
    if props.get("build_info") != FROZEN_SERVER["build_info"]:
        raise RuntimeError("Frozen llama.cpp build differs from the accepted pilot")
    if props.get("default_generation_settings", {}).get("n_ctx") != 49152:
        raise RuntimeError("Frozen server requires 49152 tokens per slot")
    if not props.get("build_info"):
        raise RuntimeError("Frozen server build info is unavailable")
    model_path = props.get("model_path")
    if model_path and (
        not config.llm_artifact_path
        or Path(model_path).resolve() != Path(config.llm_artifact_path).resolve()
    ):
        raise RuntimeError("Served model differs from configured full-run model")


def build_run_plan(config: EvalConfig, prefix: str) -> list[dict]:
    if not prefix or Path(prefix).name != prefix:
        raise ValueError("Run prefix must be a non-empty single path component")
    plan = [
        {
            "run_id": f"{prefix}_deterministic",
            "run_dir": config.output_dir / f"{prefix}_deterministic",
            "systems": DETERMINISTIC_SYSTEMS,
            "base_seed": 0,
        }
    ]
    plan.extend(
        {
            "run_id": f"{prefix}_stochastic_seed{seed}",
            "run_dir": config.output_dir / f"{prefix}_stochastic_seed{seed}",
            "systems": STOCHASTIC_SYSTEMS,
            "base_seed": seed,
        }
        for seed in FROZEN_SEEDS
    )
    return plan


def validate_completed_run(
    run_dir: Path, config: EvalConfig, expected_systems: tuple[str, ...], base_seed: int
) -> None:
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    systems = list(metrics.get("systems", {}))
    if systems != list(expected_systems) or manifest.get("systems") != systems:
        raise RuntimeError(f"Unexpected systems in {run_dir}")
    evaluation = metrics["evaluation"]
    if evaluation.get("limit") is not None or evaluation.get("base_seed") != base_seed:
        raise RuntimeError(f"Run is not an unlimited full run at seed {base_seed}: {run_dir}")
    group_count = evaluation.get("query_groups")
    if not isinstance(group_count, int) or group_count < 1:
        raise RuntimeError(f"Invalid full-run group count: {run_dir}")
    expected_rows = len(systems) * group_count
    predictions = read_jsonl(run_dir / "predictions.jsonl")
    traces = read_jsonl(run_dir / "traces.jsonl")
    per_query = read_jsonl(run_dir / "per_query_metrics.jsonl")
    if not len(predictions) == len(traces) == len(per_query) == expected_rows:
        raise RuntimeError(f"Missing or duplicate full-run rows: {run_dir}")
    prediction_map = {
        (row["system"], row["group_id"]): row for row in predictions
    }
    prediction_keys = set(prediction_map)
    trace_map = {(row["system"], row["group_id"]): row for row in traces}
    per_query_keys = {(row["system"], row["group_id"]) for row in per_query}
    if len(prediction_keys) != expected_rows or prediction_keys != set(trace_map):
        raise RuntimeError(f"Prediction/trace identities are incomplete: {run_dir}")
    if per_query_keys != prediction_keys:
        raise RuntimeError(f"Per-query identities are incomplete: {run_dir}")
    for name, summary in metrics["systems"].items():
        if summary["query_groups"] != group_count or summary["technical_failures"] != 0:
            raise RuntimeError(f"Technical failures or missing groups for {name}: {run_dir}")
        if not 0 < summary["output_sizes"]["final"]["mean"] <= 60:
            raise RuntimeError(f"Invalid final output size for {name}: {run_dir}")
    for key, trace in trace_map.items():
        if trace["technical_failure"] is not None:
            raise RuntimeError(f"Technical failure at {key}: {run_dir}")
        original = trace.get("retriever_trace", {}).get("original_query")
        if original is not None and original != prediction_map[key]["query"]:
            raise RuntimeError(f"Trace/query identity mismatch at {key}: {run_dir}")
    scheduler = metrics["performance"]["llm_scheduler"]
    calls = read_jsonl(run_dir / "llm_calls.jsonl")
    if set(expected_systems).isdisjoint({"Query2doc", "MuGI", "HyDE", "CSQE", "ADORE"}):
        if calls or scheduler is not None:
            raise RuntimeError(f"Deterministic run unexpectedly contains LLM calls: {run_dir}")
    else:
        if scheduler is None or scheduler["max_in_flight"] != 3:
            raise RuntimeError(f"Frozen scheduler is missing: {run_dir}")
        if not 0 < scheduler["max_observed_in_flight"] <= 3:
            raise RuntimeError(f"Invalid observed scheduler concurrency: {run_dir}")
        if len({scheduler["started_calls"], scheduler["completed_calls"], len(calls)}) != 1:
            raise RuntimeError(f"LLM call counts differ or calls were lost: {run_dir}")
        if scheduler["active_calls"] != 0 or scheduler["duplicate_rejections"] != 0:
            raise RuntimeError(f"Active or duplicate calls remain: {run_dir}")
        identities = set()
        for call in calls:
            identity = canonical_sha256(
                {"system": call["system"], "call_identity": call["call_identity"]}
            )
            if identity in identities:
                raise RuntimeError(f"Duplicate call identity in {run_dir}")
            identities.add(identity)
            if call["base_seed"] != base_seed or call["http_status"] != 200:
                raise RuntimeError(f"Invalid seed/status in LLM provenance: {run_dir}")
            if call["request_sha256"] != canonical_sha256(call["effective_request"]):
                raise RuntimeError(f"Request hash mismatch in {run_dir}")
            if call["raw_response"] is None or call["response_sha256"] != canonical_sha256(
                call["raw_response"]
            ):
                raise RuntimeError(f"Raw response is missing or mismatched: {run_dir}")
    for source_name, dependent_name in (
        ("Query2doc", "Query2doc-Dense-Jina"),
        ("CSQE", "CSQE-Dense-Jina"),
        ("MuGI", "MuGI-Dense-Jina"),
    ):
        if dependent_name not in expected_systems:
            continue
        for group_id in {group_id for _, group_id in prediction_keys}:
            source_latency = trace_map[source_name, group_id]["latency_ms"]["retrieval"]
            dependent = trace_map[dependent_name, group_id]["latency_ms"]
            if dependent["retrieval_source"] != source_latency:
                raise RuntimeError(f"Dependent source latency mismatch: {run_dir}")
            if dependent["retrieval"] != (
                dependent["retrieval_own"] + dependent["retrieval_source"]
            ):
                raise RuntimeError(f"Dependent cumulative latency mismatch: {run_dir}")
    if "MuGI-Hybrid-RRF" in expected_systems:
        for group_id in {group_id for _, group_id in prediction_keys}:
            dense = trace_map["MuGI-Dense-Jina", group_id]["latency_ms"]["retrieval"]
            hybrid = trace_map["MuGI-Hybrid-RRF", group_id]["latency_ms"]
            if hybrid["retrieval_source"] != dense:
                raise RuntimeError(f"Hybrid cumulative latency mismatch: {run_dir}")
    runtime = manifest.get("runtime", {}).get("llama_cpp")
    if not isinstance(runtime, dict):
        raise RuntimeError(f"Runtime metadata is missing: {run_dir}")
    validate_frozen_runtime(config, runtime)
    for key, dependent_system in (
        ("query2doc_dense_jina", "Query2doc-Dense-Jina"),
        ("csqe_dense_jina", "CSQE-Dense-Jina"),
        ("mugi_dense_jina", "MuGI-Dense-Jina"),
    ):
        if dependent_system not in expected_systems:
            continue
        source = manifest["retrieval"][key]["source_generation_artifact"]
        if (
            source.get("mode") != "in-run"
            or source.get("base_seed") != base_seed
            or source.get("query_count") != group_count
        ):
            raise RuntimeError(f"Invalid dependent lineage for {key}: {run_dir}")
    if "MuGI-Hybrid-RRF" in expected_systems:
        source = manifest["retrieval"]["mugi_hybrid_rrf"]["source_artifacts"]
        if (
            source.get("mode") != "in-run"
            or source.get("query_count") != group_count
            or source.get("bm25_source", {}).get("base_seed") != base_seed
            or source.get("dense_source", {}).get("base_seed") != base_seed
        ):
            raise RuntimeError(f"Invalid hybrid lineage: {run_dir}")


def write_full_report(
    report_dir: Path,
    deterministic_dir: Path,
    aggregate_dir: Path,
    seed_dirs: list[Path],
    runtime: dict,
) -> None:
    deterministic_metrics = json.loads(
        (deterministic_dir / "metrics.json").read_text(encoding="utf-8")
    )
    stochastic = json.loads((aggregate_dir / "seed_metrics.json").read_text(encoding="utf-8"))
    group_count = deterministic_metrics["evaluation"]["query_groups"]
    if stochastic["query_groups_per_seed"] != group_count:
        raise RuntimeError("Deterministic and stochastic full query counts differ")
    systems = {}
    for name in PRIMARY_FULL_SYSTEM_NAMES:
        if name in DETERMINISTIC_SYSTEMS:
            summary = deterministic_metrics["systems"][name]
            systems[name] = {
                "mode": "single_deterministic_run",
                "source_run": str(deterministic_dir),
                "metrics": {
                    metric: summary[metric]
                    for metric in (
                        "Final_Recall@60",
                        "Recall@10",
                        "nDCG@10",
                        "Hit@10",
                    )
                },
                "technical_failures": summary["technical_failures"],
                "latency_ms": summary["latency_ms"],
            }
        else:
            systems[name] = {
                "mode": "stochastic_macro_across_seeds_0_1_2",
                **stochastic["systems"][name],
            }
    full_metrics = {
        "schema_version": 1,
        "primary_metric": "Final_Recall@60",
        "evaluation": {
            "aggregation": "unique-query macro",
            "question_status": "answerable",
            "query_groups": group_count,
            "grouping_protocol": deterministic_metrics["evaluation"].get(
                "grouping_protocol", "current-whitespace-normalization"
            ),
            "derived_scoring": deterministic_metrics.get("derived_scoring"),
            "deterministic_systems": list(DETERMINISTIC_SYSTEMS),
            "stochastic_base_seeds": list(FROZEN_SEEDS),
            "seeds_are_not_query_samples": True,
        },
        "systems": systems,
    }
    report_dir.mkdir(parents=True)
    write_json(report_dir / "full_metrics.json", full_metrics)
    write_json(
        report_dir / "protocol_manifest.json",
        {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "decision": "three-in-flight-np3-mtp2-adore-length-retry2",
            "grouping_protocol": deterministic_metrics["evaluation"].get(
                "grouping_protocol", "current-whitespace-normalization"
            ),
            "runtime": runtime,
            "deterministic_run": str(deterministic_dir),
            "stochastic_runs": [str(path) for path in seed_dirs],
            "aggregate_dir": str(aggregate_dir),
            "artifact_sha256": {
                "deterministic_manifest": file_sha256(deterministic_dir / "manifest.json"),
                "seed_manifests": {
                    str(path): file_sha256(path / "manifest.json") for path in seed_dirs
                },
                "seed_metrics": file_sha256(aggregate_dir / "seed_metrics.json"),
                "full_metrics": file_sha256(report_dir / "full_metrics.json"),
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/retrieval_eval.yaml")
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    config, _ = load_config(args.config)
    runtime = capture_llama_runtime(config.query2doc_endpoint)
    validate_frozen_runtime(config, runtime)
    plan = build_run_plan(config, args.run_prefix)
    aggregate_dir = config.output_dir / f"{args.run_prefix}_stochastic_aggregate"
    report_dir = config.output_dir / f"{args.run_prefix}_report"
    destinations = [item["run_dir"] for item in plan] + [aggregate_dir, report_dir]
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(f"Full protocol destinations already exist: {existing}")
    for stage_index, item in enumerate(plan, 1):
        print(
            json.dumps(
                {
                    "status": "stage_start",
                    "stage": stage_index,
                    "total_stages": len(plan),
                    "run_id": item["run_id"],
                    "base_seed": item["base_seed"],
                    "systems": len(item["systems"]),
                }
            ),
            flush=True,
        )
        command = [
            sys.executable,
            "-m",
            "retrieval_eval.run",
            "--config",
            args.config,
            "--systems",
            ",".join(item["systems"]),
            "--base-seed",
            str(item["base_seed"]),
            "--run-id",
            item["run_id"],
        ]
        if args.no_progress:
            command.append("--no-progress")
        subprocess.run(command, check=True)
        validate_completed_run(
            item["run_dir"], config, item["systems"], item["base_seed"]
        )
        print(
            json.dumps(
                {
                    "status": "stage_complete",
                    "stage": stage_index,
                    "total_stages": len(plan),
                    "run_id": item["run_id"],
                }
            ),
            flush=True,
        )
    seed_dirs = [item["run_dir"] for item in plan[1:]]
    print(json.dumps({"status": "aggregating_seed_runs"}), flush=True)
    write_seed_aggregate(seed_dirs, aggregate_dir)
    print(json.dumps({"status": "writing_full_report"}), flush=True)
    write_full_report(
        report_dir, plan[0]["run_dir"], aggregate_dir, seed_dirs, runtime
    )
    print(json.dumps({"status": "complete", "report_dir": str(report_dir)}), flush=True)


if __name__ == "__main__":
    main()
