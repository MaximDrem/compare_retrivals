from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from retrieval_eval.config import load_config
from retrieval_eval.full_protocol import validate_completed_run
from retrieval_eval.io import file_sha256, read_jsonl, write_json, write_jsonl
from retrieval_eval.provenance import canonical_sha256


ARTIFACTS = ("predictions.jsonl", "traces.jsonl", "per_query_metrics.jsonl")


def compose_adore_retry_run(
    base_dir: Path, adore_dir: Path, output_dir: Path, config_path: str
) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Composite directory already exists: {output_dir}")
    base_metrics = json.loads((base_dir / "metrics.json").read_text(encoding="utf-8"))
    adore_metrics = json.loads((adore_dir / "metrics.json").read_text(encoding="utf-8"))
    if list(adore_metrics["systems"]) != ["ADORE"]:
        raise ValueError("Replacement run must contain only ADORE")
    systems = list(base_metrics["systems"])
    if "ADORE" not in systems:
        raise ValueError("Base run has no ADORE system")
    for metrics in (base_metrics, adore_metrics):
        evaluation = metrics["evaluation"]
        if evaluation["limit"] is not None or evaluation["base_seed"] != 0:
            raise ValueError("Composite inputs must be unlimited base_seed=0 runs")
    group_count = base_metrics["evaluation"]["query_groups"]
    if adore_metrics["evaluation"]["query_groups"] != group_count:
        raise ValueError("Composite query counts differ")
    for name in systems:
        summary = base_metrics["systems"][name]
        if name != "ADORE" and (
            summary["technical_failures"] != 0 or summary["query_groups"] != group_count
        ):
            raise ValueError(f"Non-ADORE base system is not complete: {name}")
    if (
        adore_metrics["systems"]["ADORE"]["technical_failures"] != 0
        or adore_metrics["systems"]["ADORE"]["query_groups"] != group_count
    ):
        raise ValueError("Replacement ADORE run has failures or missing groups")
    base_manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    adore_manifest = json.loads((adore_dir / "manifest.json").read_text(encoding="utf-8"))
    if base_manifest.get("input_sha256") != adore_manifest.get("input_sha256"):
        raise ValueError("Composite benchmark input hashes differ")
    if base_manifest.get("models", {}).get("llm_artifact") != adore_manifest.get(
        "models", {}
    ).get("llm_artifact"):
        raise ValueError("Composite model artifacts differ")
    if base_manifest.get("runtime", {}).get("llama_cpp", {}).get("props", {}).get(
        "build_info"
    ) != adore_manifest.get("runtime", {}).get("llama_cpp", {}).get("props", {}).get(
        "build_info"
    ):
        raise ValueError("Composite llama.cpp builds differ")

    base_predictions = read_jsonl(base_dir / "predictions.jsonl")
    group_order = [
        row["group_id"]
        for row in base_predictions
        if row["system"] == systems[0]
    ]
    if len(group_order) != group_count or len(set(group_order)) != group_count:
        raise ValueError("Base group order is incomplete")
    composite_metrics = {
        **base_metrics,
        "systems": {
            name: (
                adore_metrics["systems"]["ADORE"]
                if name == "ADORE"
                else base_metrics["systems"][name]
            )
            for name in systems
        },
    }
    output_dir.mkdir(parents=True)
    for filename in ARTIFACTS:
        base_rows = [row for row in read_jsonl(base_dir / filename) if row["system"] != "ADORE"]
        adore_rows = read_jsonl(adore_dir / filename)
        by_key = {}
        for row in [*base_rows, *adore_rows]:
            key = (row["system"], row["group_id"])
            if key in by_key:
                raise ValueError(f"Duplicate composite row: {key} in {filename}")
            by_key[key] = row
        expected = {(name, group_id) for name in systems for group_id in group_order}
        if set(by_key) != expected:
            raise ValueError(f"Composite identities are incomplete in {filename}")
        output_rows = [by_key[name, group_id] for name in systems for group_id in group_order]
        if filename == "traces.jsonl" and any(
            row["technical_failure"] is not None for row in output_rows
        ):
            raise ValueError("Composite retains a technical failure")
        write_jsonl(output_dir / filename, output_rows)
    base_calls = [
        row for row in read_jsonl(base_dir / "llm_calls.jsonl") if row["system"] != "ADORE"
    ]
    adore_calls = read_jsonl(adore_dir / "llm_calls.jsonl")
    calls = [*base_calls, *adore_calls]
    identities = {
        canonical_sha256({"system": row["system"], "call_identity": row["call_identity"]})
        for row in calls
    }
    if len(identities) != len(calls):
        raise ValueError("Composite has duplicate LLM call identities")
    calls.sort(key=lambda row: json.dumps(row, ensure_ascii=False, sort_keys=True))
    write_jsonl(output_dir / "llm_calls.jsonl", calls)
    base_performance = base_metrics["performance"]
    adore_performance = adore_metrics["performance"]
    base_scheduler = base_performance["llm_scheduler"]
    adore_scheduler = adore_performance["llm_scheduler"]
    if any(
        scheduler["active_calls"] != 0 or scheduler["duplicate_rejections"] != 0
        for scheduler in (base_scheduler, adore_scheduler)
    ):
        raise ValueError("Composite input has active or duplicate scheduler calls")
    scheduler = {
        "max_in_flight": 3,
        "max_observed_in_flight": max(
            base_scheduler["max_observed_in_flight"],
            adore_scheduler["max_observed_in_flight"],
        ),
        "started_calls": len(calls),
        "completed_calls": len(calls),
        "active_calls": 0,
        "unique_call_identities": len(identities),
        "duplicate_rejections": 0,
    }
    evaluation_wall = (
        base_performance["evaluation_wall_clock_seconds"]
        + adore_performance["evaluation_wall_clock_seconds"]
    )
    performance = {
        **base_performance,
        "run_wall_clock_seconds": base_performance["run_wall_clock_seconds"]
        + adore_performance["run_wall_clock_seconds"],
        "evaluation_wall_clock_seconds": evaluation_wall,
        "system_group_evaluations": len(systems) * group_count,
        "groups_per_hour": group_count / evaluation_wall * 3600,
        "system_group_evaluations_per_hour": len(systems)
        * group_count
        / evaluation_wall
        * 3600,
        "llm_scheduler": scheduler,
        "composite_wall_clock": "sum of the original and ADORE replacement runs",
        "component_run_wall_seconds": {
            "base": base_performance["run_wall_clock_seconds"],
            "adore_replacement": adore_performance["run_wall_clock_seconds"],
        },
    }
    composite_metrics["performance"] = performance
    write_json(output_dir / "metrics.json", composite_metrics)
    config_bytes = (adore_dir / "config.yaml").read_bytes()
    (output_dir / "config.yaml").write_bytes(config_bytes)
    manifest = {
        "schema_version": 1,
        "run_id": output_dir.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": base_manifest["python"],
        "systems": systems,
        "evaluation": base_manifest["evaluation"],
        "performance": performance,
        "retrieval": {
            **base_manifest["retrieval"],
            "adore": adore_manifest["retrieval"]["adore"],
        },
        "models": base_manifest["models"],
        "input_sha256": base_manifest["input_sha256"],
        "runtime": {
            "llama_cpp": adore_manifest["runtime"]["llama_cpp"],
            "component_runtimes": {
                "base": base_manifest["runtime"]["llama_cpp"],
                "adore_replacement": adore_manifest["runtime"]["llama_cpp"],
            },
        },
        "composite": {
            "reason": "replace technically failed ADORE after predeclared length-retry policy change",
            "selected_by_metrics": False,
            "base_run": str(base_dir),
            "base_manifest_sha256": file_sha256(base_dir / "manifest.json"),
            "base_retained_systems": [name for name in systems if name != "ADORE"],
            "base_discarded_system": "ADORE",
            "adore_run": str(adore_dir),
            "adore_manifest_sha256": file_sha256(adore_dir / "manifest.json"),
            "adore_length_retries": 2,
            "dependent_systems_remain_same_run": True,
        },
        "component_source_sha256": {
            "base": base_manifest.get("source_sha256"),
            "adore_replacement": adore_manifest.get("source_sha256"),
        },
        "component_git": {
            "base": base_manifest.get("git"),
            "adore_replacement": adore_manifest.get("git"),
        },
        "config_sha256": file_sha256(output_dir / "config.yaml"),
    }
    manifest["artifact_sha256"] = {
        name: file_sha256(output_dir / name)
        for name in (
            "predictions.jsonl",
            "traces.jsonl",
            "per_query_metrics.jsonl",
            "llm_calls.jsonl",
            "metrics.json",
            "config.yaml",
        )
    }
    write_json(output_dir / "manifest.json", manifest)
    config, _ = load_config(config_path)
    validate_completed_run(output_dir, config, tuple(systems), 0)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-run", required=True)
    parser.add_argument("--adore-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/retrieval_eval.yaml")
    args = parser.parse_args()
    output = compose_adore_retry_run(
        Path(args.base_run), Path(args.adore_run), Path(args.output), args.config
    )
    print(json.dumps({"composite_dir": str(output)}))


if __name__ == "__main__":
    main()
