from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path

from retrieval_eval.io import read_jsonl, write_json, write_jsonl
from retrieval_eval.runner import METRIC_NAMES


def _distribution(values: list[float]) -> dict:
    return {
        "mean": math.fsum(values) / len(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
    }


def aggregate_seed_runs(run_dirs: list[Path]) -> tuple[dict, list[dict], list[dict]]:
    if not 1 <= len(run_dirs) <= 3:
        raise ValueError("Aggregation requires one, two, or three seed runs")
    loaded = []
    seen_seeds = set()
    for run_dir in run_dirs:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        base_seed = manifest.get("evaluation", {}).get("base_seed")
        if not isinstance(base_seed, int) or isinstance(base_seed, bool):
            raise ValueError(f"Run has no integer base_seed: {run_dir}")
        if base_seed in seen_seeds:
            raise ValueError(f"Duplicate base_seed: {base_seed}")
        seen_seeds.add(base_seed)
        per_query = read_jsonl(run_dir / "per_query_metrics.jsonl")
        systems = list(metrics.get("systems", {}))
        if not systems or systems != manifest.get("systems"):
            raise ValueError(f"Run systems are missing or inconsistent: {run_dir}")
        group_count = metrics.get("evaluation", {}).get("query_groups")
        expected_rows = len(systems) * group_count
        if len(per_query) != expected_rows:
            raise ValueError(f"Run has missing or duplicate per-query rows: {run_dir}")
        keys = [(row.get("system"), row.get("group_id")) for row in per_query]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Run has duplicate per-query identities: {run_dir}")
        loaded.append((base_seed, run_dir, systems, group_count, metrics, per_query))
    loaded.sort(key=lambda item: item[0])
    reference = loaded[0]
    _, _, systems, group_count, _, reference_per_query = reference
    reference_keys = {
        (row["system"], row["group_id"]) for row in reference_per_query
    }
    for base_seed, run_dir, other_systems, other_count, _, other_per_query in loaded[1:]:
        if other_systems != systems or other_count != group_count:
            raise ValueError(f"Seed run does not match reference systems/groups: {run_dir}")
        other_keys = {
            (row["system"], row["group_id"]) for row in other_per_query
        }
        if other_keys != reference_keys:
            raise ValueError(f"Seed run query identities do not match reference: {run_dir}")
    per_query_output = []
    paired_output = []
    by_seed = {}
    for base_seed, run_dir, _, _, metrics, per_query in loaded:
        rows = {}
        for row in per_query:
            key = (row["system"], row["group_id"])
            rows[key] = row["metrics"]
            per_query_output.append(
                {
                    "base_seed": base_seed,
                    "run_dir": str(run_dir),
                    "system": row["system"],
                    "group_id": row["group_id"],
                    "metrics": dict(row["metrics"]),
                }
            )
        by_seed[base_seed] = rows
        group_ids = sorted({group_id for _, group_id in rows})
        if len(group_ids) != group_count:
            raise ValueError(f"Seed run has missing query groups: {run_dir}")
        for group_id in group_ids:
            for system_a, system_b in itertools.combinations(systems, 2):
                metrics_a = rows.get((system_a, group_id))
                metrics_b = rows.get((system_b, group_id))
                if metrics_a is None or metrics_b is None:
                    raise ValueError("Paired comparison has a missing same-seed row")
                paired_output.append(
                    {
                        "base_seed": base_seed,
                        "group_id": group_id,
                        "system_a": system_a,
                        "system_b": system_b,
                        "delta_a_minus_b": {
                            name: metrics_a[name] - metrics_b[name]
                            for name in METRIC_NAMES
                        },
                    }
                )
    ordered_seeds = [item[0] for item in loaded]
    summary = {
        "schema_version": 1,
        "aggregation": "macro metrics per base_seed, then statistics across seeds",
        "base_seeds": ordered_seeds,
        "seed_count": len(loaded),
        "query_groups_per_seed": group_count,
        "seeds_are_not_query_samples": True,
        "systems": {},
    }
    for system in systems:
        seed_rows = {}
        for base_seed, run_dir, _, _, metrics, _ in loaded:
            system_summary = metrics["systems"][system]
            if system_summary["query_groups"] != group_count:
                raise ValueError(f"Missing system groups for {system}, seed {base_seed}")
            seed_rows[str(base_seed)] = {
                name: system_summary[name] for name in METRIC_NAMES
            }
            seed_rows[str(base_seed)]["technical_failures"] = system_summary[
                "technical_failures"
            ]
            seed_rows[str(base_seed)]["run_dir"] = str(run_dir)
        summary["systems"][system] = {
            "seeds": seed_rows,
            "aggregate": {
                name: _distribution([seed_rows[str(seed)][name] for seed in ordered_seeds])
                for name in METRIC_NAMES
            },
        }
    per_query_output.sort(key=lambda row: (row["base_seed"], row["system"], row["group_id"]))
    paired_output.sort(
        key=lambda row: (
            row["base_seed"],
            row["group_id"],
            row["system_a"],
            row["system_b"],
        )
    )
    return summary, per_query_output, paired_output


def write_seed_aggregate(run_dirs: list[Path], output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Aggregate directory already exists: {output_dir}")
    summary, per_query, paired = aggregate_seed_runs(run_dirs)
    output_dir.mkdir(parents=True)
    write_json(output_dir / "seed_metrics.json", summary)
    write_jsonl(output_dir / "per_query_by_seed.jsonl", per_query)
    write_jsonl(output_dir / "paired_per_query_comparisons.jsonl", paired)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    destination = write_seed_aggregate(
        [Path(value).resolve() for value in args.run_dir], Path(args.output).resolve()
    )
    print(json.dumps({"aggregate_dir": str(destination)}))


if __name__ == "__main__":
    main()
