from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from retrieval_eval.io import write_json, write_jsonl
from retrieval_eval.runner import METRIC_NAMES


COMPARISONS = (
    ("dense_integration_query2doc", "Query2doc-Dense-Jina", "Query2doc"),
    ("dense_integration_mugi", "MuGI-Dense-Jina", "MuGI"),
    ("dense_integration_csqe", "CSQE-Dense-Jina", "CSQE"),
    ("hybrid_vs_mugi_dense", "MuGI-Hybrid-RRF", "MuGI-Dense-Jina"),
    ("hybrid_vs_b1w", "MuGI-Hybrid-RRF", "B1W"),
    ("mugi_dense_vs_b1w", "MuGI-Dense-Jina", "B1W"),
    ("adore_vs_b1w", "ADORE", "B1W"),
)


def add_deterministic_baseline_rows(
    stochastic_rows: list[dict], deterministic_rows: list[dict], system: str = "B1W"
) -> list[dict]:
    seeds = sorted({row["base_seed"] for row in stochastic_rows})
    baseline = [row for row in deterministic_rows if row["system"] == system]
    if len({row["group_id"] for row in baseline}) != len(baseline):
        raise ValueError("Duplicate deterministic baseline groups")
    result = list(stochastic_rows)
    for seed in seeds:
        for row in baseline:
            result.append(
                {
                    "base_seed": seed,
                    "run_dir": row.get("run_dir"),
                    "system": system,
                    "group_id": row["group_id"],
                    "metrics": dict(row["metrics"]),
                    "deterministic_reused_without_rerun": True,
                }
            )
    return result


def _sample_sd(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else None


def _holm(results: list[dict]) -> None:
    for metric in METRIC_NAMES:
        ordered = sorted(results, key=lambda item: item["metrics"][metric]["permutation_p"])
        running = 0.0
        for index, item in enumerate(ordered):
            adjusted = min(1.0, (len(ordered) - index) * item["metrics"][metric]["permutation_p"])
            running = max(running, adjusted)
            item["metrics"][metric]["holm_adjusted_p"] = running
            item["metrics"][metric]["holm_significant_0_05"] = running < 0.05


def compute_paired_statistics(
    rows: list[dict],
    bootstrap_samples: int = 10000,
    permutation_samples: int = 10000,
    comparisons=COMPARISONS,
) -> tuple[dict, list[dict], list[dict]]:
    by_key = {}
    seeds = set()
    groups_by_system = {}
    for row in rows:
        seed = row["base_seed"]
        system = row["system"]
        group = row["group_id"]
        key = (seed, system, group)
        if key in by_key:
            raise ValueError(f"Duplicate paired-statistics row: {key}")
        by_key[key] = row["metrics"]
        seeds.add(seed)
        groups_by_system.setdefault(system, set()).add(group)
    seeds = sorted(seeds)
    if not seeds:
        raise ValueError("No paired-statistics rows")
    comparison_results = []
    per_seed_output = []
    query_effects_output = []
    for comparison_index, (name, system_a, system_b) in enumerate(comparisons):
        groups = sorted(groups_by_system.get(system_a, set()) & groups_by_system.get(system_b, set()))
        if not groups:
            raise ValueError(f"No paired groups for {name}")
        for seed in seeds:
            seed_groups = {
                group
                for group in groups
                if (seed, system_a, group) in by_key and (seed, system_b, group) in by_key
            }
            if seed_groups != set(groups):
                raise ValueError(f"Missing same-seed paired rows for {name}, seed {seed}")
        result = {
            "comparison": name,
            "system_a": system_a,
            "system_b": system_b,
            "direction": "positive means A is better than B",
            "query_groups": len(groups),
            "seeds": seeds,
            "metrics": {},
        }
        for metric_index, metric in enumerate(METRIC_NAMES):
            per_seed_means = []
            seed_group_deltas = {}
            for seed in seeds:
                deltas = []
                for group in groups:
                    delta = (
                        by_key[seed, system_a, group][metric]
                        - by_key[seed, system_b, group][metric]
                    )
                    deltas.append(delta)
                    per_seed_output.append(
                        {
                            "comparison": name,
                            "base_seed": seed,
                            "group_id": group,
                            "system_a": system_a,
                            "system_b": system_b,
                            "metric": metric,
                            "delta_a_minus_b": delta,
                        }
                    )
                seed_group_deltas[seed] = deltas
                per_seed_means.append(math.fsum(deltas) / len(groups))
            query_deltas = np.array(
                [
                    math.fsum(seed_group_deltas[seed][index] for seed in seeds) / len(seeds)
                    for index, group in enumerate(groups)
                ],
                dtype=np.float64,
            )
            for group, delta in zip(groups, query_deltas):
                query_effects_output.append(
                    {
                        "comparison": name,
                        "group_id": group,
                        "system_a": system_a,
                        "system_b": system_b,
                        "metric": metric,
                        "seed_averaged_delta_a_minus_b": float(delta),
                        "seed_count": len(seeds),
                    }
                )
            rng = np.random.default_rng([20251217, comparison_index, metric_index])
            bootstrap_indices = rng.integers(
                0, len(groups), size=(bootstrap_samples, len(groups))
            )
            bootstrap_means = query_deltas[bootstrap_indices].mean(axis=1)
            signs = rng.choice(
                np.array([-1.0, 1.0]), size=(permutation_samples, len(groups))
            )
            permutation_means = (signs * query_deltas).mean(axis=1)
            observed = float(query_deltas.mean())
            p_value = (
                1 + int(np.count_nonzero(np.abs(permutation_means) >= abs(observed)))
            ) / (permutation_samples + 1)
            result["metrics"][metric] = {
                "mean_delta": observed,
                "mean_delta_percentage_points": observed * 100,
                "bootstrap_95_ci": [
                    float(np.percentile(bootstrap_means, 2.5)),
                    float(np.percentile(bootstrap_means, 97.5)),
                ],
                "permutation_p": p_value,
                "query_wins": int(np.count_nonzero(query_deltas > 0)),
                "query_ties": int(np.count_nonzero(query_deltas == 0)),
                "query_losses": int(np.count_nonzero(query_deltas < 0)),
                "per_seed_mean_deltas": {
                    str(seed): value for seed, value in zip(seeds, per_seed_means)
                },
                "between_seed_sd_of_mean_delta": _sample_sd(per_seed_means),
                "between_seed_min_mean_delta": min(per_seed_means),
                "between_seed_max_mean_delta": max(per_seed_means),
            }
        comparison_results.append(result)
    _holm(comparison_results)
    summary = {
        "schema_version": 1,
        "protocol": {
            "unit_of_independent_analysis": "unique answerable query group",
            "seed_handling": "paired within seed, then average each query effect over seeds",
            "query_count": None,
            "seed_count": len(seeds),
            "seeds_are_not_independent_query_samples": True,
            "deterministic_baseline_pairing": "B1W per-query values are reused by group_id within each seed without rerunning or adding independent samples",
            "bootstrap": "percentile CI over query groups resampled with replacement",
            "permutation": "two-sided sign-flip test over seed-averaged per-query deltas",
            "bootstrap_samples": bootstrap_samples,
            "permutation_samples": permutation_samples,
            "random_seed_schedule": [20251217, "predefined comparison index", "metric index"],
            "multiple_testing": f"Holm within the {len(comparisons)} predefined comparisons separately for each metric",
            "primary_metric": "Final_Recall@60",
        },
        "comparisons": comparison_results,
    }
    summary["protocol"]["query_count"] = comparison_results[0]["query_groups"]
    return summary, per_seed_output, query_effects_output


def write_paired_statistics(
    input_jsonl: Path,
    output_dir: Path,
    bootstrap_samples: int = 10000,
    permutation_samples: int = 10000,
    deterministic_per_query: Path | None = None,
    comparisons=COMPARISONS,
) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Statistics directory already exists: {output_dir}")
    rows = [json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").splitlines()]
    if deterministic_per_query is not None:
        deterministic_rows = [
            json.loads(line)
            for line in deterministic_per_query.read_text(encoding="utf-8").splitlines()
        ]
        rows = add_deterministic_baseline_rows(rows, deterministic_rows)
    summary, per_seed, query_effects = compute_paired_statistics(
        rows, bootstrap_samples, permutation_samples, comparisons
    )
    output_dir.mkdir(parents=True)
    write_jsonl(output_dir / "statistics_input.jsonl", rows)
    write_json(output_dir / "paired_statistics.json", summary)
    write_jsonl(output_dir / "paired_per_seed.jsonl", per_seed)
    write_jsonl(output_dir / "query_effects.jsonl", query_effects)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--permutation-samples", type=int, default=10000)
    parser.add_argument("--deterministic-per-query")
    args = parser.parse_args()
    destination = write_paired_statistics(
        Path(args.input),
        Path(args.output),
        args.bootstrap_samples,
        args.permutation_samples,
        Path(args.deterministic_per_query) if args.deterministic_per_query else None,
    )
    print(json.dumps({"statistics_dir": str(destination)}))


if __name__ == "__main__":
    main()
