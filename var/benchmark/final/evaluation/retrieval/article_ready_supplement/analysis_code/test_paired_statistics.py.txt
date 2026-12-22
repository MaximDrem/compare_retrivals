import itertools

import pytest

from retrieval_eval.paired_statistics import (
    COMPARISONS,
    add_deterministic_baseline_rows,
    compute_paired_statistics,
)
from retrieval_eval.runner import METRIC_NAMES


def synthetic_inputs():
    systems = sorted({name for _, a, b in COMPARISONS for name in (a, b)})
    values = {
        "Query2doc": 0.5,
        "Query2doc-Dense-Jina": 0.6,
        "MuGI": 0.5,
        "MuGI-Dense-Jina": 0.6,
        "CSQE": 0.5,
        "CSQE-Dense-Jina": 0.6,
        "MuGI-Hybrid-RRF": 0.7,
        "ADORE": 0.5,
        "B1W": 0.55,
    }
    rows = []
    for seed in (0, 1, 2):
        for system in systems:
            if system == "B1W":
                continue
            for group in ("g0", "g1"):
                metrics = {metric: values[system] for metric in METRIC_NAMES}
                if system in {"Query2doc", "Query2doc-Dense-Jina"}:
                    metrics["nDCG@10"] = 0.5
                rows.append(
                    {
                        "base_seed": seed,
                        "system": system,
                        "group_id": group,
                        "metrics": metrics,
                    }
                )
    deterministic = [
        {
            "system": "B1W",
            "group_id": group,
            "metrics": {metric: 0.55 for metric in METRIC_NAMES},
            "run_dir": "det",
        }
        for group in ("g0", "g1")
    ]
    return add_deterministic_baseline_rows(rows, deterministic)


def test_predefined_paired_statistics_seed_handling_and_holm() -> None:
    rows = synthetic_inputs()
    assert len(rows) == 54
    summary, per_seed, query_effects = compute_paired_statistics(rows, 100, 100)
    assert len(summary["comparisons"]) == 7
    assert summary["protocol"]["query_count"] == 2
    assert summary["protocol"]["seed_count"] == 3
    assert len(per_seed) == 7 * 3 * 2 * 4
    assert len(query_effects) == 7 * 2 * 4
    by_name = {row["comparison"]: row for row in summary["comparisons"]}
    dense = by_name["dense_integration_query2doc"]["metrics"]["Final_Recall@60"]
    assert dense["mean_delta"] == pytest.approx(0.1)
    assert dense["query_wins"] == 2 and dense["query_losses"] == 0
    assert dense["between_seed_sd_of_mean_delta"] == 0.0
    zero = by_name["dense_integration_query2doc"]["metrics"]["nDCG@10"]
    assert zero["mean_delta"] == 0.0
    assert zero["permutation_p"] == 1.0
    assert zero["bootstrap_95_ci"] == [0.0, 0.0]
    hybrid = by_name["hybrid_vs_b1w"]["metrics"]["Final_Recall@60"]
    assert hybrid["mean_delta"] == pytest.approx(0.15)
    for comparison in summary["comparisons"]:
        for metric in comparison["metrics"].values():
            assert metric["holm_adjusted_p"] >= metric["permutation_p"]


def test_paired_statistics_rejects_missing_same_seed_group() -> None:
    rows = synthetic_inputs()
    rows = [
        row
        for row in rows
        if not (
            row["base_seed"] == 1
            and row["system"] == "MuGI"
            and row["group_id"] == "g0"
        )
    ]
    with pytest.raises(ValueError, match="Missing same-seed paired rows"):
        compute_paired_statistics(rows, 10, 10)


def _exact_two_sided_sign_flip_p(values: list[float]) -> float:
    observed = abs(sum(values) / len(values))
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistic = abs(sum(sign * value for sign, value in zip(signs, values)) / len(values))
        extreme += statistic >= observed - 1e-12
    return extreme / (2 ** len(values))


def test_seed_averaging_differs_from_seed_query_pseudoreplication() -> None:
    rows = []
    for seed in (0, 1, 2):
        for group in ("g0", "g1"):
            delta = 1.0 if group == "g0" or seed == 0 else -1.0
            for system, value in (("A", delta), ("B", 0.0)):
                rows.append(
                    {
                        "base_seed": seed,
                        "system": system,
                        "group_id": group,
                        "metrics": {metric: value for metric in METRIC_NAMES},
                    }
                )
    summary, _, query_effects = compute_paired_statistics(
        rows,
        bootstrap_samples=100,
        permutation_samples=10000,
        comparisons=(("reference", "A", "B"),),
    )
    correct = sorted(
        row["seed_averaged_delta_a_minus_b"]
        for row in query_effects
        if row["metric"] == "Final_Recall@60"
    )
    incorrect = [
        rows_by_seed["metrics"]["Final_Recall@60"]
        for rows_by_seed in rows
        if rows_by_seed["system"] == "A"
    ]
    assert correct == pytest.approx([-1 / 3, 1.0])
    assert summary["protocol"]["query_count"] == 2
    assert summary["protocol"]["seed_count"] == 3
    assert _exact_two_sided_sign_flip_p(correct) == 1.0
    assert _exact_two_sided_sign_flip_p(incorrect) < 1.0
    assert summary["comparisons"][0]["metrics"]["Final_Recall@60"]["permutation_p"] == 1.0
