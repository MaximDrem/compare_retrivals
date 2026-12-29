from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import openpyxl

from common.chunk_store import ChunkDatabase
from retrieval_eval.article_supplement import round_robin_mugi_first, top30_plus_top30
from retrieval_eval.config import load_config
from retrieval_eval.deduplicated_scoring import build_deduplicated_groups
from retrieval_eval.io import file_sha256, read_jsonl, write_json, write_jsonl
from retrieval_eval.metrics import score_ranking
from retrieval_eval.paired_statistics import COMPARISONS, add_deterministic_baseline_rows
from retrieval_eval.runner import METRIC_NAMES, PRIMARY_FULL_SYSTEM_NAMES
from retrieval_eval.systems import reciprocal_rank_fusion


RUN_FILES = {
    "deterministic": "full_primary_np3_mtp2_deterministic",
    0: "full_primary_np3_mtp2_retry2_stochastic_seed0",
    1: "full_primary_np3_mtp2_stochastic_seed1",
    2: "full_primary_np3_mtp2_stochastic_seed2",
}
DETERMINISTIC = ("BM25", "BM25+RM3", "Dense-Jina", "B1W")
STOCHASTIC = tuple(name for name in PRIMARY_FULL_SYSTEM_NAMES if name not in DETERMINISTIC)
CONFIRMED_NO_GT = {
    "как внести изменение в паспорт регионального проекта если изменился руководитель проекта": {
        "decision": "confirmed_no_gt",
        "reason": "Проверены P0207–P0213. Прямого правила смены руководителя нет. Старая qrels P0210 = 2 признана ошибочной.",
        "pair_ids": [f"P{index:04d}" for index in range(207, 214)],
        "old_qrel_errors": [{"pair_id": "P0210", "old_relevance": 2}],
    }
}
LABELS = {
    "dense_integration_query2doc": "Query2doc-Dense − Query2doc",
    "dense_integration_mugi": "MuGI-Dense − MuGI",
    "dense_integration_csqe": "CSQE-Dense − CSQE",
    "hybrid_vs_mugi_dense": "MuGI-Hybrid − MuGI-Dense",
    "hybrid_vs_b1w": "MuGI-Hybrid − B1W",
    "mugi_dense_vs_b1w": "MuGI-Dense − B1W",
    "adore_vs_b1w": "ADORE-retry2 − B1W",
}


class Audit50Error(RuntimeError):
    pass


def _normal_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def _relevance(value, field: str, pair_id: str, optional: bool = False) -> int:
    if value is None and optional:
        return 0
    if isinstance(value, bool):
        raise Audit50Error(f"Invalid {field} for {pair_id}: {value!r}")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str) and value.strip() in {"0", "1", "2"}:
        value = int(value.strip())
    if value not in {0, 1, 2}:
        raise Audit50Error(f"Invalid {field} for {pair_id}: {value!r}")
    return int(value)


def _sheet_rows(workbook, name: str, width: int) -> list[list]:
    if name not in workbook.sheetnames:
        raise Audit50Error(f"Missing workbook sheet: {name}")
    rows = [list(row) for row in workbook[name].iter_rows(values_only=True)]
    if not rows:
        raise Audit50Error(f"Empty workbook sheet: {name}")
    return [row + [None] * (width - len(row)) for row in rows]


def _mean(values) -> float:
    rows = list(values)
    if not rows:
        raise Audit50Error("Cannot average an empty sequence")
    return math.fsum(rows) / len(rows)


def _distribution(values) -> dict:
    rows = list(values)
    return {
        "mean": _mean(rows),
        "sample_sd": statistics.stdev(rows) if len(rows) > 1 else None,
        "min": min(rows),
        "max": max(rows),
    }


def _score_independent(ranked_ids, relevance) -> dict:
    positive = {key: value for key, value in relevance.items() if value > 0}
    if not positive:
        raise Audit50Error("Cannot score a zero-positive group")
    top60 = list(ranked_ids[:60])
    top10 = list(ranked_ids[:10])
    actual = [positive.get(chunk_id, 0) for chunk_id in top10]
    ideal = sorted(positive.values(), reverse=True)[:10]

    def dcg(values):
        return math.fsum(
            (2 ** value - 1) / math.log2(rank + 1)
            for rank, value in enumerate(values, 1)
            if value > 0
        )

    ideal_dcg = dcg(ideal)
    return {
        "Final_Recall@60": sum(chunk_id in positive for chunk_id in top60) / len(positive),
        "Recall@10": sum(chunk_id in positive for chunk_id in top10) / len(positive),
        "nDCG@10": dcg(actual) / ideal_dcg if ideal_dcg else 0.0,
        "Hit@10": float(any(chunk_id in positive for chunk_id in top10)),
    }


def _load_inputs(repo: Path, workbook_path: Path):
    config, _ = load_config(repo / "configs/retrieval_eval.yaml")
    groups = build_deduplicated_groups(config)
    group_map = {
        item["group"].group_id: {
            "representative": item["representative_current_group_id"],
            "old_relevance": item["union_relevance"],
            "query": item["group"].query,
        }
        for item in groups
    }
    report_path = repo / "var/benchmark/final/evaluation/retrieval/article_ready_supplement/deduplicated544_metrics_latency.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report_map = {
            row["group_id"]: row["representative_current_group_id"]
            for row in report["groups"]
        }
        if report_map != {key: value["representative"] for key, value in group_map.items()}:
            raise Audit50Error("Saved deduplicated report mapping differs from current config reconstruction")
    workbook = openpyxl.load_workbook(workbook_path, read_only=True, data_only=False)
    if set(workbook.sheetnames) != {"Аудит", "LLM разметка", "расчет схожести"}:
        raise Audit50Error(f"Unexpected workbook sheets: {workbook.sheetnames}")
    return config, group_map, workbook


def _validate_workbook(repo: Path, workbook_path: Path, workbook, group_map: dict) -> tuple[dict, dict, dict, list, list]:
    audit_rows = _sheet_rows(workbook, "Аудит", 10)
    llm_rows = _sheet_rows(workbook, "LLM разметка", 8)
    expected_audit = ["ID пары", "№ группы", "ID группы", "Вопрос", "ID чанка", "Документ", "Текст чанка", "Релевантность (2/1/0/?)", "Доказательная цитата", "Комментарий"]
    expected_llm = ["ID пары", "№ группы", "ID группы", "Вопрос", "ID чанка", "LLM qrels (2/1)", "В текущем скоринге (2/1/0)", "Документ"]
    if audit_rows[0] != expected_audit or llm_rows[0] != expected_llm:
        raise Audit50Error("Workbook headers do not match the required schema")
    audit = {}
    llm = {}
    warnings = []
    for index, row in enumerate(audit_rows[1:], 2):
        if not any(value is not None for value in row):
            continue
        pair_id, group_number, group_id, query, chunk_id, document, chunk_text, expert, quote, comment = row
        if not pair_id or pair_id in audit:
            raise Audit50Error(f"Missing or duplicate pair ID at Аудит row {index}: {pair_id}")
        if not group_id or not query or not chunk_id:
            raise Audit50Error(f"Missing group/query/chunk identity at {pair_id}")
        audit[pair_id] = {
            "pair_id": pair_id,
            "group_number": group_number,
            "group_id": group_id,
            "query": query,
            "chunk_id": chunk_id,
            "document": document,
            "chunk_text": chunk_text or "",
            "expert_relevance": _relevance(expert, "expert relevance", pair_id),
            "evidence_quote": quote or "",
            "comment": comment or "",
        }
    for index, row in enumerate(llm_rows[1:], 2):
        if not any(value is not None for value in row):
            continue
        pair_id, group_number, group_id, query, chunk_id, old_llm, old_scoring, document = row
        if not pair_id or pair_id in llm:
            raise Audit50Error(f"Missing or duplicate pair ID at LLM разметка row {index}: {pair_id}")
        llm[pair_id] = {
            "old_llm_relevance": _relevance(old_llm, "old LLM relevance", pair_id, optional=True),
            "old_scoring_relevance": _relevance(old_scoring, "old scoring relevance", pair_id),
        }
    if audit.keys() != llm.keys():
        missing = sorted(audit.keys() ^ llm.keys())
        raise Audit50Error(f"Pair IDs differ between sheets: {missing[:20]}")
    pair_groups = defaultdict(list)
    for row in audit.values():
        pair_groups[row["group_id"], row["chunk_id"]].append(row["pair_id"])
    duplicates = {key: value for key, value in pair_groups.items() if len(value) > 1}
    if duplicates:
        raise Audit50Error(f"Duplicate group+chunk pairs: {duplicates}")
    store = ChunkDatabase.load(repo / "var/data/chunks.pkl")
    chunk_by_id = {chunk.id: chunk for chunk in store.chunks}
    for row in audit.values():
        if row["group_id"] not in group_map:
            raise Audit50Error(f"Unknown deduplicated group at {row['pair_id']}: {row['group_id']}")
        chunk = chunk_by_id.get(row["chunk_id"])
        if chunk is None:
            raise Audit50Error(f"Unknown chunk ID at {row['pair_id']}: {row['chunk_id']}")
        if _normal_text(row["chunk_text"]) != _normal_text(chunk.text):
            warnings.append({"type": "workbook_chunk_text_mismatch", "pair_id": row["pair_id"]})
        if row["expert_relevance"] > 0 and not row["evidence_quote"].strip():
            warnings.append({"type": "missing_positive_evidence", "pair_id": row["pair_id"]})
        if row["evidence_quote"].strip() and _normal_text(row["evidence_quote"]) not in _normal_text(chunk.text):
            warnings.append({"type": "evidence_not_substring", "pair_id": row["pair_id"]})
    group_ids = sorted({row["group_id"] for row in audit.values()})
    corrected = {}
    old_scoring = {}
    zero_positive = []
    for group_id in group_ids:
        rows = [row for row in audit.values() if row["group_id"] == group_id]
        corrected[group_id] = {
            row["chunk_id"]: row["expert_relevance"] for row in rows if row["expert_relevance"] > 0
        }
        old_scoring[group_id] = {
            row["chunk_id"]: llm[row["pair_id"]]["old_scoring_relevance"]
            for row in rows
            if llm[row["pair_id"]]["old_scoring_relevance"] > 0
        }
        if not corrected[group_id]:
            zero_positive.append({"group_id": group_id, "pair_ids": [row["pair_id"] for row in rows]})
    old_mismatches = []
    for group_id in group_ids:
        expected = group_map[group_id]["old_relevance"]
        if old_scoring[group_id] != expected:
            old_mismatches.append(
                {
                    "group_id": group_id,
                    "missing": sorted(set(expected) - set(old_scoring[group_id])),
                    "unexpected": sorted(set(old_scoring[group_id]) - set(expected)),
                    "level_differences": sorted(
                        chunk_id for chunk_id in set(expected) & set(old_scoring[group_id])
                        if expected[chunk_id] != old_scoring[group_id][chunk_id]
                    ),
                }
            )
    if old_mismatches:
        raise Audit50Error(f"Old scoring qrels differ from frozen union qrels: {old_mismatches[:10]}")
    return audit, llm, corrected, warnings, zero_positive


def _write_annotations(output: Path, audit: dict, llm: dict) -> dict:
    all_rows = []
    corrected_rows = []
    changes = []
    change_counts = Counter()
    confusion = Counter()
    for pair_id in sorted(audit):
        row = audit[pair_id]
        old = llm[pair_id]["old_llm_relevance"]
        expert = row["expert_relevance"]
        all_rows.append({**row, **llm[pair_id]})
        if expert > 0:
            corrected_rows.append(
                {
                    "group_id": row["group_id"],
                    "chunk_id": row["chunk_id"],
                    "relevance": expert,
                    "pair_id": pair_id,
                    "evidence_quote": row["evidence_quote"],
                    "comment": row["comment"],
                }
            )
        if old > 0 and expert == 0:
            change_type = "removed_positive"
        elif old == 0 and expert > 0:
            change_type = "added_positive"
        elif old > 0 and expert > 0 and old != expert:
            change_type = "level_changed"
        else:
            change_type = "unchanged"
        change_counts[change_type] += 1
        confusion[old, expert] += 1
        changes.append(
            {
                "pair_id": pair_id,
                "group_id": row["group_id"],
                "chunk_id": row["chunk_id"],
                "change_type": change_type,
                "old_relevance": old,
                "expert_relevance": expert,
                "evidence_quote": row["evidence_quote"],
                "comment": row["comment"],
            }
        )
    write_jsonl(output / "annotations_all_50.jsonl", all_rows)
    write_jsonl(output / "qrels_corrected_50.jsonl", corrected_rows)
    write_jsonl(output / "qrels_changes_50.jsonl", changes)
    old_positive = sum(
        count for (old, expert), count in confusion.items() if old > 0
    )
    old_zero = sum(count for (old, expert), count in confusion.items() if old == 0)
    return {
        "pair_count": len(audit),
        "group_count": len({row["group_id"] for row in all_rows}),
        "change_counts": dict(change_counts),
        "exact_grade_agreement": change_counts["unchanged"] / len(audit),
        "binary_agreement": sum(
            count for (old, expert), count in confusion.items() if (old > 0) == (expert > 0)
        ) / len(audit),
        "old_positive_confirmation": sum(
            count for (old, expert), count in confusion.items() if old > 0 and expert > 0
        ) / old_positive,
        "added_positive_share_of_old_zero": change_counts["added_positive"] / old_zero,
        "confusion_old_to_expert": {
            f"{old}->{expert}": confusion[old, expert]
            for old in (0, 1, 2) for expert in (0, 1, 2)
        },
        "control_expectations": {
            "pairs_354": len(audit) == 354,
            "groups_50": len({row["group_id"] for row in all_rows}) == 50,
            "removed_positive_10": change_counts["removed_positive"] == 10,
            "added_positive_38": change_counts["added_positive"] == 38,
            "level_changed_5": change_counts["level_changed"] == 5,
        },
    }


def _load_predictions(repo: Path, selected_groups: list[str], group_map: dict) -> dict:
    predictions = {}
    evaluation = repo / "var/benchmark/final/evaluation/retrieval"
    for run_key, run_name in RUN_FILES.items():
        run_dir = evaluation / run_name
        rows = read_jsonl(run_dir / "predictions.jsonl")
        by_key = {}
        for row in rows:
            key = row["system"], row["group_id"]
            if key in by_key:
                raise Audit50Error(f"Duplicate prediction {key} in {run_name}")
            by_key[key] = row
        seed = 0 if run_key == "deterministic" else run_key
        deterministic = run_key == "deterministic"
        systems = DETERMINISTIC if deterministic else STOCHASTIC
        for group_id in selected_groups:
            representative = group_map[group_id]["representative"]
            for system in systems:
                row = by_key.get((system, representative))
                if row is None:
                    raise Audit50Error(
                        f"Missing prediction: system={system}, group={group_id}, representative={representative}"
                    )
                predictions[seed, system, group_id] = {
                    "final_ids": [chunk["chunk_id"] for chunk in row["final_chunks"]],
                    "candidate_ids": list(row["candidate_chunk_ids"]),
                    "run_dir": run_dir.relative_to(repo).as_posix(),
                    "predictions_path": (run_dir / "predictions.jsonl").relative_to(repo).as_posix(),
                    "run_sha256": file_sha256(run_dir / "predictions.jsonl"),
                }
    return predictions


def _metrics_document(predictions: dict, relevance: dict, groups: list[str]) -> tuple[dict, list[dict], float, int]:
    per_query = []
    max_error = 0.0
    comparisons = 0
    for (seed, system, group_id), prediction in sorted(predictions.items()):
        metrics = score_ranking(prediction["final_ids"], relevance[group_id])
        independent = _score_independent(prediction["final_ids"], relevance[group_id])
        for metric in METRIC_NAMES:
            max_error = max(max_error, abs(metrics[metric] - independent[metric]))
        comparisons += len(METRIC_NAMES)
        per_query.append(
            {
                "base_seed": seed,
                "system": system,
                "group_id": group_id,
                "metrics": metrics,
            }
        )
    systems = {}
    for system in PRIMARY_FULL_SYSTEM_NAMES:
        if system in DETERMINISTIC:
            rows = [row for row in per_query if row["system"] == system]
            systems[system] = {
                "mode": "single_deterministic_run",
                "metrics": {metric: _mean(row["metrics"][metric] for row in rows) for metric in METRIC_NAMES},
            }
        else:
            seeds = {}
            for seed in (0, 1, 2):
                rows = [row for row in per_query if row["system"] == system and row["base_seed"] == seed]
                seeds[str(seed)] = {
                    "metrics": {metric: _mean(row["metrics"][metric] for row in rows) for metric in METRIC_NAMES}
                }
            systems[system] = {
                "mode": "stochastic_macro_across_seeds_0_1_2",
                "seeds": seeds,
                "aggregate": {
                    metric: _distribution(seeds[str(seed)]["metrics"][metric] for seed in (0, 1, 2))
                    for metric in METRIC_NAMES
                },
            }
    document = {
        "schema_version": 1,
        "query_groups": len(groups),
        "metrics_scope": f"same {len(groups)} groups; final_chunks only; macro within seed then unweighted mean across seeds",
        "systems": systems,
        "per_query": per_query,
    }
    return document, per_query, max_error, comparisons


def _aggregate_value(system: dict, metric: str) -> float:
    if system["mode"] == "single_deterministic_run":
        return system["metrics"][metric]
    return system["aggregate"][metric]["mean"]


def _seed_sd(system: dict, metric: str):
    return None if system["mode"] == "single_deterministic_run" else system["aggregate"][metric]["sample_sd"]


def _write_comparison_csv(output: Path, old: dict, corrected: dict) -> None:
    with (output / "metrics_comparison_50.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["system", "metric", "old_value", "corrected_value", "delta_pp", "old_seed_sd", "corrected_seed_sd"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for system in PRIMARY_FULL_SYSTEM_NAMES:
            for metric in METRIC_NAMES:
                old_value = _aggregate_value(old["systems"][system], metric)
                corrected_value = _aggregate_value(corrected["systems"][system], metric)
                writer.writerow(
                    {
                        "system": system,
                        "metric": metric,
                        "old_value": old_value,
                        "corrected_value": corrected_value,
                        "delta_pp": (corrected_value - old_value) * 100,
                        "old_seed_sd": _seed_sd(old["systems"][system], metric),
                        "corrected_seed_sd": _seed_sd(corrected["systems"][system], metric),
                    }
                )


def _mean_effects(rows: list[dict], comparisons=COMPARISONS) -> dict:
    by_key = {
        (row["base_seed"], row["system"], row["group_id"]): row["metrics"]
        for row in rows
    }
    result = {}
    for name, system_a, system_b in comparisons:
        groups = sorted({row["group_id"] for row in rows if row["system"] == system_a})
        result[name] = {}
        for metric in METRIC_NAMES:
            deltas = [
                _mean(
                    by_key[seed, system_a, group][metric] - by_key[seed, system_b, group][metric]
                    for seed in (0, 1, 2)
                )
                for group in groups
            ]
            result[name][metric] = _mean(deltas)
    return result


def _paired_statistics(
    rows: list[dict],
    seed: int,
    bootstrap: int,
    permutations: int,
    comparisons=COMPARISONS,
) -> dict:
    by_key = {}
    for row in rows:
        key = row["base_seed"], row["system"], row["group_id"]
        if key in by_key:
            raise Audit50Error(f"Duplicate paired row: {key}")
        by_key[key] = row["metrics"]
    results = []
    for comparison_index, (name, system_a, system_b) in enumerate(comparisons):
        groups = sorted({group for seed_value, system, group in by_key if system == system_a and seed_value in (0, 1, 2)})
        if not groups:
            raise Audit50Error(f"Comparison {name} has no scoring groups")
        group_count = len(groups)
        metrics_output = {}
        for metric_index, metric in enumerate(METRIC_NAMES):
            per_seed = {}
            for seed_value in (0, 1, 2):
                per_seed[seed_value] = [
                    by_key[seed_value, system_a, group][metric] - by_key[seed_value, system_b, group][metric]
                    for group in groups
                ]
            deltas = np.array([_mean(per_seed[seed_value][index] for seed_value in (0, 1, 2)) for index in range(group_count)])
            observed = float(deltas.mean())
            rng = np.random.default_rng([seed, comparison_index, metric_index])
            bootstrap_indices = rng.integers(0, group_count, size=(bootstrap, group_count))
            bootstrap_means = deltas[bootstrap_indices].mean(axis=1)
            signs = rng.choice(np.array([-1.0, 1.0]), size=(permutations, group_count))
            permutation_means = (signs * deltas).mean(axis=1)
            metrics_output[metric] = {
                "mean_delta": observed,
                "bootstrap_95_ci": [float(np.percentile(bootstrap_means, 2.5)), float(np.percentile(bootstrap_means, 97.5))],
                "permutation_p": (1 + int(np.count_nonzero(np.abs(permutation_means) >= abs(observed)))) / (permutations + 1),
                "per_seed_mean_deltas": {str(seed_value): _mean(per_seed[seed_value]) for seed_value in (0, 1, 2)},
                "query_wins": int(np.count_nonzero(deltas > 0)),
                "query_ties": int(np.count_nonzero(deltas == 0)),
                "query_losses": int(np.count_nonzero(deltas < 0)),
            }
        results.append({"comparison": name, "system_a": system_a, "system_b": system_b, "metrics": metrics_output})
    for metric in METRIC_NAMES:
        ordered = sorted(results, key=lambda row: row["metrics"][metric]["permutation_p"])
        running = 0.0
        for index, row in enumerate(ordered):
            running = max(running, min(1.0, (len(results) - index) * row["metrics"][metric]["permutation_p"]))
            row["metrics"][metric]["holm_adjusted_p"] = running
    return {"comparisons": results}


def _write_paired_csv(output: Path, statistics_document: dict) -> None:
    with (output / "paired_effects_corrected_50.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["comparison", "metric", "delta_pp", "ci_low_pp", "ci_high_pp", "raw_p", "holm_p", "exploratory"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for comparison in statistics_document["comparisons"]:
            for metric in METRIC_NAMES:
                row = comparison["metrics"][metric]
                writer.writerow(
                    {
                        "comparison": LABELS[comparison["comparison"]],
                        "metric": metric,
                        "delta_pp": row["mean_delta"] * 100,
                        "ci_low_pp": row["bootstrap_95_ci"][0] * 100,
                        "ci_high_pp": row["bootstrap_95_ci"][1] * 100,
                        "raw_p": row["permutation_p"],
                        "holm_p": row["holm_adjusted_p"],
                        "exploratory": "true",
                    }
                )


def _rrf_controls(predictions: dict, relevance: dict, groups: list[str]) -> dict:
    rows = []
    for group_id in groups:
        for seed in (0, 1, 2):
            mugi = predictions[seed, "MuGI", group_id]["candidate_ids"]
            dense = predictions[seed, "MuGI-Dense-Jina", group_id]["candidate_ids"]
            hybrid = predictions[seed, "MuGI-Hybrid-RRF", group_id]["candidate_ids"]
            if reciprocal_rank_fusion([mugi, dense], k=60, limit=60) != hybrid:
                raise Audit50Error(f"Saved Hybrid does not reproduce RRF at {group_id}/seed{seed}")
            mugi_set, dense_set, hybrid_set = set(mugi), set(dense), set(hybrid)
            union = mugi_set | dense_set
            positive = set(relevance[group_id])
            rows.append(
                {
                    "base_seed": seed,
                    "group_id": group_id,
                    "intersection_size": len(mugi_set & dense_set),
                    "union_size": len(union),
                    "jaccard": len(mugi_set & dense_set) / len(union),
                    "union_recall": len(positive & union) / len(positive),
                    "hybrid_recall": len(positive & hybrid_set) / len(positive),
                    "top30_recall": len(positive & set(top30_plus_top30(mugi, dense))) / len(positive),
                    "round_robin_recall": len(positive & set(round_robin_mugi_first(mugi, dense))) / len(positive),
                    "top30_size": len(top30_plus_top30(mugi, dense)),
                    "round_robin_size": len(round_robin_mugi_first(mugi, dense)),
                }
            )
    summaries = {}
    for name in ("hybrid_recall", "top30_recall", "round_robin_recall"):
        summaries[name] = {
            str(seed): _mean(row[name] for row in rows if row["base_seed"] == seed)
            for seed in (0, 1, 2)
        }
    for name in ("intersection_size", "union_size", "jaccard", "union_recall", "top30_size", "round_robin_size"):
        summaries[name] = {
            str(seed): {
                "mean": _mean(row[name] for row in rows if row["base_seed"] == seed),
                "min": min(row[name] for row in rows if row["base_seed"] == seed),
                "max": max(row[name] for row in rows if row["base_seed"] == seed),
            }
            for seed in (0, 1, 2)
        }
    effects = {}
    for control in ("top30_recall", "round_robin_recall"):
        deltas = []
        for group_id in groups:
            deltas.append(
                _mean(
                    next(row for row in rows if row["group_id"] == group_id and row["base_seed"] == seed)["hybrid_recall"]
                    - next(row for row in rows if row["group_id"] == group_id and row["base_seed"] == seed)[control]
                    for seed in (0, 1, 2)
                )
            )
        effects[control] = {
            "mean_delta": _mean(deltas),
            "query_wins": sum(delta > 0 for delta in deltas),
            "query_ties": sum(delta == 0 for delta in deltas),
            "query_losses": sum(delta < 0 for delta in deltas),
        }
    return {
        "schema_version": 1,
        "analysis_type": f"exploratory corrected-qrels controls on the same {len(groups)} groups; pre-reranker candidates; no new retrieval/reranker calls",
        "groups": len(groups),
        "per_seed": summaries,
        "aggregate": {key: _distribution(value.values()) for key, value in summaries.items() if key in {"hybrid_recall", "top30_recall", "round_robin_recall"}},
        "hybrid_minus_control": effects,
        "per_query": rows,
        "added_positive_pool_provenance": "computed separately in validation_report from old LLM qrels versus expert additions",
    }


def _added_positive_coverage(audit: dict, llm: dict, predictions: dict, groups: list[str]) -> dict:
    added = [
        row for row in audit.values()
        if row["group_id"] in groups
        and llm[row["pair_id"]]["old_llm_relevance"] == 0
        and row["expert_relevance"] > 0
    ]
    result = {}
    for seed in (0, 1, 2):
        counts = Counter()
        for row in added:
            group_id = row["group_id"]
            chunk_id = row["chunk_id"]
            mugi = set(predictions[seed, "MuGI", group_id]["candidate_ids"])
            dense = set(predictions[seed, "MuGI-Dense-Jina", group_id]["candidate_ids"])
            hybrid = set(predictions[seed, "MuGI-Hybrid-RRF", group_id]["candidate_ids"])
            counts["mugi"] += chunk_id in mugi
            counts["dense"] += chunk_id in dense
            counts["either"] += chunk_id in mugi or chunk_id in dense
            counts["both"] += chunk_id in mugi and chunk_id in dense
            counts["neither"] += chunk_id not in mugi and chunk_id not in dense
            counts["hybrid"] += chunk_id in hybrid
        result[str(seed)] = {
            "added_positive_pairs": len(added),
            "counts": dict(counts),
            "fractions": {name: value / len(added) for name, value in counts.items()},
        }
    return result


def _sign(value: float) -> int:
    return (value > 0) - (value < 0)


def _write_conclusions(
    output: Path,
    old50: dict,
    old: dict,
    corrected: dict,
    consistency: dict,
    paired: dict,
    controls: dict,
    warnings: list,
    old_effects: dict,
) -> None:
    lines = [
        "# Выводы по аудиту 50 групп",
        "",
        "Основное сравнение выполнено на одних и тех же 49 группах и тех же `final_chunks`: old49 против corrected49. Дополнительно отдельно сохранены old50 и old49. Статистика является **исследовательской**, а не независимым подтверждающим тестом. Результаты на 544 группах используются только как внешний контекст и не смешиваются с этой подвыборкой.",
        "",
        "## 1. Состав аудита",
        "",
        f"- Проверено групп: {consistency['group_count']}; в scoring включено: {corrected['query_groups']}; пар: {consistency['pair_count']}; warnings: {len(warnings)}.",
        f"- Одна группа исключена как `confirmed_no_gt`: {corrected['audit_scope']['confirmed_no_gt'][0]['group_id']}. Причина: {corrected['audit_scope']['confirmed_no_gt'][0]['reason']} Нулевые Recall/nDCG ей не присваивались.",
        f"- removed_positive: {consistency['change_counts']['removed_positive']}; added_positive: {consistency['change_counts']['added_positive']}; level_changed: {consistency['change_counts']['level_changed']}; unchanged: {consistency['change_counts']['unchanged']}.",
        "",
        "## 2. Согласованность старой и экспертной разметки",
        "",
        f"- Точное совпадение уровней 0/1/2: {consistency['exact_grade_agreement']:.4%}.",
        f"- Бинарная согласованность: {consistency['binary_agreement']:.4%}.",
        f"- Подтверждение старых положительных qrels: {consistency['old_positive_confirmation']:.4%}.",
        f"- Доля новых положительных среди кандидатов со старой оценкой 0: {consistency['added_positive_share_of_old_zero']:.4%}.",
        "",
        "## 3. Метрики до и после исправления",
        "",
        "| System | R60 old→corrected | R10 old→corrected | nDCG@10 old→corrected | Hit@10 old→corrected |",
        "|---|---:|---:|---:|---:|",
    ]
    for system in PRIMARY_FULL_SYSTEM_NAMES:
        cells = []
        for metric in METRIC_NAMES:
            cells.append(
                f"{_aggregate_value(old['systems'][system], metric):.4f}→{_aggregate_value(corrected['systems'][system], metric):.4f}"
            )
        lines.append(f"| {system} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Основная таблица выше сравнивает только old49 и corrected49. Дополнительный контекст old50 против old49 по Recall@60:",
            "",
            "| System | R60 old50 | R60 old49 |",
            "|---|---:|---:|",
        ]
    )
    for system in PRIMARY_FULL_SYSTEM_NAMES:
        lines.append(
            f"| {system} | {_aggregate_value(old50['systems'][system], 'Final_Recall@60'):.4f} "
            f"| {_aggregate_value(old['systems'][system], 'Final_Recall@60'):.4f} |"
        )
    lines.extend(
        [
            "",
            "Полные per-seed значения и seed SD находятся в `metrics_old_50.json`, `metrics_old_49.json`, `metrics_corrected_50.json` и `metrics_comparison_50.csv`.",
            "",
            "## 4. Проверка основных выводов",
            "",
            "| Сравнение (A−B), Recall@60 | Δ old49, п.п. | Δ corrected49, п.п. | 95% CI corrected, п.п. | Holm p (exploratory) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for comparison in paired["comparisons"]:
        name = comparison["comparison"]
        metric = comparison["metrics"]["Final_Recall@60"]
        lines.append(
            f"| {LABELS[name]} | {old_effects[name]['Final_Recall@60']*100:.4f} | {metric['mean_delta']*100:.4f} | [{metric['bootstrap_95_ci'][0]*100:.4f}, {metric['bootstrap_95_ci'][1]*100:.4f}] | {metric['holm_adjusted_p']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Знаки эффектов dense-интеграций, Hybrid/B1W и ADORE/B1W можно проверить непосредственно по таблице; Holm p не является confirmatory выводом из-за n=49 и post-hoc подвыборки.",
            "",
            "### RRF controls на исправленных qrels",
            "",
            "| Control | R@60 corrected | Hybrid−control, п.п. | W/T/L |",
            "|---|---:|---:|---:|",
        ]
    )
    for control, label in (("top30_recall", "Top30+Top30"), ("round_robin_recall", "Round-robin")):
        effect = controls["hybrid_minus_control"][control]
        lines.append(
            f"| {label} | {controls['aggregate'][control]['mean']:.4f} | {effect['mean_delta']*100:.4f} | {effect['query_wins']}/{effect['query_ties']}/{effect['query_losses']} |"
        )
    hybrid_mean = controls["aggregate"]["hybrid_recall"]["mean"]
    lines.append(f"| MuGI-Hybrid-RRF | {hybrid_mean:.4f} | — | — |")
    lines.extend(
        [
            "",
            "## 5. Итог",
            "",
        ]
    )
    signs = {
        comparison["comparison"]: _sign(comparison["metrics"]["Final_Recall@60"]["mean_delta"])
        for comparison in paired["comparisons"]
    }
    flips = [
        name for name, _, _ in COMPARISONS
        if _sign(old_effects[name]["Final_Recall@60"]) != signs[name]
    ]
    if not flips:
        outcome = "Направления всех семи эффектов Recall@60 совпали между старой и исправленной разметкой на одних и тех же 49 группах."
    else:
        outcome = "Направления эффектов изменились для: " + ", ".join(LABELS[name] for name in flips) + "."
    lines.append(outcome)
    lines.append("")
    lines.append("Это ограниченный пост-хoc аудит 50 групп и ограниченного пула кандидатов. Он не создаёт external held-out test и не заменяет полный 544-group анализ. Причиной любых изменений могут быть добавленные, удалённые и переставленные уровни qrels; causal attribution между этими типами не проводилась.")
    (output / "conclusions_50.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(workbook: Path, repo: Path, output: Path, bootstrap: int, permutations: int, seed: int) -> None:
    repo = repo.resolve()
    workbook = workbook.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.mkdir(parents=True)
    source_hashes = {
        "workbook": file_sha256(workbook),
        "questions": file_sha256(repo / "var/benchmark/final/questions.jsonl"),
        "coverage": file_sha256(repo / "var/benchmark/final/coverage.jsonl"),
        "qrels": file_sha256(repo / "var/benchmark/final/qrels.jsonl"),
    }
    config, group_map, workbook_document = _load_inputs(repo, workbook)
    audit, llm, corrected_relevance, warnings, zero_positive = _validate_workbook(repo, workbook, workbook_document, group_map)
    unresolved_zero_positive = [
        row for row in zero_positive if row["group_id"] not in CONFIRMED_NO_GT
    ]
    if unresolved_zero_positive:
        write_jsonl(output / "zero_positive_review.jsonl", unresolved_zero_positive)
        write_json(
            output / "validation_report.json",
            {
                "schema_version": 1,
                "status": "blocked_zero_positive_groups",
                "workbook": workbook.name,
                "source_sha256": source_hashes,
                "groups": len(corrected_relevance),
                "pairs": len(audit),
                "warnings": warnings,
                "warning_count": len(warnings),
                "zero_positive_groups": len(unresolved_zero_positive),
                "zero_positive_review": "zero_positive_review.jsonl",
                "old_qrels_match_frozen_union_on_all_50_groups": True,
                "predictions_check_started": False,
                "old_scorer_reproduction_started": False,
                "corrected_aggregation_started": False,
                "new_llm_calls": 0,
                "new_retrieval_runs": 0,
                "new_reranker_calls": 0,
                "required_action": "Author review is required: supply at least one positive corrected qrel for each listed group or explicitly revise the audit scope. No zero Recall or silent exclusion is allowed.",
            },
        )
        raise Audit50Error(f"Groups without corrected positive qrels: {len(unresolved_zero_positive)}")
    confirmed_no_gt = []
    for row in zero_positive:
        decision = CONFIRMED_NO_GT[row["group_id"]]
        if row["pair_ids"] != decision["pair_ids"]:
            raise Audit50Error(f"Confirmed no-GT pair set mismatch: {row['group_id']}")
        confirmed_no_gt.append({**row, **decision})
    if confirmed_no_gt:
        write_jsonl(output / "zero_positive_review.jsonl", confirmed_no_gt)
    selected_groups = sorted(corrected_relevance)
    scoring_groups = [
        group_id for group_id in selected_groups if group_id not in CONFIRMED_NO_GT
    ]
    if not scoring_groups or len(selected_groups) - len(scoring_groups) != len(confirmed_no_gt):
        raise Audit50Error("No-GT exclusion does not reconcile with the confirmed decisions")
    old_relevance = {group_id: group_map[group_id]["old_relevance"] for group_id in selected_groups}
    consistency = _write_annotations(output, audit, llm)
    predictions = _load_predictions(repo, selected_groups, group_map)
    prediction_hashes = {
        row["predictions_path"]: row["run_sha256"] for row in predictions.values()
    }
    scoring_predictions = {
        key: row for key, row in predictions.items() if key[2] in scoring_groups
    }
    old50_document, _, old50_error, old50_checks = _metrics_document(
        predictions, old_relevance, selected_groups
    )
    old_document, old_rows, old_error, old_checks = _metrics_document(
        scoring_predictions, old_relevance, scoring_groups
    )
    write_json(
        output / "validation_report.json",
        {
            "schema_version": 1,
            "status": "old50_and_old49_scorer_reproduced",
            "groups_checked": len(selected_groups),
            "scoring_groups": len(scoring_groups),
            "confirmed_no_gt": confirmed_no_gt,
            "pairs": consistency["pair_count"],
            "warning_count": len(warnings),
            "warnings": warnings,
            "old_qrels_match_frozen_union_on_all_50_groups": True,
            "old50_scorer_reproduction": {
                "independent_metric_checks": old50_checks,
                "max_absolute_error": old50_error,
                "passed": old50_error <= 1e-12,
            },
            "old49_scorer_reproduction": {
                "independent_metric_checks": old_checks,
                "max_absolute_error": old_error,
                "passed": old_error <= 1e-12,
            },
        },
    )
    if max(old50_error, old_error) > 1e-12:
        raise Audit50Error(f"Old independent scorer mismatch: {old_error}")
    corrected_document, corrected_rows, corrected_error, corrected_checks = _metrics_document(
        scoring_predictions, corrected_relevance, scoring_groups
    )
    if max(old50_error, old_error, corrected_error) > 1e-12:
        raise Audit50Error(
            f"Independent scorer mismatch: old50={old50_error}, old49={old_error}, corrected49={corrected_error}"
        )
    write_json(output / "metrics_old_50.json", old50_document)
    write_json(output / "metrics_old_49.json", old_document)
    corrected_document["audit_scope"] = {
        "groups_checked": len(selected_groups),
        "scoring_groups": len(scoring_groups),
        "confirmed_no_gt": confirmed_no_gt,
        "main_comparison": "old49 versus corrected49",
    }
    write_json(output / "metrics_corrected_50.json", corrected_document)
    _write_comparison_csv(output, old_document, corrected_document)
    deterministic_rows = [row for row in corrected_rows if row["system"] == "B1W"]
    stochastic_rows = [row for row in corrected_rows if row["system"] in STOCHASTIC]
    paired_rows = add_deterministic_baseline_rows(stochastic_rows, deterministic_rows)
    old_paired_rows = add_deterministic_baseline_rows(
        [row for row in old_rows if row["system"] in STOCHASTIC],
        [row for row in old_rows if row["system"] == "B1W"],
    )
    old_effects = _mean_effects(old_paired_rows)
    paired = _paired_statistics(paired_rows, seed, bootstrap, permutations)
    paired["old49_mean_effects"] = old_effects
    paired["protocol"] = {
        "query_groups": len(scoring_groups),
        "groups_checked": len(selected_groups),
        "confirmed_no_gt": confirmed_no_gt,
        "seeds": [0, 1, 2],
        "bootstrap_samples": bootstrap,
        "permutation_samples": permutations,
        "random_seed": seed,
        "exploratory": True,
    }
    write_json(output / "paired_statistics_corrected_50.json", paired)
    _write_paired_csv(output, paired)
    controls = _rrf_controls(scoring_predictions, corrected_relevance, scoring_groups)
    write_json(output / "rrf_controls_corrected_50.json", controls)
    added_coverage = _added_positive_coverage(audit, llm, predictions, scoring_groups)
    consistency["added_positive_pool_coverage"] = added_coverage
    for run_dir, digest in prediction_hashes.items():
        if file_sha256(repo / run_dir) != digest:
            raise Audit50Error(f"Source predictions changed during analysis: {run_dir}")
    frozen_paths = {
        "workbook": workbook,
        "questions": repo / "var/benchmark/final/questions.jsonl",
        "coverage": repo / "var/benchmark/final/coverage.jsonl",
        "qrels": repo / "var/benchmark/final/qrels.jsonl",
    }
    for name, path in frozen_paths.items():
        if file_sha256(path) != source_hashes[name]:
            raise Audit50Error(f"Frozen input changed during analysis: {name}")
    validation = {
        "schema_version": 1,
        "status": "passed_with_confirmed_no_gt_exclusion",
        "workbook": workbook.name,
        "source_sha256": source_hashes,
        "prediction_sha256": prediction_hashes,
        "source_hashes_unchanged": True,
        "groups_checked": len(selected_groups),
        "scoring_groups": len(scoring_groups),
        "confirmed_no_gt": confirmed_no_gt,
        "main_comparison": "old49 versus corrected49",
        "pairs": consistency["pair_count"],
        "warnings": warnings,
        "warning_count": len(warnings),
        "zero_positive_groups": len(confirmed_no_gt),
        "zero_positive_resolution": "confirmed_no_gt; excluded only from corrected49 scoring and old49/corrected49 comparisons, never assigned zero Recall/nDCG",
        "duplicate_pair_ids": 0,
        "duplicate_group_chunk_pairs": 0,
        "old_qrels_match_frozen_union_on_all_50_groups": True,
        "predictions_complete_for_13_systems_and_50_groups": True,
        "old50_scorer_reproduction": {
            "independent_metric_checks": old50_checks,
            "max_absolute_error": old50_error,
            "passed": old50_error <= 1e-12,
        },
        "old49_scorer_reproduction": {
            "independent_metric_checks": old_checks,
            "max_absolute_error": old_error,
            "passed": old_error <= 1e-12,
        },
        "corrected_scorer_check": {
            "independent_metric_checks": corrected_checks,
            "max_absolute_error": corrected_error,
            "passed": corrected_error <= 1e-12,
        },
        "consistency": consistency,
        "new_llm_calls": 0,
        "new_retrieval_runs": 0,
        "new_reranker_calls": 0,
        "latency_or_call_values_changed": False,
    }
    write_json(output / "validation_report.json", validation)
    _write_conclusions(
        output,
        old50_document,
        old_document,
        corrected_document,
        consistency,
        paired,
        controls,
        warnings,
        old_effects,
    )
    files = sorted(path for path in output.iterdir() if path.is_file() and path.name != "SHA256SUMS")
    checksums = "".join(f"{file_sha256(path)}  {path.name}\n" for path in files)
    (output / "SHA256SUMS").write_text(checksums, encoding="utf-8")
    print(json.dumps({"status": "passed", "validation_report": str(output / "validation_report.json"), "old50_scorer_max_error": old50_error, "old49_scorer_max_error": old_error, "scoring_groups": len(scoring_groups), "output": str(output)}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", required=True)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    if args.bootstrap < 1 or args.permutations < 1:
        raise ValueError("Bootstrap and permutations must be positive")
    run(Path(args.workbook), Path(args.repo), Path(args.output), args.bootstrap, args.permutations, args.seed)


if __name__ == "__main__":
    main()
