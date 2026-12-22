from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from retrieval_eval.config import EvalConfig, load_config
from retrieval_eval.dataset import load_benchmark, normalize_query
from retrieval_eval.io import file_sha256, read_jsonl, write_json, write_jsonl
from retrieval_eval.metrics import score_ranking
from retrieval_eval.runner import METRIC_NAMES, _system_summary
from retrieval_eval.types import QueryGroup


def legacy_normalize_query(text: str) -> str:
    return re.sub(r"[^a-zа-яё0-9]+", " ", text.casefold()).strip()


def build_legacy_groups(config: EvalConfig) -> list[dict]:
    current = load_benchmark(config)
    current_by_id = {group.group_id: group for group in current.groups}
    questions = read_jsonl(config.questions_path)
    coverage = {row["question_id"]: row for row in read_jsonl(config.coverage_path)}
    grouped = {}
    for question in questions:
        question_id = question["question_id"]
        if coverage[question_id].get("question_status") != "answerable":
            continue
        key = legacy_normalize_query(question["query"])
        grouped.setdefault(key, []).append(question)
    raw_qrels = {}
    for row in read_jsonl(config.qrels_path):
        if row["relevance"] > 0:
            raw_qrels.setdefault(row["question_id"], {})[row["chunk_id"]] = max(
                raw_qrels.get(row["question_id"], {}).get(row["chunk_id"], 0),
                row["relevance"],
            )
    legacy = []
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
        legacy.append(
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
    if len(legacy) != 544:
        raise ValueError(f"Expected 544 legacy answerable groups, got {len(legacy)}")
    split = [item for item in legacy if len(item["current_group_ids"]) > 1]
    if len(split) != 4 or any(len(item["current_group_ids"]) != 2 for item in split):
        raise ValueError("Expected exactly four two-way current-group splits")
    return legacy


def rescore_legacy_run(input_dir: Path, output_dir: Path, legacy: list[dict]) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Legacy scoring directory already exists: {output_dir}")
    source_metrics = json.loads((input_dir / "metrics.json").read_text(encoding="utf-8"))
    source_manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    systems = list(source_metrics["systems"])
    predictions = {
        (row["system"], row["group_id"]): row
        for row in read_jsonl(input_dir / "predictions.jsonl")
    }
    traces = {
        (row["system"], row["group_id"]): row
        for row in read_jsonl(input_dir / "traces.jsonl")
    }
    output_predictions = []
    output_traces = []
    output_per_query = []
    for system in systems:
        summary_rows = []
        for item in legacy:
            group = item["group"]
            representative_id = item["representative_current_group_id"]
            source_prediction = predictions.get((system, representative_id))
            source_trace = traces.get((system, representative_id))
            if source_prediction is None or source_trace is None:
                raise ValueError(f"Missing saved representative for {system}: {representative_id}")
            failure = source_trace["technical_failure"]
            final_ids = [chunk["chunk_id"] for chunk in source_prediction["final_chunks"]]
            metrics = (
                {name: 0.0 for name in METRIC_NAMES}
                if failure is not None
                else score_ranking(final_ids, item["union_relevance"])
            )
            prediction = {
                **source_prediction,
                "group_id": group.group_id,
                "question_ids": list(group.question_ids),
                "query": group.query,
                "system": system,
                "source_current_group_id": representative_id,
                "derived_scoring": "legacy-544-union-qrels",
            }
            trace = {
                **source_trace,
                "group_id": group.group_id,
                "system": system,
                "source_current_group_id": representative_id,
                "derived_scoring": True,
            }
            per_query = {
                "system": system,
                "group_id": group.group_id,
                "question_ids": list(group.question_ids),
                "query": group.query,
                "metrics": metrics,
            }
            output_predictions.append(prediction)
            output_traces.append(trace)
            output_per_query.append(per_query)
            summary_rows.append({**prediction, **trace, "metrics": metrics})
        summary = _system_summary(summary_rows)
        source_metrics["systems"][system] = summary
    evaluation = {
        **source_metrics["evaluation"],
        "query_groups": len(legacy),
        "source_query_groups": source_metrics["evaluation"]["query_groups"],
        "grouping_protocol": "legacy-punctuation-stripped-representative-union-qrels",
    }
    source_metrics["evaluation"] = evaluation
    source_metrics["derived_scoring"] = {
        "new_llm_calls": 0,
        "source_run": str(input_dir),
        "representative_predictions_reused": True,
        "latency_scope": "representative subset only; execution efficiency remains reported for the original 548-group run",
    }
    output_dir.mkdir(parents=True)
    write_jsonl(output_dir / "predictions.jsonl", output_predictions)
    write_jsonl(output_dir / "traces.jsonl", output_traces)
    write_jsonl(output_dir / "per_query_metrics.jsonl", output_per_query)
    write_json(output_dir / "metrics.json", source_metrics)
    (output_dir / "config.yaml").write_bytes((input_dir / "config.yaml").read_bytes())
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "systems": systems,
        "evaluation": {
            **source_manifest["evaluation"],
            "base_seed": source_metrics["evaluation"]["base_seed"],
            "legacy_answerable_groups": len(legacy),
        },
        "derived_from": {
            "run_dir": str(input_dir),
            "manifest_sha256": file_sha256(input_dir / "manifest.json"),
            "metrics_sha256": file_sha256(input_dir / "metrics.json"),
        },
        "grouping": {
            "normalization": "re.sub(r'[^a-zа-яё0-9]+', ' ', text.casefold()).strip()",
            "representative": "first question row within legacy group, matching saved score_retrieval.py",
            "qrels": "per-chunk maximum across all variants",
            "new_llm_calls": 0,
        },
        "input_sha256": source_manifest.get("input_sha256"),
        "runtime": source_manifest.get("runtime"),
    }
    manifest["artifact_sha256"] = {
        name: file_sha256(output_dir / name)
        for name in ("predictions.jsonl", "traces.jsonl", "per_query_metrics.jsonl", "metrics.json", "config.yaml")
    }
    write_json(output_dir / "manifest.json", manifest)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    config, _ = load_config(args.config)
    legacy = build_legacy_groups(config)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(
        output_root / "legacy_groups.json",
        [
            {
                "legacy_group_id": item["group"].group_id,
                "representative_query": item["group"].query,
                "question_ids": list(item["group"].question_ids),
                "representative_current_group_id": item["representative_current_group_id"],
                "current_group_ids": item["current_group_ids"],
                "qrels_equal_across_current_groups": item["qrels_equal_across_current_groups"],
                "current_qrel_counts": item["current_qrel_counts"],
                "union_qrels_count": len(item["union_relevance"]),
            }
            for item in legacy
        ],
    )
    for value in args.input:
        input_dir = Path(value)
        output = rescore_legacy_run(input_dir, output_root / input_dir.name, legacy)
        print(json.dumps({"input": str(input_dir), "legacy_output": str(output)}))


if __name__ == "__main__":
    main()
