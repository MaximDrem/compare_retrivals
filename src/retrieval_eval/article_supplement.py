from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from common.chunk_store import ChunkDatabase
from retrieval_eval.config import load_config
from retrieval_eval.dataset import normalize_query
from retrieval_eval.io import corpus_sha256, file_sha256, read_jsonl, write_json, write_jsonl
from retrieval_eval.full_protocol import STOCHASTIC_SYSTEMS as SOURCE_STOCHASTIC_SYSTEMS
from retrieval_eval.deduplicated_scoring import (
    build_deduplicated_groups,
    deduplicate_query,
    score_deduplicated_run,
)
from retrieval_eval.metrics import score_ranking
from retrieval_eval.paired_statistics import (
    COMPARISONS,
    add_deterministic_baseline_rows,
    compute_paired_statistics,
)
from retrieval_eval.runner import METRIC_NAMES, PRIMARY_FULL_SYSTEM_NAMES
from retrieval_eval.systems import reciprocal_rank_fusion


SEEDS = (0, 1, 2)
RRF_GRID = (0, 10, 20, 40, 60, 80, 100)
PRIMARY_RRF_K = 60
RRF_POOL_CONTROLS = ("top30_plus_top30", "round_robin_mugi_first")
GROUP_COUNT = 548
DEDUPLICATED_GROUP_COUNT = 544
DETERMINISTIC_SYSTEMS = ("BM25", "BM25+RM3", "Dense-Jina", "B1W")
STOCHASTIC_SYSTEMS = tuple(name for name in PRIMARY_FULL_SYSTEM_NAMES if name not in DETERMINISTIC_SYSTEMS)
ANALYSIS_RELATIVE = Path(
    "var/benchmark/final/evaluation/retrieval/full_primary_np3_mtp2_retry2_analysis"
)
DEDUPLICATED_REPORT_NAME = "deduplicated544_metrics_latency.json"
BENCHMARK_RELATIVE = Path("var/benchmark/final")


class RerankerInvariantError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunPair:
    label: str
    seed: int
    stochastic: bool
    raw_dir: Path


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _record(root: Path, path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact is missing: {path}")
    return {
        "path": _relative(root, path),
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _close(actual: float, expected: float, label: str, tolerance: float = 1e-12) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance):
        raise RuntimeError(f"Metric mismatch for {label}: {actual} != {expected}")


def _mean(values: Iterable[float]) -> float:
    rows = list(values)
    if not rows:
        raise ValueError("Cannot average an empty sequence")
    return math.fsum(rows) / len(rows)


def _mean_min_max(values: Iterable[float]) -> dict:
    rows = list(values)
    if not rows:
        raise ValueError("Cannot summarize an empty sequence")
    return {"mean": _mean(rows), "min": min(rows), "max": max(rows)}


def _distribution(values: Iterable[float]) -> dict:
    rows = list(values)
    if not rows:
        raise ValueError("Cannot summarize an empty sequence")
    return {"mean": _mean(rows), "min": min(rows), "max": max(rows)}


def _git_commit(root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _protected_paths(root: Path) -> list[Path]:
    paths = [
        root / "configs/retrieval_eval.yaml",
        root / "var/data/chunks.pkl",
        root / "var/data/faiss_index",
        root / "var/data/faiss_index.meta.json",
        root / "var/data/bm25_index.pkl",
        root / "var/data/validation.json",
        root / "src/indexing/chunker.py",
        root / "src/indexing/faiss_indexer.py",
        root / "src/common/models.py",
        root / "src/common/chunk_store.py",
        root / "src/retrieval_eval/dataset.py",
        root / "src/retrieval_eval/deduplicated_scoring.py",
        root / "src/retrieval_eval/metrics.py",
        root / "src/retrieval_eval/reranker.py",
        root / "src/retrieval_eval/runner.py",
        root / "src/retrieval_eval/systems.py",
        root / "src/retrieval_eval/paired_statistics.py",
        root / "src/retrieval_eval/seed_aggregate.py",
    ]
    paths.extend(
        root / BENCHMARK_RELATIVE / name
        for name in (
            "questions.jsonl",
            "coverage.jsonl",
            "qrels.jsonl",
            "evidence.jsonl",
            "unresolved.jsonl",
            "validation.json",
            "manifest.json",
        )
    )
    paths.extend(sorted((root / "var/data/lucene_russian").rglob("*")))
    paths.extend(sorted((root / "НПА для НИР").iterdir()))
    paths.extend(sorted((root / "var/markdown_output_clean").glob("*.md")))
    paths.append(Path(__file__).resolve())
    paths.append(root / "src/retrieval_eval/article_supplement_report.py")
    return sorted({path for path in paths if path.is_file()})


def write_input_integrity(root: Path, output: Path) -> dict:
    benchmark = _read_json(root / BENCHMARK_RELATIVE / "manifest.json")
    inputs = {
        "questions": root / BENCHMARK_RELATIVE / "questions.jsonl",
        "coverage": root / BENCHMARK_RELATIVE / "coverage.jsonl",
        "qrels": root / BENCHMARK_RELATIVE / "qrels.jsonl",
        "evidence": root / BENCHMARK_RELATIVE / "evidence.jsonl",
    }
    actual = {name: file_sha256(path) for name, path in inputs.items()}
    for name, digest in actual.items():
        expected = benchmark.get(f"{name}_sha256")
        if digest != expected:
            raise RuntimeError(f"Frozen {name} hash mismatch: expected {expected}, got {digest}")
    result = {
        "schema_version": 1,
        "captured_before_derived_analysis": True,
        "git_commit": _git_commit(root),
        "primary_protocol": "544 answerable deduplicated punctuation-stripped query groups; stochastic base seeds 0/1/2",
        "analysis_type": "offline rescoring and diagnostics of saved artifacts; not a new independent experiment",
        "new_llm_calls": 0,
        "new_full_retrieval_runs": 0,
        "new_adore_runs": 0,
        "input_sha256": actual,
        "benchmark_manifest_sha256": file_sha256(root / BENCHMARK_RELATIVE / "manifest.json"),
        "protected_files": [_record(root, path) for path in _protected_paths(root)],
    }
    write_json(output / "input_integrity.json", result)
    return result


def _validate_artifact_hashes(root: Path, run_dir: Path, manifest: dict) -> dict:
    artifacts = {}
    for name, expected in manifest.get("artifact_sha256", {}).items():
        record = _record(root, run_dir / name)
        if record["sha256"] != expected:
            raise RuntimeError(f"Artifact hash mismatch: {run_dir.name}/{name}")
        artifacts[name] = record
    manifest_record = _record(root, run_dir / "manifest.json")
    if "config_sha256" in manifest:
        config_hash = file_sha256(run_dir / "config.yaml")
        if config_hash != manifest["config_sha256"]:
            raise RuntimeError(f"Config hash mismatch: {run_dir.name}")
    return {"manifest": manifest_record, "artifacts": artifacts}


def discover_run_lineage(
    root: Path,
    output: Path,
    report: dict,
    report_path: Path,
) -> tuple[list[RunPair], dict]:
    source_records = report.get("source_runs", {})
    deterministic = next(
        record for record in source_records.values()
        if set(record["systems"]) == set(DETERMINISTIC_SYSTEMS)
    )
    stochastic = sorted(
        (
            record for record in source_records.values()
            if set(record["systems"]) == set(STOCHASTIC_SYSTEMS)
        ),
        key=lambda record: record["base_seed"],
    )
    if len(stochastic) != 3 or [record["base_seed"] for record in stochastic] != [0, 1, 2]:
        raise RuntimeError("Expected exactly three stochastic source runs with seeds 0/1/2")
    entries = [("deterministic", deterministic, False)]
    entries.extend((f"seed{record['base_seed']}", record, True) for record in stochastic)
    pairs = []
    run_records = {}
    component_records = {}
    for label, source_record, is_stochastic in entries:
        raw_dir = root / source_record["path"]
        raw_manifest = _read_json(raw_dir / "manifest.json")
        raw_metrics = _read_json(raw_dir / "metrics.json")
        seed = raw_manifest.get("evaluation", {}).get("base_seed")
        if seed != source_record["base_seed"] or raw_metrics["evaluation"].get("query_groups") != GROUP_COUNT:
            raise RuntimeError(f"Invalid raw seed/group scope for {raw_dir.name}")
        expected_systems = STOCHASTIC_SYSTEMS if is_stochastic else DETERMINISTIC_SYSTEMS
        if set(raw_manifest.get("systems", ())) != set(expected_systems):
            raise RuntimeError(f"Unexpected systems in {raw_dir.name}")
        validated = _validate_artifact_hashes(root, raw_dir, raw_manifest)
        for name, digest in source_record["artifact_sha256"].items():
            actual = validated["manifest"]["sha256"] if name == "manifest.json" else validated["artifacts"][name]["sha256"]
            if digest != actual:
                raise RuntimeError(f"Deduplicated report hash mismatch for {raw_dir.name}/{name}")
        raw_record = {
            "run_id": raw_dir.name,
            "path": _relative(root, raw_dir),
            "role": "accepted primary full run",
            "base_seed": seed,
            "stochastic": is_stochastic,
            "systems": list(expected_systems),
            "source_query_groups": GROUP_COUNT,
            "input_sha256": raw_manifest.get("input_sha256"),
            "config_sha256": raw_manifest.get("config_sha256"),
            **validated,
        }
        run_records[f"raw__{raw_dir.name}"] = raw_record
        if raw_manifest.get("composite"):
            composite = raw_manifest["composite"]
            for role, key in (("strict seed0 base", "base_run"), ("ADORE retry2 replacement", "adore_run")):
                component_dir = Path(composite[key])
                if not component_dir.is_absolute():
                    component_dir = root / component_dir
                component_dir = component_dir.resolve()
                component_manifest = _read_json(component_dir / "manifest.json")
                if component_manifest.get("input_sha256") != raw_manifest.get("input_sha256"):
                    raise RuntimeError(f"Composite component input mismatch: {component_dir.name}")
                expected_hash = composite["base_manifest_sha256" if key == "base_run" else "adore_manifest_sha256"]
                if file_sha256(component_dir / "manifest.json") != expected_hash:
                    raise RuntimeError(f"Composite component manifest mismatch: {component_dir.name}")
                component_records[component_dir.name] = {
                    "run_id": component_dir.name,
                    "path": _relative(root, component_dir),
                    "role": role,
                    "base_seed": 0,
                    "systems": component_manifest.get("systems"),
                    "included_in_primary_scoring": key == "adore_run",
                    **_validate_artifact_hashes(root, component_dir, component_manifest),
                }
        pairs.append(RunPair(label, seed, is_stochastic, raw_dir))
    expected_inputs = dict(run_records[f"raw__{pairs[0].raw_dir.name}"]["input_sha256"])
    actual_inputs = {
        "chunks": file_sha256(root / "var/data/chunks.pkl"),
        "faiss_index": file_sha256(root / "var/data/faiss_index"),
        "faiss_meta": file_sha256(root / "var/data/faiss_index.meta.json"),
        "questions": file_sha256(root / BENCHMARK_RELATIVE / "questions.jsonl"),
        "coverage": file_sha256(root / BENCHMARK_RELATIVE / "coverage.jsonl"),
        "qrels": file_sha256(root / BENCHMARK_RELATIVE / "qrels.jsonl"),
        "benchmark_manifest": file_sha256(root / BENCHMARK_RELATIVE / "manifest.json"),
    }
    if expected_inputs != actual_inputs:
        raise RuntimeError("Primary run inputs do not match the actual frozen benchmark/corpus/index hashes")
    for record in run_records.values():
        if record["input_sha256"] != expected_inputs:
            raise RuntimeError(f"Benchmark input hashes differ in {record['run_id']}")
    original = root / ANALYSIS_RELATIVE
    analysis_artifact_paths = [
        original / "article_analysis.md",
        original / "benchmark_integrity.json",
        original / "adore_retry_analysis.json",
        original / "smoke_full_comparison.json",
        original / "efficiency/efficiency.json",
    ]
    report_record = _record(root, report_path)
    source_manifest = {
        "schema_version": 1,
        "git_commit": _git_commit(root),
        "primary_analysis": _relative(root, report_path),
        "primary_analysis_sha256": report_record["sha256"],
        "protocol_manifest": report_record,
        "full_metrics": report_record,
        "run_lineage": run_records,
        "composite_components": component_records,
        "analysis_artifacts": {
            _relative(root, path): _record(root, path)
            for path in analysis_artifact_paths
        },
        "raw_artifacts_in_public_package": False,
        "notes": [
            "Only original 548-group runs are used as retrieval evidence; no scoring run directories exist.",
            "The 544-group report is a single derived JSON with representative metrics and latency.",
            "Accepted seed0 is a disclosed ADORE-retry2 composite; the strict component is retained for sensitivity only.",
        ],
    }
    write_json(output / "source_artifact_manifest.json", source_manifest)
    return pairs, source_manifest


def _index_run(run_dir: Path, systems: Sequence[str], group_count: int) -> tuple[dict, dict, dict]:
    predictions_rows = read_jsonl(run_dir / "predictions.jsonl")
    trace_rows = read_jsonl(run_dir / "traces.jsonl")
    per_query_rows = read_jsonl(run_dir / "per_query_metrics.jsonl")
    expected_count = len(systems) * group_count
    if not len(predictions_rows) == len(trace_rows) == len(per_query_rows) == expected_count:
        raise RuntimeError(f"Missing rows in {run_dir.name}")
    predictions = {}
    traces = {}
    per_query = {}
    for target, rows, kind in (
        (predictions, predictions_rows, "prediction"),
        (traces, trace_rows, "trace"),
        (per_query, per_query_rows, "per-query metric"),
    ):
        for row in rows:
            key = (row.get("system"), row.get("group_id"))
            if key[0] not in systems or not isinstance(key[1], str):
                raise RuntimeError(f"Foreign {kind} identity in {run_dir.name}: {key}")
            if key in target:
                raise RuntimeError(f"Duplicate {kind} identity in {run_dir.name}: {key}")
            target[key] = row
    if set(predictions) != set(traces) or set(predictions) != set(per_query):
        raise RuntimeError(f"Prediction/trace/metric identities differ in {run_dir.name}")
    for system in systems:
        groups = {group for name, group in predictions if name == system}
        if len(groups) != group_count:
            raise RuntimeError(f"Missing groups for {system} in {run_dir.name}")
    return predictions, traces, per_query


def _final_ids(prediction: dict) -> list[str]:
    final = prediction.get("final_chunks")
    if not isinstance(final, list):
        raise RuntimeError("Missing final_chunks")
    result = []
    for expected_rank, chunk in enumerate(final, 1):
        if chunk.get("rank") != expected_rank or not isinstance(chunk.get("chunk_id"), str):
            raise RuntimeError("Invalid final chunk ranking")
        result.append(chunk["chunk_id"])
    return result


def _validate_predictions(predictions: dict, traces: dict, require_success: bool) -> None:
    for key, prediction in predictions.items():
        candidates = prediction.get("candidate_chunk_ids")
        if not isinstance(candidates, list) or len(candidates) > 60:
            raise RuntimeError(f"Missing or oversized candidate_chunk_ids at {key}")
        if any(not isinstance(value, str) or not value for value in candidates):
            raise RuntimeError(f"Invalid candidate ID at {key}")
        if len(candidates) != len(set(candidates)):
            raise RuntimeError(f"Duplicate candidate IDs at {key}")
        final = _final_ids(prediction)
        if len(final) != len(set(final)) or not set(final) <= set(candidates):
            raise RuntimeError(f"Final ranking is not a candidate permutation at {key}")
        failure = traces[key].get("technical_failure")
        if require_success and failure is not None:
            raise RuntimeError(f"Technical failure in accepted run at {key}")
        original = traces[key].get("retriever_trace", {}).get("original_query")
        if original is not None and original != prediction.get("query"):
            raise RuntimeError(f"Original query mismatch at {key}")


def _validate_raw_lineage(pair: RunPair, predictions: dict, traces: dict) -> dict:
    if not pair.stochastic:
        return {"dependent_pairs_checked": 0, "hybrid_groups_checked": 0}
    manifest = _read_json(pair.raw_dir / "manifest.json")
    retrieval = manifest["retrieval"]
    specs = (
        ("Query2doc", "Query2doc-Dense-Jina", "query2doc_dense_jina", ("pseudo_documents",)),
        ("CSQE", "CSQE-Dense-Jina", "csqe_dense_jina", ("keqe_responses", "csqe_responses", "corpus_expansions")),
        ("MuGI", "MuGI-Dense-Jina", "mugi_dense_jina", ("pseudo_references",)),
    )
    checked = 0
    for source, dependent, manifest_key, fields in specs:
        source_artifact = retrieval[manifest_key].get("source_generation_artifact")
        if not isinstance(source_artifact, dict):
            raise RuntimeError(f"Missing in-run lineage for {dependent}")
        if (
            source_artifact.get("mode") != "in-run"
            or source_artifact.get("paired_system") != source
            or source_artifact.get("base_seed") != pair.seed
            or source_artifact.get("query_count") != GROUP_COUNT
        ):
            raise RuntimeError(f"Cross-run or cross-seed lineage for {dependent}")
        for group in {group for system, group in predictions if system == source}:
            source_trace = traces[source, group]["retriever_trace"]
            dependent_trace = traces[dependent, group]["retriever_trace"]
            if dependent_trace.get("source_call_identities") != source_trace.get("call_identities"):
                raise RuntimeError(f"Generation identities differ for {dependent}, {group}")
            if dependent_trace.get("source_seeds") != source_trace.get("seeds"):
                raise RuntimeError(f"Generation seeds differ for {dependent}, {group}")
            if dependent_trace.get("llm_calls") != 0:
                raise RuntimeError(f"Dependent made an LLM call for {dependent}, {group}")
            for field in fields:
                if dependent_trace.get(field) != source_trace.get(field):
                    raise RuntimeError(f"Accepted generation differs for {dependent}, {group}, {field}")
            checked += 1
    hybrid_manifest = retrieval["mugi_hybrid_rrf"]
    sources = hybrid_manifest.get("source_artifacts", {})
    if (
        sources.get("mode") != "in-run"
        or sources.get("query_count") != GROUP_COUNT
        or sources.get("bm25_source", {}).get("base_seed") != pair.seed
        or sources.get("dense_source", {}).get("base_seed") != pair.seed
        or hybrid_manifest.get("rrf_k") != PRIMARY_RRF_K
        or hybrid_manifest.get("limit") != 60
    ):
        raise RuntimeError("Invalid hybrid in-run lineage or RRF configuration")
    hybrid_groups = 0
    for group in {group for system, group in predictions if system == "MuGI-Hybrid-RRF"}:
        bm25 = predictions["MuGI", group]["candidate_chunk_ids"]
        dense = predictions["MuGI-Dense-Jina", group]["candidate_chunk_ids"]
        hybrid = predictions["MuGI-Hybrid-RRF", group]["candidate_chunk_ids"]
        expected = reciprocal_rank_fusion([bm25, dense], k=PRIMARY_RRF_K, limit=60)
        if hybrid != expected:
            raise RuntimeError(f"Saved hybrid ranking differs from RRF at {group}, seed {pair.seed}")
        trace = traces["MuGI-Hybrid-RRF", group]["retriever_trace"]
        if trace.get("source_run_mode") != "in-run" or trace.get("tie_breaking") != "canonical-chunk-id":
            raise RuntimeError(f"Invalid hybrid trace lineage at {group}")
        if trace.get("candidate_intersection_size") != len(set(bm25) & set(dense)):
            raise RuntimeError(f"Hybrid intersection mismatch at {group}")
        if trace.get("pre_fusion_union_size") != len(set(bm25) | set(dense)):
            raise RuntimeError(f"Hybrid union mismatch at {group}")
        hybrid_groups += 1
    return {"dependent_pairs_checked": checked, "hybrid_groups_checked": hybrid_groups}


def build_deduplicated_relevance(root: Path) -> tuple[dict[str, dict[str, int]], dict]:
    questions = read_jsonl(root / BENCHMARK_RELATIVE / "questions.jsonl")
    coverage_rows = read_jsonl(root / BENCHMARK_RELATIVE / "coverage.jsonl")
    qrels = read_jsonl(root / BENCHMARK_RELATIVE / "qrels.jsonl")
    if len(questions) != 630 or len(coverage_rows) != 630:
        raise RuntimeError("Expected exactly 630 question and coverage rows")
    questions_by_id = {row["question_id"]: row for row in questions}
    coverage = {row["question_id"]: row for row in coverage_rows}
    if len(questions_by_id) != 630 or len(coverage) != 630 or questions_by_id.keys() != coverage.keys():
        raise RuntimeError("Question/coverage identities are missing or duplicated")
    by_question = defaultdict(dict)
    seen_pairs = set()
    for row in qrels:
        question_id = row["question_id"]
        if question_id not in questions_by_id:
            raise RuntimeError(f"Unknown qrel question: {question_id}")
        pair = (question_id, row["chunk_id"])
        if pair in seen_pairs:
            raise RuntimeError(f"Duplicate qrel pair: {pair}")
        seen_pairs.add(pair)
        if row["relevance"] > 0:
            by_question[question_id][row["chunk_id"]] = row["relevance"]
    grouped = defaultdict(list)
    current_grouped = defaultdict(set)
    for row in questions:
        grouped[deduplicate_query(row["query"])].append(row)
        current_grouped[deduplicate_query(row["query"])].add(normalize_query(row["query"]))
    relevance = {}
    group_rows = {}
    conflicts = []
    for group_id, rows in grouped.items():
        combined = {}
        for row in rows:
            for chunk_id, value in by_question.get(row["question_id"], {}).items():
                previous = combined.get(chunk_id)
                if previous is not None and previous != value:
                    conflicts.append({"group_id": group_id, "chunk_id": chunk_id})
                combined[chunk_id] = max(previous or 0, value)
        if combined:
            relevance[group_id] = combined
            group_rows[group_id] = rows
    if conflicts:
        raise RuntimeError(f"Duplicate query relevance conflicts: {conflicts[:5]}")
    if len(grouped) != 556 or len(relevance) != DEDUPLICATED_GROUP_COUNT:
        raise RuntimeError("Deduplicated group flow does not reconstruct 556 total and 544 answerable groups")
    split = []
    for group_id in sorted(relevance):
        variants = sorted(current_grouped[group_id])
        if len(variants) > 1:
            qrel_sets = [
                by_question.get(row["question_id"], {}) for row in group_rows[group_id]
            ]
            split.append(
                {
                    "deduplicated_group_id": group_id,
                    "representative_query": group_rows[group_id][0]["query"],
                    "question_ids": [row["question_id"] for row in group_rows[group_id]],
                    "current_normalized_variants": variants,
                    "qrels_equal_across_question_rows": all(value == qrel_sets[0] for value in qrel_sets[1:]),
                    "union_relevant_chunks": len(relevance[group_id]),
                }
            )
    if len(split) != 4 or any(not row["qrels_equal_across_question_rows"] for row in split):
        raise RuntimeError("Expected exactly four punctuation-split clusters with identical qrels")
    metadata = {
        "questions": questions,
        "coverage": coverage,
        "qrels": qrels,
        "by_question": by_question,
        "grouped": grouped,
        "current_grouped": current_grouped,
        "group_rows": group_rows,
        "representatives": {
            group_id: "query_" + hashlib.sha256(
                normalize_query(rows[0]["query"]).encode("utf-8")
            ).hexdigest()[:16]
            for group_id, rows in group_rows.items()
        },
        "split_clusters": split,
        "duplicate_query_conflicts": len(conflicts),
    }
    return relevance, metadata


def _source_format(name: str) -> str:
    if name.endswith(".docx.pdf"):
        return "docx.pdf"
    suffix = Path(name).suffix.lstrip(".")
    if suffix not in {"docx", "pdf", "xlsx"}:
        raise ValueError(f"Unsupported source document format: {name}")
    return suffix


def _date_from_name(name: str) -> tuple[str, str]:
    stem = name
    for suffix in (".docx.pdf", ".docx", ".xlsx", ".pdf"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    numeric = list(re.finditer(r"(?<!\d)(\d{2}[._]\d{2}[._]\d{4})(?!\d)", stem))
    russian_months = {
        "января": "01", "февраля": "02", "марта": "03", "апреля": "04",
        "мая": "05", "июня": "06", "июля": "07", "августа": "08",
        "сентября": "09", "октября": "10", "ноября": "11", "декабря": "12",
    }
    russian = list(re.finditer(r"(?<!\d)(\d{1,2})\s+([а-я]+)\s+(\d{4})(?!\d)", stem, re.IGNORECASE))
    dates = []
    for match in numeric:
        raw = match.group(1)
        day, month, year = re.split(r"[._]", raw)
        normalized = f"{year}-{month}-{day}"
        prefix = stem[: match.start()].casefold()
        revision = bool(re.search(r"ред\.?\s*(?:от)?\s*$", prefix))
        dates.append((normalized, revision))
    for match in russian:
        month = russian_months.get(match.group(2).casefold())
        if month is None:
            continue
        normalized = f"{int(match.group(3)):04d}-{month}-{int(match.group(1)):02d}"
        prefix = stem[: match.start()].casefold()
        revision = bool(re.search(r"ред\.?\s*(?:от)?\s*$", prefix))
        dates.append((normalized, revision))
    revisions = sorted({value for value, is_revision in dates if is_revision})
    other = sorted({value for value, is_revision in dates if not is_revision})
    revision = revisions[0] if len(revisions) == 1 else ("not_in_filename" if not revisions else "ambiguous_filename_dates")
    document_date = other[0] if len(other) == 1 else ("not_in_filename" if not other else "ambiguous_filename_dates")
    return revision, document_date


def write_document_inventory(root: Path, output: Path, store: ChunkDatabase) -> list[dict]:
    by_markdown = defaultdict(list)
    for chunk in store.chunks:
        by_markdown[Path(chunk.doc_path).name].append(chunk)
    source_dir = root / "НПА для НИР"
    source_files = sorted(path for path in source_dir.iterdir() if path.is_file())
    if len(source_files) != 65 or len(by_markdown) != 65:
        raise RuntimeError("Expected exactly 65 source and chunked documents")
    rows = []
    used_markdown = set()
    corpus_hash = corpus_sha256(store.chunks)
    for source in source_files:
        markdown_name = source.with_suffix(".md").name
        markdown_path = root / "var/markdown_output_clean" / markdown_name
        chunks = by_markdown.get(markdown_name)
        if not chunks or not markdown_path.is_file():
            raise RuntimeError(f"Cannot map source document to saved chunks: {source.name}")
        used_markdown.add(markdown_name)
        revision, document_date = _date_from_name(source.name)
        rows.append(
            {
                "document_name": markdown_name,
                "document_path": _relative(root, Path(chunks[0].doc_path) if Path(chunks[0].doc_path).is_absolute() else root / chunks[0].doc_path),
                "source_document_path": _relative(root, source),
                "source_format": _source_format(source.name),
                "revision_date_from_name": revision,
                "document_date_from_name": document_date,
                "chunk_count": len(chunks),
                "source_file_sha256": file_sha256(source),
                "markdown_file_sha256": file_sha256(markdown_path),
                "corpus_sha256": corpus_hash,
                "source_url": "needs_author_input",
                "official_publication_date": "needs_author_input",
            }
        )
    if used_markdown != set(by_markdown):
        raise RuntimeError("Unmapped markdown documents in the chunk store")
    fields = list(rows[0])
    with (output / "document_inventory.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _normalized_chunk_text(text: str) -> str:
    return " ".join(text.casefold().split())


def write_dataset_assets(root: Path, output: Path, relevance: dict, metadata: dict) -> dict:
    store = ChunkDatabase.load(root / "var/data/chunks.pkl")
    if len(store.chunks) != 5359:
        raise RuntimeError("Expected 5359 frozen chunks")
    benchmark = _read_json(root / BENCHMARK_RELATIVE / "manifest.json")
    if corpus_sha256(store.chunks) != benchmark["corpus_sha256"]:
        raise RuntimeError("Chunk store corpus hash differs from benchmark manifest")
    write_document_inventory(root, output, store)
    chunk_by_id = {chunk.id: chunk for chunk in store.chunks}
    if len(chunk_by_id) != len(store.chunks):
        raise RuntimeError("Duplicate chunk IDs")
    evidence = read_jsonl(root / BENCHMARK_RELATIVE / "evidence.jsonl")
    qrels = metadata["qrels"]
    qrel_map = {(row["question_id"], row["chunk_id"]): row for row in qrels}
    evidence_map = {}
    for row in evidence:
        key = (row["question_id"], row["chunk_id"])
        if key in evidence_map:
            raise RuntimeError(f"Duplicate evidence pair: {key}")
        evidence_map[key] = row
    if qrel_map.keys() != evidence_map.keys():
        raise RuntimeError("Qrels and evidence pair coverage differs")
    evidence_nonempty = 0
    evidence_substrings = 0
    aspects_nonempty = 0
    for key, qrel in qrel_map.items():
        row = evidence_map[key]
        if row.get("relevance") != qrel.get("relevance") or row.get("query") != qrel.get("query"):
            raise RuntimeError(f"Evidence/qrel mismatch: {key}")
        quote = row.get("evidence")
        if isinstance(quote, str) and quote.strip():
            evidence_nonempty += 1
            if quote in chunk_by_id[key[1]].text:
                evidence_substrings += 1
        if isinstance(row.get("answer_aspect"), str) and row["answer_aspect"].strip():
            aspects_nonempty += 1
    duplicate_groups = defaultdict(list)
    for chunk in store.chunks:
        normalized = _normalized_chunk_text(chunk.text)
        duplicate_groups[hashlib.sha256(normalized.encode("utf-8")).hexdigest()].append(chunk.id)
    duplicates = [
        {"normalized_text_sha256": digest, "chunk_ids": sorted(ids), "copies": len(ids)}
        for digest, ids in sorted(duplicate_groups.items())
        if len(ids) > 1
    ]
    qrel_chunk_ids = {row["chunk_id"] for row in qrels if row["relevance"] > 0}
    if not qrel_chunk_ids <= chunk_by_id.keys():
        raise RuntimeError("Qrels reference unknown chunks")
    duplicate_relevant_ids = sorted({chunk_id for row in duplicates for chunk_id in row["chunk_ids"]} & qrel_chunk_ids)
    asymmetric = []
    for row in duplicates:
        marked = sorted(set(row["chunk_ids"]) & qrel_chunk_ids)
        if marked and len(marked) != row["copies"]:
            asymmetric.append({**row, "qrel_chunk_ids": marked})
    coverage_counts = Counter(row["coverage"] for row in metadata["coverage"].values())
    status_counts = Counter(row["question_status"] for row in metadata["coverage"].values())
    positive_questions = set(metadata["by_question"])
    all_groups = set(metadata["grouped"])
    no_positive_groups = sorted(all_groups - relevance.keys())
    unresolved = read_jsonl(root / BENCHMARK_RELATIVE / "unresolved.jsonl")
    if len(unresolved) != 28:
        raise RuntimeError("Expected 28 unresolved review rows")
    unresolved_output = [
        {
            key: row.get(key)
            for key in ("question_id", "query", "coverage", "question_status", "missing_aspects", "reason", "review_source")
            if key in row
        }
        for row in unresolved
    ]
    construction = benchmark["construction"]
    arithmetic = {
        "final_review_input": construction["batch_qrels"] - construction["coverage_removed"] + construction["recovery_added"],
        "qrels_before_no_gt_review": construction["final_review_accepted_original"] + construction["final_review_new_evidence"],
        "final_qrels": construction["final_review_accepted_original"] + construction["final_review_new_evidence"] + benchmark["no_gt_revision"]["accepted_pairs"],
    }
    if arithmetic != {
        "final_review_input": 1061,
        "qrels_before_no_gt_review": 1020,
        "final_qrels": 1047,
    }:
        raise RuntimeError(f"Qrels arithmetic mismatch: {arithmetic}")
    relevance_counts = Counter(row["relevance"] for row in qrels)
    if relevance_counts != Counter({2: 944, 1: 103}):
        raise RuntimeError("Relevance-level counts differ from frozen manifest")
    question_flow = {
        "schema_version": 1,
        "units": {
            "question_row": "one original question identified by question_id/source_row",
            "normalized_query_group": "deduplicated casefolded punctuation-stripped normalized information need; not interchangeable with a question row",
            "scoring_group": "normalized query group with at least one positive qrel",
        },
        "counts": {
            "question_rows": len(metadata["questions"]),
            "question_rows_with_positive_qrels": len(positive_questions),
            "question_rows_without_positive_qrels": len(metadata["questions"]) - len(positive_questions),
            "coverage_sufficient": coverage_counts["sufficient"],
            "coverage_partial": coverage_counts["partial"],
            "coverage_insufficient": coverage_counts["insufficient"],
            "question_status_answerable": status_counts["answerable"],
            "question_status_unresolved": status_counts["unresolved"],
            "unresolved_review_rows": len(unresolved),
            "normalized_query_groups_all_rows": len(all_groups),
            "normalized_query_groups_without_positive_qrels": len(no_positive_groups),
            "answerable_scoring_groups": len(relevance),
            "current_whitespace_answerable_groups": 548,
            "duplicate_query_conflicts": metadata["duplicate_query_conflicts"],
        },
        "flow_not_a_simple_sequential_filter": True,
        "flow_explanation": "630 rows and 556 groups are different units. Separately, 617 rows have positive qrels and 13 do not. Grouping all 630 rows yields 556 groups; 12 groups have no positive qrels, leaving 544 scoring groups. The 28-row unresolved review file also contains 15 partial but answerable rows and is not an exclusion count. The original 548 groups define execution scope; 544 groups define offline deduplicated scoring scope.",
        "non_sequential_relations": [
            "630 question rows -> 556 normalized groups over all rows",
            "617 of 630 rows have positive qrels; 13 rows do not",
            "556 all-row groups minus 12 no-positive-qrel groups -> 544 answerable scoring groups",
            "602 sufficient + 15 partial = 617 answerable rows; 13 insufficient rows are unresolved",
            "28 unresolved-review rows = 15 partial answerable + 13 insufficient unresolved",
        ],
        "question_origin": "needs_author_input",
        "question_collection_period": "needs_author_input",
        "punctuation_split_clusters": metadata["split_clusters"],
        "unresolved_review": unresolved_output,
        "qrels_construction": {
            **construction,
            **arithmetic,
            "reviewed_no_gt_candidate_pairs": benchmark["no_gt_revision"]["input_candidates"],
            "accepted_no_gt_pairs": benchmark["no_gt_revision"]["accepted_pairs"],
            "rejected_no_gt_pairs": benchmark["no_gt_revision"]["rejected_pairs"],
            "accepted_no_gt_relevance_2": benchmark["no_gt_revision"]["accepted_relevance_2"],
            "accepted_no_gt_relevance_1": benchmark["no_gt_revision"]["accepted_relevance_1"],
            "relevance_1": relevance_counts[1],
            "relevance_2": relevance_counts[2],
        },
        "no_gt_revision": benchmark["no_gt_revision"],
        "evidence_coverage": {
            "qrel_pairs": len(qrel_map),
            "evidence_pairs": len(evidence_map),
            "matched_pairs": len(qrel_map.keys() & evidence_map.keys()),
            "nonempty_evidence": evidence_nonempty,
            "verbatim_substring_of_current_chunk": evidence_substrings,
            "nonempty_answer_aspect": aspects_nonempty,
            "external_citation_url_verified": False,
            "external_citation_status": "needs_author_input",
        },
    }
    write_json(output / "question_group_flow.json", question_flow)
    token_counts = [chunk.token_count for chunk in store.chunks]
    chunk_audit = {
        "schema_version": 1,
        "audit_type": "limited offline exact-text and qrels audit; no semantic duplicate inference",
        "chunk_text_normalization": "Unicode casefold followed by whitespace collapse; punctuation retained",
        "chunk_count": len(store.chunks),
        "distinct_normalized_text_hashes": len(duplicate_groups),
        "exact_duplicate_clusters": len(duplicates),
        "chunks_in_exact_duplicate_clusters": sum(row["copies"] for row in duplicates),
        "excess_copies_in_exact_duplicate_clusters": sum(row["copies"] - 1 for row in duplicates),
        "exact_duplicates": duplicates,
        "distinct_positive_qrel_chunk_ids": len(qrel_chunk_ids),
        "chunks_not_in_any_positive_qrel": len(store.chunks) - len(qrel_chunk_ids),
        "chunks_not_in_any_positive_qrel_fraction": (len(store.chunks) - len(qrel_chunk_ids)) / len(store.chunks),
        "qrel_marked_chunks_in_duplicate_clusters": len(duplicate_relevant_ids),
        "duplicate_clusters_with_asymmetric_qrel_coverage": len(asymmetric),
        "asymmetric_qrel_duplicate_clusters": asymmetric,
        "deduplicated_duplicate_query_groups": sum(len(rows) > 1 for rows in metadata["grouped"].values()),
        "punctuation_split_groups": len(metadata["split_clusters"]),
        "punctuation_split_groups_with_identical_qrels": sum(row["qrels_equal_across_question_rows"] for row in metadata["split_clusters"]),
        "duplicate_query_conflicts": metadata["duplicate_query_conflicts"],
        "token_count_observed": {
            "min": min(token_counts),
            "max": max(token_counts),
            "below_60": sum(value < 60 for value in token_counts),
            "above_512": sum(value > 512 for value in token_counts),
            "above_640": sum(value > 640 for value in token_counts),
            "above_4096": sum(value > 4096 for value in token_counts),
        },
        "semantic_duplicates_assessed": False,
        "semantic_duplicate_task": "Manual author review is required; embedding similarity alone is not evidence of semantic duplication.",
        "scoring_consequence": "Chunks absent from positive qrels are treated as non-positive by the scorer. Incomplete pooling can underestimate systems that retrieve relevant but unjudged chunks.",
    }
    write_json(output / "chunk_qrels_audit.json", chunk_audit)
    return {"question_group_flow": question_flow, "chunk_qrels_audit": chunk_audit}


def audit_reranker_input_tokens(
    root: Path,
    output: Path,
    relevance: dict,
    group_metadata: dict,
) -> dict:
    from transformers import AutoTokenizer

    config, _ = load_config(root / "configs/retrieval_eval.yaml")
    tokenizer = AutoTokenizer.from_pretrained(
        config.reranker_model,
        revision=config.reranker_revision,
        trust_remote_code=True,
        local_files_only=True,
    )
    store = ChunkDatabase.load(root / "var/data/chunks.pkl")
    document_cap = 8192
    query_cap = 1024

    def lengths(texts: Sequence[str]) -> list[int]:
        result = []
        for start in range(0, len(texts), 64):
            encoded = tokenizer(list(texts[start:start + 64]), truncation=False)
            result.extend(len(ids) for ids in encoded["input_ids"])
        return result

    document_lengths = lengths([chunk.text for chunk in store.chunks])
    query_items = [
        (group_id, group_metadata["group_rows"][group_id][0]["query"])
        for group_id in sorted(relevance)
    ]
    query_lengths = lengths([query for _, query in query_items])
    document_excess = [
        {
            "chunk_id": chunk.id,
            "tokens": length,
            "excess_tokens": length - document_cap,
        }
        for chunk, length in zip(store.chunks, document_lengths)
        if length > document_cap
    ]
    query_excess = [
        {
            "group_id": group_id,
            "query": query,
            "tokens": length,
            "excess_tokens": length - query_cap,
        }
        for (group_id, query), length in zip(query_items, query_lengths)
        if length > query_cap
    ]
    result = {
        "schema_version": 1,
        "audit_type": "offline tokenization of every original chunk and every representative query; no model inference",
        "model": config.reranker_model,
        "revision": config.reranker_revision,
        "tokenizer_settings_match_pinned_reranker": "add_special_tokens default and truncation=False for measurement; pinned caps are checked separately",
        "documents": len(document_lengths),
        "document_token_cap": document_cap,
        "documents_over_cap": len(document_excess),
        "document_max_tokens": max(document_lengths),
        "document_tokens_lost_to_cap": sum(row["excess_tokens"] for row in document_excess),
        "document_excess": document_excess,
        "queries": len(query_lengths),
        "query_token_cap": query_cap,
        "queries_over_cap": len(query_excess),
        "query_max_tokens": max(query_lengths),
        "query_tokens_lost_to_cap": sum(row["excess_tokens"] for row in query_excess),
        "query_excess": query_excess,
        "input_truncation_detected": bool(document_excess or query_excess),
        "model_inference_executed": False,
    }
    write_json(output / "reranker_input_token_audit.json", result)
    return result


def top30_plus_top30(mugi_ids: Sequence[str], dense_ids: Sequence[str]) -> list[str]:
    result = []
    seen = set()
    for chunk_id in (*mugi_ids[:30], *dense_ids[:30]):
        if chunk_id not in seen:
            seen.add(chunk_id)
            result.append(chunk_id)
    return result


def round_robin_mugi_first(
    mugi_ids: Sequence[str],
    dense_ids: Sequence[str],
    limit: int = 60,
) -> list[str]:
    result = []
    seen = set()
    for rank_index in range(max(len(mugi_ids), len(dense_ids))):
        for ranking in (mugi_ids, dense_ids):
            if rank_index >= len(ranking):
                continue
            chunk_id = ranking[rank_index]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            result.append(chunk_id)
            if len(result) == limit:
                return result
    return result


def score_pre_post(candidate_ids: Sequence[str], final_ids: Sequence[str], relevance: Mapping[str, int]) -> dict:
    if len(candidate_ids) != len(set(candidate_ids)) or len(final_ids) != len(set(final_ids)):
        raise RerankerInvariantError("Candidate/final rankings contain duplicate IDs")
    if set(candidate_ids) != set(final_ids):
        raise RerankerInvariantError("Common reranker changed the candidate set")
    pre = score_ranking(candidate_ids, relevance)
    post = score_ranking(final_ids, relevance)
    _close(pre["Final_Recall@60"], post["Final_Recall@60"], "pre/post Recall@60")
    return {"pre": pre, "post": post}


def _transition_counts(rows: Sequence[dict]) -> dict:
    return {
        "groups_with_relevant_entered_top10": sum(bool(row["relevant_entered_top10"]) for row in rows),
        "groups_with_relevant_left_top10": sum(bool(row["relevant_left_top10"]) for row in rows),
        "hit_at_10_gained_groups": sum(not bool(row["pre"]["Hit@10"]) and bool(row["post"]["Hit@10"]) for row in rows),
        "hit_at_10_lost_groups": sum(bool(row["pre"]["Hit@10"]) and not bool(row["post"]["Hit@10"]) for row in rows),
        "relevant_items_entered_top10": sum(len(row["relevant_entered_top10"]) for row in rows),
        "relevant_items_left_top10": sum(len(row["relevant_left_top10"]) for row in rows),
    }


def _macro_with_transitions(rows: Sequence[dict]) -> dict:
    result = {}
    for phase in ("pre", "post"):
        for metric in METRIC_NAMES:
            result[f"{phase}_{metric}"] = _mean(row[phase][metric] for row in rows)
    result.update(_transition_counts(rows))
    result["query_groups"] = len(rows)
    return result


def _aggregate_stochastic_summaries(seed_summaries: dict) -> dict:
    result = {}
    keys = list(next(iter(seed_summaries.values())))
    for key in keys:
        values = [summary[key] for summary in seed_summaries.values()]
        if key == "query_groups":
            if len(set(values)) != 1:
                raise RuntimeError("Seed query counts differ")
            result[key] = values[0]
        else:
            result[key] = _mean_min_max(values)
    return result


def _mechanism_summary(rows: Sequence[dict], candidate_unions: dict[str, set[str]]) -> dict:
    result = {
        "query_groups": len(rows),
        "recall_at_60": {
            name: _mean(row[f"{name}_recall_at_60"] for row in rows)
            for name in ("mugi", "mugi_dense", "hybrid")
        },
        "union_recall_before_cutoff_diagnostic": _mean(row["union_recall"] for row in rows),
        "intersection_size": _distribution(row["intersection_size"] for row in rows),
        "jaccard_candidate_sets": _distribution(row["jaccard"] for row in rows),
        "pre_fusion_union_size": _distribution(row["union_size"] for row in rows),
        "distinct_candidate_chunk_ids": {name: len(candidate_unions[name]) for name in ("mugi", "mugi_dense", "hybrid")},
        "unique_relevant_group_chunk_pairs": {
            name: sum(row[f"{name}_relevant_count"] for row in rows)
            for name in ("mugi", "mugi_dense", "hybrid", "union")
        },
        "distinct_relevant_chunk_ids": {
            name: len({chunk_id for row in rows for chunk_id in row[f"{name}_relevant_ids"]})
            for name in ("mugi", "mugi_dense", "hybrid", "union")
        },
        "branch_only_relevant_group_chunk_pairs": {
            "bm25_only": sum(row["bm25_only_count"] for row in rows),
            "dense_only": sum(row["dense_only_count"] for row in rows),
        },
        "macro_contribution_to_union_recall": {
            "bm25_only": _mean(row["bm25_only_count"] / row["relevant_total"] for row in rows),
            "dense_only": _mean(row["dense_only_count"] / row["relevant_total"] for row in rows),
        },
        "rrf_lost_relevant_group_chunk_pairs": {
            name: sum(row[f"lost_{name}_count"] for row in rows)
            for name in ("union", "mugi", "mugi_dense")
        },
        "groups_with_rrf_lost_relevant": {
            name: sum(row[f"lost_{name}_count"] > 0 for row in rows)
            for name in ("union", "mugi", "mugi_dense")
        },
        "macro_relevant_fraction_lost_by_rrf": {
            name: _mean(row[f"lost_{name}_count"] / row["relevant_total"] for row in rows)
            for name in ("union", "mugi", "mugi_dense")
        },
    }
    return result


def _across_seed_mechanism(seed_summaries: dict) -> dict:
    result = {}
    for key in ("recall_at_60", "unique_relevant_group_chunk_pairs", "distinct_relevant_chunk_ids", "branch_only_relevant_group_chunk_pairs", "macro_contribution_to_union_recall", "rrf_lost_relevant_group_chunk_pairs", "groups_with_rrf_lost_relevant", "macro_relevant_fraction_lost_by_rrf", "distinct_candidate_chunk_ids"):
        result[key] = {
            subkey: _mean_min_max(summary[key][subkey] for summary in seed_summaries.values())
            for subkey in seed_summaries["0"][key]
        }
    for key in ("intersection_size", "jaccard_candidate_sets", "pre_fusion_union_size"):
        result[key] = {
            "mean_of_seed_means": _mean(summary[key]["mean"] for summary in seed_summaries.values()),
            "min_of_seed_minima": min(summary[key]["min"] for summary in seed_summaries.values()),
            "max_of_seed_maxima": max(summary[key]["max"] for summary in seed_summaries.values()),
            "seed_mean_range": _mean_min_max(summary[key]["mean"] for summary in seed_summaries.values()),
        }
    result["union_recall_before_cutoff_diagnostic"] = _mean_min_max(
        summary["union_recall_before_cutoff_diagnostic"] for summary in seed_summaries.values()
    )
    result["query_groups_per_seed"] = DEDUPLICATED_GROUP_COUNT
    result["seed_count"] = 3
    result["seeds_are_not_independent_query_samples"] = True
    return result


def _summarize_rrf_pool_controls(rows: Sequence[dict]) -> dict:
    result = {}
    for control in RRF_POOL_CONTROLS:
        seed_summaries = {}
        for seed in SEEDS:
            selected = [row for row in rows if row["control"] == control and row["base_seed"] == seed]
            if len(selected) != DEDUPLICATED_GROUP_COUNT:
                raise RuntimeError(f"Incomplete pool control {control}/seed{seed}")
            paired = {}
            for metric in METRIC_NAMES:
                deltas = [row["hybrid_metrics"][metric] - row["control_metrics"][metric] for row in selected]
                paired[metric] = {
                    "mean_delta": _mean(deltas),
                    "query_wins": sum(delta > 0 for delta in deltas),
                    "query_ties": sum(delta == 0 for delta in deltas),
                    "query_losses": sum(delta < 0 for delta in deltas),
                }
            seed_summaries[str(seed)] = {
                "query_groups": len(selected),
                "control_metrics": {
                    metric: _mean(row["control_metrics"][metric] for row in selected)
                    for metric in METRIC_NAMES
                },
                "hybrid_metrics": {
                    metric: _mean(row["hybrid_metrics"][metric] for row in selected)
                    for metric in METRIC_NAMES
                },
                "candidate_size": _distribution(row["candidate_size"] for row in selected),
                "hybrid_candidate_size": _distribution(row["hybrid_candidate_size"] for row in selected),
                "hybrid_minus_control": paired,
            }
        query_effects = {}
        control_rows = [row for row in rows if row["control"] == control]
        by_group_seed = {
            (row["group_id"], row["base_seed"]): row for row in control_rows
        }
        groups = sorted({row["group_id"] for row in control_rows})
        for metric in METRIC_NAMES:
            deltas = [
                _mean(
                    by_group_seed[group_id, seed]["hybrid_metrics"][metric]
                    - by_group_seed[group_id, seed]["control_metrics"][metric]
                    for seed in SEEDS
                )
                for group_id in groups
            ]
            query_effects[metric] = {
                "mean_delta_seed_averaged_groups": _mean(deltas),
                "query_wins": sum(delta > 0 for delta in deltas),
                "query_ties": sum(delta == 0 for delta in deltas),
                "query_losses": sum(delta < 0 for delta in deltas),
            }
        result[control] = {
            "seeds": seed_summaries,
            "across_seeds": {
                "control_metrics": {
                    metric: _mean_min_max(
                        summary["control_metrics"][metric] for summary in seed_summaries.values()
                    )
                    for metric in METRIC_NAMES
                },
                "hybrid_metrics": {
                    metric: _mean_min_max(
                        summary["hybrid_metrics"][metric] for summary in seed_summaries.values()
                    )
                    for metric in METRIC_NAMES
                },
                "candidate_size": _mean_min_max(
                    summary["candidate_size"]["mean"] for summary in seed_summaries.values()
                ),
                "candidate_size_min_of_seed_minima": min(
                    summary["candidate_size"]["min"] for summary in seed_summaries.values()
                ),
                "candidate_size_max_of_seed_maxima": max(
                    summary["candidate_size"]["max"] for summary in seed_summaries.values()
                ),
                "hybrid_minus_control": query_effects,
                "seed_macro_deltas": {
                    metric: _mean_min_max(
                        summary["hybrid_minus_control"][metric]["mean_delta"]
                        for summary in seed_summaries.values()
                    )
                    for metric in METRIC_NAMES
                },
            },
        }
    return result


def analyze_runs(
    root: Path,
    output: Path,
    pairs: Sequence[RunPair],
    relevance: dict,
    group_metadata: dict,
    report: dict,
) -> dict:
    reranker_systems = {name: {"mode": "stochastic" if name in STOCHASTIC_SYSTEMS else "single_deterministic_run", "seeds": {}} for name in PRIMARY_FULL_SYSTEM_NAMES}
    reranker_per_query = []
    mechanism_rows = []
    mechanism_seed_summaries = {}
    sensitivity_rows = []
    sensitivity = {str(k): {"seeds": {}} for k in RRF_GRID}
    control_rows = []
    lineage_checks = {}
    if len(report.get("groups", ())) != DEDUPLICATED_GROUP_COUNT:
        raise RuntimeError("Deduplicated report does not contain 544 groups")
    report_groups = {row["group_id"]: row for row in report["groups"]}
    if report_groups.keys() != relevance.keys():
        raise RuntimeError("Deduplicated report groups differ from independent reconstruction")
    if any(
        row["representative_current_group_id"] != group_metadata["representatives"][group_id]
        for group_id, row in report_groups.items()
    ):
        raise RuntimeError("Deduplicated report representative mismatch")
    report_per_query = {}
    for row in report["per_query"]:
        key = (row["base_seed"], row["system"], row["group_id"])
        if key in report_per_query:
            raise RuntimeError(f"Duplicate deduplicated report row: {key}")
        report_per_query[key] = row
    if len(report_per_query) != 16864:
        raise RuntimeError("Deduplicated report per-query coverage is incomplete")
    for pair in pairs:
        systems = STOCHASTIC_SYSTEMS if pair.stochastic else DETERMINISTIC_SYSTEMS
        raw_metrics = _read_json(pair.raw_dir / "metrics.json")
        if raw_metrics["evaluation"].get("limit") is not None or raw_metrics["evaluation"].get("query_groups") != GROUP_COUNT:
            raise RuntimeError(f"Source is not an unlimited 548-group full run: {pair.raw_dir.name}")
        raw_predictions, raw_traces, raw_per_query = _index_run(pair.raw_dir, systems, GROUP_COUNT)
        _validate_predictions(raw_predictions, raw_traces, require_success=True)
        lineage_checks[pair.label] = _validate_raw_lineage(pair, raw_predictions, raw_traces)
        system_rows = {}
        mugi_inputs = {}
        for system in systems:
            rows = []
            for group_id in sorted(relevance):
                key = (system, group_id)
                representative_id = group_metadata["representatives"][group_id]
                raw_key = (system, representative_id)
                prediction = raw_predictions[raw_key]
                candidates = prediction["candidate_chunk_ids"]
                final = _final_ids(prediction)
                expected_group = group_metadata["group_rows"][group_id]
                if prediction.get("query") != expected_group[0]["query"]:
                    raise RuntimeError(f"Representative query differs at {raw_key}")
                scores = score_pre_post(candidates, final, relevance[group_id])
                saved_report_row = report_per_query[pair.seed, system, group_id]
                if saved_report_row["source_current_group_id"] != representative_id:
                    raise RuntimeError(f"Deduplicated report representative mismatch at {key}")
                if saved_report_row["question_ids"] != [row["question_id"] for row in expected_group]:
                    raise RuntimeError(f"Deduplicated question IDs differ at {key}")
                for field, value in raw_traces[raw_key]["latency_ms"].items():
                    _close(value, saved_report_row["latency_ms"][field], f"report latency {key}/{field}")
                saved_metrics = saved_report_row["metrics"]
                for metric in METRIC_NAMES:
                    _close(scores["post"][metric], saved_metrics[metric], f"saved post {system}/{group_id}/{metric}")
                pre_top = set(candidates[:10])
                post_top = set(final[:10])
                positive = set(relevance[group_id])
                entered = sorted((positive & post_top) - pre_top)
                left = sorted((positive & pre_top) - post_top)
                row = {
                    "system": system,
                    "base_seed": pair.seed if pair.stochastic else None,
                    "run_id": pair.raw_dir.name,
                    "group_id": group_id,
                    "source_current_group_id": representative_id,
                    "candidate_count": len(candidates),
                    **scores,
                    "relevant_entered_top10": entered,
                    "relevant_left_top10": left,
                }
                rows.append(row)
                reranker_per_query.append(row)
                if system in {"MuGI", "MuGI-Dense-Jina", "MuGI-Hybrid-RRF"}:
                    mugi_inputs[system, group_id] = candidates
            summary = _macro_with_transitions(rows)
            system_rows[system] = rows
            reranker_systems[system]["seeds"][str(pair.seed)] = summary
            saved_summary = (
                report["systems"][system]["metrics"]
                if not pair.stochastic
                else report["systems"][system]["seeds"][str(pair.seed)]["metrics"]
            )
            for metric in METRIC_NAMES:
                _close(summary[f"post_{metric}"], saved_summary[metric], f"deduplicated macro {pair.label}/{system}/{metric}")
            if not pair.stochastic:
                reranker_systems[system]["aggregate"] = summary
        if pair.stochastic:
            seed_mechanism_rows = []
            candidate_unions = {"mugi": set(), "mugi_dense": set(), "hybrid": set()}
            for group_id in sorted(relevance):
                bm25_ids = mugi_inputs["MuGI", group_id]
                dense_ids = mugi_inputs["MuGI-Dense-Jina", group_id]
                hybrid_ids = mugi_inputs["MuGI-Hybrid-RRF", group_id]
                if reciprocal_rank_fusion([bm25_ids, dense_ids], k=PRIMARY_RRF_K, limit=60) != hybrid_ids:
                    raise RuntimeError(f"Derived hybrid differs from saved-source RRF at {group_id}")
                bm25_set, dense_set, hybrid_set = set(bm25_ids), set(dense_ids), set(hybrid_ids)
                union_set = bm25_set | dense_set
                positive = set(relevance[group_id])
                bm25_rel, dense_rel = positive & bm25_set, positive & dense_set
                hybrid_rel, union_rel = positive & hybrid_set, positive & union_set
                lost_union = union_rel - hybrid_rel
                lost_bm25 = bm25_rel - hybrid_rel
                lost_dense = dense_rel - hybrid_rel
                total = len(positive)
                row = {
                    "base_seed": pair.seed,
                    "group_id": group_id,
                    "relevant_total": total,
                    "intersection_size": len(bm25_set & dense_set),
                    "union_size": len(union_set),
                    "jaccard": len(bm25_set & dense_set) / len(union_set),
                    "mugi_recall_at_60": len(bm25_rel) / total,
                    "mugi_dense_recall_at_60": len(dense_rel) / total,
                    "hybrid_recall_at_60": len(hybrid_rel) / total,
                    "union_recall": len(union_rel) / total,
                    "mugi_relevant_count": len(bm25_rel),
                    "mugi_dense_relevant_count": len(dense_rel),
                    "hybrid_relevant_count": len(hybrid_rel),
                    "union_relevant_count": len(union_rel),
                    "mugi_relevant_ids": sorted(bm25_rel),
                    "mugi_dense_relevant_ids": sorted(dense_rel),
                    "hybrid_relevant_ids": sorted(hybrid_rel),
                    "union_relevant_ids": sorted(union_rel),
                    "bm25_only_count": len(bm25_rel - dense_rel),
                    "dense_only_count": len(dense_rel - bm25_rel),
                    "lost_union_count": len(lost_union),
                    "lost_mugi_count": len(lost_bm25),
                    "lost_mugi_dense_count": len(lost_dense),
                    "lost_union_ids": sorted(lost_union),
                    "lost_mugi_ids": sorted(lost_bm25),
                    "lost_mugi_dense_ids": sorted(lost_dense),
                }
                seed_mechanism_rows.append(row)
                mechanism_rows.append(row)
                for name, ids in (("mugi", bm25_ids), ("mugi_dense", dense_ids), ("hybrid", hybrid_ids)):
                    candidate_unions[name].update(ids)
                for k in RRF_GRID:
                    fused = reciprocal_rank_fusion([bm25_ids, dense_ids], k=k, limit=60)
                    fused_rel = positive & set(fused)
                    losses = union_rel - fused_rel
                    sensitivity_rows.append(
                        {
                            "rrf_k": k,
                            "base_seed": pair.seed,
                            "group_id": group_id,
                            "recall_at_60": len(fused_rel) / total,
                            "union_relevant_count": len(union_rel),
                            "retained_relevant_count": len(fused_rel),
                            "lost_relevant_count": len(losses),
                            "lost_from_mugi_count": len(bm25_rel - fused_rel),
                            "lost_from_mugi_dense_count": len(dense_rel - fused_rel),
                            "lost_relevant_ids": sorted(losses),
                            "matches_saved_hybrid": fused == hybrid_ids if k == PRIMARY_RRF_K else None,
                            "same_ranking_as_primary_k60": fused == hybrid_ids,
                            "same_candidate_set_as_primary_k60": set(fused) == hybrid_set,
                        }
                    )
                hybrid_metrics = score_ranking(hybrid_ids, relevance[group_id])
                for control, control_ids in (
                    ("top30_plus_top30", top30_plus_top30(bm25_ids, dense_ids)),
                    ("round_robin_mugi_first", round_robin_mugi_first(bm25_ids, dense_ids)),
                ):
                    if len(control_ids) > 60 or len(control_ids) != len(set(control_ids)):
                        raise RuntimeError(f"Invalid pool control at {control}/{group_id}")
                    control_set = set(control_ids)
                    control_rows.append(
                        {
                            "control": control,
                            "base_seed": pair.seed,
                            "group_id": group_id,
                            "candidate_size": len(control_ids),
                            "hybrid_candidate_size": len(hybrid_ids),
                            "same_candidate_set_as_hybrid": control_set == hybrid_set,
                            "candidate_jaccard_with_hybrid": len(control_set & hybrid_set) / len(control_set | hybrid_set),
                            "control_metrics": score_ranking(control_ids, relevance[group_id]),
                            "hybrid_metrics": hybrid_metrics,
                        }
                    )
            mechanism_seed_summaries[str(pair.seed)] = _mechanism_summary(seed_mechanism_rows, candidate_unions)
        del raw_predictions, raw_traces, raw_per_query
    for k in RRF_GRID:
        for seed in SEEDS:
            rows = [row for row in sensitivity_rows if row["rrf_k"] == k and row["base_seed"] == seed]
            if len(rows) != DEDUPLICATED_GROUP_COUNT:
                raise RuntimeError(f"Incomplete sensitivity rows for k={k}, seed={seed}")
            sensitivity[str(k)]["seeds"][str(seed)] = {
                "query_groups": len(rows),
                "recall_at_60": _mean(row["recall_at_60"] for row in rows),
                "relevant_group_chunk_pairs_lost_relative_to_union": sum(row["lost_relevant_count"] for row in rows),
                "groups_with_lost_relevant": sum(row["lost_relevant_count"] > 0 for row in rows),
                "lost_from_mugi_group_chunk_pairs": sum(row["lost_from_mugi_count"] for row in rows),
                "lost_from_mugi_dense_group_chunk_pairs": sum(row["lost_from_mugi_dense_count"] for row in rows),
                "macro_relevant_fraction_lost": _mean(row["lost_relevant_count"] / len(relevance[row["group_id"]]) for row in rows),
                "groups_with_ranking_changed_from_primary_k60": sum(not row["same_ranking_as_primary_k60"] for row in rows),
                "groups_with_candidate_set_changed_from_primary_k60": sum(not row["same_candidate_set_as_primary_k60"] for row in rows),
            }
        seeds = sensitivity[str(k)]["seeds"]
        sensitivity[str(k)]["across_seeds"] = {
            key: _mean_min_max(summary[key] for summary in seeds.values())
            for key in ("recall_at_60", "relevant_group_chunk_pairs_lost_relative_to_union", "groups_with_lost_relevant", "lost_from_mugi_group_chunk_pairs", "lost_from_mugi_dense_group_chunk_pairs", "macro_relevant_fraction_lost", "groups_with_ranking_changed_from_primary_k60", "groups_with_candidate_set_changed_from_primary_k60")
        }
        sensitivity[str(k)]["query_groups_per_seed"] = DEDUPLICATED_GROUP_COUNT
    if not all(row["matches_saved_hybrid"] for row in sensitivity_rows if row["rrf_k"] == PRIMARY_RRF_K):
        raise RuntimeError("RRF k=60 sensitivity does not reproduce saved hybrid rankings")
    full_metrics = report
    if tuple(full_metrics["systems"]) != PRIMARY_FULL_SYSTEM_NAMES:
        raise RuntimeError("Primary full report does not contain exactly the 13 systems")
    for system in PRIMARY_FULL_SYSTEM_NAMES:
        saved = full_metrics["systems"][system]
        result = reranker_systems[system]
        if system in DETERMINISTIC_SYSTEMS:
            for metric in METRIC_NAMES:
                _close(result["aggregate"][f"post_{metric}"], saved["metrics"][metric], f"full report {system}/{metric}")
        else:
            if set(result["seeds"]) != {"0", "1", "2"}:
                raise RuntimeError(f"Missing stochastic seeds for {system}")
            result["aggregate"] = _aggregate_stochastic_summaries(result["seeds"])
            for seed, summary in result["seeds"].items():
                for metric in METRIC_NAMES:
                    _close(summary[f"post_{metric}"], saved["seeds"][seed]["metrics"][metric], f"full report {system}/seed{seed}/{metric}")
            for metric in METRIC_NAMES:
                _close(result["aggregate"][f"post_{metric}"]["mean"], saved["aggregate"]["metrics"][metric]["mean"], f"full aggregate {system}/{metric}")
    reranker_output = {
        "schema_version": 1,
        "analysis_type": "exploratory offline pre/post-reranker analysis of saved rankings",
        "query_groups": DEDUPLICATED_GROUP_COUNT,
        "stochastic_seeds": list(SEEDS),
        "systems": reranker_systems,
        "invariants": {
            "candidate_set_unchanged_for_every_system_group_seed": True,
            "pre_post_recall_at_60_equal_for_every_system_group_seed": True,
            "post_metrics_recomputed_from_saved_final_chunks_and_matched": True,
            "saved_post_metrics_match_deduplicated544_full_metrics": True,
            "new_reranker_calls": 0,
            "final_chunk_ids_source": "final_chunks[*].chunk_id; no separate top-level final_chunk_ids field exists",
            "transition_definition": "entered/left count groups with at least one relevant ID crossing the top-10 boundary; Hit gained/lost require a 0-to-1 or 1-to-0 group Hit@10 change",
        },
        "per_query_file": "reranker_before_after_per_query.jsonl",
    }
    write_json(output / "reranker_before_after.json", reranker_output)
    write_jsonl(output / "reranker_before_after_per_query.jsonl", reranker_per_query)
    mechanism_output = {
        "schema_version": 1,
        "analysis_type": "offline same-run/same-seed mechanism analysis; not a new retrieval system or independent experiment",
        "query_groups_per_seed": DEDUPLICATED_GROUP_COUNT,
        "seeds": mechanism_seed_summaries,
        "across_seeds": _across_seed_mechanism(mechanism_seed_summaries),
        "primary_rrf_k": PRIMARY_RRF_K,
        "limit": 60,
        "tie_breaking": "canonical chunk ID",
        "saved_hybrid_candidate_rankings_reproduced": True,
        "lineage_checks": lineage_checks,
        "union_diagnostic_warning": "Pre-fusion union Recall has no 60-ID cutoff and is not a registered retrieval system or confirmatory comparison.",
        "per_query_file": "mugi_hybrid_mechanism_per_query.jsonl",
    }
    write_json(output / "mugi_hybrid_mechanism.json", mechanism_output)
    write_jsonl(output / "mugi_hybrid_mechanism_per_query.jsonl", mechanism_rows)
    sensitivity_output = {
        "schema_version": 1,
        "analysis_type": "predeclared exploratory sensitivity grid; no model selection and no confirmatory significance claims",
        "grid_fixed_before_computation": list(RRF_GRID),
        "primary_rrf_k_remains": PRIMARY_RRF_K,
        "limit": 60,
        "fusion": "existing reciprocal_rank_fusion with one-based ranks and canonical-ID deterministic ties",
        "query_groups_per_seed": DEDUPLICATED_GROUP_COUNT,
        "stochastic_seeds": list(SEEDS),
        "k60_matches_every_saved_hybrid_candidate_ranking": True,
        "results_by_k": sensitivity,
        "per_query_file": "rrf_sensitivity_per_query.jsonl",
    }
    write_json(output / "rrf_sensitivity.json", sensitivity_output)
    write_jsonl(output / "rrf_sensitivity_per_query.jsonl", sensitivity_rows)
    controls_output = {
        "schema_version": 1,
        "analysis_type": "post-hoc exploratory offline controls for candidate-pool expansion; not new registered retrieval systems",
        "query_groups_per_seed": DEDUPLICATED_GROUP_COUNT,
        "stochastic_seeds": list(SEEDS),
        "primary_rrf_k_remains": PRIMARY_RRF_K,
        "algorithms_fixed_before_computation": {
            "top30_plus_top30": "MuGI[:30] followed by Dense[:30] IDs not already present; no tail filling beyond depth 30; maximum 60 unique IDs",
            "round_robin_mugi_first": "alternate MuGI then Dense by zero-based rank, skip already-seen IDs, stop at 60 unique IDs; no branch reversal selected by metrics",
        },
        "common_reranker_executed": False,
        "new_llm_or_retrieval_calls": 0,
        "metrics_scope": "pre-reranker candidate rankings on the same 544 groups and same seeds; common reranking preserves Recall@60 candidate coverage",
        "paired_effects": "Hybrid minus control within seed, then averaged across seeds within query group; W/T/L use 544 seed-averaged group effects",
        "significance": "descriptive exploratory effects only; no permutation p-values or confirmatory multiplicity claims",
        "controls": _summarize_rrf_pool_controls(control_rows),
        "per_query_file": "rrf_pool_controls_per_query.jsonl",
    }
    write_json(output / "rrf_pool_controls.json", controls_output)
    write_jsonl(output / "rrf_pool_controls_per_query.jsonl", control_rows)
    return {
        "reranker": reranker_output,
        "mechanism": mechanism_output,
        "sensitivity": sensitivity_output,
        "pool_controls": controls_output,
    }


def _independent_holm(raw: Mapping[str, float]) -> dict[str, float]:
    ordered = sorted(raw, key=raw.get)
    running = 0.0
    adjusted = {}
    for index, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - index) * raw[name]))
        adjusted[name] = running
    return adjusted


def write_primary_statistics(output: Path, report: dict) -> dict:
    stochastic_rows = [
        {
            "base_seed": row["base_seed"],
            "system": row["system"],
            "group_id": row["group_id"],
            "metrics": row["metrics"],
        }
        for row in report["per_query"]
        if row["system"] in STOCHASTIC_SYSTEMS
    ]
    deterministic_rows = [
        {
            "base_seed": row["base_seed"],
            "system": row["system"],
            "group_id": row["group_id"],
            "metrics": row["metrics"],
        }
        for row in report["per_query"]
        if row["system"] == "B1W"
    ]
    rows = add_deterministic_baseline_rows(stochastic_rows, deterministic_rows)
    summary, per_seed, query_effects = compute_paired_statistics(
        rows,
        bootstrap_samples=10000,
        permutation_samples=10000,
    )
    write_json(output / "paired_statistics.json", summary)
    write_jsonl(output / "statistics_input.jsonl", rows)
    write_jsonl(output / "paired_per_seed.jsonl", per_seed)
    write_jsonl(output / "query_effects.jsonl", query_effects)
    by_key = {
        (row["base_seed"], row["system"], row["group_id"]): row["metrics"]
        for row in stochastic_rows
    }
    supplementary = []
    for seed in SEEDS:
        for group_id in sorted({row["group_id"] for row in stochastic_rows}):
            for system_a, system_b in itertools.combinations(SOURCE_STOCHASTIC_SYSTEMS, 2):
                metrics_a = by_key[seed, system_a, group_id]
                metrics_b = by_key[seed, system_b, group_id]
                supplementary.append(
                    {
                        "base_seed": seed,
                        "group_id": group_id,
                        "system_a": system_a,
                        "system_b": system_b,
                        "delta_a_minus_b": {
                            metric: metrics_a[metric] - metrics_b[metric]
                            for metric in METRIC_NAMES
                        },
                    }
                )
    supplementary.sort(
        key=lambda row: (
            row["base_seed"], row["group_id"], row["system_a"], row["system_b"]
        )
    )
    write_jsonl(output / "supplementary_pairwise.jsonl", supplementary)
    return summary


def write_strict_adore_sensitivity(root: Path, output: Path, report: dict) -> dict:
    config, _ = load_config(root / "configs/retrieval_eval.yaml")
    groups = build_deduplicated_groups(config)
    strict_dir = root / "var/benchmark/final/evaluation/retrieval/full_primary_np3_mtp2_stochastic_seed0"
    strict = score_deduplicated_run(strict_dir, groups)
    stochastic_rows = [
        {
            "base_seed": 0,
            "system": "ADORE",
            "group_id": row["group_id"],
            "metrics": row["metrics"],
        }
        for row in strict["per_query"]
        if row["system"] == "ADORE"
    ]
    deterministic_rows = [
        {
            "base_seed": row["base_seed"],
            "system": row["system"],
            "group_id": row["group_id"],
            "metrics": row["metrics"],
        }
        for row in report["per_query"]
        if row["system"] == "B1W"
    ]
    rows = add_deterministic_baseline_rows(stochastic_rows, deterministic_rows)
    summary, _, _ = compute_paired_statistics(
        rows,
        bootstrap_samples=10000,
        permutation_samples=10000,
        comparisons=(("adore_strict_seed0_vs_b1w", "ADORE", "B1W"),),
    )
    summary["sensitivity"] = {
        "configuration": "original strict ADORE without length retry2",
        "query_groups": 544,
        "technical_failures": strict["system_summaries"]["ADORE"]["technical_failures"],
        "source_run": strict_dir.name,
        "source_adore_run": strict_dir.relative_to(root).as_posix(),
        "source_adore_manifest_sha256": strict["artifact_sha256"]["manifest.json"],
        "strict_adore_mean_recall60": strict["system_summaries"]["ADORE"]["metrics"]["Final_Recall@60"],
        "failed_groups_metric_policy": "zero",
        "seed_count": 1,
        "not_part_of_primary_three_seed_holm_family": True,
        "reason": "One-seed strict-ADORE sensitivity; primary seed0 uses the disclosed ADORE-retry2 composite.",
    }
    write_json(output / "strict_adore_sensitivity.json", summary)
    return summary


def audit_statistics(root: Path, output: Path, report: dict) -> dict:
    stats_dir = output
    summary = _read_json(stats_dir / "paired_statistics.json")
    protocol = summary["protocol"]
    required_protocol = {
        "query_count": 544,
        "seed_count": 3,
        "seeds_are_not_independent_query_samples": True,
        "bootstrap_samples": 10000,
        "permutation_samples": 10000,
    }
    for key, expected in required_protocol.items():
        if protocol.get(key) != expected:
            raise RuntimeError(f"Primary statistical protocol mismatch: {key}")
    comparisons = summary["comparisons"]
    if len(comparisons) != 7 or tuple(row["comparison"] for row in comparisons) != tuple(row[0] for row in COMPARISONS):
        raise RuntimeError("Primary comparisons are not the seven predefined comparisons")
    rows = read_jsonl(stats_dir / "statistics_input.jsonl")
    by_key = {}
    groups_by_system = defaultdict(set)
    for row in rows:
        key = (row["base_seed"], row["system"], row["group_id"])
        if key in by_key:
            raise RuntimeError(f"Duplicate statistical input row: {key}")
        by_key[key] = row["metrics"]
        groups_by_system[row["system"]].add(row["group_id"])
    if len(rows) != 16320:
        raise RuntimeError("Unexpected statistics input row count")
    all_groups = set(groups_by_system["ADORE"])
    if len(all_groups) != 544:
        raise RuntimeError("Primary statistics do not use 544 groups")
    for system, groups in groups_by_system.items():
        if groups != all_groups:
            raise RuntimeError(f"System group coverage differs for {system}")
        for seed in SEEDS:
            seed_groups = {group for s, name, group in by_key if name == system and s == seed}
            if seed_groups != all_groups:
                raise RuntimeError(f"Missing same-seed statistical groups for {system}/{seed}")
    saved_query = {
        (row["comparison"], row["group_id"], row["metric"]): row["seed_averaged_delta_a_minus_b"]
        for row in read_jsonl(stats_dir / "query_effects.jsonl")
    }
    saved_seed = {
        (row["comparison"], row["base_seed"], row["group_id"], row["metric"]): row["delta_a_minus_b"]
        for row in read_jsonl(stats_dir / "paired_per_seed.jsonl")
    }
    if len(saved_query) != 7 * 544 * 4 or len(saved_seed) != 7 * 3 * 544 * 4:
        raise RuntimeError("Incomplete saved per-seed or query-effect rows")
    recomputed_raw = {metric: {} for metric in METRIC_NAMES}
    max_effect_error = 0.0
    max_ci_error = 0.0
    max_p_error = 0.0
    for comparison_index, comparison in enumerate(comparisons):
        name, system_a, system_b = comparison["comparison"], comparison["system_a"], comparison["system_b"]
        if comparison["query_groups"] != 544 or comparison["seeds"] != [0, 1, 2]:
            raise RuntimeError(f"Comparison lineage mismatch: {name}")
        groups = sorted(all_groups)
        for metric_index, metric in enumerate(METRIC_NAMES):
            per_seed = {}
            for seed in SEEDS:
                deltas = []
                for group in groups:
                    delta = by_key[seed, system_a, group][metric] - by_key[seed, system_b, group][metric]
                    expected = saved_seed[name, seed, group, metric]
                    max_effect_error = max(max_effect_error, abs(delta - expected))
                    deltas.append(delta)
                per_seed[seed] = deltas
                _close(_mean(deltas), comparison["metrics"][metric]["per_seed_mean_deltas"][str(seed)], f"per-seed effect {name}/{metric}/{seed}")
            query_deltas = np.array(
                [_mean(per_seed[seed][index] for seed in SEEDS) for index in range(len(groups))],
                dtype=np.float64,
            )
            for group, delta in zip(groups, query_deltas):
                expected = saved_query[name, group, metric]
                max_effect_error = max(max_effect_error, abs(float(delta) - expected))
            observed = float(query_deltas.mean())
            saved_metric = comparison["metrics"][metric]
            _close(observed, saved_metric["mean_delta"], f"effect {name}/{metric}")
            rng = np.random.default_rng([20251217, comparison_index, metric_index])
            indices = rng.integers(0, len(groups), size=(10000, len(groups)))
            bootstrap = query_deltas[indices].mean(axis=1)
            signs = rng.choice(np.array([-1.0, 1.0]), size=(10000, len(groups)))
            permuted = (signs * query_deltas).mean(axis=1)
            ci = [float(np.percentile(bootstrap, 2.5)), float(np.percentile(bootstrap, 97.5))]
            p_value = (1 + int(np.count_nonzero(np.abs(permuted) >= abs(observed)))) / 10001
            max_ci_error = max(max_ci_error, *(abs(a - b) for a, b in zip(ci, saved_metric["bootstrap_95_ci"])))
            max_p_error = max(max_p_error, abs(p_value - saved_metric["permutation_p"]))
            recomputed_raw[metric][name] = p_value
            wins = int(np.count_nonzero(query_deltas > 0))
            ties = int(np.count_nonzero(query_deltas == 0))
            losses = int(np.count_nonzero(query_deltas < 0))
            if (wins, ties, losses) != (saved_metric["query_wins"], saved_metric["query_ties"], saved_metric["query_losses"]):
                raise RuntimeError(f"W/T/L mismatch for {name}/{metric}")
    max_holm_error = 0.0
    for metric in METRIC_NAMES:
        adjusted = _independent_holm(recomputed_raw[metric])
        for comparison in comparisons:
            name = comparison["comparison"]
            saved = comparison["metrics"][metric]["holm_adjusted_p"]
            max_holm_error = max(max_holm_error, abs(adjusted[name] - saved))
    for label, value, tolerance in (
        ("per-query and per-seed effect", max_effect_error, 1e-12),
        ("bootstrap CI", max_ci_error, 1e-12),
        ("permutation p", max_p_error, 1e-12),
        ("Holm p", max_holm_error, 1e-12),
    ):
        if value > tolerance:
            raise RuntimeError(f"Independent statistical audit failed for {label}: {value}")
    supplementary = read_jsonl(output / "supplementary_pairwise.jsonl")
    supplementary_keys = {
        (row["base_seed"], row["group_id"], row["system_a"], row["system_b"])
        for row in supplementary
    }
    pair_names = {(row["system_a"], row["system_b"]) for row in supplementary}
    if len(supplementary) != 58752 or len(supplementary_keys) != 58752 or len(pair_names) != 36:
        raise RuntimeError("Supplementary 36-pair aggregate is incomplete or duplicated")
    if any(any(key in row for key in ("permutation_p", "holm_adjusted_p", "bootstrap_95_ci")) for row in supplementary):
        raise RuntimeError("Unexpected inferential fields in supplementary raw-pair artifact")
    strict = _read_json(output / "strict_adore_sensitivity.json")
    if strict["protocol"]["query_count"] != 544 or strict["protocol"]["seed_count"] != 1 or len(strict["comparisons"]) != 1:
        raise RuntimeError("Strict ADORE sensitivity scope differs from one-seed 544-group analysis")
    if not strict.get("sensitivity", {}).get("not_part_of_primary_three_seed_holm_family"):
        raise RuntimeError("Strict ADORE sensitivity is not explicitly outside the primary Holm family")
    full_metrics = report
    smoke = _read_json(root / ANALYSIS_RELATIVE / "smoke_full_comparison.json")
    smoke_full_scope = []
    for system in ("MuGI-Hybrid-RRF", "MuGI-Dense-Jina"):
        smoke_full_scope.append(
            {
                "system": system,
                "smoke32": smoke["systems"][system]["smoke"],
                "original_full548": smoke["systems"][system]["full"],
                "deduplicated_full544": full_metrics["systems"][system]["aggregate"]["metrics"]["Final_Recall@60"]["mean"],
            }
        )
    result = {
        "schema_version": 1,
        "status": "passed",
        "independent_recalculation": {
            "within_seed_effects": True,
            "seed_averaged_within_query_group_before_inference": True,
            "independent_unit": "query group",
            "query_groups": 544,
            "stochastic_seeds": [0, 1, 2],
            "seeds_do_not_inflate_sample_size": True,
            "bootstrap_resamples": 10000,
            "bootstrap_unit": "query groups sampled with replacement",
            "bootstrap_interval": "2.5th/97.5th percentile 95% CI",
            "permutations": 10000,
            "permutation_test": "two-sided sign-flip over seed-averaged query effects with plus-one correction",
            "raw_and_holm_p_saved": True,
            "holm_family": "seven predefined comparisons separately for each of four metrics",
            "maximum_absolute_errors": {
                "per_seed_and_query_effects": max_effect_error,
                "bootstrap_ci": max_ci_error,
                "raw_permutation_p": max_p_error,
                "holm_adjusted_p": max_holm_error,
            },
        },
        "confirmatory": {
            "comparison_count": 7,
            "comparisons": [row["comparison"] for row in comparisons],
            "primary_metric": "Final_Recall@60",
        },
        "exploratory": [
            "RRF k sensitivity grid",
            "RRF top30+top30 and round-robin pool controls",
            "smoke/full contrasts",
            "pre/post-reranker analysis",
            "strict ADORE seed0 sensitivity outside the primary seven-comparison Holm family",
            "supplementary 36-pair raw same-seed aggregate",
        ],
        "exploratory_smoke_full_scope": {
            "note": "Smoke32, original full548 execution and deduplicated544 scoring are reported separately; no new full run is implied.",
            "items": smoke_full_scope,
        },
        "supplementary_36_pair": {
            "path": "supplementary_pairwise.jsonl",
            "rows": len(supplementary),
            "unique_pairs": len(pair_names),
            "contains_only_raw_same_seed_differences": True,
            "used_for_confirmatory_claims": False,
        },
        "synthetic_reference_test": "tests/test_paired_statistics.py::test_seed_averaging_differs_from_seed_query_pseudoreplication",
        "source_artifacts": {
            name: _record(root, stats_dir / name)
            for name in ("paired_statistics.json", "statistics_input.jsonl", "paired_per_seed.jsonl", "query_effects.jsonl")
        },
    }
    write_json(output / "statistical_audit.json", result)
    return result


def verify_final_integrity(root: Path, output: Path, input_integrity: dict, source_manifest: dict) -> dict:
    mismatches = []
    records = list(input_integrity["protected_files"])
    for collection in (source_manifest["run_lineage"], source_manifest["composite_components"]):
        for run in collection.values():
            records.append(run["manifest"])
            records.extend(run["artifacts"].values())
    records.extend(source_manifest.get("analysis_artifacts", {}).values())
    for record in records:
        path = root / record["path"]
        actual = file_sha256(path)
        if actual != record["sha256"]:
            mismatches.append({"path": record["path"], "before": record["sha256"], "after": actual})
    if mismatches:
        raise RuntimeError(f"Protected inputs changed during analysis: {mismatches[:5]}")
    result = {
        "schema_version": 1,
        "status": "passed",
        "git_commit_at_completion": _git_commit(root),
        "protected_file_checks": len(records),
        "protected_hashes_unchanged": True,
        "primary_report_unchanged": file_sha256(root / source_manifest["primary_analysis"]) == source_manifest["primary_analysis_sha256"],
        "new_llm_calls": 0,
        "new_full_retrieval_runs": 0,
        "new_adore_runs": 0,
    }
    if not result["primary_report_unchanged"]:
        raise RuntimeError("Primary deduplicated report changed")
    write_json(output / "final_integrity.json", result)
    return result


def write_sha256sums(output: Path) -> None:
    files = sorted(path for path in output.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
    content = "".join(f"{file_sha256(path)}  {path.relative_to(output).as_posix()}\n" for path in files)
    (output / "SHA256SUMS").write_text(content, encoding="utf-8")


def build_article_supplement(root: Path, output: Path, deduplicated_report: Path) -> None:
    root = root.resolve()
    output = output.resolve()
    output.relative_to(root)
    if output.exists():
        raise FileExistsError(f"Supplement destination already exists: {output}")
    report = _read_json(deduplicated_report)
    if report.get("query_groups") != DEDUPLICATED_GROUP_COUNT or report.get("source_query_groups") != GROUP_COUNT:
        raise RuntimeError("Deduplicated report must map 548 source groups to 544 scoring groups")
    if report.get("grouping_protocol") != "punctuation-stripped-representative-union-qrels":
        raise RuntimeError("Unexpected deduplicated grouping protocol")
    output.mkdir(parents=True)
    packaged_report = output / DEDUPLICATED_REPORT_NAME
    write_json(packaged_report, report)
    input_integrity = write_input_integrity(root, output)
    pairs, source_manifest = discover_run_lineage(root, output, report, packaged_report)
    relevance, group_metadata = build_deduplicated_relevance(root)
    write_dataset_assets(root, output, relevance, group_metadata)
    audit_reranker_input_tokens(root, output, relevance, group_metadata)
    analyze_runs(root, output, pairs, relevance, group_metadata, report)
    write_primary_statistics(output, report)
    write_strict_adore_sensitivity(root, output, report)
    audit_statistics(root, output, report)
    from retrieval_eval.article_supplement_report import write_publication_files

    write_publication_files(root, output, source_manifest)
    verify_final_integrity(root, output, input_integrity, source_manifest)
    write_sha256sums(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--deduplicated-report", required=True)
    args = parser.parse_args()
    build_article_supplement(
        Path(args.root),
        Path(args.output),
        Path(args.deduplicated_report),
    )
    print(json.dumps({"status": "complete", "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
