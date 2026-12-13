from __future__ import annotations

import argparse
import json
from pathlib import Path

from retrieval_eval.io import read_jsonl, write_json, write_jsonl
from retrieval_eval.provenance import canonical_json_bytes, canonical_sha256


SYSTEM_FILES = {
    "Query2doc": "src/retrieval_eval/query2doc.py",
    "CSQE": "src/retrieval_eval/csqe.py",
    "MuGI": "src/retrieval_eval/mugi.py",
    "HyDE": "src/retrieval_eval/hyde.py",
    "ADORE": "src/retrieval_eval/adore.py",
    "AR-1": "src/retrieval_eval/ar1.py",
    "AR-1-QA": "src/retrieval_eval/ar1_qa.py",
}
MANIFEST_KEYS = {"ADORE": "adore", "AR-1": "ar1", "AR-1-QA": "ar1_qa"}


def _identity_key(system: str, identity: dict) -> str:
    normalized = {
        "system": system,
        "query": identity.get("query"),
        "role": identity.get("role"),
        "step": identity.get("step"),
        "round_idx": identity.get("round_idx"),
        "call_index": identity.get("call_index"),
        "retry": identity.get("retry", 0),
        "chunk_id": identity.get("chunk_id"),
    }
    return canonical_json_bytes(normalized).decode("utf-8")


def _record(system: str, identity: dict, output, kind: str, sequence: tuple, seed=None) -> dict:
    return {
        "system": system,
        "call_identity": dict(identity),
        "seed": seed,
        "sequence": sequence,
        "output": output,
        "output_kind": kind,
        "output_sha256": canonical_sha256(output) if output is not None else None,
        "request_sha256": None,
        "raw_response_available": False,
    }


def _trace_calls(run_dir: Path) -> dict[str, dict[str, dict]]:
    traces = read_jsonl(run_dir / "traces.jsonl")
    query_by_group = {
        row["group_id"]: row["query"] for row in read_jsonl(run_dir / "predictions.jsonl")
    }
    result = {}
    for system in ("Query2doc", "CSQE", "MuGI"):
        calls = {}
        rows = [row for row in traces if row.get("system") == system]
        for query_index, row in enumerate(rows):
            trace = row["retriever_trace"]
            identities = trace["call_identities"]
            if system == "Query2doc":
                outputs = [trace["pseudo_documents"]]
            elif system == "CSQE":
                outputs = [trace["keqe_responses"], trace["csqe_responses"]]
            else:
                outputs = [[item] for item in trace["pseudo_references"]]
            for identity, output, seed in zip(identities, outputs, trace["seeds"]):
                identity = {**identity, "chunk_id": identity.get("chunk_id")}
                stage = identity.get("step", 0)
                sequence = (
                    query_index,
                    identity.get("call_index", 0),
                    str(stage),
                    identity.get("retry", 0),
                )
                record = _record(
                    system,
                    identity,
                    output,
                    "accepted_normalized_content",
                    sequence,
                    seed,
                )
                calls[_identity_key(system, identity)] = record
        result[system] = calls
    hyde_calls = {}
    config = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    count = config["retrieval"]["hyde"]["num_hypothetical_documents"]
    for query_index, row in enumerate(row for row in traces if row.get("system") == "HyDE"):
        query = query_by_group[row["group_id"]]
        for index in range(count):
            identity = {
                "query": query,
                "step": "generation",
                "role": "hyde",
                "call_index": index,
                "retry": 0,
                "chunk_id": None,
            }
            hyde_calls[_identity_key("HyDE", identity)] = _record(
                "HyDE", identity, None, "missing", (query_index, index), None
            )
    result["HyDE"] = hyde_calls
    return result


def _manifest_calls(run_dir: Path, system: str) -> dict[str, dict]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    traces = [row for row in read_jsonl(run_dir / "traces.jsonl") if row.get("system") == system]
    query_by_group = {
        row["group_id"]: row["query"]
        for row in read_jsonl(run_dir / "predictions.jsonl")
        if row.get("system") == system
    }
    query_order = {
        query_by_group[row["group_id"]]: index for index, row in enumerate(traces)
    }
    by_query = {
        query_by_group[row["group_id"]]: row.get("retriever_trace", {}) for row in traces
    }
    attempts = {}
    if system in {"AR-1", "AR-1-QA"}:
        for trace in by_query.values():
            for field in ("action_attempts", "qa_attempts"):
                for attempt in trace.get(field, []):
                    identity = attempt["identity"]
                    attempts[_identity_key(system, identity)] = attempt.get("raw_output")
    generation = manifest["retrieval"][MANIFEST_KEYS[system]]["generation"]
    records = {}
    for call in generation.get("call_seeds", []):
        identity = {
            key: call.get(key)
            for key in ("query", "step", "round_idx", "role", "call_index", "retry", "chunk_id")
            if key in call or key in {"retry", "chunk_id"}
        }
        key = _identity_key(system, identity)
        query = identity.get("query")
        output = None
        kind = "missing"
        if system in {"AR-1", "AR-1-QA"}:
            output = attempts.get(key)
            kind = "raw_content_before_json_parse" if output is not None else "missing"
        else:
            trace = by_query.get(query, {})
            rounds = {item.get("round_idx"): item for item in trace.get("rounds", [])}
            round_row = rounds.get(identity.get("round_idx"), {})
            if identity.get("role") == "reformulator":
                refs = round_row.get("pseudo_refs", [])
                index = identity.get("call_index", 0)
                if 0 <= index < len(refs):
                    output = refs[index]
                    kind = "accepted_normalized_content"
            elif identity.get("role") == "judge":
                judged = round_row.get("judge_results", {}).get(identity.get("chunk_id"))
                if isinstance(judged, dict):
                    output = judged.get("raw_output")
                    kind = "stripped_content_or_combined_retry"
        round_order = identity.get("round_idx", identity.get("step", 0))
        role_order = 0 if identity.get("role") == "reformulator" else 1
        sequence = (
            query_order.get(query, 10**9),
            round_order if isinstance(round_order, int) else str(round_order),
            role_order,
            identity.get("call_index", 0),
            identity.get("retry", 0),
        )
        records[key] = _record(system, identity, output, kind, sequence, call.get("seed"))
    return records


def _load_calls(run_dir: Path) -> dict[str, dict[str, dict]]:
    path = run_dir / "llm_calls.jsonl"
    if not path.is_file():
        result = _trace_calls(run_dir)
        for system in MANIFEST_KEYS:
            result[system] = _manifest_calls(run_dir, system)
        return result
    result = {system: {} for system in SYSTEM_FILES}
    for index, saved in enumerate(read_jsonl(path)):
        system = saved["system"]
        identity = saved["call_identity"]
        raw_response = saved.get("raw_response")
        output = None
        if isinstance(raw_response, dict):
            output = raw_response.get("choices")
        record = _record(
            system,
            identity,
            output,
            "raw_response_choices" if output is not None else "missing",
            (index,),
            saved.get("effective_request", {}).get("http_json", {}).get("seed"),
        )
        record["request_sha256"] = saved.get("request_sha256")
        record["raw_response_available"] = raw_response is not None
        result[system][_identity_key(system, identity)] = record
    return result


def audit_runs(left_dir: Path, right_dir: Path) -> tuple[dict, list[dict]]:
    left = _load_calls(left_dir)
    right = _load_calls(right_dir)
    left_manifest = json.loads((left_dir / "manifest.json").read_text(encoding="utf-8"))
    right_manifest = json.loads((right_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = {
        "schema_version": 1,
        "left_run": str(left_dir),
        "right_run": str(right_dir),
        "classification": {
            "1": "same payload + same output",
            "2": "same payload + different output",
            "3": "different payload",
            "4": "uncomparable because required artifacts are missing",
        },
        "systems": {},
    }
    rows_output = []
    for system in SYSTEM_FILES:
        left_calls = left.get(system, {})
        right_calls = right.get(system, {})
        keys = sorted(
            set(left_calls) | set(right_calls),
            key=lambda key: (
                (left_calls.get(key) or right_calls[key])["sequence"],
                key,
            ),
        )
        counts = {"1": 0, "2": 0, "3": 0, "4": 0}
        output_counts = {"same": 0, "different": 0, "missing": 0}
        first_divergent = None
        for key in keys:
            left_call = left_calls.get(key)
            right_call = right_calls.get(key)
            missing = []
            if left_call is None or right_call is None:
                missing.append("matching call identity in the other run")
            if not left_call or not left_call.get("request_sha256"):
                missing.append("left actual effective request and request_sha256")
            if not right_call or not right_call.get("request_sha256"):
                missing.append("right actual effective request and request_sha256")
            if not left_call or not left_call.get("raw_response_available"):
                missing.append("left full raw response before normalization/parsing")
            if not right_call or not right_call.get("raw_response_available"):
                missing.append("right full raw response before normalization/parsing")
            output_equal = None
            if left_call and right_call and left_call["output"] is not None and right_call["output"] is not None:
                output_equal = left_call["output"] == right_call["output"]
            if output_equal is True:
                output_counts["same"] += 1
            elif output_equal is False:
                output_counts["different"] += 1
            else:
                output_counts["missing"] += 1
            if output_equal is None and (left_call and right_call):
                missing.append("comparable response choices/output content")
            if not missing:
                if left_call["request_sha256"] != right_call["request_sha256"]:
                    category = 3
                else:
                    category = 1 if output_equal else 2
            else:
                category = 4
            counts[str(category)] += 1
            row = {
                "system": system,
                "call_identity": (left_call or right_call)["call_identity"],
                "left_seed": left_call.get("seed") if left_call else None,
                "right_seed": right_call.get("seed") if right_call else None,
                "left_request_sha256": left_call.get("request_sha256") if left_call else None,
                "right_request_sha256": right_call.get("request_sha256") if right_call else None,
                "left_output_sha256": left_call.get("output_sha256") if left_call else None,
                "right_output_sha256": right_call.get("output_sha256") if right_call else None,
                "saved_output_equal": output_equal,
                "saved_output_kind": {
                    "left": left_call.get("output_kind") if left_call else None,
                    "right": right_call.get("output_kind") if right_call else None,
                },
                "category": category,
                "missing_artifacts": sorted(set(missing)),
            }
            rows_output.append(row)
            if output_equal is False and first_divergent is None:
                first_divergent = {
                    "call_identity": row["call_identity"],
                    "left_seed": row["left_seed"],
                    "right_seed": row["right_seed"],
                    "left_output_sha256": row["left_output_sha256"],
                    "right_output_sha256": row["right_output_sha256"],
                    "left_output_excerpt": str(left_call["output"])[:1000],
                    "right_output_excerpt": str(right_call["output"])[:1000],
                    "exact_request_comparison": "unavailable",
                }
        source_path = SYSTEM_FILES[system]
        left_source = left_manifest.get("source_sha256", {}).get(source_path)
        right_source = right_manifest.get("source_sha256", {}).get(source_path)
        summary["systems"][system] = {
            "left_calls": len(left_calls),
            "right_calls": len(right_calls),
            "matched_identities": len(set(left_calls) & set(right_calls)),
            "left_only": len(set(left_calls) - set(right_calls)),
            "right_only": len(set(right_calls) - set(left_calls)),
            "categories": counts,
            "saved_output_comparison": output_counts,
            "first_divergent_call": first_divergent,
            "implementation_source_sha256": {
                "left": left_source,
                "right": right_source,
                "equal": left_source == right_source,
            },
        }
    return summary, rows_output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Audit directory already exists: {output}")
    summary, rows = audit_runs(Path(args.left).resolve(), Path(args.right).resolve())
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    write_jsonl(output / "calls.jsonl", rows)
    print(json.dumps({"audit_dir": str(output), "systems": summary["systems"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
