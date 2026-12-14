import json
import math
import statistics
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from retrieval_eval.adore import adore_call_seed
from retrieval_eval.csqe import CSQESettings, LlamaCppCSQEGenerator
from retrieval_eval.csqe_dense import CSQEDenseJinaRetriever
from retrieval_eval.dataset import load_benchmark
from retrieval_eval.hyde import HyDESettings, LlamaCppHyDEGenerator
from retrieval_eval.io import write_json, write_jsonl
from retrieval_eval.provenance import (
    LLMScheduler,
    canonical_sha256,
    finish_call_record,
    start_call_record,
)
from retrieval_eval.query2doc import LlamaCppQuery2docGenerator, Query2docSettings
from retrieval_eval.query2doc_dense import Query2docDenseRetriever, Query2docDenseSettings
from retrieval_eval.mugi_dense import MuGIDenseJinaRetriever
from retrieval_eval.mugi import LlamaCppMuGIGenerator, MuGISettings
from retrieval_eval.mugi_hybrid import MuGIHybridRRFRetriever
from retrieval_eval.repro_audit import audit_runs
from retrieval_eval.seed_aggregate import aggregate_seed_runs
from retrieval_eval.systems import (
    ADORERetriever,
    ChunkDatabase,
    Query2docRetriever,
    build_systems,
)
from retrieval_eval.types import DocumentScore, InRunSource
from retrieval_eval.runner import (
    METRIC_NAMES,
    PRIMARY_FULL_SYSTEM_NAMES,
    run_evaluation,
)


class FakeResponse:
    status_code = 200

    def __init__(self, text):
        self.payload = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text},
                }
            ]
        }

    def json(self):
        return self.payload


def test_primary_full_matrix_excludes_ar_and_keeps_dependency_order() -> None:
    assert len(PRIMARY_FULL_SYSTEM_NAMES) == 13
    assert "AR-1" not in PRIMARY_FULL_SYSTEM_NAMES
    assert "AR-1-QA" not in PRIMARY_FULL_SYSTEM_NAMES
    positions = {name: index for index, name in enumerate(PRIMARY_FULL_SYSTEM_NAMES)}
    assert positions["Query2doc"] < positions["Query2doc-Dense-Jina"]
    assert positions["CSQE"] < positions["CSQE-Dense-Jina"]
    assert positions["MuGI"] < positions["MuGI-Dense-Jina"]
    assert positions["MuGI-Dense-Jina"] < positions["MuGI-Hybrid-RRF"]


def test_base_seed_zero_preserves_and_one_two_change_all_llm_seed_schedules(
    benchmark_config,
) -> None:
    store = ChunkDatabase.load(benchmark_config.chunks_path)
    systems_by_seed = {
        seed: build_systems(
            benchmark_config.model_copy(update={"base_seed": seed}), store
        )
        for seed in (0, 1, 2)
    }
    assert len(
        {
            id(systems_by_seed[0][name].llm_scheduler)
            for name in ("Query2doc", "CSQE", "ADORE", "MuGI", "HyDE")
        }
    ) == 1
    for name in ("Query2doc", "CSQE", "MuGI", "HyDE"):
        assert [systems_by_seed[seed][name].generator.config.seed for seed in (0, 1, 2)] == [
            0,
            1,
            2,
        ]
        assert [systems_by_seed[seed][name].generator.config.base_seed for seed in (0, 1, 2)] == [
            0,
            1,
            2,
        ]
    assert [systems_by_seed[seed]["ADORE"].client.config.base_seed for seed in (0, 1, 2)] == [
        0,
        1,
        2,
    ]
    assert [systems_by_seed[seed]["AR-1"].ar1_config.seed for seed in (0, 1, 2)] == [0, 1, 2]
    assert [systems_by_seed[seed]["AR-1-QA"].ar1_qa_config.seed for seed in (0, 1, 2)] == [0, 1, 2]
    identity = {
        "query": "Какой документ является основанием для завершения проекта на региональном уровне?",
        "round_idx": 1,
        "role": "reformulator",
        "call_index": 0,
        "retry": 0,
        "chunk_id": None,
    }
    assert adore_call_seed(**identity) == 1015899897
    seeds = [adore_call_seed(**identity, base_seed=seed) for seed in (0, 1, 2)]
    assert seeds == [1015899897, 1015899898, 1015899899]
    assert len(set(seeds)) == 3


def test_provenance_has_stable_identity_effective_request_and_raw_response() -> None:
    posts = []

    def post(url, headers, json, timeout):
        posts.append(json)
        return FakeResponse(f"response-{json['seed']}")

    records = []
    for base_seed in (0, 1, 2):
        generator = LlamaCppQuery2docGenerator(
            Query2docSettings(seed=base_seed, base_seed=base_seed), post=post
        )
        assert generator.generate("Запрос") == [f"response-{base_seed}"]
        assert len(generator.provenance_records) == 1
        records.append(generator.provenance_records[0])
    identities = [record["call_identity"] for record in records]
    assert identities[0] == identities[1] == identities[2]
    assert [record["effective_request"]["http_json"] for record in records] == posts
    assert len({record["effective_request"]["http_json"]["seed"] for record in records}) == 3
    assert len({record["request_sha256"] for record in records}) == 3
    for record in records:
        assert record["request_sha256"] == canonical_sha256(record["effective_request"])
        assert record["response_sha256"] == canonical_sha256(record["raw_response"])
        assert record["raw_response"]["choices"][0]["message"]["content"].startswith(
            "response-"
        )


def test_shared_scheduler_caps_nested_system_pools_and_preserves_output_order() -> None:
    scheduler = LLMScheduler(3)

    class Response:
        status_code = 200

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    def post(url, headers, json, timeout):
        time.sleep(0.02)
        return Response(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": str(json["seed"])},
                    }
                    for _ in range(json["n"])
                ]
            }
        )

    mugi = LlamaCppMuGIGenerator(MuGISettings(), post=post, scheduler=scheduler)
    hyde = LlamaCppHyDEGenerator(HyDESettings(), post=post, scheduler=scheduler)
    csqe = LlamaCppCSQEGenerator(CSQESettings(), post=post, scheduler=scheduler)
    mugi_refs, hyde_docs, csqe_outputs = scheduler.map(
        lambda job: job(),
        [
            lambda: mugi.generate("MuGI query"),
            lambda: hyde.generate("HyDE query"),
            lambda: csqe.generate("CSQE query", ["document"]),
        ],
    )
    assert mugi_refs == ["0", "1", "2", "3", "4"]
    assert hyde_docs == [str(index) for index in range(8)]
    assert csqe_outputs == (["0", "0"], ["1", "1"])
    snapshot = scheduler.snapshot()
    assert snapshot["max_observed_in_flight"] == 3
    assert snapshot["started_calls"] == snapshot["completed_calls"] == 15
    assert snapshot["unique_call_identities"] == 15
    assert snapshot["duplicate_rejections"] == 0
    assert snapshot["active_calls"] == 0


def test_scheduler_rejects_duplicate_identity() -> None:
    scheduler = LLMScheduler(3)
    identity = {"query": "q", "role": "r", "call_index": 0, "retry": 0}
    with scheduler.slot("Query2doc", identity):
        pass
    with pytest.raises(ValueError, match="Duplicate LLM call identity"):
        with scheduler.slot("Query2doc", identity):
            pass
    snapshot = scheduler.snapshot()
    assert snapshot["started_calls"] == snapshot["completed_calls"] == 1
    assert snapshot["duplicate_rejections"] == 1


def test_request_hash_excludes_transport_measurements() -> None:
    identity = {"query": "q", "role": "r", "call_index": 0, "retry": 0}
    record = start_call_record("Query2doc", identity, {"messages": [], "seed": 0})
    original = record["request_sha256"]
    record["latency_ms"] = 123
    record["artifact_path"] = "/not/part/of/request"
    assert record["request_sha256"] == original
    finish_call_record(record, 200, {"choices": []})
    assert record["http_status"] == 200


def test_dependent_binding_rejects_cross_seed_and_records_same_seed_lineage(
    tmp_path: Path,
) -> None:
    settings = Query2docDenseSettings(
        source_run_dir=tmp_path / "forbidden",
        query2doc_config=Query2docSettings(seed=1, base_seed=1),
        prompt_sha256="prompt",
        llm_artifact_path="model",
        llm_artifact_size_bytes=1,
        llm_artifact_sha256="hash",
        base_seed=1,
    )
    target = Query2docDenseRetriever(object(), settings)
    with pytest.raises(ValueError, match="different base_seed"):
        target.bind_in_run_source(InRunSource("Query2doc", 0))
    source = InRunSource("Query2doc", 1)
    target.bind_in_run_source(source)
    assert target.source_artifact_manifest["mode"] == "in-run"
    assert target.source_artifact_manifest["base_seed"] == 1


def test_every_dependent_binding_rejects_cross_seed_sources() -> None:
    for retriever_class, source_name in (
        (Query2docDenseRetriever, "Query2doc"),
        (CSQEDenseJinaRetriever, "CSQE"),
        (MuGIDenseJinaRetriever, "MuGI"),
    ):
        target = SimpleNamespace(settings=SimpleNamespace(base_seed=1))
        with pytest.raises(ValueError, match="different base_seed"):
            retriever_class.bind_in_run_source(target, InRunSource(source_name, 0))
    hybrid = SimpleNamespace(settings=SimpleNamespace(base_seed=1))
    with pytest.raises(ValueError, match="different base_seed"):
        MuGIHybridRRFRetriever.bind_in_run_sources(
            hybrid, InRunSource("MuGI", 1), InRunSource("MuGI-Dense-Jina", 2)
        )


def test_parallel_retrievers_use_thread_local_traces() -> None:
    for retriever_class in (Query2docRetriever, ADORERetriever):
        retriever = object.__new__(retriever_class)
        retriever._trace_local = threading.local()
        barrier = threading.Barrier(3)
        observed = {}
        observed_lock = threading.Lock()

        def write_trace(index: int) -> None:
            retriever.last_trace = {"original_query": f"q{index}"}
            barrier.wait()
            with observed_lock:
                observed[index] = retriever.last_trace["original_query"]

        threads = [threading.Thread(target=write_trace, args=(index,)) for index in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert observed == {index: f"q{index}" for index in range(3)}


def test_parallel_query_groups_keep_reranker_serial_and_save_provenance(
    benchmark_config, tmp_path: Path
) -> None:
    scheduler = LLMScheduler(3)

    class Retriever:
        llm_scheduler = scheduler

        def __init__(self):
            self.provenance_records = []
            self.last_trace = None

        def retrieve(self, query, top_k):
            identity = {
                "query": query,
                "step": "generation",
                "role": "query2doc",
                "call_index": 0,
                "retry": 0,
                "chunk_id": None,
            }
            request = {"messages": [{"role": "user", "content": query}], "seed": 0}
            record = start_call_record("Query2doc", identity, request)
            self.provenance_records.append(record)
            with scheduler.slot("Query2doc", identity):
                time.sleep(0.03)
            self.last_trace = {"original_query": query}
            finish_call_record(record, 200, {"choices": [{"message": {"content": query}}]})
            return ["a"]

    class Reranker:
        def __init__(self):
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def rerank(self, query, documents):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.01)
            with self.lock:
                self.active -= 1
            return [DocumentScore(0, 1.0)]

    config = benchmark_config.model_copy(update={"parallel_query_workers": 3})
    reranker = Reranker()
    destination = run_evaluation(
        config,
        system_names=["Query2doc"],
        limit=2,
        run_dir=tmp_path / "parallel",
        system_registry={"Query2doc": Retriever()},
        reranker=reranker,
    )
    assert reranker.max_active == 1
    calls = [
        json.loads(line)
        for line in (destination / "llm_calls.jsonl").read_text().splitlines()
    ]
    assert len(calls) == 2
    assert all(row["request_sha256"] and row["raw_response"] for row in calls)
    metrics = json.loads((destination / "metrics.json").read_text())
    performance = metrics["performance"]
    assert performance["llm_scheduler"]["max_observed_in_flight"] == 2
    assert performance["llm_scheduler"]["started_calls"] == 2
    assert performance["llm_scheduler"]["completed_calls"] == 2
    assert performance["groups_per_hour"] > 0
    assert metrics["evaluation"]["parallel_query_workers"] == 3
    predictions = [
        json.loads(line)
        for line in (destination / "predictions.jsonl").read_text().splitlines()
    ]
    expected_groups = [group.group_id for group in load_benchmark(config, 2).groups]
    assert [row["group_id"] for row in predictions] == expected_groups


def _write_seed_run(root: Path, base_seed: int, groups: int = 2) -> Path:
    run_dir = root / f"seed_{base_seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    systems = ["A", "B"]
    write_json(
        run_dir / "manifest.json",
        {"systems": systems, "evaluation": {"base_seed": base_seed}},
    )
    system_metrics = {}
    per_query = []
    for system_index, system in enumerate(systems):
        values = {
            name: float(base_seed + system_index + metric_index)
            for metric_index, name in enumerate(METRIC_NAMES)
        }
        system_metrics[system] = {
            **values,
            "query_groups": groups,
            "technical_failures": 0,
        }
        for group_index in range(groups):
            per_query.append(
                {
                    "system": system,
                    "group_id": f"g{group_index}",
                    "metrics": {
                        name: value + group_index / 10 for name, value in values.items()
                    },
                }
            )
    write_json(
        run_dir / "metrics.json",
        {"evaluation": {"query_groups": groups}, "systems": system_metrics},
    )
    write_jsonl(run_dir / "per_query_metrics.jsonl", per_query)
    return run_dir


@pytest.mark.parametrize("seed_count", [1, 2, 3])
def test_seed_aggregate_has_no_gaps_duplicates_or_cross_seed_pairs(
    tmp_path: Path, seed_count: int
) -> None:
    runs = [_write_seed_run(tmp_path, seed) for seed in range(seed_count)]
    summary, per_query, paired = aggregate_seed_runs(runs)
    assert summary["base_seeds"] == list(range(seed_count))
    assert summary["seed_count"] == seed_count
    assert len(per_query) == seed_count * 2 * 2
    assert len({(row["base_seed"], row["system"], row["group_id"]) for row in per_query}) == len(per_query)
    assert len(paired) == seed_count * 2
    assert all(row["base_seed"] in range(seed_count) for row in paired)
    assert all(row["system_a"] != row["system_b"] for row in paired)
    recall = summary["systems"]["A"]["aggregate"]["Final_Recall@60"]
    values = [float(seed) for seed in range(seed_count)]
    assert recall["mean"] == pytest.approx(math.fsum(values) / seed_count)
    assert recall["sample_sd"] == (
        pytest.approx(statistics.stdev(values)) if seed_count > 1 else None
    )
    assert recall["min"] == 0.0
    assert recall["max"] == float(seed_count - 1)


def test_seed_aggregate_rejects_duplicate_seed_and_missing_rows(tmp_path: Path) -> None:
    first = _write_seed_run(tmp_path, 0)
    duplicate = _write_seed_run(tmp_path, 0)
    with pytest.raises(ValueError, match="Duplicate base_seed"):
        aggregate_seed_runs([first, duplicate])
    second = _write_seed_run(tmp_path, 1)
    rows_path = second / "per_query_metrics.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    write_jsonl(rows_path, rows[:-1])
    with pytest.raises(ValueError, match="missing or duplicate"):
        aggregate_seed_runs([first, second])
    rows[-1]["group_id"] = "different-query-identity"
    write_jsonl(rows_path, rows)
    with pytest.raises(ValueError, match="query identities do not match"):
        aggregate_seed_runs([first, second])


def _write_audit_run(root: Path, name: str, specs: list[tuple]) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "manifest.json", {"systems": ["Query2doc"], "source_sha256": {}})
    records = []
    for index, (request_hash, output, include_hash) in enumerate(specs):
        identity = {
            "query": "q",
            "step": "generation",
            "role": "query2doc",
            "call_index": index,
            "retry": 0,
            "chunk_id": None,
        }
        records.append(
            {
                "system": "Query2doc",
                "call_identity": identity,
                "request_sha256": request_hash if include_hash else None,
                "effective_request": {"http_json": {"seed": index}},
                "raw_response": {"choices": [{"message": {"content": output}}]},
            }
        )
    write_jsonl(run_dir / "llm_calls.jsonl", records)
    return run_dir


def test_audit_classifies_all_four_categories_with_exact_provenance(tmp_path: Path) -> None:
    left = _write_audit_run(
        tmp_path,
        "left",
        [("a", "same", True), ("b", "left", True), ("c", "x", True), ("d", "x", False)],
    )
    right = _write_audit_run(
        tmp_path,
        "right",
        [("a", "same", True), ("b", "right", True), ("e", "x", True), ("d", "x", False)],
    )
    summary, rows = audit_runs(left, right)
    assert [row["category"] for row in rows] == [1, 2, 3, 4]
    assert summary["systems"]["Query2doc"]["categories"] == {
        "1": 1,
        "2": 1,
        "3": 1,
        "4": 1,
    }
