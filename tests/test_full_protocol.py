import json
from pathlib import Path

import pytest

from retrieval_eval.full_protocol import (
    DETERMINISTIC_SYSTEMS,
    STOCHASTIC_SYSTEMS,
    build_run_plan,
    validate_completed_run,
    validate_frozen_runtime,
    write_full_report,
)
from retrieval_eval.io import write_json
from retrieval_eval.provenance import (
    LLMScheduler,
    finish_call_record,
    start_call_record,
)
from retrieval_eval.runner import PRIMARY_FULL_SYSTEM_NAMES, run_evaluation
from retrieval_eval.types import DocumentScore


def frozen_runtime(config) -> dict:
    model = str(config.llm_artifact_path)
    return {
        "props": {
            "total_slots": 3,
            "build_info": "b12977-1579b0254",
            "model_path": model,
            "default_generation_settings": {"n_ctx": 49152},
        },
        "server_process": {
            "argv": [
                "llama-server",
                "-m",
                model,
                "-np",
                "3",
                "-c",
                "147456",
                "-b",
                "4096",
                "-ub",
                "512",
                "-fa",
                "on",
                "--reasoning-format",
                "deepseek",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "2",
                "-ctkd",
                "q8_0",
                "-ctvd",
                "q8_0",
            ]
        },
    }


def parallel_config(config):
    return config.model_copy(
        update={
            "base_seed": 0,
            "llm_max_in_flight": 3,
            "parallel_query_workers": 3,
            "adore_num_threads": 3,
            "llm_artifact_path": str(config.project_root / "model.gguf"),
        }
    )


def test_frozen_runtime_accepts_np3_mtp2_and_rejects_changes(benchmark_config) -> None:
    config = parallel_config(benchmark_config)
    runtime = frozen_runtime(config)
    validate_frozen_runtime(config, runtime)
    changed = json.loads(json.dumps(runtime))
    changed["server_process"]["argv"][
        changed["server_process"]["argv"].index("--spec-draft-n-max") + 1
    ] = "4"
    with pytest.raises(RuntimeError, match="spec-draft-n-max"):
        validate_frozen_runtime(config, changed)
    changed = json.loads(json.dumps(runtime))
    changed["props"]["total_slots"] = 6
    with pytest.raises(RuntimeError, match="np 3"):
        validate_frozen_runtime(config, changed)


def test_full_plan_has_one_deterministic_baseline_and_three_ordered_stochastic_seeds(
    benchmark_config,
) -> None:
    config = parallel_config(benchmark_config)
    plan = build_run_plan(config, "full_test")
    assert len(plan) == 4
    assert plan[0]["systems"] == DETERMINISTIC_SYSTEMS
    assert [item["base_seed"] for item in plan[1:]] == [0, 1, 2]
    assert all(item["systems"] == STOCHASTIC_SYSTEMS for item in plan[1:])
    assert all("AR-1" not in item["systems"] for item in plan)
    assert all("AR-1-QA" not in item["systems"] for item in plan)
    assert len({item["run_dir"] for item in plan}) == 4


def test_deterministic_full_run_passes_completion_validation(
    benchmark_config, tmp_path: Path
) -> None:
    config = parallel_config(benchmark_config)

    class Retriever:
        def retrieve(self, query, top_k):
            return ["a"]

    class Reranker:
        def rerank(self, query, documents):
            return [DocumentScore(0, 1.0)]

    destination = run_evaluation(
        config,
        system_names=["BM25"],
        run_dir=tmp_path / "det",
        system_registry={"BM25": Retriever()},
        reranker=Reranker(),
        runtime_metadata={"llama_cpp": frozen_runtime(config)},
    )
    validate_completed_run(destination, config, ("BM25",), 0)


def test_stochastic_full_run_validates_scheduler_and_raw_provenance(
    benchmark_config, tmp_path: Path
) -> None:
    config = parallel_config(benchmark_config)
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
                pass
            finish_call_record(record, 200, {"choices": [{"message": {"content": query}}]})
            self.last_trace = {"original_query": query}
            return ["a"]

    class Reranker:
        def rerank(self, query, documents):
            return [DocumentScore(0, 1.0)]

    destination = run_evaluation(
        config,
        system_names=["Query2doc"],
        run_dir=tmp_path / "stochastic",
        system_registry={"Query2doc": Retriever()},
        reranker=Reranker(),
        runtime_metadata={"llama_cpp": frozen_runtime(config)},
    )
    validate_completed_run(destination, config, ("Query2doc",), 0)


def test_full_report_combines_deterministic_and_stochastic_systems(
    tmp_path: Path,
) -> None:
    deterministic = tmp_path / "det"
    aggregate = tmp_path / "aggregate"
    deterministic.mkdir()
    aggregate.mkdir()
    metric_names = ("Final_Recall@60", "Recall@10", "nDCG@10", "Hit@10")
    det_systems = {
        name: {
            **{metric: 0.5 for metric in metric_names},
            "technical_failures": 0,
            "latency_ms": {"total": {"mean": 1.0}},
        }
        for name in DETERMINISTIC_SYSTEMS
    }
    det_metrics = {"evaluation": {"query_groups": 2}, "systems": det_systems}
    write_json(deterministic / "metrics.json", det_metrics)
    write_json(deterministic / "manifest.json", {})
    stochastic_systems = {}
    for name in STOCHASTIC_SYSTEMS:
        seeds = {
            str(seed): {**{metric: 0.5 + seed / 10 for metric in metric_names}}
            for seed in (0, 1, 2)
        }
        stochastic_systems[name] = {
            "seeds": seeds,
            "aggregate": {
                metric: {"mean": 0.6, "sample_sd": 0.1, "min": 0.5, "max": 0.7}
                for metric in metric_names
            },
        }
    write_json(
        aggregate / "seed_metrics.json",
        {"query_groups_per_seed": 2, "systems": stochastic_systems},
    )
    seed_dirs = []
    for seed in (0, 1, 2):
        seed_dir = tmp_path / f"seed{seed}"
        seed_dir.mkdir()
        write_json(seed_dir / "manifest.json", {})
        seed_dirs.append(seed_dir)
    report = tmp_path / "report"
    write_full_report(report, deterministic, aggregate, seed_dirs, {})
    result = json.loads((report / "full_metrics.json").read_text())
    assert list(result["systems"]) == list(PRIMARY_FULL_SYSTEM_NAMES)
    assert result["systems"]["BM25"]["mode"] == "single_deterministic_run"
    assert result["systems"]["ADORE"]["mode"] == "stochastic_macro_across_seeds_0_1_2"
    assert result["systems"]["ADORE"]["aggregate"]["Final_Recall@60"]["mean"] == 0.6
    assert (report / "protocol_manifest.json").is_file()
