import json
from pathlib import Path

import yaml

from retrieval_eval.composite_run import compose_adore_retry_run
from retrieval_eval.dataset import load_benchmark
from retrieval_eval.provenance import (
    LLMScheduler,
    finish_call_record,
    start_call_record,
)
from retrieval_eval.runner import run_evaluation
from retrieval_eval.types import DocumentScore


def runtime(config):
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


class ProvenanceRetriever:
    def __init__(self, system, scheduler, fail_query=None):
        self.system = system
        self.llm_scheduler = scheduler
        self.fail_query = fail_query
        self.provenance_records = []
        self.last_trace = None

    def retrieve(self, query, top_k):
        identity = {
            "query": query,
            "step": "generation",
            "role": self.system.lower(),
            "call_index": 0,
            "retry": 0,
            "chunk_id": None,
        }
        record = start_call_record(self.system, identity, {"messages": [], "seed": 0})
        self.provenance_records.append(record)
        with self.llm_scheduler.slot(self.system, identity):
            pass
        finish_call_record(record, 200, {"choices": [{"message": {"content": query}}]})
        if query == self.fail_query:
            raise RuntimeError("simulated ADORE failure")
        return ["a"]


class Reranker:
    def rerank(self, query, documents):
        return [DocumentScore(0, 1.0)]


def test_adore_composite_replaces_only_failed_system_and_validates(
    benchmark_config, tmp_path: Path
) -> None:
    config = benchmark_config.model_copy(
        update={
            "llm_artifact_path": str(benchmark_config.project_root / "model.gguf"),
            "llm_max_in_flight": 3,
            "parallel_query_workers": 3,
            "adore_num_threads": 3,
            "adore_max_retries": 2,
        }
    )
    second_query = load_benchmark(config).groups[1].query
    base_scheduler = LLMScheduler(3)
    base_dir = run_evaluation(
        config,
        system_names=["Query2doc", "ADORE"],
        run_dir=tmp_path / "base",
        system_registry={
            "Query2doc": ProvenanceRetriever("Query2doc", base_scheduler),
            "ADORE": ProvenanceRetriever("ADORE", base_scheduler, second_query),
        },
        reranker=Reranker(),
        runtime_metadata={"llama_cpp": runtime(config)},
    )
    replacement_scheduler = LLMScheduler(3)
    adore_dir = run_evaluation(
        config,
        system_names=["ADORE"],
        run_dir=tmp_path / "replacement",
        system_registry={
            "ADORE": ProvenanceRetriever("ADORE", replacement_scheduler)
        },
        reranker=Reranker(),
        runtime_metadata={"llama_cpp": runtime(config)},
    )
    base_hash = (base_dir / "manifest.json").read_bytes()
    replacement_hash = (adore_dir / "manifest.json").read_bytes()
    test_config = tmp_path / "test_config.yaml"
    test_config.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), allow_unicode=True, sort_keys=False)
    )
    output = compose_adore_retry_run(
        base_dir, adore_dir, tmp_path / "composite", str(test_config)
    )
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["evaluation"]["query_groups"] == 2
    assert all(s["technical_failures"] == 0 for s in metrics["systems"].values())
    assert metrics["performance"]["llm_scheduler"]["started_calls"] == 4
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["composite"]["selected_by_metrics"] is False
    assert manifest["composite"]["base_retained_systems"] == ["Query2doc"]
    assert (base_dir / "manifest.json").read_bytes() == base_hash
    assert (adore_dir / "manifest.json").read_bytes() == replacement_hash
