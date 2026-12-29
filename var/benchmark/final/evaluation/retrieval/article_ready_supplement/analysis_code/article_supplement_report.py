from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from retrieval_eval.article_supplement import (
    ANALYSIS_RELATIVE,
    BENCHMARK_RELATIVE,
    DEDUPLICATED_REPORT_NAME,
    METRIC_NAMES,
    PRIMARY_FULL_SYSTEM_NAMES,
    PRIMARY_RRF_K,
    RRF_GRID,
    _read_json,
    _record,
)
from retrieval_eval.io import write_json


def _sanitize(value, root: Path):
    if isinstance(value, dict):
        return {
            key: _sanitize(item, root)
            for key, item in value.items()
            if key != "pid"
        }
    if isinstance(value, list):
        return [_sanitize(item, root) for item in value]
    if isinstance(value, str):
        root_text = str(root.resolve())
        if value == root_text:
            return "."
        value = value.replace(root_text + "/", "")
        if value.startswith("/"):
            return Path(value).name
        return value
    return value


def _write_sanitized_json(root: Path, source: Path, destination: Path) -> None:
    value = json.loads(source.read_text(encoding="utf-8"))
    write_json(destination, _sanitize(value, root))


def _write_sanitized_config(root: Path, source: Path, destination: Path) -> None:
    value = yaml.safe_load(source.read_text(encoding="utf-8"))
    destination.write_text(
        yaml.safe_dump(_sanitize(value, root), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _copy_analysis_inputs(root: Path, output: Path, source_manifest: dict) -> dict:
    manifests = output / "manifests"
    configs = manifests / "configs"
    configs.mkdir(parents=True)
    for collection in (source_manifest["run_lineage"], source_manifest["composite_components"]):
        for run_id, record in collection.items():
            run_dir = root / record["path"]
            _write_sanitized_json(root, run_dir / "manifest.json", manifests / f"{run_id}.manifest.json")
            _write_sanitized_config(root, run_dir / "config.yaml", configs / f"{run_id}.yaml")
    _write_sanitized_config(root, root / "configs/retrieval_eval.yaml", configs / "retrieval_eval.yaml")
    _write_sanitized_json(root, root / BENCHMARK_RELATIVE / "manifest.json", manifests / "benchmark_manifest.json")
    derived = output / "derived_inputs"
    derived.mkdir()
    original = root / ANALYSIS_RELATIVE
    for name in ("benchmark_integrity.json", "adore_retry_analysis.json", "smoke_full_comparison.json"):
        _write_sanitized_json(root, original / name, derived / name)
    code = output / "analysis_code"
    code.mkdir()
    for name in ("deduplicated_scoring.py", "article_supplement.py", "article_supplement_report.py"):
        source = root / "src/retrieval_eval" / name
        (code / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    for name in ("test_deduplicated_scoring.py", "test_article_supplement.py", "test_paired_statistics.py"):
        source = root / "tests" / name
        (code / f"{name}.txt").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    raw_records = [
        record
        for collection in (source_manifest["run_lineage"], source_manifest["composite_components"])
        for record in collection.values()
    ]
    raw_manifest = {
        "schema_version": 1,
        "publication_policy": "not included automatically; retrieve by source run ID and repository-relative path under the authors' local archive",
        "source_runs": raw_records,
        "additional_local_artifacts_not_included": [],
        "excluded_content": [
            "full predictions.jsonl and traces.jsonl",
            "per-query source-run artifacts already represented by derived analyses",
            "llm_calls.jsonl raw response archives",
            "secrets, .env and absolute local paths",
        ],
    }
    write_json(output / "raw_artifact_manifest.json", raw_manifest)
    return raw_manifest


def _provenance(root: Path, output: Path, source_manifest: dict) -> dict:
    raw_records = {
        run_id: record
        for run_id, record in source_manifest["run_lineage"].items()
        if record["role"] == "accepted primary full run"
    }
    raw_manifests = {
        run_id: _read_json(root / record["path"] / "manifest.json")
        for run_id, record in raw_records.items()
    }
    deterministic = next(value for value in raw_manifests.values() if value["systems"] == ["BM25", "BM25+RM3", "Dense-Jina", "B1W"])
    stochastic = [value for value in raw_manifests.values() if value["systems"] != ["BM25", "BM25+RM3", "Dense-Jina", "B1W"]]
    fingerprints = {
        (
            value["models"]["llm_artifact"]["size_bytes"],
            value["models"]["llm_artifact"]["sha256"],
            value["models"]["dense"]["name"],
            value["models"]["dense"]["revision"],
            value["models"]["reranker"]["name"],
            value["models"]["reranker"]["revision"],
            value["models"]["reranker"]["max_context_tokens"],
        )
        for value in raw_manifests.values()
    }
    if len(fingerprints) != 1:
        raise RuntimeError("Model/reranker fingerprints differ across primary full runs")
    prompt_keys = ("query2doc", "csqe", "mugi", "hyde", "adore")
    prompts = {}
    for key in prompt_keys:
        hashes = {value["retrieval"][key]["prompt_sha256"] for value in stochastic}
        if len(hashes) != 1:
            raise RuntimeError(f"Prompt hash differs for {key}")
        prompts[key] = hashes.pop()
    component_git = {}
    for record in source_manifest["composite_components"].values():
        component = _read_json(root / record["path"] / "manifest.json")
        component_git[record["run_id"]] = {
            "git_revision": component.get("git_revision"),
            "git_dirty": component.get("git_dirty"),
            "git": component.get("git"),
        }
    sample = stochastic[0]
    runtime = sample["runtime"]["llama_cpp"]
    models = sample["models"]
    retrieval = sample["retrieval"]
    seed_schedules = {
        "deterministic_systems": "BM25, BM25+RM3, Dense-Jina and B1W run once; they are not replicated as independent seeds",
        "stochastic_base_seeds": [0, 1, 2],
        "Query2doc": "query2doc_seed + base_seed",
        "CSQE": "csqe_seed + base_seed for KEQE; +1 for corpus extraction",
        "MuGI": "mugi_seed + base_seed + reference_index, five references",
        "HyDE": "hyde_seed + base_seed + document_index, eight documents",
        "ADORE": "(SHA256(canonical call identity) + base_seed) & 0x7fffffff",
        "caution": "Fixed seeds reproduce the schedule, not bitwise-identical llama.cpp generations",
    }
    adore = {
        key: value
        for key, value in retrieval["adore"].items()
        if key not in {"prompts", "generation", "original_configuration_differences"}
    }
    adore["generation"] = {
        key: value
        for key, value in retrieval["adore"]["generation"].items()
        if key != "call_seeds"
    }
    token_audit = _read_json(output / "reranker_input_token_audit.json")
    result = {
        "schema_version": 1,
        "git_commit_at_supplement_analysis": source_manifest["git_commit"],
        "reranker_input_token_audit": token_audit,
        "historical_python": deterministic.get("python"),
        "historical_full_run_git": {
            run_id: {
                "git_revision": manifest.get("git_revision"),
                "git_dirty": manifest.get("git_dirty"),
                "git": manifest.get("git"),
                "component_git": manifest.get("component_git"),
            }
            for run_id, manifest in raw_manifests.items()
        },
        "composite_component_git": component_git,
        "models": {
            "llm": {
                "served_id": "qwen36-35b",
                "gguf_filename": "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
                "quantization": "IQ4_XS - 4.25 bpw",
                "size_bytes": models["llm_artifact"]["size_bytes"],
                "sha256": models["llm_artifact"]["sha256"],
                "upstream_repository_and_revision": "needs_author_input",
            },
            "dense": models["dense"],
            "reranker": models["reranker"],
        },
        "llama_cpp": _sanitize(runtime, root),
        "prompt_sha256": prompts,
        "config_sha256": {
            record["run_id"]: record["config_sha256"]
            for record in raw_records.values()
        },
        "benchmark_and_index_sha256": deterministic["input_sha256"],
        "retrieval_parameters": {
            "candidate_k": retrieval["candidate_k"],
            "final_k": retrieval["final_k"],
            "rrf_k": retrieval["rrf_k"],
            "bm25": retrieval["bm25"],
            "rm3": retrieval["rm3"],
            "mugi_dense_jina": {
                key: retrieval["mugi_dense_jina"][key]
                for key in ("calibration_alpha", "reciprocal_k", "candidate_k", "dense_model", "dense_revision", "faiss_metric", "bm25_used", "new_llm_calls")
            },
            "mugi_hybrid_rrf": retrieval["mugi_hybrid_rrf"],
            "adore": adore,
        },
        "jina_settings": {
            "dense_task": "retrieval",
            "dense_query_prompt_name": "query",
            "index_document_prompt_name": "document",
            "query_and_document_embeddings_normalized": True,
            "faiss_metric": "inner product",
            "dense_max_context_tokens": "needs_author_input; not explicitly pinned in the saved configuration",
            "reranker_max_context_tokens": models["reranker"]["max_context_tokens"],
            "reranker_top_n": "len(documents)",
            "reranker_ties": "descending relevance score, then original candidate input index",
        },
        "seed_schedules": seed_schedules,
        "source_code_hashes_are_run_specific": True,
        "source_sha256": {
            run_id: manifest.get("source_sha256")
            for run_id, manifest in raw_manifests.items()
            if manifest.get("source_sha256") is not None
        },
        "composite_component_source_sha256": {
            run_id: manifest.get("component_source_sha256")
            for run_id, manifest in raw_manifests.items()
            if manifest.get("component_source_sha256") is not None
        },
        "derived_vs_original": {
            "original_full_runs": "548 punctuation-sensitive groups; raw model calls, predictions, traces and rankings were produced there and remain unchanged",
            "deduplicated544_metrics_latency": "one derived JSON report computed directly from original-run predictions, traces and llm_calls.jsonl; no scoring run directories are created",
            "article_ready_supplement": "offline diagnostics over original-run rankings and the single deduplicated report; no new independent experiment",
        },
    }
    write_json(output / "reproducibility_manifest.json", result)
    return result


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _pp(value: float) -> str:
    return f"{value * 100:.4f}"


def _rr_value(system: dict, key: str):
    if system["mode"] == "single_deterministic_run":
        return system["aggregate"][key]
    return system["aggregate"][key]["mean"]


def _dataset_markdown(flow: dict, audit: dict) -> str:
    counts = flow["counts"]
    construction = flow["qrels_construction"]
    evidence = flow["evidence_coverage"]
    token = audit["token_count_observed"]
    return f"""# Dataset construction and limited offline audit

## Scope and authoritative inputs

This document describes the frozen artifacts used by the restored **544-answerable-group** evaluation. It does not rebuild the corpus, chunks, indices, questions, coverage, qrels or evidence. All derived counts were recomputed offline from `questions.jsonl`, `coverage.jsonl`, `qrels.jsonl`, `evidence.jsonl`, `unresolved.jsonl`, the benchmark manifest and the saved chunk store. Question rows and normalized query groups are different units.

The benchmark is frozen at `2026-11-24`, version `v3.1`, with 65 documents and 5,359 chunks. The frozen questions/coverage/qrels/evidence SHA-256 values and the git commit are in `input_integrity.json`. The semantic corpus hash is distinct from the pickle file hash. Original document names, source-file and cleaned-Markdown hashes, unambiguous filename dates and per-document chunk counts are in `document_inventory.csv`.

## Происхождение корпуса, вопросов и способ аннотации

Следующие сведения подтверждены пользователем и дополняют описание, восстановленное из сохранённых artifacts.

Корпус исследования включает 65 нормативных правовых актов, полученных из открытых источников и актуальных на момент формирования набора в сентябре 2026 года. Документы были преобразованы в 5 359 фрагментов с сохранением структуры нормативного текста и устойчивых идентификаторов фрагментов.

Исходный набор содержит 630 вопросов, собранных вручную от экспертов предметной области. Для оценки retrieval использовались chunk-level relevance judgments: связи между вопросами и релевантными фрагментами документов.

Построение qrels выполнялось с использованием LLM для формирования и оценки кандидатов, с последующим ручным аудитом evidence и покрытия вопросов. На этапах проверки выполнялись пересмотр кандидатов, уточнение покрытия и дополнительный поиск evidence для вопросов без первоначальной разметки. После фильтрации и группировки вариантов вопросов итоговая оценка проводилась на 544 answerable query groups и 1 047 положительных qrels.

Разметка выполнялась с использованием LLM и ручного аудита и не является независимой двойной человеческой разметкой с измеренным межаннотаторским согласием. Неоценённые фрагменты не считаются доказанно нерелевантными, однако при вычислении метрик учитываются только положительные qrels, поэтому неполнота pooling может влиять на оценку retrieval.

## Corpus and actual chunker

The operative implementation is `structural-hybrid-jina-token-v3` in `src/indexing/chunker.py`; the saved chunks were not rebuilt for this supplement.

- Tokenization uses `jinaai/jina-embeddings-v5-text-small` through `AutoTokenizer`, with `add_special_tokens=False` and cached token-offset mappings. The chunker tokenizer load itself does not pin a revision; the existing frozen chunk store is therefore authoritative for reproduction.
- `MAX_TOKENS=512`, `OVERLAP_TOKENS=128`, `MIN_TOKENS=60`, structural merge limit `640` (`int(512*1.25)`), and `MAX_ATOMIC_TOKENS=4096`.
- Markdown headers levels 1–4 define sections only when they pass the structural-header filter. Bullet-like, numbered/lettered and lowercase-starting headers are excluded from structural splitting. A preamble is retained when present.
- Numbered clauses are recognized structurally. A cut may move to a clause boundary when the clause fits the 640-token structural limit. Otherwise the splitter searches the late part of the window for sentence boundaries, blank lines, numbered-item boundaries and table-row boundaries. Sentence handling excludes decimal-point cuts and accounts for closing quotes/brackets. Comma and whitespace/function-word fallbacks are used before a hard token-offset cut.
- Overlap targets 128 trailing tokens, then moves to a nearby sentence/table/list/header boundary. If a cut follows a structural clause, the next chunk starts at that clause boundary rather than adding overlap across it.
- A table block is at least two adjacent pipe rows. Table-aware cuts avoid inappropriate row splits; continuation pieces may receive the table header when the result fits 512 tokens, or when the piece itself already exceeds 512. Atomic extension after a hard window may continue to a sentence/table boundary up to 4,096 tokens.
- After splitting, chunks below 60 tokens are merged backward and then forward when the combined text fits 640 tokens. IDs and previous/next links are reassigned after merging. A short chunk can remain if no permitted merge exists.
- Observed saved token counts: min={token['min']}, max={token['max']}; below 60={token['below_60']}, above 512={token['above_512']}, above 640={token['above_640']}, above 4,096={token['above_4096']}. These are observations, not new chunking decisions.

The document table does not infer an official URL or official publication date from a filename. Those fields remain `needs_author_input` unless separately confirmed by the authors.

## Questions, coverage and grouping

| Quantity | Value |
|---|---:|
| Original question rows | {counts['question_rows']} |
| Rows with positive qrels | {counts['question_rows_with_positive_qrels']} |
| Rows without positive qrels | {counts['question_rows_without_positive_qrels']} |
| Sufficient / partial / insufficient coverage | {counts['coverage_sufficient']} / {counts['coverage_partial']} / {counts['coverage_insufficient']} |
| Answerable / unresolved question status | {counts['question_status_answerable']} / {counts['question_status_unresolved']} |
| Rows in unresolved review file | {counts['unresolved_review_rows']} |
| Deduplicated normalized groups over all rows | {counts['normalized_query_groups_all_rows']} |
| No-positive-qrel normalized groups | {counts['normalized_query_groups_without_positive_qrels']} |
| Answerable scoring groups | {counts['answerable_scoring_groups']} |
| Original 548-group execution scope | {counts['current_whitespace_answerable_groups']} |

The operative deduplicated normalization is `re.sub(r"[^a-zа-яё0-9]+", " ", text.casefold()).strip()`. The first question row in each group supplies the representative query. Positive qrels are combined per chunk by maximum relevance across variants.

**The values 630 → 617 → 556 → 544 are not a simple sequential row filter.** All 630 rows produce 556 normalized groups; separately, 617 rows have positive qrels and 13 do not. Twelve of the 556 groups have no positive qrels, leaving 544 scoring groups. The 28-row unresolved review file contains 15 partial-but-answerable rows plus 13 insufficient/unresolved rows, so 28 is not the number excluded from scoring. The 548 groups are the original execution scope; 544 is the offline deduplicated scoring scope, not an additional retrieval experiment.

Four current punctuation-sensitive clusters are merged by deduplicated normalization. Their question IDs, variants and identical-qrels checks are in `question_group_flow.json`; all four have identical qrels across the split current groups, and `duplicate_query_conflicts=0`.

Происхождение вопросов описано выше. Дата сбора вопросов, число экспертов и их точная квалификация не указываются без дополнительного подтверждения и перечислены в `AUTHOR_INPUT_REQUIRED.md`.

## Qrels construction and review ledger

The frozen benchmark manifest supports the following arithmetic:

```text
{construction['batch_qrels']} batch qrels
− {construction['coverage_removed']} coverage removed
+ {construction['recovery_added']} recovery
= {construction['final_review_input']} final-review input

{construction['final_review_accepted_original']} accepted original
+ {construction['final_review_new_evidence']} new evidence
= {construction['qrels_before_no_gt_review']} qrels
+ {construction['accepted_no_gt_pairs']} accepted no-GT pairs
= {construction['final_qrels']} final qrels
```

The final-review ledger also records {construction['final_review_rejected_original']} rejected original candidates. The no-GT review contains {construction['reviewed_no_gt_candidate_pairs']} reviewed candidate pairs: {construction['accepted_no_gt_pairs']} accepted and {construction['rejected_no_gt_pairs']} rejected. Accepted no-GT pairs comprise {construction['accepted_no_gt_relevance_2']} relevance-2 and {construction['accepted_no_gt_relevance_1']} relevance-1 pairs. Final qrels contain {construction['relevance_1']} relevance-1 and {construction['relevance_2']} relevance-2 rows.

The artifact-derived ledger supports the following specific steps; the overall LLM-assisted process and manual audit confirmed by the user are described above:

1. coverage review and removal of {construction['coverage_removed']} batch pairs;
2. recovery of {construction['recovery_added']} pairs;
3. final review of the resulting {construction['final_review_input']} candidates, including new evidence;
4. adversarial-query and aspect fields retained in coverage/unresolved artifacts;
5. independent raw-search outcome counts and pairwise/multi-chunk no-GT candidate review recorded in `no_gt_revision`.

These aggregate records do not reconstruct the full retrieval pool or every historical candidate/rejection decision. `question_group_flow.json` retains all 28 unresolved review rows, missing aspects and reasons.

## Evidence and citation coverage

There are {evidence['qrel_pairs']} qrel pairs and {evidence['evidence_pairs']} matching evidence pairs. Nonempty evidence is present for {evidence['nonempty_evidence']}/{evidence['qrel_pairs']}; {evidence['verbatim_substring_of_current_chunk']}/{evidence['qrel_pairs']} evidence strings are verbatim substrings of the current chunk text, and {evidence['nonempty_answer_aspect']}/{evidence['qrel_pairs']} have a nonempty answer aspect. This validates internal evidence linkage, not an external official citation. External citation URLs and official publication dates require author input.

## Exact duplicates, query variants and unjudged chunks

The limited offline audit normalizes chunk text by Unicode casefolding and whitespace collapse, retains punctuation, and hashes the normalized text. It finds {audit['exact_duplicate_clusters']} exact normalized-text duplicate clusters containing {audit['chunks_in_exact_duplicate_clusters']} chunks ({audit['excess_copies_in_exact_duplicate_clusters']} excess copies). {audit['duplicate_clusters_with_asymmetric_qrel_coverage']} duplicate clusters have qrels on only a subset of their copies. Full IDs are in `chunk_qrels_audit.json`.

There are {audit['deduplicated_duplicate_query_groups']} deduplicated groups with more than one question row. The four punctuation-split groups all have identical qrels; no duplicate-query relevance conflict was found.

Of 5,359 chunks, {audit['chunks_not_in_any_positive_qrel']} ({audit['chunks_not_in_any_positive_qrel_fraction']:.2%}) do not occur in any positive qrel. The scorer treats chunks outside positive qrels as non-positive. Consequently, incomplete pooling can underestimate a system that finds relevant but unjudged fragments. This is a limitation of the evaluation, not evidence that all such chunks are irrelevant.

No embedding-similarity result is presented as proof of semantic duplication. A separate manual semantic/near-duplicate review task is specified in `AUTHOR_INPUT_REQUIRED.md`.
"""


def _author_input() -> str:
    return """# Author input required

Этот файл разделяет сведения, подтверждённые пользователем, и остающиеся ограничения. Неподтверждённые детали не следует выводить из названий файлов, числа annotation packs, model prompts или метрик.

## Resolved: сведения, подтверждённые пользователем

См. согласованное описание в [dataset_construction.md](dataset_construction.md).

- **Источник корпуса — resolved:** 65 нормативных правовых актов получены из открытых источников. Это не утверждение о подтверждённом официальном URL для каждого документа.
- **Дата формирования корпуса — resolved:** документы были актуальны на момент формирования набора в сентябре 2026 года.
- **Происхождение вопросов — resolved:** 630 вопросов собраны вручную от экспертов предметной области. Дата сбора вопросов и число экспертов этим не устанавливаются.
- **Способ аннотации — resolved:** LLM использовались для формирования и оценки кандидатов, после чего выполнялся ручной аудит evidence и покрытия вопросов, пересмотр кандидатов и дополнительный поиск evidence. Ручной аудит не описывается как независимая повторная разметка всех qrels.

## Оставшиеся ограничения и открытые сведения

### Вопросы и аннотация

1. **Число экспертов и точная квалификация:** требуются число участников, их роли, обучение и точная предметная квалификация. Число annotation-pack partitions не является доказательством числа экспертов или аннотаторов.
2. **Период сбора вопросов:** дата или период сбора вопросов не подтверждены и не должны выводиться из даты формирования корпуса или даты frozen benchmark.
3. **Детальная инструкция аннотации:** остаются открытыми полные decision rules для relevance 1/2, sufficient/partial/insufficient coverage, multi-chunk evidence, adversarial review и no-GT review. ADORE judge prompt не является инструкцией разметки датасета.
4. **Независимая двойная разметка и inter-annotator agreement:** независимая двойная человеческая разметка с измеренным межаннотаторским согласием отсутствует. Не следует приписывать ручному аудиту независимость, повторное аннотирование всех qrels или измеренное agreement.
5. **Разрешение споров:** детальные правила adjudication и разрешения разногласий не подтверждены.
6. **Исторические pooling archives:** полный перечень retriever/run/depth/query variants, deduplication rules, reviewer workloads, candidate pools, rejected pairs и per-review decisions не сохранён в пакете. Aggregate arithmetic не восстанавливает эти archives и не позволяет оценивать annotation-pool recall или false-negative rate.

### Документы и duplicates

7. **Официальные URL по каждому документу:** для каждой строки `document_inventory.csv` остаются открытыми официальный URL, официальная дата публикации и подтверждение авторитетной revision. Filename dates и generic links в parsed text не являются таким подтверждением.
8. **Ручной semantic-duplicate review:** необходимо вручную проверить exact normalized-text clusters из `chunk_qrels_audit.json`, их объяснение и qrel coverage. Для semantic near-duplicates нужен отдельный review protocol; embedding similarity сама по себе не доказывает семантическое дублирование.

### Reproducibility и внешняя проверка

9. **Upstream revision Qwen GGUF:** требуется upstream repository/distribution и immutable source revision локального GGUF. Filename, byte size и SHA-256 уже зафиксированы.
10. **Dense-Jina max context:** требуется явно подтвердить effective maximum sequence/context для document/index и query encoding, если этот параметр задавался. Saved config фиксирует reranker context 32,768 tokens, но не отдельный dense-encoder context.
11. **Независимый external held-out test:** отсутствует. Группы из уже оценённого набора не должны переупаковываться как новый external test.
"""


def _technical_definitions_article() -> str:
    return """### Retrieval-system definitions

**B1W** is the deterministic hybrid of the original-query BM25 and Dense-Jina rankings, each returning up to 60 IDs. For an ID at one-based rank `r_b` in BM25 and `r_d` in Dense, its RRF score is `1/(60+r_b)` when present in that branch plus `1/(60+r_d)` when present in the other. Missing IDs contribute nothing. Scores are sorted descending with canonical chunk-ID tie-breaking and truncated to 60 IDs, after which the same common reranker is applied. B1W makes no LLM calls and is evaluated once, not replicated as three independent seed runs.

**KEQE** is the knowledge-generation stage of **CSQE**, not a separately registered retrieval system. For each original query, the LLM first produces two coherent answer-like knowledge fragments without retrieved documents or qrels. Independently, the corpus-extraction stage receives the initial BM25 top-10 documents, each truncated to 128 Russian-spaCy tokens and at most 1,280 characters, and extracts verbatim key sentences from documents judged relevant by the LLM. The KEQE calls use the base seed and the corpus-extraction calls use base seed + 1. The final BM25 query contains the original query twice, the KEQE generations and the extracted sentences; it is lowercased before the final search. CSQE-Dense reuses those same accepted generations and expansions rather than generating new ones.
"""


def _mechanism_article(mechanism: dict, sensitivity: dict) -> str:
    lines = [
        "| Seed | MuGI R@60 | MuGI-Dense R@60 | Hybrid R@60 | Pre-fusion union R (diagnostic) |",
        "|---|---:|---:|---:|---:|",
    ]
    for seed in ("0", "1", "2"):
        row = mechanism["seeds"][seed]
        lines.append(
            f"| {seed} | {_fmt(row['recall_at_60']['mugi'])} | {_fmt(row['recall_at_60']['mugi_dense'])} | {_fmt(row['recall_at_60']['hybrid'])} | {_fmt(row['union_recall_before_cutoff_diagnostic'])} |"
        )
    across = mechanism["across_seeds"]
    lines.append(
        f"| Mean of seeds | {_fmt(across['recall_at_60']['mugi']['mean'])} | {_fmt(across['recall_at_60']['mugi_dense']['mean'])} | {_fmt(across['recall_at_60']['hybrid']['mean'])} | {_fmt(across['union_recall_before_cutoff_diagnostic']['mean'])} |"
    )
    mechanism_table = "\n".join(lines)
    sensitivity_lines = [
        "| RRF k | Mean R@60 | Min–max across seed macros | Mean relevant pairs lost vs union | Mean groups with changed ranking / top-60 set vs k60 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for k in RRF_GRID:
        row = sensitivity["results_by_k"][str(k)]["across_seeds"]
        recall = row["recall_at_60"]
        lost = row["relevant_group_chunk_pairs_lost_relative_to_union"]
        changed_ranking = row["groups_with_ranking_changed_from_primary_k60"]
        changed_set = row["groups_with_candidate_set_changed_from_primary_k60"]
        sensitivity_lines.append(
            f"| {k}{' (primary)' if k == PRIMARY_RRF_K else ''} | {_fmt(recall['mean'])} | {_fmt(recall['min'])}–{_fmt(recall['max'])} | {lost['mean']:.2f} | {changed_ranking['mean']:.2f}/{changed_set['mean']:.2f} |"
        )
    sensitivity_table = "\n".join(sensitivity_lines)
    return f"""### MuGI-Hybrid-RRF mechanism

Hybrid uses the two saved same-run/same-seed pre-reranker rankings: MuGI@60 and native MuGI-Dense-Jina@60. For each ID, the existing implementation sums `1/(k + one_based_rank)` over the branches, applies deterministic canonical-ID tie-breaking and truncates to 60 IDs. No generation, BM25/Dense search or internal reranker is added by fusion. All 544 saved Hybrid candidate rankings at every seed were reproduced exactly with `k=60`.

{mechanism_table}

The pre-fusion union has no 60-ID limit and is **only a coverage ceiling diagnostic**, not another retrieval system. Across seeds, mean intersection size is {across['intersection_size']['mean_of_seed_means']:.2f}, mean candidate-set Jaccard is {_fmt(across['jaccard_candidate_sets']['mean_of_seed_means'])}, and mean pre-fusion union size is {across['pre_fusion_union_size']['mean_of_seed_means']:.2f}. The per-seed minima/maxima and every per-group value are retained in the JSON/JSONL artifacts.

Mean unique relevant group-chunk pairs per seed are MuGI {across['unique_relevant_group_chunk_pairs']['mugi']['mean']:.2f}, MuGI-Dense {across['unique_relevant_group_chunk_pairs']['mugi_dense']['mean']:.2f}, Hybrid {across['unique_relevant_group_chunk_pairs']['hybrid']['mean']:.2f}, and union {across['unique_relevant_group_chunk_pairs']['union']['mean']:.2f}. Mean distinct relevant IDs per seed are respectively {across['distinct_relevant_chunk_ids']['mugi']['mean']:.2f}, {across['distinct_relevant_chunk_ids']['mugi_dense']['mean']:.2f}, {across['distinct_relevant_chunk_ids']['hybrid']['mean']:.2f}, and {across['distinct_relevant_chunk_ids']['union']['mean']:.2f}. Distinct candidate IDs across all 544 groups per seed are MuGI {across['distinct_candidate_chunk_ids']['mugi']['mean']:.1f}, Dense {across['distinct_candidate_chunk_ids']['mugi_dense']['mean']:.1f}, Hybrid {across['distinct_candidate_chunk_ids']['hybrid']['mean']:.1f}.

Branch-exclusive macro contributions to union recall are BM25-only {_fmt(across['macro_contribution_to_union_recall']['bm25_only']['mean'])} and Dense-only {_fmt(across['macro_contribution_to_union_recall']['dense_only']['mean'])}. RRF at the primary cutoff loses on average {across['rrf_lost_relevant_group_chunk_pairs']['union']['mean']:.2f} relevant group-chunk pairs per seed relative to the union: {across['rrf_lost_relevant_group_chunk_pairs']['mugi']['mean']:.2f} present in MuGI and {across['rrf_lost_relevant_group_chunk_pairs']['mugi_dense']['mean']:.2f} present in MuGI-Dense. Loss provenance overlaps when an ID occurs in both branches, so branch losses need not add to the union loss.

### Exploratory RRF sensitivity

The grid `k = 0, 10, 20, 40, 60, 80, 100` was fixed before computation. Each cell uses the same saved branch rankings, the existing RRF implementation, `limit=60` and canonical-ID ties. Min/max are over the three seed-level macro recalls, not over 1,632 independent observations.

{sensitivity_table}

This grid is exploratory. It was not used to select a configuration, and no significance claim is made across k. **k=60 remains the primary configuration.** The primary k=60 rows exactly match the saved Hybrid candidate rankings and article-ready metrics.
"""


def _rrf_controls_article(controls: dict) -> str:
    labels = {
        "top30_plus_top30": "Top30 MuGI + Top30 Dense",
        "round_robin_mugi_first": "Round-robin, MuGI first",
    }
    lines = [
        "| Control | Mean candidate size | Control R@60 | Hybrid R@60 | Hybrid−control, p.p. | W/T/L over 544 seed-averaged groups |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for control in ("top30_plus_top30", "round_robin_mugi_first"):
        row = controls["controls"][control]["across_seeds"]
        effect = row["hybrid_minus_control"]["Final_Recall@60"]
        lines.append(
            f"| {labels[control]} | {row['candidate_size']['mean']:.2f} "
            f"| {_fmt(row['control_metrics']['Final_Recall@60']['mean'])} "
            f"| {_fmt(row['hybrid_metrics']['Final_Recall@60']['mean'])} "
            f"| {_pp(effect['mean_delta_seed_averaged_groups'])} "
            f"| {effect['query_wins']}/{effect['query_ties']}/{effect['query_losses']} |"
        )
    table = "\n".join(lines)
    return f"""### RRF candidate-pool controls

Both controls use the same saved same-seed MuGI and MuGI-Dense candidate rankings and a maximum of 60 unique IDs. `Top30+Top30` takes the first 30 IDs per branch, MuGI first for deterministic ordering, and does not fill the tail beyond depth 30. Round-robin alternates MuGI then Dense by rank, skips duplicates and stops at 60. No control was selected by metrics and no common reranker was executed.

{table}

Hybrid retains its primary `k=60` configuration. The comparison distinguishes RRF's score-based 60-ID selection from simply taking the union of two branch heads or alternating branches. W/T/L is computed from effects averaged over seeds within each query group. These are post-hoc exploratory diagnostics without new p-values or confirmatory multiplicity claims. They support a mechanism interpretation of the observed Hybrid gain, but do not exclude every possible pool-size effect or turn the controls into new registered systems. Per-seed metrics, all four quality metrics, candidate-set overlap and per-query effects are in `rrf_pool_controls.json` and `rrf_pool_controls_per_query.jsonl`.
"""


def _reranker_article(reranker: dict, token_audit: dict) -> str:
    lines = [
        "| System | R60 pre | R60 post | R10 pre | R10 post | nDCG10 pre | nDCG10 post | Hit10 pre | Hit10 post | Hit gain/loss groups | Any-relevant enter/leave groups |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in PRIMARY_FULL_SYSTEM_NAMES:
        system = reranker["systems"][name]
        display = "ADORE-retry2" if name == "ADORE" else name
        values = [_rr_value(system, f"{phase}_{metric}") for phase in ("pre", "post") for metric in METRIC_NAMES]
        ordered = [values[0], values[4], values[1], values[5], values[2], values[6], values[3], values[7]]
        gain, loss = _rr_value(system, "hit_at_10_gained_groups"), _rr_value(system, "hit_at_10_lost_groups")
        enter, leave = _rr_value(system, "groups_with_relevant_entered_top10"), _rr_value(system, "groups_with_relevant_left_top10")
        lines.append(
            f"| {display} | " + " | ".join(_fmt(value) for value in ordered) + f" | {gain:.2f}/{loss:.2f} | {enter:.2f}/{leave:.2f} |"
        )
    table = "\n".join(lines)
    if token_audit["input_truncation_detected"]:
        audit_text = (
            f"The pinned-tokenizer audit detected {token_audit['documents_over_cap']} documents and "
            f"{token_audit['queries_over_cap']} queries above the caps. Exact IDs and excess-token counts "
            "are in `reranker_input_token_audit.json`; the corresponding internal truncation must be disclosed."
        )
    else:
        audit_text = (
            f"An offline audit with the exact pinned tokenizer measured every one of {token_audit['documents']} "
            f"chunks and all {token_audit['queries']} representative queries. Maximum lengths were "
            f"{token_audit['document_max_tokens']} tokens per chunk and {token_audit['query_max_tokens']} "
            f"tokens per query, respectively below the 8,192/1,024 caps. **No query or chunk was truncated by the common reranker "
            "and no reranker input text was lost in the evaluated data.** Full values are in `reranker_input_token_audit.json`."
        )
    return f"""### Common-reranker before/after analysis

Pre metrics are computed from saved `candidate_chunk_ids`; post metrics are recomputed from saved `final_chunks` and checked against the saved per-query and full-report values. Stochastic cells and transition counts are means over seeds 0/1/2; deterministic systems are evaluated once. `Hit gain/loss` counts groups with a 0→1 or 1→0 Hit@10 transition. `Any-relevant enter/leave` counts groups where at least one relevant ID crosses the top-10 boundary; both can occur in one group.

{table}

For every system/group/seed, the final ranking is a permutation of the unchanged candidate set and pre/post Recall@60 are identical. Therefore the reranker changes early ordering, not the candidate coverage measured at 60. These pre/post contrasts are exploratory and are not new reranker executions or independent experiments.

Code inspection confirms that the runner passes `group.query` (the original representative question), not an expanded retrieval query, to the common reranker. Documents are constructed in candidate input order; `top_n=len(documents)`; the reranker context setting is 32,768 tokens; scores are sorted by descending score then original input index; all returned candidate indices must form a complete valid permutation. The candidate set is unchanged and final output is the shared 60-ID cutoff.

#### How the 60 candidates fit into 32,768 tokens

The wrapper sets the pinned model tokenizer's `model_max_length` to 32,768 before inference. In the pinned Jina implementation, the query is internally truncated to at most 1,024 tokens and each candidate text to at most 8,192 tokens; this model-side truncation does not alter the stored chunks. The 60 candidates are then processed in input order using a block-size heuristic of 125 documents, so the count heuristic alone never splits a 60-ID list. A block is flushed earlier when the remaining token capacity after adding the current document is at most 8,192. Consequently, a query uses one block when its list fits and multiple listwise blocks when it does not; the candidate set is not shortened to force one block.

Each block performs a forward pass and yields document embeddings plus a query embedding. If multiple blocks are required, their query embeddings are combined by a weighted average, with each block weighted by `max((1+s)/2)` over that block's raw scores. Final scores are cosine similarities between the combined query embedding and every document embedding. The runner still requires all 60 original input indices and resolves equal final scores by original candidate index. Thus 32,768 is a model-tokenizer cap that controls listwise blocking, not permission to drop candidates or an assertion that every 60-chunk list was processed in a single forward pass.

{audit_text}
"""


def _latency_article(report: dict) -> str:
    lines = [
        "| System | Retrieval mean, s | Rerank mean, s | Total mean, s | Total p50, s | Total p95, s | Total max, s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in PRIMARY_FULL_SYSTEM_NAMES:
        row = report["systems"][name]
        if row["mode"] == "single_deterministic_run":
            latency = row["latency_ms"]
            values = {
                field: {statistic: latency[field][statistic] for statistic in ("mean", "p50", "p95", "max")}
                for field in ("retrieval", "rerank", "total")
            }
        else:
            latency = row["aggregate"]["latency_ms"]
            values = {
                field: {
                    statistic: latency[field][statistic]["mean"]
                    for statistic in ("mean", "p50", "p95", "max")
                }
                for field in ("retrieval", "rerank", "total")
            }
        lines.append(
            f"| {'ADORE-retry2' if name == 'ADORE' else name} "
            f"| {values['retrieval']['mean'] / 1000:.6f} "
            f"| {values['rerank']['mean'] / 1000:.6f} "
            f"| {values['total']['mean'] / 1000:.6f} "
            f"| {values['total']['p50'] / 1000:.6f} "
            f"| {values['total']['p95'] / 1000:.6f} "
            f"| {values['total']['max'] / 1000:.6f} |"
        )
    table = "\n".join(lines)
    return f"""### Deduplicated per-query latency on 544 groups

{table}

Values are computed directly from the original 548-group run traces after selecting one representative for each of the final 544 groups. For stochastic systems, cells are means of the three per-seed statistics; seeds are not pooled into 1,632 independent query rows. The p95 statistic uses the same nearest-rank definition as the original runner. These are per-query latency distributions, **not wall-clock time for an independently executed 544-group run**. Queueing and reranker-lock waiting remain included, and original run wall-clock stays attached to the 548-group execution scope. Full per-seed values for retrieval, retrieval-own, retrieval-source, rerank and total are in `deduplicated544_metrics_latency.json`.
"""


def _operational_article(report: dict) -> str:
    lines = [
        "| System | LLM calls/query | BM25 calls/query | Dense calls/query | Internal reranker calls/query |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in PRIMARY_FULL_SYSTEM_NAMES:
        row = report["systems"][name]
        calls = row["calls"] if row["mode"] == "single_deterministic_run" else row["aggregate"]["calls"]
        values = {}
        for field in ("llm_calls", "bm25_search_calls", "dense_search_calls", "internal_reranker_calls"):
            values[field] = calls[field]["mean"] if row["mode"] == "single_deterministic_run" else calls[field]["mean"]["mean"]
        lines.append(
            f"| {'ADORE-retry2' if name == 'ADORE' else name} "
            f"| {values['llm_calls']:.4f} | {values['bm25_search_calls']:.4f} "
            f"| {values['dense_search_calls']:.4f} | {values['internal_reranker_calls']:.4f} |"
        )
    table = "\n".join(lines)
    adore = report["systems"]["ADORE"]
    seed_totals = "/".join(str(int(adore["seeds"][seed]["calls"]["llm_calls"]["sum"])) for seed in ("0", "1", "2"))
    retry = adore["aggregate"]["llm_retry_counts"]
    retry_text = ", ".join(
        f"retry {key}: {value['mean']:.4f}" for key, value in retry.items()
    )
    return f"""### Operational calls on 544 groups

{table}

LLM counts are recomputed from each original run's `llm_calls.jsonl`, grouped by `system` and `call_identity.query`, then joined to the selected representative groups. Full source totals are checked against scheduler counters before deduplication; no count is extrapolated from 548 groups. ADORE-retry2 totals on 544 groups are {seed_totals} for seeds 0/1/2, with a mean of {adore['aggregate']['calls']['llm_calls']['mean']['mean']:.4f} calls/query and mean total {adore['aggregate']['calls']['llm_calls']['sum']['mean']:.2f} calls per seed. Mean retry totals per seed are {retry_text}.

Other columns are saved retriever-trace counters; ADORE `bm25_calls` is mapped to `bm25_search_calls`. Missing counters remain zero under the original efficiency schema and are not reconstructed. Per-seed and aggregate retry counts, technical failure rates, and candidate/accepted/final output-size distributions are retained in `deduplicated544_metrics_latency.json`. Primary accepted runs have zero technical failures; strict-ADORE failures remain confined to sensitivity analysis.
"""


def _statistics_article(stats: dict, paired: dict) -> str:
    labels = {
        "dense_integration_query2doc": "Query2doc-Dense − Query2doc",
        "dense_integration_mugi": "MuGI-Dense − MuGI",
        "dense_integration_csqe": "CSQE-Dense − CSQE",
        "hybrid_vs_mugi_dense": "MuGI-Hybrid − MuGI-Dense",
        "hybrid_vs_b1w": "MuGI-Hybrid − B1W",
        "mugi_dense_vs_b1w": "MuGI-Dense − B1W",
        "adore_vs_b1w": "ADORE-retry2 − B1W",
    }
    lines = [
        "| Confirmatory comparison A−B | Δ Recall@60, p.p. | 95% percentile CI, p.p. | Raw permutation p | Holm p |",
        "|---|---:|---:|---:|---:|",
    ]
    for comparison in paired["comparisons"]:
        metric = comparison["metrics"]["Final_Recall@60"]
        ci = metric["bootstrap_95_ci"]
        lines.append(
            f"| {labels[comparison['comparison']]} | {_pp(metric['mean_delta'])} | [{_pp(ci[0])}, {_pp(ci[1])}] | {metric['permutation_p']:.4f} | {metric['holm_adjusted_p']:.4f} |"
        )
    table = "\n".join(lines)
    errors = stats["independent_recalculation"]["maximum_absolute_errors"]
    return f"""### nDCG@10 formula and relevance levels

For a ranking of length `L`, let `g_r` be the qrel grade of the chunk at one-based rank `r`, with `g_r=0` for a chunk absent from positive qrels. The implementation computes:

```text
DCG@10  = sum over r=1..min(10,L) of (2**g_r - 1) / log2(r+1)
IDCG@10 = DCG@10 of all positive qrel grades sorted descending and truncated to 10
nDCG@10 = DCG@10 / IDCG@10
```

Both stored relevance levels are positive: relevance 1 contributes gain `2**1-1 = 1`, while relevance 2 contributes gain `2**2-1 = 3`; grades are not converted to a linear 0/1 binary scale. Unjudged chunks contribute zero. IDCG is computed from all positive qrels of the group, not merely from retrieved chunks. All 544 scored groups have positive qrels, so the ideal denominator is nonzero. These are per-group scores macro-averaged within each run before any seed aggregation; the numerical grade definitions are independent of the unresolved natural-language annotation rubric.

### Independent statistical audit

Effects are first formed within each seed and query group, then averaged across seeds within each group. Only the 544 query groups are resampled or sign-flipped; three stochastic seeds do not create 1,632 independent rows. The saved primary analysis uses 10,000 paired query-group bootstrap resamples for a percentile 95% CI and 10,000 two-sided sign-flip permutations with the plus-one Monte Carlo correction. Raw permutation p-values and Holm-adjusted p-values are retained. Holm is applied to seven predefined comparisons separately for each metric.

The confirmatory Holm family consists **exactly of the seven A−B rows in the table below**: Query2doc-Dense−Query2doc, MuGI-Dense−MuGI, CSQE-Dense−CSQE, MuGI-Hybrid−MuGI-Dense, MuGI-Hybrid−B1W, MuGI-Dense−B1W and ADORE-retry2−B1W. For each metric independently (`Final_Recall@60`, `Recall@10`, `nDCG@10`, `Hit@10`), raw permutation p-values are sorted as `p_(1) ≤ ... ≤ p_(7)` and adjusted using the step-down sequence `adjusted p_(i) = min(1, max over j≤i of (7-j+1) * p_(j))`. The 28 metric-comparison cells are therefore not pooled into one Holm family. RRF sensitivity/pool controls, smoke/full, pre/post-reranker analysis, operational counts, strict one-seed ADORE sensitivity and the supplementary 36-pair aggregate are outside these confirmatory families.

{table}

Independent code recomputation matched saved effects, bootstrap intervals, raw permutation p-values and Holm adjustments. Maximum absolute errors: effects {errors['per_seed_and_query_effects']:.3g}; CI {errors['bootstrap_ci']:.3g}; raw p {errors['raw_permutation_p']:.3g}; Holm p {errors['holm_adjusted_p']:.3g}. A synthetic reference test distinguishes correct seed averaging from treating seed-query rows as independent; see `statistical_audit.json` and `analysis_code/test_paired_statistics.py.txt`.

The original exploratory `smoke_full_comparison.json` retains its 548-group execution scope. The separate `deduplicated544_metrics_latency.json` report provides the final 544-group values directly from the original runs; the two scopes are not mixed or treated as separate retrieval experiments.

The 36-pair supplementary file contains 58,752 raw same-seed/group differences among the nine stochastic systems, with no supplementary CI or p-value family. It is not used for confirmatory claims. RRF sensitivity, RRF pool controls, smoke/full contrasts, pre/post-reranker analysis, strict one-seed ADORE sensitivity and supplementary pairwise differences are exploratory. No new external held-out test was created from evaluated groups.
"""


def _article_supplement(flow: dict, audit: dict, technical_text: str, mechanism_text: str, controls_text: str, reranker_text: str, latency_text: str, operational_text: str, statistics_text: str, repro: dict) -> str:
    counts = flow["counts"]
    return f"""# Article-ready supplementary analysis

## Scope

This package is an **offline supplement to the existing full runs**, not a new independent retrieval experiment. It uses the restored 544-answerable-group protocol and stochastic base seeds 0/1/2. No new LLM calls, full retrieval, ADORE execution, reranking or embedding calls were made. Existing system results and `article_analysis.md` were not modified, no new retrieval system was introduced, and RRF `k=60` remains primary.

## Dataset summary

The frozen corpus contains 65 documents and 5,359 chunks. There are {counts['question_rows']} question rows: {counts['question_rows_with_positive_qrels']} with positive qrels and {counts['question_rows_without_positive_qrels']} without. Coverage labels are {counts['coverage_sufficient']} sufficient, {counts['coverage_partial']} partial and {counts['coverage_insufficient']} insufficient. All rows yield {counts['normalized_query_groups_all_rows']} deduplicated normalized groups; {counts['normalized_query_groups_without_positive_qrels']} no-positive-qrel groups are not scored, leaving **{counts['answerable_scoring_groups']} answerable scoring groups**. Rows and normalized groups are not interchangeable, and this is not a simple 630→617→556→544 sequential filter.

Корпус включает 65 нормативных правовых актов из открытых источников, актуальных на момент формирования набора в сентябре 2026 года. Документы преобразованы в 5 359 фрагментов с сохранением структуры нормативного текста и устойчивых идентификаторов. Исходные 630 вопросов собраны вручную от экспертов предметной области. Chunk-level qrels строились с использованием LLM для формирования и оценки кандидатов и последующего ручного аудита evidence и покрытия, включая пересмотр кандидатов и дополнительный поиск evidence. Итоговая оценка использует 544 answerable query groups и 1 047 положительных qrels.

The final 1,047 qrels comprise 944 relevance-2 and 103 relevance-1 pairs, each with matching evidence. Exact normalized-text duplicates and unjudged chunks are quantified in `chunk_qrels_audit.json`; {audit['chunks_not_in_any_positive_qrel']} chunks have no positive qrel.

Разметка выполнялась с использованием LLM и ручного аудита и не является независимой двойной человеческой разметкой с измеренным межаннотаторским согласием. Неоценённые фрагменты не считаются доказанно нерелевантными, однако при вычислении метрик учитываются только положительные qrels, поэтому неполнота pooling может влиять на оценку retrieval.

Точное число и квалификация экспертов, полный исторический pooling и официальные URL по каждому документу остаются в `AUTHOR_INPUT_REQUIRED.md`.

{technical_text}

{mechanism_text}

{controls_text}

{reranker_text}

{latency_text}

{operational_text}

{statistics_text}

## Reproducibility and limitations

`REPRODUCIBILITY.md` records the analysis git commit (`{repro['git_commit_at_supplement_analysis']}`), model and prompt fingerprints, GGUF size/SHA-256, llama.cpp build/runtime, retrieval parameters, Jina settings, seed schedules and commands. `source_artifact_manifest.json` binds every accepted original full run and the single deduplicated report by hashes. `raw_artifact_manifest.json` identifies large local raw artifacts without publishing raw responses. `SHA256SUMS` covers every other package file.

The original full runs used 548 punctuation-sensitive groups. The single `deduplicated544_metrics_latency.json` report is computed directly from their saved representative predictions/traces, `llm_calls.jsonl` provenance and per-chunk maximum union qrels; no scoring run directories or new executions are created. Fixed seeds reproduce schedules but do not guarantee bitwise-identical llama.cpp generations. ADORE-retry2 seed0 is a disclosed post-hoc composite technical repair and must be read with its strict sensitivity result.

There is **no independent external held-out test**. The benchmark is Russian and domain-specific; model/prompt development and smoke runs used the same domain. Query-group independence is approximate because semantically related groups may remain. The current audit is limited to exact normalized-text duplication; no semantic duplicate claim is made. Unjudged chunks are scored as non-positive, so incomplete pooling can bias recall downward. Точное число и квалификация экспертов, дата сбора вопросов, детальные правила аннотации и разрешения споров, полный исторический pooling и официальные URL по каждому документу остаются открытыми для полного методологического описания.
"""


def _reproducibility(repro: dict) -> str:
    models = repro["models"]
    runtime = repro["llama_cpp"]
    retrieval = repro["retrieval_parameters"]
    prompts = repro["prompt_sha256"]
    prompt_rows = "\n".join(f"| {name} | `{digest}` |" for name, digest in prompts.items())
    config_rows = "\n".join(f"| {run_id} | `{digest}` |" for run_id, digest in repro["config_sha256"].items())
    audit = repro["reranker_input_token_audit"]
    audit_text = (
        f"Pinned-tokenizer audit: {audit['documents_over_cap']}/{audit['documents']} chunks over the 8,192-token cap; "
        f"{audit['queries_over_cap']}/{audit['queries']} representative queries over the 1,024-token cap. "
        f"Observed maxima: {audit['document_max_tokens']} and {audit['query_max_tokens']} tokens. "
        f"Common-reranker input truncation detected: {str(audit['input_truncation_detected']).lower()}. See `reranker_input_token_audit.json`."
    )
    return f"""# Reproducibility

## Analysis identity and scope

- Supplement analysis git commit: `{repro['git_commit_at_supplement_analysis']}`.
- Primary scoring: 544 deduplicated punctuation-stripped answerable groups; seeds 0/1/2; no run limit; unique-query macro metrics.
- This supplement is derived offline analysis, not a new independent experiment. No LLM, full retrieval, ADORE, embedding or reranker calls were executed.
- Historical full runs may have different git revisions and dirty states. Their run-specific source hashes are in `reproducibility_manifest.json` and sanitized manifests; the supplement commit is not misrepresented as the original execution commit.
- Accepted ADORE seed0 is the disclosed retry2 composite. Strict and replacement component manifests and hashes are retained separately.

## Models and runtime

| Component | Pinned identity |
|---|---|
| LLM served ID | `qwen36-35b` |
| GGUF | `{models['llm']['gguf_filename']}` |
| GGUF size | {models['llm']['size_bytes']} bytes |
| GGUF SHA-256 | `{models['llm']['sha256']}` |
| GGUF quantization | `{models['llm']['quantization']}` |
| Dense model | `{models['dense']['name']}` |
| Dense revision | `{models['dense']['revision']}` |
| Reranker | `{models['reranker']['name']}` |
| Reranker revision | `{models['reranker']['revision']}` |
| Reranker dtype/device | `{models['reranker']['dtype']}` / `{models['reranker']['device']}` |
| Reranker max context | {models['reranker']['max_context_tokens']} tokens |

The upstream Qwen repository/revision and a separately configured Dense-Jina maximum context are not established by saved artifacts; see `AUTHOR_INPUT_REQUIRED.md`.

llama.cpp build info: `{runtime['props']['build_info']}`. The recorded full commit is `1579b02545274244eb159d204218d8dfab37baf0` in `docs/stochastic_evaluation_protocol.md`. Runtime had three slots, server context 147,456 (49,152 tokens per slot), batch/ubatch 4,096/512, flash attention on, q8_0 KV caches, draft-MTP with `--spec-draft-n-max 2`, and three client calls/query workers in flight. Effective worker/batch threads and continuous batching were not exposed and are not inferred. The sanitized argv, default sampler fields and chat-template SHA-256 are in `reproducibility_manifest.json`.

## Prompt and configuration hashes

| Prompt configuration | SHA-256 |
|---|---|
{prompt_rows}

| Accepted raw run | Effective config SHA-256 |
|---|---|
{config_rows}

Individual ADORE prompt hashes, source-code hashes, component runtime records and original config/artifact hashes are in `reproducibility_manifest.json` and `manifests/`. Public configs replace local absolute model/executable paths with filenames or repository-relative paths; hashes refer to the original bytes.

## Retrieval parameters

- Shared candidate/final cutoff: {retrieval['candidate_k']}/{retrieval['final_k']}.
- BM25: Lucene RussianAnalyzer, `k1={retrieval['bm25']['k1']}`, `b={retrieval['bm25']['b']}`.
- RM3: Pyserini, feedback documents={retrieval['rm3']['fb_docs']}, terms={retrieval['rm3']['fb_terms']}, original query weight={retrieval['rm3']['original_query_weight']}, filter_terms={str(retrieval['rm3']['filter_terms']).lower()}.
- MuGI-Dense: calibration alpha={retrieval['mugi_dense_jina']['calibration_alpha']}, reciprocal k={retrieval['mugi_dense_jina']['reciprocal_k']}, existing full FAISS, no BM25 and no new LLM calls.
- MuGI-Hybrid/B1W RRF: `k={retrieval['rrf_k']}` primary, one-based `1/(k+rank)` contributions, canonical-ID ties, limit=60. Sensitivity grid 0/10/20/40/60/80/100 is exploratory only.
- ADORE: max rounds={retrieval['adore']['max_rounds']}, pseudo-references={retrieval['adore']['k_pseudo_refs']}, alpha={retrieval['adore']['alpha_repeat']}, retrieval depth={retrieval['adore']['retrieval_depth']}, judge depth={retrieval['adore']['judge_depth']}, evidence scope={retrieval['adore']['evidence_scope']}, num_threads={retrieval['adore']['generation']['num_threads']}. Retry2 applies at most two additional attempts only for `finish_reason=length`; model/prompts/sampler/token limits are unchanged. Full stopping and generation parameters are in the JSON manifest.

Jina dense encoding uses `task=retrieval`, query prompt `query`, index document prompt `document`, normalized embeddings and FAISS inner product. MuGI-Dense contextual inputs are separately encoded original-query/reference pairs; arithmetic context pooling and calibration follow the saved manifest. The common reranker receives the original group query and document texts in candidate input order, uses `top_n=len(documents)`, max context 32,768 and resolves equal scores by original input index. The pinned reranker internally caps the query at 1,024 tokens and each document at 8,192, forms one or more listwise blocks by token capacity (125-document heuristic never reached by a 60-ID list), combines block query embeddings by raw-score-derived weights and computes final cosine scores for all candidates. Stored chunk text and candidate identity sets are unchanged; the cap is not a candidate-count cutoff.

{audit_text}

## Seed schedules

- Base seeds: 0, 1, 2. Deterministic systems run once and are not independent seed samples.
- Query2doc: configured seed + base seed.
- CSQE: base seed for KEQE and base seed + 1 for corpus extraction.
- MuGI: base seed + reference index for five references.
- HyDE: base seed + document index for eight documents.
- ADORE: `(SHA256(canonical call identity) + base_seed) & 0x7fffffff`.
- Fixed seeds reproduce schedules, not bitwise-identical llama.cpp generations.

## Original versus derived artifacts

1. **Original full runs:** 548 intermediate groups; contain original model calls, predictions, traces, raw responses and latency. They remain local and are listed with run IDs, relative paths, sizes and hashes in `raw_artifact_manifest.json`.
2. **Deduplicated metrics/latency:** one JSON report computed directly from the original runs with representative prediction reuse, union qrels and zero new LLM calls. No derived run directories, copied predictions or copied traces are created.
3. **This supplement:** document inventory, question/qrels/chunk audits, Hybrid/RRF and pre/post-reranker per-query/aggregate diagnostics, and independent statistical verification. These are newly derived analysis artifacts, not new systems or fresh full runs.

## Commands

Compute the single 544-group report directly from the original 548-group runs, then rebuild this supplement into a **new empty destination**. The scoring command writes one file, requires an existing parent directory and creates no run directories:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m retrieval_eval.deduplicated_scoring \\
  --config configs/retrieval_eval.yaml \\
  --deterministic-run var/benchmark/final/evaluation/retrieval/full_primary_np3_mtp2_deterministic \\
  --stochastic-run var/benchmark/final/evaluation/retrieval/full_primary_np3_mtp2_retry2_stochastic_seed0 \\
  --stochastic-run var/benchmark/final/evaluation/retrieval/full_primary_np3_mtp2_stochastic_seed1 \\
  --stochastic-run var/benchmark/final/evaluation/retrieval/full_primary_np3_mtp2_stochastic_seed2 \\
  --output var/benchmark/final/evaluation/retrieval/deduplicated544_metrics_latency_rebuilt.json

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m retrieval_eval.article_supplement \\
  --root . \\
  --deduplicated-report var/benchmark/final/evaluation/retrieval/deduplicated544_metrics_latency_rebuilt.json \\
  --output var/benchmark/final/evaluation/retrieval/article_ready_supplement_rebuilt
```

Run tests:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pytest -q
```

Verify package hashes from the package directory:

```bash
sha256sum -c SHA256SUMS
```

The following are entry points for a separately authorized reproduction, **not commands run for this supplement**. Use new run/output IDs; existing destinations are never overwritten:

```bash
JAVA_HOME="$PWD/jdk21" PATH="$PWD/jdk21/bin:$PATH" PYTHONPATH=src venv/bin/python \\
  -m retrieval_eval.full_protocol --config configs/retrieval_eval.yaml \\
  --run-prefix NEW_FULL_RUN_PREFIX
```

Primary seven-comparison inference and the supplementary pairwise aggregate are rebuilt by `retrieval_eval.article_supplement` from the same single report. No `seed_aggregate` output root or scoring run directory is required.

Exact source IDs, component policies and hashes are in the manifests; do not substitute another run silently. Full-run reproduction additionally requires the pinned local model/runtime and is not bitwise guaranteed merely by fixed seeds.

## Package integrity and privacy

`input_integrity.json` is captured before derived analysis. `final_integrity.json` rechecks protected benchmark, corpus, index, config, source and run hashes. `SHA256SUMS` includes every package file other than the checksum file itself. No `.env`, credentials, absolute local paths or raw-response archives are included. Large raw artifacts require author-controlled local access through `raw_artifact_manifest.json`; they are not downloaded or published automatically.
"""


def _statistical_markdown(stats: dict) -> str:
    return f"""# Statistical audit

Status: **{stats['status']}**.

The independent audit reconstructed every within-seed effect, averaged effects over seeds 0/1/2 within each of 544 query groups, reran the deterministic 10,000-resample group bootstrap and 10,000 two-sided sign-flip permutations, and independently applied Holm correction to the seven predefined comparisons separately for each metric. Raw and adjusted p-values, CIs and W/T/L matched the saved primary artifacts within 1e-12.

The independent analysis unit is the query group. Seeds are repeated stochastic conditions, not additional independent query rows. B1W deterministic values are paired by group within each seed without adding independent observations.

Confirmatory scope is restricted to the seven predefined comparisons, with `Final_Recall@60` primary. RRF sensitivity, RRF pool controls, smoke/full, pre/post-reranker analysis, strict one-seed ADORE sensitivity and supplementary 36-pair raw differences are exploratory. The supplementary aggregate has 58,752 unique rows and no supplementary p-values or CIs; it is not used to search for additional significant claims.

The synthetic reference test named in `statistical_audit.json` demonstrates that the implemented seed-averaging produces different inference from an incorrect seed-query pseudoreplication analysis on known data. Full numerical tolerances and source hashes are in `statistical_audit.json`.

The original smoke/full artifact retains its 548-group execution scope. Final 544-group quality and representative-subset latency come from the single direct report, not from scoring run directories.
"""


def _audit_public_package(output: Path) -> None:
    forbidden = re.compile(r"/(?:home|Users|root)/[^\s\"']+")
    for path in output.rglob("*"):
        if not path.is_file():
            continue
        if path.name == ".env" or path.suffix in {".pkl", ".gguf"}:
            raise RuntimeError(f"Forbidden local/binary artifact in public package: {path.name}")
        if path.suffix.lower() not in {".json", ".jsonl", ".md", ".csv", ".yaml", ".py", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8")
        match = forbidden.search(text)
        if match:
            raise RuntimeError(f"Absolute local path leaked into {path.name}: {match.group(0)}")
        if re.search(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----", text) or re.search(r"\bAKIA[0-9A-Z]{16}\b", text):
            raise RuntimeError(f"Potential secret material in {path.name}")


def write_publication_files(root: Path, output: Path, source_manifest: dict) -> None:
    flow = _read_json(output / "question_group_flow.json")
    audit = _read_json(output / "chunk_qrels_audit.json")
    mechanism = _read_json(output / "mugi_hybrid_mechanism.json")
    sensitivity = _read_json(output / "rrf_sensitivity.json")
    reranker = _read_json(output / "reranker_before_after.json")
    stats = _read_json(output / "statistical_audit.json")
    paired = _read_json(output / "paired_statistics.json")
    _copy_analysis_inputs(root, output, source_manifest)
    repro = _provenance(root, output, source_manifest)
    (output / "dataset_construction.md").write_text(_dataset_markdown(flow, audit), encoding="utf-8")
    (output / "AUTHOR_INPUT_REQUIRED.md").write_text(_author_input(), encoding="utf-8")
    technical_text = _technical_definitions_article()
    mechanism_text = _mechanism_article(mechanism, sensitivity)
    controls_text = _rrf_controls_article(_read_json(output / "rrf_pool_controls.json"))
    reranker_text = _reranker_article(
        reranker,
        _read_json(output / "reranker_input_token_audit.json"),
    )
    deduplicated_report = _read_json(output / DEDUPLICATED_REPORT_NAME)
    latency_text = _latency_article(deduplicated_report)
    operational_text = _operational_article(deduplicated_report)
    statistics_text = _statistics_article(stats, paired)
    (output / "article_supplement.md").write_text(
        _article_supplement(flow, audit, technical_text, mechanism_text, controls_text, reranker_text, latency_text, operational_text, statistics_text, repro),
        encoding="utf-8",
    )
    (output / "REPRODUCIBILITY.md").write_text(_reproducibility(repro), encoding="utf-8")
    (output / "statistical_audit.md").write_text(_statistical_markdown(stats), encoding="utf-8")
    publication_manifest = {
        "schema_version": 1,
        "article_entrypoint": "article_supplement.md",
        "derived_analysis": True,
        "new_independent_experiment": False,
        "primary_rrf_k": PRIMARY_RRF_K,
        "query_groups": 544,
        "seeds": [0, 1, 2],
        "raw_artifact_manifest": "raw_artifact_manifest.json",
        "checksums": "SHA256SUMS",
        "checksum_file_excludes_itself": True,
        "external_held_out_test_created": False,
    }
    write_json(output / "publication_manifest.json", publication_manifest)
    _audit_public_package(output)
