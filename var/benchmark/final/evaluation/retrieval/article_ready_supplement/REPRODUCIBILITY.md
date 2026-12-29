# Reproducibility

## Analysis identity and scope

- Supplement analysis git commit: `1cbd1069a485a6d2a3087c970fe0910cdcb88914`.
- Primary scoring: 544 deduplicated punctuation-stripped answerable groups; seeds 0/1/2; no run limit; unique-query macro metrics.
- This supplement is derived offline analysis, not a new independent experiment. No LLM, full retrieval, ADORE, embedding or reranker calls were executed.
- Historical full runs may have different git revisions and dirty states. Their run-specific source hashes are in `reproducibility_manifest.json` and sanitized manifests; the supplement commit is not misrepresented as the original execution commit.
- Accepted ADORE seed0 is the disclosed retry2 composite. Strict and replacement component manifests and hashes are retained separately.

## Models and runtime

| Component | Pinned identity |
|---|---|
| LLM served ID | `qwen36-35b` |
| GGUF | `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` |
| GGUF size | 18209036576 bytes |
| GGUF SHA-256 | `df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf` |
| GGUF quantization | `IQ4_XS - 4.25 bpw` |
| Dense model | `jinaai/jina-embeddings-v5-text-small` |
| Dense revision | `dd76d535f5447ca3897a9c893fb1e612ead98192` |
| Reranker | `jinaai/jina-reranker-v3.5` |
| Reranker revision | `e8a93f33f0b22108f8c2364f8484ce3422552fbc` |
| Reranker dtype/device | `auto` / `cuda` |
| Reranker max context | 32768 tokens |

The upstream Qwen repository/revision and a separately configured Dense-Jina maximum context are not established by saved artifacts; see `AUTHOR_INPUT_REQUIRED.md`.

llama.cpp build info: `b12977-1579b0254`. The recorded full commit is `1579b02545274244eb159d204218d8dfab37baf0` in `docs/stochastic_evaluation_protocol.md`. Runtime had three slots, server context 147,456 (49,152 tokens per slot), batch/ubatch 4,096/512, flash attention on, q8_0 KV caches, draft-MTP with `--spec-draft-n-max 2`, and three client calls/query workers in flight. Effective worker/batch threads and continuous batching were not exposed and are not inferred. The sanitized argv, default sampler fields and chat-template SHA-256 are in `reproducibility_manifest.json`.

## Prompt and configuration hashes

| Prompt configuration | SHA-256 |
|---|---|
| query2doc | `c1942d41430a685b63ecdf3e554c5278f1c108046b5f615db68e2f21468c563f` |
| csqe | `5abf848eabd8916fccc01735817de8ce10a4685bee3ff4257584d98051df514b` |
| mugi | `cc4984f7b534818915f58f81a32c8bbd4f9bead752fc439592177117b147b00d` |
| hyde | `be6ec3ae58474b3c695db7279dbbda6d16225f03eae790a7608be2d56632bcc7` |
| adore | `bbe660f00290dcdbc2980a40a598ad33bcb99401ea187e5d254e3092c3d69944` |

| Accepted raw run | Effective config SHA-256 |
|---|---|
| full_primary_np3_mtp2_deterministic | `5ce88387c1026c3c926a0aa64fc81c97c478dfab8cde9c26f4c8d37967a88e33` |
| full_primary_np3_mtp2_retry2_stochastic_seed0 | `240f1c4e94209a12b495f77349b241873c0c1e0fab2cb9a8279ebf590df2f133` |
| full_primary_np3_mtp2_stochastic_seed1 | `1ced4ebbcee61e4da0776ad22eb1461892aaaad1f9714837c666478b6b7166ce` |
| full_primary_np3_mtp2_stochastic_seed2 | `5bb7183ce9d0abe90bb5ceb9567ce06029960a1e30f627753e3a9ff471d0d6f9` |

Individual ADORE prompt hashes, source-code hashes, component runtime records and original config/artifact hashes are in `reproducibility_manifest.json` and `manifests/`. Public configs replace local absolute model/executable paths with filenames or repository-relative paths; hashes refer to the original bytes.

## Retrieval parameters

- Shared candidate/final cutoff: 60/60.
- BM25: Lucene RussianAnalyzer, `k1=0.9`, `b=0.4`.
- RM3: Pyserini, feedback documents=10, terms=10, original query weight=0.5, filter_terms=false.
- MuGI-Dense: calibration alpha=0.2, reciprocal k=4, existing full FAISS, no BM25 and no new LLM calls.
- MuGI-Hybrid/B1W RRF: `k=60` primary, one-based `1/(k+rank)` contributions, canonical-ID ties, limit=60. Sensitivity grid 0/10/20/40/60/80/100 is exploratory only.
- ADORE: max rounds=5, pseudo-references=5, alpha=5, retrieval depth=1000, judge depth=10, evidence scope=previous_round, num_threads=3. Retry2 applies at most two additional attempts only for `finish_reason=length`; model/prompts/sampler/token limits are unchanged. Full stopping and generation parameters are in the JSON manifest.

Jina dense encoding uses `task=retrieval`, query prompt `query`, index document prompt `document`, normalized embeddings and FAISS inner product. MuGI-Dense contextual inputs are separately encoded original-query/reference pairs; arithmetic context pooling and calibration follow the saved manifest. The common reranker receives the original group query and document texts in candidate input order, uses `top_n=len(documents)`, max context 32,768 and resolves equal scores by original input index. The pinned reranker internally caps the query at 1,024 tokens and each document at 8,192, forms one or more listwise blocks by token capacity (125-document heuristic never reached by a 60-ID list), combines block query embeddings by raw-score-derived weights and computes final cosine scores for all candidates. Stored chunk text and candidate identity sets are unchanged; the cap is not a candidate-count cutoff.

Pinned-tokenizer audit: 0/5359 chunks over the 8,192-token cap; 0/544 representative queries over the 1,024-token cap. Observed maxima: 3060 and 85 tokens. Common-reranker input truncation detected: false. See `reranker_input_token_audit.json`.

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
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m retrieval_eval.deduplicated_scoring \
  --config configs/retrieval_eval.yaml \
  --deterministic-run var/benchmark/final/evaluation/retrieval/full_primary_np3_mtp2_deterministic \
  --stochastic-run var/benchmark/final/evaluation/retrieval/full_primary_np3_mtp2_retry2_stochastic_seed0 \
  --stochastic-run var/benchmark/final/evaluation/retrieval/full_primary_np3_mtp2_stochastic_seed1 \
  --stochastic-run var/benchmark/final/evaluation/retrieval/full_primary_np3_mtp2_stochastic_seed2 \
  --output var/benchmark/final/evaluation/retrieval/deduplicated544_metrics_latency_rebuilt.json

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m retrieval_eval.article_supplement \
  --root . \
  --deduplicated-report var/benchmark/final/evaluation/retrieval/deduplicated544_metrics_latency_rebuilt.json \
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
JAVA_HOME="$PWD/jdk21" PATH="$PWD/jdk21/bin:$PATH" PYTHONPATH=src venv/bin/python \
  -m retrieval_eval.full_protocol --config configs/retrieval_eval.yaml \
  --run-prefix NEW_FULL_RUN_PREFIX
```

Primary seven-comparison inference and the supplementary pairwise aggregate are rebuilt by `retrieval_eval.article_supplement` from the same single report. No `seed_aggregate` output root or scoring run directory is required.

Exact source IDs, component policies and hashes are in the manifests; do not substitute another run silently. Full-run reproduction additionally requires the pinned local model/runtime and is not bitwise guaranteed merely by fixed seeds.

## Package integrity and privacy

`input_integrity.json` is captured before derived analysis. `final_integrity.json` rechecks protected benchmark, corpus, index, config, source and run hashes. `SHA256SUMS` includes every package file other than the checksum file itself. No `.env`, credentials, absolute local paths or raw-response archives are included. Large raw artifacts require author-controlled local access through `raw_artifact_manifest.json`; they are not downloaded or published automatically.
