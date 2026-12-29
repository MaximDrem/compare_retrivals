# Stochastic evaluation protocol

## Scope

This protocol does not change the model, prompts, sampler, backends, stopping rules, ADORE thread count, retrieval policies, or existing run artifacts. AR-1 and AR-1-QA are excluded from the primary full matrix; their source files are unchanged.

The full benchmark uses answerable unique query groups. Metrics remain unique-query macro averages. There is no ground-truth partial credit: no-relevance contributes zero.

## Audit of the two smoke runs

Compared run directories:

- `final_matrix_smoke_32_integrated`
- `final_matrix_smoke_32_repro`

Audit artifacts are stored separately in `reproducibility_audit_integrated_vs_repro`:

- `summary.json`: per-system counts and first divergent call;
- `calls.jsonl`: per-call identities, seeds, available output hashes, category and missing artifacts;
- `runtime.json`: current server observation and historical-provenance limitations.

The compared runs predate wire-level request logging. They do not contain actual HTTP request bodies, canonical request hashes, or complete raw responses before normalization/parsing. Consequently their exact classifications are category 4, even where normalized outputs can be compared. Reconstructed prompts or equal prompt-token counts are diagnostic evidence, not proof of actual request identity.

| System | Identity and saved-output result | Audit interpretation |
|---|---|---|
| Query2doc | 32/32 identities matched; seed 0 in both; 22 accepted outputs equal, 10 differ | Source hash and intended schedule unchanged. Exact payload comparison is unavailable; no implementation payload fix is justified. First divergence is the first generation for `Какой документ...`. |
| CSQE | 64/64 identities matched; 61 accepted outputs equal, 3 differ | Same source, roles KEQE/corpus_extraction and seeds. First divergence is KEQE for `Кто утверждает паспорт регионального проекта?`; exact wire category remains 4. |
| MuGI | 160/160 identities and accepted outputs equal | No observed generation divergence in these two runs. |
| HyDE | 256 intended identities per run; final rankings reproduced | Historical raw generations and identities were not persisted, so generation outputs cannot be audited. New runs persist all eight call records and raw responses. |
| ADORE | 1378/1394 calls; 814 identities matched; first reformulator has the same identity and seed 1015899897 but different accepted text | Source unchanged. Later missing identities and different search observations are downstream of earlier divergence, not independent evidence of unstable identity derivation. Exact wire category remains 4. |
| AR-1 | 88/86 calls; first divergence at step 1 for `Кто подписывает годовой отчет?`; seed 53005507 in both | Initial reconstructed request and prompt_tokens agree, raw content differs. Strong diagnostic evidence of llama.cpp runtime stochasticity, but actual request hash is absent. No AR code change. |
| AR-1-QA | 134/134 calls; first divergence at step 1 for `До какой даты должно быть сформировано исполнение по результату?`; seed 115734637 in both | Same limitation as AR-1. Later agent/QA history changes are downstream. No AR code change. |

Query2doc-Dense, CSQE-Dense, MuGI-Dense and MuGI-Hybrid make no new LLM calls. Their lineage and stochasticity are inherited from their same-run sources; dense encoding, RRF and scoring are deterministic given identical inputs.

For deterministic BM25, BM25+RM3, Dense-Jina and B1W, all 32 candidate lists, final rankings and per-query metrics matched. MuGI/MuGI-Dense/MuGI-Hybrid and HyDE rankings also matched. Whenever candidate lists matched in the two runs, final IDs and scores matched, including the common reranker.

## Runtime metadata

The observed server is llama.cpp commit `1579b02545274244eb159d204218d8dfab37baf0`, build `b12977-1579b0254`, with three parallel slots, context 147456, batch/ubatch 4096/512, flash attention on, q8_0 KV caches and draft-MTP speculative decoding. The model fingerprint is frozen in each run manifest.

The server command does not explicitly set worker or batch thread counts. Effective threads and continuous batching are not exposed by `/props`; no values are inferred. The current observation is not proof that all historical runtime details were identical because the old manifests did not persist them. New CLI runs capture build info, sanitized server argv, slots, defaults, chat-template hash and model metadata without HTTP headers or secrets.

Fixed per-call seeds guarantee the schedule, not bitwise-identical llama.cpp generations. Parallel slots, batching, GPU reduction order and speculative decoding may affect sampling. These parameters must be recorded, not tuned for metrics.

## Exact request provenance for new runs

For each non-AR LLM HTTP call, `llm_calls.jsonl` stores:

1. stable identity: query, system, role, step/round, call_index, retry and chunk_id where applicable;
2. the actual JSON body sent to llama.cpp, including messages, schema if any, served model ID, token limit, all sampler fields, enable_thinking and per-call seed;
3. reasoning format alongside the body in the canonical effective-request object;
4. SHA-256 of canonical JSON with sorted keys, UTF-8, no insignificant whitespace and no NaN;
5. HTTP status and the complete parsed raw response before stripping, extracting key sentences or JSON parsing.

Latency, timestamps, artifact paths and headers are not part of the request hash. Full responses may contain server metadata; output comparison for audits uses response choices rather than response IDs. AR retains its existing raw attempts and call records and is not part of the primary full matrix.

With these artifacts, matched calls are classified exactly as: same request/output, same request/different output, different request, or missing-artifact. Same request/different output is recorded as runtime stochasticity without changing generation or retrieval policy.

## Frozen base seed schedule

Valid `base_seed` values are 0, 1 and 2. The CLI accepts `--base-seed`; config and manifest persist the effective value. Framework seed 0 remains unchanged for deterministic backends.

| System | Per-call seed |
|---|---|
| Query2doc | `query2doc_seed + base_seed` |
| CSQE | `csqe_seed + base_seed`, then `+1` for corpus extraction |
| MuGI | `mugi_seed + base_seed + reference_index` |
| HyDE | `hyde_seed + base_seed + document_index` |
| ADORE | `(SHA256(call identity) + base_seed) & 0x7fffffff` |
| AR systems, outside primary full | existing `AR base + SHA256(identity)`, with common base injected in shared settings factory; AR source unchanged |

At `base_seed=0`, every baseline derivation is unchanged. Seeds 1 and 2 deterministically shift every per-call seed. Call identities do not contain base_seed and remain stable across schedules.

Dependent systems require their source systems in the same run, earlier in system order, with the same base_seed. Runner rejects target-only and standalone disk reuse. In-run source manifests carry base_seed and query count. Generations or rankings from another seed or run are forbidden.

## Accepted full-run decision

The frozen runtime is **three client in-flight calls, server `-np 3 -c 147456`, 49152 tokens/slot, and `--spec-draft-n-max 2`**. ADORE additionally uses at most two retries only when `finish_reason=length`; model, prompts, sampler and token limits are unchanged. The accepted np3/MTP2 pilot took 2269.03 seconds. np6/MTP4 took 2268.09 seconds and np3/MTP4 took 2269.60 seconds: neither change improved throughput, so they are development experiments only.

The full execution used manually completed unlimited stages over 548 punctuation-sensitive groups. Final quality and representative-subset latency are computed offline over 544 punctuation-stripped groups directly from the original predictions and traces, with union qrels and no new LLM calls. Original run artifacts and 548-group wall-clock reports remain unchanged and are not mixed with derived scoring directories.

Seed 0 is an explicitly disclosed composite: all non-ADORE systems come from `full_primary_np3_mtp2_stochastic_seed0`, while technically failed ADORE was replaced by `full_primary_np3_mtp2_retry2_adore_seed0`. Retry2 was introduced post hoc after the eight original failures and frozen before replacement; this was not selection by metrics. Composite seed0 is not an ordinary strict run and is accompanied by strict-ADORE paired sensitivity. All retained systems and final seeds have zero failures only under this disclosed retry policy.

Final deduplicated metrics and latency are stored in the single report `article_ready_supplement/deduplicated544_metrics_latency.json`; the article entry point is `article_ready_supplement/article_supplement.md`. No derived scoring run directories are used. The original orchestrator performs, in order:

1. one unlimited deterministic run for `BM25,BM25+RM3,Dense-Jina,B1W`;
2. unlimited stochastic runs for the nine-system matrix at base seeds 0, 1 and 2;
3. per-run runtime, completeness, scheduler, provenance and lineage validation;
4. seed aggregation and the original combined 13-system 548-group `full_metrics.json` report;
5. direct single-file 544-group scoring and latency aggregation through `retrieval_eval.deduplicated_scoring`, without creating run directories.

AR-1 and AR-1-QA are excluded. Any technical failure, incomplete group, request/raw-response mismatch, scheduler violation or runtime change stops the protocol before the next stage. Existing destinations are never overwritten.

Run only after explicit full-run confirmation:

```bash
JAVA_HOME="$PWD/jdk21" PATH="$PWD/jdk21/bin:$PATH" PYTHONPATH=src \
  venv/bin/python -m retrieval_eval.full_protocol \
  --config configs/retrieval_eval.yaml \
  --run-prefix full_primary_np3_mtp2_retry2
```

The command has no `--limit`: all answerable groups are required. The original execution report is `full_primary_np3_mtp2_retry2_report/full_metrics.json` under the configured evaluation output directory. The final 544-group report is generated separately by `retrieval_eval.deduplicated_scoring` as one JSON file in an existing analysis directory; the exact command is recorded in `article_ready_supplement/REPRODUCIBILITY.md`.

## Frozen parallel runtime protocol

All non-AR LLM systems in the primary matrix share one `LLMScheduler` with `llm_max_in_flight=3`. Independent client pools never bypass this semaphore. The scheduler rejects duplicate call identities and records started, completed, active, unique and maximum observed in-flight calls.

- Query2doc and ADORE process up to three query groups concurrently. Outputs are committed in benchmark group order.
- MuGI maps five references through the shared scheduler; HyDE maps eight hypothetical documents; CSQE maps KEQE and corpus extraction. Returned lists retain call-index order.
- ADORE rounds and per-round dependencies remain sequential. Its existing reformulator/judge pools share the same global three-call limit.
- ADORE retries only `finish_reason=length`, with at most two additional attempts per parse attempt. Retry identity increases monotonically across length and existing judge parse retries. Every attempt gets a deterministic identity-derived seed and a separate request/raw-response record. Other HTTP, empty-output and ordinary parse errors are not retried by the length policy. Exhaustion remains a technical failure; no score fallback is introduced.
- Common reranker code and scores are unchanged. A lock serializes reranker calls when query groups run concurrently.
- Dense encoding, dependent lineage and base_seed rules are unchanged.

`metrics.json` and the manifest persist run wall time, evaluation wall time, unique groups/hour, system-group evaluations/hour, query/LLM concurrency and scheduler counters. Per-query latency includes queueing and reranker-lock waiting. Cumulative dependent latency is a sum of source and dependent stages and need not equal concurrent wall time.

A single 32-group, base_seed=0 performance pilot must precede full evaluation. It checks at most three active calls, no duplicate/lost calls, same-run/same-seed lineage, zero new technical failures, wall time, throughput and request/raw-response completeness. It is a performance/protocol pilot, not a controlled quality comparison. Continuous batching may change generations at unchanged seeds. Serial metrics are development history only; if the pilot is accepted, all final stochastic seeds use this same frozen scheduler.

## Full evaluation design

Primary stochastic matrix, in required dependency order:

`Query2doc,Query2doc-Dense-Jina,MuGI,MuGI-Dense-Jina,MuGI-Hybrid-RRF,HyDE,CSQE,CSQE-Dense-Jina,ADORE`

Run this matrix independently for base seeds 0, 1 and 2 with distinct run IDs. AR-1 and AR-1-QA are not included. Do not select runs by metrics and do not replace failed or divergent generations.

Deterministic `BM25,BM25+RM3,Dense-Jina,B1W` require one baseline run, not three repeats. Report that baseline alongside the stochastic aggregate; do not duplicate its queries into seed samples.

Each seed run retains its own `metrics.json`, per-query metrics, predictions, traces, `llm_calls.jsonl`, effective config and manifest. A run is complete only when every selected system has every query group exactly once and all expected provenance records are present.

Aggregate only the nine stochastic runs with identical systems and group identities:

```bash
PYTHONPATH=src python -m retrieval_eval.seed_aggregate \
  --run-dir <seed-0-run> --run-dir <seed-1-run> --run-dir <seed-2-run> \
  --output <new-aggregate-dir>
```

`seed_metrics.json` first preserves each seed's unique-query macro metrics, then reports mean, sample standard deviation, minimum and maximum across seeds. One-seed SD is null; two- and three-seed SD use the sample estimator. Seeds are never treated as additional independent query samples.

`per_query_by_seed.jsonl` keeps `(base_seed, group_id, system)` unique. `paired_per_query_comparisons.jsonl` compares systems only within the same base_seed and group. Cross-seed pairing is structurally excluded.

## Acceptance gates

Before reporting full results:

- all three seed schedules are present exactly once;
- no missing or duplicate system/group rows;
- dependent lineage is same-run and same-seed;
- no target was selected or discarded based on metrics;
- runtime and model fingerprints are recorded;
- successful non-AR calls have actual request hashes and raw responses;
- scheduler maximum is at most three, started equals completed, active is zero and duplicate rejections are zero;
- all final seeds use the same frozen parallel scheduler;
- common reranker/scorer determinism is checked only for identical candidate lists;
- stochastic variation is summarized across seeds, not hidden by choosing a preferred run.
