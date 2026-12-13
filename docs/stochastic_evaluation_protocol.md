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

At `base_seed=0`, every legacy derivation is unchanged. Seeds 1 and 2 deterministically shift every per-call seed. Call identities do not contain base_seed and remain stable across schedules.

Dependent systems require their source systems in the same run, earlier in system order, with the same base_seed. Runner rejects target-only and standalone disk reuse. In-run source manifests carry base_seed and query count. Generations or rankings from another seed or run are forbidden.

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
- common reranker/scorer determinism is checked only for identical candidate lists;
- stochastic variation is summarized across seeds, not hidden by choosing a preferred run.
