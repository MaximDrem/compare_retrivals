# Article-ready supplementary analysis

## Scope

This package is an **offline supplement to the existing full runs**, not a new independent retrieval experiment. It uses the restored 544-answerable-group protocol and stochastic base seeds 0/1/2. No new LLM calls, full retrieval, ADORE execution, reranking or embedding calls were made. Existing system results and `article_analysis.md` were not modified, no new retrieval system was introduced, and RRF `k=60` remains primary.

## Dataset summary

The frozen corpus contains 65 documents and 5,359 chunks. There are 630 question rows: 617 with positive qrels and 13 without. Coverage labels are 602 sufficient, 15 partial and 13 insufficient. All rows yield 556 deduplicated normalized groups; 12 no-positive-qrel groups are not scored, leaving **544 answerable scoring groups**. Rows and normalized groups are not interchangeable, and this is not a simple 630→617→556→544 sequential filter.

Корпус включает 65 нормативных правовых актов из открытых источников, актуальных на момент формирования набора в сентябре 2026 года. Документы преобразованы в 5 359 фрагментов с сохранением структуры нормативного текста и устойчивых идентификаторов. Исходные 630 вопросов собраны вручную от экспертов предметной области. Chunk-level qrels строились с использованием LLM для формирования и оценки кандидатов и последующего ручного аудита evidence и покрытия, включая пересмотр кандидатов и дополнительный поиск evidence. Итоговая оценка использует 544 answerable query groups и 1 047 положительных qrels.

The final 1,047 qrels comprise 944 relevance-2 and 103 relevance-1 pairs, each with matching evidence. Exact normalized-text duplicates and unjudged chunks are quantified in `chunk_qrels_audit.json`; 4884 chunks have no positive qrel.

Разметка выполнялась с использованием LLM и ручного аудита и не является независимой двойной человеческой разметкой с измеренным межаннотаторским согласием. Неоценённые фрагменты не считаются доказанно нерелевантными, однако при вычислении метрик учитываются только положительные qrels, поэтому неполнота pooling может влиять на оценку retrieval.

Точное число и квалификация экспертов, полный исторический pooling и официальные URL по каждому документу остаются в `AUTHOR_INPUT_REQUIRED.md`.

### Retrieval-system definitions

**B1W** is the deterministic hybrid of the original-query BM25 and Dense-Jina rankings, each returning up to 60 IDs. For an ID at one-based rank `r_b` in BM25 and `r_d` in Dense, its RRF score is `1/(60+r_b)` when present in that branch plus `1/(60+r_d)` when present in the other. Missing IDs contribute nothing. Scores are sorted descending with canonical chunk-ID tie-breaking and truncated to 60 IDs, after which the same common reranker is applied. B1W makes no LLM calls and is evaluated once, not replicated as three independent seed runs.

**KEQE** is the knowledge-generation stage of **CSQE**, not a separately registered retrieval system. For each original query, the LLM first produces two coherent answer-like knowledge fragments without retrieved documents or qrels. Independently, the corpus-extraction stage receives the initial BM25 top-10 documents, each truncated to 128 Russian-spaCy tokens and at most 1,280 characters, and extracts verbatim key sentences from documents judged relevant by the LLM. The KEQE calls use the base seed and the corpus-extraction calls use base seed + 1. The final BM25 query contains the original query twice, the KEQE generations and the extracted sentences; it is lowercased before the final search. CSQE-Dense reuses those same accepted generations and expansions rather than generating new ones.


### MuGI-Hybrid-RRF mechanism

Hybrid uses the two saved same-run/same-seed pre-reranker rankings: MuGI@60 and native MuGI-Dense-Jina@60. For each ID, the existing implementation sums `1/(k + one_based_rank)` over the branches, applies deterministic canonical-ID tie-breaking and truncates to 60 IDs. No generation, BM25/Dense search or internal reranker is added by fusion. All 544 saved Hybrid candidate rankings at every seed were reproduced exactly with `k=60`.

| Seed | MuGI R@60 | MuGI-Dense R@60 | Hybrid R@60 | Pre-fusion union R (diagnostic) |
|---|---:|---:|---:|---:|
| 0 | 0.8386 | 0.8703 | 0.9009 | 0.9287 |
| 1 | 0.8422 | 0.8710 | 0.9033 | 0.9321 |
| 2 | 0.8350 | 0.8685 | 0.9037 | 0.9308 |
| Mean of seeds | 0.8386 | 0.8699 | 0.9027 | 0.9306 |

The pre-fusion union has no 60-ID limit and is **only a coverage ceiling diagnostic**, not another retrieval system. Across seeds, mean intersection size is 23.87, mean candidate-set Jaccard is 0.2601, and mean pre-fusion union size is 96.13. The per-seed minima/maxima and every per-group value are retained in the JSON/JSONL artifacts.

Mean unique relevant group-chunk pairs per seed are MuGI 706.00, MuGI-Dense 752.67, Hybrid 787.33, and union 820.33. Mean distinct relevant IDs per seed are respectively 405.67, 424.33, 430.00, and 444.00. Distinct candidate IDs across all 544 groups per seed are MuGI 3271.7, Dense 3248.7, Hybrid 3376.3.

Branch-exclusive macro contributions to union recall are BM25-only 0.0606 and Dense-only 0.0920. RRF at the primary cutoff loses on average 33.00 relevant group-chunk pairs per seed relative to the union: 13.67 present in MuGI and 19.33 present in MuGI-Dense. Loss provenance overlaps when an ID occurs in both branches, so branch losses need not add to the union loss.

### Exploratory RRF sensitivity

The grid `k = 0, 10, 20, 40, 60, 80, 100` was fixed before computation. Each cell uses the same saved branch rankings, the existing RRF implementation, `limit=60` and canonical-ID ties. Min/max are over the three seed-level macro recalls, not over 1,632 independent observations.

| RRF k | Mean R@60 | Min–max across seed macros | Mean relevant pairs lost vs union | Mean groups with changed ranking / top-60 set vs k60 |
|---:|---:|---:|---:|---:|
| 0 | 0.9027 | 0.9009–0.9037 | 33.00 | 543.67/0.33 |
| 10 | 0.9027 | 0.9009–0.9037 | 33.00 | 543.33/0.00 |
| 20 | 0.9027 | 0.9009–0.9037 | 33.00 | 542.00/0.00 |
| 40 | 0.9027 | 0.9009–0.9037 | 33.00 | 497.33/0.00 |
| 60 (primary) | 0.9027 | 0.9009–0.9037 | 33.00 | 0.00/0.00 |
| 80 | 0.9027 | 0.9009–0.9037 | 33.00 | 365.67/0.00 |
| 100 | 0.9027 | 0.9009–0.9037 | 33.00 | 434.67/0.00 |

This grid is exploratory. It was not used to select a configuration, and no significance claim is made across k. **k=60 remains the primary configuration.** The primary k=60 rows exactly match the saved Hybrid candidate rankings and article-ready metrics.


### RRF candidate-pool controls

Both controls use the same saved same-seed MuGI and MuGI-Dense candidate rankings and a maximum of 60 unique IDs. `Top30+Top30` takes the first 30 IDs per branch, MuGI first for deterministic ordering, and does not fill the tail beyond depth 30. Round-robin alternates MuGI then Dense by rank, skips duplicates and stops at 60. No control was selected by metrics and no common reranker was executed.

| Control | Mean candidate size | Control R@60 | Hybrid R@60 | Hybrid−control, p.p. | W/T/L over 544 seed-averaged groups |
|---|---:|---:|---:|---:|---:|
| Top30 MuGI + Top30 Dense | 48.80 | 0.8887 | 0.9027 | 1.3960 | 38/505/1 |
| Round-robin, MuGI first | 60.00 | 0.8982 | 0.9027 | 0.4463 | 15/524/5 |

Hybrid retains its primary `k=60` configuration. The comparison distinguishes RRF's score-based 60-ID selection from simply taking the union of two branch heads or alternating branches. W/T/L is computed from effects averaged over seeds within each query group. These are post-hoc exploratory diagnostics without new p-values or confirmatory multiplicity claims. They support a mechanism interpretation of the observed Hybrid gain, but do not exclude every possible pool-size effect or turn the controls into new registered systems. Per-seed metrics, all four quality metrics, candidate-set overlap and per-query effects are in `rrf_pool_controls.json` and `rrf_pool_controls_per_query.jsonl`.


### Common-reranker before/after analysis

Pre metrics are computed from saved `candidate_chunk_ids`; post metrics are recomputed from saved `final_chunks` and checked against the saved per-query and full-report values. Stochastic cells and transition counts are means over seeds 0/1/2; deterministic systems are evaluated once. `Hit gain/loss` counts groups with a 0→1 or 1→0 Hit@10 transition. `Any-relevant enter/leave` counts groups where at least one relevant ID crosses the top-10 boundary; both can occur in one group.

| System | R60 pre | R60 post | R10 pre | R10 post | nDCG10 pre | nDCG10 post | Hit10 pre | Hit10 post | Hit gain/loss groups | Any-relevant enter/leave groups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.7712 | 0.7712 | 0.5658 | 0.7245 | 0.4587 | 0.6350 | 0.6599 | 0.8272 | 98.00/7.00 | 139.00/17.00 |
| BM25+RM3 | 0.7287 | 0.7287 | 0.5080 | 0.6780 | 0.3665 | 0.6056 | 0.5901 | 0.7721 | 104.00/5.00 | 148.00/20.00 |
| Query2doc | 0.8088 | 0.8088 | 0.6204 | 0.7462 | 0.4918 | 0.6573 | 0.7237 | 0.8597 | 84.33/10.33 | 123.00/25.33 |
| Query2doc-Dense-Jina | 0.8389 | 0.8389 | 0.6462 | 0.7662 | 0.5328 | 0.6684 | 0.7659 | 0.8762 | 68.67/8.67 | 116.33/24.67 |
| CSQE | 0.8071 | 0.8071 | 0.6293 | 0.7291 | 0.4961 | 0.6374 | 0.7169 | 0.8352 | 72.67/8.33 | 107.33/31.33 |
| CSQE-Dense-Jina | 0.8674 | 0.8674 | 0.6874 | 0.7773 | 0.5647 | 0.6739 | 0.7966 | 0.8854 | 59.00/10.67 | 104.67/36.67 |
| ADORE-retry2 | 0.8265 | 0.8265 | 0.6760 | 0.7415 | 0.5759 | 0.6502 | 0.7647 | 0.8487 | 58.67/13.00 | 97.33/48.00 |
| MuGI | 0.8386 | 0.8386 | 0.6443 | 0.7580 | 0.5130 | 0.6629 | 0.7537 | 0.8695 | 75.33/12.33 | 118.33/33.67 |
| MuGI-Dense-Jina | 0.8699 | 0.8699 | 0.6876 | 0.7775 | 0.5666 | 0.6797 | 0.8045 | 0.8860 | 55.00/10.67 | 101.33/33.00 |
| MuGI-Hybrid-RRF | 0.9027 | 0.9027 | 0.7146 | 0.7796 | 0.5842 | 0.6810 | 0.8284 | 0.8873 | 47.67/15.67 | 95.00/45.67 |
| Dense-Jina | 0.8500 | 0.8500 | 0.6824 | 0.7639 | 0.5624 | 0.6673 | 0.8033 | 0.8695 | 47.00/11.00 | 85.00/24.00 |
| HyDE | 0.8346 | 0.8346 | 0.6300 | 0.7467 | 0.5053 | 0.6633 | 0.7543 | 0.8646 | 69.67/9.67 | 122.67/28.00 |
| B1W | 0.8614 | 0.8614 | 0.6840 | 0.7736 | 0.5555 | 0.6774 | 0.7960 | 0.8787 | 56.00/11.00 | 97.00/28.00 |

For every system/group/seed, the final ranking is a permutation of the unchanged candidate set and pre/post Recall@60 are identical. Therefore the reranker changes early ordering, not the candidate coverage measured at 60. These pre/post contrasts are exploratory and are not new reranker executions or independent experiments.

Code inspection confirms that the runner passes `group.query` (the original representative question), not an expanded retrieval query, to the common reranker. Documents are constructed in candidate input order; `top_n=len(documents)`; the reranker context setting is 32,768 tokens; scores are sorted by descending score then original input index; all returned candidate indices must form a complete valid permutation. The candidate set is unchanged and final output is the shared 60-ID cutoff.

#### How the 60 candidates fit into 32,768 tokens

The wrapper sets the pinned model tokenizer's `model_max_length` to 32,768 before inference. In the pinned Jina implementation, the query is internally truncated to at most 1,024 tokens and each candidate text to at most 8,192 tokens; this model-side truncation does not alter the stored chunks. The 60 candidates are then processed in input order using a block-size heuristic of 125 documents, so the count heuristic alone never splits a 60-ID list. A block is flushed earlier when the remaining token capacity after adding the current document is at most 8,192. Consequently, a query uses one block when its list fits and multiple listwise blocks when it does not; the candidate set is not shortened to force one block.

Each block performs a forward pass and yields document embeddings plus a query embedding. If multiple blocks are required, their query embeddings are combined by a weighted average, with each block weighted by `max((1+s)/2)` over that block's raw scores. Final scores are cosine similarities between the combined query embedding and every document embedding. The runner still requires all 60 original input indices and resolves equal final scores by original candidate index. Thus 32,768 is a model-tokenizer cap that controls listwise blocking, not permission to drop candidates or an assertion that every 60-chunk list was processed in a single forward pass.

An offline audit with the exact pinned tokenizer measured every one of 5359 chunks and all 544 representative queries. Maximum lengths were 3060 tokens per chunk and 85 tokens per query, respectively below the 8,192/1,024 caps. **No query or chunk was truncated by the common reranker and no reranker input text was lost in the evaluated data.** Full values are in `reranker_input_token_audit.json`.


### Deduplicated per-query latency on 544 groups

| System | Retrieval mean, s | Rerank mean, s | Total mean, s | Total p50, s | Total p95, s | Total max, s |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.001307 | 1.869522 | 1.870899 | 1.884903 | 1.961213 | 2.175040 |
| BM25+RM3 | 0.021746 | 1.848915 | 1.870726 | 1.898276 | 1.975351 | 2.030941 |
| Query2doc | 2.287625 | 4.645350 | 6.933051 | 6.927819 | 8.362511 | 19.931664 |
| Query2doc-Dense-Jina | 2.330992 | 1.811410 | 4.142469 | 3.884734 | 6.539172 | 18.218415 |
| CSQE | 2.990101 | 1.914046 | 4.904218 | 4.607533 | 7.625619 | 14.421394 |
| CSQE-Dense-Jina | 3.052725 | 1.797974 | 4.850763 | 4.549726 | 7.629513 | 14.719951 |
| ADORE-retry2 | 95.201320 | 2.656493 | 97.857877 | 97.725973 | 138.085890 | 163.082140 |
| MuGI | 1.578227 | 1.919606 | 3.497909 | 3.458992 | 4.103414 | 6.256945 |
| MuGI-Dense-Jina | 1.716713 | 1.806787 | 3.523563 | 3.502225 | 4.159324 | 6.444522 |
| MuGI-Hybrid-RRF | 1.716765 | 1.866115 | 3.582962 | 3.547346 | 4.206986 | 6.455818 |
| Dense-Jina | 0.043186 | 1.772477 | 1.815726 | 1.872540 | 1.946776 | 2.329067 |
| HyDE | 3.392415 | 1.843285 | 5.235769 | 5.211880 | 6.425391 | 7.930091 |
| B1W | 0.043970 | 1.807192 | 1.851230 | 1.882896 | 1.954906 | 2.015965 |

Values are computed directly from the original 548-group run traces after selecting one representative for each of the final 544 groups. For stochastic systems, cells are means of the three per-seed statistics; seeds are not pooled into 1,632 independent query rows. The p95 statistic uses the same nearest-rank definition as the original runner. These are per-query latency distributions, **not wall-clock time for an independently executed 544-group run**. Queueing and reranker-lock waiting remain included, and original run wall-clock stays attached to the 548-group execution scope. Full per-seed values for retrieval, retrieval-own, retrieval-source, rerank and total are in `deduplicated544_metrics_latency.json`.


### Operational calls on 544 groups

| System | LLM calls/query | BM25 calls/query | Dense calls/query | Internal reranker calls/query |
|---|---:|---:|---:|---:|
| BM25 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| BM25+RM3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Query2doc | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| Query2doc-Dense-Jina | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| CSQE | 2.0000 | 0.0000 | 0.0000 | 0.0000 |
| CSQE-Dense-Jina | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ADORE-retry2 | 40.2800 | 5.4436 | 0.0000 | 0.0000 |
| MuGI | 5.0000 | 0.0000 | 0.0000 | 0.0000 |
| MuGI-Dense-Jina | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| MuGI-Hybrid-RRF | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Dense-Jina | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| HyDE | 8.0000 | 0.0000 | 0.0000 | 0.0000 |
| B1W | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

LLM counts are recomputed from each original run's `llm_calls.jsonl`, grouped by `system` and `call_identity.query`, then joined to the selected representative groups. Full source totals are checked against scheduler counters before deduplication; no count is extrapolated from 548 groups. ADORE-retry2 totals on 544 groups are 21948/21866/21923 for seeds 0/1/2, with a mean of 40.2800 calls/query and mean total 21912.33 calls per seed. Mean retry totals per seed are retry 0: 21883.0000, retry 1: 28.6667, retry 2: 0.6667.

Other columns are saved retriever-trace counters; ADORE `bm25_calls` is mapped to `bm25_search_calls`. Missing counters remain zero under the original efficiency schema and are not reconstructed. Per-seed and aggregate retry counts, technical failure rates, and candidate/accepted/final output-size distributions are retained in `deduplicated544_metrics_latency.json`. Primary accepted runs have zero technical failures; strict-ADORE failures remain confined to sensitivity analysis.


### nDCG@10 formula and relevance levels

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

| Confirmatory comparison A−B | Δ Recall@60, p.p. | 95% percentile CI, p.p. | Raw permutation p | Holm p |
|---|---:|---:|---:|---:|
| Query2doc-Dense − Query2doc | 3.0035 | [0.7179, 5.2668] | 0.0114 | 0.0342 |
| MuGI-Dense − MuGI | 3.1342 | [0.6525, 5.5852] | 0.0119 | 0.0342 |
| CSQE-Dense − CSQE | 6.0323 | [3.7201, 8.3191] | 0.0001 | 0.0007 |
| MuGI-Hybrid − MuGI-Dense | 3.2731 | [1.7361, 4.8612] | 0.0001 | 0.0007 |
| MuGI-Hybrid − B1W | 4.1306 | [2.4884, 5.8226] | 0.0001 | 0.0007 |
| MuGI-Dense − B1W | 0.8576 | [-1.0545, 2.7755] | 0.3864 | 0.3864 |
| ADORE-retry2 − B1W | -3.4902 | [-5.8942, -1.1893] | 0.0040 | 0.0160 |

Independent code recomputation matched saved effects, bootstrap intervals, raw permutation p-values and Holm adjustments. Maximum absolute errors: effects 0; CI 0; raw p 0; Holm p 0. A synthetic reference test distinguishes correct seed averaging from treating seed-query rows as independent; see `statistical_audit.json` and `analysis_code/test_paired_statistics.py.txt`.

The original exploratory `smoke_full_comparison.json` retains its 548-group execution scope. The separate `deduplicated544_metrics_latency.json` report provides the final 544-group values directly from the original runs; the two scopes are not mixed or treated as separate retrieval experiments.

The 36-pair supplementary file contains 58,752 raw same-seed/group differences among the nine stochastic systems, with no supplementary CI or p-value family. It is not used for confirmatory claims. RRF sensitivity, RRF pool controls, smoke/full contrasts, pre/post-reranker analysis, strict one-seed ADORE sensitivity and supplementary pairwise differences are exploratory. No new external held-out test was created from evaluated groups.


## Reproducibility and limitations

`REPRODUCIBILITY.md` records the analysis git commit (`1cbd1069a485a6d2a3087c970fe0910cdcb88914`), model and prompt fingerprints, GGUF size/SHA-256, llama.cpp build/runtime, retrieval parameters, Jina settings, seed schedules and commands. `source_artifact_manifest.json` binds every accepted original full run and the single deduplicated report by hashes. `raw_artifact_manifest.json` identifies large local raw artifacts without publishing raw responses. `SHA256SUMS` covers every other package file.

The original full runs used 548 punctuation-sensitive groups. The single `deduplicated544_metrics_latency.json` report is computed directly from their saved representative predictions/traces, `llm_calls.jsonl` provenance and per-chunk maximum union qrels; no scoring run directories or new executions are created. Fixed seeds reproduce schedules but do not guarantee bitwise-identical llama.cpp generations. ADORE-retry2 seed0 is a disclosed post-hoc composite technical repair and must be read with its strict sensitivity result.

There is **no independent external held-out test**. The benchmark is Russian and domain-specific; model/prompt development and smoke runs used the same domain. Query-group independence is approximate because semantically related groups may remain. The current audit is limited to exact normalized-text duplication; no semantic duplicate claim is made. Unjudged chunks are scored as non-positive, so incomplete pooling can bias recall downward. Точное число и квалификация экспертов, дата сбора вопросов, детальные правила аннотации и разрешения споров, полный исторический pooling и официальные URL по каждому документу остаются открытыми для полного методологического описания.
