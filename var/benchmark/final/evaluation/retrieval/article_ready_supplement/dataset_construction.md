# Dataset construction and limited offline audit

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
- Observed saved token counts: min=31, max=3060; below 60=4, above 512=1163, above 640=59, above 4,096=0. These are observations, not new chunking decisions.

The document table does not infer an official URL or official publication date from a filename. Those fields remain `needs_author_input` unless separately confirmed by the authors.

## Questions, coverage and grouping

| Quantity | Value |
|---|---:|
| Original question rows | 630 |
| Rows with positive qrels | 617 |
| Rows without positive qrels | 13 |
| Sufficient / partial / insufficient coverage | 602 / 15 / 13 |
| Answerable / unresolved question status | 617 / 13 |
| Rows in unresolved review file | 28 |
| Deduplicated normalized groups over all rows | 556 |
| No-positive-qrel normalized groups | 12 |
| Answerable scoring groups | 544 |
| Original 548-group execution scope | 548 |

The operative deduplicated normalization is `re.sub(r"[^a-zа-яё0-9]+", " ", text.casefold()).strip()`. The first question row in each group supplies the representative query. Positive qrels are combined per chunk by maximum relevance across variants.

**The values 630 → 617 → 556 → 544 are not a simple sequential row filter.** All 630 rows produce 556 normalized groups; separately, 617 rows have positive qrels and 13 do not. Twelve of the 556 groups have no positive qrels, leaving 544 scoring groups. The 28-row unresolved review file contains 15 partial-but-answerable rows plus 13 insufficient/unresolved rows, so 28 is not the number excluded from scoring. The 548 groups are the original execution scope; 544 is the offline deduplicated scoring scope, not an additional retrieval experiment.

Four current punctuation-sensitive clusters are merged by deduplicated normalization. Their question IDs, variants and identical-qrels checks are in `question_group_flow.json`; all four have identical qrels across the split current groups, and `duplicate_query_conflicts=0`.

Происхождение вопросов описано выше. Дата сбора вопросов, число экспертов и их точная квалификация не указываются без дополнительного подтверждения и перечислены в `AUTHOR_INPUT_REQUIRED.md`.

## Qrels construction and review ledger

The frozen benchmark manifest supports the following arithmetic:

```text
1132 batch qrels
− 102 coverage removed
+ 31 recovery
= 1061 final-review input

961 accepted original
+ 59 new evidence
= 1020 qrels
+ 27 accepted no-GT pairs
= 1047 final qrels
```

The final-review ledger also records 100 rejected original candidates. The no-GT review contains 39 reviewed candidate pairs: 27 accepted and 12 rejected. Accepted no-GT pairs comprise 16 relevance-2 and 11 relevance-1 pairs. Final qrels contain 103 relevance-1 and 944 relevance-2 rows.

The artifact-derived ledger supports the following specific steps; the overall LLM-assisted process and manual audit confirmed by the user are described above:

1. coverage review and removal of 102 batch pairs;
2. recovery of 31 pairs;
3. final review of the resulting 1061 candidates, including new evidence;
4. adversarial-query and aspect fields retained in coverage/unresolved artifacts;
5. independent raw-search outcome counts and pairwise/multi-chunk no-GT candidate review recorded in `no_gt_revision`.

These aggregate records do not reconstruct the full retrieval pool or every historical candidate/rejection decision. `question_group_flow.json` retains all 28 unresolved review rows, missing aspects and reasons.

## Evidence and citation coverage

There are 1047 qrel pairs and 1047 matching evidence pairs. Nonempty evidence is present for 1047/1047; 1047/1047 evidence strings are verbatim substrings of the current chunk text, and 1047/1047 have a nonempty answer aspect. This validates internal evidence linkage, not an external official citation. External citation URLs and official publication dates require author input.

## Exact duplicates, query variants and unjudged chunks

The limited offline audit normalizes chunk text by Unicode casefolding and whitespace collapse, retains punctuation, and hashes the normalized text. It finds 11 exact normalized-text duplicate clusters containing 29 chunks (18 excess copies). 0 duplicate clusters have qrels on only a subset of their copies. Full IDs are in `chunk_qrels_audit.json`.

There are 62 deduplicated groups with more than one question row. The four punctuation-split groups all have identical qrels; no duplicate-query relevance conflict was found.

Of 5,359 chunks, 4884 (91.14%) do not occur in any positive qrel. The scorer treats chunks outside positive qrels as non-positive. Consequently, incomplete pooling can underestimate a system that finds relevant but unjudged fragments. This is a limitation of the evaluation, not evidence that all such chunks are irrelevant.

No embedding-similarity result is presented as proof of semantic duplication. A separate manual semantic/near-duplicate review task is specified in `AUTHOR_INPUT_REQUIRED.md`.
