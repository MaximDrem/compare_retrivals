# Author input required

The saved artifacts are sufficient for the frozen 544-group scoring and the reported offline diagnostics, but not for the following publication metadata or historical reconstruction. These items must not be inferred from folder names, pack counts, model prompts or result metrics.

## Questions and annotation

1. **Question origin and collection period:** provide the provenance of the original questions, collection dates/period, inclusion criteria and any respondent/user population. The preserved `source_row` and workbook linkage do not establish these facts.
2. **Annotator count and qualification:** provide the number of annotators/reviewers, roles, training and domain qualifications. The four annotation-pack preparation partitions are not evidence of four human annotators.
3. **Annotation instructions:** supply the actual instructions and decision rules for relevance 1/2, sufficient/partial/insufficient coverage, multi-chunk evidence, adversarial review and no-GT review. Do not substitute the retrieval system's ADORE judge prompt for a dataset-annotation rubric.
4. **Independence and repetition:** state whether annotations were independent, duplicated/blinded, and which stages used single or repeated review.
5. **Inter-annotator agreement:** provide the applicable statistic, unit, sample and value, or state that it was not measured.
6. **Disagreement resolution:** provide adjudication and conflict-resolution procedures.
7. **Full retrieval pooling:** identify every retriever, run, depth, query variant, deduplication rule and reviewer workload used to construct each annotation pool, including coverage removal, recovery, final review, adversarial queries and no-GT candidates. Aggregate arithmetic in the frozen manifest cannot reconstruct missing candidate/rejected-pair archives or historical pools.

## Documents and duplicates

8. **Official document provenance:** for every row of `document_inventory.csv`, confirm the official source URL, official publication date and authoritative revision. Filename dates and generic links embedded in parsed text are not sufficient confirmation.
9. **Manual duplicate review:** review the exact normalized-text clusters in `chunk_qrels_audit.json`, decide whether overlap/header augmentation or true duplicate content explains them, and check their qrel coverage. If semantic near-duplicates are claimed, define a manual review protocol and inspect candidate pairs; embedding similarity by itself is not proof of semantic duplication.

## Reproducibility metadata

10. **Qwen upstream checkpoint:** confirm the upstream repository/distribution and immutable source revision for the local GGUF. The package already records the exact filename, byte size and SHA-256.
11. **Dense-Jina context limit:** confirm the effective maximum sequence/context setting used for document/index and query encoding if it was explicitly configured. The saved retrieval configuration pins the reranker to 32,768 tokens but does not explicitly pin a separate dense-encoder context value.
12. **Unavailable historical annotation artifacts:** if complete replay of annotation construction is required, supply the original candidate pools, rejected pairs, per-review decisions and reviewer records. Their absence does not block offline scoring from the frozen final qrels, but blocks claims about annotation-pool recall or false-negative rates.
