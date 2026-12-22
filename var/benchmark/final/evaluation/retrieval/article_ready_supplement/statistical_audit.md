# Statistical audit

Status: **passed**.

The independent audit reconstructed every within-seed effect, averaged effects over seeds 0/1/2 within each of 544 query groups, reran the deterministic 10,000-resample group bootstrap and 10,000 two-sided sign-flip permutations, and independently applied Holm correction to the seven predefined comparisons separately for each metric. Raw and adjusted p-values, CIs and W/T/L matched the saved primary artifacts within 1e-12.

The independent analysis unit is the query group. Seeds are repeated stochastic conditions, not additional independent query rows. B1W deterministic values are paired by group within each seed without adding independent observations.

Confirmatory scope is restricted to the seven predefined comparisons, with `Final_Recall@60` primary. RRF sensitivity, smoke/full, pre/post-reranker analysis, strict one-seed ADORE sensitivity and supplementary 36-pair raw differences are exploratory. The supplementary aggregate has 58,752 unique rows and no supplementary p-values or CIs; it is not used to search for additional significant claims.

The synthetic reference test named in `statistical_audit.json` demonstrates that the implemented seed-averaging produces different inference from an incorrect seed-query pseudoreplication analysis on known data. Full numerical tolerances and source hashes are in `statistical_audit.json`.

The existing exploratory smoke/full JSON differs from the primary full report by less than 5e-9 for Hybrid and MuGI-Dense Recall@60. The source is unchanged, both values round identically to four decimals, and primary claims use `full_metrics.json`; a discrepancy above 1e-8 fails the audit. Exact values are recorded in `statistical_audit.json`.
