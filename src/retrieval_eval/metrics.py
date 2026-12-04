from __future__ import annotations

import math
from typing import Mapping, Sequence


FINAL_CUTOFF = 60
EARLY_CUTOFF = 10


def _dcg(relevances: Sequence[int]) -> float:
    return sum(
        (2**relevance - 1) / math.log2(rank + 1)
        for rank, relevance in enumerate(relevances, 1)
        if relevance > 0
    )


def score_ranking(
    ranked_ids: Sequence[str], relevance: Mapping[str, int]
) -> dict[str, float]:
    positive = {chunk_id: value for chunk_id, value in relevance.items() if value > 0}
    if not positive:
        raise ValueError("Cannot score a group without positive qrels")
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("Ranked chunk IDs must be unique")

    final_ids = ranked_ids[:FINAL_CUTOFF]
    early_ids = ranked_ids[:EARLY_CUTOFF]
    final_hits = sum(chunk_id in positive for chunk_id in final_ids)
    early_hits = sum(chunk_id in positive for chunk_id in early_ids)
    actual = [positive.get(chunk_id, 0) for chunk_id in early_ids]
    ideal = sorted(positive.values(), reverse=True)[:EARLY_CUTOFF]
    ideal_dcg = _dcg(ideal)
    return {
        "Final_Recall@60": final_hits / len(positive),
        "Recall@10": early_hits / len(positive),
        "nDCG@10": _dcg(actual) / ideal_dcg if ideal_dcg else 0.0,
        "Hit@10": float(early_hits > 0),
    }


def macro_metrics(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot aggregate an empty metric set")
    return {
        name: math.fsum(row[name] for row in rows) / len(rows)
        for name in ("Final_Recall@60", "Recall@10", "nDCG@10", "Hit@10")
    }
