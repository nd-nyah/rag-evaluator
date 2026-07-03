from __future__ import annotations

import math
from typing import List, Set


def ndcg_at_k(retrieved: List[str], relevant: Set[str], k: int = 5) -> float:
    """
    Normalized Discounted Cumulative Gain
    """

    def dcg(scores):
        return sum(
            rel / math.log2(idx + 2)
            for idx, rel in enumerate(scores)
        )

    retrieved_k = retrieved[:k]

    rel_scores = [
        1 if doc_id in relevant else 0
        for doc_id in retrieved_k
    ]

    ideal = sorted(rel_scores, reverse=True)

    actual_dcg = dcg(rel_scores)
    ideal_dcg = dcg(ideal)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg