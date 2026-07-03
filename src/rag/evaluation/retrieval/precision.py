from __future__ import annotations

from typing import List, Set


def precision_at_k(retrieved: List[str], relevant: Set[str], k: int = 5) -> float:
    """
    Precision@K = relevant in top K / K
    """

    if k == 0:
        return 0.0

    retrieved_k = retrieved[:k]

    hits = sum(1 for doc_id in retrieved_k if doc_id in relevant)

    return hits / k