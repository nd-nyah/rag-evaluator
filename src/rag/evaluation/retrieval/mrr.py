from __future__ import annotations

from typing import List, Set


def mrr(retrieved: List[str], relevant: Set[str]) -> float:
    """
    Mean Reciprocal Rank (single query version)
    """

    for idx, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1 / idx

    return 0.0