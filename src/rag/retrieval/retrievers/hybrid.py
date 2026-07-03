"""
Hybrid Retrieval (Dense + BM25 fusion)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from rag.retrieval.retrievers.vector import VectorRetriever
from rag.retrieval.retrievers.bm25 import BM25Retriever


class HybridRetriever:
    """
    Combines:
    - FAISS dense retrieval
    - BM25 lexical retrieval
    """

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        alpha: float = 0.7,
    ):
        """
        alpha:
            weight for dense retrieval
        """

        self.vector = vector_retriever
        self.bm25 = bm25_retriever
        self.alpha = alpha

    # --------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_fn: Optional[Any] = None,
    ):
        """
        Hybrid search.
        """

        dense_results = self.vector.search(
            query,
            top_k=top_k * 3,
            filter_fn=filter_fn,
        )

        sparse_results = self.bm25.search(
            query,
            top_k=top_k * 3,
            filter_fn=filter_fn,
        )

        # ----------------------------------------------------
        # Normalize scores
        # ----------------------------------------------------

        def normalize(results):
            if not results:
                return {}

            scores = [r.score for r in results]
            max_s, min_s = max(scores), min(scores)

            if max_s == min_s:
                return {r.id: 1.0 for r in results}

            return {
                r.id: (r.score - min_s) / (max_s - min_s)
                for r in results
            }

        dense_map = normalize(dense_results)
        sparse_map = normalize(sparse_results)

        # ----------------------------------------------------
        # Merge scores
        # ----------------------------------------------------

        merged: Dict[str, Dict[str, Any]] = {}

        def add(results, score_map, weight):
            for r in results:

                if r.id not in merged:
                    merged[r.id] = {
                        "id": r.id,
                        "text": r.text,
                        "metadata": r.metadata,
                        "score": 0.0,
                    }

                merged[r.id]["score"] += (
                    weight * score_map.get(r.id, 0.0)
                )

        add(dense_results, dense_map, self.alpha)
        add(sparse_results, sparse_map, 1 - self.alpha)

        # ----------------------------------------------------
        # Sort final results
        # ----------------------------------------------------

        final = sorted(
            merged.values(),
            key=lambda x: x["score"],
            reverse=True,
        )

        return final[:top_k]

    # --------------------------------------------------------

    def __repr__(self):
        return (
            "HybridRetriever("
            f"alpha={self.alpha})"
        )