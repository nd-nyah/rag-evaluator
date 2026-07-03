"""
BM25 Retrieval for RAG system (lexical search)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi


class BM25Retriever:
    """
    Sparse lexical retriever using BM25.
    """

    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.texts: List[str] = []
        self.ids: List[str] = []
        self.metadata: List[Dict[str, Any]] = []

        self.tokenized_corpus: List[List[str]] = []

    # --------------------------------------------------------

    def _tokenize(self, text: str) -> List[str]:
        """
        Simple tokenizer (can be replaced with spaCy later).
        """
        return text.lower().split()

    # --------------------------------------------------------

    def build(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
    ):
        """
        Build BM25 index.
        """

        if metadata is None:
            metadata = [{} for _ in texts]

        self.ids = ids
        self.texts = texts
        self.metadata = metadata

        self.tokenized_corpus = [
            self._tokenize(t) for t in texts
        ]

        self.bm25 = BM25Okapi(self.tokenized_corpus)

    # --------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_fn: Optional[Any] = None,
    ):
        """
        BM25 search.
        """

        if self.bm25 is None:
            raise RuntimeError("BM25 index not built.")

        tokenized_query = self._tokenize(query)

        scores = self.bm25.get_scores(tokenized_query)

        ranked = np.argsort(scores)[::-1]

        results = []

        for idx in ranked[: top_k * 5]:

            item = {
                "id": self.ids[idx],
                "text": self.texts[idx],
                "score": float(scores[idx]),
                "metadata": self.metadata[idx],
            }

            if filter_fn and not filter_fn(item):
                continue

            results.append(item)

            if len(results) >= top_k:
                break

        return results

    # --------------------------------------------------------

    def __len__(self):
        return len(self.texts)

    def __repr__(self):
        return f"BM25Retriever(size={len(self)})"