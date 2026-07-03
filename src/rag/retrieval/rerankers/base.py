"""
Base reranker interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseReranker(ABC):
    """
    Base interface for rerankers.

    Each document should have at least:
        {
            "id": "...",
            "text": "...",
            "score": ...,
            "metadata": {...}
        }
    """

    def __init__(self, top_k: int = 10):
        self.top_k = top_k

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Return documents sorted by relevance."""
        raise NotImplementedError

    def __call__(self, query, documents):
        return self.rerank(query, documents)