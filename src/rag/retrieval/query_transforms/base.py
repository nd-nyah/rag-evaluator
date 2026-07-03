"""
Base query transformation interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class BaseQueryTransform(ABC):
    """
    Base interface for all query transformers.
    """

    @abstractmethod
    def transform(self, query: str) -> List[str]:
        """
        Transform a query into one or more queries.
        """
        raise NotImplementedError

    def __call__(self, query: str) -> List[str]:
        return self.transform(query)