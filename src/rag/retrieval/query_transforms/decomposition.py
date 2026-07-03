"""
Query decomposition.

Breaks complex questions into
independent retrieval questions.
"""

from __future__ import annotations

from typing import Callable, List, Optional

from .base import BaseQueryTransform


DEFAULT_PROMPT = """
Break the following question into
independent search questions.

One question per line.

Question:
{query}
""".strip()


class QueryDecomposer(BaseQueryTransform):

    def __init__(
        self,
        llm: Optional[Callable[[str], str]] = None,
    ):
        self.llm = llm

    def transform(
        self,
        query: str,
    ) -> List[str]:

        if self.llm is None:
            # Conservative fallback: return original query
            return [query]

        prompt = DEFAULT_PROMPT.format(query=query)

        response = self.llm(prompt)

        questions = [
            line.strip()
            for line in response.splitlines()
            if line.strip()
        ]

        if not questions:
            return [query]

        return questions