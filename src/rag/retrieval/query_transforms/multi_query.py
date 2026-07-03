"""
Multi-query transformation.

Generates several semantically different versions
of a user query to improve retrieval recall.
"""

from __future__ import annotations

from typing import Callable, List, Optional

from .base import BaseQueryTransform


DEFAULT_PROMPT = """
Generate {n} alternative search queries.

Requirements:
- preserve meaning
- use different wording
- one query per line

Query:
{query}
""".strip()


class MultiQueryTransform(BaseQueryTransform):

    def __init__(
        self,
        llm: Optional[Callable[[str], str]] = None,
        num_queries: int = 5,
    ):
        self.llm = llm
        self.num_queries = num_queries

    def transform(
        self,
        query: str,
    ) -> List[str]:

        if self.llm is None:
            # Fallback implementation without an LLM
            return [
                query,
                f"Explain {query}",
                f"Information about {query}",
                f"{query} policy",
                f"{query} regulations",
            ][: self.num_queries]

        prompt = DEFAULT_PROMPT.format(
            query=query,
            n=self.num_queries,
        )

        response = self.llm(prompt)

        queries = [
            line.strip()
            for line in response.splitlines()
            if line.strip()
        ]

        # Deduplicate while preserving order
        unique = []
        seen = set()

        for q in [query] + queries:
            if q not in seen:
                seen.add(q)
                unique.append(q)

        return unique[: self.num_queries]