from __future__ import annotations

from typing import List, Dict


class EvaluationSetBuilder:
    """
    Builds evaluation datasets for RAG benchmarking.
    """

    def build_retrieval_set(self, docs: List[Dict]) -> List[Dict]:
        """
        Convert documents into retrieval evaluation format.
        """

        dataset = []

        for d in docs:

            text = d.get("text")

            if not text:
                continue

            dataset.append({
                "query": text[:80],
                "relevant": [d.get("id", "unknown")],
                "retrieved": []
            })

        return dataset