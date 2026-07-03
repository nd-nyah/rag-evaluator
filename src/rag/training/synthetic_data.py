from __future__ import annotations

import random
from typing import List, Dict


class SyntheticQueryGenerator:
    """
    Generates synthetic QA pairs for RAG evaluation.
    """

    def __init__(self, documents: List[Dict]):
        self.documents = documents

    def generate(self, n: int = 20) -> List[Dict]:

        samples = []

        for _ in range(n):

            doc = random.choice(self.documents)

            text = doc.get("text", "")

            if not text:
                continue

            samples.append({
                "question": self._make_question(text),
                "answer": text[:200],
                "source": doc.get("id", "unknown")
            })

        return samples

    def _make_question(self, text: str) -> str:

        return f"What does the following describe: {text[:60]}?"