from __future__ import annotations


class LLMJudge:
    """
    Placeholder for LLM-based evaluation.
    Replace with OpenAI / Claude later.
    """

    def score(self, question: str, answer: str, context: str) -> float:

        # simple heuristic baseline

        if len(answer) < 5:
            return 0.0

        if "I don't know" in answer:
            return 0.2

        return 0.8