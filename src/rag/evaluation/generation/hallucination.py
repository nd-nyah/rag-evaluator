from __future__ import annotations


def hallucination_rate(answer: str, context: str) -> float:
    """
    Fraction of answer not grounded in context.
    """

    answer_tokens = set(answer.lower().split())
    context_tokens = set(context.lower().split())

    if not answer_tokens:
        return 1.0

    hallucinated = answer_tokens - context_tokens

    return len(hallucinated) / len(answer_tokens)