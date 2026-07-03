from __future__ import annotations


def groundedness(answer: str, context: str) -> float:
    """
    Opposite of hallucination.
    """

    answer_tokens = set(answer.lower().split())
    context_tokens = set(context.lower().split())

    if not answer_tokens:
        return 0.0

    grounded = answer_tokens & context_tokens

    return len(grounded) / len(answer_tokens)