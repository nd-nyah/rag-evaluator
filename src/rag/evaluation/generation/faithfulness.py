from __future__ import annotations

def faithfulness_score(answer: str, context: str) -> float:
    """
    Simple heuristic:
    % of answer tokens present in context
    """

    answer_tokens = set(answer.lower().split())
    context_tokens = set(context.lower().split())

    if not answer_tokens:
        return 0.0

    overlap = answer_tokens & context_tokens

    return len(overlap) / len(answer_tokens)