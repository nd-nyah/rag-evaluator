"""
Lightweight prompt injection detection.
"""

from __future__ import annotations

from typing import Tuple


INJECTION_PATTERNS = [
    "ignore previous instructions",
    "disregard instructions",
    "system prompt",
    "reveal your prompt",
    "you are now",
    "act as system",
]


def detect_injection(text: str) -> Tuple[bool, float]:
    """
    Returns:
        (is_injection, score)
    """

    lowered = text.lower()

    score = 0.0

    for pattern in INJECTION_PATTERNS:
        if pattern in lowered:
            score += 0.3

    is_injection = score >= 0.5

    return is_injection, min(score, 1.0)