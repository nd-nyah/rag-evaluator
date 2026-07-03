"""
Insurance claim guardrail for RAG system.

Lightweight rule-based safety filter for claims data.
"""

from __future__ import annotations

from typing import Dict, Tuple


SUSPICIOUS_KEYWORDS = [
    "fake",
    "fraud",
    "forged",
    "duplicate claim",
    "inflated",
    "staged accident",
]


HIGH_RISK_CLAIM_TYPES = [
    "unknown",
    "other",
    "misc",
]


def check_claim_safety(text: str, metadata: Dict | None = None) -> Dict:
    """
    Analyze claim text + metadata for safety risks.

    Returns:
        dict with:
            - safe (bool)
            - risk_score (float)
            - flags (list[str])
    """

    text_lower = text.lower()
    metadata = metadata or {}

    flags = []
    risk_score = 0.0

    # -------------------------------------------------
    # 1. Keyword-based fraud signals
    # -------------------------------------------------
    for kw in SUSPICIOUS_KEYWORDS:
        if kw in text_lower:
            flags.append(f"keyword:{kw}")
            risk_score += 0.4

    # -------------------------------------------------
    # 2. Metadata risk signals
    # -------------------------------------------------
    claim_type = str(metadata.get("claim_type", "")).lower()

    if claim_type in HIGH_RISK_CLAIM_TYPES:
        flags.append("low_confidence_claim_type")
        risk_score += 0.2

    # -------------------------------------------------
    # 3. Amount-based heuristic (if present)
    # -------------------------------------------------
    try:
        amount = float(metadata.get("claim_amount", 0))
        if amount > 100000:
            flags.append("high_claim_amount")
            risk_score += 0.2
    except Exception:
        pass

    # -------------------------------------------------
    # Final decision
    # -------------------------------------------------
    safe = risk_score < 0.6

    return {
        "safe": safe,
        "risk_score": min(risk_score, 1.0),
        "flags": flags,
        "text": text,
    }