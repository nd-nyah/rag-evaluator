"""
Compliance filter for RAG inputs/outputs.
"""

from __future__ import annotations

from typing import Dict, Tuple

from rag.safety.pii import redact_pii
from rag.safety.prompt_injection import detect_injection
from rag.safety.claim_guardrail import check_claim_safety


def safety_check(text: str, metadata: dict | None = None) -> Dict:
    """
    Runs all safety checks including PII, injection, and claim guardrails.
    """

    clean_text, has_pii = redact_pii(text)
    injection, score = detect_injection(clean_text)

    claim_result = check_claim_safety(clean_text, metadata)

    return {
        "original": text,
        "clean": clean_text,
        "contains_pii": has_pii,
        "prompt_injection": injection,
        "injection_score": score,
        "claim_safe": claim_result["safe"],
        "claim_risk_score": claim_result["risk_score"],
        "claim_flags": claim_result["flags"],
        "safe": (not injection) and claim_result["safe"],
    }