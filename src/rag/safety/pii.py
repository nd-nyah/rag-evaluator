"""
Very lightweight PII redactor (test-safe, regex-based).
"""

from __future__ import annotations

import re
from typing import Tuple


EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3})?[\s-]?\d{7,14}\b")


def redact_pii(text: str) -> Tuple[str, bool]:
    """
    Returns:
        (clean_text, contains_pii)
    """

    original = text

    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)

    contains_pii = text != original

    return text, contains_pii