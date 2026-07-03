"""
Citation system for real dataset documents.
"""

from __future__ import annotations


def add_citations(answer: str, documents):

    if not documents:
        return answer

    output = answer + "\n\nSources:\n"

    seen = set()
    idx = 1

    for doc in documents:

        source = doc.get("source", "unknown")

        if source in seen:
            continue

        seen.add(source)

        output += f"[{idx}] {source}\n"
        idx += 1

    return output