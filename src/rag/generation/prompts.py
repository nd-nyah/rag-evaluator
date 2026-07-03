"""
Prompt builder for RAG with real dataset context.
"""

from __future__ import annotations


def build_prompt(question: str, context: str) -> str:
    return f"""
You are an insurance and compliance assistant.

Use ONLY the context below.

If the answer is not in the context, say:
"I don't have enough information."

Context:
---------------------
{context}

Question:
---------------------
{question}

Answer:
""".strip()