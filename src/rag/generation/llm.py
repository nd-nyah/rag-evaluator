"""
LLM layer (still fake for now).
"""

from __future__ import annotations

from rag.generation.prompts import build_prompt


class FakeLLM:

    def generate(self, prompt: str):

        prompt_lower = prompt.lower()

        if "fraud" in prompt_lower:
            return "Insurance fraud is the act of submitting false claims."

        if "claim" in prompt_lower:
            return "Insurance claims are evaluated based on policy rules."

        if "gdpr" in prompt_lower:
            return "GDPR requires protection of personal data."

        if "policy" in prompt_lower:
            return "Policies define rules for claim validation."

        return "I don't have enough information."


class LLMGenerator:

    def __init__(self, llm):
        self.llm = llm

    def generate(self, question: str, context: str):

        prompt = build_prompt(question, context)

        return self.llm.generate(prompt)