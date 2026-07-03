from __future__ import annotations

from typing import Any, Dict, List

from rag.core.config import Config


class Pipeline:
    """
    Minimal but extensible RAG pipeline orchestrator.
    Each stage can be swapped via registry in later milestones.
    """

    def __init__(self, config: Config):
        self.config = config
        self.steps: List[Any] = []

    def add_step(self, step) -> "Pipeline":
        """
        Step must implement: run(data) -> data
        """
        self.steps.append(step)
        return self

    def run(self, input_data: Any) -> Any:
        data = input_data

        for step in self.steps:
            data = step.run(data)

        return data

    def run_chain(self, loaders: Any, retriever: Any, llm: Any, query: str) -> Dict[str, Any]:
        """
        Simple reference pipeline (MVP RAG flow).
        """

        # 1. retrieve
        docs = retriever.retrieve(query, top_k=self.config.top_k)

        # 2. build context
        context = "\n\n".join([d.get("text", "") for d in docs])

        # 3. generate
        answer = llm.generate(prompt=query, context=context)

        return {
            "query": query,
            "context": context,
            "docs": docs,
            "answer": answer,
        }