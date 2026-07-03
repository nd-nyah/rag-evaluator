from __future__ import annotations

from typing import Any, Dict, Type


class Registry:
    """
    Generic plugin registry for all RAG components.
    """

    def __init__(self):
        self._registry: Dict[str, Type] = {}

    def register(self, name: str, cls: Type) -> None:
        if name in self._registry:
            raise ValueError(f"Component already registered: {name}")
        self._registry[name] = cls

    def get(self, name: str) -> Type:
        if name not in self._registry:
            raise KeyError(f"Component not found: {name}")
        return self._registry[name]

    def create(self, name: str, *args, **kwargs) -> Any:
        cls = self.get(name)
        return cls(*args, **kwargs)

    def list(self):
        return list(self._registry.keys())


# ----------------------------
# GLOBAL REGISTRIES
# ----------------------------

embedding_registry = Registry()
retriever_registry = Registry()
reranker_registry = Registry()
llm_registry = Registry()
loader_registry = Registry()
evaluator_registry = Registry()
safety_registry = Registry()
trainer_registry = Registry()