from __future__ import annotations

import os
import yaml
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class Config:
    """
    Global configuration object for the RAG system.
    """

    # General
    project_name: str = "rag-evaluation"
    seed: int = 42
    device: str = "cpu"

    # Data
    data_path: str = "datasets"
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Embeddings
    embedding_model: str = "openai"
    embedding_batch_size: int = 32

    # Retrieval
    retriever_type: str = "vector"
    top_k: int = 5

    # LLM
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.2

    # Paths
    artifacts_path: str = "artifacts"

    # Extra overrides
    extra: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Config":
        return Config(**data)

    @staticmethod
    def from_yaml(path: str) -> "Config":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}

        return Config(**data)

    @staticmethod
    def from_env() -> "Config":
        """
        Override config using environment variables.
        """
        return Config(
            project_name=os.getenv("PROJECT_NAME", "rag-evaluation"),
            seed=int(os.getenv("SEED", 42)),
            device=os.getenv("DEVICE", "cpu"),
            data_path=os.getenv("DATA_PATH", "datasets"),
            chunk_size=int(os.getenv("CHUNK_SIZE", 500)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 50)),
            embedding_model=os.getenv("EMBEDDING_MODEL", "openai"),
            retriever_type=os.getenv("RETRIEVER_TYPE", "vector"),
            top_k=int(os.getenv("TOP_K", 5)),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        )

    def merge(self, override: Dict[str, Any]) -> "Config":
        base = self.__dict__.copy()
        base.update(override)
        return Config(**base)

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__