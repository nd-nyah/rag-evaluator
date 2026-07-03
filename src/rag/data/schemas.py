from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Document:
    """
    Raw document after loading.
    """
    id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """
    Chunked document used for embedding + retrieval.
    """
    id: str
    doc_id: str
    text: str
    start: int
    end: int
    metadata: Dict[str, Any] = field(default_factory=dict)