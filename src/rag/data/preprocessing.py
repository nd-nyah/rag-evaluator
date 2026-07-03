from __future__ import annotations

import re
from typing import List

from rag.data.schemas import Document


class Preprocessor:
    """
    Cleans and normalizes documents.
    """

    def __init__(self, lowercase: bool = True):
        self.lowercase = lowercase

    def clean(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text)
        text = text.strip()

        if self.lowercase:
            text = text.lower()

        return text

    def process(self, docs: List[Document]) -> List[Document]:
        processed = []

        for doc in docs:
            processed.append(
                Document(
                    id=doc.id,
                    text=self.clean(doc.text),
                    metadata=doc.metadata,
                )
            )

        return processed