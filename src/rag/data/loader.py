from __future__ import annotations

import os
import json
import csv
from typing import List

from rag.data.schemas import Document


# =========================================================
# Base Loader
# =========================================================

class BaseLoader:
    def load(self, path: str) -> List[Document]:
        raise NotImplementedError


# =========================================================
# File Loaders
# =========================================================

class JSONLoader(BaseLoader):
    def load(self, path: str) -> List[Document]:
        docs = []
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            data = [data]

        for i, item in enumerate(data):
            docs.append(Document(
                id=item.get("id", str(i)),
                text=item.get("text", ""),
                metadata=item
            ))
        return docs


class CSVLoader(BaseLoader):
    def load(self, path: str) -> List[Document]:
        docs = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for i, row in enumerate(reader):
                docs.append(Document(
                    id=row.get("id", str(i)),
                    text=" ".join(row.values()),
                    metadata=row
                ))
        return docs


class TextLoader(BaseLoader):
    def load(self, path: str) -> List[Document]:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        return [
            Document(
                id=os.path.basename(path),
                text=text,
                metadata={"source": path},
            )
        ]


class MarkdownLoader(TextLoader):
    pass


# =========================================================
# HIGH-LEVEL DATASET LOADER
# =========================================================

class DatasetLoader:
    """
    Scans dataset directory and loads all documents.
    """

    def __init__(self, base_dir: str = "datasets"):
        self.base_dir = base_dir

        self.loaders = {
            ".json": JSONLoader(),
            ".csv": CSVLoader(),
            ".txt": TextLoader(),
            ".md": MarkdownLoader(),
        }

    def load_all_documents(self) -> List[Document]:
        documents: List[Document] = []

        for root, _, files in os.walk(self.base_dir):

            for file in files:
                path = os.path.join(root, file)
                ext = os.path.splitext(file)[1].lower()

                loader = self.loaders.get(ext)

                if not loader:
                    continue

                try:
                    documents.extend(loader.load(path))
                except Exception:
                    continue

        return documents

# from __future__ import annotations

# import os
# import json
# import csv
# from typing import List, Dict, Any

# from rag.data.schemas import Document


# class BaseLoader:
#     def load(self, path: str) -> List[Document]:
#         raise NotImplementedError


# class JSONLoader(BaseLoader):
#     def load(self, path: str) -> List[Document]:
#         docs = []
#         with open(path, "r", encoding="utf-8") as f:
#             data = json.load(f)

#         if isinstance(data, dict):
#             data = [data]

#         for i, item in enumerate(data):
#             docs.append(Document(
#                 id=item.get("id", str(i)),
#                 text=item.get("text", ""),
#                 metadata=item
#             ))
#         return docs


# class CSVLoader(BaseLoader):
#     def load(self, path: str) -> List[Document]:
#         docs = []
#         with open(path, "r", encoding="utf-8") as f:
#             reader = csv.DictReader(f)

#             for i, row in enumerate(reader):
#                 docs.append(Document(
#                     id=row.get("id", str(i)),
#                     text=" ".join(row.values()),
#                     metadata=row
#                 ))
#         return docs


# class TextLoader(BaseLoader):
#     def load(self, path: str) -> List[Document]:
#         with open(path, "r", encoding="utf-8") as f:
#             text = f.read()

#         return [Document(id=os.path.basename(path), text=text, metadata={"source": path})]


# class DatasetLoader:
#     """
#     High-level dataset orchestrator.

#     Scans dataset directory and uses appropriate loaders.
#     """

#     def __init__(self, base_dir: str = "datasets"):

#         self.base_dir = base_dir

#         self.loaders = {
#             ".json": JSONLoader(),
#             ".csv": CSVLoader(),
#             ".txt": TextLoader(),
#             ".md": MarkdownLoader(),
#         }

#     def load_all_documents(self) -> List[Document]:

#         documents: List[Document] = []

#         for root, _, files in os.walk(self.base_dir):

#             for file in files:

#                 path = os.path.join(root, file)
#                 ext = os.path.splitext(file)[1].lower()

#                 loader = self.loaders.get(ext)

#                 if loader is None:
#                     continue

#                 try:
#                     docs = loader.load(path)
#                     documents.extend(docs)

#                 except Exception:
#                     continue

#         return documents

# class MarkdownLoader(TextLoader):
#     pass