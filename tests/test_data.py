import os
import json
import pytest

from rag.data.schemas import Document
from rag.data.loader import JSONLoader, CSVLoader, TextLoader
from rag.data.preprocessing import Preprocessor
from rag.data.chunking import FixedSizeChunker


# -------------------------
# FIXTURES
# -------------------------

@pytest.fixture
def sample_json(tmp_path):
    file = tmp_path / "data.json"
    file.write_text(json.dumps([
        {"id": "1", "text": "Hello world"},
        {"id": "2", "text": "RAG system test"}
    ]))
    return str(file)


@pytest.fixture
def sample_txt(tmp_path):
    file = tmp_path / "data.txt"
    file.write_text("This is a simple text document for testing.")
    return str(file)


# -------------------------
# LOADER TESTS
# -------------------------

def test_json_loader(sample_json):
    loader = JSONLoader()
    docs = loader.load(sample_json)

    assert len(docs) == 2
    assert isinstance(docs[0], Document)


def test_text_loader(sample_txt):
    loader = TextLoader()
    docs = loader.load(sample_txt)

    assert len(docs) == 1
    assert "simple text" in docs[0].text


# -------------------------
# PREPROCESSOR TESTS
# -------------------------

def test_preprocessor():
    docs = [Document(id="1", text="  HELLO   WORLD  ")]
    pre = Preprocessor(lowercase=True)

    processed = pre.process(docs)

    assert processed[0].text == "hello world"


# -------------------------
# CHUNKING TESTS
# -------------------------

def test_chunking():
    docs = [Document(id="1", text="abcdefghij" * 50)]

    chunker = FixedSizeChunker(chunk_size=50, overlap=10)
    chunks = chunker.chunk(docs)

    assert len(chunks) > 1
    assert chunks[0].doc_id == "1"
    assert len(chunks[0].text) <= 50