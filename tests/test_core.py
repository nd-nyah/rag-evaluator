import os
import pytest

from rag.core.config import Config
from rag.core.registry import Registry
from rag.core.pipeline import Pipeline


# =========================================================
# MOCK IMPLEMENTATIONS FOR TESTING
# =========================================================

class DummyRetriever:
    def retrieve(self, query, top_k=5):
        return [
            {"text": "doc1 about " + query},
            {"text": "doc2 about " + query},
        ]


class DummyLLM:
    def generate(self, prompt, context=None):
        return f"ANSWER: {prompt} | CONTEXT: {context[:20] if context else ''}"


class DummyStep:
    def run(self, data):
        return data + 1


# =========================================================
# CONFIG TESTS
# =========================================================

def test_config_from_dict():
    cfg = Config.from_dict({
        "project_name": "test-project",
        "top_k": 10
    })

    assert cfg.project_name == "test-project"
    assert cfg.top_k == 10


def test_config_merge():
    cfg = Config()
    new_cfg = cfg.merge({"top_k": 20})

    assert new_cfg.top_k == 20
    assert cfg.top_k == 5  # original unchanged


def test_config_env_override(monkeypatch):
    monkeypatch.setenv("TOP_K", "7")
    monkeypatch.setenv("DEVICE", "cuda")

    cfg = Config.from_env()

    assert cfg.top_k == 7
    assert cfg.device == "cuda"


# =========================================================
# REGISTRY TESTS
# =========================================================

def test_registry_register_get_create():
    registry = Registry()

    class Dummy:
        def __init__(self, x=1):
            self.x = x

    registry.register("dummy", Dummy)

    assert "dummy" in registry.list()

    obj = registry.create("dummy", x=10)

    assert isinstance(obj, Dummy)
    assert obj.x == 10


def test_registry_duplicate_registration():
    registry = Registry()

    class A: pass
    class B: pass

    registry.register("x", A)

    with pytest.raises(ValueError):
        registry.register("x", B)


def test_registry_missing_key():
    registry = Registry()

    with pytest.raises(KeyError):
        registry.get("missing")


# =========================================================
# PIPELINE TESTS
# =========================================================

def test_pipeline_step_chain():
    cfg = Config()
    pipeline = Pipeline(cfg)

    pipeline.add_step(DummyStep()).add_step(DummyStep())

    result = pipeline.run(1)

    assert result == 3  # 1 -> 2 -> 3


def test_pipeline_run_chain():
    cfg = Config(top_k=2)
    pipeline = Pipeline(cfg)

    retriever = DummyRetriever()
    llm = DummyLLM()

    result = pipeline.run_chain(
        loaders=None,
        retriever=retriever,
        llm=llm,
        query="testing"
    )

    assert "query" in result
    assert "docs" in result
    assert "answer" in result

    assert len(result["docs"]) == 2
    assert "ANSWER:" in result["answer"]