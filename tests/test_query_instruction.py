"""BGE query prefix: on by default, applied to the dense query only, can be turned off."""
from types import SimpleNamespace

import pytest

from backend.core import vector_store
from backend.core.vector_store import VectorDBManager


class RecordingEmb:
    def __init__(self):
        self.seen = []

    def embed_query(self, q):
        self.seen.append(q)
        return [0.0] * 768


class Client:
    def query_points(self, **kw):
        return SimpleNamespace(points=[])


@pytest.fixture
def setup(monkeypatch):
    emb = RecordingEmb()
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: emb)
    m = VectorDBManager.__new__(VectorDBManager)
    m.collection_name, m._collection_ready, m.client = "t", True, Client()
    return m, emb


def test_on_by_default(setup, monkeypatch):
    monkeypatch.delenv("QUERY_INSTRUCTION", raising=False)
    m, emb = setup
    m.search_hybrid("unbiased estimator Bernoulli variance")
    assert emb.seen == [VectorDBManager.BGE_QUERY_INSTRUCTION + "unbiased estimator Bernoulli variance"]


def test_off_disables_it(setup, monkeypatch):
    monkeypatch.setenv("QUERY_INSTRUCTION", "off")
    m, emb = setup
    m.search_hybrid("q")
    assert emb.seen == ["q"]


def test_bge_mode_prefixes_hybrid_and_dense(setup, monkeypatch):
    monkeypatch.setenv("QUERY_INSTRUCTION", "bge")
    m, emb = setup
    m.search_hybrid("q1")
    m.search("q2")
    p = VectorDBManager.BGE_QUERY_INSTRUCTION
    assert emb.seen == [p + "q1", p + "q2"]


def test_sparse_side_never_gets_the_prefix(setup, monkeypatch):
    monkeypatch.setenv("QUERY_INSTRUCTION", "bge")
    seen = []
    monkeypatch.setattr(vector_store.sparse_generator, "to_qdrant_sparse",
                        lambda q: seen.append(q) or SimpleNamespace(indices=[], values=[]))
    m, _ = setup
    m.search_hybrid("q1")
    assert seen == ["q1"]      # keyword search must not match the instruction words


def test_unknown_value_means_default_on(monkeypatch):
    monkeypatch.setenv("QUERY_INSTRUCTION", "yes")
    assert VectorDBManager.query_instruction_mode() == "bge"
