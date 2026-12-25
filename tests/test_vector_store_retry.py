"""A single dropped Qdrant connection is retried once; a real outage still fails."""
from types import SimpleNamespace

import pytest

from backend.core import vector_store
from backend.core.vector_store import VectorDBManager


class FlakyClient:
    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def query_points(self, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("Server disconnected without sending a response.")
        pts = [SimpleNamespace(id=f"p{i}", payload={"text": "t", "answer_id": f"a{i}"}) for i in range(5)]
        return SimpleNamespace(points=pts)


class FakeEmb:
    def embed_query(self, q):
        return [0.0] * 768


@pytest.fixture
def manager(monkeypatch):
    m = VectorDBManager.__new__(VectorDBManager)
    m.collection_name = "test"
    m._collection_ready = True
    m.QUERY_RETRY_DELAY_S = 0
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: FakeEmb())
    return m


def test_one_dropped_connection_is_retried(manager):
    manager.client = FlakyClient(failures=1)
    out = manager.search_hybrid("q", n_results=3)
    assert manager.client.calls == 2
    assert len(out) == 3


def test_outage_still_fails_after_one_retry(manager):
    manager.client = FlakyClient(failures=5)
    out = manager.search_hybrid("q", n_results=3)
    assert manager.client.calls == 2      # no endless retrying
    assert out == []                      # caller sees the failure as before
