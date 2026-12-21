"""
Tests for answer-level deduplication in VectorDBManager.

No network, no Qdrant, no models: the Qdrant response is faked with simple
objects that have the same shape (`.points`, each with `.id` and `.payload`).
"""
from types import SimpleNamespace

import pytest

from backend.core import vector_store
from backend.core.vector_store import VectorDBManager


# ---------------------------------------------------------------- helpers

def make_point(point_id, answer_id, text="some text"):
    payload = {"text": text}
    if answer_id is not None:
        payload["answer_id"] = answer_id
    return SimpleNamespace(id=point_id, payload=payload)


def make_results(answer_ids):
    """Fake Qdrant QueryResponse: one point per entry, in rank order."""
    return SimpleNamespace(points=[
        make_point(f"p{i}", aid, text=f"chunk {i} of {aid}")
        for i, aid in enumerate(answer_ids)
    ])


@pytest.fixture
def manager():
    # Skip __init__ so no Qdrant client is created.
    m = VectorDBManager.__new__(VectorDBManager)
    m.collection_name = "test"
    m._collection_ready = True
    return m


# ---------------------------------------------------------------- _format_results

def test_keeps_only_first_chunk_of_each_answer(manager):
    results = make_results(["A", "A", "B", "A", "C", "B"])

    out = manager._format_results(results)

    assert [r["metadata"]["answer_id"] for r in out] == ["A", "B", "C"]
    # The highest-ranked chunk of each answer is the one kept.
    assert [r["id"] for r in out] == ["p0", "p2", "p4"]


def test_dedup_can_be_turned_off(manager):
    results = make_results(["A", "A", "B"])

    out = manager._format_results(results, deduplicate_by_answer=False)

    assert len(out) == 3


def test_points_without_answer_id_are_never_dropped(manager):
    results = make_results([None, None, "A", "A"])

    out = manager._format_results(results)

    assert [r["id"] for r in out] == ["p0", "p1", "p2"]


def test_text_is_moved_out_of_metadata(manager):
    out = manager._format_results(make_results(["A"]))

    assert out[0]["text"] == "chunk 0 of A"
    assert "text" not in out[0]["metadata"]


# ---------------------------------------------------------------- search_hybrid

class FakeEmbeddings:
    def embed_query(self, query):
        return [0.0] * 768


class FakeClient:
    """Returns a fixed ranked list of chunks, like Qdrant's RRF output."""
    def __init__(self, answer_ids):
        self.answer_ids = answer_ids
        self.last_limit = None

    def query_points(self, **kwargs):
        self.last_limit = kwargs["limit"]
        return make_results(self.answer_ids[: kwargs["limit"]])


def test_search_hybrid_returns_distinct_answers(manager, monkeypatch):
    # 30 chunks, but heavy repetition: every answer appears 3 times in a row.
    # Distinct answers in rank order: a0, a1, ..., a9.
    ranked = [f"a{i}" for i in range(10) for _ in range(3)]
    manager.client = FakeClient(ranked)
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: FakeEmbeddings())

    out = manager.search_hybrid("what is overfitting", n_results=10)
    answer_ids = [r["metadata"]["answer_id"] for r in out]

    assert manager.client.last_limit == 30  # fetched 3x, as designed
    assert len(answer_ids) == len(set(answer_ids)), "duplicate answers returned"
    assert answer_ids == [f"a{i}" for i in range(10)]
