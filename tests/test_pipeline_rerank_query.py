"""
Tests for which query the reranker scores against.

The reranker must judge candidates against a STANDALONE question. For a
follow-up like "how do I prevent it?" that is the rewritten query, not the
raw text (no topic) and not the history-padded search string (biased toward
the old turn).

No network, no models: the rewriter, vector DB and reranker are fakes.
"""
import pytest

from backend.core import pipeline

HISTORY = [
    {"role": "user", "content": "My neural network gets 99% on train but 60% on test."},
    {"role": "assistant", "content": "That gap is a classic sign of overfitting."},
]
FOLLOW_UP = "how do I prevent it?"
REWRITTEN = "how to prevent overfitting in neural networks"


class FakeVectorDB:
    def __init__(self):
        self.hybrid_query = None
        self.multi_queries = None

    def _candidates(self):
        return [{"id": f"c{i}", "text": f"chunk {i}", "metadata": {"answer_id": f"a{i}"}}
                for i in range(10)]

    def search_hybrid(self, query, n_results, source_file=None):
        self.hybrid_query = query
        return self._candidates()

    def search_multi_query(self, queries, n_results, source_file=None):
        self.multi_queries = queries
        return self._candidates()


class FakeReranker:
    def __init__(self, score=0.9):
        self.query = None
        self.score = score

    def rerank(self, query, chunks, top_k=3):
        self.query = query
        out = []
        for c in chunks[:top_k]:
            c = dict(c, rerank_score=self.score, rerank_score_norm=self.score,
                     rerank_source="jina")
            out.append(c)
        return out


@pytest.fixture
def fakes(monkeypatch):
    """Rewriter returns REWRITTEN; decomposition returns a single query."""
    monkeypatch.setattr(pipeline.guardrails, "safe_rewrite_query",
                        lambda llm, q, h=None: REWRITTEN)
    monkeypatch.setattr(pipeline, "decompose_query",
                        lambda q, llm_service=None: [q])
    return FakeVectorDB(), FakeReranker()


def run(vdb, rr, message=FOLLOW_UP, history=HISTORY):
    return pipeline.retrieve_context(
        message, history, None, vector_db=vdb, reranker=rr, llm_service=None)


# ------------------------------------------------------------------ the bug

def test_follow_up_is_reranked_with_rewritten_query(fakes):
    vdb, rr = fakes
    run(vdb, rr)
    assert rr.query == REWRITTEN


def test_multi_query_path_also_reranks_with_rewritten_query(fakes, monkeypatch):
    vdb, rr = fakes
    monkeypatch.setattr(pipeline, "decompose_query",
                        lambda q, llm_service=None: [q, "overfitting", "regularization"])
    run(vdb, rr)
    assert vdb.multi_queries is not None
    assert rr.query == REWRITTEN


# ------------------------------------------------------------------ guards

def test_rerank_never_uses_history_padded_search_query(fakes, monkeypatch):
    """Rewriter failed -> search query gets history padding, but the
    reranker must still see only the user's own words."""
    vdb, rr = fakes
    monkeypatch.setattr(pipeline.guardrails, "safe_rewrite_query",
                        lambda llm, q, h=None: q)
    result = run(vdb, rr)

    assert "overfitting" in result.search_query      # padding happened
    assert rr.query == FOLLOW_UP                     # reranker didn't get it


def test_search_uses_rewritten_query(fakes):
    vdb, rr = fakes
    run(vdb, rr)
    assert vdb.hybrid_query == REWRITTEN


def test_low_scores_are_dropped_by_relevance_floor(fakes):
    vdb, _ = fakes
    result = run(vdb, FakeReranker(score=0.0))
    assert result.chunks == []


# ------------------------------------------------------------------ rewrite cleaning

def test_clean_rewrite_strips_nul_and_control_chars():
    from backend.core.guardrails import clean_rewrite
    assert clean_rewrite("random forest trees overfitting\x00") == "random forest trees overfitting"
    assert clean_rewrite("a\tb\n\nc\u200b d") == "a b c d"
    assert clean_rewrite("") == ""


def test_safe_rewrite_returns_cleaned_text():
    from backend.core import guardrails

    class LLM:
        def rewrite_query(self, q, h=None):
            return "Random Forest number of trees overfitting\x00"

    out = guardrails.safe_rewrite_query(LLM(), "does adding trees cause overfitting?")
    assert out == "Random Forest number of trees overfitting"
