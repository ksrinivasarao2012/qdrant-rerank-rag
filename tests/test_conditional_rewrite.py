"""Rewrite only when it can help: chat history or an exclusion in the query."""
import pytest

from backend.core import pipeline
from tests.test_pipeline_rerank_query import FakeVectorDB, FakeReranker

HISTORY = [{"role": "user", "content": "My model overfits."},
           {"role": "assistant", "content": "That is overfitting."}]


@pytest.fixture(autouse=True)
def conditional(monkeypatch):
    monkeypatch.delenv("REWRITE_MODE", raising=False)


@pytest.mark.parametrize("query", [
    "ML for Bernoulli trials",
    "Is it wrong to choose features based on p-value?",
    "Two-part model ordinal data",
    "what is the difference between AIC and BIC",
    "does stochastic gradient descent avoid local minima",
])
def test_standalone_queries_are_not_rewritten(query):
    assert pipeline.needs_query_rewrite(query, []) is False


@pytest.mark.parametrize("query", [
    "How to test normality without using the Shapiro-Wilk test?",
    "dimensionality reduction other than PCA",
    "alternatives to t-SNE for visualisation",
    "clustering excluding k-means",
    "regularization instead of dropout",
    "Clustering methods that do not require specifying the number of clusters k?",
    "Outlier detection method that doesn't use Isolation Forests?",
])
def test_negation_queries_are_rewritten(query):
    assert pipeline.needs_query_rewrite(query, []) is True


def test_follow_ups_are_rewritten():
    assert pipeline.needs_query_rewrite("how do I prevent it?", HISTORY) is True


def test_always_mode_rewrites_everything(monkeypatch):
    monkeypatch.setenv("REWRITE_MODE", "always")
    assert pipeline.needs_query_rewrite("ML for Bernoulli trials", []) is True


def test_unknown_mode_falls_back_to_conditional(monkeypatch):
    monkeypatch.setenv("REWRITE_MODE", "sometimes")
    assert pipeline.rewrite_mode() == "conditional"


def test_pipeline_skips_llm_for_standalone_query(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "decompose_query", lambda q, llm_service=None: [q])
    vdb = FakeVectorDB()
    r = pipeline.retrieve_context(
        "ML for Bernoulli trials", [], None, vector_db=vdb, reranker=FakeReranker(),
        llm_service=None, rewrite_fn=lambda *a: calls.append(1) or "changed")
    assert calls == []                              # no LLM call
    assert r.rewrite_used is False
    assert vdb.hybrid_query == "ML for Bernoulli trials"
    assert r.rerank_query == "ML for Bernoulli trials"
