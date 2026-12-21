"""retrieve_context(rank_depth=...) must give the eval a longer ranked list
WITHOUT changing what the app sends to the LLM."""
from backend.core import pipeline
from tests.test_pipeline_rerank_query import FakeVectorDB, FakeReranker, HISTORY, FOLLOW_UP


def _run(monkeypatch, **kw):
    monkeypatch.setattr(pipeline.guardrails, "safe_rewrite_query", lambda llm, q, h=None: "rewritten q")
    monkeypatch.setattr(pipeline, "decompose_query", lambda q, llm_service=None: [q])
    return pipeline.retrieve_context(FOLLOW_UP, HISTORY, None, vector_db=FakeVectorDB(),
                                     reranker=FakeReranker(), llm_service=None, **kw)


def test_default_ranked_equals_top_k(monkeypatch):
    r = _run(monkeypatch)
    assert len(r.ranked) == pipeline.TOP_K
    assert len(r.chunks) == pipeline.TOP_K


def test_rank_depth_extends_ranked_but_not_chunks(monkeypatch):
    r = _run(monkeypatch, rank_depth=10)
    assert len(r.ranked) == 10                    # eval can score Recall@10
    assert len(r.chunks) == pipeline.TOP_K        # app context unchanged
    assert [c["id"] for c in r.chunks] == [c["id"] for c in r.ranked[:pipeline.TOP_K]]


def test_injected_functions_are_used(monkeypatch):
    calls = []
    def my_rewrite(llm, q, h=None):
        calls.append("rewrite"); return "custom rewrite"
    def my_decompose(q, llm_service=None):
        calls.append("decompose"); return [q]
    r = pipeline.retrieve_context(FOLLOW_UP, HISTORY, None, vector_db=FakeVectorDB(),
                                  reranker=FakeReranker(), llm_service=None,
                                  rewrite_fn=my_rewrite, decompose_fn=my_decompose)
    assert calls == ["rewrite", "decompose"]
    assert r.rerank_query == "custom rewrite"
