"""Local cross-encoder by default; Jina only when explicitly chosen."""
from backend.core import config
from backend.core.reranker import ReRanker


class FakeEncoder:
    def predict(self, pairs):
        return [float(len(t)) for _, t in pairs]


def make(monkeypatch, backend=None):
    if backend is None:
        monkeypatch.delenv("RERANKER_BACKEND", raising=False)
    else:
        monkeypatch.setenv("RERANKER_BACKEND", backend)
    monkeypatch.setattr(config.SETTINGS, "JINA_API_KEY", "some-key")
    r = ReRanker()
    r._encoder = FakeEncoder()
    r.jina_calls = 0
    def fake_post(*a, **k):
        r.jina_calls += 1
        raise RuntimeError("network")
    r._http_session.post = fake_post
    return r


CHUNKS = [{"text": "a" * n} for n in (5, 30, 10)]


def test_default_is_local_even_with_jina_key(monkeypatch):
    r = make(monkeypatch)
    out = r.rerank("q", [dict(c) for c in CHUNKS], top_k=3)
    assert r.jina_calls == 0
    assert {c["rerank_source"] for c in out} == {"local"}
    assert [len(c["text"]) for c in out] == [30, 10, 5]


def test_jina_only_when_selected_and_falls_back(monkeypatch):
    r = make(monkeypatch, "jina")
    out = r.rerank("q", [dict(c) for c in CHUNKS], top_k=3)
    assert r.jina_calls == 1                       # tried Jina
    assert {c["rerank_source"] for c in out} == {"local"}   # fell back


def test_unknown_value_means_local(monkeypatch):
    monkeypatch.setenv("RERANKER_BACKEND", "cohere")
    assert ReRanker.backend() == "local"
