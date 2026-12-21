"""Eval LLM cache: real results are reused, likely failures are never frozen."""
from evaluation import llm_cache
from evaluation.llm_cache import LLMCache, CachedRewriteLLM, cached_decompose


class FakeLLM:
    rewrite_variant = None
    model_name = "fake-model"

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def rewrite_query(self, query, chat_history=None):
        self.calls += 1
        return self.answer


def test_successful_rewrite_is_cached_and_survives_reload(tmp_path):
    path = tmp_path / "c.json"
    llm = FakeLLM("how to prevent overfitting")
    cached = CachedRewriteLLM(llm, LLMCache(path))
    assert cached.rewrite_query("prevent it?") == "how to prevent overfitting"
    cached._cache.save()

    llm2 = FakeLLM("SHOULD NOT BE CALLED")
    cached2 = CachedRewriteLLM(llm2, LLMCache(path))
    assert cached2.rewrite_query("prevent it?") == "how to prevent overfitting"
    assert llm2.calls == 0


def test_unchanged_rewrite_is_not_cached(tmp_path):
    """rewrite_query returns the raw query when all providers fail -- must not freeze."""
    llm = FakeLLM("prevent it?")
    cached = CachedRewriteLLM(llm, LLMCache(tmp_path / "c.json"))
    cached.rewrite_query("prevent it?")
    cached.rewrite_query("prevent it?")
    assert llm.calls == 2


def test_history_is_part_of_the_key(tmp_path):
    llm = FakeLLM("x rewritten")
    cached = CachedRewriteLLM(llm, LLMCache(tmp_path / "c.json"))
    cached.rewrite_query("prevent it?", [{"role": "user", "content": "overfitting"}])
    cached.rewrite_query("prevent it?", [{"role": "user", "content": "multicollinearity"}])
    assert llm.calls == 2


def test_other_attributes_pass_through(tmp_path):
    cached = CachedRewriteLLM(FakeLLM("x"), LLMCache(tmp_path / "c.json"))
    assert cached.model_name == "fake-model"


def test_refresh_ignores_existing_cache(tmp_path):
    path = tmp_path / "c.json"
    c = LLMCache(path); c.put("k", "v"); c.save()
    assert LLMCache(path).get("k") == (True, "v")
    assert LLMCache(path, refresh=True).get("k") == (False, None)


def test_decompose_fallback_is_not_cached(tmp_path, monkeypatch):
    q = "AIC vs BIC"
    monkeypatch.setattr(llm_cache, "decompose_query", lambda q, llm_service=None: ["H"])
    monkeypatch.setattr(llm_cache, "decompose_query_heuristic", lambda q: ["H"])
    monkeypatch.setattr(llm_cache, "is_comparison_query", lambda q: True)
    cache = LLMCache(tmp_path / "c.json")
    cached_decompose(cache)(q)
    assert cache.data == {}


def test_decompose_llm_result_is_cached(tmp_path, monkeypatch):
    q = "AIC vs BIC"
    monkeypatch.setattr(llm_cache, "decompose_query", lambda q, llm_service=None: [q, "AIC", "BIC"])
    monkeypatch.setattr(llm_cache, "decompose_query_heuristic", lambda q: ["H"])
    monkeypatch.setattr(llm_cache, "is_comparison_query", lambda q: True)
    cache = LLMCache(tmp_path / "c.json")
    assert cached_decompose(cache)(q) == [q, "AIC", "BIC"]
    assert len(cache.data) == 1
