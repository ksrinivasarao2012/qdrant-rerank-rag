import json

from evaluation import reranker_bakeoff as rb
from evaluation import run_reranker_study as rs


def make_run(tmp_path, name, models):
    d = tmp_path / name
    d.mkdir()
    for m in models:
        (d / f"{m.replace('/', '__')}.json").write_text("{}")
    return d


def test_resumes_newest_unfinished_run(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "RESULTS", tmp_path)
    make_run(tmp_path, "rerank_bakeoff_20261201_000000_chars600", rb.MODELS)          # old, complete
    newest = make_run(tmp_path, "rerank_bakeoff_20261226_001753_chars600", ["none"])  # new, partial
    assert rs.latest_unfinished_run() == newest


def test_complete_newest_run_is_not_resumed(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "RESULTS", tmp_path)
    done = make_run(tmp_path, "rerank_bakeoff_20261226_001753_chars600", rb.MODELS)
    assert rs.latest_unfinished_run() is None
    assert rs.latest_run() == done


def test_filled_human_csv_is_detected(tmp_path, monkeypatch):
    p = tmp_path / "h.csv"
    monkeypatch.setattr(rs.ju, "HUMAN_CSV", p)
    p.write_text("row,your_label (2/1/0)\n1,\n", encoding="utf-8")
    assert not rs.human_csv_has_labels()
    p.write_text("row,your_label (2/1/0)\n1,2\n", encoding="utf-8")
    assert rs.human_csv_has_labels()


def test_bakeoff_resume_loads_finished_models(tmp_path, monkeypatch):
    cache = tmp_path / "cache"; cache.mkdir()
    q = [{"key": "k", "category": "duplicate", "golden": "g", "gold_answer_ids": ["a"],
          "candidates": [{"answer_id": "a", "text": "x"}]}]
    (cache / "c.json").write_text(json.dumps({"queries": q}))
    monkeypatch.setattr(rb, "CACHE", cache)
    run_dir = tmp_path / "run"; run_dir.mkdir()
    (run_dir / "none.json").write_text(json.dumps({"rows": {"k": {"category": "duplicate", "golden": "g",
        "has_gold": True, "top3": ["a"], "hit1": True, "hit3": True, "rr": 1.0, "in_pool": True, "top_score": None}},
        "latency_ms": None}))
    called = []
    monkeypatch.setattr(rb, "score_model", lambda *a, **k: called.append(a[0]))
    rb.run(models=["none"], files=["c.json"], resume_dir=run_dir)
    assert called == []                         # loaded, not re-scored
    assert (run_dir / "SUMMARY.md").exists()
