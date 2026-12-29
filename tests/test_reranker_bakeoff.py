from evaluation import reranker_bakeoff as b

C = [{"answer_id": a} for a in ["a", "b", "a", "c"]]


def test_ranking_dedups_answers_and_respects_scores():
    assert b.ranked_answer_ids(C, None) == ["a", "b", "c"]
    assert b.ranked_answer_ids(C, [0.1, 0.2, 0.9, 0.5]) == ["a", "c", "b"]


def test_hit_and_rr():
    r = ["x", "y", "z", "g"]
    assert not b.hit_at(r, ["g"], 3) and b.hit_at(r, ["g"], 4)
    assert b.rr(r, ["g"]) == 0.25 and b.rr(r, ["nope"]) == 0.0


def test_calibration_refuses_at_most_2_percent_of_standard():
    std = list(range(100))                       # top scores 0..99
    t = b.calibrate_threshold(std)
    assert sum(s < t for s in std) <= 2
    assert sum(s < t for s in std) == 2          # and uses the full allowance


def test_sign_test():
    assert b.sign_test_p(0, 0) == 1.0
    assert b.sign_test_p(15, 3) < 0.05
    assert b.sign_test_p(5, 4) > 0.5


def rows(hits3, cat="duplicate"):
    return {f"k{i}": {"category": cat, "golden": "x", "has_gold": True, "hit3": h,
                      "hit1": h, "rr": float(h), "in_pool": True, "top_score": 1.0, "top3": []}
            for i, h in enumerate(hits3)}


def test_decision_rules():
    base = {**rows([False] * 20), **{f"s{i}": v for i, v in enumerate(rows([True] * 10, "standard").values())}}
    better = {**rows([True] * 15 + [False] * 5), **{f"s{i}": v for i, v in enumerate(rows([True] * 10, "standard").values())}}
    d = b.decide("m", better, base, {"p95": 900}, {"p95": 100})
    assert d["dup_gained"] == 15 and d["rules"]["1_duplicate_gain_significant"]
    assert d["passes"]
    slow = b.decide("m", better, base, {"p95": 2000}, {"p95": 100})
    assert not slow["passes"]                    # too slow on CPU


def test_evaluate_none_model_uses_search_order():
    q = [{"key": "k", "category": "duplicate", "golden": "g", "gold_answer_ids": ["b"],
          "candidates": [{"answer_id": "a", "text": ""}, {"answer_id": "b", "text": ""}]}]
    r = b.evaluate(q, None)["k"]
    assert r["top3"] == ["a", "b"] and r["hit3"] and not r["hit1"] and r["top_score"] is None
