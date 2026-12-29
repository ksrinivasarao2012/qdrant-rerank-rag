from evaluation import judge_useful as j

CANDS = {
    "dup_1": {"category": "duplicate", "gold_answer_ids": ["g"],
              "candidates": [{"answer_id": a, "question_title": "T", "text": "t", "display_text": "d"} for a in "gxyz"]},
    "std_1": {"category": "standard", "gold_answer_ids": ["s"], "candidates": []},
}


def test_pool_is_union_of_top3_plus_gold_and_only_judged_categories():
    rows = {"m1": {"dup_1": {"category": "duplicate", "top3": ["x", "y", "z"]},
                   "std_1": {"category": "standard", "top3": ["s", "q", "r"]}},
            "m2": {"dup_1": {"category": "duplicate", "top3": ["y", "x", "g"]}}}
    pool = j.build_pool(rows, CANDS)
    assert pool == [("dup_1", "g"), ("dup_1", "x"), ("dup_1", "y"), ("dup_1", "z")]   # each pair once


def test_useful_counts_gold_or_judged_2_only():
    rows = {"dup_1": {"category": "duplicate", "top3": ["x", "y", "z"]}}
    gold = {"dup_1": ["g"]}
    assert j.useful_at3(rows, gold, {("dup_1", "x"): 1, ("dup_1", "y"): 0, ("dup_1", "z"): 0}) == (0, 0, 1, 0)
    assert j.useful_at3(rows, gold, {("dup_1", "x"): 1, ("dup_1", "y"): 2, ("dup_1", "z"): 0}) == (1, 0, 1, 0)
    assert j.useful_at3(rows, gold, {}) == (0, 0, 1, 3)          # unjudged pairs are reported
    rows_gold = {"dup_1": {"category": "duplicate", "top3": ["g", "y", "z"]}}
    assert j.useful_at3(rows_gold, gold, {("dup_1", "y"): 0, ("dup_1", "z"): 0}) == (1, 1, 1, 0)


def test_parse_label():
    assert j.parse_label('{"label": 2, "reason": "ok"}') == (2, "ok")
    assert j.parse_label('{"label": "1"}')[0] == 1
    assert j.parse_label('{"label": 7}')[0] is None
    assert j.parse_label("not json")[0] is None


def test_agreement():
    a = j.agreement([(2, 2), (2, 1), (0, 0), (1, 2)])
    assert a["exact"] == 2 and a["binary"] == 2 and a["n"] == 4


# --- v2: prompt fix + calibration -------------------------------------------

def test_prompt_has_no_example_label_to_copy():
    # v1 showed {"label": 0, ...} and qwen2.5:7b copied the 0 for 99% of pairs
    import re
    assert not re.search(r'"label"\s*:\s*\d', j.USER_TEMPLATE)
    assert j.REPLY_SCHEMA["properties"]["label"]["enum"] == [0, 1, 2]
    assert j.REPLY_SCHEMA["required"] == ["reason", "label"]   # reason first


def test_gold_pairs_only_in_pool_and_duplicate_categories():
    cands = {
        "d1": {"category": "duplicate", "gold_answer_ids": ["1", "9"], "candidates": [{"answer_id": "1"}, {"answer_id": "2"}]},
        "s1": {"category": "standard", "gold_answer_ids": ["5"], "candidates": [{"answer_id": "5"}]},
    }
    assert j.gold_pairs(cands) == [("d1", "1")]


def test_calibration_rate():
    pairs = [("a", "1"), ("b", "2"), ("c", "3"), ("d", "4")]
    labels = {("a", "1"): 2, ("b", "2"): 1, ("c", "3"): 0, ("d", "4"): None}
    assert j.calibration_rate(labels, pairs) == 2 / 3
    assert j.calibration_rate({}, pairs) is None


# --- one bad pair must not stop the run --------------------------------------

def _cands(n):
    return {f"k{i}": {"category": "duplicate", "query": "q", "gold_answer_ids": [],
                      "candidates": [{"answer_id": "a", "question_title": "t", "text": "x"}]} for i in range(n)}


def test_bad_pair_is_skipped_and_run_continues(tmp_path, monkeypatch):
    monkeypatch.setattr(j, "JUDGMENTS", tmp_path / "judgments.jsonl")
    monkeypatch.setattr(j, "CACHE", tmp_path)
    cands = _cands(3)

    def ask(model, question, title, text):
        if ask.calls == 1:
            ask.calls += 1
            raise TimeoutError("hung")
        ask.calls += 1
        return '{"reason": "fine", "label": 2}'
    ask.calls = 0
    pairs = [("k0", "a"), ("k1", "a"), ("k2", "a")]
    assert j.judge_pairs(pairs, cands, "m", ask=ask) == 0
    assert ask.calls == 3                                   # did not stop at the failure
    assert len(j.attempted_pairs("m")) == 3                 # failed pair recorded ...
    assert len(j.load_judgments("m")) == 2                  # ... but not counted as judged
    assert j.judge_pairs(pairs, cands, "m", ask=ask) == 0   # re-run does not retry forever
    assert ask.calls == 3


def test_many_failures_in_a_row_stop_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(j, "JUDGMENTS", tmp_path / "judgments.jsonl")
    monkeypatch.setattr(j, "CACHE", tmp_path)

    def ask(*a):
        raise ConnectionError("ollama down")
    pairs = [(f"k{i}", "a") for i in range(10)]
    assert j.judge_pairs(pairs, _cands(10), "m", ask=ask) == 1
    assert len(j.attempted_pairs("m")) == j.MAX_CONSECUTIVE_ERRORS
