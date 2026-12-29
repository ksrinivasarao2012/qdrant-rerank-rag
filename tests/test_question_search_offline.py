from evaluation import question_search_offline as qs


def test_question_text_title_plus_trimmed_body():
    assert qs.question_text({"title": "T", "body": "abcdef"}, max_body=3) == "T\nabc"
    assert qs.question_text({"title": "T", "body": None}) == "T"


def test_expand_pool_adds_top_answers_without_duplicates():
    pool = [{"answer_id": "1", "question_id": "q1", "text": "x"}]
    by_q = {"q1": [{"answer_id": "1", "title": "t1", "text": "a"}],
            "q2": [{"answer_id": "2", "title": "t2", "text": "b"},
                   {"answer_id": "3", "title": "t2", "text": "c"},
                   {"answer_id": "4", "title": "t2", "text": "d"}]}
    new, added = qs.expand_pool(pool, ["q1", "q2", "q9"], by_q, per_thread=2)
    assert [c["answer_id"] for c in new] == ["1", "2", "3"]      # q1 already there, q2 capped at 2, q9 unknown
    assert added == 2
    assert new[1]["text"] == "t2\nb" and new[1]["question_id"] == "q2"
    assert pool == [{"answer_id": "1", "question_id": "q1", "text": "x"}]   # input not modified


def test_hit_at():
    assert qs.hit_at(["a", "b", "c", "d"], ["c"])
    assert not qs.hit_at(["a", "b", "c", "d"], ["d"])


def test_sign_test_and_compare():
    assert qs.sign_test(0, 0) == 1.0
    assert abs(qs.sign_test(15, 3) - 0.0075) < 0.001
    old = {"a": True, "b": False, "c": False}
    new = {"a": True, "b": True, "c": False}
    assert qs.compare(old, new)[:4] == (1, 2, 1, 0)


def _row(cat, base, **v):
    r = {"category": cat, "added": 4, "old_pool_has_gold": base, "new_pool_has_gold": True, "base_hit3": base,
         "plain_new_hit3": base, "A_old_hit3": base, "A_new_hit3": base, "B_new_hit3": base}
    r.update(v)
    return r


def test_summarize_has_a_row_per_category_and_a_verdict():
    per = {"d1": _row("duplicate", False, A_new_hit3=True), "s1": _row("standard", True)}
    out = qs.summarize(per)
    assert "| duplicate | 1 | 0→1 | 4.0 | 0 |" in out
    assert "| standard | 1 | 1→1 | 4.0 | 1 |" in out
    assert "## Verdict" in out


def test_with_question_inserts_body_after_title():
    assert qs.with_question("Title\nanswer text", "my problem is", n=5) == "Title\nmy pr\nanswer text"
    assert qs.with_question("Title\nanswer", "") == "Title\nanswer"
    assert qs.with_question("Title", "body", n=10) == "Title\nbody"


def test_rrf_order_blends_both_ranks():
    # k=0: c0 = 1/1 + 1/3, c1 = 1/2 + 1/1 (wins), c2 = 1/3 + 1/2
    assert qs.rrf_order([0, 1, 2], [2, 0, 1], k=0) == [1, 0, 2]
    assert qs.rrf_order([0, 1], [0, 1]) == [0, 1]


def test_verdict_needs_significance_not_just_more_wins():
    dup = {f"d{i}": _row("duplicate", False, A_new_hit3=(i < 3)) for i in range(10)}
    out = qs.verdict({"duplicate": dup, "standard": {"s": _row("standard", True)}})
    assert "A: with question, new pool: rule1 duplicates 3/0 p=0.250 FAIL" in out   # 3/0 is not enough
    dup = {f"d{i}": _row("duplicate", False, B_new_hit3=True) for i in range(12)}
    out = qs.verdict({"duplicate": dup, "standard": {"s": _row("standard", True)}})
    assert "B: RRF blend, new pool: rule1 duplicates 12/0" in out and "PASSES" in out
