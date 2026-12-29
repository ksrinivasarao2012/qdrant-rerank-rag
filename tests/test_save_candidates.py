from types import SimpleNamespace

from evaluation.save_candidates import PassThroughReranker, build_records


def chunk(aid):
    return {"text": f"Title\n\nanswer {aid}", "metadata": {"answer_id": aid, "question_id": "q" + aid,
                                                         "question_title": "Title", "display_text": f"answer {aid}"}}


def test_pass_through_keeps_order_and_adds_no_scores():
    out = PassThroughReranker().rerank("q", [chunk("1"), chunk("2"), chunk("3")], top_k=2)
    assert [c["metadata"]["answer_id"] for c in out] == ["1", "2"]
    assert all("rerank_score" not in c for c in out)


def test_records_keep_no_gold_cases_and_paraphrase_variants():
    cases = [
        {"query_id": "std_1", "category": "standard", "query": "a", "gold_answer_ids": [1]},
        {"query_id": "oos_1", "category": "out_of_scope", "query": "weather?"},
        {"query_id": "para_1", "category": "paraphrase_group", "variants": ["x", "y"], "gold_answer_ids": [2]},
    ]
    res = SimpleNamespace(rerank_query="rq", ranked=[chunk("1"), chunk("9")])
    recs = build_records(cases, "golden_dataset", lambda q, h: res)
    assert [r["key"] for r in recs] == ["std_1", "oos_1", "para_1#variant_0", "para_1#variant_1"]
    assert recs[1]["gold_answer_ids"] == []                 # refusal test case kept
    assert recs[0]["gold_answer_ids"] == ["1"]              # ids as strings
    assert recs[0]["candidates"][0] == {"answer_id": "1", "question_id": "q1", "question_title": "Title",
                                        "text": "Title\n\nanswer 1", "display_text": "answer 1"}
