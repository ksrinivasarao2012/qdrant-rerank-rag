"""Duplicate benchmark builder: leak control and filters, on tiny fake data."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "bdb", Path(__file__).resolve().parents[1] / "backend/scripts/build_duplicate_benchmark.py")
bdb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bdb)

INDEX = {
    "10": {"title": "How to interpret the coefficients of logistic regression", "answers": ["11", "12"]},
    "20": {"title": "Difference between AIC and BIC", "answers": ["21"]},
    "30": {"title": "Already indexed duplicate question", "answers": ["31"]},
}
TITLES = {
    "100": "What do log odds mean in a logit model output",          # good paraphrase
    "200": "Difference between AIC and BIC criteria",                # near-identical
    "30":  "Already indexed duplicate question",                     # dup is indexed
    "400": "Meaning of p value",                                     # original not indexed
    "500": "Short",                                                  # too short
}
LINKS = [("100", "10"), ("200", "20"), ("30", "10"), ("400", "999"), ("500", "10"), ("100", "10")]


def run():
    return bdb.build(LINKS, TITLES, INDEX, n=50, seed=1)


def test_only_clean_pairs_survive():
    cases, stats = run()
    assert [c["duplicate_question_id"] for c in cases] == ["100"]
    c = cases[0]
    assert c["query"] == TITLES["100"]
    assert c["gold_answer_ids"] == ["11", "12"]      # all answers of the ORIGINAL
    assert c["category"] == "duplicate"


def test_each_filter_is_counted():
    _, s = run()
    assert s["skip_near_identical_title"] == 1
    assert s["skip_duplicate_is_indexed"] == 1
    assert s["skip_original_not_indexed"] == 1
    assert s["skip_title_missing_or_short"] == 1
    assert s["skip_duplicate_seen"] == 1


def test_sampling_is_reproducible():
    many = {str(i): {"title": f"orig topic {i}", "answers": [f"a{i}"]} for i in range(100)}
    titles = {str(1000 + i): f"completely different words number {i}" for i in range(100)}
    links = [(str(1000 + i), str(i)) for i in range(100)]
    a, _ = bdb.build(links, titles, many, n=10, seed=7)
    b, _ = bdb.build(links, titles, many, n=10, seed=7)
    assert [c["query_id"] + c["query"] for c in a] == [c["query_id"] + c["query"] for c in b]
    assert len(a) == 10


def test_xml_parsing(tmp_path):
    (tmp_path / "PostLinks.xml").write_text(
        '<postlinks><row Id="1" PostId="100" RelatedPostId="10" LinkTypeId="3"/>'
        '<row Id="2" PostId="5" RelatedPostId="6" LinkTypeId="1"/></postlinks>', encoding="utf-8")
    (tmp_path / "Posts.xml").write_text(
        '<posts><row Id="100" PostTypeId="1" Title="Log odds &amp; logit"/>'
        '<row Id="101" PostTypeId="2"/></posts>', encoding="utf-8")
    links = bdb.load_duplicate_links(tmp_path / "PostLinks.xml")
    assert links == [("100", "10")]
    assert bdb.load_titles(tmp_path / "Posts.xml", {"100"}) == {"100": "Log odds & logit"}
