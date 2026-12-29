"""
Builds evaluation/golden_duplicates_unreviewed.json: a retrieval benchmark from
StackExchange duplicate links.

Why: the original golden set's easy categories were generated from the gold
post itself (its title or answer text). Here every query is a REAL user's
question title that moderators closed as a duplicate of an indexed question,
so the query is a genuine paraphrase written independently of the answer.

Each case:
  query            title of the duplicate question (a real user's wording)
  gold_answer_ids  every indexed answer to the ORIGINAL question
  category         "duplicate"

Leak control:
  - the duplicate question itself must NOT be in the index. Indexed chunks
    start with their question title, so an indexed duplicate would let the
    query match its own answers instead of the original's.
  - pairs whose titles are near-identical (content-word Jaccard >= 0.5) are
    dropped: those test string matching, not understanding.

Inputs (from the Cross Validated dump, stats.stackexchange.com.7z, extracted
into data/raw/):  data/raw/Posts.xml, data/raw/PostLinks.xml
Index contents:   data/processed/posts.jsonl

Run:  uv run python backend/scripts/build_duplicate_benchmark.py [--n 300] [--seed 42]
"""
import argparse
import html
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
POSTS_JSONL = PROJECT_ROOT / "data" / "processed" / "posts.jsonl"
# Writes the UNREVIEWED sample. The reviewed benchmark the eval uses,
# evaluation/golden_duplicates.json, is produced from it by the manual review
# (labels in golden_duplicates_review.json) and is never overwritten here.
OUT_JSON = PROJECT_ROOT / "evaluation" / "golden_duplicates_unreviewed.json"
OUT_REVIEW = PROJECT_ROOT / "evaluation" / "golden_duplicates_spotcheck.md"

DUPLICATE_LINK = "3"          # PostLinks.LinkTypeId: 1 = linked, 3 = duplicate
MAX_TITLE_JACCARD = 0.5
MIN_TITLE_WORDS = 3

_STOP = set("""a an the of to in on for and or is are be with how what why when which
do does can i my it this that vs versus between from by as at use using""".split())


def content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOP and len(w) > 1}


def title_jaccard(a: str, b: str) -> float:
    x, y = content_words(a), content_words(b)
    return len(x & y) / len(x | y) if x and y else 0.0


def load_index(path: Path):
    """question_id -> {title, answers: [answer_id...]} for everything indexed."""
    index = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            q = index.setdefault(str(p["question_id"]), {"title": p["question_title"], "answers": []})
            q["answers"].append(str(p["answer_id"]))
    return index


def iter_rows(path: Path):
    for _, elem in ET.iterparse(str(path), events=("end",)):
        if elem.tag == "row":
            yield elem.attrib
            elem.clear()


def load_duplicate_links(path: Path):
    """[(duplicate_question_id, original_question_id)]"""
    return [(r["PostId"], r["RelatedPostId"]) for r in iter_rows(path)
            if r.get("LinkTypeId") == DUPLICATE_LINK]


_ROW_RE = re.compile(r"<row\s[^>]*?/>")
_ATTR_RE = re.compile(r'(\w+)="([^"]*)"')


def load_titles(path: Path, wanted: set) -> dict:
    """Titles of the wanted question ids.

    A regex scan rather than a full XML parse: Posts.xml is ~820 MB and every
    row is one self-contained <row .../> element, so this only pulls Id,
    PostTypeId and Title out of rows that can match -- several times faster.
    """
    titles = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if 'PostTypeId="1"' not in line:
                continue
            for row in _ROW_RE.findall(line):
                attrs = dict(_ATTR_RE.findall(row))
                if attrs.get("PostTypeId") == "1" and attrs.get("Id") in wanted:
                    titles[attrs["Id"]] = html.unescape(attrs.get("Title", "")).strip()
    return titles


def build(links, titles, index, n, seed):
    stats = defaultdict(int)
    candidates, seen_dups = [], set()
    for dup, orig in links:
        stats["duplicate_links"] += 1
        if orig not in index:
            stats["skip_original_not_indexed"] += 1; continue
        if dup in index:
            stats["skip_duplicate_is_indexed"] += 1; continue
        if dup in seen_dups:
            stats["skip_duplicate_seen"] += 1; continue
        title = titles.get(dup)
        if not title or len(title.split()) < MIN_TITLE_WORDS:
            stats["skip_title_missing_or_short"] += 1; continue
        jac = title_jaccard(title, index[orig]["title"])
        if jac >= MAX_TITLE_JACCARD:
            stats["skip_near_identical_title"] += 1; continue
        seen_dups.add(dup)
        candidates.append((dup, orig, title, jac))
    stats["eligible"] = len(candidates)

    rng = random.Random(seed)
    picked = rng.sample(candidates, min(n, len(candidates)))
    picked.sort(key=lambda c: int(c[0]))
    cases = []
    for i, (dup, orig, title, jac) in enumerate(picked, 1):
        cases.append({
            "query_id": f"dup_{i:03d}",
            "category": "duplicate",
            "query": title,
            "gold_answer_ids": index[orig]["answers"],
            "duplicate_question_id": dup,
            "original_question_id": orig,
            "original_title": index[orig]["title"],
            "title_jaccard": round(jac, 3),
        })
    stats["sampled"] = len(cases)
    return cases, dict(stats)


def write_review(cases, path: Path, k: int = 30):
    lines = ["# Duplicate benchmark: manual spot check", "",
             "Tick each pair that really asks the same thing. Expect a few false links.", "",
             "| ok? | id | Query (duplicate title) | Original title | Jaccard |", "|---|---|---|---|---|"]
    for c in cases[:k]:
        q = c["query"].replace("|", "/"); o = c["original_title"].replace("|", "/")
        lines.append(f"| [ ] | {c['query_id']} | {q} | {o} | {c['title_jaccard']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = ap.parse_args(argv)

    posts_xml, links_xml = args.raw_dir / "Posts.xml", args.raw_dir / "PostLinks.xml"
    for p in (posts_xml, links_xml, POSTS_JSONL):
        if not p.exists():
            print(f"Missing {p}. Extract stats.stackexchange.com.7z into {args.raw_dir}.")
            return 1

    print("Loading index (posts.jsonl)...", flush=True)
    index = load_index(POSTS_JSONL)
    print("Loading duplicate links (PostLinks.xml)...", flush=True)
    links = load_duplicate_links(links_xml)
    print("Loading duplicate titles (Posts.xml)...", flush=True)
    titles = load_titles(posts_xml, {d for d, _ in links})
    cases, stats = build(links, titles, index, args.n, args.seed)

    OUT_JSON.write_text(json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8")
    write_review(cases, OUT_REVIEW)
    print(json.dumps(stats, indent=1))
    print(f"Wrote {len(cases)} cases to {OUT_JSON.name}; spot-check list in {OUT_REVIEW.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
