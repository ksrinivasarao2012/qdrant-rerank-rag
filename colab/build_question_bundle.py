"""Build colab/question_search.zip for the offline question-search test on Colab.

Contents: question_search_data/{questions.jsonl, answers.jsonl, eval_queries.json}
          + evaluation/question_search_offline.py
Run:  uv run python colab/build_question_bundle.py
"""
import ast
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSTS = ROOT / "data" / "processed" / "posts.jsonl"
CANDS = [ROOT / "evaluation" / "cache" / "candidates_golden_dataset_pool20.json",
         ROOT / "evaluation" / "cache" / "candidates_golden_duplicates_pool20.json"]
OUT = ROOT / "colab" / "question_search.zip"


def as_list(v):
    if isinstance(v, list):
        return v
    try:
        return ast.literal_eval(v) if v else []
    except Exception:
        return []


def build_eval(cand_files, answer_to_q):
    out = []
    for f in cand_files:
        d = json.load(open(f, encoding="utf-8"))
        for q in d["queries"]:
            gold_qids = sorted({answer_to_q[a] for a in as_list(q["gold_answer_ids"]) if a in answer_to_q})
            if not gold_qids:
                continue                       # out_of_scope / adversarial: nothing to find
            pool = [{"answer_id": c["answer_id"], "question_id": c["question_id"], "text": c["text"]}
                    for c in as_list(q["candidates"])]
            out.append({"key": q["key"], "category": q["category"],
                        "search_query": q.get("search_query") or q["rerank_query"] or q["query"],
                        "rerank_query": q["rerank_query"] or q["query"],
                        "gold_qids": gold_qids, "pool": pool})
    return out


def main():
    questions, answers, answer_to_q = {}, [], {}
    with open(POSTS, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            qid, aid = str(p["question_id"]), str(p["answer_id"])
            answer_to_q[aid] = qid
            questions.setdefault(qid, {"question_id": qid, "title": p["question_title"],
                                       "body": (p.get("question_body") or "")[:3000]})
            answers.append({"answer_id": aid, "question_id": qid, "title": p["question_title"],
                            "text": (p.get("answer_text") or "")[:600], "score": p.get("score")})
    evalq = build_eval(CANDS, answer_to_q)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("question_search_data/questions.jsonl",
                   "\n".join(json.dumps(q, ensure_ascii=False) for q in questions.values()) + "\n")
        z.writestr("question_search_data/answers.jsonl",
                   "\n".join(json.dumps(a, ensure_ascii=False) for a in answers) + "\n")
        z.writestr("question_search_data/eval_queries.json", json.dumps(evalq, ensure_ascii=False))
        z.write(ROOT / "evaluation" / "question_search_offline.py", "evaluation/question_search_offline.py")
    cats = {}
    for e in evalq:
        cats[e["category"]] = cats.get(e["category"], 0) + 1
    print(f"questions {len(questions)}, answers {len(answers)}, eval queries {len(evalq)} {cats}")
    print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
