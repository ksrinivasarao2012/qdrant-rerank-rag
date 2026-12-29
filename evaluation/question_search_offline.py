"""
Offline test of "question-body search" (step 1, Stage A) -- runs on Colab GPU.

Today every indexed piece is  question title + one answer chunk; the question BODY
(where people describe their problem) is never searched. Idea: also embed each
question (title + body) and add the best-matching threads' answers to the
candidate pool before the reranker.

This script answers, without touching Qdrant or the live app:
  does adding question-search threads to the pool raise Hit@3 after reranking?

Inputs (from colab/build_question_bundle.py):
  questions.jsonl   {question_id, title, body}
  answers.jsonl     {answer_id, question_id, title, text(<=600 chars), score}
  eval_queries.json [{key, category, search_query, rerank_query, gold_qids,
                      pool: [{answer_id, question_id, text}]}]   (today's pool of 20)

Decision rules (fixed BEFORE running):
  1. duplicate Hit@3 (old pool vs new pool, same reranker) gains, sign test p < 0.05
  2. standard Hit@3 drops by at most 2
  3. pool grows by at most +10 answers per query

Run 1 (29 Dec): pool ceiling 99 -> 117 on duplicates, but Hit@3 51 -> 48: the reranker
never sees the question body, so it cannot recognise the threads question search found.
Run 2 tests exactly two fixes, each vs the same baseline (old pool, plain reranker), k=5:
  A "with_question": reranker scores  title + start of question body + answer
  B "rrf":           blend reranker rank with question-search rank (RRF, k=60)
  Two variants -> stricter bar for rule 1: p < 0.025 (Bonferroni). Same rules 2 and 3.
"""
import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_BODY_CHARS = 1500
CHARS = 600                      # same as the reranker bake-off
ANSWERS_PER_THREAD = 2           # top-scored answers taken from each added thread
BODY_CHARS_FOR_RERANK = 200      # variant A: question body shown to the reranker
RRF_K = 60                       # variant B
VARIANT_K = 5                    # threads added per query (k=10 broke rule 3)


# ----------------------------------------------------------------- pure helpers

def question_text(q, max_body=MAX_BODY_CHARS):
    return f"{q['title']}\n{(q.get('body') or '')[:max_body]}".strip()


def expand_pool(pool, thread_ids, answers_by_q, per_thread=ANSWERS_PER_THREAD):
    """Old pool + the top answers of each question-search thread, no duplicates.
    Returns (new_pool, n_added)."""
    seen = {c["answer_id"] for c in pool}
    new = list(pool)
    for qid in thread_ids:
        for a in answers_by_q.get(qid, [])[:per_thread]:
            if a["answer_id"] not in seen:
                seen.add(a["answer_id"])
                new.append({"answer_id": a["answer_id"], "question_id": qid,
                            "text": f"{a['title']}\n{a['text']}"})
    return new, len(new) - len(pool)


def with_question(text, body, n=BODY_CHARS_FOR_RERANK):
    """'title\nanswer...' -> 'title\n<start of question body>\nanswer...' (variant A)."""
    body = (body or "")[:n].strip()
    if not body:
        return text
    first, _, rest = text.partition("\n")
    return f"{first}\n{body}\n{rest}" if rest else f"{first}\n{body}"


def rrf_order(rerank_ranks, q_ranks, k=RRF_K):
    """Variant B. rerank_ranks / q_ranks: 0-based rank per candidate (same length).
    Returns candidate indices, best first, by 1/(k+r1+1) + 1/(k+r2+1)."""
    score = [1 / (k + a + 1) + 1 / (k + b + 1) for a, b in zip(rerank_ranks, q_ranks)]
    return sorted(range(len(score)), key=lambda i: -score[i])


def hit_at(ranked_qids, gold_qids, k=3):
    return bool(set(ranked_qids[:k]) & set(gold_qids))


def sign_test(wins, losses):
    """Two-sided exact sign test p-value."""
    n = wins + losses
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n * 2
    return min(p, 1.0)


def compare(old_hits, new_hits):
    """old_hits/new_hits: {key: bool} -> (old, new, wins, losses, p)."""
    keys = old_hits.keys()
    w = sum(new_hits[k] and not old_hits[k] for k in keys)
    l = sum(old_hits[k] and not new_hits[k] for k in keys)
    return sum(old_hits.values()), sum(new_hits.values()), w, l, sign_test(w, l)


# ----------------------------------------------------------------- GPU run

def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def run(data_dir, out_dir, top_threads=(VARIANT_K,), batch=128):
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, flush=True)

    questions = load_jsonl(data_dir / "questions.jsonl")
    answers = load_jsonl(data_dir / "answers.jsonl")
    evalq = json.load(open(data_dir / "eval_queries.json", encoding="utf-8"))
    answers_by_q = defaultdict(list)
    for a in answers:
        answers_by_q[a["question_id"]].append(a)
    for v in answers_by_q.values():
        v.sort(key=lambda a: -float(a.get("score") or 0))
    qids = [q["question_id"] for q in questions]

    vec_path = out_dir / "question_vectors.npy"
    embedder = SentenceTransformer(EMBED_MODEL, device=dev)
    if vec_path.exists():
        V = np.load(vec_path)
        print("loaded saved question vectors", V.shape, flush=True)
    else:
        t0 = time.time()
        V = embedder.encode([question_text(q) for q in questions], batch_size=batch,
                            normalize_embeddings=True, show_progress_bar=True,
                            convert_to_numpy=True).astype("float32")
        np.save(vec_path, V)
        json.dump(qids, open(out_dir / "question_ids.json", "w"))
        print(f"embedded {len(V)} questions in {time.time()-t0:.0f}s", flush=True)

    Q = embedder.encode([BGE_QUERY_INSTRUCTION + e["search_query"] for e in evalq],
                        batch_size=batch, normalize_embeddings=True, convert_to_numpy=True)
    sims = Q @ V.T
    kmax = max(top_threads)
    top_idx = np.argsort(-sims, axis=1)[:, :kmax]

    reranker = CrossEncoder(RERANKER, device=dev, max_length=512)
    body_of = {q["question_id"]: q.get("body") or "" for q in questions}
    qpos = {qid: i for i, qid in enumerate(qids)}

    def scores(query, pool, add_question=False):
        texts = [with_question(c["text"], body_of.get(c["question_id"])) if add_question else c["text"]
                 for c in pool]
        return np.asarray(reranker.predict([(query, t[:CHARS + (BODY_CHARS_FOR_RERANK if add_question else 0)])
                                            for t in texts], batch_size=64))

    def ranked_qids(pool, sc, order=None):
        order = list(np.argsort(-sc)) if order is None else order
        return [pool[i]["question_id"] for i in order]

    per = {}
    for i, e in enumerate(evalq):
        threads = [qids[j] for j in top_idx[i]]
        gold = e["gold_qids"]
        new_pool, added = expand_pool(e["pool"], threads[:VARIANT_K], answers_by_q)
        q_sims = sims[i]
        # question-search rank of each candidate's thread among all 60K questions
        thread_sim = np.array([q_sims[qpos[c["question_id"]]] if c["question_id"] in qpos else -1.0
                               for c in new_pool])
        q_rank = np.empty(len(new_pool), dtype=int); q_rank[np.argsort(-thread_sim)] = np.arange(len(new_pool))
        sc_old, sc_new = scores(e["rerank_query"], e["pool"]), scores(e["rerank_query"], new_pool)
        r_rank = np.empty(len(new_pool), dtype=int); r_rank[np.argsort(-sc_new)] = np.arange(len(new_pool))
        row = {"category": e["category"], "gold": gold, "added": added,
               "old_pool_has_gold": bool({c["question_id"] for c in e["pool"]} & set(gold)),
               "new_pool_has_gold": bool({c["question_id"] for c in new_pool} & set(gold)),
               "base_hit3": hit_at(ranked_qids(e["pool"], sc_old), gold),
               "plain_new_hit3": hit_at(ranked_qids(new_pool, sc_new), gold),
               "A_old_hit3": hit_at(ranked_qids(e["pool"], scores(e["rerank_query"], e["pool"], True)), gold),
               "A_new_hit3": hit_at(ranked_qids(new_pool, scores(e["rerank_query"], new_pool, True)), gold),
               "B_new_hit3": hit_at(ranked_qids(new_pool, None, rrf_order(r_rank, q_rank)), gold)}
        per[e["key"]] = row
        if (i + 1) % 100 == 0:
            print(f"  scored {i+1}/{len(evalq)}", flush=True)

    json.dump(per, open(out_dir / "per_query.json", "w"), indent=1)
    report = summarize(per)
    (out_dir / "QUESTION_SEARCH.md").write_text(report, encoding="utf-8")
    print(report)
    return per


VARIANTS = [("plain_new_hit3", "plain reranker, new pool (run 1)"),
            ("A_old_hit3", "A: with question, old pool"),
            ("A_new_hit3", "A: with question, new pool"),
            ("B_new_hit3", "B: RRF blend, new pool")]
ALPHA = 0.025


def summarize(per):
    by_cat = defaultdict(dict)
    for k, r in per.items():
        by_cat[r["category"]][k] = r
    head = " | ".join(name for _, name in VARIANTS)
    lines = [f"# Question-body search, run 2 (k={VARIANT_K}, reranker MiniLM-L6)", "",
             "Cells: Hit@3 new (wins/losses vs baseline, p). Baseline = old pool, plain reranker.", "",
             f"| Category | n | gold in pool old→new | avg added | baseline | {head} |",
             "|---|---|---|---|---|" + "---|" * len(VARIANTS)]
    for cat in sorted(by_cat):
        rows = by_cat[cat]
        n = len(rows)
        base = {x: r["base_hit3"] for x, r in rows.items()}
        cells = []
        for key, _ in VARIANTS:
            o, nw, w, l, p = compare(base, {x: r[key] for x, r in rows.items()})
            cells.append(f"{nw} ({w}/{l}, p={p:.3f})")
        lines.append(f"| {cat} | {n} | {sum(r['old_pool_has_gold'] for r in rows.values())}→"
                     f"{sum(r['new_pool_has_gold'] for r in rows.values())} | "
                     f"{sum(r['added'] for r in rows.values())/n:.1f} | {sum(base.values())} | " + " | ".join(cells) + " |")
    lines += ["", verdict(by_cat)]
    return "\n".join(lines) + "\n"


def verdict(by_cat):
    """Apply the rules fixed before the run to variants A_new and B_new."""
    out = ["## Verdict (rules fixed before running)"]
    dup, std = by_cat.get("duplicate", {}), by_cat.get("standard", {})
    for key, name in VARIANTS[2:]:
        _, _, w, l, p = compare({x: r["base_hit3"] for x, r in dup.items()}, {x: r[key] for x, r in dup.items()})
        s_old = sum(r["base_hit3"] for r in std.values()); s_new = sum(r[key] for r in std.values())
        added = max((sum(r["added"] for r in c.values()) / len(c) for c in by_cat.values() if c), default=0)
        ok1, ok2, ok3 = (w > l and p < ALPHA), (s_old - s_new <= 2), added <= 10
        out.append(f"- {name}: rule1 duplicates {w}/{l} p={p:.3f} {'PASS' if ok1 else 'FAIL'}; "
                   f"rule2 standard {s_old}→{s_new} {'PASS' if ok2 else 'FAIL'}; "
                   f"rule3 max avg added {added:.1f} {'PASS' if ok3 else 'FAIL'} → "
                   f"{'PASSES' if ok1 and ok2 and ok3 else 'does not pass'}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="question_search_data")
    ap.add_argument("--out", default="question_search_results")
    a = ap.parse_args(argv)
    run(a.data, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
