"""
Reranker bake-off on FIXED candidate pools (from evaluation/save_candidates.py).

Every reranker re-scores exactly the same 20 candidates per query, so only the
reranker changes. Runs on CPU, which is what the live app uses.

Per reranker:
  - strict ranking metrics vs the labelled gold answers: Hit@1, Hit@3, MRR@20
    (Hit@3 = gold reaches the LLM, which gets the top 3)
  - refusal behaviour: each model's scores are on a different scale, so its
    refusal threshold is CALIBRATED so that at most 2% of `standard` queries
    would be refused; then we count how many of the 40 out_of_scope/adversarial
    queries it correctly refuses
  - CPU latency for one query (20 candidates) with torch limited to 2 threads,
    like the free 2-vCPU Hugging Face hardware
  - top-3 answer ids per query are saved for pooled LLM judging (judge_useful.py)

Decision rules (fixed BEFORE running, 2026-12-25) -- a reranker replaces the
current one (ms-marco-MiniLM-L-6-v2) only if ALL hold:
  1. duplicate Hit@3 gain over the current reranker, sign test p < 0.05
  2. standard Hit@3 drops by at most 2 queries
  3. CPU p95 latency per query at most +1000 ms over the current reranker
  (4. after judging: useful@3 on duplicates must not be lower)

Run:  uv run python evaluation/reranker_bakeoff.py
      uv run python evaluation/reranker_bakeoff.py --models none cross-encoder/ms-marco-MiniLM-L-6-v2
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE = PROJECT_ROOT / "evaluation" / "cache"
RESULTS = PROJECT_ROOT / "evaluation" / "results"

CURRENT = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MODELS = [
    "none",                                         # keep search (RRF) order
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "cross-encoder/ms-marco-MiniLM-L-12-v2",
    "BAAI/bge-reranker-base",
    "BAAI/bge-reranker-v2-m3",
    "Alibaba-NLP/gte-reranker-modernbert-base",
]
DEFAULT_FILES = ["candidates_golden_duplicates_pool20.json", "candidates_golden_dataset_pool20.json"]
REFUSAL_CATS = {"out_of_scope", "adversarial"}
MAX_STANDARD_REFUSALS = 0.02


# ----------------------------------------------------------------- metrics (pure)

def ranked_answer_ids(candidates, scores):
    """Answer ids in reranked order (stable for ties); scores=None keeps order."""
    order = range(len(candidates)) if scores is None else \
        sorted(range(len(candidates)), key=lambda i: -scores[i])
    seen, out = set(), []
    for i in order:
        a = candidates[i]["answer_id"]
        if a not in seen:
            seen.add(a); out.append(a)
    return out


def hit_at(ranked, gold, k):
    return bool(set(ranked[:k]) & set(gold))


def rr(ranked, gold):
    for i, a in enumerate(ranked, 1):
        if a in gold:
            return 1.0 / i
    return 0.0


def calibrate_threshold(standard_top_scores, max_rate=MAX_STANDARD_REFUSALS):
    """Highest threshold t such that at most max_rate of standard queries have
    top score < t (they would be refused)."""
    s = sorted(standard_top_scores)
    if not s:
        return None
    allowed = int(math.floor(max_rate * len(s)))
    return s[allowed]          # scores strictly below this are refused


def sign_test_p(gained, lost):
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# ----------------------------------------------------------------- scoring

def load_queries(files):
    qs = []
    for f in files:
        data = json.load(open(CACHE / f, encoding="utf-8"))
        qs.extend(data["queries"])
    return qs


def score_model(model_name, queries, chars, batch_size=32):
    """-> {key: [score per candidate]} or None for 'none'."""
    if model_name == "none":
        return None
    from sentence_transformers import CrossEncoder
    kwargs = {"max_length": 512, "device": "cpu"}
    if "gte-reranker" in model_name:
        kwargs["trust_remote_code"] = True
    enc = CrossEncoder(model_name, **kwargs)
    out = {}
    t0 = time.time()
    for i, q in enumerate(queries, 1):
        if i % 50 == 0 or i == len(queries):
            el = time.time() - t0
            print(f"   {i}/{len(queries)} queries ({100*i//len(queries)}%), "
                  f"~{el/i*(len(queries)-i)/60:.0f} min left", flush=True)
        if q["candidates"]:
            pairs = [[q["rerank_query"], c["text"][:chars]] for c in q["candidates"]]
            out[q["key"]] = [float(x) for x in enc.predict(pairs, batch_size=batch_size)]
        else:
            out[q["key"]] = []
    return out, enc


def cpu_latency_ms(enc, queries, chars, n=40, threads=2):
    import torch
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        sample = [q for q in queries if q["candidates"]][:n]
        enc.predict([[sample[0]["rerank_query"], "warm up"]])
        times = []
        for q in sample:
            pairs = [[q["rerank_query"], c["text"][:chars]] for c in q["candidates"]]
            t0 = time.perf_counter(); enc.predict(pairs, batch_size=32)
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        return {"p50": times[len(times) // 2], "p95": times[min(len(times) - 1, int(0.95 * len(times)))]}
    finally:
        torch.set_num_threads(old)


def evaluate(queries, scores):
    """Per-query results for one model."""
    rows = {}
    for q in queries:
        s = None if scores is None else scores.get(q["key"])
        ranked = ranked_answer_ids(q["candidates"], s)
        rows[q["key"]] = {
            "category": q["category"], "golden": q["golden"],
            "has_gold": bool(q["gold_answer_ids"]),
            "top3": ranked[:3],
            "hit1": hit_at(ranked, q["gold_answer_ids"], 1),
            "hit3": hit_at(ranked, q["gold_answer_ids"], 3),
            "rr": rr(ranked, q["gold_answer_ids"]),
            "in_pool": bool(set(ranked) & set(q["gold_answer_ids"])),
            "top_score": (max(s) if s else None),
        }
    return rows


def refusal_stats(rows):
    std = [r["top_score"] for r in rows.values() if r["category"] == "standard" and r["top_score"] is not None]
    t = calibrate_threshold(std)
    if t is None:
        return None
    bad = [r for r in rows.values() if r["category"] in REFUSAL_CATS and r["top_score"] is not None]
    dup = [r for r in rows.values() if r["category"] == "duplicate" and r["top_score"] is not None]
    return {"threshold": t,
            "correct_refusals": sum(r["top_score"] < t for r in bad), "n_bad": len(bad),
            "standard_refused": sum(r["top_score"] < t for r in std_rows(rows)),
            "duplicate_refused": sum(r["top_score"] < t for r in dup), "n_dup": len(dup)}


def std_rows(rows):
    return [r for r in rows.values() if r["category"] == "standard" and r["top_score"] is not None]


def group_metrics(rows, pred):
    sel = [r for r in rows.values() if pred(r) and r["has_gold"]]
    n = len(sel)
    if not n:
        return None
    return {"n": n, "hit1": sum(r["hit1"] for r in sel), "hit3": sum(r["hit3"] for r in sel),
            "mrr": sum(r["rr"] for r in sel) / n, "ceiling": sum(r["in_pool"] for r in sel)}


GROUPS = [
    ("duplicate (main)", lambda r: r["category"] == "duplicate"),
    ("duplicate_vague", lambda r: r["category"] == "duplicate_vague"),
    ("standard (guard)", lambda r: r["category"] == "standard"),
    ("full suite", lambda r: r["golden"] == "golden_dataset"),
]


def paired(rows_a, rows_b, pred, field="hit3"):
    keys = [k for k, r in rows_a.items() if pred(r) and r["has_gold"]]
    g = sum(1 for k in keys if not rows_a[k][field] and rows_b[k][field])
    l = sum(1 for k in keys if rows_a[k][field] and not rows_b[k][field])
    return g, l, sign_test_p(g, l)


def decide(name, rows, base_rows, lat, base_lat):
    dup = lambda r: r["category"] == "duplicate"
    std = lambda r: r["category"] == "standard"
    g, l, p = paired(base_rows, rows, dup)
    sg, sl, _ = paired(base_rows, rows, std)
    rules = {
        "1_duplicate_gain_significant": (g > l and p < 0.05),
        "2_standard_drop_le_2": (sl - sg) <= 2,
        "3_cpu_p95_le_plus_1000ms": (lat is None or base_lat is None or lat["p95"] - base_lat["p95"] <= 1000),
    }
    return {"dup_gained": g, "dup_lost": l, "dup_p": p, "std_gained": sg, "std_lost": sl,
            "rules": rules, "passes": all(rules.values())}


def run(models=MODELS, files=DEFAULT_FILES, chars=600, latency_queries=40, resume_dir=None):
    """Runs the bake-off and returns the results folder. With resume_dir,
    models whose result file already exists there are loaded, not re-run."""
    queries = load_queries(files)
    if resume_dir:
        run_dir = Path(resume_dir)
    else:
        run_dir = RESULTS / f"rerank_bakeoff_{time.strftime('%Y%m%d_%H%M%S')}_chars{chars}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(queries)} queries from {files}; results -> {run_dir.name}", flush=True)

    all_rows, lat, errors = {}, {}, {}
    for m in models:
        safe = m.replace("/", "__")
        f = run_dir / f"{safe}.json"
        if f.exists():
            d = json.load(open(f))
            all_rows[m], lat[m] = d["rows"], d.get("latency_ms")
            print(f"== {m}: already done, loaded", flush=True)
            continue
        print(f"\n== {m}", flush=True)
        t0 = time.time()
        try:
            res = score_model(m, queries, chars)
            scores, enc = (None, None) if res is None else res
            lat[m] = None if enc is None else cpu_latency_ms(enc, queries, chars, latency_queries)
        except Exception as e:                      # e.g. model not available / needs newer transformers
            print(f"   SKIPPED: {type(e).__name__}: {e}")
            errors[m] = f"{type(e).__name__}: {e}"
            continue
        all_rows[m] = evaluate(queries, scores)
        json.dump({"model": m, "chars": chars, "rows": all_rows[m], "latency_ms": lat[m]},
                  open(f, "w"), indent=0)
        print(f"   done in {time.time()-t0:.0f}s; CPU latency (2 threads): {lat[m]}", flush=True)

    write_summary(run_dir, all_rows, lat, errors, chars)
    return run_dir


def write_summary(run_dir, all_rows, lat, errors, chars):
    lines = [f"# Reranker bake-off ({time.strftime('%Y-%m-%d')}, {chars} chars per candidate)", "",
             "Same 20 candidates per query for every reranker. Hit@3 = gold reaches the LLM.", ""]
    for gname, pred in GROUPS:
        lines += [f"## {gname}", "", "| Reranker | Hit@1 | Hit@3 | MRR | Ceiling (gold in pool) |", "|---|---|---|---|---|"]
        for m, rows in all_rows.items():
            gm = group_metrics(rows, pred)
            if gm:
                lines.append(f"| {m} | {gm['hit1']}/{gm['n']} | {gm['hit3']}/{gm['n']} | {gm['mrr']:.3f} | {gm['ceiling']}/{gm['n']} |")
        lines.append("")
    lines += ["## Refusals (threshold calibrated so <=2% of standard queries are refused)", "",
              "| Reranker | Correct refusals (out_of_scope + adversarial) | Standard refused | Duplicates refused |", "|---|---|---|---|"]
    for m, rows in all_rows.items():
        rs = refusal_stats(rows)
        if rs:
            lines.append(f"| {m} | {rs['correct_refusals']}/{rs['n_bad']} | {rs['standard_refused']} | {rs['duplicate_refused']}/{rs['n_dup']} |")
    lines += ["", "## CPU latency per query (20 candidates, 2 threads)", "", "| Reranker | p50 ms | p95 ms |", "|---|---|---|"]
    for m, l in lat.items():
        if l:
            lines.append(f"| {m} | {l['p50']:.0f} | {l['p95']:.0f} |")
    decisions = {}
    if CURRENT in all_rows:
        lines += ["", f"## Decision vs current ({CURRENT})", "",
                  "| Reranker | Duplicate Hit@3 gained / lost (p) | Standard gained / lost | Rule 1 | Rule 2 | Rule 3 | Passes |",
                  "|---|---|---|---|---|---|---|"]
        for m, rows in all_rows.items():
            if m == CURRENT:
                continue
            d = decide(m, rows, all_rows[CURRENT], lat.get(m), lat.get(CURRENT))
            decisions[m] = d
            r = d["rules"]; yn = lambda b: "yes" if b else "no"
            lines.append(f"| {m} | {d['dup_gained']} / {d['dup_lost']} (p={d['dup_p']:.3f}) | {d['std_gained']} / {d['std_lost']} | "
                         f"{yn(r['1_duplicate_gain_significant'])} | {yn(r['2_standard_drop_le_2'])} | {yn(r['3_cpu_p95_le_plus_1000ms'])} | **{yn(d['passes'])}** |")
    if errors:
        lines += ["", "## Skipped", ""] + [f"- {m}: {e}" for m, e in errors.items()]
    lines += ["", "Rule 4 (useful@3 on duplicates not lower) is checked after LLM judging: `evaluation/judge_useful.py`."]
    (Path(run_dir) / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump({"decisions": decisions, "latency_ms": lat, "errors": errors, "chars": chars},
              open(Path(run_dir) / "summary.json", "w"), indent=1)
    print("\n" + "\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Reranker bake-off on fixed candidate pools.")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--files", nargs="+", default=DEFAULT_FILES)
    ap.add_argument("--chars", type=int, default=600, help="characters of each candidate given to the reranker")
    ap.add_argument("--latency-queries", type=int, default=40)
    ap.add_argument("--resume", help="existing results folder: models already done there are loaded, not re-run")
    args = ap.parse_args(argv)
    run(args.models, args.files, args.chars, args.latency_queries, args.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
