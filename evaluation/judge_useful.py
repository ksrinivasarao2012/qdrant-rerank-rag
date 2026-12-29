"""
Pooled "useful answer" judging for the reranker bake-off.

Problem it solves: the strict metric only accepts the ONE thread moderators
linked. A reranker that puts a DIFFERENT thread on top that also answers the
question is wrongly counted as a miss.

How:
  1. pool   -- collect every answer any reranker put in its top 3 (plus the
               gold answers, to sanity-check the judge), for each duplicate
               query. Each (query, answer) pair is judged ONCE and reused.
  2. judge  -- a local LLM via Ollama (GPU, free, no rate limits) labels each
               pair 2 = answers the question, 1 = related/partly helpful,
               0 = not relevant. Results go to evaluation/cache/judgments.jsonl;
               re-running skips pairs already judged.
  3. score  -- useful@3 per reranker: the top 3 contains a gold answer or an
               answer the judge labelled 2.
  4. human  -- export 50 judgments to a CSV for a person to label, then
               measure how often the judge agrees with the person.

Setup (once): install Ollama (https://ollama.com), then  `ollama pull qwen2.5:7b`

Run:
  uv run python evaluation/judge_useful.py calibrate   # quick check on 40 known-correct answers first
  uv run python evaluation/judge_useful.py judge  --run evaluation/results/rerank_bakeoff_<...>
  uv run python evaluation/judge_useful.py score  --run evaluation/results/rerank_bakeoff_<...>
  uv run python evaluation/judge_useful.py export-human
  uv run python evaluation/judge_useful.py score-human
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE = PROJECT_ROOT / "evaluation" / "cache"
JUDGMENTS = CACHE / "judgments.jsonl"
HUMAN_CSV = PROJECT_ROOT / "evaluation" / "judge_human_check.csv"
CANDIDATE_FILE = CACHE / "candidates_golden_duplicates_pool20.json"
JUDGE_CATS = {"duplicate", "duplicate_vague"}
PROMPT_VERSION = "useful_v2"   # v1 put an example label (0) in the prompt and the model copied it
DEFAULT_MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/chat"
MAX_CANDIDATE_CHARS = 1500
MAX_REPLY_TOKENS = 256   # stops a reply that never ends (one pair hung the v2 run at 1639/1991)
MAX_CONSECUTIVE_ERRORS = 5   # more than this in a row = Ollama is down, stop
CALIBRATION_MIN = 0.5   # judge must call at least half of the known-correct answers "2" or "1"

SYSTEM = "You judge search results for a statistics and machine-learning Q&A assistant."
USER_TEMPLATE = """User question:
{question}

Candidate answer (from the Cross Validated thread titled "{title}"):
{text}

Does this candidate answer the user's question?
2 = yes: someone asking the question would get what they need from it
1 = partly: relevant and somewhat helpful, but does not fully answer it
0 = no: off-topic or not helpful

First write your reasoning in "reason" (one or two sentences), then give "label" (2, 1 or 0)."""

# Ollama structured output: the reply must be this JSON shape, label one of 0/1/2.
REPLY_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "label": {"type": "integer", "enum": [0, 1, 2]}},
    "required": ["reason", "label"],
}


# ----------------------------------------------------------------- pooling (pure)

def load_candidates(path=CANDIDATE_FILE):
    data = json.load(open(path, encoding="utf-8"))
    return {q["key"]: q for q in data["queries"]}


def build_pool(model_rows, candidates, cats=JUDGE_CATS, include_gold=True):
    """model_rows: {model: {key: row with 'top3' and 'category'}} ->
    sorted list of (key, answer_id) pairs to judge."""
    pool = set()
    for rows in model_rows.values():
        for key, r in rows.items():
            if r["category"] in cats:
                pool.update((key, a) for a in r["top3"])
    if include_gold:
        for key, q in candidates.items():
            if q["category"] in cats:
                in_pool = {c["answer_id"] for c in q["candidates"]}
                pool.update((key, a) for a in q["gold_answer_ids"] if a in in_pool)
    return sorted(pool)


def useful_at3(rows, gold, labels, cats=JUDGE_CATS):
    """-> (useful, strict, n, unjudged). Useful = a top-3 answer is gold or judged 2."""
    useful = strict = n = unjudged = 0
    for key, r in rows.items():
        if r["category"] not in cats:
            continue
        n += 1
        g = set(gold.get(key, []))
        is_strict = bool(set(r["top3"]) & g)
        strict += is_strict
        ok = is_strict
        for a in r["top3"]:
            lab = labels.get((key, a))
            if lab is None and a not in g:
                unjudged += 1
            if lab == 2:
                ok = True
        useful += ok
    return useful, strict, n, unjudged


def parse_label(content):
    try:
        obj = json.loads(content)
        lab = int(obj.get("label"))
        return (lab if lab in (0, 1, 2) else None), str(obj.get("reason", ""))[:300]
    except Exception:
        return None, f"unparseable: {content[:120]}"


# ----------------------------------------------------------------- io

def load_judgments(model=DEFAULT_MODEL):
    out = {}
    if JUDGMENTS.exists():
        for line in open(JUDGMENTS, encoding="utf-8"):
            j = json.loads(line)
            if j["judge_model"] == model and j["prompt_version"] == PROMPT_VERSION and j["label"] is not None:
                out[(j["key"], j["answer_id"])] = j["label"]
    return out


def load_run(run_dir):
    run_dir = Path(run_dir)
    rows = {}
    for f in sorted(run_dir.glob("*.json")):
        if f.name.startswith("summary"):
            continue
        d = json.load(open(f))
        rows[d["model"]] = d["rows"]
    return rows


def candidate_text(q, answer_id):
    for c in q["candidates"]:
        if c["answer_id"] == answer_id:
            return c["question_title"], c.get("display_text") or c["text"]
    return "", ""


def ask_ollama(model, question, title, text, timeout=180):
    import requests
    msg = USER_TEMPLATE.format(question=question, title=title, text=text[:MAX_CANDIDATE_CHARS])
    r = requests.post(OLLAMA_URL, timeout=timeout, json={
        "model": model, "stream": False, "format": REPLY_SCHEMA,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": MAX_REPLY_TOKENS},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}]})
    r.raise_for_status()
    return r.json()["message"]["content"]


# ----------------------------------------------------------------- commands

def attempted_pairs(model=DEFAULT_MODEL):
    """Pairs already tried with this model + prompt version, including ones that failed."""
    out = set()
    if JUDGMENTS.exists():
        for line in open(JUDGMENTS, encoding="utf-8"):
            j = json.loads(line)
            if j["judge_model"] == model and j["prompt_version"] == PROMPT_VERSION:
                out.add((j["key"], j["answer_id"]))
    return out


def judge_pairs(pairs, cands, model, every=25, ask=None):
    """Judge pairs not yet tried. A pair that fails (timeout, bad reply) is recorded with
    label None and skipped, so one bad pair can't block the run. Stops (returns 1) only after
    MAX_CONSECUTIVE_ERRORS failures in a row, i.e. Ollama is down."""
    ask = ask or ask_ollama
    done = attempted_pairs(model)
    todo = [p for p in pairs if p not in done]
    print(f"pairs: {len(pairs)}, already judged: {len(pairs)-len(todo)}, to judge: {len(todo)}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    errors = failed = 0
    with open(JUDGMENTS, "a", encoding="utf-8") as f:
        for i, (key, aid) in enumerate(todo, 1):
            q = cands[key]
            title, text = candidate_text(q, aid)
            try:
                label, reason = parse_label(ask(model, q["query"], title, text))
            except Exception as e:
                label, reason = None, f"error: {type(e).__name__}: {str(e)[:150]}"
            if label is None:
                errors += 1
                failed += 1
                print(f"  skipped {key}/{aid}: {reason[:120]}", flush=True)
            else:
                errors = 0
            f.write(json.dumps({"key": key, "answer_id": aid, "label": label, "reason": reason,
                                "judge_model": model, "prompt_version": PROMPT_VERSION,
                                "is_gold": aid in q["gold_answer_ids"]}, ensure_ascii=False) + "\n")
            f.flush()
            if errors >= MAX_CONSECUTIVE_ERRORS:
                print(f"\n{errors} failures in a row. Is Ollama running and is '{model}' pulled?")
                return 1
            if i % every == 0 or i == len(todo):
                rate = (time.time() - t0) / i
                print(f"  {i}/{len(todo)}  ~{rate:.1f}s/pair  ~{rate*(len(todo)-i)/60:.0f} min left", flush=True)
    if failed:
        print(f"{failed} pair(s) could not be judged; they count as unjudged in the score.")
    return 0


def gold_pairs(cands, cats=JUDGE_CATS):
    """Known-correct (key, answer_id) pairs whose gold answer is in the candidate pool."""
    out = []
    for key, q in sorted(cands.items()):
        if q["category"] in cats:
            in_pool = {c["answer_id"] for c in q["candidates"]}
            out += [(key, a) for a in q["gold_answer_ids"] if a in in_pool]
    return out


def calibration_rate(labels, pairs):
    """Share of known-correct pairs the judge called 2 or 1 (None if none judged)."""
    got = [labels[p] for p in pairs if labels.get(p) is not None]
    return (sum(x >= 1 for x in got) / len(got)) if got else None


def cmd_calibrate(args):
    """Sanity check BEFORE the long run: judge known-correct answers only."""
    cands = load_candidates()
    pairs = random.Random(args.seed).sample(gold_pairs(cands), min(args.n, len(gold_pairs(cands))))
    if judge_pairs(pairs, cands, args.model, every=10):
        return 1
    labels = load_judgments(args.model)
    rate = calibration_rate(labels, pairs)
    c = Counter(labels.get(p) for p in pairs)
    print(f"Known-correct answers: judged 2 = {c[2]}, 1 = {c[1]}, 0 = {c[0]}  (2 or 1: {rate:.0%})")
    if rate is None or rate < CALIBRATION_MIN:
        print(f"FAIL: below {CALIBRATION_MIN:.0%}. The judge is not working; do not run the full judging.")
        return 2
    print("PASS: the judge recognises correct answers. Run the full judging next.")
    return 0


def cmd_judge(args):
    cands = load_candidates()
    return judge_pairs(build_pool(load_run(args.run), cands), cands, args.model)


def cmd_score(args):
    cands = load_candidates()
    gold = {k: q["gold_answer_ids"] for k, q in cands.items()}
    labels = load_judgments(args.model)
    rows_by_model = load_run(args.run)
    lines = ["| Reranker | Strict Hit@3 | Useful@3 (gold or judged 'answers it') | Unjudged pairs |", "|---|---|---|---|"]
    for m, rows in rows_by_model.items():
        u, s, n, un = useful_at3(rows, gold, labels)
        lines.append(f"| {m} | {s}/{n} | {u}/{n} | {un} |")
    g = [l for (k, a), l in labels.items() if a in set(gold.get(k, []))]
    sanity = f"Judge sanity check: gold answers judged 'answers it' (2): {sum(x == 2 for x in g)}/{len(g)}; 'partly' (1): {sum(x == 1 for x in g)}"
    print("\n".join(lines)); print(sanity)
    out = Path(args.run) / "USEFUL.md"
    out.write_text(f"# Useful@3 on duplicates (judge: {args.model}, {PROMPT_VERSION})\n\n" + "\n".join(lines) + f"\n\n{sanity}\n", encoding="utf-8")
    print(f"saved {out}")
    return 0


def cmd_export_human(args):
    cands = load_candidates()
    js = [json.loads(l) for l in open(JUDGMENTS, encoding="utf-8")]
    js = [j for j in js if j["judge_model"] == args.model and j["prompt_version"] == PROMPT_VERSION and j["label"] is not None]
    rng = random.Random(args.seed)
    by_label = defaultdict(list)
    for j in js:
        by_label[j["label"]].append(j)
    per = args.n // 3
    sample = []
    for lab in (2, 1, 0):                       # balanced, so every kind of decision is checked
        sample += rng.sample(by_label[lab], min(per, len(by_label[lab])))
    rest = [j for j in js if j not in sample]
    sample += rng.sample(rest, min(args.n - len(sample), len(rest)))
    rng.shuffle(sample)
    with open(HUMAN_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["row", "key", "answer_id", "question", "thread_title", "candidate_text", "your_label (2/1/0)"])
        for i, j in enumerate(sample, 1):
            q = cands[j["key"]]
            title, text = candidate_text(q, j["answer_id"])
            w.writerow([i, j["key"], j["answer_id"], q["query"], title, text[:900], ""])
    print(f"Wrote {len(sample)} rows to {HUMAN_CSV.name}. Fill the last column with 2, 1 or 0 "
          f"WITHOUT looking at the judge's labels, then run: score-human")
    return 0


def agreement(pairs):
    """pairs: [(human, judge)] -> exact agreement, and agreement on 'answers it' (2) vs not."""
    n = len(pairs)
    exact = sum(h == j for h, j in pairs)
    binary = sum((h == 2) == (j == 2) for h, j in pairs)
    return {"n": n, "exact": exact, "binary": binary,
            "confusion": dict(Counter(f"human {h} / judge {j}" for h, j in pairs))}


def cmd_score_human(args):
    labels = load_judgments(args.model)
    pairs = []
    with open(HUMAN_CSV, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            h = row["your_label (2/1/0)"].strip()
            if h in ("0", "1", "2"):
                pairs.append((int(h), labels.get((row["key"], row["answer_id"]))))
    pairs = [p for p in pairs if p[1] is not None]
    if not pairs:
        print("No filled rows found."); return 1
    a = agreement(pairs)
    print(f"Judge vs human on {a['n']} pairs: exact agreement {a['exact']}/{a['n']}, "
          f"agreement on 'answers it' vs not {a['binary']}/{a['n']}")
    for k, v in sorted(a["confusion"].items()):
        print(f"  {k}: {v}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pooled LLM judging for the reranker bake-off.")
    ap.add_argument("command", choices=["calibrate", "judge", "score", "export-human", "score-human"])
    ap.add_argument("--run", help="bake-off results folder (judge/score)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=50, help="rows for export-human (calibrate uses 40 unless set)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.command in ("judge", "score") and not args.run:
        ap.error("--run is required")
    if args.command == "calibrate" and args.n == 50:
        args.n = 40
    return {"calibrate": cmd_calibrate, "judge": cmd_judge, "score": cmd_score, "export-human": cmd_export_human,
            "score-human": cmd_score_human}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
