"""
Saves the candidate pool for every benchmark query, ONCE, so rerankers can be
compared on identical inputs (evaluation/reranker_bakeoff.py).

For each query this runs the app's own retrieve_context() -- conditional
rewrite, decomposition, hybrid search, pool 20 -- but with a pass-through
reranker, so the saved list is the search order BEFORE any reranking.
Rewrites/decompositions come from the eval's LLM cache, so a re-run makes
almost no Groq calls.

Unlike eval_retriever.py, cases WITHOUT gold answers (out_of_scope,
adversarial) are kept too: the bake-off uses them to test refusals.

Run:  uv run python evaluation/save_candidates.py
      (defaults: golden_duplicates.json + golden_dataset.json, pool 20)
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("REWRITE_TIMEOUT_SECONDS", "30")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.core import pipeline                                   # noqa: E402
from backend.core.vector_store import VectorDBManager               # noqa: E402

OUT_DIR = PROJECT_ROOT / "evaluation" / "cache"
DEFAULT_GOLDEN = ["evaluation/golden_duplicates.json", "evaluation/golden_dataset.json"]


class PassThroughReranker:
    """Keeps search order and adds no scores (the relevance floor keeps
    unscored chunks), so retrieve_context returns the raw candidate pool."""
    def rerank(self, query, chunks, top_k=3):
        return list(chunks)[:top_k]


def queries_for_case(case):
    if case.get("category") == "paraphrase_group":
        return [(v, f"variant_{i}") for i, v in enumerate(case.get("variants", []))]
    return [(case["query"], None)] if case.get("query") else []


def candidate_record(chunk):
    meta = chunk.get("metadata", {})
    return {
        "answer_id": str(meta.get("answer_id")),
        "question_id": str(meta.get("question_id")),
        "question_title": meta.get("question_title", ""),
        "text": chunk.get("text", ""),                     # what rerankers score
        "display_text": meta.get("display_text", chunk.get("text", "")),  # what the LLM gets
    }


def build_records(cases, golden_name, retrieve):
    """retrieve(query, history) -> RetrievalResult. Separated for testing."""
    out = []
    for case in cases:
        for query, sub in queries_for_case(case):
            res = retrieve(query, case.get("chat_history"))
            out.append({
                "key": case["query_id"] + (f"#{sub}" if sub else ""),
                "query_id": case["query_id"],
                "sub_label": sub,
                "golden": golden_name,
                "category": case.get("category"),
                "query": query,
                "rerank_query": res.rerank_query,
                "gold_answer_ids": [str(g) for g in case.get("gold_answer_ids", [])],
                "candidates": [candidate_record(c) for c in res.ranked],
            })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Save candidate pools for the reranker bake-off.")
    ap.add_argument("--golden", nargs="+", default=DEFAULT_GOLDEN)
    ap.add_argument("--pool", type=int, default=pipeline.CANDIDATE_K)
    args = ap.parse_args(argv)

    # The pass-through reranker adds no scores, so the relevance floor logs
    # "chunk has no rerank_score -- keeping (fail open)" for every chunk.
    # Expected here; silence it so the real output stays readable.
    logging.getLogger("backend.core.guardrails").setLevel(logging.ERROR)

    from backend.core.llm_service import LLMService
    from evaluation.llm_cache import LLMCache, CachedRewriteLLM, cached_decompose
    cache = LLMCache()
    llm = CachedRewriteLLM(LLMService(), cache)
    decompose = cached_decompose(cache)
    db = VectorDBManager()
    db.collection
    reranker = PassThroughReranker()

    def retrieve(query, history):
        return pipeline.retrieve_context(
            query, history, None, vector_db=db, reranker=reranker, llm_service=llm,
            candidate_k=args.pool, rank_depth=args.pool, decompose_fn=decompose)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for g in args.golden:
        path = PROJECT_ROOT / g
        cases = json.load(open(path, encoding="utf-8"))
        print(f"{path.name}: {len(cases)} cases...", flush=True)
        t0 = time.time()
        records = build_records(cases, path.stem, retrieve)
        empty = sum(1 for r in records if not r["candidates"])
        out = OUT_DIR / f"candidates_{path.stem}_pool{args.pool}.json"
        meta = {"pool": args.pool, "rewrite_mode": pipeline.rewrite_mode(),
                "query_instruction": VectorDBManager.query_instruction_mode(),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_queries": len(records),
                "empty_pools": empty}
        json.dump({"meta": meta, "queries": records}, open(out, "w", encoding="utf-8"), ensure_ascii=False)
        cache.save()
        print(f"  -> {out.name}: {len(records)} queries, {empty} empty pools, {time.time()-t0:.0f}s")
        if empty:
            print("  WARNING: empty pools usually mean Qdrant was unreachable for those queries.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
