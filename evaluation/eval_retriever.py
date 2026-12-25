"""
Retrieval evaluation.

DEFAULT MODE (app pipeline): every query goes through
backend.core.pipeline.retrieve_context() -- the exact function app.py calls,
with the app's settings (rewrite on, decomposition with the LLM, candidate
pool 10, rerank on the rewritten query). The numbers describe the deployed
app. LLM calls (rewrite, decompose) are cached on disk in
evaluation/cache/llm_cache.json, so re-runs are free and identical.

  python evaluation/eval_retriever.py                 # app pipeline
  python evaluation/eval_retriever.py --refresh-cache # ignore cached LLM calls
  python evaluation/eval_retriever.py --legacy ...    # old ablation path below

LEGACY MODE (--legacy): the old component-level path, kept for ablations:
query -> [optional rewrite] -> retrieval -> [optional rerank] -> ranked list
of answer_ids. Its settings differ from the app. Reference-based,
programmatic -- computes recall@k, precision@k, and MRR against the
gold_answer_ids already sitting in evaluation/golden_dataset.json.

Only cases that carry gold_answer_ids are evaluated (adversarial and
out_of_scope cases have no gold answer by design and are skipped -- they're
refusal tests, not retrieval tests).

Requires the corpus to already be embedded and uploaded to Qdrant
(embed_corpus.py -> upload_embeddings.py). Will not produce meaningful
results against an empty/partial collection.

Ablation flags, --legacy only (no re-embedding needed for any of these):
  --method dense|sparse|hybrid   which retrieval method to test (default hybrid)
  --no-rerank                    skip the cross-encoder rerank step
  --rewrite                      rewrite the query with Gemini before retrieval
                                  (default off -- tests the raw query, matching
                                  the "retriever in isolation" design)
  --pool N                       candidate pool size fetched before reranking
                                  (default 5x the largest k, mirrors production)
  --reranker-model NAME           swap the cross-encoder model
  --ks "3,5,10"                  which k values to report recall/precision@k for

Run with: python evaluation/eval_retriever.py [flags]
Each run is tagged with its config in both the printed summary and the
saved results filename, so multiple ablation runs don't overwrite each
other and are easy to line up side by side.
"""

import sys
import json
import time
import os
import argparse
from pathlib import Path
from collections import defaultdict

# Prevent PyTorch / OpenMP CPU execution deadlocks on Windows
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import torch
torch.set_num_threads(1)

# The app gives the LLM rewrite 4s before falling back to the raw query. The
# eval measures retrieval QUALITY, so it allows longer by default: otherwise
# scores depend on how busy Groq happened to be. Recorded in the run's meta;
# set REWRITE_TIMEOUT_SECONDS yourself to reproduce the app's deadline.
os.environ.setdefault("REWRITE_TIMEOUT_SECONDS", "30")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.vector_store import VectorDBManager
from backend.core.reranker import ReRanker
from backend.core import reranker as reranker_module
from backend.core import vector_store as vector_store_module
from backend.core.llm_service import build_search_query, decompose_query
from backend.core import pipeline

GOLDEN_JSON_PATH = PROJECT_ROOT / "evaluation" / "golden_dataset.json"
POSTS_JSONL_PATH = PROJECT_ROOT / "data" / "processed" / "posts.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

from backend.core.embeddings import MODEL_NAME as EMBEDDING_MODEL_NAME
from backend.core.vector_store import sparse_generator as _sparse_generator


def sparse_generator_for_meta():
    """Records WHICH sparse implementation produced the query vectors. A silent
    swap here (hashed TF vs BM25) changes results without changing any config."""
    return _sparse_generator


DEFAULT_TOP_KS = [3, 5, 10]
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def parse_args():
    parser = argparse.ArgumentParser(description="Retriever ablation eval.")
    parser.add_argument("--method", choices=["dense", "sparse", "hybrid"], default="hybrid",
                         help="Retrieval method to test (default: hybrid).")
    parser.add_argument("--no-rerank", action="store_true",
                         help="Skip the cross-encoder rerank step; rank by raw retrieval order.")
    parser.add_argument("--rewrite", action="store_true",
                         help="Rewrite the query with Gemini before retrieval (default: off, raw query).")
    parser.add_argument("--pool", type=int, default=None,
                         help="Candidate pool size fetched before reranking (default: 5x max k).")
    parser.add_argument("--reranker-model", type=str, default=DEFAULT_RERANKER_MODEL,
                         help=f"Cross-encoder model name (default: {DEFAULT_RERANKER_MODEL}).")
    parser.add_argument("--ks", type=str, default="3,5,10",
                         help="Comma-separated k values to report recall/precision@k for (default: 3,5,10).")
    parser.add_argument("--local", action="store_true",
                         help="Force the local on-disk Qdrant index instead of Qdrant Cloud, regardless "
                              "of what's in .env. Use this instead of blanking QDRANT_URL/QDRANT_API_KEY "
                              "in the shell -- that trick doesn't reliably work on Windows (PowerShell's "
                              "$env:VAR=\"\" deletes the variable rather than blanking it, so .env silently "
                              "refills it). Requires evaluation/load_local_qdrant.py to have been run first.")
    parser.add_argument("--collection", type=str, default=None,
                        help="Qdrant collection to evaluate. Overrides $QDRANT_COLLECTION, "
                             "which in turn overrides the app default. Recorded in the "
                             "results sidecar so a run can always be traced to its index.")
    parser.add_argument("--golden", type=str, default=None,
                        help="Golden dataset JSON. Defaults to golden_dataset.json (v1). "
                             "v2 labels are retrieval-derived and inflate scores -- see "
                             "DIAGNOSIS.md before using them.")
    parser.add_argument("--category", type=str, default=None,
                         help="Filter evaluation cases to a specific category (e.g. multi_turn).")
    parser.add_argument("--decompose", action="store_true",
                         help="Enable multi-query decomposition for comparative/multi-hop queries.")
    parser.add_argument("--legacy", action="store_true",
                        help="Use the old ablation path instead of the app's pipeline. "
                             "Required for --method/--no-rerank/--rewrite/--decompose/--reranker-model.")
    parser.add_argument("--refresh-cache", action="store_true",
                        help="App mode: ignore cached LLM rewrites/decompositions and re-fetch them.")
    parser.add_argument("--no-cache", action="store_true",
                        help="App mode: don't read or write the LLM cache at all.")
    args = parser.parse_args()

    if not args.legacy:
        ablation = []
        if args.method != "hybrid": ablation.append("--method")
        if args.no_rerank: ablation.append("--no-rerank")
        if args.rewrite: ablation.append("--rewrite")
        if args.decompose: ablation.append("--decompose")
        if args.reranker_model != DEFAULT_RERANKER_MODEL: ablation.append("--reranker-model")
        if ablation:
            parser.error(f"{', '.join(ablation)}: only works with --legacy. App mode always "
                         f"runs the app's own pipeline settings.")
    return args


def config_tag(args, top_ks, pool) -> str:
    """Short identifier for this run's config, used in filenames/summary
    headers so ablation runs are distinguishable at a glance."""
    if not args.legacy:
        return f"app_pool{pool}"
    parts = [args.method]
    parts.append("norerank" if args.no_rerank else "rerank")
    parts.append("rewrite" if args.rewrite else "raw")
    if getattr(args, "decompose", False):
        parts.append("decompose")
    parts.append(f"pool{pool}")
    if not args.no_rerank and args.reranker_model != DEFAULT_RERANKER_MODEL:
        parts.append(args.reranker_model.split("/")[-1])
    return "_".join(parts)


def load_cases(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        print(f"Error: {path.resolve()} is missing or empty. "
              f"Run backend/scripts/build_golden_dataset.py first.")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def gold_question_ids(cases) -> dict:
    """Maps every gold answer_id in the eval set to its question_id, by
    streaming posts.jsonl once.

    Needed for question-level recall (see evaluate()). A manual audit of 32
    cases found that ~70% of apparent retrieval "misses" were the retriever
    returning a *different answer to the same question*, or a different
    thread on the same topic -- the single hand-picked gold answer_id in
    golden_dataset.json understates real retrieval quality. Answer-level
    recall stays the strict headline metric; this adds the thread-level one
    beside it rather than replacing it.
    """
    needed = {int(a) for c in cases for a in c.get("gold_answer_ids", [])}
    lookup, remaining = {}, set(needed)
    if not remaining or not POSTS_JSONL_PATH.exists():
        if not POSTS_JSONL_PATH.exists():
            print(f"Warning: {POSTS_JSONL_PATH.name} not found -- question-level "
                  f"recall will be reported as 0. Answer-level metrics are unaffected.")
        return lookup
    with open(POSTS_JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not remaining:
                break
            post = json.loads(line)
            aid = post["answer_id"]
            if aid in remaining:
                lookup[str(aid)] = str(post["question_id"])
                remaining.discard(aid)
    if remaining:
        print(f"Warning: {len(remaining)} gold answer_ids not found in "
              f"{POSTS_JSONL_PATH.name}; their question-level recall will read 0.")
    return lookup


def queries_for_case(case: dict):
    """Returns a list of (query_text, sub_label) pairs to evaluate for this
    case. Paraphrase groups test every variant separately (so we can see if
    retrieval is consistent across rewordings of the same intent); everything
    else contributes a single query."""
    if case["category"] == "paraphrase_group":
        return [(v, f"variant_{i}") for i, v in enumerate(case.get("variants", []))]
    if "query" in case:
        return [(case["query"], None)]
    return []


def retrieve(db_manager, method: str, query: str, pool: int, use_decompose: bool = False):
    if use_decompose:
        decomposed = decompose_query(query)
        if len(decomposed) > 1:
            return db_manager.search_multi_query(decomposed, n_results=pool)
    if method == "dense":
        return db_manager.search(query, n_results=pool)
    if method == "sparse":
        return db_manager.search_sparse(query, n_results=pool)
    return db_manager.search_hybrid(query, n_results=pool)


def ranked_answer_ids(db_manager, reranker, method: str, query: str, pool: int, use_rerank: bool, use_decompose: bool = False, original_query: str = None):
    """Runs the retrieval path (method -> optional cross-encoder rerank) and
    returns a de-duplicated, rank-ordered list of answer_ids as strings."""
    hits = retrieve(db_manager, method, query, pool, use_decompose=use_decompose)
    if not hits:
        return [], []

    if use_rerank:
        ordered = reranker.rerank(original_query or query, hits, top_k=len(hits))
    else:
        ordered = hits  # raw retrieval order (already ranked by the method's own scoring)

    ranked_ids, ranked_qids = [], []
    seen = set()
    for chunk in ordered:
        meta = chunk["metadata"]
        aid = str(meta.get("answer_id"))
        if aid and aid not in seen:
            seen.add(aid)
            ranked_ids.append(aid)
            # Parallel list, same rank order: ranked_qids[i] is the thread
            # ranked_ids[i] belongs to. Used for question-level recall.
            ranked_qids.append(str(meta.get("question_id")))
    return ranked_ids, ranked_qids


def answer_ids_from_chunks(chunks):
    """De-duplicated, rank-ordered (answer_ids, question_ids) as strings."""
    ranked_ids, ranked_qids, seen = [], [], set()
    for chunk in chunks:
        meta = chunk["metadata"]
        aid = str(meta.get("answer_id"))
        if aid and aid not in seen:
            seen.add(aid)
            ranked_ids.append(aid)
            ranked_qids.append(str(meta.get("question_id")))
    return ranked_ids, ranked_qids


def app_pipeline_ranking(db_manager, reranker, llm_service, decompose_fn,
                         query: str, chat_history, pool: int):
    """Runs the app's retrieval exactly as app.py does (retrieve_context),
    but asks for the full reranked list so Recall@10 can be scored."""
    result = pipeline.retrieve_context(
        query, chat_history, None,
        vector_db=db_manager, reranker=reranker, llm_service=llm_service,
        candidate_k=pool, rank_depth=pool, decompose_fn=decompose_fn,
    )
    ranked, ranked_qids = answer_ids_from_chunks(result.ranked)
    app_ids, app_qids = answer_ids_from_chunks(result.chunks)
    return result, ranked, ranked_qids, app_ids, app_qids


def git_commit() -> str:
    try:
        import subprocess
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "backend", "app.py"],
                               cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def reciprocal_rank(ranked_ids, gold_ids: set) -> float:
    for rank, aid in enumerate(ranked_ids, start=1):
        if aid in gold_ids:
            return 1.0 / rank
    return 0.0


def evaluate():
    args = parse_args()
    top_ks = [int(k.strip()) for k in args.ks.split(",") if k.strip()]
    if args.legacy:
        pool = args.pool or max(top_ks) * 5
    else:
        pool = args.pool or pipeline.CANDIDATE_K
        if pool != pipeline.CANDIDATE_K:
            print(f"NOTE: --pool {pool} differs from the app's candidate pool "
                  f"({pipeline.CANDIDATE_K}); results won't match the deployed app.")
    if max(top_ks) > pool:
        print(f"NOTE: k={max(top_ks)} > pool={pool}; recall@{max(top_ks)} can't exceed what the pool holds.")
    tag = config_tag(args, top_ks, pool)

    golden_path = Path(args.golden) if args.golden else GOLDEN_JSON_PATH
    if not golden_path.is_absolute():
        golden_path = PROJECT_ROOT / golden_path
    cases = load_cases(golden_path)
    if cases is None:
        return 1

    evaluable = [c for c in cases if c.get("gold_answer_ids")]
    if args.category:
        evaluable = [c for c in evaluable if c.get("category") == args.category]
    skipped = len(cases) - len(evaluable)
    if args.legacy:
        print(f"Config [LEGACY]: method={args.method} rerank={not args.no_rerank} "
              f"rewrite={args.rewrite} pool={pool} ks={top_ks}"
              + (f" reranker_model={args.reranker_model}" if not args.no_rerank else ""))
    else:
        print(f"Config [APP PIPELINE]: retrieve_context() pool={pool} ks={top_ks} "
              f"rewrite_mode={pipeline.rewrite_mode()} "
              f"query_instruction={vector_store_module.VectorDBManager.query_instruction_mode()} "
              f"rewrite_timeout={os.environ['REWRITE_TIMEOUT_SECONDS']}s")
    print(f"Golden set: {golden_path.name}")
    print(f"Loaded {len(cases)} cases ({len(evaluable)} evaluable, "
          f"{skipped} skipped -- no gold_answer_ids, e.g. adversarial/out_of_scope).")

    print("Mapping gold answer_ids to their question_ids (for question-level recall)...")
    gold_qid_lookup = gold_question_ids(evaluable)

    print(f"Connecting to Qdrant ({'local' if args.local else 'cloud/.env'})...")
    db_manager = VectorDBManager(force_local=args.local,
                                 collection_name=args.collection)
    db_manager.collection  # one-time init

    # Fail loudly here rather than producing a clean-looking run against the wrong
    # or empty index. Three separate bad numbers in this project's history came
    # from a run that completed normally while measuring something other than
    # what the operator believed (fake judge, contaminated labels, ignored
    # $QDRANT_COLLECTION) -- so state the index and its size before doing work.
    try:
        point_count = db_manager.client.count(db_manager.collection_name).count
    except Exception as e:
        print(f"FATAL: cannot read collection '{db_manager.collection_name}': {e}")
        return 1
    if point_count == 0:
        print(f"FATAL: collection '{db_manager.collection_name}' is empty.")
        return 1
    print(f"Index: {db_manager.collection_name}  ({point_count:,} points)")

    reranker = None
    if not args.no_rerank:
        print(f"Loading reranker ({args.reranker_model})...")
        reranker = ReRanker(model_name=args.reranker_model)

    llm_service = None
    if args.rewrite:
        print("Loading LLMService for query rewriting (Local/HF/GitHub/OpenRouter/Gemini)...")
        from backend.core.llm_service import LLMService
        llm_service = LLMService()

    cache = None
    app_llm, app_decompose = None, None
    if not args.legacy:
        from backend.core.llm_service import LLMService
        from evaluation.llm_cache import LLMCache, CachedRewriteLLM, cached_decompose
        if reranker is None:
            reranker = ReRanker()
        base_llm = LLMService()
        if args.no_cache:
            app_llm, app_decompose = base_llm, None
            print("LLM cache: OFF")
        else:
            cache = LLMCache(refresh=args.refresh_cache)
            app_llm = CachedRewriteLLM(base_llm, cache)
            app_decompose = cached_decompose(cache)
            print(f"LLM cache: {cache.path.name} ({len(cache.data)} entries"
                  f"{', refreshing' if args.refresh_cache else ''})")
    rewrite_unchanged = 0
    rewrite_used_count = 0
    app_refusals = 0
    rerank_sources = defaultdict(int)

    # Per-query-instance results, tagged with category for breakdown.
    rows = []

    # Retrieval-failure tracking. vector_store catches transport errors and
    # returns [], so a dropped network connection silently scores every affected
    # query as a miss and the run still prints a clean summary. That has now
    # produced a plausible-but-wrong number three times in this project (fallback
    # judge, ignored $QDRANT_COLLECTION, mid-run socket failure), so a run that
    # cannot reach the index must die rather than report.
    MAX_CONSECUTIVE_FAILURES = 10
    MAX_FAILURE_RATE = 0.02
    retrieval_failures = 0
    consecutive_failures = 0

    # Flatten cases into single query instances for accurate progress tracking
    query_instances = []
    for case in evaluable:
        for query_text, sub_label in queries_for_case(case):
            query_instances.append((case, query_text, sub_label))

    try:
        from tqdm import tqdm
        pbar = tqdm(query_instances, desc="Evaluating retriever queries")
    except ImportError:
        print("tqdm not installed. Running without progress bar...")
        pbar = query_instances

    for case, query_text, sub_label in pbar:
        gold_ids = set(case["gold_answer_ids"])
        negative_ids = set(case.get("negative_answer_ids", []))
        gold_qids = {gold_qid_lookup[a] for a in gold_ids if a in gold_qid_lookup}
        search_query = query_text
        rewritten_query = None
        extra = {}
        if not args.legacy:
            t0 = time.perf_counter()
            result, ranked, ranked_qids, app_ids, app_qids = app_pipeline_ranking(
                db_manager, reranker, app_llm, app_decompose,
                query_text, case.get("chat_history"), pool)
            retrieval_ms = (time.perf_counter() - t0) * 1000
            search_query = result.search_query
            rewritten_query = result.rewritten_query
            if result.rewrite_used:
                rewrite_used_count += 1
                if rewritten_query.strip() == query_text.strip():
                    rewrite_unchanged += 1
            if not result.chunks:
                app_refusals += 1
            # Which reranker actually scored this query. Jina silently falls
            # back to the local cross-encoder on errors, so the run config
            # alone doesn't say which one produced the numbers.
            rerank_source = (result.ranked[0].get("rerank_source", "none")
                             if result.ranked else "none")
            rerank_sources[rerank_source] += 1
            extra = {
                "rerank_source": rerank_source,
                "rewrite_used": result.rewrite_used,
                "rewritten_query": rewritten_query,
                "rerank_query": result.rerank_query,
                "sub_queries": result.sub_queries,
                # What the app would actually hand the LLM (top 3 after the
                # relevance floor). Empty = the app refuses.
                "app_context_ids": app_ids,
                "app_refused": not result.chunks,
                "gold_in_app_context": bool(gold_ids & set(app_ids)),
                # Thread-level: ANY answer to the gold question reached the
                # LLM. Reported separately, never mixed into Recall@k.
                "gold_thread_in_app_context": bool(gold_qids & set(app_qids)),
                # Rewrite + search + rerank + floor. Includes LLM time only
                # on cache misses. Eval pins torch to 1 thread, so absolute
                # values are pessimistic; compare runs, not to production.
                "retrieval_ms": round(retrieval_ms, 1),
            }
            if cache is not None and len(rows) % 20 == 0:
                cache.save()   # don't lose paid-for LLM calls if the run dies
        elif llm_service is not None:
            try:
                # chat_history matters: multi_turn queries are follow-ups whose
                # topic lives entirely in the pronoun ("prevent it", "test for
                # it"). Without the history the rewriter is asked to resolve a
                # referent it was never shown, so those cases could never pass.
                rewritten_query = llm_service.rewrite_query(query_text, case.get("chat_history"))
                search_query = rewritten_query
            except Exception as e:
                print(f"  [{case['query_id']}] rewrite failed ({e}); using raw query")
        
        if args.legacy:
            # Apply standalone search query construction (concat fallback if rewriter did nothing)
            search_query = build_search_query(query_text, case.get("chat_history"), rewritten_query)
            ranked, ranked_qids = ranked_answer_ids(
                db_manager, reranker, args.method, search_query, pool, not args.no_rerank,
                use_decompose=args.decompose, original_query=query_text
            )

        # An empty result against a 100k+ point index means the search did not
        # run, not that nothing matched.
        if not ranked:
            retrieval_failures += 1
            consecutive_failures += 1
            if consecutive_failures == 1:
                print(f"\n  WARNING: retrieval returned nothing for "
                      f"[{case['query_id']}] '{query_text[:60]}' -- check the "
                      f"connection to {db_manager.collection_name}.")
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                print(f"\nABORTING: {consecutive_failures} consecutive retrieval "
                      f"failures. The index is unreachable; any summary printed now "
                      f"would score these as misses and be wrong. Nothing saved.")
                return 1
            if retrieval_failures > max(5, MAX_FAILURE_RATE * len(query_instances)):
                print(f"\nABORTING: {retrieval_failures} retrieval failures out of "
                      f"{len(query_instances)} query instances (> "
                      f"{MAX_FAILURE_RATE:.0%}). Results would be contaminated. "
                      f"Nothing saved.")
                return 1
        else:
            consecutive_failures = 0
        row = {
            "query_id": case["query_id"],
            "sub_label": sub_label,
            "category": case["category"],
            "query": query_text,
            "search_query": search_query,
            "mrr": reciprocal_rank(ranked, gold_ids),
            "hit_at": {},
            "hit_q_at": {},
            "precision_at": {},
            # Saved so follow-up analysis (which posts actually came back, and
            # were they reasonable?) does not require re-running the whole eval.
            "ranked_top10": ranked[:10],
            "ranked_top10_qids": ranked_qids[:10],
            **extra,
        }
        for k in top_ks:
            top_k_ids = set(ranked[:k])
            row["hit_at"][k] = bool(gold_ids & top_k_ids)
            row["hit_q_at"][k] = bool(gold_qids & set(ranked_qids[:k]))
            row["precision_at"][k] = len(gold_ids & top_k_ids) / k
        if negative_ids:
            row["distractor_in_top_k"] = {
                k: bool(negative_ids & set(ranked[:k])) for k in top_ks
            }
        rows.append(row)

    if not rows:
        print("No evaluable query instances produced results -- nothing to report.")
        return 1

    if retrieval_failures:
        print(f"\n!! {retrieval_failures} of {len(query_instances)} query instances "
              f"returned nothing and were scored as misses. Treat every number below "
              f"as a LOWER BOUND, and see retrieval_failures in the .meta.json.")

    if cache is not None:
        cache.save()

    meta = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": "legacy" if args.legacy else "app_pipeline",
        "git_commit": git_commit(),
        "retrieval_failures": retrieval_failures,
        "clean_run": retrieval_failures == 0,
        "collection": db_manager.collection_name,
        "collection_points": point_count,
        "golden_set": golden_path.name,
        "n_cases": len(cases),
        "n_evaluable": len(evaluable),
        "n_query_instances": len(rows),
        "category_filter": args.category,
        "method": args.method,
        "rerank": not args.no_rerank,
        "reranker_model": None if args.no_rerank else args.reranker_model,
        "rewrite": args.rewrite,
        "decompose": bool(getattr(args, "decompose", False)),
        "pool": pool,
        "top_ks": top_ks,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "sparse_generator": type(sparse_generator_for_meta()).__name__,
        "local_index": bool(args.local),
    }
    if not args.legacy:
        meta.update({
            "rerank": True,
            "rewrite": True,
            "rewrite_mode": pipeline.rewrite_mode(),
            "query_instruction": vector_store_module.VectorDBManager.query_instruction_mode(),
            "rewrite_used": rewrite_used_count,
            "decompose": True,
            "reranker_model": DEFAULT_RERANKER_MODEL,
            "reranker_backend": reranker_module.ReRanker.backend(),
            "top_k_to_llm": pipeline.TOP_K,
            "rewrite_timeout_s": float(os.environ["REWRITE_TIMEOUT_SECONDS"]),
            "rewrite_prompt_variant": getattr(base_llm, "rewrite_variant", None),
            "answer_model": getattr(base_llm, "model_name", None),
            "rewrite_unchanged": rewrite_unchanged,
            "app_refusals": app_refusals,
            "rerank_sources": dict(rerank_sources),
            "torch_threads": 1,
            "llm_cache": None if cache is None else {
                "file": cache.path.name, "hits": cache.hits, "misses": cache.misses},
        })
    print_summary(rows, top_ks, tag)
    save_results(rows, tag, meta)
    return 0


def print_summary(rows, top_ks, tag):
    def agg(subset):
        n = len(subset)
        out = {"n": n, "mrr": sum(r["mrr"] for r in subset) / n}
        for k in top_ks:
            out[f"recall@{k}"] = sum(1 for r in subset if r["hit_at"][k]) / n
            out[f"qrecall@{k}"] = sum(1 for r in subset if r.get("hit_q_at", {}).get(k)) / n
            out[f"precision@{k}"] = sum(r["precision_at"][k] for r in subset) / n
        return out

    print(f"\n=== OVERALL [{tag}] ===")
    overall = agg(rows)
    print(f"  n={overall['n']}  MRR={overall['mrr']:.3f}")
    for k in top_ks:
        print(f"  recall@{k}={overall[f'recall@{k}']:.3f}  "
              f"qrecall@{k}={overall[f'qrecall@{k}']:.3f}  "
              f"precision@{k}={overall[f'precision@{k}']:.3f}")
    print("  (qrecall = gold answer's THREAD retrieved, vs recall = that exact answer)")
    app_rows = [r for r in rows if "app_refused" in r]
    if app_rows:
        n = len(app_rows)
        gold_ctx = sum(1 for r in app_rows if r["gold_in_app_context"])
        refused = sum(1 for r in app_rows if r["app_refused"])
        print(f"  gold in the app's LLM context (top 3 after floor): {gold_ctx}/{n} = {gold_ctx/n:.3f}")
        thread_ctx = sum(1 for r in app_rows if r.get("gold_thread_in_app_context"))
        print(f"  gold THREAD in the app's LLM context (any answer):  {thread_ctx}/{n} = {thread_ctx/n:.3f}")
        print(f"  app refused (nothing cleared the floor):           {refused}/{n} = {refused/n:.3f}")
        ms = sorted(r["retrieval_ms"] for r in app_rows if "retrieval_ms" in r)
        if ms:
            p = lambda q: ms[min(len(ms) - 1, int(q * len(ms)))]
            print(f"  retrieval latency: p50={p(0.5):.0f}ms  p95={p(0.95):.0f}ms  "
                  f"mean={sum(ms)/len(ms):.0f}ms  (eval pins torch to 1 thread)")
        src = defaultdict(int)
        for r in app_rows:
            src[r.get("rerank_source", "unknown")] += 1
        print(f"  reranker used per query: {dict(src)}")

    print("\n=== BY CATEGORY ===")
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    for cat in sorted(by_cat):
        stats = agg(by_cat[cat])
        recall_str = "  ".join(
            f"r@{k}={stats[f'recall@{k}']:.2f}/q{stats[f'qrecall@{k}']:.2f}" for k in top_ks
        )
        print(f"  {cat:20s} n={stats['n']:3d}  MRR={stats['mrr']:.3f}  {recall_str}")

    negation_rows = [r for r in rows if "distractor_in_top_k" in r]
    if negation_rows:
        print("\n=== NEGATION DISTRACTOR CHECK (diagnostic, not a headline metric) ===")
        print("  Fraction of negation queries where the excluded-topic post still shows up:")
        for k in top_ks:
            rate = sum(1 for r in negation_rows if r["distractor_in_top_k"][k]) / len(negation_rows)
            print(f"    distractor present in top_{k}: {rate:.2f} ({len(negation_rows)} cases)")


def save_results(rows, tag, meta=None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"retriever_eval_{tag}_{timestamp}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    # Provenance goes in a sidecar rather than wrapping the rows in a dict, so
    # every existing consumer (rescore_pooled, build_judgment_pool, generate_report,
    # dataset_triage) keeps reading a plain list. Sidecar name mirrors the results
    # file, so the pair never separates.
    if meta is not None:
        meta_path = out_path.with_suffix(".meta.json")
        meta = {**meta, "results_file": out_path.name}
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"Saved run provenance to {meta_path.name}")
        print(f"  index={meta['collection']} ({meta['collection_points']:,} points)  "
              f"golden={meta['golden_set']}  pool={meta['pool']}")
    print(f"\nSaved per-query results to {out_path.resolve()}")
    print("(Filename is tagged with this run's config -- compare across ablation runs by "
          "diffing the recall@k/MRR summaries printed above, or load multiple result files "
          "and aggregate them yourself for a README table.)")


if __name__ == "__main__":
    sys.exit(evaluate())
