"""
Retrieval stage of the RAG pipeline: rewrite -> search -> rerank -> floor.

Lives outside app.py so it can be tested without Gradio or model loading, and
so the evaluation scripts can call the exact same code the app runs (Stage 3:
one shared pipeline).
"""
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from backend.core import guardrails
from backend.core.llm_service import build_search_query, decompose_query

logger = logging.getLogger(__name__)

ALL_TOPICS = "🔍 All Topics"
# Candidates fetched before reranking. Raised from 10 to 20 on 2026-12-25:
# on the `standard` slice (conditional rewrite, local cross-encoder) Recall@10
# went 87 -> 95/100 and gold-in-LLM-context 83 -> 90/100. Cost: the eval's
# per-query time rose from ~1.9s to ~3.2s (single-thread torch; the app uses
# all cores, so its real cost is lower -- measure it in the app).
CANDIDATE_K = 20
TOP_K = 3          # chunks passed to the LLM


@dataclass
class RetrievalResult:
    rewritten_query: str
    search_query: str
    rerank_query: str
    sub_queries: List[str]
    rewrite_used: bool = False
    # Reranked list BEFORE the relevance floor, `rank_depth` long. The eval
    # scores Recall@k / MRR on this.
    ranked: List[Dict[str, Any]] = field(default_factory=list)
    # What the app actually sends to the LLM: top_k of `ranked`, after the
    # relevance floor. Empty means the app refuses without calling the LLM.
    chunks: List[Dict[str, Any]] = field(default_factory=list)


# Queries that state an exclusion. The negation-aware rewrite prompt is the
# only thing that handles these, so they are always rewritten.
_NEGATION_RE = re.compile(
    r"\b(without|excluding|exclude|other than|not using|except|instead of|"
    r"alternatives? to|apart from|besides|"
    r"(do|does|did)\s+not\s+(use|require|need|rely|involve|assume)|"
    r"(doesn't|don't|didn't)\s+(use|require|need|rely|involve|assume))\b",
    re.IGNORECASE,
)


def rewrite_mode() -> str:
    """'conditional' (default) or 'always'. Read per call so the eval can
    compare both modes with REWRITE_MODE=always."""
    mode = os.getenv("REWRITE_MODE", "conditional").strip().lower()
    return mode if mode in ("conditional", "always") else "conditional"


def needs_query_rewrite(query: str, chat_history: list) -> bool:
    """Should the LLM rewrite this query before search?

    Rewrite only when it can help:
      - there is chat history: follow-ups ("how do I prevent it?") need their
        topic resolved from earlier turns;
      - the query states an exclusion ("without", "other than", ...): the
        negation-aware rewrite prompt is what handles these.
    Otherwise search with the user's own words. In the 2026-12-21 eval,
    rewriting standalone queries changed their wording and cost 10 of 100
    `standard` hits (e.g. "ML for Bernoulli trials" -> "Machine learning
    methods for Bernoulli trials"). It also saves one LLM call per query.

    Trade-off: typos in standalone queries are no longer normalised.
    """
    if rewrite_mode() == "always":
        return True
    if chat_history:
        return True
    return bool(_NEGATION_RE.search(query or ""))


def retrieve_context(
    user_message: str,
    chat_history: Optional[List[Dict[str, str]]],
    selected_doc: Optional[str],
    *,
    vector_db,
    reranker,
    llm_service,
    candidate_k: int = CANDIDATE_K,
    top_k: int = TOP_K,
    rank_depth: Optional[int] = None,
    rewrite_fn: Optional[Callable] = None,
    decompose_fn: Optional[Callable] = None,
) -> RetrievalResult:
    """
    rank_depth:   how many reranked results to return in `ranked` (default
                  top_k). The eval sets it to candidate_k to score Recall@10.
                  It never changes `chunks`, which is always what the app uses.
    rewrite_fn / decompose_fn: replacements for the rewrite and decomposition
                  steps, e.g. disk-cached versions in the eval. Default: the
                  same functions the app uses.
    """
    chat_history = chat_history or []
    rank_depth = max(rank_depth or top_k, top_k)
    rewrite_fn = rewrite_fn or guardrails.safe_rewrite_query
    decompose_fn = decompose_fn or decompose_query

    # 1. Rewrite into a standalone query (deadline + sanity check inside).
    rewrite_used = needs_query_rewrite(user_message, chat_history)
    if rewrite_used:
        rewritten_query = rewrite_fn(llm_service, user_message, chat_history)
    else:
        rewritten_query = user_message

    # 2. Search query: the rewrite, or history-padded raw query if the
    #    rewriter changed nothing (see build_search_query).
    search_query = build_search_query(user_message, chat_history, rewritten_query)
    sub_queries = decompose_fn(search_query, llm_service=llm_service)

    filter_source = None if selected_doc in (ALL_TOPICS, None) else selected_doc

    # 3. Hybrid search (multi-query when decomposed).
    if len(sub_queries) > 1:
        candidates = vector_db.search_multi_query(
            queries=sub_queries, n_results=candidate_k, source_file=filter_source)
    else:
        candidates = vector_db.search_hybrid(
            query=search_query, n_results=candidate_k, source_file=filter_source)

    # 4. Rerank against the STANDALONE question: the rewrite. Not the raw
    #    message ("how do I prevent it?" has no topic for the cross-encoder
    #    to judge) and not search_query (history padding would bias scores
    #    toward the previous turn). If the rewrite failed, rewritten_query is
    #    the raw message, so this falls back safely.
    rerank_query = rewritten_query
    ranked = reranker.rerank(query=rerank_query, chunks=candidates, top_k=rank_depth)

    # 5. Relevance floor on the top_k -- empty result means "don't call the LLM".
    kept = guardrails.filter_by_score(ranked[:top_k])

    return RetrievalResult(
        rewritten_query=rewritten_query,
        search_query=search_query,
        rerank_query=rerank_query,
        sub_queries=sub_queries,
        rewrite_used=rewrite_used,
        ranked=ranked,
        chunks=kept,
    )
