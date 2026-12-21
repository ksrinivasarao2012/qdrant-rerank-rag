"""
Retrieval stage of the RAG pipeline: rewrite -> search -> rerank -> floor.

Lives outside app.py so it can be tested without Gradio or model loading, and
so the evaluation scripts can call the exact same code the app runs (Stage 3:
one shared pipeline).
"""
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.core import guardrails
from backend.core.llm_service import build_search_query, decompose_query

logger = logging.getLogger(__name__)

ALL_TOPICS = "🔍 All Topics"
CANDIDATE_K = 10   # candidates fetched before reranking
TOP_K = 3          # chunks passed to the LLM


@dataclass
class RetrievalResult:
    rewritten_query: str
    search_query: str
    rerank_query: str
    sub_queries: List[str]
    chunks: List[Dict[str, Any]] = field(default_factory=list)


def needs_query_rewrite(query: str, chat_history: list) -> bool:
    """Currently always True. Making this conditional is a Stage 2 item."""
    return True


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
) -> RetrievalResult:
    chat_history = chat_history or []

    # 1. Rewrite into a standalone query (deadline + sanity check inside).
    if needs_query_rewrite(user_message, chat_history):
        rewritten_query = guardrails.safe_rewrite_query(llm_service, user_message, chat_history)
    else:
        rewritten_query = user_message

    # 2. Search query: the rewrite, or history-padded raw query if the
    #    rewriter changed nothing (see build_search_query).
    search_query = build_search_query(user_message, chat_history, rewritten_query)
    sub_queries = decompose_query(search_query, llm_service=llm_service)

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
    reranked = reranker.rerank(query=rerank_query, chunks=candidates, top_k=top_k)

    # 5. Relevance floor -- empty result means "don't call the LLM".
    kept = guardrails.filter_by_score(reranked)

    return RetrievalResult(
        rewritten_query=rewritten_query,
        search_query=search_query,
        rerank_query=rerank_query,
        sub_queries=sub_queries,
        chunks=kept,
    )
