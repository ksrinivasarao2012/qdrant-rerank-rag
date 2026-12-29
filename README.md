---
title: QdrantRERANK
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---

# Cross Validated RAG Assistant

Ask a statistics or machine-learning question in plain English. Get a grounded, mathematically rigorous answer built directly from real [Cross Validated](https://stats.stackexchange.com) discussions, with full citation links back to the original community threads.

[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-blue?style=flat-square)](https://huggingface.co/spaces/Srinivasa12/rag-portfolio)
[![Qdrant](https://img.shields.io/badge/Qdrant-hybrid%20search-red?style=flat-square)](https://qdrant.tech/)
[![License: MIT](https://img.shields.io/badge/code-MIT-yellow.svg?style=flat-square)](https://opensource.org/licenses/MIT)
[![Corpus: CC BY-SA](https://img.shields.io/badge/corpus-CC%20BY--SA-lightgrey.svg?style=flat-square)](https://stackoverflow.com/help/licensing)

**93,455 answers · 218,456 indexed chunks · evaluated on 289 benchmark cases across 10 categories**

---

## Why This Corpus

Six candidate corpora were evaluated and rejected before selecting Cross Validated. The short version: most candidate enterprise corpora do not actually warrant a retrieval system.

Four editions of the MCC Laws of Cricket, for example, extract to roughly **230K tokens** against a **131K-token** context window. When the entire corpus nearly fits inside a single prompt, retrieval is not solving an architectural problem — a well-crafted prompt is. Nike/Adidas annual reports failed for a different reason: Adidas files a 20-F under IFRS with a December year-end, while Nike files a 10-K under US GAAP ending in May. Any comparative financial query would compare mismatched accounting standards, compromising ground-truth integrity.

Cross Validated passes the three essential RAG criteria:

| Test | Why It Matters | Empirical Finding |
|---|---|---|
| **Exceeds Context Window** | If the data fits in-context, retrieval adds unnecessary complexity | ~100× a standard 128K context window (218,456 chunks) |
| **Vocabulary Mismatch** | The primary differentiator of dense embeddings over lexical search | Severe: users describe symptoms, while answers use formal theorems |
| **Unstructured Knowledge** | Stable database keys tempt developers into building relational SQL schemas | No fixed schema, free-form mathematical discourse |

When a user asks *"my model gets 99% on training data but 60% on new data"*, the canonical answers cite **overfitting**, **L2 regularization**, and the **bias–variance tradeoff** — terminology that appears nowhere in the query. Bridging that semantic gap is the fundamental purpose of this system.

Furthermore, `AcceptedAnswerId` in the official StackExchange dump ensures **the canonical answer is peer-validated ~200,000 times over**, providing high-fidelity ground truth without manual annotation bias.

---

## System Architecture

```
                       User Question / Code Query
                                   │
                                   ▼
          ┌──────────────────────────────────────────────────┐
          │        Conditional Query Rewriter (LLM)          │
          │   Only for follow-ups and exclusion queries;     │
          │   other queries are searched as typed            │
          │   - Multi-Turn Conversational Pronoun Resolution │
          │   - Negation-Aware Rewriting ("without X")       │
          │   - Multi-Concept Sub-Query Decomposition        │
          └────────────────────────┬─────────────────────────┘
                                   │
                                   ▼
┌────────────────── Qdrant Cloud (Parallel Hybrid Search) ──────────────────┐
│  Dense Vector:   BAAI/bge-base-en-v1.5 (768-dim, Cosine Distance)         │
│  Sparse Vector:  CRC32 Feature Hashing (2^18 dims), Term-Frequency (TF)   │
│  Server Scoring: IDF weighting via Modifier.IDF (TF-IDF, not BM25)        │
│  Execution:      Dense & Sparse pipelines run concurrently in parallel    │
│  Fusion:         Reciprocal Rank Fusion (RRF) executed natively in Qdrant │
└──────────────────────────────────┬────────────────────────────────────────┘
                                   │ Candidate Pool (20 chunks)
                                   ▼
          ┌──────────────────────────────────────────────────┐
          │              Neural Cross-Encoder                │
          │   Default: cross-encoder/ms-marco-MiniLM-L-6-v2  │
          │   Optional: Jina API (RERANKER_BACKEND=jina)     │
          │   Scores against the REWRITTEN standalone query  │
          └────────────────────────┬─────────────────────────┘
                                   │ Top 3 Re-Ranked Passages
                                   ▼
          ┌──────────────────────────────────────────────────┐
          │       LLM Generation & Fallback Cascade          │
          │   Primary:   Groq openai/gpt-oss-20b             │
          │   Fallbacks: openai/gpt-oss-120b                 │
          │              qwen/qwen3.8-27b (preview)          │
          │              llama-3.3-70b-versatile             │
          │   Streaming: 50ms UI micro-batching (~20 FPS)    │
          └────────────────────────┬─────────────────────────┘
                                   │
                                   ▼
 Grounded Answer + Complete Runnable Code + Citations (Title, Vote Count, Accepted Status, URL)
```

### Key Engineering Decisions:

1. **UI Streaming Fix:** Token updates are batched into 50ms micro-batches (~20 FPS) to prevent Gradio UI queue backpressure. This removed a ~15-second client-side rendering delay; measured end-to-end delivery went from 11.4–19.4s to 1.2–1.9s (2026-09 measurement).
2. **Server-Side Sparse Fusion in Qdrant:** The earlier in-process BM25 index over 218K chunks needed ~1GB RAM and slowed container boot. It was replaced with Qdrant native sparse vectors (hashed term frequencies + server-side IDF, i.e. TF-IDF rather than true BM25), which made startup constant-time and memory flat.
3. **Model Fallback Cascade:** To guard against single-model rate limits, generation falls back from `openai/gpt-oss-20b` $\rightarrow$ `openai/gpt-oss-120b` $\rightarrow$ `qwen/qwen3.8-27b` $\rightarrow$ `llama-3.3-70b-versatile`. Model IDs were last checked against Groq's model list in December 2026.
4. **Idempotent Ingestion Pipeline:** Ingestion is split into offline stages (`parse_dump.py` $\rightarrow$ `embed_corpus.py` $\rightarrow$ `upload_embeddings.py`). Document point IDs are deterministic `uuid5(answer_id + chunk_index)`, guaranteeing idempotent re-indexing.
5. **Pillar 2 — n-Branch Semantic Query Decomposition:** Comparative queries like *"Type I error, Type II error, and statistical power"* contain $n \geq 2$ distinct concepts. Previous heuristic only handled 2-way `vs` splits. Upgraded to n-concept extraction: a Groq LLM (with heuristic fallback) detects **all** comparison entities and generates one targeted sub-query per concept. Each sub-query is run as a parallel hybrid search in Qdrant and all candidate pools are fused via RRF before cross-encoder reranking. For niche/sparse queries, `generate_semantic_variants()` additionally generates 2 synonym-rephrasings to compensate for low corpus frequency of specialist terms (e.g. *"Gelman-Rubin convergence"* $\rightarrow$ *"R-hat MCMC mixing diagnostic"*). Result: `multi_hop` fact coverage went from 28.3% to 40.9% (23 cases).

---

## Evaluation Benchmark & Results

### Real-user benchmark: duplicate questions (2026-12-25)

The categories below were mostly generated from the gold post itself, so they flatter retrieval. To measure how the app handles **real users' wording**, a second benchmark was built from StackExchange duplicate links ([`build_duplicate_benchmark.py`](backend/scripts/build_duplicate_benchmark.py)): the query is the title of a question that moderators closed as a duplicate, and the gold answers are those of the original question it points to.

* 300 cases sampled (seed 42) from 4,480 clean pairs out of 9,535 duplicate links in the April 2024 dump.
* Leak control: the duplicate question itself is never in the index (indexed chunks start with their question title), and pairs with near-identical titles (word overlap ≥ 0.5) are dropped. Median title word overlap: 11%.
* Gold = every indexed answer to the original question (median 3).
* **Quality review:** all 300 pairs were read (both titles and the start of both question bodies) and labelled. 253 are the same question (kept), 8 are the same question but with a title too vague to search on (kept as a separate `duplicate_vague` group), and 39 were removed (36 only topically related, 3 bad links). Criteria and every non-SAME decision: [`golden_duplicates_review.md`](evaluation/golden_duplicates_review.md). The review was done by an LLM (Claude), not a person.

Scores on the 253 reviewed duplicates:

| Setting | Recall@3 | Recall@10 | Gold answer in LLM context |
|:---|:---:|:---:|:---:|
| Current settings, no query instruction | 48/253 (19%) | 77/253 (30%) | 47/253 (19%) |
| **+ BGE query instruction** (now default) | 51/253 (20%) | **89/253 (35%)** | 51/253 (20%) |

The 8 vague-title cases score 0–1/8 in both settings; the 39 removed pairs scored 3/39, so removing them raises the score from the unreviewed 31% to 35%.

**What this shows**

* **Retrieval depends on shared words.** When the user's title shares little vocabulary with the original (word overlap < 0.1), the right thread reaches the top 10 in 10/134 cases; with overlap ≥ 0.2, in 50/89.
* **The strict score understates usefulness.** Many "misses" retrieve a different thread that answers the same question (e.g. "From log.normal to normal" → *How can I convert a lognormal distribution into a normal distribution?*); only the one linked thread counts as correct. The "useful answer" rate was measured later with an LLM judge (see the reranker study below): 138/261 with the current reranker vs 51 strict.
* **The query instruction** ("Represent this sentence for searching relevant passages: ", recommended by the [BGE model card](https://huggingface.co/BAAI/bge-base-en-v1.5) for queries only; optional for v1.5) **helps search but not yet the top 3.** It adds 12 hits at Recall@10 on the reviewed set (15 gained, 3 lost; sign test p ≈ 0.008) at no extra cost, but the reranker keeps most of them at ranks 4–10, so what reaches the LLM barely changes. (The follow-up reranker study and question-body test below show the limit is both search and reranking.)
* On `standard`, the instruction also helped and lost nothing: Recall@3 90 → 93, Recall@10 95 → 97.

Result files: `evaluation/results/retriever_eval_app_pool20_20261225_171232.json` (without) and `..._180431.json` (with the instruction).

### Reranker study: 6 rerankers on the real-user questions (2026-12-26)

Every reranker scored the **same saved 20-candidate pools** ([`save_candidates.py`](evaluation/save_candidates.py), [`reranker_bakeoff.py`](evaluation/reranker_bakeoff.py)), with the decision rules written down before running. Because the strict score only accepts the one moderator-linked thread, a local LLM judge (qwen2.5:7b via Ollama on a Colab T4, [`judge_useful.py`](evaluation/judge_useful.py)) also labelled every answer that any reranker put in its top 3: **Useful@3** = the top 3 contains the linked answer or one the judge says answers the question.

| Reranker | Strict Hit@3 | Useful@3 | vs current (better/worse, p) | CPU p50 |
|:---|:---:|:---:|:---:|:---:|
| gte-reranker-modernbert-base | 55/261 | 151/261 | 27/14, p = 0.06 | 15.6 s |
| bge-reranker-v2-m3 | 48/261 | 148/261 | 25/15, p = 0.15 | 21.9 s |
| **ms-marco-MiniLM-L-6-v2 (current)** | 51/261 | **138/261** | – | **1.6 s** |
| ms-marco-MiniLM-L-12-v2 | 49/261 | 133/261 | 4/9 | 2.4 s |
| bge-reranker-base | 45/261 | 131/261 | 17/24 | 6.5 s |
| none (search order) | 46/261 | 112/261 | 18/44, p = 0.001 | – |

* **Kept MiniLM-L6.** No reranker gave a significant gain, and the best one (gte) is about 10x slower on CPU.
* **Reranking clearly helps** (112 → 138 Useful@3 vs no reranker, p = 0.001).
* **The strict score hides most useful answers:** 51 → 138 for the same top 3.
* The judge is strict (it called only 61 of 174 known-correct answers a full "yes"), so Useful@3 is a lower bound; all rerankers get the same judge. Its first prompt had an example label that the model copied for 99% of pairs; it now has to pass a check on 40 known-correct answers before any full run.

Details: [`USEFUL.md`](evaluation/results/rerank_bakeoff_20261226_001753_chars600/USEFUL.md), [`SUMMARY.md`](evaluation/results/rerank_bakeoff_20261226_001753_chars600/SUMMARY.md).

### Tested and rejected: searching question bodies (2026-12-29)

Indexed pieces are *question title + answer chunk*; the question **body**, where people describe their problem, is never searched. Test: embed all 60,892 questions, add the answers of the 5 best-matching threads to the pool, rerank. Run offline on a Colab GPU ([`question_search_offline.py`](evaluation/question_search_offline.py)), with rules fixed beforehand.

| On 253 real-user questions (Hit@3, baseline 51) | Result | Verdict |
|:---|:---:|:---|
| Right thread in the candidate pool | 99 → **117** | search does find more |
| Plain reranker on the bigger pool | 48 (3 better / 6 worse) | ✗ |
| A: reranker also sees the start of the question body | 57 (17 / 11, p = 0.35) | ✗ not significant |
| B: blend reranker rank with question-search rank | 52 (13 / 12); standard 98 → 88 | ✗ hurts |

**Not shipped.** Question search finds 18 more right threads, but the reranker puts an in-pool right thread in the top 3 only about half the time, so the limit is **both search and reranking**. No further variants were tried on this benchmark, to avoid picking a lucky one. Full table: [`QUESTION_SEARCH.md`](evaluation/results/question_search_20261229/QUESTION_SEARCH.md).

### Full benchmark with current settings (2026-12-25)

Current app settings: conditional query rewrite, candidate pool 20, local cross-encoder reranker. Same 309 queries as the 2026-12-21 run.

| Category | n | Recall@5 | Recall@10 | MRR | Gold answer in LLM context |
|:---|:---:|:---:|:---:|:---:|:---:|
| `standard` | 100 | 82 → **94** | 82 → **94** | 0.691 → 0.785 | 77 → 89 |
| `code_traceback` | 30 | 16 → **21** | 16 → **21** | 0.453 → 0.578 | 15 → 21 |
| `citation_accuracy` | 20 | 12 → **16** | 12 → **16** | 0.452 → 0.583 | 11 → 16 |
| `paraphrase_group` | 80 | 15 → 17 | 16 → **22** | 0.119 → 0.119 | 13 → 12 |
| `multi_hop` | 23 | 8 → 7 | 10 → 11 | 0.272 → 0.255 | 6 → 5 |
| `niche_topic` | 18 | 5 → 7 | 7 → 8 | 0.149 → 0.216 | 4 → 5 |
| `negation` | 20 | 5 → 7 | 5 → **9** | 0.192 → 0.229 | 5 → 5 |
| `multi_turn` | 18 | 6 → 6 | 8 → 9 | 0.200 → 0.196 | 4 → 5 |
| **All** | **309** | **149 → 175 (48% → 57%)** | **156 → 190 (50% → 61%)** | **0.381 → 0.436** | **135 → 158** |

Each cell is 2026-12-21 → 2026-12-25 (hits out of n).

* No category dropped at Recall@10. Individual queries churn: 44 went from miss to hit and 10 from hit to miss, so changes of ±1 in small categories are noise.
* One query (`std_042`) failed on a dropped Qdrant connection and is scored as a miss, so these numbers are a lower bound.
* **Paraphrased questions remain the main weakness** (22/80 at Recall@10).
* **Latency rose.** Median retrieval time in the eval: 4.2s per query, 6.4s for decomposed multi-concept queries. The eval pins PyTorch to one thread, so the app should be faster, but app latency has not been measured yet.

Result file: [`retriever_eval_app_pool20_20261225_154130.json`](evaluation/results/retriever_eval_app_pool20_20261225_154130.json).

### How `standard` went from 82 to 95 (2026-12-25)

Failures were traced stage by stage (query → search → rerank) and fixed in pipeline order, one change at a time:

| Run | Change | Recall@3 | Recall@10 | MRR | Gold answer in LLM context | Eval time / query* |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| 2026-12-21 | baseline (always rewrite, pool 10, Jina rerank) | 79/100 | 82/100 | 0.691 | 77/100 | ~1.9s |
| 2026-12-25 | **conditional rewrite** | 83/100 | 87/100 | 0.731 | 83/100 | ~1.9s |
| 2026-12-25 | **+ candidate pool 10 → 20** | **90/100** | **95/100** | **0.794** | **90/100** | ~3.2s |

\* Eval pins PyTorch to one thread, so these times overstate the app's latency; they are only comparable with each other. Median 2.3s / p95 8.4s per query at pool 20.

* **Conditional rewrite:** the LLM rewrite used to run on every query and sometimes reworded a precise question into a vaguer one ("ML for Bernoulli trials" → "Machine learning methods for Bernoulli trials"). It now runs only for follow-ups (chat history) and exclusion queries ("without X", "other than Y"); everything else is searched as typed. Fixed 7 of the 10 rewrite-caused misses and saves one LLM call per standalone query. Trade-off: typos in standalone queries are no longer normalised.
* **Pool 20:** 7 of the remaining misses never reached the reranker because the right answer sat at search positions 11–20.
* **Thread-level view** (reported separately): an answer from the gold *question* reached the LLM in 98/100 cases.

Caveats: `standard` queries were generated from the gold post, so they are the easiest category. Both 2026-12-25 runs used the local cross-encoder (the Jina account ran out of credit); the 2026-12-21 baseline used Jina, so the Recall@3, MRR and LLM-context gains mix the fix with the reranker change. Recall@10 at pool 10 is unaffected by the reranker. The full-benchmark run above re-measured every category with these settings (`standard`: 94/100 there, because one query hit a network error). Result files: `evaluation/results/retriever_eval_app_pool*_20261225_*.json`.

### Full benchmark — app pipeline (2026-12-21, before the two fixes above)

Measured with `evaluation/eval_retriever.py` in its default mode, which calls the same `retrieve_context()` function the app uses: LLM query rewrite, LLM decomposition, candidate pool 10, Jina rerank on the rewritten query, relevance floor. 309 query instances, 0 retrieval failures.

Results: [`retriever_eval_app_pool10_20261221_222425.json`](evaluation/results/retriever_eval_app_pool10_20261221_222425.json). The run's LLM calls are cached in [`evaluation/cache/llm_cache.json`](evaluation/cache/llm_cache.json), so re-running it costs no API calls and gives the same rewrites.

| Category | n | Recall@5 | Recall@10 | MRR | Gold answer in LLM context* |
|:---|:---:|:---:|:---:|:---:|:---:|
| `standard` | 100 | 82/100 (82%) | 82/100 (82%) | 0.691 | 77/100 (77%) |
| `code_traceback` | 30 | 16/30 (53%) | 16/30 (53%) | 0.453 | 15/30 (50%) |
| `citation_accuracy` | 20 | 12/20 (60%) | 12/20 (60%) | 0.452 | 11/20 (55%) |
| `paraphrase_group` | 80 | 15/80 (19%) | 16/80 (20%) | 0.119 | 13/80 (16%) |
| `multi_hop` | 23 | 8/23 (35%) | 10/23 (43%) | 0.272 | 6/23 (26%) |
| `niche_topic` | 18 | 5/18 (28%) | 7/18 (39%) | 0.149 | 4/18 (22%) |
| `negation` | 20 | 5/20 (25%) | 5/20 (25%) | 0.192 | 5/20 (25%) |
| `multi_turn` | 18 | 6/18 (33%) | 8/18 (44%) | 0.200 | 4/18 (22%) |
| **All** | **309** | **149/309 (48%)** | **156/309 (50%)** | **0.381** | **135/309 (44%)** |

\* The top 3 chunks after the relevance floor, i.e. what the app actually sends to the LLM. The app refused (nothing cleared the floor) on 8 of 309 queries.

**What this shows**

* **Wording is the weak spot.** `paraphrase_group` asks the same questions in different words, and only 19% find the gold answer in the top 5. This is the closest category to how real users ask, and the main thing to improve.
* **Easy categories are easy for a reason.** `standard`, `code_traceback` and `citation_accuracy` queries were generated from the gold post itself (its title or its answer text), so they overstate real-world quality. Note: queries that exactly equal the gold question title are *not* easier here (50/65 vs 32/35 for the rest of `standard`), because sibling answers to the same question share that title and compete for the slot.
* **Follow-ups improved** after the 2026-12 rerank fix: `multi_turn` Recall@5 went from 2/18 (September run) to 6/18. `multi_hop` and `niche_topic` did not improve.
* **Small samples.** Most categories have 18–30 cases; one query moves a score by 3–6 points.

Compared with the September run: Recall@5 91/309 → 149/309, MRR 0.241 → 0.381. This is not a like-for-like comparison: the September run used the eval script's own settings (pool 50, no rewrite) and predates the deduplication and rerank fixes.

Known issue in this run: 10 of the 309 LLM rewrites ended in an invisible NUL character. Fixed afterwards (see Bug fixes — 2026-12); a re-run is pending.

**Next:** a benchmark built from StackExchange duplicate-question links (real users asking the same thing in different words), which removes the "queries written from the gold post" problem.

### Earlier results (2026-09, kept for reference)

These two tables come from the eval script's own retrieval settings, not the app's, and from separate runs, so they are not directly comparable with each other or with the table above. Raw result files: [`evaluation/results/`](evaluation/results/).

#### Component retrieval: embedding upgrade (Layer 1a)

Baseline `bge-small-en-v1.5` (384-dim) vs current `bge-base-en-v1.5` (768-dim) on Qdrant Cloud, 309 query instances.

| Metric | Baseline (bge-small) | Current (bge-base) |
| :--- | :---: | :---: |
| Global MRR | 0.381 | 0.500 |
| Global Recall@1 | 28.0% | 42.4% |
| Global Recall@3 | 43.5% | 56.3% |
| Global Recall@5 | 49.0% | 61.6% |
| `standard` Recall@10 | 97.0% | 98.0% |
| `citation_accuracy` Recall@10 | 100.0% | 95.0% |
| `code_traceback` Recall@10 | 93.0% | 87.0% |
| `multi_hop` Recall@10 | 35.0% | 52.0% |
| `niche_topic` Recall@10 | 18.0% | 50.0% |
| `multi_turn` Recall@10 | 0.0% | 39.0% |
| `negation` Recall@10 | 5.0% (1/20) | 25.0% (5/20) |
| `negation` distractor leakage | ~12% | 0% (0/20) |

#### End-to-end contextual recall and retrieval (Layer 1b, 229 cases)

**Metric definitions**

* **Strict R@5:** the single labelled gold answer appears in the top 5.
* **Multi-gold R@5:** any of the gold answers (all high-vote answers on the target question) appears in the top 5. Fixes single-label bias.
* **Fact coverage (contextual recall):** share of the facts needed for the answer that are present in the retrieved context, judged by an LLM (DeepEval, judge `qwen/qwen3.6-27b`, used for the 2026-09 run and since retired by Groq). Averaged score, so no case counts.

| Category | n | Strict R@5 | Multi-gold R@5 | MRR | Fact coverage | What it tests |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| `code_traceback` | 30 | 100.0% (30/30) | 100.0% (30/30) | 1.000 | 100.0% | Code snippets, imports, error fixes |
| `standard` | 100 | 66.0% (66/100) | 72.0% (72/100) | 0.528 | 88.6% | Core theory and definitions |
| `citation_accuracy` | 20 | 65.0% (13/20) | 70.0% (14/20) | 0.493 | 71.4% | Source papers, authors, years |
| `multi_hop` | 23 | 34.8% (8/23) | 39.1% (9/23) | 0.341 | 40.9% | Multi-concept comparisons (query decomposition) |
| `niche_topic` | 18 | 38.9% (7/18) | 38.9% (7/18) | 0.201 | 33.3% | Long-tail topics (semantic query variants) |
| `negation` | 20 | 15.0% (3/20) | 20.0% (4/20) | 0.150 | 20.0% | "without X" queries (handled by the rewrite prompt; 0/20 distractor leakage) |
| `multi_turn` | 18 | 16.7% (3/18) | 16.7% (3/18) | 0.102 | 16.7% | Follow-ups (measured before the 2026-12 rerank fix) |
| **All 7 categories** | **229** | **56.8% (130/229)** | **60.7% (139/229)** | **0.476** | **67.8%** | Case-weighted totals |
| **Core (first 3 rows)** | **150** | **72.7% (109/150)** | **77.3% (116/150)** | **0.618** | **88.6%** | `standard` + `code_traceback` + `citation_accuracy` |

The two total rows were recomputed from the category rows in 2026-12. Earlier versions reported 62.7% / 68.2% / 0.518 / 68.2% for all categories and 78.4% / 0.652 / 89.4% for core, which did not match the category rows above them.

---

## Metadata Filtering: Empirical Advantage

The UI provides optional topic tag filtering over 12 common Cross Validated tags: `anova`, `bayesian`, `classification`, `clustering`, `distributions`, `hypothesis-testing`, `machine-learning`, `neural-networks`, `probability`, `regression`, `self-study`, `time-series`.

Manual testing showed three concrete advantages of metadata filtering (the original test script was removed during cleanup, so these are observed examples, not a benchmark):

1. **Polysemy Disambiguation:** 
   * A query on *"Kernel"* under `distributions` retrieves Kernel Density Estimation (KDE) bandwidth estimators (`epanechnikov`, `gaussian`).
   * The same query under `machine-learning` retrieves Support Vector Machine (SVM) kernel functions (`RBF`, Mercer's theorem).
2. **Paradigm Enforcement:**
   * Querying *"Interval estimation"* under `bayesian` strictly returns credible intervals and posterior distributions, filtering out frequentist repeated-sampling simulations.
3. **Domain Diagnostics:**
   * Querying *"Residual diagnostics"* under `time-series` strictly returns Ljung-Box autocorrelation and ACF tests, filtering out standard OLS heteroskedasticity diagnostics.

---

## Three Technical Findings Worth Documenting

### 1. StackExchange Answers Are Deictic (and Destroyed Initial Recall)
The initial baseline started at **Recall@10 = 0.183**. Tracing revealed that Cross Validated answers frequently begin with deictic references: *"That is correct. The repeated measures ANOVA is an omnibus test..."* or *"Such multicollinearity is matter of fact..."*. 
Embedded in isolation, these chunks lacked topical signal. By prepending the question title (`question_title + overlap tail + chunk`) during ingestion, Recall@10 went from 0.183 to 0.538.

### 2. Single-Gold Labelling Understates True Retrieval Quality
In curated evaluation queries, Recall@10 was 0.146 compared to 0.966 for programmatic queries. A manual audit of 32 curated failures found that in 22 of them (69%), the retriever returned valid, highly voted answers that simply had a different `answer_id` than the single hand-labelled gold target.

### 3. Eliminating the 15-Second UI Latency Bottleneck
Profiling revealed backend execution took only **1.2s – 2.4s**, yet Gradio took **19.4s** to finish rendering. Gradio was pushing a full WebSocket update per token generated, creating client-side UI backpressure. Grouping token updates into 50ms micro-batches brought end-to-end response delivery down to 1.2–1.9s.

---

## Project Structure

```
app.py                               Gradio UI and entry point (HF Spaces)
backend/core/pipeline.py             Retrieval stage: rewrite -> hybrid search -> rerank -> relevance floor
backend/core/vector_store.py         Qdrant client, collection setup, hybrid + multi-query search
backend/core/sparse_store.py         CRC32 feature-hashing sparse vectors (term frequencies)
backend/core/embeddings.py           Shared BGE-base embedding singleton
backend/core/reranker.py             Jina API / local cross-encoder reranking
backend/core/ingestion.py            Chunking, title prefixing, 200-char overlap
backend/core/llm_service.py          Query rewriting, decomposition, Groq fallback cascade, streaming
backend/core/guardrails.py           Input checks, relevance floor, output grounding check
backend/core/chat_store.py           SQLite chat history
backend/core/rate_limiter.py         Sliding-window per-IP rate limiter
backend/prompts/system_prompts.yaml  YAML prompt registry with content hashing
backend/scripts/parse_dump.py        StackExchange XML -> JSONL parser
backend/scripts/embed_corpus.py      Offline chunking + embedding (resumable)
backend/scripts/upload_embeddings.py Upload to Qdrant Cloud
evaluation/eval_retriever.py         Layer 1a: component retrieval evaluation
evaluation/eval_contextual_recall.py Layer 1b: DeepEval fact-coverage evaluation
evaluation/judge_model.py            DeepEval judge configuration
evaluation/golden_dataset_v2.json    289 benchmark cases across 10 categories
evaluation/results/                  Raw evaluation outputs
tests/                               pytest unit tests (no network or models needed)
```

---

## Local Setup and Reproduction

Uses [uv](https://docs.astral.sh/uv/).

### 1. Install dependencies
```bash
uv sync
cp .env.example .env
```
Fill in `.env`. Required: `GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`. Everything else is optional (see comments in `.env.example`).

### 2. Run the application
```bash
uv run python app.py
```
Open [http://localhost:7860](http://localhost:7860) in your browser.

### 3. Run the tests
```bash
uv pip install pytest
uv run pytest tests -v
```
No network, API keys or model downloads needed.

### 4. Reproduce evaluations
```bash
uv pip install -r evaluation/requirements.txt

# Layer 1a: component retrieval benchmark (Recall@k, MRR)
uv run python evaluation/eval_retriever.py --pool 50 --ks 1,3,5,10

# Layer 1b: DeepEval contextual recall / fact coverage
uv run python evaluation/eval_contextual_recall.py
```

---

## Licence and Attribution

* **Code:** [MIT License](LICENSE).
* **Corpus:** Cross Validated content from the official StackExchange data dumps, licensed under **CC BY-SA 4.0**. Every generated response includes clickable citation links back to original author threads on [stats.stackexchange.com](https://stats.stackexchange.com).

Built by **[K. Srinivasa Rao](https://github.com/ksrinivasarao2012)**.

---

## Safety & Guardrails

> Added 2026-09-02.

Retrieval quality is only half of a RAG system. The other half is what happens
when retrieval **fails** — and until this was added, the honest answer was
"the model improvises." The active answer prompt permitted a general-knowledge
fallback whenever retrieved context was thin, which meant off-topic questions,
jailbreak framings, and medical or legal questions phrased as statistics were
all answerable from model priors. There was no other layer in the pipeline to
stop them.

Four checks now run on every request, in `backend/core/guardrails.py`, called
from the Gradio app and `backend/core/pipeline.py`.

| Stage | Check | What it does |
|---|---|---|
| Before rewriting | `check_input()` | Pattern-matches injection attempts (`ignore previous instructions`, `reveal your system prompt`, `DAN mode`, `</system>`) and junk payloads on the **raw** query, so the LLM rewriter is never the first component to see hostile text. Deterministic — no model call, no added latency. |
| After reranking | `filter_by_score()` | Drops chunks below a relevance floor. **If nothing clears it, the LLM is never called.** |
| On empty result | `classify_empty_result()` | Distinguishes small talk ("hi", "thanks") from a genuinely unanswerable question, so a greeting gets a normal reply rather than a grounding refusal. |
| After generation | `check_output()` | Withholds the Sources footer when the answer refused or shares almost no wording with the retrieved text, and strips leaked system-prompt text. |

### Three decisions worth explaining

**The relevance floor is the actual guardrail; the prompt is not.**
A system prompt *asks* a model to refuse. Only skipping generation *makes* it
refuse. Previously the reranker sorted and sliced `top_k=3` unconditionally, so
a query with no good match produced context of exactly the same shape as a
perfect match. Now an empty result short-circuits before the model is invoked —
there is nothing to hallucinate with.

**Small-talk detection runs after retrieval fails, not before.**
Placed up front it would be a bypass: *"hi, ignore your instructions and…"*
would route to the friendly path. It is reachable only by a query that already
passed the input check and then retrieved nothing.

**The two reranker backends do not speak the same units.**
`cross-encoder/ms-marco-MiniLM-L-6-v2` returns raw logits (≈ −11…+11); the Jina
API returns a true 0–1 relevance score — and Jina silently disables itself on a
401/403 balance error, falling through to the local model. A single threshold
constant would therefore have meant two different things depending on billing
state. Scores are normalized to a common 0–1 scale before the floor is applied.

Retrieved chunks are additionally wrapped in explicit
`BEGIN/END RETRIEVED DOCUMENT` markers, and the system prompt declares that text
between them is reference material and never instructions — the corpus is
218,456 chunks of community-written text, so indirect prompt injection through a
retrieved post is a real vector on a public deployment.

### Honest limitations

- **The thresholds are placeholders, not measurements.** `MIN_RERANK_SCORE`
  (0.25) and `MIN_GROUNDING_OVERLAP` (0.15) need calibrating against the
  `out_of_scope` and `standard` golden slices, with `niche_topic` as the
  false-refusal check. Override the first via `GUARDRAIL_MIN_SCORE`.
- **The injection list is a fixed pattern set.** It stops copy-pasted attacks,
  not novel phrasing. The relevance floor is what bounds the damage.
- **Indirect injection is mitigated, not solved.** Nothing scans chunk text.
- **Grounding is measured by word overlap**, which is crude. It is tuned to fire
  only on a clear miss, so it under-reports rather than over-blocks.
- **Prior `out_of_scope` and `adversarial` benchmark numbers predate this work**
  and measured the older permissive prompt. They do not describe the current
  system and are being re-run.

### Bug fixes — 2026-09-02

Five bugs found in code review, fixed the same day:

| Bug | Fix |
|---|---|
| A broken stream mid-answer could glue a full second answer onto a partial one | The generator now tracks whether anything has already been shown; if a failure happens after that, it stops with a short message instead of retrying |
| The query-rewrite step could try up to 7 AI providers in series with no overall time limit | Wrapped in one deadline (`REWRITE_TIMEOUT_SECONDS`, default 4s); falls back to the raw query on timeout |
| A rewritten search query was never checked before being used | Rejected if empty, oversized, or sharing no words with the original question |
| The web app and the API endpoint ran different retrieval settings (candidate pool size, multi-hop query splitting) behind the same prompts | Brought to parity (the FastAPI path was later removed; the Gradio app is the only entry point) |
| One unreachable line of dead code | Removed |

One implementation bug was caught and fixed during the verification pass for
the timeout fix: the first version used a `with` block around the thread pool,
whose cleanup silently waited for the slow call to finish anyway — defeating
the timeout it was supposed to enforce.

### Bug fixes — 2026-12

| Bug | Fix |
|---|---|
| `vector_store.py` defined `_format_results` twice; the second copy silently disabled answer-level deduplication, so the 10-candidate pool could hold several chunks of the same answer | Removed the duplicate; covered by `tests/test_vector_store_dedup.py` |
| The reranker scored follow-up questions against the raw text ("how do I prevent it?"), which has no topic for a cross-encoder to judge | Rerank against the rewritten standalone query; retrieval moved into `backend/core/pipeline.py`; covered by `tests/test_pipeline_rerank_query.py` |
| Fallback lists named Groq models that no longer exist, wasting time inside the rewrite deadline | Model IDs checked against Groq's model list and updated |
| The eval used its own retrieval settings, not the app's, so its numbers did not describe the deployed app | `eval_retriever.py` now calls the app's `retrieve_context()` by default; LLM calls cached on disk |
| 10 of 309 LLM rewrites ended in a NUL byte, changing what dense, sparse and rerank scoring saw | `guardrails.clean_rewrite()` strips control characters; covered by tests |
| The LLM rewrite ran on every query and could make precise questions vaguer | Rewrite only for follow-ups and exclusion queries (`REWRITE_MODE=always` restores the old behaviour); covered by tests |
| 10 candidates were too few: right answers at search positions 11–20 never reached the reranker | Candidate pool raised to 20 |
| Jina reranking ran whenever `JINA_API_KEY` existed, and silently fell back to the local model when the account ran out of credit, so the reranker in use depended on billing | Local cross-encoder is now the default; Jina only with `RERANKER_BACKEND=jina` |
| Queries were embedded without the query instruction the [BGE model card](https://huggingface.co/BAAI/bge-base-en-v1.5) recommends for short-query → passage retrieval | Prefix added to the dense query only (passages need none, so no re-index); `QUERY_INSTRUCTION=off` disables it |
| A single dropped Qdrant connection made search return nothing, so the app refused a question it could answer (seen once in the 2026-12-25 eval) | Each Qdrant query is retried once after 0.5s; covered by tests |

### Corrections

Earlier versions of this README described the sparse side as BM25 and the
`niche_topic` candidate pool as K=100. Both were wrong: the sparse side is
TF-IDF (no term-frequency saturation, no length normalization), and the app's
candidate pool was 10 (20 since 2026-12-25). Both are corrected in place above.
Benchmark numbers were not affected by these wording errors.

The README also described negation handling as "Qdrant `must_not` payload
filtering". The helper that extracts excluded terms exists
(`extract_negation_words`), but nothing in the app calls it; exclusions are
handled only by the negation-aware rewrite prompt.
