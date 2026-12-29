# Reranker bake-off (2026-12-26, 600 chars per candidate)

Same 20 candidates per query for every reranker. Hit@3 = gold reaches the LLM.

## duplicate (main)

| Reranker | Hit@1 | Hit@3 | MRR | Ceiling (gold in pool) |
|---|---|---|---|---|
| none | 16/253 | 46/253 | 0.138 | 99/253 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 23/253 | 51/253 | 0.165 | 99/253 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 27/253 | 49/253 | 0.172 | 99/253 |
| BAAI/bge-reranker-base | 24/253 | 45/253 | 0.161 | 99/253 |
| BAAI/bge-reranker-v2-m3 | 23/253 | 48/253 | 0.169 | 99/253 |
| Alibaba-NLP/gte-reranker-modernbert-base | 28/253 | 55/253 | 0.187 | 99/253 |

## duplicate_vague

| Reranker | Hit@1 | Hit@3 | MRR | Ceiling (gold in pool) |
|---|---|---|---|---|
| none | 0/8 | 0/8 | 0.006 | 1/8 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 0/8 | 0/8 | 0.007 | 1/8 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 0/8 | 0/8 | 0.008 | 1/8 |
| BAAI/bge-reranker-base | 0/8 | 0/8 | 0.007 | 1/8 |
| BAAI/bge-reranker-v2-m3 | 0/8 | 0/8 | 0.009 | 1/8 |
| Alibaba-NLP/gte-reranker-modernbert-base | 0/8 | 0/8 | 0.025 | 1/8 |

## standard (guard)

| Reranker | Hit@1 | Hit@3 | MRR | Ceiling (gold in pool) |
|---|---|---|---|---|
| none | 48/100 | 73/100 | 0.637 | 97/100 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 68/100 | 93/100 | 0.806 | 97/100 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 70/100 | 94/100 | 0.818 | 97/100 |
| BAAI/bge-reranker-base | 67/100 | 90/100 | 0.782 | 97/100 |
| BAAI/bge-reranker-v2-m3 | 67/100 | 92/100 | 0.787 | 97/100 |
| Alibaba-NLP/gte-reranker-modernbert-base | 66/100 | 94/100 | 0.786 | 97/100 |

## full suite

| Reranker | Hit@1 | Hit@3 | MRR | Ceiling (gold in pool) |
|---|---|---|---|---|
| none | 79/309 | 124/309 | 0.361 | 211/309 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 107/309 | 161/309 | 0.450 | 211/309 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 108/309 | 161/309 | 0.450 | 211/309 |
| BAAI/bge-reranker-base | 99/309 | 153/309 | 0.422 | 211/309 |
| BAAI/bge-reranker-v2-m3 | 104/309 | 155/309 | 0.433 | 211/309 |
| Alibaba-NLP/gte-reranker-modernbert-base | 108/309 | 157/309 | 0.446 | 211/309 |

## Refusals (threshold calibrated so <=2% of standard queries are refused)

| Reranker | Correct refusals (out_of_scope + adversarial) | Standard refused | Duplicates refused |
|---|---|---|---|
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 40/40 | 2 | 56/253 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 39/40 | 2 | 31/253 |
| BAAI/bge-reranker-base | 39/40 | 2 | 53/253 |
| BAAI/bge-reranker-v2-m3 | 39/40 | 2 | 32/253 |
| Alibaba-NLP/gte-reranker-modernbert-base | 40/40 | 2 | 49/253 |

## CPU latency per query (20 candidates, 2 threads)

| Reranker | p50 ms | p95 ms |
|---|---|---|
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 1627 | 2766 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 2419 | 4109 |
| BAAI/bge-reranker-base | 6493 | 10585 |
| BAAI/bge-reranker-v2-m3 | 21885 | 32269 |
| Alibaba-NLP/gte-reranker-modernbert-base | 15578 | 23072 |

## Decision vs current (cross-encoder/ms-marco-MiniLM-L-6-v2)

| Reranker | Duplicate Hit@3 gained / lost (p) | Standard gained / lost | Rule 1 | Rule 2 | Rule 3 | Passes |
|---|---|---|---|---|---|---|
| none | 16 / 21 (p=0.511) | 3 / 23 | no | no | yes | **no** |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 3 / 5 (p=0.727) | 1 / 0 | no | yes | no | **no** |
| BAAI/bge-reranker-base | 5 / 11 (p=0.210) | 3 / 6 | no | no | no | **no** |
| BAAI/bge-reranker-v2-m3 | 9 / 12 (p=0.664) | 3 / 4 | no | yes | no | **no** |
| Alibaba-NLP/gte-reranker-modernbert-base | 16 / 12 (p=0.572) | 3 / 2 | no | yes | no | **no** |

Rule 4 (useful@3 on duplicates not lower) is checked after LLM judging: `evaluation/judge_useful.py`.
