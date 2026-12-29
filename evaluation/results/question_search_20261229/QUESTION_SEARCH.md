# Question-body search: offline test on Colab T4 (2026-12-29) - REJECTED

Idea: indexed pieces are "question title + answer chunk"; the question body is never searched.
Embed all 60,892 questions (title + body, bge-base-en-v1.5), add the answers of the top-5
matching threads to today's 20-candidate pool, rerank with MiniLM-L6. Script:
`evaluation/question_search_offline.py`, data bundle: `colab/build_question_bundle.py`.
Embedding took 24 min on a T4 (vectors kept on Google Drive).

Rules fixed before running: (1) duplicate Hit@3 gain with sign-test p < 0.05 (p < 0.025 in run 2,
two variants), (2) standard Hit@3 drops by at most 2, (3) at most +10 answers per pool.

## Run 1: plain reranker
Gold thread in pool on 253 duplicates: 99 -> 117. Hit@3: 51 -> 48 (3 better / 6 worse, p = 0.51).
Standard 98 -> 99. Fails rule 1.

## Run 2: two fixes, each vs baseline (old pool, plain reranker), k = 5

| Category | n | gold in pool old→new | avg added | baseline | plain, new pool | A: + question, old pool | A: + question, new pool | B: RRF blend, new pool |
|---|---|---|---|---|---|---|---|---|
| duplicate | 253 | 99→117 | 4.9 | 51 | 48 (3/6, p=0.508) | 57 (11/5, p=0.210) | 57 (17/11, p=0.345) | 52 (13/12, p=1.000) |
| standard | 100 | 99→100 | 4.4 | 98 | 99 (1/0) | 97 (0/1) | 98 (1/1) | 88 (1/11, p=0.006) |
| paraphrase_group | 80 | 38→41 | 4.8 | 16 | 18 (2/0) | 18 (3/1) | 15 (4/5) | 15 (5/6) |
| code_traceback | 30 | 25→26 | 4.4 | 25 | 26 | 25 | 25 | 24 |
| multi_hop | 23 | 14→15 | 5.1 | 10 | 10 | 9 | 9 | 8 |
| citation_accuracy | 20 | 18→19 | 4.5 | 18 | 19 | 18 | 19 | 19 |
| negation | 20 | 12→13 | 4.8 | 6 | 7 | 6 | 7 | 6 |
| niche_topic | 18 | 17→18 | 4.0 | 7 | 8 | 8 | 7 | 9 |
| multi_turn | 18 | 12→13 | 5.5 | 5 | 5 | 5 | 4 | 3 |
| duplicate_vague | 8 | 1→1 | 5.0 | 0 | 0 | 0 | 0 | 0 |

A = reranker scores title + first 200 chars of the question body + answer.
B = reciprocal-rank fusion (k = 60) of reranker rank and question-search rank.

Verdict: A fails rule 1 (17/11, p = 0.345); B fails rules 1 and 2 (standard 98 -> 88).
Not shipped; no more variants tried on this benchmark to avoid picking a lucky one.

What it shows: question search finds 18 more right threads, but MiniLM-L6 puts an in-pool gold
thread in the top 3 only about half the time, so the limit is search AND reranking. Most of A's
small gain comes from showing the reranker the question (old pool also 57), not from new threads.
