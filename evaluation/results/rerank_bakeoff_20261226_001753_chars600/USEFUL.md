# Useful@3 on real-user duplicates (judge: qwen2.5:7b via Ollama, prompt useful_v2)

Useful@3 = the top 3 contains the moderator-linked (gold) answer OR an answer the LLM judge labelled
2 ("answers the question"). 1,991 (question, answer) pairs pooled from every reranker's top 3 plus
the gold answers; 1,985 judged, 6 skipped (the judge's reply never finished).

| Reranker | Strict Hit@3 | Useful@3 | vs MiniLM-L6 (better/worse, sign test p) | CPU p50 / query |
|---|---|---|---|---|
| Alibaba-NLP/gte-reranker-modernbert-base | 55/261 | 151/261 | 27/14, p = 0.06 | 15.6 s |
| BAAI/bge-reranker-v2-m3 | 48/261 | 148/261 | 25/15, p = 0.15 | 21.9 s |
| **cross-encoder/ms-marco-MiniLM-L-6-v2 (current)** | 51/261 | **138/261** | – | **1.6 s** |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 49/261 | 133/261 | 4/9, p = 0.27 | 2.4 s |
| BAAI/bge-reranker-base | 45/261 | 131/261 | 17/24, p = 0.35 | 6.5 s |
| none (search order) | 46/261 | 112/261 | 18/44, p = 0.001 | – |

Judge check: of the 174 gold answers in the pool, the judge labelled 61 "answers it", 85 "partly",
28 "no". It is strict, so Useful@3 is a lower bound; every reranker is judged by the same judge.

Decision: keep MiniLM-L6. No candidate passed rule 1 (significant duplicate gain) or rule 3
(CPU p95 at most +1 s); gte's +13 is not significant and it is ~10x slower.

Prompt v1 put an example label ("label": 0) in the reply format and the model copied it for
99% of pairs; it was replaced by v2 (no example, JSON schema with reason before label) plus a
calibration step on 40 known-correct answers that must pass before a full run.
