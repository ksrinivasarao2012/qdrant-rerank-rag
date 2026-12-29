# Pending work — QdrantRERANK

Last updated: 2026-12-29. Suggested order: 8 → 11 → 4 → 5, then the rest.

## Must check soon
- [x] **1. Live app (Hugging Face Space)** — was failing with a ZeroGPU `AssertionError` (Hugging Face's GPU allocation, not our code). Done.
  - Optional later: move the Space to free CPU hardware and remove `@spaces.GPU` — the app doesn't need a GPU, and ZeroGPU adds queue waits, visitor quotas and these errors.

## Improve the project
- [x] **2. Better reranker** — done 2026-12-26: 6 rerankers on fixed pools, rules fixed beforehand. Kept MiniLM-L6 (gte +13 Useful@3, p = 0.06, ~10x slower). See README "Reranker study".
- [x] **3. Measure the real "useful answer" rate** — done: LLM judge (qwen2.5:7b, Colab). Useful@3 138/261 vs strict 51.
  - [ ] Optional: fill `evaluation/judge_human_check.csv` (50 rows) to check the judge against a person.
- [x] **3c. Question-body search** — tested 2026-12-29, rejected (pool 99 → 117, but Hit@3 51 → 48 / 57 / 52, none significant). See README "Tested and rejected".
- [ ] **3b. Human check of the duplicate review** — the 300-pair review was done by an LLM; a person should double-check the 47 non-SAME decisions in `evaluation/golden_duplicates_review.md`.
- [ ] **4. Re-run the full 309-query eval with the BGE query instruction on** — the overall 61% was measured before it was enabled.
- [ ] **5. Measure latency in the live app** — pool 20 made the eval slower; real app latency is unmeasured.

## From the original plan (Stage 2/4)
- [ ] **6. Tracing / observability** — Langfuse or Arize Phoenix: per-step latency, tokens, retrieved IDs and scores per question; thumbs up/down feedback.
- [ ] **7. Real BM25** — sparse side is TF-IDF (no term-frequency saturation, no length normalization). Needs re-indexing; A/B test first.
- [ ] **8. Faithfulness eval** — check that generated answers stick to the retrieved sources (inline citations + claim verification), not just retrieval recall.
- [ ] **9. Wire up negation filtering** — `extract_negation_words()` exists but nothing calls it; exclusions are handled only by the rewrite prompt.
- [ ] **10. Clean up `evaluation/`** — ~30 scripts; keep one eval CLI, move one-off scripts to `experiments/`.
- [ ] **11. CI** — run the pytest suite (81 tests) on every push with GitHub Actions; later add a small eval gate.

## Done
- [x] Quality review of all 300 duplicate pairs: 253 kept, 8 kept as `duplicate_vague`, 39 removed (2026-12-25).

## Small leftovers
- [ ] `evaluation/judge_pool_web.py` is untracked (old browser judging tool, replaced by `judge_useful.py`) — delete it or commit it.
- [ ] 4 `negation` cases in `golden_dataset.json` aren't negation questions (mislabelled) — fix the labels.
- [ ] 6 eval JSON files show as modified only because of line endings — add a `.gitattributes` or restore them.

## Current numbers (for reference)
| Benchmark | Recall@10 |
|---|---|
| `standard` (queries generated from gold posts) | 97/100 |
| Full 309-query suite (before query instruction) | 190/309 (61%) |
| Real-user duplicates (253 reviewed) | 89/253 (35%); Useful@3 138/261 (LLM judge) |
