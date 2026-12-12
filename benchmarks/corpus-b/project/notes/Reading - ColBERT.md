---
title: Reading notes - ColBERT
tags: [reading, reranking, late-interaction]
paper: khattab2020colbert
date: 2026-10-21
---

# Reading notes: ColBERT (Khattab & Zaharia, 2020)

Middle ground between a bi-encoder and a cross-encoder: query and document are
encoded separately, but instead of one vector per text you keep **one vector
per token**. Relevance = for every query token, the best-matching document
token, summed over the query.

Why I care:
- Document token embeddings can be precomputed offline, so it is usable as a
  second stage on top of my hybrid run (see `rerank_tokens` in `dense.py`).
- My first try (seed 42 only) gave MRR@10 0.662 vs 0.641 for plain RRF, but the
  pipeline got 4.1x slower. Not enabled by default yet.

Open points:
- Storage: one vector per token blows up the index. For 1,480 chunks it is fine,
  but I should mention the cost in the thesis.
- They pad short queries with mask tokens; I did not do that. Try it?

Links: [[Resultados experimentos]], [[Preguntas abiertas]]
