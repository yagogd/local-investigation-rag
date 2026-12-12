---
title: Reading notes - Lost in the Middle
tags: [reading, long-context, generation]
paper: liu2023lost
date: 2026-11-04
---

# Reading notes: Lost in the Middle (Liu et al., 2023)

They move the gold document around inside the prompt (multi-document QA and a
synthetic key-value task). Accuracy is best when the relevant passage is first
or last and drops when it sits in the middle.

Implication for my generator:
- Do not just dump the top-20 fused chunks into the prompt in rank order and
  hope for the best. Options: keep fewer chunks (top-5), or put the best chunk
  first and the second best last.
- Also: they report that going from 20 to 50 retrieved documents barely helps
  the reader. Fits my plan of keeping the context short.

To discuss with my supervisor: does this also hold for qwen2.5:7b with Spanish
prompts? Nobody in my reading list tests Spanish. → [[Preguntas abiertas]]
