# Retrieval benchmarks

`retrieval-dev.json` is the development set copied from the earlier working
benchmark. It has already influenced retrieval changes. Use it to diagnose and
tune behavior; do not report it as an independent score.

`retrieval-validation.json` contains the first new evaluation set. It was used
to diagnose and improve this implementation, so treat it as additional
development data.

`retrieval-validation3.json` is another development set used to check title
matching and source-type diversity. It is also tuning data after its first run.

`retrieval-validation4.json` was used to refine exact-number passages, per-source
acronym grounding and clause-specific source coverage. It is development data.

`retrieval-holdout.json` is the fresh evaluation set created after those
changes. It includes English and Spanish paraphrases, cross-source questions,
code and paper lookups, a related-work false-positive case, absent metrics and
invented entities. Do not adjust retrieval against its individual misses after
running it; record the score and create a new holdout for the next tuning cycle.

Each answerable case lists one or more valid source references. Set
`require_all_references` when every source is necessary. A case may list
`forbidden_references` to check known false positives. An empty expected list
means the system must abstain. The evaluator reports recall@limit, MRR,
unanswerable false-positive rate, and forbidden-source counts.

Run from the repository root:

```powershell
python -m research_rag evaluate benchmarks/retrieval-dev.json --lexical
python -m research_rag evaluate benchmarks/retrieval-dev.json
python -m research_rag evaluate benchmarks/retrieval-validation.json --lexical
python -m research_rag evaluate benchmarks/retrieval-validation.json
python -m research_rag evaluate benchmarks/retrieval-validation3.json --lexical
python -m research_rag evaluate benchmarks/retrieval-validation3.json
python -m research_rag evaluate benchmarks/retrieval-validation4.json --lexical
python -m research_rag evaluate benchmarks/retrieval-validation4.json
python -m research_rag evaluate benchmarks/retrieval-holdout.json --lexical
python -m research_rag evaluate benchmarks/retrieval-holdout.json
```

`--lexical` measures BM25-only retrieval. Without it, a configured local Ollama
index uses vector and lexical rank fusion.

## Independent holdout result

Run on 2026-12-10 with `--limit 3` against the configured research corpus:

| Retrieval mode | Cases passed | Recall@3 | MRR | Abstention false-positive rate | Forbidden sources |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 only | 15/15 | 1.0000 | 0.9028 | 0/3 | 0 |
| Vector + BM25 (RRF) | 15/15 | 1.0000 | 0.9444 | 0/3 | 0 |

The holdout contains 12 answerable cases and 3 unanswerable cases. It includes
English and Spanish prompts, code and paper lookups, two multi-reference cases
(one spanning source types), a related-work exclusion and invented
entities/metrics. Scores are one run on
this corpus and should not be read as a general benchmark across collections.
