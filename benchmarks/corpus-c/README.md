# Corpus C: frozen holdout (urban air pollution and respiratory health)

> **FROZEN TEST SET. Retrieval measured once. Never used for tuning.**
> Do not change retrieval, ranking, prompts, thresholds or heuristics in
> response to any result on this set, do not read individual misses to decide
> what to fix, and do not add corpus-specific rules (file names, paper ids,
> phrases) to `src/`. Run it once, record the score and the commit. If it ever
> influences a change, it is development data from then on: say so here and
> build a new corpus for the next holdout.
>
> - Created: 2026-12-11
> - `questions.json` sha256: `1dcd507a2172e40a4fd32d96cb52646f2f2c62c940b5f6c491248b3cd78edbd4`
> - Measured on 2026-12-12 at [a5afe65](https://github.com/yagogd/local-investigation-rag/commit/a5afe65cc7f8b588a07f71f29311f3e0a38c6a6f).
>   The setup used `bge-m3:latest`, `qwen2.5:7b`, stemming and
>   `BAAI/bge-reranker-v2-m3` on CUDA with the default score floor.
>   The original answer run left no final report. The reported answer
>   metrics come from a repeat with unchanged settings and local checkpoints.
>   See the [release report](../../docs/release-0.2.0.md#retrieval-results).
>
> `tests/test_corpus_c_assets.py` fails if `questions.json` no longer matches
> the recorded checksum.

## Contents

| Path | What it is |
|---|---|
| `manifest.json` | 12 open-access papers `c01`-`c12` (7 Spanish, 5 English): metadata, license, PDF URL, sha256, size |
| `fetch.py` | Downloads the PDFs into `.research-rag/corpus-c/papers/` (gitignored) and checks sha256 |
| `project/notes/` | Obsidian notes of a fictional student (Spanish) |
| `project/code/` | The student's repository: R, Python, JSON results, `tex/` (thesis draft + bib) |
| `questions.json` | 50 labeled cases (40 answerable, 10 unanswerable), 18 in English and 32 in Spanish |
| `config.toml` | research-rag configuration for this corpus (`pypdf` parser) |
| `validate.py` | Checks schema, references, hashes, gold quotes and absent terms (parsing only, no models) |

PDFs are not committed. Each keeps its own license (see `manifest.json`).

## Questions

Same schema as corpus B (see `../corpus-b/README.md`). There is no `claims.json`.

| Category | Count |
|---|---|
| paper_concept | 5 |
| paper_numeric | 9 |
| method_detail | 6 |
| notes | 5 |
| code | 4 |
| cross_source (code, notes or thesis with a paper or each other) | 5 |
| comparison (two papers) | 3 |
| near_miss | 3 |
| unanswerable | 10 |

Spanish questions that expect a decimal ask for a decimal comma, because the
evaluator matches `expected_phrases` literally.

No question was dropped during review: all 109 gold quotes and evidence
phrases were found in the parsed text. Before any measurement, the review
moved 12 questions from Spanish to English and loosened a few
`expected_phrases` that depended on one particular wording.

Preflight with pypdf 6.9.2 exposed one difference in PDF spacing between
a letter and a number. The validator now uses the evaluator's existing
`quote_in` fallback for PDFs. All 109 checks passed. The source hashes,
questions, scoring rules and model prompts were unchanged.

## Fetch, sync and run once

From the root of a checkout (the main checkout keeps runtime data in
`.research-rag/`):

```powershell
python benchmarks/corpus-c/fetch.py       # downloads 12 PDFs (~11 MB) and checks sha256
python benchmarks/corpus-c/validate.py    # 0 error(s) expected
New-Item -ItemType Directory -Force .research-rag/corpus-c/run/.research-rag
Copy-Item benchmarks/corpus-c/config.toml .research-rag/corpus-c/run/.research-rag/config.toml
Set-Location .research-rag/corpus-c/run
python -m research_rag sync
python -m research_rag evaluate ../../../benchmarks/corpus-c/questions.json --limit 3
python -m research_rag evaluate ../../../benchmarks/corpus-c/questions.json --answers
```

The first measurement is complete. Any repetition is a reproduction or a
regression check. Use a new frozen dataset for future independent results.

`python benchmarks/corpus-c/validate.py --skip-pdfs` checks only the committed
assets.
