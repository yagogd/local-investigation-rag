# Corpus B: regression corpus (RAG and dense retrieval)

> **Frozen labels, development data.** The original evaluation preceded
> calibration and thesis checker improvements. Those changes used corpus B.
> Preserve its labels for regression testing. Use [corpus C](../corpus-c/README.md)
> for the independent 0.2.0 evaluation. Keep corpus-specific rules out of `src/`.
>
> - Created: 2026-12-10
> - `questions.json` sha256: `c2c72edb502ddbc8e76dacd13c2463a294773e1d5b7ee48871d118abb30db135`
> - `claims.json` sha256: `1c0492430b2228b40c3432f37cffb138f5616a5246e91db839733689eddc9f99`
>
> `tests/test_corpus_b_assets.py` fails if `questions.json` no longer matches
> the recorded checksum.

The pilot corpus (`.research-rag/`, concept drift papers) shaped the product
code. Corpus B covers a different topic and exercises cross-source queries.

## Contents

| Path | What it is |
|---|---|
| `manifest.json` | 12 arXiv papers: id, pinned version, title, authors, year, PDF URL, sha256, size |
| `fetch.py` | Downloads the PDFs into `.research-rag/corpus-b/papers/` (gitignored) and checks sha256 |
| `project/notes/` | 10 Obsidian notes of a fictional master's student (mostly Spanish, some English) |
| `project/code/` | The student's repository: Python retrieval code, `config.yaml`, `results/`, and `tex/` (thesis draft + bib) |
| `questions.json` | 53 labeled cases (43 answerable, 10 unanswerable) |
| `questions-calibration.json` | 40 development/calibration cases (15 answerable, 25 unanswerable); for abstention calibration, not a holdout |
| `claims.json` | 8 labeled claims in `tex/memoria.tex` (cited, uncited-but-supported, contradicted) for a future citation-audit feature |
| `config.toml` | research-rag configuration template for this corpus |
| `validate.py` | Checks the schema, references, gold quotes, absent terms and claims |

The PDFs are not committed (license and size). Each keeps its own arXiv
license.

### Papers

| File | Paper |
|---|---|
| `2004.04906.pdf` | Karpukhin et al. 2020, Dense Passage Retrieval for Open-Domain QA (DPR) |
| `2005.11401.pdf` | Lewis et al. 2020, Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG) |
| `2002.08909.pdf` | Guu et al. 2020, REALM |
| `2004.12832.pdf` | Khattab & Zaharia 2020, ColBERT |
| `2007.01282.pdf` | Izacard & Grave 2020, Leveraging Passage Retrieval with Generative Models (Fusion-in-Decoder) |
| `2104.08663.pdf` | Thakur et al. 2021, BEIR |
| `2112.09118.pdf` | Izacard et al. 2021, Unsupervised Dense IR with Contrastive Learning (Contriever) |
| `2212.10496.pdf` | Gao et al. 2022, Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE) |
| `2007.00808.pdf` | Xiong et al. 2020, ANCE |
| `2310.11511.pdf` | Asai et al. 2023, Self-RAG |
| `2112.04426.pdf` | Borgeaud et al. 2021, Improving LMs by Retrieving from Trillions of Tokens (RETRO) |
| `2307.03172.pdf` | Liu et al. 2023, Lost in the Middle |

Files use the bare arXiv id as the file name, so file names do not give away
title words.

### Student project

A fictional master's thesis (TFM) on hybrid BM25 + dense retrieval over a
university-regulations FAQ ("FAQ-UNI"). Elements that the questions use:

- `code/dense.py::maxsim_score` implements ColBERT's MaxSim scoring and
  `code/augment.py::make_positive_pair` implements Contriever-style independent
  cropping. Neither names its paper (code-to-paper linking). `dense.py`
  names DPR, and `bm25.py` and `evaluate.py` name BEIR.
- `results/run_2026-11-28.json` and `notes/Resultados experimentos.md` contain
  the same numbers (3 seeds: 13, 42, 2024).
- `notes/RGPD y datos del corpus.md` covers data protection, which no paper
  discusses.
- `tex/memoria.tex` has cited claims, claims that a corpus paper supports
  but that carry no citation, and one claim that contradicts its cited source
  (it says RAG retrains the document encoder and rebuilds the index; the RAG
  paper keeps both fixed). `claims.json` labels each claim.

## Question set schema

The file uses the evaluator's schema (`src/research_rag/evaluation.py`):
`query`, `expected_references`, optional `require_all_references`,
`forbidden_references`, `expected_phrases`, and `expected_evidence_phrases`.
The evaluator ignores these extra fields:

- `id`, `category`, `language` (`en`/`es`)
- `gold_quote`: `{reference: quote}`. The quote is copied from the source and
  backs up the answer. Hyphenated PDF line breaks appear as `"ap- proximately"`,
  which normalizes to the extracted `ap-\nproximately`.
- `absent_terms` and `unanswerable_reason` for unanswerable cases.

Reference formats: `papers:<path relative to the papers folder>`,
`notes:<path relative to project/notes>`, and `code:<path relative to project/code>`.

| Category | Count | Notes |
|---|---|---|
| paper_concept | 7 | Paraphrased theory questions, one paper each |
| paper_numeric | 10 | Exact numbers from the PDF text |
| method_detail | 6 | Training or inference details |
| notes | 5 | The student's plan, results, meetings, open questions and data protection |
| code | 4 | Config, functions and the thesis draft |
| cross_source | 5 | Code to paper, note to paper, tex to paper (contradiction), note to results JSON; `require_all_references` |
| comparison | 3 | Need two papers; `require_all_references` |
| near_miss | 3 | Answerable, with a `forbidden_references` near-miss paper |
| unanswerable | 10 | Absent metrics, invented method or author, plausible-but-absent facts, near-miss student facts |

## How the labels were checked

1. Every arXiv id was confirmed against its abstract page. `fetch.py
   --refresh-manifest` fills titles, authors and years from the page's
   `citation_*` metadata.
2. Each answer was read in the text that pypdf 6.9.2 extracts from the
   pinned PDF version, and the supporting sentence was copied into `gold_quote`.
3. `validate.py` checks the following:
   - The real `evaluate_retrieval` and `evaluate_answers` accept the file.
   - Every reference resolves to an existing file, and each paper is in the
     manifest with a matching sha256.
   - Every `gold_quote` and `expected_evidence_phrases` entry appears in its
     source under the evaluator's normalization (NFKC, casefold, whitespace
     removed).
   - No `absent_terms` entry appears as a whole word in any of the 12 PDFs or
     project files.
   - The tex and paper quotes in `claims.json` are present.
   On 2026-12-10 it reported 0 errors and checked 93 quotes.

See the [release report](../../docs/release-0.2.0.md) for historical results.

## How to run

From the root of a checkout (the main checkout keeps runtime data in
`.research-rag/`):

```powershell
python benchmarks/corpus-b/fetch.py                      # downloads 12 PDFs (~14.5 MB) and checks them
python benchmarks/corpus-b/validate.py                   # 0 error(s) expected
python benchmarks/corpus-b/validate.py --questions benchmarks/corpus-b/questions-calibration.json
New-Item -ItemType Directory -Force .research-rag/corpus-b/run/.research-rag
Copy-Item benchmarks/corpus-b/config.toml .research-rag/corpus-b/run/.research-rag/config.toml
Set-Location .research-rag/corpus-b/run
python -m research_rag sync
python -m research_rag evaluate ../../../benchmarks/corpus-b/questions.json --limit 3
python -m research_rag evaluate ../../../benchmarks/corpus-b/questions.json --answers
```

The app reads `.research-rag/config.toml` from the working directory
(`config.py`). Relative source paths in the template therefore resolve
against `.research-rag/corpus-b/run/`. The template uses the same Ollama models
as the pilot: `bge-m3:latest` embeddings on CPU and `qwen2.5:7b` for chat.
`answer_language` is left empty so answers follow the question's language.

Keep the PDF-folder source enabled. The 29 cases whose references are all
papers require the downloaded PDFs.

Use `python benchmarks/corpus-b/validate.py --skip-pdfs` to check only the
committed assets (this is what CI runs through pytest).

## check-thesis claims (`claims.json`)

`eval_check_thesis.py` scores `research-rag check-thesis` on the 8 labeled
draft claims. Run it from `.research-rag/corpus-b/run` (it runs the checker, or
pass `--report` with saved `check-thesis --json` output).

First measurement (2026-12-11, qwen2.5:7b, bge-m3, default reranker,
commit 026aeec, Ollama shared with another job):

| Label | n | label correct | label + gold paper |
|---|---|---|---|
| cited_supported | 3 | 2 | 2 |
| uncited_supported | 4 | 1 | 1 |
| contradicted | 1 | 0 | 0 |
| **overall** | 8 | 3 (0.375) | 3 (0.375) |

Misses: t05 and t06 were classified as the student's own method or result, so
they were never checked. For t04, no evidence passed the audit. For t02 and t08,
the cited paper resolved correctly, but no SUPPORTS/CONTRADICTS quote survived
verification. On unlabeled sentences there was one false flag: the cited RAG
sentence (line 9) timed out against Ollama, and the classifier had attached
another sentence's claim text to it. A fix that drops an extracted claim not
drawn from its own sentence was added after this run.
All four bib keys resolved by arXiv id. The run took 1070 s for 23 classified
sentences and 7 checked claims.

## Independent thesis development check

`project2/tex/capitulo.tex` is a separately authored Spanish draft, built from
PDF text without consulting the original labeled draft or the thesis checker.
`claims2.json` contains 16 independently labeled sentences: 4 cited supported,
4 uncited supported, 3 contradicted, 3 miscited, and 2 cited unsupported.
For miscited claims, `reference` names the paper supporting the true statement;
for cited unsupported claims, it names the cited paper and `paper_quote` gives
related context, not proof of absence. The absence of support requires human
review of the cited paper. Each record also has a source line and literal quote.
This is development data, not a held-out score. No model run was used to
create or validate it.

From the corpus-B run directory, score a saved report without running a model:

```powershell
python ../../../benchmarks/corpus-b/eval_check_thesis.py --report report.json --draft ../../../benchmarks/corpus-b/project2/tex/capitulo.tex --claims ../../../benchmarks/corpus-b/claims2.json
```

Run `python -m pytest -q tests/test_corpus_b_claims2.py` from the checkout root
with `PYTHONPATH=src`. PDF quote validation is skipped if the papers are not
present in `.research-rag/corpus-b/papers`; set `CORPUS_B_PAPERS` to use an
existing copy elsewhere. Quote matching validates transcription, not semantic
correctness or absence of support.
