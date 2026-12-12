# Research RAG 0.2.0

This release brings the local library, CLI, web interface and MCP tools
together. It requires Python 3.11 or newer. [Installation and first
query](../README.md#install) · [Evaluation protocol](../benchmarks/README.md)

## What changed

- Index PDF folders, Zotero collections, notes, code and thesis drafts in
  SQLite. A failed sync leaves the previous snapshot searchable. Retry
  `sync` to reuse completed embedding batches.
- Search with dense vectors and BM25, optionally adding stemming, a
  multilingual reranker and calibrated abstention. Inspect supporting
  passages, page numbers and line ranges.
- Ask for cited answers, compare papers with `ask --deep`, check individual
  claims, audit a draft and export BibTeX, CSL-JSON or RIS. Comparisons
  export only evidence cited by visible cells.
- Run `serve` for the local web UI or `mcp` for read-only access from an
  assistant. Raw comparison traces stay out of web and MCP responses.

## Upgrade

1. Back up the project's hidden `.research-rag` directory. Keep it private.
2. From the checkout, run `python -m pip install -e ".[web,mcp,stemming,rerank]"`
   or select the extras you need. Check `research-rag --version`.
3. From the configured project directory, run `research-rag doctor` and
   `research-rag sync`. The latter refreshes passage metadata and records
   the paths of indexed Zotero PDF attachments. Reuse the existing configuration.
4. Run `research-rag search "a phrase from your sources"` and open one of the
   returned locations before relying on the library.

## Retrieval results

The [machine-readable results](../benchmarks/results/v0.2.0.json) contain
aggregate counts, model settings and question file checksums.

Measured on Windows with Python 3.12, December 12, 2026. SciFact used
5,183 abstracts. The reranker was `BAAI/bge-reranker-v2-m3` on CUDA, with
30 candidates per query. Corpus B used `bge-m3:latest` on CPU, cached
`qwen2.5:7b` query rewrites, stemming and the default score floor. The
optional calibrated abstention preset was off.

| Dataset and configuration | k | Any correct source | Strict passes | MRR | False matches |
|---|---:|---:|---:|---:|---:|
| SciFact dev, BM25 | 5 | 164/188 | 164/188 | 0.7765 | Excluded |
| SciFact dev, BM25 + reranker | 5 | 178/188 | 178/188 | 0.8637 | Excluded |
| Corpus B, hybrid + reranker | 3 | 40/43 | 36/43 | 0.8721 | 4/10 |
| Corpus C, hybrid + reranker | 3 | 34/40 | 31/40 | 0.7542 | 6/10 |

The reranker found a correct abstract for 14 more SciFact claims than
BM25 alone. The result also exceeds the [previously reported 93.6%](../README.md#measured-effect-of-reranking-2026-12-10)
on this split. This is a repeated development measurement. The score does
not measure generated answers or the correctness of a cited statement.

### How to interpret the results

Recall counts questions for which at least one correct reference appears in
the first k results. A strict pass also requires all mandatory references
and excludes forbidden ones. MRR averages the reciprocal rank of the first
correct source, assigning zero to misses. A false match means retrieval
returned a source for an unanswerable question. This is measured before the
answer audit.

Corpus C was evaluated once on [a5afe65](https://github.com/yagogd/local-investigation-rag/commit/a5afe65cc7f8b588a07f71f29311f3e0a38c6a6f)
using the same retrieval settings, with a fresh query cache. Its 27 documents
yielded 503 passages. The bilingual set is independent of development.
Retrieval found a relevant source for 85% of answerable questions. Six
false matches on ten unanswerable questions make search alone unreliable
for deciding whether the library supports an assertion.

The pilot used private material. Its five local sets previously reached
56/57 recall at three with reranking. On corpus B the best recorded MRR at
three was 0.872 with 36/43 strict passes and four false matches in ten
unanswerable queries. Corpus B informed development and calibration.
SciFact evaluates retrieval over abstracts and excludes 112 claims without
annotated evidence. These datasets measure different tasks.

### Generated answers on corpus C

The answer stage abstained on all 10 unanswerable questions, including
the six for which search had returned a source. It also abstained on 20
of the 40 answerable questions. Of the 20 answers produced, 17 met the
source requirements and eight met every scoring requirement. The overall
strict score was **18/50**, including the ten correct abstentions.

The evaluator checks normalized phrases, evidence excerpts, citation
structure and required sources. It can miss valid paraphrases. It does
not assess semantic correctness. If `ask` abstains, use `search` and
inspect the passages before concluding the library lacks evidence.

The original answer job reached all 50 queries but left no final report.
The answer figures come from one complete recovery run with the same code,
models, index and cached query rewrites. It saved each response locally
and used the standard `evaluate_answers` scorer. The retrieval figures
above come from the original run. No prompts, labels or thresholds changed.

### Draft checks

The [historical draft runs](../benchmarks/results/thesis-history.json) report
the same eight labeled statements. Run names identify local development
snapshots. The original reports and debug logs contain local paths and are
excluded from the public repository.

The best default run correctly identified the label and source for 6/8
statements. The conservative NLI run identified 4/8 labels and 3/8 sources
with the right label. NLI remains optional and disabled by default. On a
second 16-statement draft, the earlier default configuration identified
11 labels and nine label/source pairs, missing all three contradictions.
Treat these findings as review prompts. Check the original paper for
contradictions, unsupported claims and missing citations.

## Reproduction

On the release code, [GitHub Actions](https://github.com/yagogd/local-investigation-rag/actions/runs/48970045130)
passed on Windows and Ubuntu with Python 3.11 and 3.12. A separate job
installed the wheel and checked bundled assets. The Windows 3.12 run
with local PDFs, PyTorch and live Ollama passed 373 tests. The only skip
was live AnythingLLM, which requires an instance URL and API key.

Run `python -m pip install -e ".[dev]"` and `python -m pytest -ra`.
For the model checks, install the reranker, pull `bge-m3:latest` and
`qwen2.5:7b`, then follow the [corpus B](../benchmarks/corpus-b/README.md#how-to-run)
instructions. Keep [corpus C](../benchmarks/corpus-c/README.md) frozen.
The [live smoke test](../README.md#development) uses a temporary library.

```powershell
python -m research_rag benchmark scifact --limit 5 --json
python -m research_rag benchmark scifact --limit 5 --rerank --json
```
