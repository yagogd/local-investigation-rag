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

## How to interpret the results

Recall counts questions for which at least one correct reference appears in
the first k results. A strict pass also requires all mandatory references
and excludes forbidden ones. MRR averages the reciprocal rank of the first
correct source, assigning zero to misses. A false match means retrieval
returned a source for an unanswerable question. This is measured before the
answer audit.

The pilot used private material. Its five local sets previously reached
56/57 recall at three with reranking. On corpus B the best recorded MRR at
three was 0.872 with 36/43 strict passes and four false matches in ten
unanswerable queries. Corpus B informed development and calibration.
SciFact evaluates retrieval over abstracts and excludes 112 claims without
annotated evidence. These datasets measure different tasks.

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

Run `python -m pip install -e ".[dev]"` and `python -m pytest -ra`.
For the model checks, install the reranker, pull `bge-m3:latest` and
`qwen2.5:7b`, then follow the [corpus B](../benchmarks/corpus-b/README.md#how-to-run)
instructions. Keep [corpus C](../benchmarks/corpus-c/README.md) frozen.
The [live smoke test](../README.md#development) uses a temporary library.

```powershell
python -m research_rag benchmark scifact --limit 5 --json
python -m research_rag benchmark scifact --limit 5 --rerank --json
```
