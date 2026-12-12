# research-rag

Research assistant for querying **code**, **Obsidian notes**, **LaTeX**,
**Zotero papers** and **folders of PDF papers** with cited evidence. It can
index and answer locally with Ollama, or synchronize to an existing
AnythingLLM workspace.

**Release 0.2.0** · [Release notes and verification](docs/release-0.2.0.md) ·
[Commands](#commands) · [Local web interface](#local-web-interface) ·
[Benchmark protocol](benchmarks/README.md)

Start with `sync` and `search` to check that your sources are indexed. Use
`ask` to get an answer with evidence. Read the quoted passage before citing
it. In particular, a retrieved source can be relevant without supporting the
claim, and an empty comparison cell does not establish that a paper omits a fact.

## Requirements

- Python 3.11+
- Ollama with the configured embedding and chat models, or AnythingLLM with a
  developer API key
- (Optional) an Obsidian vault folder for notes — no Obsidian API needed
- (Optional) Zotero Desktop running with the **Local API** enabled
  (Settings → Advanced → "Allow other applications on this computer to
  communicate with Zotero") for paper sources

## Install

```powershell
python -m pip install -e .
python -m research_rag --version
```

If your shell cannot find `research-rag`, use `python -m research_rag`
in its place in any command below. For example, run
`python -m research_rag setup --ollama` and `python -m research_rag doctor`.

For the local web interface and the retrieval configuration used in the
release evaluation, install `pip install -e ".[web,stemming,rerank]"`.
The reranker downloads a separate model on first use. Add `[mcp]` for
assistant integration or `[pdf]` for PyMuPDF.

PDF text is extracted with `pypdf`; PyMuPDF is used instead when installed.

## Quick start

```powershell
ollama pull bge-m3
ollama pull qwen2.5:7b
research-rag setup --ollama
research-rag doctor
research-rag sync
research-rag search "protocolo de evaluación"
research-rag ask "¿Qué se ha hecho ya y en qué documentos consta?"
```

For AnythingLLM, run `research-rag setup` with that backend running and
provide its developer API key when prompted.

An agent can also query the last synchronized project from the CLI:

```powershell
research-rag ask --json "¿Qué se ha hecho ya y en qué documentos consta?"
research-rag ask --json "¿Qué carencias detectas y qué experimentos propones para resolverlas?"
research-rag ask --json "Antes me dijiste [2] zotero:RL7G284K, ¿cuáles son los 5 métodos que se comparan?"
```

`ask` returns an `answer`, a `status`, and an `evidence` array. The Ollama
backend also returns individual `claims` with numbered citations, literal
quotes and file or Zotero locators. The app builds quotations from spans in
the retrieved text, screens unrelated factual claims and asks the model to
review the remaining claim–quote pairs. A `no_evidence` status yields a null
answer. Verify important claims
against the cited sources before using them in the TFG. Run `sync` after
source changes so subsequent queries can see them.

Local answers can include neighboring chunks from the same source and directly
called Python functions from the same file. Each quote uses the locator of its
own chunk. The `context_added` field in `ask --json` lists the chunks added
around the ranked results.

For claim checks such as `research-rag ask "Contrasta esta afirmación: ..."`,
the Ollama backend returns a verdict and labels each cited passage as supporting
or contradicting the claim. The text CLI now prints that relation next to the
citation; `--json` includes it in each evidence item.

## Research workflows

```powershell
research-rag sync --review
research-rag review --json
research-rag literature "validación experimental" > matriz-evidencia.md
```

`research-rag search --json "semilla exactitud"` retrieves evidence without
generating prose. With Ollama configured it searches the most recent local
index using multilingual embeddings. Use `--lexical` for live BM25 keyword
search on the source files and Zotero collection. If embedding generation fails
or vector search returns no supported passage, the indexed BM25 search is used
as a fallback. Compound and cross-source questions also use lexical queries
alongside vector results and fuse the rankings. `--lexical` remains available to
test BM25 on its own. Add `--debug` to inspect vector and BM25 ranks, scores,
query variants, selected passages and candidates omitted below the result limit.

Answers show the exact supporting excerpt, Zotero item title and bibliographic
item type (for example `webpage` or `journalArticle`) so web guides are not
mistaken for academic papers.
When a question includes a Zotero key such as `zotero:RL7G284K`, the answer is
restricted to that entry; if it is missing from the index, the assistant abstains.

`research-rag evaluate PATH --limit 3` reports reference hits and false matches
for a JSON array of cases. Each case takes a `query` and an
`expected_references` array with IDs from `inventory`. Use an empty array
for a question with no expected evidence. The reusable development and
independent holdout sets are documented in [`benchmarks/README.md`](benchmarks/README.md).
Keep the holdout out of tuning; its evaluator reports recall@limit, MRR,
false-positive rate on unanswerable questions and forbidden-source counts.
Cases may set `forbidden_references` to fail when retrieval includes a
known-irrelevant source.

Use `evaluate PATH --answers` with Ollama to measure generated answers
against citations and expected phrases. Answerable cases must also include
an `expected_phrases` array. Cases can add `expected_evidence_phrases`, mapping
source IDs to terms that must appear in that source's cited excerpt. This catches
answers that mention a required term but cite a passage that does not contain it.
Cases can also set `expected_claim_citations` to map a term in an answer claim to
the source that must support that claim.
These checks test phrase presence, not meaning, so review the cited excerpts
for high-stakes claims. Pilot answer cases are in `.research-rag/answer-cases.json`.

Answer reports say where each failed case was lost (`failure_origin`):
`retrieval` (the labeled evidence never reached the model), `generation` (it did,
and the model did not use it correctly) or `verification` (a check removed the
claim). Each removed claim is listed under `rejected` with its stage and reason.
`expected_missing` lists words that must appear among the gaps a partial answer
declares.

```powershell
research-rag evaluate cases.json --answers --judge qwen2.5:7b
research-rag evaluate cases.json --answers --generation-model qwen2.5:7b --generation-model llama3.2:latest
```

`--judge` adds a semantic grade by a local model, using `expected_answer` as the
reference. Treat it as a second signal: a 7B judge also makes mistakes.
`--generation-model` compares models while all of them read the same retrieved
passages and share one citation auditor.

A claim that combines sources cites each of them (`[1][2]`). A comparison that
arrives with one source is given the other side from the same answer, or dropped.
When the passages cover only part of a question, the answer says what is missing.

`sync --review` requests a review once synchronization finishes successfully.
`review` can also run against the existing index. It issues separate questions
about completed work, gaps in the available evidence and proposed next steps.
An objective or activity documented as pending is labeled as a plan.
Its JSON output contains one result per section, with the same evidence fields
as `ask`.

`literature` produces a Markdown table with source, coverage, method, finding
and limitations, followed by the retrieved Zotero excerpts. The topic is
optional. The matrix covers relevant papers retrieved for the query. Verify
each finding against the cited excerpt before using it in the TFG.

### Compare papers

```powershell
research-rag ask "Compare the training data and evaluation of Alpha and Beta" --deep --format markdown
```

Replace the example names with methods in your library. The local backend
uses up to 12 model calls to plan the comparison, extract literal quotations
and audit them. Set `[deep]` → `max_llm_calls` to lower the budget. A small
budget can leave gaps. The table shows available evidence by aspect. Use
`verify` to check a specific claim for contradictions. Use `--json` for the
raw matrix, evidence and trace, or `--format bibtex` for the cited sources.

Below the table, the report quotes limitations the authors state about their own
work (found by wording, not audited) and lists pairs of quotes from different
papers that may disagree. Check the conditions of each study before relying on a
pair. The plan of a question is cached, so repeated runs use the same entities
and aspects. To measure how much runs agree:

```powershell
python <checkout>/benchmarks/deep_stability.py "Compare Alpha and Beta" --runs 3
```

### Proactive digest of new papers

Every local `sync` compares the new snapshot with the previous one (per-reference
passage hashes) and appends what changed (added / updated / removed references by
source type) to `.research-rag/sync-log.jsonl`. `digest` turns the papers that are
new or substantially updated (at least 20% of passages changed) into a report:

```bash
research-rag digest                    # papers synced since the previous digest
research-rag digest --since 2026-12-01 # papers synced since a date
research-rag digest --paper papers:2004.04906.pdf --json   # force one paper
research-rag sync --digest             # sync, then digest this sync's changes
research-rag watch --interval 15       # poll: sync every 15 min, digest changes
```

For each paper the digest contains a card (contribution, method, key results,
limitations), the closest notes, code and thesis passages by embedding similarity
(best paper/project passage pair per item), audited connections, and at most five
**suggestions** (a citation for an existing claim, a baseline, an experiment, a
limitation, a dataset or a metric). Every statement cites an exact quote; a
connection or suggestion needs one quote from the paper *and* one from the
project, and an independent audit drops ungrounded or generic ones. With several
papers, a "Visión de conjunto" section lists shared project items, common themes
and tensions. Reports are saved as Markdown and JSON in `.research-rag/digests/`;
`digests/index.json` records which paper version was digested, so a paper is only
digested again when it changes (`--paper` always forces it). The first digest
only looks at the latest sync, and at most `--max-papers` (default 5) papers are
processed per run; the rest are queued for the next one.

### Audit a thesis draft (`check-thesis`)

```powershell
research-rag check-thesis tex/memoria.tex --out revision.md
research-rag check-thesis capitulo2.md --section "Estado del arte" --limit 20 --json
```

The command splits a LaTeX or Markdown draft into sentences, keeping the file,
line range and section path. It ignores the preamble, comments, figures, tables
and display math. It extracts citation keys from `\cite`, `\citep`, `\citet`,
`\parencite`, `\autocite` (and similar commands, multi-key included) and pandoc
`[@key]`. An LLM classifier, called in batches, separates claims that need
literature support from descriptions of your own method, results and plans. If
the classifier is unavailable, cue-word heuristics are used instead. Cited
sentences are always checked.

Citation keys are mapped to indexed papers (`papers:` and `zotero:`) through
the `.bib` files named by `\bibliography`/`\addbibresource` or placed next to
the draft. You can also pass them with `--bib`. Matching uses the DOI, the
arXiv id and normalized title similarity. Each claim is then checked with the
same audited SUPPORTS/CONTRADICTS verification as claim checking in `ask`, and
every piece of evidence is a literal quote:

- **cited claim**: passages from the cited paper(s) only. If they do not support
  the claim, the rest of the library is searched for a better source.
- **uncited claim**: hybrid search (with the reranker) over the paper library.
  If a paper supports the claim, the report suggests a ready-to-paste
  `\cite{key}` (or `[@key]`). If the paper is not in your `.bib`, it suggests a
  BibTeX stub.

Sentences that are not fully backed are examined part by part, which separates
sources that support **only part** of a sentence from sentences that **say more
than their source**. A proposed correction appears only if an independent audit
accepts it against literal quotes and it adds no new figure. The whole cited
paper is also scanned for opposing sentences and differing quantities.

The Markdown report (in Spanish) groups the findings into contradictions,
overstated and partially supported sentences, citations that do not support
their sentence, missing citations, claims with no
evidence in the library (look for new literature) and unresolved citation keys.
Each item shows the line, section, verdict, quote and page/section of the
source. `--json` returns the same data. Results are cached in
`.research-rag/cache/check-thesis.json`, keyed by sentence, cited sources and
index snapshot, so a re-run only checks sentences that changed (`--no-cache`
disables the cache). Each claim needs about three or four LLM calls, so use
`--limit` and `--section` to check a long thesis chapter by chapter. Review every
flag yourself: the verdicts come from a 7B local model.


### Code and papers (`links`, `coverage`, `implement`)

These commands need the local Ollama backend and an index synced with code and
papers (`papers:` PDFs or Zotero).

```powershell
research-rag links                       # every indexed Python function/class
research-rag links scoring.py            # one file
research-rag links scoring.py::token_score --json
research-rag coverage papers:smith2020.pdf    # or a Zotero key / title fragment
research-rag implement "implementa el método de puntuación del paper" --paper smith2020 --target scoring.py
research-rag implement "..." --target scoring.py --write   # only now is the file modified
```

- `links` builds a query from each function's signature, docstring, comments,
  identifiers (camelCase/snake_case split) and the math operations it calls,
  retrieves paper passages (dense + BM25, mild boost for method/approach/model
  sections, reranker when configured) and asks the chat model whether a passage
  describes the algorithm the code implements: `IMPLEMENTS`, `RELATED` or `NONE`,
  with the steps that match and differ ("paper normalizes embeddings, code does
  not"). The quote is a literal span of the passage (numbered excerpts) and every
  non-`NONE` verdict must pass a second, independent audit. Judgments are cached in
  `.research-rag/cache/links.json` per (code chunk hash, passage hash) and chat
  model, so a re-run only judges functions or passages that changed.
- `coverage` extracts the paper's key methods/components with quotes from its
  method sections and reports each as implemented (with `file:line`), partial /
  related, or missing, reusing the same audited, cached link judgments.
- `implement` retrieves method passages (from `--paper` or the whole library) and
  your related code (`--target` file or the most similar functions) and proposes
  Python whose every step cites a quote. The proposal is checked with
  `ast.parse`; libraries your project does not import, and calls to names defined
  nowhere, are flagged as warnings. The code is never executed and the output
  says so. With `--target` it prints a unified diff; files are written only with
  `--write`.

Treat the output as a reading aid: a link means the model and the audit agreed
that the quote describes the code's computation, not that the code is correct.

Measured once on the frozen corpus B (2026-12-11, qwen2.5:7b, no reranker
tuning; `benchmarks/corpus-b/eval_links.py`): 20 Python functions/classes, 60
judged pairs. Both labeled code-to-paper pairs from `questions.json` were found as
audited `IMPLEMENTS` (recall 2/2), with no `IMPLEMENTS` from a labeled function to
another paper. Three `IMPLEMENTS` links were predicted in total; the third
(`BM25Index` linked to a DPR passage that only states the BM25 parameters used as
a baseline) is a false positive, so precision against labels is 2/3. With only
two labeled pairs these numbers are indicative, not statistically meaningful. The
audit rejected all 10 proposed `RELATED` links and 3 of 6 proposed `IMPLEMENTS`.
One `coverage` run on the same corpus failed: for the paper whose scoring
operator the code implements, it picked passages from an
"Experimental evaluation > Methodology" section (the method-section filter
matches "methodology") and listed datasets and metrics as components, all
"missing". The implemented operator was not among them. Known gap:
experiment-setup sections must not count as method sections. The fix has not
been made, because the problem was observed on the frozen set.

## Commands

| Command              | Description                                        |
| -------------------- | -------------------------------------------------- |
| `research-rag setup` | Interactive configuration (folders, Zotero, workspace, key) |
| `research-rag sync`  | Scan sources and sync changes (add/update/delete)  |
| `research-rag search QUERY` | Retrieve ranked passages |
| `research-rag ask QUESTION` | Answer with audited citations, or compare papers with `--deep` |
| `research-rag verify CLAIM` | Check evidence for and against a statement |
| `research-rag literature TOPIC` | Build an evidence matrix from papers |
| `research-rag cite REFERENCE` | Export a bibliography |
| `research-rag review` | Review the indexed project |
| `research-rag serve` | Start the local web interface |
| `research-rag evaluate CASES` | Score retrieval or generated answers |
| `research-rag benchmark --help` | List public and synthetic evaluations |
| `research-rag digest` | Card, project links and suggestions for new papers |
| `research-rag watch` | Poll sources, sync on change and digest new papers |
| `research-rag inventory --json` | List live sources, reference IDs and Zotero coverage |
| `research-rag mcp` | Serve the local index to MCP clients over stdio |
| `research-rag status`| Show current sync state                            |
| `research-rag check-thesis PATH` | Audit a .tex/.md draft's claims and citations against the library |
| `research-rag links [PATH_OR_SYMBOL]` | Link code functions/classes to the paper passages they implement |
| `research-rag coverage REFERENCE` | Which methods of a paper are implemented in the code |
| `research-rag implement "REQUEST"` | Propose cited code from a paper method (`--paper`, `--target`, `--write`) |
| `research-rag doctor`| Check environment and integrations                 |
| `research-rag reset` | Delete local sync state (AnythingLLM docs remain)  |

## Use the research library from AI assistants

Install the optional MCP support with `pip install -e ".[mcp]"`. Set up and
sync an Ollama-backed research project before querying it. The server uses
the current directory to find `.research-rag/config.toml` and the local index.
Pass `--project PATH` to select the project explicitly when an assistant
launches the server from another directory. `research-rag-mcp --project PATH`
is an equivalent console command.

**Claude Code**. Register the server from the project folder.

```powershell
claude mcp add research-rag -- research-rag mcp
```

To select a fixed project, append `--project "/path/to/project"` to the server
command after `mcp`.

**Codex**. Add this to `~/.codex/config.toml`.

```toml
[mcp_servers.research-rag]
command = "research-rag"
args = ["mcp", "--project", "/path/to/project"]
tool_timeout_sec = 150
```

**Other stdio clients**, including Gemini CLI and Cursor, can use this JSON
in their MCP settings.

```json
{
  "mcpServers": {
    "research-rag": {
      "command": "research-rag",
      "args": ["mcp", "--project", "/path/to/project"]
    }
  }
}
```

Use the full path to the executable if the client launches with a different
`PATH`. Allow at least 120 seconds for a tool call if your client has a
configurable timeout and you use model-generated answers.

The assistant can use `search` for ranked passages, `ask` for cited answers,
`verify_claim` to check a statement, and `literature` to compare papers.
`list_sources` and `get_document_outline` provide references and passage
offsets for `get_passage`. These tools read the last synchronized index.
`status` and `research-rag://status` report the current index state.
Document resource URIs from `list_sources` open the first page of the outline.
The assistant should cite the literal excerpt with its document reference and
available locator. A result of `no_evidence` means the library didn't
substantiate the answer or verdict.

## Configuration

Everything lives in a local `.research-rag/` directory in the current working
directory:

```
.research-rag/
  config.toml    # project config (no secrets)
  secrets.toml   # AnythingLLM API key (gitignored)
  state.db       # SQLite sync state (AnythingLLM backend)
  index.db       # SQLite local index: passages, embeddings and full-text index
```

`index.db` holds one row per passage (reference, title, coverage, item type,
word offset, text and optional location metadata), one float32 vector per
distinct passage text and an FTS5 index used for BM25. It replaces the older
`local-index.json`: when `index.db` is missing and a `local-index.json` exists,
it is imported once, vectors included, so nothing has to be re-embedded. The
JSON file is left in place and ignored afterwards. `research-rag status` shows
the store path and its passage and embedding counts; `research-rag reset`
deletes both files.

The API key can also be provided via the environment variable
`RESEARCH_RAG_ANYTHINGLLM_API_KEY` (this takes precedence over `secrets.toml`).

A folder of PDFs (searched recursively, `.gitignore` honored) is configured
with:

```toml
[sources.papers]
path = "C:/Users/me/Papers"

[sources.zotero]
# optional, defaults to ~/Zotero; used to read attachment PDFs page by page
data_dir = "C:/Users/me/Zotero"
```

PDF papers are cited as `papers:<relative path>`. Questions that mention papers,
articles or studies search Zotero items and the PDF folder together.

### Cross-encoder reranking (optional)

Install the optional extra to rerank the fused dense+BM25 candidates with a
multilingual cross-encoder (`BAAI/bge-reranker-v2-m3`, Spanish and English):

```powershell
pip install -e ".[rerank]"
```

The model (about 2.3 GB) downloads from Hugging Face on first use and then
loads from the local cache, including offline. Without the extra, or if the
model cannot be loaded, the app prints one warning and keeps the fused order.
Reranking never stops a query from running.

```toml
[retrieval]
reranker = "BAAI/bge-reranker-v2-m3"  # or "none"; default: the model if the extra is installed
rerank_candidates = 30                # top fused passages rescored with the original question
rerank_device = "auto"                # auto | cpu | cuda
rerank_batch_size = 16
rerank_min_score = 0.005              # abstain (no_evidence) if the best sigmoid score is lower
context_headers = true               # include document metadata in embeddings and BM25; sync after changes
context_window_words = 450           # total words per ranked hit and its neighbors; 0 disables expansion
```

`auto` picks CUDA (fp16) only when more than about 2.5 GB of GPU memory is free
when the model loads. Otherwise it uses the CPU, so it does not compete with the
Ollama chat model. The environment variables `RESEARCH_RAG_RERANKER=none` and
`RESEARCH_RAG_RERANK_DEVICE=cpu` override the config for a single run. The
reranker uses the user's original question, not the LLM rewrites. It applies to
`ask`, `search` and `evaluate`, and `search --debug` shows each candidate's
`rerank` score. Claim verification keeps its plain top-3 context.

### Multilingual NLI verification (optional)

Install with `pip install -e ".[nli]"` and enable it in
`.research-rag/config.toml`:

```toml
[verification]
nli_model = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
nli_device = "cpu"  # cpu or auto
entail_accept = 0.80
contradict_accept = 0.80
borderline_low = 0.35
borderline_high = 0.95
```

In claim verification, NLI scores the literal quote against the claim. A
clear match can bypass the LLM audit. Opposing evidence must reach the
higher threshold to reverse a draft relation. The auditor reviews borderline
drafts and any new evidence NLI finds in the top three passages. The recall
pass sends at most one new sentence per passage and polarity to the audit.
For `check-thesis`, NLI is conservative and additive: low scores never veto
LLM-audited support or reverse a proposed relation. High entailment can accept
an LLM-proposed support passage from the library, but cited-source support
always goes through the LLM audit so a weak match cannot hide a miscitation.
A new sentence-level contradiction requires a high contradiction score, a
shared substantial entity term, and an LLM audit. The entity gate can miss
cross-language synonyms; the ordinary LLM verification remains available.

Answers also use NLI as a screen after cosine similarity for facts and
inferences, using `borderline_low` as the minimum entailment score. The
answer audit still checks relevance and citation quality.

The model loads on first use and is shared within the process. Expect a
first-use download of about 560 MB for the default model weights and about
1.1 GB of RAM for FP32 weights, plus runtime and batch overhead.
[Model files](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7/tree/main)

The default CPU setting leaves VRAM to Ollama. CPU latency depends on quote length and
the number of sentences scored. Recall can add work, while clear draft
evidence can save an LLM audit round trip.

New and existing configs default to `nli_model = "none"`. Set
`RESEARCH_RAG_NLI` to a model ID to enable NLI for one run or to `none` to
disable it. If the optional backend fails, verification falls back to the
existing audit and emits a warning. `research-rag benchmark scifact --product-answers`
honors the same setting and reports the requested model and the model used.
The thresholds above are provisional. Calibrate them on labeled development
data and keep frozen holdouts for evaluation.

### ONNX CPU backend for reranker and NLI (optional)

Both the cross-encoder reranker and the NLI scorer can run on ONNX Runtime
instead of PyTorch. This keeps them on the CPU, releases GPU memory for the
chat model, and allows dynamic int8 quantization:

```powershell
pip install -e ".[onnx]"
research-rag export-onnx --model reranker            # or --model nli
research-rag export-onnx --model reranker --quantize int8
```

The export uses `optimum` to write `model.onnx` (or `model-int8.onnx` after
dynamic int8 quantization) plus the tokenizer into `~/.cache/research-rag/onnx/<model>/`
(override with `RESEARCH_RAG_ONNX_DIR`) and a `metadata.json` sidecar recording
the source model, opset, quantization flag and creation time. Run the export
once per model on a machine with enough disk space for the weights.

```toml
[retrieval]
reranker_backend = "auto"  # auto | torch | onnx
rerank_threads = 4         # ONNX intra-op threads; default min(4, cpu_count)

[verification]
nli_backend = "auto"       # auto | torch | onnx
nli_threads = 4            # ONNX intra-op threads; default min(4, cpu_count)
```

`auto` uses ONNX when `onnxruntime` and an exported model are present, then
falls back to PyTorch, then to the fused order / existing verification, with one
warning. The ONNX and PyTorch backends share the same sigmoid (reranker) and
softmax (NLI) mapping and the same 512-token truncation, so scores and ordering
match on identical logits. Sessions load lazily and are shared within the
process; `close()` drops the session so the memory can be reclaimed. A
`RESEARCH_RAG_RERANK_BACKEND` / `RESEARCH_RAG_NLI_BACKEND` environment variable
overrides the config for a single run.

Expected trade-off (to be measured): int8 ONNX removes GPU contention with
`qwen2.5:7b` and should be several times faster than the PyTorch CPU path while
using roughly 300–600 MB of RAM per model. Measure p50/p95 latency and
Recall@5/MRR parity against the PyTorch backend on development data before
changing defaults.

## How it works

1. **Scan** — walk the code and notes folders (honoring `.gitignore` and a
   hard-coded exclusion list) and query the Zotero Local API for the selected
   collection. Binary and oversized files (>1 MiB by default) are skipped.
2. **Normalize** — each file / note / paper becomes a `Document` with a stable
   id, a content hash, and a human-readable citation header embedded at the top
   of the text (`[source_type]`, `[path]`, `[project]`, tags, authors...). For
   Zotero papers, the body is the text of the local PDF attachment (read page
   by page) when it can be found, else Zotero's full-text index, otherwise the
   abstract, otherwise the metadata alone. PDFs from the papers folder are
   always read page by page.
3. **Chunk** — documents are split along their structure: Python files by
   top-level function/class (`Class.method` for large classes) with line
   ranges, other code by blank-line-separated blocks, Markdown notes by heading
   path (`H1 > H2`), LaTeX by `\chapter`/`\section`/`\subsection`, and papers by
   detected section headings (Abstract, Introduction, Methods, Results,
   numbered headings such as `3.2 Experimental setup`, English and Spanish).
   Long sections are packed from paragraphs (~250 words, one short paragraph
   of overlap). Bibliography sections are not indexed. Each passage starts with
   `Title — Section` and records its section, PDF page and line range, so
   citations show `Sección: Results · p. 7` and locators such as
   `file:///…/model.py#L12-L40` or `file:///…/paper.pdf#page=7`.
4. **Index** — Ollama embeds overlapping passages into `.research-rag/index.db`.
   Embeddings are stored by passage-text hash and embedding model, so unchanged
   or duplicated passages are never embedded twice, and each finished batch is
   saved immediately: an interrupted sync resumes where it stopped. The new
   snapshot (passages, full-text index and metadata) replaces the previous one
   in a single SQLite transaction, only after the full scan and embedding pass
   succeed, so a failed sync leaves the previous index searchable. The
   AnythingLLM backend instead compares document hashes against `state.db` and
   synchronizes additions, updates and deletions through its Developer API.
5. **Retrieve** — the vector matrix is loaded once per process, and each query
   combines dense similarity over every passage with BM25 from the persistent
   FTS5 index (title, source hint and text, with the title weighted highest)
   through reciprocal-rank fusion. Nothing is rebuilt per query, so a library
   with tens of thousands of passages answers retrieval in well under a second,
   not counting the Ollama embedding call. `python scripts/bench_store.py`
   measures this on a synthetic 20,000-passage store.

Run `research-rag inventory --json` to check the current corpus without an
AnythingLLM connection. It prints references and metadata without document
bodies. A source scan error stops synchronization before applying any changes.
An unindexed Zotero attachment can still fall back to the abstract or metadata.

## Evaluate retrieval and answers

The repository includes two public evaluation entry points and a local
synthetic diagnostic set. No hand-written labels are needed to run them:

```powershell
python -m research_rag benchmark scifact
python -m research_rag benchmark litqa2
python -m research_rag benchmark generate-local --limit 100
python -m research_rag evaluate .research-rag/benchmarks/local-synthetic.json --answers
```

SciFact checks BM25 evidence retrieval over its public abstract corpus. LitQA2
checks whether the configured collection retrieves the DOI-matched paper and
reports collection coverage separately from recall. Neither public benchmark
alone tests the quality of answers over every research field. `generate-local`
creates questions from the current local index and saves each gold answer and
exact supporting quote with its citation. Both are checked against the source
passage, and the short gold answer must appear verbatim inside the quote. The generated examples
are still unreviewed and may contain errors; use them to diagnose regressions,
not as an independent score. More detail and metric scope are in
[`benchmarks/README.md`](benchmarks/README.md).

`python -m research_rag benchmark scifact --rerank` reranks the BM25 top-30 with
the configured cross-encoder and reports per-claim reranking latency.

### Measured effect of reranking (2026-12-10)

These are single runs on a Windows 11 laptop (RTX 4070 Laptop, 8 GB). The
reranker loaded on CUDA (`rerank_device = "auto"`) and shared the GPU with
Ollama.

SciFact dev, 188 claims with annotated evidence, 5,183 abstracts:

| Command | Recall@5 | MRR | Recall@10 | MRR (limit 10) |
| --- | --- | --- | --- | --- |
| `benchmark scifact --json --limit 5` / `--limit 10` (BM25) | 0.867 | 0.772 | 0.941 | 0.782 |
| same with `--rerank` (BM25 top-30 + bge-reranker-v2-m3) | 0.936 | 0.862 | 0.957 | 0.865 |

Reranking took 0.30 s median and 0.44 s mean per claim. The first call took
up to 27 s because it includes CUDA warm-up.

Local benchmarks: the five `benchmarks/retrieval-*.json` files together, limit 3,
57 answerable and 15 unanswerable cases. Both arms used the same LLM query
rewrites.

| | Recall@3 | MRR | Unanswerable false matches |
| --- | --- | --- | --- |
| Hybrid fusion only | 53/57 (0.930) | 0.842 | 0/15 |
| Fusion + reranker | 56/57 (0.982) | 0.903 | 0/15 |

The end-to-end CLI gives the same numbers:

| Command (`--limit 3`) | Recall@3 | MRR | Wall time, 15 cases |
| --- | --- | --- | --- |
| `$env:RESEARCH_RAG_RERANKER="none"; python -m research_rag evaluate benchmarks/retrieval-holdout.json` | 0.917 | 0.792 | 44 s |
| `python -m research_rag evaluate benchmarks/retrieval-holdout.json` (reranker on) | 1.000 | 0.875 | 79 s |
| same pair on `retrieval-validation4.json` | 0.909 to 1.000 | 0.864 to 0.955 | 38 s to 75 s |

The reranker-on wall times include loading the model once (about 15 s).

Per file, the reranker raised or kept recall and MRR on dev, validation,
validation4 and holdout. It lowered MRR on validation3 (1.000 to 0.917, with
the same recall). Reranking the top 30 passages took 1.75 s median per query on
the shared GPU, with 3.7 s mean and spikes up to 42 s while Ollama competed for
memory. On CPU alone it takes about 0.8 s per passage, roughly 25 s for 30
passages, so set `rerank_candidates` lower if you must use CPU.

Abstention threshold: the lowest best score of any answerable local case was
0.018. On SciFact, `rerank_min_score = 0.005` abstained on 0 of 188 claims
with evidence and on 4 of 112 claims without evidence. At 0.05 it would wrongly
drop 2 of 188 claims with evidence and 4 of 57 local answerable cases. The default is
therefore 0.005: it only rejects context that is clearly unrelated, and the
answer audit still filters the rest.

## Development

```powershell
pip install -e ".[dev]"
pytest
```

GitHub Actions runs the test suite on Windows and Ubuntu with Python 3.11
and 3.12. A separate job installs the wheel and checks its bundled assets. The ingestion
pipeline creates temporary code and notes, simulates a Zotero collection with
three papers and checks the initial sync, repeated sync, updates and deletions
against a simulated AnythingLLM API.

To also verify indexing and a cited answer with an actual AnythingLLM
instance, set `RESEARCH_RAG_SMOKE_BASE_URL` and `RESEARCH_RAG_SMOKE_API_KEY` and run:

```powershell
python -m pytest tests/test_ingestion_pipeline.py -k real_anythingllm
```

The instance needs embeddings and a chat model configured. The test uses
synthetic documents and simulated Zotero. It removes the tracked documents
after the run and leaves the isolated test workspace.

The Ollama smoke test creates an isolated local index and checks a cited
answer and abstention with real models:

```powershell
$env:RESEARCH_RAG_OLLAMA_SMOKE_URL = "http://127.0.0.1:11434"
$env:RESEARCH_RAG_OLLAMA_SMOKE_CHAT = "qwen2.5:7b"
python -m pytest -k real_ollama
```

### Example project

The synthetic code and thesis draft in `examples/tfg-pilot/` can be indexed
as a code source. The original pilot also used private notes and Zotero
attachments. Its historical scores depend on those sources. For a reproducible
exercise with code, notes, a thesis and papers, follow the
[corpus B setup](benchmarks/corpus-b/README.md#how-to-run).

On a laptop with limited GPU memory, set `embedding_on_cpu = true` under
`[backend]` to leave space for the chat model. CPU indexing uses batches of
four passages and saves each completed batch. If a sync fails, run
`research-rag sync` again to resume. The previous index stays available
until the new one is complete.

## Troubleshooting

- **"AnythingLLM is not reachable or the API key is invalid"** — confirm the
  base URL in `.research-rag/config.toml` (default `http://localhost:3001`) and
  that the API key is set.
- **"Zotero is not running or the Local API is unavailable"** — open Zotero and
  enable the Local API in Settings → Advanced. Zotero must be open during sync.

### Choosing a generation model

Embeddings and the index remain on Ollama. By default, generation also uses
Ollama and existing configurations need no changes. To use another
OpenAI-compatible server, add a `[generation]` section to
`.research-rag/config.toml` (keep `[backend]` configured for Ollama):

```toml
[generation]
provider = "openai_compatible"
base_url = "http://127.0.0.1:1234/v1" # LM Studio local server
model = "your-loaded-model"
audit_model = "your-verification-model" # optional; defaults to model
api_key_env = "RESEARCH_RAG_GENERATION_API_KEY" # optional for local servers
max_tokens = 1400
timeout = 180.0 # seconds
```

For llama.cpp server use `base_url = "http://127.0.0.1:8080/v1"`; for vLLM,
use `base_url = "http://127.0.0.1:8000/v1"`. Set `model` to the model name
served by that server. For a hosted OpenAI-compatible provider, use its HTTPS
`/v1` base URL and model identifier, and set the named environment variable
to the provider's API key. Alternatively put the key in the local
`.research-rag/secrets.toml` under `[generation]` as `api_key`; the environment
variable takes precedence. Never put the key in `config.toml`. Run
`research-rag doctor` to check the configured endpoint and model names.

**Privacy:** a hosted provider receives the retrieved passages and questions
sent for generation and verification; this content leaves your machine.
The default Ollama configuration stays local.

### PDF and experiment-result extraction

PDF pages are normalized for ligatures, line wrapping, and repeated margin text while retaining page locators. Install the optional `pdf` extra for PyMuPDF column and table extraction. Set `[sources.papers] parser` to `auto` (default), `pypdf`, `pymupdf`, or `pymupdf4llm`; the latter requires a separate installation. PyMuPDF and pymupdf4llm have AGPL/commercial licensing. The parser setting also applies to local Zotero PDFs. JSON, YAML, CSV and LaTeX tables include retrieval descriptions alongside literal source text and line locators. Existing indexes need a resync to pick up extraction changes.


### Abstention calibration

`research-rag evaluate benchmarks/retrieval-dev.json > evaluation-dev.json` records
retrieval signals and selective-prediction metrics. AURC is the empirical mean
prefix risk, grouping equal confidence scores; risk counts an accepted query as
wrong when its labeled retrieval fails, including unanswerable queries. The
coverage table shows retained fraction, risk, and recall over answerable cases.
Risk at 80% and 90% uses the first attainable coverage at or above the target.
Only cases with a confidence score enter these curves; the scored and total counts
are reported. Without a fitted model, reranker score, then dense similarity,
is used as the available ranking signal. Abstention precision, recall and F1
use unanswerability as the positive class and the actual final retrieval decision.
For `--answers`, the same metrics use `no_evidence`, and citation false-positive
rate is the fraction of unanswerable cases with returned citations or evidence;
it does not assess semantic citation entailment.

Fit on development data only, pairing output with the original labeled file:

```sh
python scripts/calibrate_abstention.py --dataset benchmarks/retrieval-dev.json evaluation-dev.json --max-fpr 0.1
```

The script verifies the dataset path and labels, uses deterministic stratified
out-of-fold predictions to choose an empirical false-positive-rate threshold,
and prints TOML for the optional `[retrieval.abstain_model]` configuration.
It refuses frozen holdout paths. Keep the output and its source dataset together:
the script cannot authenticate the provenance of an arbitrary copied JSON file.
The out-of-fold FPR is an estimate, not a guarantee for the final refit or a new
corpus. The model uses zero for unavailable signals. With no model configured,
the legacy anchor filter and reranker floor remain active. With a model, fuzzy
anchor coverage is a feature and specific unmatched names/codes still reject.
Evaluate on frozen holdouts only after configuration is fixed; never tune on them.

### Citation exports

Use `--format text|json|markdown|bibtex` with `ask`, `search`, `verify`, or
`literature`. Text remains the default; `--json` retains the existing raw output.
The new JSON format contains `answer`, `claims` with quoted citations,
`references`, and `abstained`. Markdown includes numbered references and page
numbers where available. To export indexed sources directly:

```sh
research-rag cite zotero:ITEMKEY papers:paper.pdf --format bibtex
research-rag cite zotero:ITEMKEY --format csl
research-rag cite zotero:ITEMKEY --format ris
```

The MCP `cite` tool returns citation records for exact indexed references.
Records use available Zotero or PDF metadata and fall back to source paths and
passage identifiers. Re-sync an older index to populate newly indexed metadata.


### Retrieval abstention

Set `[retrieval] abstention` to `"off"` (default), `"lenient"`, `"balanced"`, `"strict"`, or `"custom"`. The presets share a calibrated model and require an enabled reranker; otherwise they fall back to off with a warning. `custom` uses `[retrieval.abstain_model]`; an existing model block still works when the setting is omitted. Override a single CLI request with `--abstention LEVEL` on `ask`, `search`, or `verify`, or pass `abstention` to the MCP search or ask tool.

| Level | Threshold | Dev false-positive rate | Dev answerable recall |
|---|---:|---:|---:|
| Strict | 0.510541 | 14.3% | 93.1% |
| Balanced | 0.500247 | 20.0% | 93.1% |
| Lenient | 0.461210 | 28.6% | 93.1% |

These out-of-fold figures were calibrated on corpus-B development data and still need holdout confirmation. Regenerate the shipped model with:

```sh
PYTHONPATH=src python scripts/calibrate_abstention.py --pair benchmarks/calibration-data/b_rr.json:benchmarks/corpus-b/questions.json --pair benchmarks/calibration-data/b_cal_rr.json:benchmarks/corpus-b/questions-calibration.json --emit-presets src/research_rag/abstention_presets.json
```

### Local web interface

Install `pip install -e ".[web]"` and run `research-rag serve` (or `research-rag serve --port 8765`) from the configured project. Open http://127.0.0.1:8765. The offline interface offers cited questions, deep comparisons, passage search, claim verification, library synchronization and digest, and code-to-paper links and coverage. Switch language and theme in the header; press `/` to focus search and Enter to submit (Shift+Enter inserts a newline). The server binds only to loopback and uses the existing local index and configured research backend.

Source links open indexed PDFs at the cited page, including local Zotero PDF
attachments. Zotero entries indexed from an abstract or full-text cache have no
local PDF link. Run `sync` after upgrading an existing index to record its
attachment paths; these paths stay in the local index and are not returned by
the web API.
