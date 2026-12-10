# research-rag

Research assistant for querying **code**, **Obsidian notes**, **LaTeX** and
**Zotero papers** with cited evidence. It can index and answer locally with
Ollama, or synchronize to an existing AnythingLLM workspace.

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
pip install -e .
```

## Quick start

```powershell
ollama pull bge-m3
ollama pull qwen2.5:7b
research-rag setup --ollama
research-rag doctor
research-rag sync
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
The evaluation checks phrase presence, not full semantic entailment, so review
the cited excerpts for high-stakes claims. Pilot answer cases are in
`.research-rag/answer-cases.json`.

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

## Commands

| Command              | Description                                        |
| -------------------- | -------------------------------------------------- |
| `research-rag setup` | Interactive configuration (folders, Zotero, workspace, key) |
| `research-rag sync`  | Scan sources and sync changes (add/update/delete)  |
| `research-rag inventory --json` | List live sources, reference IDs and Zotero coverage |
| `research-rag status`| Show current sync state                            |
| `research-rag doctor`| Check environment and integrations                 |
| `research-rag reset` | Delete local sync state (AnythingLLM docs remain)  |

## Configuration

Everything lives in a local `.research-rag/` directory in the current working
directory:

```
.research-rag/
  config.toml    # project config (no secrets)
  secrets.toml   # AnythingLLM API key (gitignored)
  state.db       # SQLite sync state
  local-index.json # local Ollama index with passages and vectors
```

The API key can also be provided via the environment variable
`RESEARCH_RAG_ANYTHINGLLM_API_KEY` (this takes precedence over `secrets.toml`).

## How it works

1. **Scan** — walk the code and notes folders (honoring `.gitignore` and a
   hard-coded exclusion list) and query the Zotero Local API for the selected
   collection. Binary and oversized files (>1 MiB by default) are skipped.
2. **Normalize** — each file / note / paper becomes a `Document` with a stable
   id, a content hash, and a human-readable citation header embedded at the top
   of the text (`[source_type]`, `[path]`, `[project]`, tags, authors...). For
   papers, the body is the full text when Zotero has indexed it, otherwise the
   abstract, otherwise the metadata alone.
3. **Index** — Ollama embeds overlapping passages and reuses embeddings for
   unchanged passages. The new snapshot replaces the previous one only after
   the full scan and embedding pass succeed. The AnythingLLM backend compares
   document hashes against SQLite and synchronizes additions, updates and
   deletions through its Developer API.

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

## Development

```powershell
pip install -e ".[dev]"
pytest
```

GitHub Actions runs the test suite on Windows and Ubuntu. The ingestion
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

### TFG pilot on the local Windows machine

The local configuration is saved in `.research-rag/config.toml`. From the
repository root it uses:

| Source | Location |
| --- | --- |
| Obsidian notes | `.research-rag/obsidian-tfg-pilot/` (copy of the original `tfg` folder) |
| Synthetic code and thesis draft | `examples/tfg-pilot/` |
| Zotero | Personal library, independent imported collection `tfg-zotero-pilot`, key `GMAYJ7WY` |

Use the copied notes folder and the imported Zotero collection to add, edit or
remove pilot documents. The Zotero collection was exported as RDF with files,
notes and annotations enabled, then imported with new item IDs and copied
attachments. The export is stored under `.research-rag/tfg-zotero-pilot/`.

The pilot is configured with Ollama at `http://127.0.0.1:11434`. Use the
existing index from the repository root:

```powershell
python -m research_rag ask "¿Qué exactitud obtuvo el clasificador sintético y qué evaluación queda pendiente?"
python -m research_rag review
python -m research_rag literature "ADWIN" | Set-Content -Encoding utf8 matriz-evidencia.md
```

The synthetic experiment used seed 2718 and obtained 80% accuracy. An
independent evaluation is pending. With the local index created, only Ollama
is needed to query it. Open Zotero again when refreshing the index.

The pilot runs generation with Qwen2.5 7B and sets `embedding_on_cpu = true`
under `[backend]` so BGE-M3 and the chat model can stay loaded together on the
machine's 8 GB GPU. The models are installed locally and the project
configuration requests Spanish answers.

On this machine the Ollama server was started with
`OLLAMA_MAX_LOADED_MODELS=2` and `OLLAMA_NUM_PARALLEL=1`. If restarting
Ollama leads to repeated model reloads, exit the Ollama tray app and start
the server with these settings in PowerShell:

```powershell
$env:OLLAMA_MAX_LOADED_MODELS = "2"
$env:OLLAMA_NUM_PARALLEL = "1"
ollama serve
```

## Troubleshooting

- **"AnythingLLM is not reachable or the API key is invalid"** — confirm the
  base URL in `.research-rag/config.toml` (default `http://localhost:3001`) and
  that the API key is set.
- **"Zotero is not running or the Local API is unavailable"** — open Zotero and
  enable the Local API in Settings → Advanced. Zotero must be open during sync.
