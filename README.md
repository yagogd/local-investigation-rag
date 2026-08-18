# research-rag

Local-first ingestion tool that unifies **code**, **notes**, and (soon) **Zotero
papers** into a single context for an LLM, using [AnythingLLM](https://anythingllm.com)
as the RAG backend.

AnythingLLM is treated as a *backend*, not the core: this tool discovers,
normalizes, tracks and syncs your sources, while AnythingLLM handles embedding,
retrieval and chat.

> **Status:** V1 implements the code + notes sources end-to-end. Zotero support
> is the next milestone.

## Requirements

- Python 3.11+
- AnythingLLM running locally (Desktop or Docker) with a Developer API key
- (Optional) an Obsidian vault folder for notes — no Obsidian API needed

## Install

```powershell
pip install -e .
```

## Quick start

```powershell
# 1. Interactive configuration
research-rag setup

# 2. Preflight checks
research-rag doctor

# 3. Synchronize sources into AnythingLLM
research-rag sync
```

Then open AnythingLLM, select the workspace you chose during setup, and ask
questions. Answers cite readable paths like `src/models/lstm.py` or note titles.

## Commands

| Command              | Description                                        |
| -------------------- | -------------------------------------------------- |
| `research-rag setup` | Interactive configuration (folders, workspace, key) |
| `research-rag sync`  | Scan sources and sync changes (add/update/delete)  |
| `research-rag status`| Show current sync state                            |
| `research-rag doctor`| Check environment and integrations                 |

## Configuration

Everything lives in a local `.research-rag/` directory in the current working
directory:

```
.research-rag/
  config.toml    # project config (no secrets)
  secrets.toml   # AnythingLLM API key (gitignored)
  state.db       # SQLite sync state
```

The API key can also be provided via the environment variable
`RESEARCH_RAG_ANYTHINGLLM_API_KEY` (this takes precedence over `secrets.toml`).

## How it works

1. **Scan** — walk the code and notes folders, honoring `.gitignore` and a
   hard-coded exclusion list (`node_modules`, `.git`, `.venv`, ...). Binary and
   oversized files (>1 MiB by default) are skipped.
2. **Normalize** — each file becomes a `Document` with a stable id, a content
   hash, and a human-readable citation header embedded at the top of the text
   (`[source_type]`, `[path]`, `[project]`, tags...).
3. **Diff** — compare against SQLite state to produce `add` / `update` /
   `delete` / `skip`.
4. **Apply** — sync with AnythingLLM via its Developer API. A modification is
   `remove(old)` + `add(new)` (AnythingLLM has no in-place update).

## Development

```powershell
pip install -e ".[dev]"
pytest
```

## Troubleshooting

- **"AnythingLLM is not reachable or the API key is invalid"** — confirm the
  base URL in `.research-rag/config.toml` (default `http://localhost:3001`) and
  that the API key is set.
- **Zotero** — not yet implemented in V1.
