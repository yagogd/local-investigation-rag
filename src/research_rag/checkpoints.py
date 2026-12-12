"""Private, opt-in checkpoints for long answer evaluations."""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from research_rag.evaluation import answer_with_context, evaluate_answers


def _scope(backend, cases: list[dict]) -> str:
    config = backend.config
    names = {config.embedding_model}
    if config.generation_provider == "ollama":
        names.update(filter(None, (config.chat_model, config.generation_model, config.generation_audit_model)))
    models = backend.client.models()
    # Include the actual prompts and retrieval implementation during editable
    # development, where two checkouts can report the same package version.
    code = sha256()
    root = Path(__file__).parent
    for path in sorted([*root.glob("*.py"), *root.glob("backends/*.py"), root / "abstention_presets.json"]):
        code.update(path.read_bytes())
    inputs = {
        "cases": cases, "config": asdict(config), "code": code.hexdigest(),
        "index": backend._store_meta(), "sources": backend.store.reference_hashes(),
        "models": {name: models.get(name) for name in names},
        "overrides": {k: v for k, v in os.environ.items()
                      if k.startswith(("RESEARCH_RAG_RERANK", "RESEARCH_RAG_NLI"))},
    }
    return sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()


def evaluate_resumable(backend, cases: list[dict], folder: Path, *, judge=None) -> dict:
    """Keep case order and multiplicity, even when two questions are identical."""
    directory = folder / _scope(backend, cases)
    directory.mkdir(parents=True, exist_ok=True)
    completed = 0
    reused = 0

    def ask(query: str) -> dict:
        nonlocal completed, reused
        path = directory / f"{completed:06d}.json"
        completed += 1
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(saved, dict) or "answer" not in saved
                    or saved.get("status") not in {"retrieved", "no_evidence"}):
                raise ValueError(f"Invalid evaluation checkpoint: {path.name}")
            reused += 1
            return saved
        answer = answer_with_context(backend, query)
        tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False)
        try:
            with tmp:
                json.dump(answer, tmp, ensure_ascii=False)
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        return answer

    result = evaluate_answers(ask, cases, judge=judge)
    result["checkpoints"] = {"reused": reused, "generated": completed - reused}
    return result
