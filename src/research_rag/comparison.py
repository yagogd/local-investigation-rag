"""Compare generation models while every one of them reads the same retrieval."""
from __future__ import annotations

import copy
from dataclasses import replace

from research_rag.evaluation import answer_with_context, evaluate_answers

_RETRIEVAL_METHODS = ("retrieve_passages", "search", "search_expanded", "_reference_passages")


def compare_models(backend, cases: list[dict], models: list[str], *, judge=None) -> dict:
    """Evaluate each model on retrieval computed once with the configured backend.

    The citation auditor is held fixed too (the configured audit model, or the
    chat model), so differences come from generation alone.
    """
    models = list(dict.fromkeys(m.strip() for m in models if m.strip()))
    if not models:
        raise ValueError("Provide at least one generation model.")
    auditor = backend.config.generation_audit_model or backend.config.chat_model
    cache: dict[str, object] = {}

    def cached(name):
        original = getattr(backend, name)

        def call(*args, **kwargs):
            key = repr((name, args, sorted(kwargs.items())))
            if key not in cache:
                cache[key] = original(*args, **kwargs)
            return copy.deepcopy(cache[key])

        return call

    reports = {}
    for model in models:
        worker = copy.copy(backend)
        worker.config = replace(backend.config, generation_model=model,
                                generation_audit_model=auditor)
        for name in _RETRIEVAL_METHODS:
            setattr(worker, name, cached(name))
        reports[model] = evaluate_answers(
            lambda query: answer_with_context(worker, query), cases, judge=judge,
        )

    columns = ("answer_coverage", "citation_source_match_when_answered", "evidence_phrase_support",
               "abstention_accuracy", "semantic_correct_rate", "semantically_unsupported_answers",
               "failure_origin_counts")
    return {
        "audit_model": auditor,
        "summary": [
            {"model": model, "passed": report["passed"], "total": report["total"],
             **{key: report["metrics"][key] for key in columns if key in report["metrics"]}}
            for model, report in reports.items()
        ],
        "models": reports,
    }
