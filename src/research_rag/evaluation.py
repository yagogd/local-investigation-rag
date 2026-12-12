"""Repeatable evaluation of retrieved references on labeled questions."""

from collections import Counter
from collections.abc import Callable

from research_rag.text import normalize_quote as _normalize, quote_in


def abstention_metrics(labels, abstained):
    """Precision and recall for unanswerable cases (positive = abstention)."""
    tp = sum(not answerable and refused for answerable, refused in zip(labels, abstained))
    fp = sum(answerable and refused for answerable, refused in zip(labels, abstained))
    fn = sum(not answerable and not refused for answerable, refused in zip(labels, abstained))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0}


def selective_metrics(cases):
    """Empirical AURC: mean prefix risk; confidence ties are evaluated together."""
    import math
    rows = [c for c in cases if c.get("confidence") is not None]
    if not rows:
        return {"aurc": None, "risk_at_coverage": {}, "coverage_vs_recall": []}
    rows.sort(key=lambda c: -c["confidence"])
    groups = []
    for row in rows:
        if not groups or groups[-1][0]["confidence"] != row["confidence"]:
            groups.append([])
        groups[-1].append(row)
    count = errors = found = 0
    answerable = sum(bool(c["expected_references"]) for c in rows)
    area = 0.0
    table = []
    for group in groups:
        count += len(group)
        errors += sum(not c["candidate_correct"] for c in group)
        found += sum(bool(c["expected_references"]) and c["candidate_correct"] for c in group)
        risk = errors / count
        area += len(group) / len(rows) * risk
        table.append({"threshold": group[0]["confidence"], "coverage": count / len(rows),
                      "risk": risk, "recall": found / answerable if answerable else 0.0})
    risk_at = {str(c): next((r["risk"] for r in table if r["coverage"] >= c), None)
               for c in (0.8, 0.9)}
    return {"aurc": area, "risk_at_coverage": risk_at, "coverage_vs_recall": table,
            "scored_cases": len(rows), "total_cases": len(cases)}


def evaluate_retrieval(
    retrieve: Callable[[str], list[dict]], cases: list[dict], limit: int,
) -> dict:
    if not isinstance(cases, list) or not cases:
        raise ValueError("Provide a non-empty JSON list of retrieval cases.")

    results = []
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each retrieval case must be an object.")
        query = case.get("query")
        expected = case.get("expected_references")
        forbidden = case.get("forbidden_references", [])
        require_all_references = case.get("require_all_references", False)
        if (
            not isinstance(query, str) or not query.strip()
            or not isinstance(expected, list) or not isinstance(forbidden, list)
        ):
            raise ValueError("Each case needs a query and lists of expected/forbidden references.")
        if type(require_all_references) is not bool:
            raise ValueError("require_all_references must be a boolean.")
        if any(
            not isinstance(reference, str) or not reference.strip()
            for reference in [*expected, *forbidden]
        ):
            raise ValueError("Expected and forbidden references must be non-empty strings.")
        retrieved = retrieve(query)
        debug = retrieved if isinstance(retrieved, dict) else {}
        hits = debug.get("results", []) if debug else retrieved
        references = [row["reference"] for row in hits]
        trace = debug.get("trace", [])
        candidates = [row["reference"] for row in trace] if trace else references
        signals = debug.get("signals") or (hits[0].get("signals", {}) if hits else {})
        confidence = debug.get("confidence") if debug else (hits[0].get("confidence") if hits else None)
        if confidence is None:
            confidence = signals.get("max_rerank_score")
        if confidence is None:
            confidence = signals.get("max_dense_similarity")
        candidate_correct = ((set(expected).issubset(candidates[:limit]) if require_all_references
                              else bool(set(candidates[:limit]).intersection(expected)))
                             and not bool(set(candidates[:limit]).intersection(forbidden))) if expected else False
        unexpected = sorted(set(references).intersection(forbidden))
        rank = next((i for i, ref in enumerate(references, 1) if ref in expected), None)
        missing = sorted(set(expected) - set(references)) if require_all_references else []
        passed = not unexpected and (
            not missing and bool(expected) if require_all_references
            else rank is not None if expected else not references
        )
        results.append({
            "query": query,
            "signals": signals, "confidence": confidence, "candidate_correct": candidate_correct,
            "expected_references": expected,
            "retrieved_references": references,
            "unexpected_references": unexpected,
            "first_relevant_rank": rank,
            "missing_references": missing,
            "passed": passed,
        })

    answerable = [case for case in results if case["expected_references"]]
    unanswerable = [case for case in results if not case["expected_references"]]
    reciprocal_ranks = [
        1 / case["first_relevant_rank"] if case["first_relevant_rank"] else 0.0
        for case in answerable
    ]
    false_references = sum(len(case["unexpected_references"]) for case in results)
    return {
        "limit": limit,
        "answerable_cases": len(answerable),
        "hits": sum(case["passed"] for case in answerable),
        "answerable_recall_at_limit": round(
            sum(case["first_relevant_rank"] is not None for case in answerable) / len(answerable), 4
        ) if answerable else 0.0,
        "mean_reciprocal_rank": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4)
        if reciprocal_ranks else 0.0,
        "unanswerable_cases": len(unanswerable),
        "false_matches": sum(not case["passed"] for case in unanswerable),
        "false_positive_rate": round(
            sum(not case["passed"] for case in unanswerable) / len(unanswerable), 4
        ) if unanswerable else 0.0,
        "unexpected_reference_count": false_references,
        "selective_prediction": selective_metrics(results),
        "abstention": abstention_metrics([bool(c["expected_references"]) for c in results],
                                         [not c["retrieved_references"] for c in results]),
        "cases": results,
    }


_FAILURE_LABELS = {
    "failure_stage": ("retrieval", "context", "generation", "validation", "screening", "audit"),
    "failure_reason": ("no_hits", "no_passages", "no_claims", "invalid_claims", "similarity",
                       "entailment", "audit_rejected"),
}


def _answer_failures(row: dict) -> list[str]:
    """Count each failing check once, without cascading errors on abstention."""
    if row["passed"]:
        return []
    if not row["answerable"]:
        return ["incorrect_non_abstention"]
    if not row["answered"]:
        return ["omission"]
    failures = [field for field in (
        "missing_references", "unexpected_references", "missing_phrases",
        "missing_evidence_phrases", "missing_claim_citations", "missing_claim_kinds",
        "missing_code", "missing_gap_notes",
    ) if row[field]]
    if not row["citation_structure_valid"]:
        failures.append("invalid_citations")
    return failures


def _claim_indexes(claim: object) -> list:
    if not isinstance(claim, dict):
        return []
    many = claim.get("citations")
    return many if isinstance(many, list) and many else [claim.get("citation")]


def answer_with_context(backend, query: str) -> dict:
    """Ask once and keep the passages the generator saw, for failure attribution."""
    answer = backend.ask(backend.config.workspace, query)
    context = getattr(backend, "last_context", None)
    return {**answer, "_context": context} if isinstance(context, list) else answer


def _failure_origin(answer: dict, row: dict, phrases: list, references: list,
                    evidence_phrases: dict, require_all: bool) -> str | None:
    """Say whether an answerable case was lost in retrieval, generation or verification.

    ``retrieval`` means the labeled evidence never reached the generator (this
    includes text lost during document extraction). ``verification`` means a
    check removed a claim carrying what was missing.
    """
    context = answer.get("_context")
    if not isinstance(context, list) or "verdict" in answer:
        return None

    def seen(reference: str) -> str:
        return "\n".join(item["excerpt"] for item in context if item["reference"] == reference)

    if evidence_phrases:
        available = all(
            quote_in(phrase, seen(reference))
            for reference, values in evidence_phrases.items() for phrase in values
        )
    else:
        found = [bool(seen(reference)) for reference in references]
        available = all(found) if require_all else any(found)
    if not available:
        return "retrieval"
    lost = [_normalize(phrase) for phrase in row["missing_phrases"] or phrases]
    removed = any(
        phrase in _normalize(item.get("statement", ""))
        for item in answer.get("rejected", []) for phrase in lost
        if item.get("reason") not in {"unknown_passage", "invalid_excerpt_ids", "malformed"}
    )
    # An unusable passage or excerpt id is the generator's slip, not a check's.
    slips = {"unknown_passage", "invalid_excerpt_ids", "malformed", "unrequested_proposal"}
    rejected = answer.get("rejected", [])
    checked = answer.get("failure_stage") in {"validation", "screening", "audit"} and not (
        rejected and all(item.get("reason") in slips for item in rejected)
    )
    return "verification" if removed or (not row["answered"] and checked) else "generation"


def evaluate_answers(
    ask: Callable[[str], dict], cases: list[dict], *,
    judge: Callable[[dict, dict], dict] | None = None,
) -> dict:
    """Score each query once. Coverage and conditional source match use answerable cases."""
    if not isinstance(cases, list) or not cases:
        raise ValueError("Provide a non-empty JSON list of answer cases.")
    results = []
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each answer case must be an object.")
        query = case.get("query")
        references = case.get("expected_references")
        forbidden = case.get("forbidden_references", [])
        phrases = case.get("expected_phrases", [])
        evidence_phrases = case.get("expected_evidence_phrases", {})
        claim_citations = case.get("expected_claim_citations", {})
        require_all_references = case.get("require_all_references", False)
        required_claim_kinds = case.get("required_claim_kinds", [])
        requires_code = case.get("requires_code", False)
        expected_missing = case.get("expected_missing", [])
        if (
            not isinstance(query, str) or not query.strip()
            or not isinstance(references, list) or not isinstance(forbidden, list)
            or not isinstance(phrases, list)
            or not isinstance(evidence_phrases, dict)
            or not isinstance(claim_citations, dict)
            or type(require_all_references) is not bool
            or type(requires_code) is not bool
            or not isinstance(required_claim_kinds, list)
            or not isinstance(expected_missing, list)
            or not all(
                isinstance(value, str) and value.strip()
                for value in [
                    *references, *forbidden, *phrases,
                    *evidence_phrases.keys(),
                    *(phrase for values in evidence_phrases.values()
                      if isinstance(values, list) for phrase in values),
                    *claim_citations.keys(), *claim_citations.values(),
                    *expected_missing,
                ]
            )
            or any(
                not isinstance(values, list)
                or not all(isinstance(value, str) and value.strip() for value in values)
                for values in evidence_phrases.values()
            )
            or not all(
                isinstance(kind, str) and kind in {"fact", "plan", "inference", "proposal"}
                for kind in required_claim_kinds
            )
        ):
            raise ValueError("Each answer case needs a query and lists of expected references and phrases.")
        if references and not phrases:
            raise ValueError("Answerable cases need at least one expected phrase.")
        answer = ask(query)
        evidence_value = answer.get("evidence", [])
        claims_value = answer.get("claims", [])
        evidence = evidence_value if isinstance(evidence_value, list) else []
        claims = claims_value if isinstance(claims_value, list) else []
        citation_indexes = [index for claim in claims for index in _claim_indexes(claim)]
        valid_citations = isinstance(claims_value, list) and bool(claims) and all(
            type(index) is int and 1 <= index <= len(evidence) for index in citation_indexes
        ) and all(isinstance(claim, dict) for claim in claims)
        used = (
            {evidence[index - 1]["reference"] for index in citation_indexes if valid_citations}
            if claims else {item["reference"] for item in evidence}
        )
        actual = _normalize(answer.get("answer") or "")
        missing = [phrase for phrase in phrases if _normalize(phrase) not in actual]
        cited_evidence = (
            [evidence[index - 1] for index in citation_indexes if valid_citations]
            if claims else evidence
        )
        missing_evidence_phrases = [
            f"{reference}: {phrase}"
            for reference, required in evidence_phrases.items()
            for phrase in required
            if not any(
                item.get("reference") == reference
                and quote_in(phrase, item.get("excerpt", ""))
                for item in cited_evidence
            )
        ]
        missing_claim_citations = [
            f"{phrase} -> {reference}"
            for phrase, reference in claim_citations.items()
            if not any(
                isinstance(claim.get("statement"), str)
                and _normalize(phrase) in _normalize(claim["statement"])
                and any(
                    type(index) is int and 1 <= index <= len(evidence)
                    and evidence[index - 1].get("reference") == reference
                    and isinstance(evidence[index - 1].get("excerpt"), str)
                    and quote_in(phrase, evidence[index - 1]["excerpt"])
                    for index in _claim_indexes(claim)
                )
                for claim in claims if isinstance(claim, dict)
            )
        ]
        gaps = _normalize(" ".join(answer.get("missing") or []))
        missing_gap_notes = [phrase for phrase in expected_missing if _normalize(phrase) not in gaps]
        matched = used.intersection(references)
        unexpected = sorted(used.intersection(forbidden))
        missing_references = (
            sorted(set(references) - used)
            if require_all_references or not matched else []
        )
        present_kinds = {claim.get("kind") for claim in claims if isinstance(claim, dict)}
        missing_claim_kinds = sorted(set(required_claim_kinds) - present_kinds)
        has_code = any(
            isinstance(claim, dict) and isinstance(claim.get("code"), str) and claim["code"].strip()
            for claim in claims
        )
        missing_code = requires_code and not has_code
        references_pass = (
            not missing_references if require_all_references else bool(matched)
        )
        passed = (
            answer.get("status") == "retrieved" and references_pass and not unexpected and not missing
            and not missing_evidence_phrases and not missing_claim_citations
            and not missing_claim_kinds
            and not missing_code and not missing_gap_notes and valid_citations
            if references else answer.get("status") == "no_evidence"
        )
        abstention_correct = (
            answer.get("status") == "no_evidence" if not references else None
        )
        row = {
            "query": query, "passed": passed, "status": answer.get("status"),
            "answerable": bool(references), "has_citations": bool(citation_indexes or evidence),
            "matched_references": sorted(matched), "missing_references": missing_references,
            "unexpected_references": unexpected,
            "missing_claim_kinds": missing_claim_kinds, "missing_phrases": missing,
            "missing_evidence_phrases": missing_evidence_phrases,
            "missing_claim_citations": missing_claim_citations,
            "missing_code": missing_code, "missing_gap_notes": missing_gap_notes,
            "answer_phrase_match": not missing if references else None,
            "citation_structure_valid": valid_citations if references else None,
            "citation_source_match": references_pass and not unexpected if references else None,
            "evidence_phrase_support": not missing_evidence_phrases if references else None,
            "evidence_phrase_labeled": bool(evidence_phrases) if references else False,
            "abstention_correct": abstention_correct,
            "answer": answer["answer"], "answered": answer.get("status") == "retrieved",
        }
        if answer.get("rejected"):
            row["rejected"] = answer["rejected"]
        row["failures"] = _answer_failures(row)
        if references and not passed:
            origin = _failure_origin(
                answer, row, phrases, references, evidence_phrases, require_all_references,
            )
            if origin:
                row["failure_origin"] = origin
        if judge is not None and references and row["answered"]:
            row["semantic"] = judge(case, answer)
        if "omission" in row["failures"]:
            for key, labels in _FAILURE_LABELS.items():
                if answer.get(key) in labels:
                    row[key] = answer[key]
        results.append(row)
    answerable = [case for case in results if case["answer_phrase_match"] is not None]
    answered = [case for case in answerable if case["answered"]]
    evidence_labeled = [case for case in answerable if case["evidence_phrase_labeled"]]
    unanswerable = [case for case in results if case["abstention_correct"] is not None]

    def rate(cases: list[dict], field: str) -> float | None:
        return round(sum(bool(case[field]) for case in cases) / len(cases), 4) if cases else None

    semantic = {}
    if judge is not None:
        judged = [case["semantic"] for case in answered]
        semantic = {
            # Omissions count against correctness; judge failures are reported apart.
            "semantic_correct_rate": (round(sum(j["verdict"] == "correct" for j in judged)
                                            / len(answerable), 4) if answerable else None),
            "semantic_counts": dict(Counter(j["verdict"] for j in judged)),
            "semantically_unsupported_answers": sum(j["supported"] is False for j in judged),
        }
    return {
        "passed": sum(case["passed"] for case in results), "total": len(results),
        "metrics": {
            **semantic,
            "failure_origin_counts": dict(Counter(
                row["failure_origin"] for row in results if "failure_origin" in row)),
            "answerable_cases": len(answerable),
            "answered_cases": len(answered),
            "omitted_cases": len(answerable) - len(answered),
            "answer_coverage": rate(answerable, "answered"),
            "citation_source_match_when_answered": rate(answered, "citation_source_match"),
            "failure_counts": dict(Counter(f for row in results for f in row["failures"])),
            **{f"{key}_counts": dict(Counter(row[key] for row in results if key in row))
               for key in _FAILURE_LABELS},
            "answer_phrase_match_rate": rate(answerable, "answer_phrase_match"),
            "citation_structure_validity": rate(answerable, "citation_structure_valid"),
            "citation_source_match": rate(answerable, "citation_source_match"),
            "evidence_phrase_support": rate(evidence_labeled, "evidence_phrase_support"),
            "abstention_accuracy": rate(unanswerable, "abstention_correct"),
            "unanswerable_cases": len(unanswerable),
            "abstention": abstention_metrics([c["answerable"] for c in results],
                                             [c["status"] == "no_evidence" for c in results]),
            "citation_false_positive_rate": (sum(c["has_citations"] for c in unanswerable) / len(unanswerable)
                                              if unanswerable else None),
        },
        "cases": results,
    }
