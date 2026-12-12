"""Repeatable evaluation of retrieved references on labeled questions."""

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


def evaluate_answers(ask: Callable[[str], dict], cases: list[dict]) -> dict:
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
        if (
            not isinstance(query, str) or not query.strip()
            or not isinstance(references, list) or not isinstance(forbidden, list)
            or not isinstance(phrases, list)
            or not isinstance(evidence_phrases, dict)
            or not isinstance(claim_citations, dict)
            or type(require_all_references) is not bool
            or type(requires_code) is not bool
            or not isinstance(required_claim_kinds, list)
            or not all(
                isinstance(value, str) and value.strip()
                for value in [
                    *references, *forbidden, *phrases,
                    *evidence_phrases.keys(),
                    *(phrase for values in evidence_phrases.values()
                      if isinstance(values, list) for phrase in values),
                    *claim_citations.keys(), *claim_citations.values(),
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
        citation_indexes = [
            claim.get("citation") for claim in claims if isinstance(claim, dict)
        ]
        valid_citations = isinstance(claims_value, list) and bool(claims) and all(
            type(index) is int and 1 <= index <= len(evidence) for index in citation_indexes
        ) and len(citation_indexes) == len(claims)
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
                isinstance(claim, dict)
                and isinstance(claim.get("statement"), str)
                and _normalize(phrase) in _normalize(claim["statement"])
                and type(claim.get("citation")) is int
                and 1 <= claim["citation"] <= len(evidence)
                and evidence[claim["citation"] - 1].get("reference") == reference
                and isinstance(evidence[claim["citation"] - 1].get("excerpt"), str)
                and quote_in(phrase, evidence[claim["citation"] - 1]["excerpt"])
                for claim in claims
            )
        ]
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
            and not missing_code and valid_citations
            if references else answer.get("status") == "no_evidence"
        )
        abstention_correct = (
            answer.get("status") == "no_evidence" if not references else None
        )
        results.append({
            "query": query, "passed": passed, "status": answer.get("status"),
            "answerable": bool(references), "has_citations": bool(citation_indexes or evidence),
            "matched_references": sorted(matched), "missing_references": missing_references,
            "unexpected_references": unexpected,
            "missing_claim_kinds": missing_claim_kinds, "missing_phrases": missing,
            "missing_evidence_phrases": missing_evidence_phrases,
            "missing_claim_citations": missing_claim_citations,
            "missing_code": missing_code,
            "answer_phrase_match": not missing if references else None,
            "citation_structure_valid": valid_citations if references else None,
            "citation_source_match": references_pass and not unexpected if references else None,
            "evidence_phrase_support": not missing_evidence_phrases if references else None,
            "evidence_phrase_labeled": bool(evidence_phrases) if references else False,
            "abstention_correct": abstention_correct,
            "answer": answer["answer"],
        })
    answerable = [case for case in results if case["answer_phrase_match"] is not None]
    evidence_labeled = [case for case in answerable if case["evidence_phrase_labeled"]]
    unanswerable = [case for case in results if case["abstention_correct"] is not None]

    def rate(cases: list[dict], field: str) -> float | None:
        return round(sum(bool(case[field]) for case in cases) / len(cases), 4) if cases else None

    return {
        "passed": sum(case["passed"] for case in results), "total": len(results),
        "metrics": {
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
