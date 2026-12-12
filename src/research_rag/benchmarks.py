"""Public and locally generated benchmark helpers.

Public benchmark artifacts are cached under ``.research-rag/benchmarks`` and
never mixed into the hand-authored retrieval holdout.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
import tarfile
import time
from pathlib import Path
from urllib.parse import unquote

import httpx

from research_rag.backends.base import BackendError
from research_rag.evaluation import evaluate_retrieval
from research_rag.models import SourceType
from research_rag.normalize import build_document
from research_rag.retrieval import iter_passages, _tokens

LITQA2_URL = (
    "https://raw.githubusercontent.com/Future-House/LAB-Bench/"
    "998a8e0a40cf116c80e1b0e7a805ebb5fb9fa838/LitQA2/litqa-v2-public.jsonl"
)
LITQA2_LICENSE = "CC-BY-SA-4.0"
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SCIFACT_LICENSE = "CC-BY-NC-2.0"


def load_litqa2(cache_dir: Path, *, refresh: bool = False) -> list[dict]:
    """Download (once) and validate the official public LitQA2 split."""
    path = cache_dir / "litqa2-public.jsonl"
    if refresh or not path.exists():
        try:
            response = httpx.get(LITQA2_URL, timeout=60, follow_redirects=True)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"Could not download LitQA2: {exc}") from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    rows = []
    try:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            row = json.loads(line)
            if not all(isinstance(row.get(key), str) and row[key].strip()
                       for key in ("question", "ideal")):
                raise ValueError(f"row {line_number} is missing question or ideal")
            passage = row.get("key-passage")
            if passage is not None and not (
                isinstance(passage, str) and passage.strip()
                or isinstance(passage, list) and passage
                and all(isinstance(item, str) and item.strip() for item in passage)
            ):
                raise ValueError(f"row {line_number} has an invalid key-passage")
            if not isinstance(row.get("sources"), list) or not row["sources"]:
                raise ValueError(f"row {line_number} has no source papers")
            rows.append(row)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid LitQA2 cache at {path}: {exc}") from exc
    if not rows:
        raise ValueError(f"LitQA2 cache is empty: {path}")
    (cache_dir / "litqa2-source.json").write_text(json.dumps({
        "dataset": "LAB-Bench LitQA2 public split",
        "url": LITQA2_URL,
        "license": LITQA2_LICENSE,
        "retrieved_from_commit": "998a8e0a40cf116c80e1b0e7a805ebb5fb9fa838",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "case_count": len(rows),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows


def evaluate_litqa2_retrieval(
    rows: list[dict], documents: list, retrieve, *, limit: int = 5,
) -> dict:
    """Score DOI-grounded retrieval only for LitQA2 papers present in corpus.

    Reports corpus coverage separately: a missing benchmark paper is not counted
    as a retrieval miss. This makes the result useful for a personal Zotero set
    without disguising the benchmark's out-of-corpus limitation.
    """
    doi_to_refs: dict[str, set[str]] = {}
    for doc in documents:
        doi = _normalize_doi(str(doc.metadata.get("doi") or ""))
        if doi:
            doi_to_refs.setdefault(doi, set()).add(f"{doc.source_type.value}:{doc.source_key}")

    cases, covered_ids = [], []
    no_answer_count = sum(row["ideal"].strip().casefold() == "null" for row in rows)
    covered_no_answer_ids = []
    for row in rows:
        refs = set()
        for source in row["sources"]:
            doi = _normalize_doi(str(source))
            refs.update(doi_to_refs.get(doi, set()))
        if refs:
            if row["ideal"].strip().casefold() == "null":
                covered_no_answer_ids.append(row.get("id"))
                continue
            covered_ids.append(row.get("id"))
            cases.append({
                "query": row["question"],
                "expected_references": sorted(refs),
                "require_all_references": False,
            })

    report = evaluate_retrieval(retrieve, cases, limit) if cases else {
        "limit": limit, "answerable_cases": 0, "hits": 0,
        "answerable_recall_at_limit": 0.0, "mean_reciprocal_rank": 0.0,
        "unanswerable_cases": 0, "false_matches": 0, "false_positive_rate": 0.0,
        "unexpected_reference_count": 0, "cases": [],
    }
    report.update({
        "benchmark": "LAB-Bench LitQA2 public",
        "license": LITQA2_LICENSE,
        "benchmark_cases": len(rows),
        "answerable_benchmark_cases": len(rows) - no_answer_count,
        "no_answer_cases_excluded": no_answer_count,
        "covered_cases": len(covered_ids),
        "covered_no_answer_cases": len(covered_no_answer_ids),
        "corpus_coverage": round(
            len(covered_ids) / (len(rows) - no_answer_count), 4
        ) if len(rows) > no_answer_count else 0.0,
        "uncovered_cases": len(rows) - no_answer_count - len(covered_ids),
        "covered_case_ids": covered_ids,
        "score_scope": "retrieval among cases whose DOI is present in the configured corpus",
    })
    return report


def load_scifact(cache_dir: Path, *, refresh: bool = False) -> tuple[list, list[dict], str]:
    """Cache the official SciFact release and load its abstracts + dev claims."""
    archive_path = cache_dir / "scifact-data.tar.gz"
    if refresh or not archive_path.exists():
        try:
            response = httpx.get(SCIFACT_URL, timeout=90, follow_redirects=True)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"Could not download SciFact: {exc}") from exc
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        archive_path.write_bytes(response.content)
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            required = {"corpus.jsonl", "claims_dev.jsonl"}
            wanted = required | {"claims_train.jsonl"}
            content = {}
            for member in archive.getmembers():
                # Read only exact expected files, never extract untrusted paths.
                name = Path(member.name).name
                if name in wanted and member.isfile():
                    stream = archive.extractfile(member)
                    if stream:
                        content[name] = stream.read().decode("utf-8")
        if not required.issubset(content):
            raise ValueError("SciFact archive is missing corpus.jsonl or claims_dev.jsonl")
        corpus = [json.loads(line) for line in content["corpus.jsonl"].splitlines() if line.strip()]
        claims = [json.loads(line) for line in content["claims_dev.jsonl"].splitlines() if line.strip()]
        training_claims = [json.loads(line) for line in content.get("claims_train.jsonl", "").splitlines() if line.strip()]
    except (OSError, tarfile.TarError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid SciFact cache at {archive_path}: {exc}") from exc
    docs = []
    for row in corpus:
        abstract = row.get("abstract", [])
        body = " ".join(abstract) if isinstance(abstract, list) else str(abstract)
        docs.append(build_document(
            source_type=SourceType.ZOTERO,
            source_key=f"scifact-{row['doc_id']}",
            title=str(row.get("title") or row["doc_id"]),
            body=body,
            metadata={
                "coverage": "abstract", "item_type": "benchmark-paper",
                "abstract_text": body,
                "abstract_sentences": abstract if isinstance(abstract, list) else [body],
            },
            project="SciFact benchmark",
        ))
    (cache_dir / "scifact-source.json").write_text(json.dumps({
        "dataset": "SciFact official dev + corpus",
        "url": SCIFACT_URL,
        "license": SCIFACT_LICENSE,
        "archive_sha256": digest,
        "dev_claim_count": len(claims),
        "train_claim_count": len(training_claims),
        "corpus_document_count": len(docs),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if training_claims:
        (cache_dir / "scifact-claims-train.json").write_text(
            json.dumps(training_claims, ensure_ascii=False), encoding="utf-8",
        )
    return docs, claims, digest


def load_scifact_training_claims(cache_dir: Path) -> list[dict]:
    """Load the separately labeled SciFact train split for fresh local evaluation."""
    path = cache_dir / "scifact-claims-train.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"SciFact train split is unavailable in cache: {path}") from exc
    if not isinstance(rows, list) or not rows or any("evidence" not in row for row in rows):
        raise ValueError(f"Invalid SciFact train split cache: {path}")
    return rows


class RerankedRetriever:
    """Rerank a first-stage retriever's top ``depth`` hits with a cross-encoder.

    Records per-query wall time so benchmarks can report reranking latency.
    """

    def __init__(self, retriever, reranker, *, depth: int = 30):
        self.retriever = retriever
        self.reranker = reranker
        self.depth = depth
        self.seconds: list[float] = []

    def __call__(self, query: str, *, limit: int = 5) -> list[dict]:
        hits = self.retriever(query, limit=max(limit, self.depth))
        if not hits:
            return []
        start = time.perf_counter()
        scores = self.reranker.score(query, [f"{hit['title']}\n{hit['excerpt']}" for hit in hits])
        self.seconds.append(time.perf_counter() - start)
        for hit, score in zip(hits, scores, strict=True):
            hit["rerank_score"] = round(float(score), 4)
        order = sorted(range(len(hits)), key=lambda i: (-scores[i], -hits[i]["score"], i))
        return [hits[i] for i in order][:limit]

    def stats(self) -> dict:
        timings = sorted(self.seconds)
        if not timings:
            return {"rerank_queries": 0}
        return {
            "rerank_queries": len(timings),
            "rerank_seconds_mean": round(sum(timings) / len(timings), 4),
            "rerank_seconds_p50": round(timings[len(timings) // 2], 4),
            "rerank_seconds_max": round(timings[-1], 4),
        }


def evaluate_scifact_retrieval(claims: list[dict], documents: list, retrieve, *, limit: int = 5,
                               score_scope: str | None = None) -> dict:
    """Measure retrieval against annotated SciFact dev evidence abstracts."""
    cases = []
    for row in claims:
        evidence = row.get("evidence") or {}
        gold = [f"zotero:scifact-{doc_id}" for doc_id in evidence]
        if not gold:
            continue
        cases.append({
            "query": row["claim"],
            "expected_references": gold,
            "require_all_references": False,
        })
    report = evaluate_retrieval(retrieve, cases, limit) if cases else {
        "limit": limit, "answerable_cases": 0, "hits": 0,
        "answerable_recall_at_limit": 0.0, "mean_reciprocal_rank": 0.0,
        "unanswerable_cases": 0, "false_matches": 0, "false_positive_rate": 0.0,
        "unexpected_reference_count": 0, "cases": [],
    }
    report.update({
        "benchmark": "SciFact dev retrieval",
        "license": SCIFACT_LICENSE,
        "claim_count": len(claims),
        "evidence_labeled_cases": len(cases),
        "unanswerable_claims_excluded": len(claims) - len(cases),
        "corpus_documents": len(documents),
        "score_scope": score_scope or "BM25 lexical retrieval over the official SciFact abstract corpus",
    })
    return report


def evaluate_scifact_answers(
    claims: list[dict], documents: list, retriever: _PreparedBM25, client, model: str,
    *, limit: int = 5, max_cases: int | None = None, skip_cases: int = 0,
    cache_path: Path | None = None,
    refresh_cache: bool = False,
) -> dict:
    """Run answer-and-citation evaluation using SciFact's expert-labeled claims."""
    docs = {f"zotero:scifact-{doc.source_key.removeprefix('scifact-')}": doc for doc in documents}
    cache: dict[str, dict] = {}
    if cache_path and cache_path.exists() and not refresh_cache:
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}

    schema = {
        "type": "object", "required": ["assessments"],
        "properties": {
            "assessments": {
                "type": "array", "maxItems": limit,
                "items": {
                    "type": "object",
                    "required": ["document_id", "relation", "sentence_indices"],
                    "properties": {
                        "document_id": {"type": "string"},
                        "relation": {
                            "type": "string",
                            "enum": ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"],
                        },
                        "sentence_indices": {
                            "type": "array", "items": {"type": "integer"}, "maxItems": 3,
                        },
                    },
                },
            },
        },
    }
    system = (
        "Assess EACH retrieved abstract separately against the scientific claim. Return one "
        "assessment for every document, using its exact document_id. relation must be SUPPORT "
        "when the abstract's findings agree with the claim, CONTRADICT only when findings "
        "directly oppose it, and NOT_ENOUGH_INFO when it is silent or irrelevant. Silence is "
        "never contradiction. Compare direction, population, outcome, and conditions. For a "
        "Treat NOT_ENOUGH_INFO as the default. Use SUPPORT or CONTRADICT only when the cited "
        "sentence directly states evidence about the same specific intervention or exposure, "
        "population, outcome, and direction as the claim. Shared terminology or a related "
        "mechanism is not enough; do not transfer a finding from a different intervention, "
        "population, or outcome. Ignore background statements unless they directly establish "
        "the claim. For a SUPPORT or CONTRADICT assessment, always choose at least one numbered "
        "sentence from that same abstract that directly establishes the relation; for "
        "NOT_ENOUGH_INFO use an "
        "empty sentence_indices list. Do not omit a document. Sentence indices refer to the "
        "numbered sentences in that document. Example: claim 'X increases Y', sentence 'X did "
        "not change Y' => CONTRADICT. Claim 'X changes Y', abstract does not mention Y => "
        "NOT_ENOUGH_INFO. Return only the required JSON."
    )
    if skip_cases or max_cases and max_cases < len(claims):
        grouped = {label: [] for label in ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")}
        for claim in claims:
            grouped[_scifact_gold_verdict(claim)].append(claim)
        stratified = []
        while any(grouped.values()):
            for label in grouped:
                if grouped[label]:
                    stratified.append(grouped[label].pop(0))
        selected = stratified[skip_cases:skip_cases + max_cases if max_cases else None]
    else:
        selected = claims
    results = []
    for row in selected:
        expected_labels = {
            item.get("label")
            for entries in (row.get("evidence") or {}).values()
            for item in entries
            if item.get("label") in {"SUPPORT", "CONTRADICT"}
        }
        gold_verdict = _scifact_gold_verdict(row)
        gold_refs = {
            f"zotero:scifact-{doc_id}"
            for doc_id, entries in (row.get("evidence") or {}).items()
            if any(item.get("label") in expected_labels for item in entries)
        }
        retrieved = retriever(row["claim"], limit=limit)
        retrieved_refs = [item["reference"] for item in retrieved]
        fingerprint = hashlib.sha256(json.dumps({
            "id": row["id"], "claim": row["claim"], "gold": gold_verdict,
            "retrieved": [
                [item["reference"], item.get("excerpt", "")]
                for item in retrieved
            ],
            "model": model, "prompt": "scifact-per-document-relation-evidence-v7", "limit": limit,
        }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        cached = cache.get(str(row["id"]))
        if isinstance(cached, dict) and cached.get("fingerprint") == fingerprint:
            result = cached
        else:
            abstracts = {}
            for item in retrieved:
                doc = docs[item["reference"]]
                sentences = doc.metadata.get("abstract_sentences") or [item.get("excerpt", "")]
                abstracts[item["reference"]] = [
                    str(sentence).strip() for sentence in sentences if str(sentence).strip()
                ]
            context = "\n\n".join(
                f"[{item['reference']}] {item.get('title', '')}\n" + "\n".join(
                    f"({index}) {sentence}"
                    for index, sentence in enumerate(abstracts[item["reference"]], 1)
                )
                for item in retrieved
            ) or "No abstracts were retrieved."
            prompt = f"CLAIM:\n{row['claim']}\n\nRETRIEVED ABSTRACT PASSAGES:\n{context}"
            output = client.chat(model, system, prompt, schema)
            raw_assessments = output.get("assessments", [])
            if not isinstance(raw_assessments, list):
                raw_assessments = []
            selections = []
            invalid_selection_count = 0
            assessments = []
            for selection in raw_assessments:
                if not isinstance(selection, dict):
                    invalid_selection_count += 1
                    continue
                reference = str(selection.get("document_id", "")).strip().strip("[](){}<>` ")
                relation = str(selection.get("relation", "")).upper().replace(" ", "_")
                if relation not in {"SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"}:
                    invalid_selection_count += 1
                    continue
                indices = selection.get("sentence_indices", [])
                if reference not in retrieved_refs or reference in {a["document_id"] for a in assessments} or not isinstance(indices, list):
                    invalid_selection_count += 1
                    continue
                sentences = abstracts.get(reference, [])
                valid_indices = sorted({
                    index for index in indices
                    if type(index) is int and 1 <= index <= len(sentences)
                })
                if relation != "NOT_ENOUGH_INFO" and not valid_indices:
                    invalid_selection_count += 1
                    relation = "NOT_ENOUGH_INFO"
                if relation == "NOT_ENOUGH_INFO":
                    valid_indices = []
                assessments.append({"document_id": reference, "relation": relation})
                if relation != "NOT_ENOUGH_INFO" and valid_indices:
                    selections.append({
                        "document_id": reference,
                        "sentence_indices": valid_indices,
                        "quote": " ".join(sentences[index - 1] for index in valid_indices),
                    })
            relations = {assessment["relation"] for assessment in assessments}
            if "SUPPORT" in relations and "CONTRADICT" in relations:
                predicted = "NOT_ENOUGH_INFO"
            elif "CONTRADICT" in relations:
                predicted = "CONTRADICT"
            elif "SUPPORT" in relations:
                predicted = "SUPPORT"
            else:
                predicted = "NOT_ENOUGH_INFO"
            if len(assessments) != len(retrieved_refs):
                invalid_selection_count += len(retrieved_refs) - len(assessments)
            cited = list(dict.fromkeys(item["document_id"] for item in selections))
            valid_cited = cited if predicted != "NOT_ENOUGH_INFO" else []
            result = {
                "id": row["id"], "claim": row["claim"], "gold_verdict": gold_verdict,
                "model_verdict": predicted,
                "predicted_verdict": predicted, "gold_evidence": sorted(gold_refs),
                "retrieved_references": retrieved_refs, "cited_references": cited,
                "evidence_selections": selections,
                "model_evidence_selections": raw_assessments,
                "document_assessments": assessments,
                "evidence_quote_validity": invalid_selection_count == 0,
                "valid_cited_references": valid_cited,
                "citation_hit": bool(set(valid_cited).intersection(gold_refs)),
                "correct": predicted == gold_verdict,
                "citation_ids_valid": invalid_selection_count == 0,
                "invalid_selection_count": invalid_selection_count,
                "unanswerable_citation": gold_verdict == "NOT_ENOUGH_INFO" and bool(selections),
                "fingerprint": fingerprint,
            }
            cache[str(row["id"])] = result
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        results.append(result)

    verdicts = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")
    per_class = {}
    f1_values = []
    for verdict in verdicts:
        subset = [item for item in results if item["gold_verdict"] == verdict]
        true_positive = sum(item["predicted_verdict"] == verdict for item in subset)
        predicted_count = sum(item["predicted_verdict"] == verdict for item in results)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / len(subset) if subset else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[verdict] = {
            "count": len(subset), "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4),
        }
        if subset:
            f1_values.append(f1)
    answerable = [item for item in results if item["gold_verdict"] != "NOT_ENOUGH_INFO"]
    unanswerable = [item for item in results if item["gold_verdict"] == "NOT_ENOUGH_INFO"]
    citations = [reference for item in answerable for reference in item["valid_cited_references"]]
    correct_citations = [reference for item in answerable
                         for reference in item["valid_cited_references"]
                         if reference in item["gold_evidence"]]
    total = len(results)
    answerable_retrieval = [item for item in results if item["gold_verdict"] != "NOT_ENOUGH_INFO"]
    retrieval_hits = [
        item for item in answerable_retrieval
        if set(item["retrieved_references"]).intersection(item["gold_evidence"])
    ]
    reciprocal_ranks = []
    for item in answerable_retrieval:
        rank = next((i for i, reference in enumerate(item["retrieved_references"], 1)
                     if reference in item["gold_evidence"]), None)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
    return {
        "benchmark": "SciFact dev RAG answer evaluation",
        "model": model,
        "retrieval": "BM25 top-k over 5,183 official abstracts",
        "retrieval_evidence_recall_at_k": round(len(retrieval_hits) / len(answerable_retrieval), 4)
        if answerable_retrieval else None,
        "retrieval_evidence_mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4)
        if reciprocal_ranks else None,
        "limit": limit,
        "evaluated_cases": total,
        "dataset_cases": len(claims),
        "excluded_cases": len(claims) - total,
        "accuracy": round(sum(item["correct"] for item in results) / total, 4) if total else 0.0,
        "macro_f1": round(sum(f1_values) / len(f1_values), 4) if f1_values else 0.0,
        "per_class": per_class,
        "abstention_accuracy": round(
            sum(item["predicted_verdict"] == "NOT_ENOUGH_INFO" for item in unanswerable)
            / len(unanswerable), 4,
        ) if unanswerable else None,
        "abstention_precision": per_class["NOT_ENOUGH_INFO"]["precision"],
        "answerable_claim_citation_recall": round(
            sum(item["citation_hit"] for item in answerable) / len(answerable), 4,
        ) if answerable else None,
        "citation_precision": round(len(correct_citations) / len(citations), 4) if citations else None,
        "citation_id_validity": round(
            sum(item["citation_ids_valid"] for item in results) / total, 4,
        ) if total else 0.0,
        "mean_document_assessment_coverage": round(
            sum(
                len(item.get("document_assessments", [])) / len(item["retrieved_references"])
                if item["retrieved_references"] else 0.0
                for item in results
            ) / total,
            4,
        ) if total else 0.0,
        "answerable_evidence_selection_rate": round(
            sum(bool(item["evidence_selections"]) for item in answerable) / len(answerable), 4,
        ) if answerable else None,
        "evidence_quote_validity": round(
            sum(item["evidence_quote_validity"] for item in results) / total, 4,
        ) if total else 0.0,
        "unanswerable_false_citation_rate": round(
            sum(item["unanswerable_citation"] for item in unanswerable) / len(unanswerable), 4,
        ) if unanswerable else None,
        "results": results,
    }


def evaluate_scifact_product_answers(
    claims: list[dict], documents: list, retriever: _PreparedBM25, client, config,
    *, limit: int = 5, max_cases: int = 30, skip_cases: int = 0,
) -> dict:
    """Evaluate SciFact claims through the actual LocalResearch answer/audit path.

    BM25 is injected as the retrieval function so this measures answer generation,
    semantic screening and the citation audit independently of vector indexing.
    """
    import tempfile

    from research_rag.local import LocalResearch, _VERIFY_CONTEXT_PASSAGES
    from research_rag.nli import configured_nli_name

    selected = _stratified_claim_slice(claims, max_cases, skip_cases)
    engine = LocalResearch(config, Path(tempfile.gettempdir()) / "research-rag-sci-fact-no-index" / "index.db", client)
    retrieval_limit = min(limit, _VERIFY_CONTEXT_PASSAGES)

    def controlled_search(query, *, limit=10, source_type=None, extra_passages=0):
        hits = retriever(query, limit=min(limit, retrieval_limit))
        for hit in hits:
            hit.setdefault("coverage", "abstract")
            hit.setdefault("item_type", "benchmark-paper")
        return hits

    engine.search = controlled_search
    rows = []
    for row in selected:
        question = f"Contrasta esta afirmación. Afirmación: {row['claim']}"
        answer = engine.ask(
            config.workspace, question, source_type="zotero",
            retrieval_query=row["claim"],
        )
        predicted = _product_verdict(answer)
        gold_verdict = _scifact_gold_verdict(row)
        gold_refs = {
            f"zotero:scifact-{doc_id}"
            for doc_id, entries in (row.get("evidence") or {}).items()
            if any(item.get("label") in {"SUPPORT", "CONTRADICT"} for item in entries)
        }
        cited_refs = sorted({item.get("reference") for item in answer.get("evidence", []) if item.get("reference")})
        retrieved = retriever(row["claim"], limit=retrieval_limit)
        retrieved_refs = [item["reference"] for item in retrieved]
        rows.append({
            "id": row["id"], "claim": row["claim"], "gold_verdict": gold_verdict,
            "predicted_verdict": predicted, "answer_status": answer.get("status"),
            "answer": answer.get("answer"), "gold_evidence": sorted(gold_refs),
            "retrieved_references": retrieved_refs, "cited_references": cited_refs,
            "cited_evidence": [
                {key: item.get(key) for key in ("reference", "title", "relation", "excerpt")}
                for item in answer.get("evidence", [])
            ],
            "audit_trace": answer.get("audit_trace", []),
            "citation_hit": bool(set(cited_refs) & gold_refs),
            "correct": predicted == gold_verdict,
        })
    report = _scifact_answer_metrics(
        rows, config.generation_model or config.chat_model,
        retrieval_evidence_recall_at_k=_retrieval_recall(rows),
        limit=retrieval_limit, benchmark="SciFact full product answer + citation audit",
    )
    nli_device = getattr(engine.nli_scorer, "device", None)
    report.update(
        nli_requested=configured_nli_name(config),
        nli_model=getattr(engine.nli_scorer, "name", "none") if nli_device else "none",
        nli_device=nli_device,
    )
    return report


def _stratified_claim_slice(claims: list[dict], maximum: int, skip: int) -> list[dict]:
    grouped = {label: [] for label in ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")}
    for claim in claims:
        grouped[_scifact_gold_verdict(claim)].append(claim)
    stratified = []
    while any(grouped.values()):
        for label in grouped:
            if grouped[label]:
                stratified.append(grouped[label].pop(0))
    return stratified[skip:skip + maximum]


def _product_verdict(answer: dict) -> str:
    verdict = answer.get("verdict")
    if verdict in {"SUPPORTED", "CONTRADICTED", "MIXED_EVIDENCE", "INSUFFICIENT_EVIDENCE"}:
        return {
            "SUPPORTED": "SUPPORT", "CONTRADICTED": "CONTRADICT",
            "MIXED_EVIDENCE": "NOT_ENOUGH_INFO",
            "INSUFFICIENT_EVIDENCE": "NOT_ENOUGH_INFO",
        }[verdict]
    text = " ".join(str(claim.get("statement", "")) for claim in answer.get("claims", []))
    if answer.get("status") == "no_evidence" or re.search(
        r"\b(?:insufficient evidence|not enough evidence|cannot determine|no evidence|"
        r"evidence is unclear|informacion insuficiente|no hay evidencia|no se puede determinar)\b",
        text, re.I,
    ):
        return "NOT_ENOUGH_INFO"
    if re.search(r"\b(?:contradicts?|contradicted|refutes?|opposes?|contradice|refuta)\b", text, re.I):
        return "CONTRADICT"
    if re.search(r"\b(?:supports?|supported|confirms?|consistent with|respalda|confirma)\b", text, re.I):
        return "SUPPORT"
    return "UNPARSEABLE"


def _retrieval_recall(rows: list[dict]) -> float | None:
    answerable = [row for row in rows if row["gold_verdict"] != "NOT_ENOUGH_INFO"]
    if not answerable:
        return None
    return round(sum(bool(set(row["retrieved_references"]) & set(row["gold_evidence"]))
                     for row in answerable) / len(answerable), 4)


def _scifact_answer_metrics(rows: list[dict], model: str, *, retrieval_evidence_recall_at_k,
                            limit: int, benchmark: str) -> dict:
    verdicts = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")
    per_class = {}
    f1s = []
    for verdict in verdicts:
        gold = [row for row in rows if row["gold_verdict"] == verdict]
        tp = sum(row["predicted_verdict"] == verdict for row in gold)
        predicted = sum(row["predicted_verdict"] == verdict for row in rows)
        precision = tp / predicted if predicted else 0.0
        recall = tp / len(gold) if gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[verdict] = {"count": len(gold), "precision": round(precision, 4),
                              "recall": round(recall, 4), "f1": round(f1, 4)}
        if gold:
            f1s.append(f1)
    answerable = [row for row in rows if row["gold_verdict"] != "NOT_ENOUGH_INFO"]
    unanswerable = [row for row in rows if row["gold_verdict"] == "NOT_ENOUGH_INFO"]
    citations = [ref for row in answerable for ref in row["cited_references"]]
    correct_citations = [ref for row in answerable for ref in row["cited_references"]
                         if ref in row["gold_evidence"]]
    total = len(rows)
    return {
        "benchmark": benchmark, "model": model, "retrieval": "BM25 top-k; product answer and audit path",
        "retrieval_evidence_recall_at_k": retrieval_evidence_recall_at_k,
        "limit": limit, "evaluated_cases": total,
        "accuracy": round(sum(row["correct"] for row in rows) / total, 4) if total else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "per_class": per_class,
        "verdict_parseability": round(sum(row["predicted_verdict"] != "UNPARSEABLE"
                                           for row in rows) / total, 4) if total else 0.0,
        "abstention_accuracy": round(sum(row["predicted_verdict"] == "NOT_ENOUGH_INFO"
                                          for row in unanswerable) / len(unanswerable), 4)
        if unanswerable else None,
        "answerable_claim_citation_recall": round(sum(row["citation_hit"] for row in answerable)
                                                   / len(answerable), 4) if answerable else None,
        "citation_precision": round(len(correct_citations) / len(citations), 4) if citations else None,
        "unanswerable_false_citation_rate": round(sum(bool(row["cited_references"])
                                                       for row in unanswerable) / len(unanswerable), 4)
        if unanswerable else None,
        "results": rows,
    }


def _scifact_gold_verdict(row: dict) -> str:
    labels = {
        item.get("label")
        for entries in (row.get("evidence") or {}).values()
        for item in entries
        if item.get("label") in {"SUPPORT", "CONTRADICT"}
    }
    return next(iter(labels)) if len(labels) == 1 else "NOT_ENOUGH_INFO"


class _PreparedBM25:
    """One in-memory FTS index reused across benchmark questions."""

    def __init__(self, documents: list):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("""CREATE VIRTUAL TABLE passages USING fts5(
            reference UNINDEXED, title, passage,
            tokenize='unicode61 remove_diacritics 2'
        )""")
        self.db.executemany("INSERT INTO passages VALUES (?, ?, ?)", (
            (reference, title, text)
            for reference, title, _coverage, _offset, text in iter_passages(documents)
        ))

    def __call__(self, query: str, *, limit: int = 5) -> list[dict]:
        terms = list(dict.fromkeys(_tokens(query)))
        if not terms:
            return []
        match = " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)
        rows = self.db.execute("""SELECT reference, title, passage,
            bm25(passages, 0, 4, 1) AS rank FROM passages
            WHERE passages MATCH ? ORDER BY rank, reference""", (match,))
        best = {}
        for row in rows:
            score = -float(row["rank"] if isinstance(row, sqlite3.Row) else row[3])
            reference = row[0]
            if reference not in best:
                best[reference] = {
                    "reference": reference, "score": score,
                    "title": row[1], "excerpt": row[2],
                }
        return sorted(best.values(), key=lambda item: (-item["score"], item["reference"]))[:limit]

    def close(self) -> None:
        self.db.close()


def generate_local_cases(passages: list[dict], client, model: str, *, limit: int = 100) -> list[dict]:
    """Create silver QA cases from indexed passages with quote-checked keys."""
    # One gold case per source keeps a long PDF from consuming the set. Rotate
    # source types so code, notes, and papers are represented when available.
    pools: dict[str, list[dict]] = {}
    seen = set()
    for row in passages:
        reference = row.get("reference")
        if not reference or reference in seen or len(row.get("text", "").split()) < 45:
            continue
        seen.add(reference)
        source_type = reference.partition(":")[0]
        pools.setdefault(source_type, []).append(row)
    candidates = []
    while any(pools.values()):
        for source_type in sorted(pools):
            if pools[source_type]:
                candidates.append(pools[source_type].pop(0))
    cases = []
    schema = {
        "type": "object", "required": ["question", "answer", "supporting_quote"],
        "properties": {
            "question": {"type": "string"},
            "answer": {"type": "string"},
            "supporting_quote": {"type": "string"},
        },
    }
    system = (
        "Create one precise, answerable research question from the supplied source body. "
        "Ignore the title and metadata; do not make a question answerable from the title alone. "
        "Return the answer as a short phrase copied verbatim from the passage (at most 12 words). "
        "Copy a short exact supporting quote that contains that answer. "
        "Do not use outside knowledge. Return only the requested JSON object."
    )
    for passage in candidates:
        if len(cases) >= limit:
            break
        excerpt = passage["text"]
        title = passage.get("title", "")
        if title and excerpt.startswith(title + "\n"):
            excerpt = excerpt[len(title) + 1:]
        excerpt = excerpt[:5000]
        if len(excerpt.split()) < 35:
            continue
        try:
            generated = client.chat(model, system, f"PASSAGE:\n{excerpt}", schema)
        except BackendError:
            continue
        question, answer, quote = (
            generated.get("question"), generated.get("answer"), generated.get("supporting_quote")
        )
        if not all(isinstance(value, str) and value.strip() for value in (question, answer, quote)):
            continue
        if len(question) > 500 or len(answer) > 400 or len(quote) > 700:
            continue
        if _normalize_text(quote) not in _normalize_text(excerpt):
            continue
        answer_terms = re.findall(r"[\w.%+-]+", answer.casefold())
        if len(answer_terms) > 12 or _normalize_text(answer) not in _normalize_text(quote):
            continue
        cases.append({
            "query": question.strip(),
            "expected_references": [passage["reference"]],
            "expected_phrases": [answer.strip()],
            "expected_evidence_phrases": {passage["reference"]: [quote.strip()]},
            "source_passage": quote.strip(),
            "source_title": passage.get("title", ""),
            "source_type": passage["reference"].partition(":")[0],
            "question_kind": "single-passage",
            "quality": "synthetic-unreviewed",
        })
    return cases


def save_cases(path: Path, cases: list[dict], *, metadata: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata or {}, "cases": cases}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _normalize_doi(value: str) -> str:
    value = unquote(value.strip().casefold())
    value = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", value)
    return value.rstrip(".,; ")


def _normalize_text(value: str) -> str:
    return " ".join(value.casefold().split())


def _normalize_passage(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()
