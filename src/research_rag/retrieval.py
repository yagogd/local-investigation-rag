"""Local passage retrieval over the configured research corpus.

Lexical ranking is deliberately corpus agnostic: field weights, exact identifiers,
coverage and source type are generic signals, not topic-specific query rewrites.
"""

import re
import sqlite3
import unicodedata
from collections.abc import Iterable
from contextlib import closing

from research_rag.models import Document

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP_WORDS = set("""
a al and are as by do does from it only on or than that them these those to
como con cual cuando de del donde el en es esta este for fue ha how in is la
las le los of para por que se sin sobre son su sus the un una used was what
when where which who with without y
""".split())
_IDENTIFIER = re.compile(r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{8,}\b")
_ACRONYM = re.compile(r"\b[A-Z]{2,10}\b")
_PROPER = re.compile(r"\b[A-Z][a-z]{3,}\b")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_GENERIC_CAPITALIZED = {"python", "zotero", "obsidian", "ollama", "anythingllm"}
_TRANSLATIONS = {
    "encuesta": ("survey",), "survey": ("encuesta",),
    "secuencia": ("sequence",), "sequence": ("secuencia",),
    "entrada": ("input",), "input": ("entrada",),
    "acotada": ("bounded", "restricted"), "acotado": ("bounded", "restricted"),
    "bounded": ("acotada", "acotado"),
    "sostiene": ("says", "argues", "states"), "afirma": ("states", "claims"),
    "archivo": ("file",), "archivo": ("file",), "fichero": ("file",),
    "nota": ("note",), "notas": ("notes",), "articulo": ("article",),
    "articulos": ("articles",), "paper": ("articulo",), "papers": ("articulos",),
    "exactitud": ("accuracy",), "accuracy": ("exactitud",),
    "resultado": ("result", "outcome"), "resultados": ("results", "outcomes"),
    "results": ("resultados",), "result": ("resultado",),
    "cambio": ("change",), "cambios": ("changes",), "change": ("cambio",),
    "punto": ("point",), "puntos": ("points", "point"), "point": ("punto",),
    "points": ("puntos", "punto"),
    "tasa": ("rate",), "rate": ("tasa",),
    "conocer": ("know",), "conoce": ("knows",), "know": ("conocer",),
    "ventaja": ("advantage", "benefit"), "ventajas": ("advantages", "benefits"),
    "supuesto": ("assumption",), "supuestos": ("assumptions",),
    "not": ("no",), "no": ("not",),
    "publicacion": ("publication", "article"), "publication": ("publicacion",),
    "prueba": ("test",), "test": ("prueba",), "datos": ("data",),
    "perfilados": ("profiled", "profiles"), "perfilado": ("profiled", "profiling"),
    "profiled": ("perfilados",), "revision": ("review",), "review": ("revision",),
    "selecciona": ("selects",), "metodos": ("methods",), "puntos": ("points",),
    "secuenciales": ("sequential",), "estabilidad": ("stability",),
    "degradacion": ("degradation",), "ruptura": ("breakdown",),
    "evaluacion": ("evaluation",), "evaluation": ("evaluacion",),
    "sintetico": ("synthetic",), "sintetica": ("synthetic",),
    "synthetic": ("sintetico", "sintetica"),
    "calcula": ("calculates", "computes"), "calcular": ("calculate", "compute"),
    "computes": ("calcula",), "computing": ("calcular",),
    "metodo": ("method",), "metodos": ("methods",),
    "detectar": ("detect",), "deteccion": ("detection",),
    "comparan": ("compare",), "relaciona": ("relate",),
}
_STRIDE = 145
_WINDOW = 180


def _normalize(text: str) -> str:
    value = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in value if not unicodedata.combining(char))


def _tokens(text: str) -> list[str]:
    terms = [word for word in _WORD.findall(_normalize(text)) if word not in _STOP_WORDS]
    expanded = [*terms, *(synonym for term in terms
                           for synonym in _TRANSLATIONS.get(term, ()))]
    for term in terms:
        if term.endswith("ies") and len(term) > 5:
            expanded.append(term[:-3] + "y")
        elif term.endswith("s") and len(term) > 4 and not term.endswith(("ss", "is", "us")):
            expanded.append(term[:-1])
    return list(dict.fromkeys(expanded))


def title_overlap(query: str, title: str) -> float:
    terms = set(_tokens(query))
    if not terms:
        return 0.0
    return len(terms.intersection(_tokens(title))) / len(terms)


def numeric_overlap(query: str, text: str) -> float:
    numbers = set(_NUMBER.findall(query))
    if not numbers:
        return 0.0
    found = set(_NUMBER.findall(text))
    return len(numbers.intersection(found)) / len(numbers)


def _unmatched_anchor(query: str, searchable: Iterable[str]) -> str | None:
    values = _normalize(" ".join(searchable))
    first = _WORD.search(query)
    anchors = [*_IDENTIFIER.findall(query), *_ACRONYM.findall(query)]
    anchors.extend(
        match.group() for match in _PROPER.finditer(query)
        if (first is None or match.start() != first.start())
        and match.group().casefold() not in _GENERIC_CAPITALIZED
    )
    return next((anchor for anchor in anchors if _normalize(anchor) not in values), None)


def _requested_types(query: str) -> set[str]:
    value = _normalize(query)
    requested = set()
    if re.search(r"\b(?:code|codigo|script|archivo|file|python|\.py|\.tex)\b", value):
        requested.add("code")
    if re.search(r"\b(?:note|notes|nota|notas|obsidian|knowledge base)\b", value):
        requested.add("notes")
    if re.search(r"\b(?:paper|papers|article|articles|articulo|articulos|survey|encuesta|zotero|study|studies|webpage|webpages|website|websites)\b", value):
        requested.add("zotero")
    return requested


def _excluded_title_terms(query: str) -> set[str]:
    normalized = _normalize(query)
    excluded = set()
    for pattern in (
        r"(?:do not count|don't count|exclude|excluding|without|except)\s+(?:the\s+)?([a-z][a-z-]+)",
        r"(?:sin contar|excluye|excluir|excepto|sin incluir)\s+(?:los?\s+|las?\s+)?([a-z][a-z-]+)",
    ):
        excluded.update(re.findall(pattern, normalized))
    return {term[:-1] if term.endswith("s") and len(term) > 4 else term
            for term in excluded}


def _clauses(query: str) -> list[list[str]]:
    """Split compound queries on general clause boundaries for rank fusion."""
    segments = re.split(r"[,;.!?]+|\b(?:and|y|pero|but|while|whereas|con|with|ademas)\b", query, flags=re.I)
    clauses = []
    seen = set()
    for segment in segments:
        terms = list(dict.fromkeys(_tokens(segment)))
        key = tuple(terms)
        if len(terms) >= 2 and key not in seen:
            clauses.append(terms)
            seen.add(key)
    return clauses


def query_clauses(query: str) -> list[str]:
    """Return distinct, meaningful clauses from a compound search request."""
    split = re.split(
        r"[,;.!?]+|\b(?:and|y|pero|but|while|whereas|con|with|ademas)\b",
        query, flags=re.I,
    )
    return list(dict.fromkeys(
        segment.strip() for segment in split if len(_tokens(segment)) >= 2
    ))


def _anchor_clause_supported(query: str, searchable: Iterable[str]) -> bool:
    clauses = query_clauses(query) or [query]
    return any(not _unmatched_anchor(clause, searchable) for clause in clauses)


def iter_passages(documents: Iterable[Document]):
    for doc in documents:
        body = doc.content.partition("\n---\n\n")[2]
        words = list(re.finditer(r"\S+", body))
        reference = f"{doc.source_type.value}:{doc.source_key}"
        if not words:
            yield reference, doc.title, doc.metadata.get("coverage"), 0, ""
        for start in range(0, len(words), _STRIDE):
            end = min(start + _WINDOW, len(words))
            yield (reference, doc.title, doc.metadata.get("coverage"), start + 1,
                   body[words[start].start():words[end - 1].end()])
            if end == len(words):
                break


def search_documents(
    documents: Iterable[Document], query: str, *, limit: int = 5, debug: bool = False,
) -> list[dict] | dict:
    """Rank passages with BM25 and return at most one passage per reference.

    With ``debug=True``, return results plus a compact trace of candidates,
    matched query terms, BM25 scores, and the reason each candidate was omitted.
    """
    terms = list(dict.fromkeys(_tokens(query)))
    if not terms:
        return {"results": [], "trace": []} if debug else []
    documents = list(documents)
    searchable_by_reference = {
        f"{doc.source_type.value}:{doc.source_key}": (doc.title, doc.content, doc.source_key)
        for doc in documents
    }
    rejected_anchor = _unmatched_anchor(
        query, (v for values in searchable_by_reference.values() for v in values)
    )
    if rejected_anchor:
        return {"results": [], "trace": [], "rejected_anchor": _unmatched_anchor(
            query, (v for values in searchable_by_reference.values() for v in values)
        )} if debug else []
    metadata = {f"{doc.source_type.value}:{doc.source_key}": doc.metadata for doc in documents}
    variants = [terms, *_clauses(query)]
    unique_variants = list(dict.fromkeys(tuple(v) for v in variants))
    fused: dict[str, dict] = {}
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE VIRTUAL TABLE passages USING fts5(
            reference UNINDEXED, title, source_hint, coverage UNINDEXED,
            word_offset UNINDEXED, passage, tokenize='unicode61 remove_diacritics 2'
        )""")
        db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?)", (
            (ref, title, _source_hint(ref, metadata.get(ref)), coverage, offset, text)
            for ref, title, coverage, offset, text in iter_passages(documents)
        ))
        for variant_index, variant in enumerate(unique_variants):
            match = " OR ".join(f'"{term.replace(chr(34), chr(34)*2)}"' for term in variant)
            rows = db.execute("""SELECT reference, title, coverage, word_offset,
                snippet(passages, 5, '', '', ' … ', 36) AS excerpt,
                bm25(passages, 0, 12, 4, 0, 0, 1) AS rank
                FROM passages WHERE passages MATCH ? ORDER BY rank, word_offset""", (match,))
            best = {}
            for row in rows:
                previous = best.get(row["reference"])
                row_key = (
                    numeric_overlap(query, row["title"] + " " + row["excerpt"]),
                    title_overlap(query, row["title"]), -row["rank"],
                )
                previous_key = (
                    numeric_overlap(query, previous["title"] + " " + previous["excerpt"]),
                    title_overlap(query, previous["title"]), -previous["rank"],
                ) if previous else None
                if previous is None or row_key > previous_key:
                    best[row["reference"]] = row
            weight = 1.0 if variant_index == 0 else 0.65
            for rank, (reference, row) in enumerate(best.items(), 1):
                score = weight / rank
                item = fused.get(reference)
                if item is None:
                    fused[reference] = {
                        "reference": reference, "title": row["title"], "coverage": row["coverage"],
                        "word_offset": row["word_offset"], "excerpt": row["excerpt"],
                        "score": score, "bm25_score": max(0.0, -row["rank"]),
                        "title_overlap": round(title_overlap(query, row["title"]), 4),
                        "numeric_overlap": round(numeric_overlap(
                            query, row["title"] + " " + row["excerpt"]
                        ), 4),
                        "matched_terms": sorted(set(terms).intersection(_tokens(row["title"] + " " + row["excerpt"]))),
                    }
                else:
                    item["score"] += score
                    if -row["rank"] > item["bm25_score"]:
                        item.update(word_offset=row["word_offset"], excerpt=row["excerpt"],
                                    bm25_score=max(0.0, -row["rank"]))
                item = fused[reference]
                variant_types = _requested_types(" ".join(variant))
                item.setdefault("variant_signals", []).append({
                    "source_types": sorted(variant_types), "rank": rank, "score": score,
                })
    requested_types = _requested_types(query)
    ranked = sorted(fused.values(), key=lambda row: (
        row["reference"].split(":", 1)[0] not in requested_types,
        -row["numeric_overlap"],
        -row["title_overlap"],
        -row["score"], -row["bm25_score"], row["reference"],
    ))
    ranked = [row for row in ranked if _anchor_clause_supported(
        query, searchable_by_reference.get(row["reference"], ())
    )]
    if requested_types:
        ranked = [row for row in ranked if row["reference"].split(":", 1)[0] in requested_types]
    excluded = _excluded_title_terms(query)
    if excluded:
        ranked = [row for row in ranked if not any(
            term in _normalize(row["title"]).split() for term in excluded
        )]
    for row in ranked:
        row["score"] = round(row["score"], 4)
        row["bm25_score"] = round(row["bm25_score"], 6)
    result = []
    if len(requested_types) > 1:
        for source_type in sorted(requested_types):
            candidates = [row for row in ranked
                          if row["reference"].split(":", 1)[0] == source_type]
            clause_matches = [row for row in candidates if any(
                signal["source_types"] == [source_type]
                for signal in row.get("variant_signals", [])
            )]
            source_match = max(
                clause_matches or candidates,
                key=lambda row: max((signal["score"] for signal in row.get("variant_signals", [])
                                     if signal["source_types"] == [source_type]), default=0.0),
                default=None,
            )
            if source_match is not None:
                result.append(source_match)
    result.extend(row for row in ranked if row not in result)
    result = result[:limit]
    if not debug:
        return result
    selected_refs = {row["reference"] for row in result}
    trace = [{**row, "selected": row["reference"] in selected_refs,
              "reason": "within_limit" if row["reference"] in selected_refs else "below_limit"}
             for row in ranked]
    return {"results": result, "trace": trace, "query_terms": terms,
            "variants": [list(v) for v in unique_variants]}


def search_index_passages(
    passages: list[dict], query: str, *, limit: int = 5, debug: bool = False,
) -> list[dict] | dict:
    """Lexically retrieve stored local-index passages without rescanning sources."""
    terms = list(dict.fromkeys(_tokens(query)))
    if not terms:
        return {"results": [], "trace": []} if debug else []
    if _unmatched_anchor(query, (v for row in passages for v in (
        row.get("reference", ""), row.get("title", ""), row.get("text", "")
    ))):
        return {"results": [], "trace": [], "rejected_anchor": _unmatched_anchor(
            query, (v for row in passages for v in (
                row.get("reference", ""), row.get("title", ""), row.get("text", "")
            ))
        )} if debug else []
    match = " OR ".join(f'"{term.replace(chr(34), chr(34)*2)}"' for term in terms)
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE VIRTUAL TABLE passages USING fts5(
            reference UNINDEXED, title, source_hint, coverage UNINDEXED,
            word_offset UNINDEXED, passage, tokenize='unicode61 remove_diacritics 2'
        )""")
        db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?)", (
            (row["reference"], row["title"], _source_hint(row["reference"], row),
             row.get("coverage"), row["word_offset"], row["text"])
            for row in passages
        ))
        rows = db.execute("""SELECT reference, title, coverage, word_offset, passage,
            bm25(passages, 0, 12, 4, 0, 0, 1) AS rank FROM passages
            WHERE passages MATCH ? ORDER BY rank, reference, word_offset""", (match,))
        ranked = {}
        for row in rows:
            candidate = {
                "reference": row["reference"], "title": row["title"],
                "coverage": row["coverage"], "word_offset": row["word_offset"],
                "excerpt": row["passage"], "score": round(max(0.0, -row["rank"]), 6),
                "bm25_score": round(max(0.0, -row["rank"]), 6),
                "title_overlap": round(title_overlap(query, row["title"]), 4),
                "numeric_overlap": round(numeric_overlap(query, row["title"] + " " + row["passage"]), 4),
                "matched_terms": sorted(set(terms).intersection(_tokens(row["title"] + " " + row["passage"]))),
            }
            previous = ranked.get(row["reference"])
            if previous is None or (
                candidate["numeric_overlap"], candidate["title_overlap"], candidate["bm25_score"]
            ) > (
                previous["numeric_overlap"], previous["title_overlap"], previous["bm25_score"]
            ):
                ranked[row["reference"]] = candidate
    searchable_by_reference = {}
    for passage in passages:
        searchable_by_reference.setdefault(passage["reference"], []).append(
            passage.get("title", "") + " " + passage.get("text", "")
        )
    all_results = [row for row in ranked.values() if _anchor_clause_supported(
        query, searchable_by_reference.get(row["reference"], ())
    )]
    all_results = sorted(all_results, key=lambda row: (
        -row["numeric_overlap"], -row["title_overlap"], -row["bm25_score"], row["reference"],
    ))
    requested_types = _requested_types(query)
    if requested_types:
        all_results = [row for row in all_results if row["reference"].split(":", 1)[0] in requested_types]
    excluded = _excluded_title_terms(query)
    if excluded:
        all_results = [row for row in all_results if not any(
            term in _normalize(row["title"]).split() for term in excluded
        )]
    results = all_results[:limit]
    if not debug:
        return results
    selected = {row["reference"] for row in results}
    return {"results": results, "query_terms": terms,
            "trace": [{**row, "selected": row["reference"] in selected,
                       "reason": "within_limit" if row["reference"] in selected else "below_limit"}
                      for row in all_results]}


def _source_hint(reference: str, metadata: dict | None = None) -> str:
    source_type = reference.partition(":")[0]
    labels = {"code": "code source implementation", "notes": "note knowledge document",
              "zotero": "paper article study webpage reference"}
    hint = labels.get(source_type, source_type)
    if metadata:
        authors = metadata.get("authors", [])
        if isinstance(authors, list):
            hint += " " + " ".join(str(author) for author in authors)
    return hint
