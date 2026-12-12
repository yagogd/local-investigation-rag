"""Local passage retrieval over the configured research corpus.

Lexical ranking is deliberately corpus agnostic: field weights, exact identifiers,
coverage and source type are generic signals, not topic-specific query rewrites.
Cross-language recall comes from multilingual embeddings and LLM query rewrites,
never from hand-written vocabulary lists.
"""

import re
import sqlite3
import unicodedata
from collections.abc import Iterable
from contextlib import closing

from research_rag.chunking import iter_chunks
from research_rag.models import Document

try:  # optional, pure-Python and tiny; stemming degrades to raw tokens without it
    import snowballstemmer
except ImportError:  # pragma: no cover - exercised only without the extra
    snowballstemmer = None

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP_WORDS = set("""
a al and are as by do does from it only on or than that them these those to
como con cual cuando de del donde el en es esta este for fue ha how in is la
las le los of para por que se sin sobre son su sus the un una used was what
when where which who with without y
""".split())
# Language-specific subsets used only for cheap stop-word-ratio detection.
_EN_STOP_WORDS = set("""
a al and are as by do does from it only on or than that them these those to
how in is of the what when where which who with without
""".split())
_ES_STOP_WORDS = set("""
como con cual cuando de del donde el en es esta este fue ha la las le los para
por que se sin sobre son su sus un una y
""".split())
_IDENTIFIER = re.compile(r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{8,}\b")
_ACRONYM = re.compile(r"\b[A-Z]{2,10}\b")
_PROPER = re.compile(r"\b[A-Z][a-z]{3,}\b")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_GENERIC_CAPITALIZED = {"python", "zotero", "obsidian", "ollama", "anythingllm"}
# Source types that hold the same kind of material. Requests are reserved per
# family, so "papers" (Zotero items and PDF folders) count as one request.
_SOURCE_FAMILIES = {"zotero": "paper", "papers": "paper"}
PAPER_SOURCE_TYPES = ("zotero", "papers")


def _normalize(text: str) -> str:
    value = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in value if not unicodedata.combining(char))


def _tokens(text: str) -> list[str]:
    terms = [word for word in _WORD.findall(_normalize(text)) if word not in _STOP_WORDS]
    expanded = list(terms)
    for term in terms:
        if term.endswith("ies") and len(term) > 5:
            expanded.append(term[:-3] + "y")
        elif term.endswith("s") and len(term) > 4 and not term.endswith(("ss", "is", "us")):
            expanded.append(term[:-1])
    return list(dict.fromkeys(expanded))


_STEMMERS: dict[str, object] = {}


def _stemmer(language: str):
    """Return a cached Snowball stemmer for ``es``/``en`` (None when unavailable)."""
    if snowballstemmer is None:
        return None
    stemmer = _STEMMERS.get(language)
    if stemmer is None:
        stemmer = snowballstemmer.stemmer({"es": "spanish", "en": "english"}[language])
        _STEMMERS[language] = stemmer
    return stemmer


def detect_language(text: str) -> str | None:
    """Cheap passage language guess from the ratio of Spanish/English stop words.

    Returns ``"es"`` or ``"en"``, or ``None`` when neither list occurs often
    enough to decide (short titles, identifiers); callers then stem with both.
    """
    words = _WORD.findall(_normalize(text))
    spanish = sum(word in _ES_STOP_WORDS for word in words)
    english = sum(word in _EN_STOP_WORDS for word in words)
    if not spanish and not english:
        return None
    return "es" if spanish > english else "en"


def _stem_terms(terms: Iterable[str], language: str) -> list[str]:
    stemmer = _stemmer(language)
    if stemmer is None:
        return []
    return [stemmer.stemWord(term) for term in terms]


def _stemmed_query_tokens(text: str) -> list[str]:
    """Stem a query with both languages so either index variant can match."""
    terms = _tokens(text)
    if not terms or snowballstemmer is None:
        return []
    stems: list[str] = []
    for language in ("es", "en"):
        stems.extend(_stem_terms(terms, language))
    return list(dict.fromkeys(stems))


def _stemmed_index_tokens(text: str) -> list[str]:
    """Stem passage text with its detected language (both when ambiguous).

    Falls back to an empty list without ``snowballstemmer``, which keeps the
    previous raw-token BM25 behaviour intact.
    """
    if snowballstemmer is None:
        return []
    terms = _tokens(text)
    if not terms:
        return []
    language = detect_language(text)
    languages = (language,) if language else ("es", "en")
    stems: list[str] = []
    for item in languages:
        stems.extend(_stem_terms(terms, item))
    return list(dict.fromkeys(stems))


def _stemmed_index_text(text: str) -> str:
    return " ".join(_stemmed_index_tokens(text))


def _fts_phrase(term: str) -> str:
    return f'"{term.replace(chr(34), chr(34) * 2)}"'


def match_expression(query: str) -> str | None:
    """Build the raw-token part of an FTS5 MATCH expression over text columns."""
    terms = list(dict.fromkeys(_tokens(query)))
    if not terms:
        return None
    return " OR ".join(_fts_phrase(term) for term in terms)


def raw_match_expression(query: str, *, columns: tuple[str, ...] = ("title", "source_hint", "text")) -> str | None:
    """Raw-token match restricted to the given text columns (stemming excluded)."""
    expression = match_expression(query)
    if expression is None:
        return None
    return "{" + " ".join(columns) + "} : (" + expression + ")"


def stem_match_expression(query: str) -> str | None:
    """Stemmed query variants matched against the ``stemmed`` FTS column."""
    stems = _stemmed_query_tokens(query)
    if not stems:
        return None
    return "stemmed : (" + " OR ".join(_fts_phrase(stem) for stem in stems) + ")"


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
    first = _WORD.search(query)
    anchors = [*_IDENTIFIER.findall(query), *_ACRONYM.findall(query)]
    anchors.extend(
        match.group() for match in _PROPER.finditer(query)
        if (first is None or match.start() != first.start())
        and match.group().casefold() not in _GENERIC_CAPITALIZED
    )
    if not anchors:
        return None
    values = _normalize(" ".join(searchable))
    return next((anchor for anchor in anchors if _normalize(anchor) not in values), None)


def anchor_signals(query: str, searchable: Iterable[str], rewrites: Iterable[str] = ()) -> tuple[float, str | None]:
    """Return fuzzy anchor coverage and an unmatched specific entity, if any."""
    first = _WORD.search(query)
    anchors = list(dict.fromkeys([*_IDENTIFIER.findall(query), *_ACRONYM.findall(query)] + [
        m.group() for m in _PROPER.finditer(query)
        if (first is None or m.start() != first.start())
        and m.group().casefold() not in _GENERIC_CAPITALIZED
    ]))
    words = set(_WORD.findall(_normalize(" ".join(searchable))))
    variants = [_normalize(v) for v in rewrites if _normalize(v) != _normalize(query)]
    def matches(anchor):
        value = _normalize(anchor)
        options = {value, {"ia": "ai", "ai": "ia"}.get(value, value)}
        def close(a, b):
            if abs(len(a) - len(b)) > 1:
                return False
            if len(a) == len(b):
                return sum(x != y for x, y in zip(a, b)) <= 1
            short, long = sorted((a, b), key=len)
            return any(long[:i] + long[i + 1:] == short for i in range(len(long)))
        if any(o in words or (len(o) >= 4 and any(close(o, w) for w in words)) for o in options):
            return True
        # A rewrite must preserve an identifiable variant of this anchor; a
        # dropped name is not evidence that a different name is equivalent.
        return any(any(o in _WORD.findall(v) and o in words for o in options) for v in variants)
    missing = [a for a in anchors if not matches(a)]
    named = set(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", query))
    specific = next((a for a in missing if any(a in name.split() for name in named)
                     or bool(re.search(r"[A-Za-z]", a) and re.search(r"\d", a))), None)
    return (1.0 - len(missing) / len(anchors) if anchors else 1.0), specific


_PROJECT_CODE = (
    r"\b(?:my|our|mi|mis|nuestro|nuestra|nuestros|nuestras)\s+"
    r"(?:function|functions|class|method|implementation|config|configuration|results? file|"
    r"funcion|funciones|clase|implementacion|configuracion|fichero|ficheros|archivo|archivos|"
    r"repo|repositorio)\b"
)
_PROJECT_ANY = (
    r"\b(?:my|our|mi|nuestro|nuestra)\s+(?:project|proyecto|thesis|tesis|draft|borrador|memoria|"
    r"tfg|tfm|dissertation|manuscript|manuscrito)\b"
    r"|\b(?:thesis draft|borrador de la memoria)\b"
)
_FILE_NAME = re.compile(
    r"\b[\w-]+\.(?:py|ipynb|tex|bib|json|ya?ml|toml|csv|md|r|jl|cpp|java|js|ts)\b", re.I,
)


def _requested_types(query: str) -> set[str]:
    value = _normalize(query)
    requested = set()
    if re.search(r"\b(?:code|codigo|script|archivo|file|python|\.py|\.tex)\b", value):
        requested.add("code")
    if re.search(r"\b(?:note|notes|nota|notas|obsidian|knowledge base)\b", value):
        requested.add("notes")
    # The user's own artifacts: possessive mentions of code-like things, file
    # names with an extension, and the project / thesis draft itself.
    if re.search(_PROJECT_CODE, value) or _FILE_NAME.search(query):
        requested.add("code")
    if re.search(_PROJECT_ANY, value):
        requested.update(("code", "notes"))
    if re.search(r"\b(?:paper|papers|article|articles|articulo|articulos|survey|encuesta|zotero|study|studies|webpage|webpages|website|websites)\b", value):
        requested.update(PAPER_SOURCE_TYPES)
    return requested


def source_family(source_type: str) -> str:
    """Return the family of a source type (``zotero`` and ``papers`` are ``paper``)."""
    return _SOURCE_FAMILIES.get(source_type, source_type)


def requested_families(source_types: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Group source types by family, e.g. ``{"paper": ("papers", "zotero")}``."""
    families: dict[str, list[str]] = {}
    for source_type in sorted(source_types):
        families.setdefault(source_family(source_type), []).append(source_type)
    return {family: tuple(types) for family, types in families.items()}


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
    """Yield ``(reference, title, coverage, word_offset, body)`` per structural chunk.

    Backward-compatible view of :func:`research_rag.chunking.iter_chunks`;
    bibliography sections are excluded and ``body`` starts with the section path.
    """
    for chunk in iter_chunks(documents):
        yield (chunk["reference"], chunk["title"], chunk["coverage"],
               chunk["word_offset"], _with_section(chunk))


def _with_section(chunk: dict) -> str:
    """Chunk body prefixed with its section path (the title is indexed separately)."""
    if chunk.get("section") and chunk["body"]:
        return f"{chunk['section']}\n{chunk['body']}"
    return chunk["body"]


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
            word_offset UNINDEXED, passage, section UNINDEXED, page UNINDEXED,
            line_start UNINDEXED, line_end UNINDEXED,
            tokenize='unicode61 remove_diacritics 2'
        )""")
        db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
            (chunk["reference"], chunk["title"],
             _source_hint(chunk["reference"], metadata.get(chunk["reference"])),
             chunk["coverage"], chunk["word_offset"], _with_section(chunk),
             chunk["section"], chunk["page"], chunk["line_start"], chunk["line_end"])
            for chunk in iter_chunks(documents)
        ))
        for variant_index, variant in enumerate(unique_variants):
            match = " OR ".join(f'"{term.replace(chr(34), chr(34)*2)}"' for term in variant)
            rows = db.execute("""SELECT reference, title, coverage, word_offset,
                section, page, line_start, line_end,
                snippet(passages, 5, '', '', ' … ', 36) AS excerpt,
                bm25(passages, 0, 12, 4, 0, 0, 1, 0, 0, 0, 0) AS rank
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
                        **_location(row),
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
                                    bm25_score=max(0.0, -row["rank"]), **_location(row))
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
    families = requested_families(requested_types)
    if len(families) > 1:
        for family in sorted(families):
            def family_signal(signal, family=family) -> bool:
                return {source_family(kind) for kind in signal["source_types"]} == {family}
            candidates = [row for row in ranked
                          if source_family(row["reference"].split(":", 1)[0]) == family]
            clause_matches = [row for row in candidates if any(
                family_signal(signal) for signal in row.get("variant_signals", [])
            )]
            source_match = max(
                clause_matches or candidates,
                key=lambda row: max((signal["score"] for signal in row.get("variant_signals", [])
                                     if family_signal(signal)), default=0.0),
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
    raw_match = raw_match_expression(query, columns=("title", "source_hint", "passage"))
    stem_match = stem_match_expression(query)
    if not terms or raw_match is None:
        return {"results": [], "trace": []} if debug else []
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("""CREATE VIRTUAL TABLE passages USING fts5(
            position UNINDEXED, title, source_hint, passage,
            tokenize='unicode61 remove_diacritics 2'
        )""")
        db.execute("""CREATE VIRTUAL TABLE stems USING fts5(
            position UNINDEXED, stemmed,
            tokenize='unicode61 remove_diacritics 2'
        )""")
        def indexed():
            for position, row in enumerate(passages):
                hint = _source_hint(row["reference"], row)
                stemmed = _stemmed_index_text(
                    " ".join((row.get("title", ""), hint, row.get("text", "")))
                )
                yield position, row["title"], hint, row["text"], stemmed
        records = list(indexed())
        db.executemany(
            "INSERT INTO passages VALUES (?, ?, ?, ?)",
            ((position, title, hint, text) for position, title, hint, text, _ in records),
        )
        db.executemany(
            "INSERT INTO stems VALUES (?, ?)",
            ((position, stemmed) for position, *_, stemmed in records),
        )
        scores = {
            int(position): max(0.0, -rank) for position, rank in db.execute(
                """SELECT position, bm25(passages, 0, 12, 4, 1) AS rank FROM passages
                WHERE passages MATCH ? ORDER BY rank""", (raw_match,))
        }
        if stem_match is not None:
            for position, rank in db.execute(
                """SELECT position, bm25(stems, 0, 1) AS rank FROM stems
                WHERE stems MATCH ? ORDER BY rank""", (stem_match,)
            ):
                scores.setdefault(int(position), max(0.0, -rank))
    scored = [(passages[position], score) for position, score in scores.items()]
    scored.sort(key=lambda item: (-item[1], item[0]["reference"], item[0].get("word_offset", 0)))
    return rank_lexical_matches(passages, query, scored, limit=limit, debug=debug)


def rank_lexical_matches(
    passages: list[dict], query: str, scored: Iterable[tuple[dict, float]], *,
    limit: int = 5, debug: bool = False,
) -> list[dict] | dict:
    """Turn BM25-scored passage rows into one best passage per reference.

    ``passages`` is the searchable scope (used for anchor checks) and ``scored``
    holds ``(row, bm25_score)`` pairs, best first, from any BM25 implementation.
    """
    terms = list(dict.fromkeys(_tokens(query)))
    if not terms:
        return {"results": [], "trace": []} if debug else []
    anchor = _unmatched_anchor(query, (v for row in passages for v in (
        row.get("reference", ""), row.get("title", ""), row.get("text", "")
    )))
    if anchor:
        return {"results": [], "trace": [], "rejected_anchor": anchor} if debug else []
    ranked = {}
    for row, bm25_score in scored:
        candidate = {
            "reference": row["reference"], "title": row["title"],
            "coverage": row.get("coverage"), "word_offset": row["word_offset"],
            "excerpt": row["text"], "score": round(bm25_score, 6),
            "bm25_score": round(bm25_score, 6),
            "title_overlap": round(title_overlap(query, row["title"]), 4),
            "numeric_overlap": round(numeric_overlap(query, row["title"] + " " + row["text"]), 4),
            "matched_terms": sorted(set(terms).intersection(_tokens(row["title"] + " " + row["text"]))),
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


def _location(row) -> dict:
    """Structural location fields (section, page, lines) of a passage row."""
    keys = row.keys()
    return {key: row[key] for key in ("section", "page", "line_start", "line_end") if key in keys}


def context_header(chunk: dict) -> str:
    """Build deterministic indexing context from the chunk's existing metadata."""
    source, _, path = chunk["reference"].partition(":")
    fields = [f"Title: {chunk['title']}", f"Source: {source}"]
    if chunk.get("section"):
        fields.append(f"Section: {chunk['section']}")
    if source == "code" and path:
        fields.append(f"File: {path}")
    return " | ".join(fields)


def _source_hint(reference: str, metadata: dict | None = None) -> str:
    source_type = reference.partition(":")[0]
    labels = {"code": "code source implementation", "notes": "note knowledge document",
              "zotero": "paper article study webpage reference",
              "papers": "paper article study pdf reference"}
    hint = labels.get(source_type, source_type)
    if metadata:
        authors = metadata.get("authors", [])
        if isinstance(authors, list):
            hint += " " + " ".join(str(author) for author in authors)
    return hint


def bm25_passages(passages: list[dict], query: str, *, limit: int = 40) -> list[tuple[dict, float]]:
    """Rank individual index passages with BM25 (several per reference allowed).

    Returns ``(row, score)`` pairs with higher scores first. Unlike
    :func:`search_index_passages` this applies no per-reference de-duplication
    and no anchor filtering; callers fuse it with other channels.
    """
    terms = list(dict.fromkeys(_tokens(query)))
    raw_match = raw_match_expression(query, columns=("title", "source_hint", "passage"))
    stem_match = stem_match_expression(query)
    if not terms or raw_match is None or not passages:
        return []
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("""CREATE VIRTUAL TABLE passages USING fts5(
            position UNINDEXED, title, source_hint, passage,
            tokenize='unicode61 remove_diacritics 2'
        )""")
        db.execute("""CREATE VIRTUAL TABLE stems USING fts5(
            position UNINDEXED, stemmed,
            tokenize='unicode61 remove_diacritics 2'
        )""")
        def indexed():
            for position, row in enumerate(passages):
                hint = _source_hint(row["reference"], row)
                stemmed = _stemmed_index_text(
                    " ".join((row.get("title", ""), hint, row.get("text", "")))
                )
                yield position, row.get("title", ""), hint, row.get("text", ""), stemmed
        records = list(indexed())
        db.executemany(
            "INSERT INTO passages VALUES (?, ?, ?, ?)",
            ((position, title, hint, text) for position, title, hint, text, _ in records),
        )
        db.executemany(
            "INSERT INTO stems VALUES (?, ?)",
            ((position, stemmed) for position, *_, stemmed in records),
        )
        scores = {
            int(position): max(0.0, -rank) for position, rank in db.execute(
                """SELECT position, bm25(passages, 0, 12, 4, 1) AS rank FROM passages
                WHERE passages MATCH ? ORDER BY rank LIMIT ?""", (raw_match, limit))
        }
        if stem_match is not None and len(scores) < limit:
            for position, rank in db.execute(
                """SELECT position, bm25(stems, 0, 1) AS rank FROM stems
                WHERE stems MATCH ? ORDER BY rank LIMIT ?""", (stem_match, limit)
            ):
                scores.setdefault(int(position), max(0.0, -rank))
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return [(passages[position], score) for position, score in ranked]
