"""Bibliographic citation records for cited sources.

The index stores one row per passage. This module turns the rows of the cited
sources into stable citation records (title, authors, year, venue, DOI/arXiv,
locator) and exports them as BibTeX, CSL-JSON or RIS. It is deliberately
corpus agnostic: every heuristic is generic (first author, first title word,
standard identifier patterns).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

_DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"<>]+", re.I)
_ARXIV = re.compile(
    r"(?:arxiv\s*:\s*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5})(v\d+)?", re.I
)
_YEAR = re.compile(r"(?:19|20)\d{2}")
_SLUG = re.compile(r"[^a-z0-9]+")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_TITLE_STOPWORDS = {
    "a", "an", "the", "of", "on", "in", "for", "and", "to", "with", "at", "by",
    "from", "as", "is", "are", "el", "la", "los", "las", "un", "una", "unos",
    "unas", "de", "del", "en", "y", "o", "para", "por", "con", "sobre",
}
_ACCENTS = {
    "\u0300": "`", "\u0301": "'", "\u0302": "^", "\u0303": "~",
    "\u0304": "=", "\u0306": "u", "\u0307": ".", "\u0308": '"',
    "\u030c": "v", "\u0327": "c",
}
_SPECIAL = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_ZOTERO_TYPES = {
    "journalArticle": "article-journal",
    "magazineArticle": "article-magazine",
    "newspaperArticle": "article-newspaper",
    "conferencePaper": "paper-conference",
    "bookSection": "chapter",
    "book": "book",
    "thesis": "thesis",
    "report": "report",
    "preprint": "article",
    "webpage": "webpage",
    "blogPost": "webpage",
    "forumPost": "webpage",
    "software": "software",
    "computerProgram": "software",
    "dataset": "dataset",
    "manuscript": "manuscript",
}
_BIBTEX_TYPES = {
    "article-journal": "article", "article-magazine": "article",
    "article-newspaper": "article", "article": "article",
    "paper-conference": "inproceedings", "book": "book", "chapter": "incollection",
    "thesis": "phdthesis", "report": "techreport", "software": "misc",
    "webpage": "misc", "dataset": "misc", "manuscript": "unpublished",
}
_RIS_TYPES = {
    "article-journal": "JOUR", "article-magazine": "MGZN", "article-newspaper": "NEWS",
    "article": "GEN", "paper-conference": "CONF", "book": "BOOK", "chapter": "CHAP",
    "thesis": "THES", "report": "RPRT", "software": "COMP", "webpage": "ELEC",
    "dataset": "DATA", "manuscript": "MANSCPT",
}
_RECORD_KEYS = (
    "key", "type", "item_type", "title", "authors", "year", "venue", "doi",
    "arxiv", "url", "reference", "source_type", "zotero_key", "page", "section",
    "line_start", "line_end",
)


def _slug(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(char for char in text if not unicodedata.combining(char))
    return _SLUG.sub("", text.casefold())


def _split_name(name: Any) -> tuple[str, str]:
    text = " ".join(str(name or "").split())
    if not text:
        return "", ""
    if "," in text:
        family, given = text.split(",", 1)
        return family.strip(), given.strip()
    parts = text.split()
    return parts[-1], " ".join(parts[:-1])


def _author_parts(author: Any) -> tuple[str, str]:
    if isinstance(author, dict):
        family = author.get("family") or author.get("last") or author.get("name") or ""
        given = author.get("given") or author.get("first") or ""
        if family and not given:
            return _split_name(family)
        return str(family).strip(), str(given).strip()
    return _split_name(author)


def _normalize_authors(value: Any) -> list[Any]:
    if not value:
        return []
    if isinstance(value, str):
        parts = [part.strip() for part in re.split(r";|\band\b", value) if part.strip()]
        return parts or [value.strip()]
    if isinstance(value, (list, tuple)):
        return [item for item in value if item]
    return [value]


def _first_family(authors: Sequence[Any]) -> str:
    if not authors:
        return ""
    family, _ = _author_parts(authors[0])
    return family or str(authors[0])


def _first_title_word(title: Any) -> str:
    words = _WORD.findall(str(title or ""))
    for word in words:
        if word.casefold() not in _TITLE_STOPWORDS:
            return word
    return words[0] if words else ""


def _key_suffix(index: int) -> str:
    letters = ""
    while index > 0:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("a") + remainder) + letters
    return letters


def citation_key(record: dict) -> str:
    """Return the stable ``firstauthorYEARfirstword`` key for one record."""
    author = _slug(_first_family(_normalize_authors(record.get("authors")))) or "anon"
    years = _YEAR.findall(str(record.get("year") or ""))
    year = years[0] if years else "nd"
    word = _slug(_first_title_word(record.get("title"))) or "untitled"
    return f"{author}{year}{word}"


def assign_keys(records: Iterable[dict]) -> list[dict]:
    """Return copies of ``records`` with deterministic, deduplicated keys."""
    records = [dict(record) for record in records]
    bases = [
        (citation_key(record), str(record.get("reference") or ""), index)
        for index, record in enumerate(records)
    ]
    used: set[str] = set()
    keys: dict[int, str] = {}
    for base, _reference, index in sorted(bases):
        key = base
        if key in used:
            suffix = 1
            while f"{base}{_key_suffix(suffix)}" in used:
                suffix += 1
            key = f"{base}{_key_suffix(suffix)}"
        used.add(key)
        keys[index] = key
    for index, record in enumerate(records):
        record["key"] = keys[index]
    return records


def latex_escape(value: Any) -> str:
    """Escape LaTeX specials and render common accents as macros."""
    escaped = "".join(_SPECIAL.get(char, char) for char in str(value or ""))
    decomposed = unicodedata.normalize("NFD", escaped)
    result: list[str] = []
    index = 0
    while index < len(decomposed):
        char = decomposed[index]
        marks = []
        cursor = index + 1
        while cursor < len(decomposed) and unicodedata.combining(decomposed[cursor]):
            marks.append(decomposed[cursor])
            cursor += 1
        mark = next((_ACCENTS[item] for item in marks if item in _ACCENTS), None)
        if mark and char.isalpha():
            result.append("{\\%s%s}" % (mark, char))
        else:
            result.append(char)
            for extra in marks:
                result.append(unicodedata.normalize("NFC", extra))
        index = cursor
    return "".join(result)


def _clean_doi(value: str) -> str:
    return value.strip().rstrip(".,;:)]}\"'")


def _identifiers(text: str) -> tuple[str | None, str | None]:
    doi = _DOI.search(text or "")
    arxiv = _ARXIV.search(text or "")
    arxiv_value = None
    if arxiv:
        arxiv_value = arxiv.group(1) + (arxiv.group(2) or "")
    return (_clean_doi(doi.group(0)) if doi else None), arxiv_value


def _normalize_year(value: Any) -> str | None:
    match = _YEAR.search(str(value or ""))
    return match.group(0) if match else None


def _first_value(rows: Sequence[dict], *names: str) -> Any:
    for row in rows:
        for name in names:
            value = row.get(name)
            if value not in (None, "", [], {}):
                return value
    return None


def _csl_type(reference: str, item_type: Any) -> str:
    source = reference.split(":", 1)[0]
    if source == "code":
        return "software"
    if source == "notes":
        return "webpage"
    if source == "papers":
        return "article"
    return _ZOTERO_TYPES.get(str(item_type or ""), "article")


def _file_url(config, reference: str, row: dict) -> str | None:
    source, _, key = reference.partition(":")
    if source == "zotero":
        return f"zotero://select/library/items/{key}"
    root = getattr(config, f"{source}_path", None) if config is not None else None
    if not root:
        return None
    try:
        uri = (Path(root) / key).resolve().as_uri()
    except (OSError, ValueError):
        return None
    if row.get("line_start"):
        return f"{uri}#L{row['line_start']}-L{row.get('line_end') or row['line_start']}"
    if row.get("page"):
        return f"{uri}#page={row['page']}"
    return uri


def build_citation(reference: str, rows: Sequence[dict], *, config=None) -> dict:
    """Build one citation record from the indexed rows of ``reference``."""
    rows = sorted(rows, key=lambda row: int(row.get("word_offset") or 0))
    source, _, key = reference.partition(":")
    first = rows[0] if rows else {}
    title = _first_value(rows, "title") or key or reference
    authors = _normalize_authors(_first_value(rows, "authors"))
    year = _normalize_year(_first_value(rows, "year"))
    venue = _first_value(rows, "publication", "venue")
    doi = _first_value(rows, "doi")
    arxiv = _first_value(rows, "arxiv")
    if not doi or not arxiv:
        text = "\n".join(str(row.get("text") or "") for row in rows[:5])
        scanned_doi, scanned_arxiv = _identifiers(text)
        doi = doi or scanned_doi
        arxiv = arxiv or scanned_arxiv
    if source == "papers" and not arxiv:
        match = re.search(r"(?<![\d.])(\d{4}\.\d{4,5}(?:v\d+)?)(?!\d)", key, re.I)
        arxiv = match.group(1) if match else None
    if arxiv and not year:
        year = str(2000 + int(str(arxiv)[:2]))
    doi = _clean_doi(str(doi)) if doi else None
    row = first
    record = {
        "key": None,
        "type": _csl_type(reference, _first_value(rows, "item_type")),
        "item_type": _first_value(rows, "item_type"),
        "title": str(title),
        "authors": authors,
        "year": year,
        "venue": str(venue) if venue else None,
        "doi": doi,
        "arxiv": arxiv,
        "url": _file_url(config, reference, row),
        "reference": reference,
        "source_type": source,
        "zotero_key": key if source == "zotero" else None,
        "page": row.get("page"),
        "section": row.get("section"),
        "line_start": row.get("line_start"),
        "line_end": row.get("line_end"),
    }
    record["key"] = citation_key(record)
    return record


def _group_rows(rows: Iterable[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        reference = row.get("reference")
        if reference:
            grouped[reference].append(row)
    return grouped


def citation_records(
    references: Iterable[str], rows: Iterable[dict], *, config=None, strict: bool = False,
) -> list[dict]:
    """Return deduplicated citation records for ``references``."""
    grouped = _group_rows(rows)
    records = []
    missing = []
    for reference in dict.fromkeys(references):
        matched = grouped.get(reference)
        if not matched:
            if strict:
                missing.append(reference)
                continue
            matched = [{"reference": reference}]
        records.append(build_citation(reference, matched, config=config))
    if missing:
        raise ValueError(
            "No indexed document matches " + ", ".join(repr(item) for item in missing)
        )
    return assign_keys(records)


def _row_from_evidence(item: dict) -> dict:
    row = {
        key: item.get(key)
        for key in ("title", "page", "section", "line_start", "line_end", "item_type",
                    "authors", "year", "publication", "venue", "doi", "arxiv")
        if item.get(key) is not None
    }
    row["reference"] = item.get("reference")
    row["text"] = item.get("excerpt") or item.get("quote") or ""
    return row


def records_for_evidence(
    evidence: Sequence[dict], rows: Iterable[dict] | None = None, *, config=None,
) -> list[dict]:
    """Return citation records for the sources cited by an answer's evidence."""
    grouped = _group_rows(rows or [])
    fallback: dict[str, dict] = {}
    order: list[str] = []
    for item in evidence:
        reference = item.get("reference")
        if not reference or reference in fallback:
            continue
        fallback[reference] = item
        order.append(reference)
    records = []
    for reference in order:
        matched = grouped.get(reference) or [_row_from_evidence(fallback[reference])]
        records.append(build_citation(reference, matched, config=config))
    return assign_keys(records)


def _relation(item: dict) -> str:
    value = str(item.get("relation") or "supports").strip().lower()
    return value if value else "supports"


def answer_document(
    result: dict, *, evidence: Sequence[dict] | None = None,
    rows: Iterable[dict] | None = None, config=None, require_claims: bool = True,
) -> dict:
    """Return the stable ``--format json`` document for an answer or search result."""
    evidence = list(result.get("evidence") or evidence or [])
    claims = []
    for claim in result.get("claims") or []:
        indexes = claim.get("citations") or [claim.get("citation")]
        items = [evidence[i - 1] for i in indexes if isinstance(i, int) and 1 <= i <= len(evidence)]
        if not items:
            continue
        claims.append({
            "text": claim.get("statement") or claim.get("text") or "",
            "citations": [{
                "reference": item.get("reference"),
                "quote": item.get("excerpt") or item.get("quote") or "",
                "page": item.get("page"),
                "section": item.get("section"),
                "relation": _relation(item),
            } for item in items],
        })
    document = {
        "answer": result.get("answer"),
        "claims": claims,
        "references": records_for_evidence(evidence, rows=rows, config=config),
        "abstained": bool(
            result.get("status") == "no_evidence"
            or (require_claims and not claims)
            or (not require_claims and not evidence)
        ),
    }
    if result.get("confidence") is not None:
        document["confidence"] = result["confidence"]
    return document


def _author_text(authors: Sequence[Any]) -> str:
    parts = []
    for author in authors:
        family, given = _author_parts(author)
        if family and given:
            parts.append(f"{family}, {given}")
        elif family:
            parts.append(family)
    return "; ".join(parts)


def _reference_line(record: dict) -> str:
    authors = _author_text(_normalize_authors(record.get("authors")))
    year = record.get("year")
    title = record.get("title") or record.get("reference") or ""
    line = f"{authors} " if authors else ""
    line += f"({year}). " if year else ""
    line += f"*{title}*."
    if record.get("venue"):
        line += f" {record['venue']}."
    if record.get("page"):
        line += f" p. {record['page']}."
    if record.get("line_start"):
        end = record.get("line_end") or record["line_start"]
        line += f" lines {record['line_start']}-{end}."
    if record.get("doi"):
        line += f" https://doi.org/{record['doi']}"
    elif record.get("arxiv"):
        line += f" arXiv:{record['arxiv']}"
    elif record.get("url"):
        line += f" {record['url']}"
    return " ".join(line.split())


def render_markdown(
    result: dict, *, document: dict | None = None, rows: Iterable[dict] | None = None,
    config=None, require_claims: bool = True, title: str = "References",
) -> str:
    """Render an answer (or search result) with numbered citations and pages."""
    document = document or answer_document(
        result, rows=rows, config=config, require_claims=require_claims,
    )
    lines: list[str] = []
    if document.get("answer"):
        evidence = result.get("evidence") or []
        numbers = {record.get("reference"): number for number, record in
                   enumerate(document.get("references") or [], 1)}
        def cite_marker(match):
            index = int(match.group(1)) - 1
            if not 0 <= index < len(evidence):
                return match.group(0)
            item = evidence[index]
            number = numbers.get(item.get("reference"))
            if number is None:
                return match.group(0)
            page = f", p. {item['page']}" if item.get("page") else ""
            return f"[{number}{page}]"
        lines.append(re.sub(r"\[(\d+)\]", cite_marker, str(document["answer"])))
    elif not require_claims:
        for number, item in enumerate(result.get("evidence") or [], 1):
            location = ", ".join(
                value for value in (
                    item.get("section"),
                    f"p. {item['page']}" if item.get("page") else None,
                    f"lines {item['line_start']}-{item.get('line_end') or item['line_start']}"
                    if item.get("line_start") else None,
                ) if value
            )
            number = next((i for i, record in enumerate(document["references"], 1)
                           if record.get("reference") == item.get("reference")), number)
            heading = f"[{number}] {item.get('title') or item.get('reference')}"
            lines.append(heading + (f" — {location}" if location else ""))
            lines.append(str(item.get("excerpt") or item.get("quote") or ""))
            lines.append("")
    elif document.get("abstained"):
        lines.append("No usable evidence was found for this question.")
    if document.get("references"):
        lines.extend(["", f"## {title}", ""])
        for number, record in enumerate(document["references"], 1):
            lines.append(f"{number}. {_reference_line(record)}")
    return "\n".join(lines).strip()


def _bibtex_authors(authors: Sequence[Any]) -> str:
    parts = []
    for author in authors:
        family, given = _author_parts(author)
        if family and given:
            parts.append(f"{latex_escape(family)}, {latex_escape(given)}")
        elif family:
            parts.append(latex_escape(family))
    return " and ".join(parts)


def _bibtex_entry(record: dict) -> str:
    kind = _BIBTEX_TYPES.get(str(record.get("type") or ""), "misc")
    if record.get("arxiv") and not record.get("venue") and not record.get("doi") and record.get("source_type") == "papers":
        kind = "misc"
    fields: list[tuple[str, str]] = []
    authors = _bibtex_authors(_normalize_authors(record.get("authors")))
    if authors:
        fields.append(("author", authors))
    fields.append(("title", latex_escape(record.get("title") or record.get("reference") or "")))
    if record.get("venue"):
        venue_field = {
            "article": "journal", "inproceedings": "booktitle", "incollection": "booktitle",
            "phdthesis": "school", "techreport": "institution",
        }.get(kind, "howpublished")
        fields.append((venue_field, latex_escape(record["venue"])))
    if record.get("year"):
        fields.append(("year", latex_escape(record["year"])))
    if record.get("doi"):
        fields.append(("doi", str(record["doi"])))
    if record.get("arxiv"):
        fields.append(("eprint", latex_escape(record["arxiv"])))
        fields.append(("archivePrefix", "arXiv"))
    if record.get("url"):
        fields.append(("url", str(record["url"])))
    if kind == "unpublished" and record.get("reference"):
        fields.append(("note", latex_escape(record["reference"])))
    lines = [f"@{kind}{{{record.get('key') or citation_key(record)},"]
    for name, value in fields:
        lines.append(f"  {name} = {{{value}}},")
    if len(lines) > 1:
        lines[-1] = lines[-1].rstrip(",")
    lines.append("}")
    return "\n".join(lines)


def to_bibtex(records: Iterable[dict]) -> str:
    """Export citation records as a deduplicated BibTeX bibliography."""
    entries = []
    seen = set()
    for record in assign_keys(records):
        identity = record.get("reference") or record.get("key")
        if identity in seen:
            continue
        seen.add(identity)
        entries.append(_bibtex_entry(record))
    return "\n\n".join(entries) + ("\n" if entries else "")


def to_csl(records: Iterable[dict]) -> list[dict]:
    """Return citation records as CSL-JSON objects."""
    items = []
    for record in assign_keys(records):
        item = {
            "id": record.get("key"),
            "type": record.get("type") or "article",
            "title": record.get("title") or "",
        }
        authors = []
        for author in _normalize_authors(record.get("authors")):
            family, given = _author_parts(author)
            if family and given:
                authors.append({"family": family, "given": given})
            elif family:
                authors.append({"literal": family})
        if authors:
            item["author"] = authors
        if record.get("year"):
            item["issued"] = {"date-parts": [[int(record["year"])]]}
        if record.get("venue"):
            item["container-title"] = record["venue"]
        if record.get("doi"):
            item["DOI"] = record["doi"]
        if record.get("arxiv"):
            item["URL"] = f"https://arxiv.org/abs/{record['arxiv']}"
        elif record.get("url"):
            item["URL"] = record["url"]
        items.append(item)
    return items


def to_csl_json(records: Iterable[dict]) -> str:
    """Export citation records as a CSL-JSON array."""
    return json.dumps(to_csl(records), ensure_ascii=False, indent=2)


def to_ris(records: Iterable[dict]) -> str:
    """Export citation records as RIS entries."""
    lines: list[str] = []
    for record in assign_keys(records):
        lines.append(f"TY  - {_RIS_TYPES.get(str(record.get('type') or ''), 'GEN')}")
        for author in _normalize_authors(record.get("authors")):
            family, given = _author_parts(author)
            name = f"{family}, {given}" if family and given else family or given
            if name:
                lines.append(f"AU  - {name}")
        lines.append(f"TI  - {record.get('title') or record.get('reference') or ''}")
        if record.get("year"):
            lines.append(f"PY  - {record['year']}")
        if record.get("venue"):
            tag = "T2" if record.get("type") == "paper-conference" else "JO"
            lines.append(f"{tag}  - {record['venue']}")
        if record.get("doi"):
            lines.append(f"DO  - {record['doi']}")
        if record.get("arxiv"):
            lines.append(f"UR  - https://arxiv.org/abs/{record['arxiv']}")
        elif record.get("url"):
            lines.append(f"UR  - {record['url']}")
        if record.get("reference"):
            lines.append(f"N1  - {record['reference']}")
        lines.append("ER  - ")
    return "\n".join(lines) + ("\n" if lines else "")
