"""Deterministic knowledge graph edges extracted at sync time (no LLM).

The graph is deliberately narrow and reproducible: every edge comes from an
explicit textual signal in the user's own artifacts.

* ``cites``     paper -> paper (References section) and notes/LaTeX ``\\cite``.
* ``mentions``  code/comments/docstrings/README -> paper (titles, DOIs, arXiv
                ids, BibTeX keys and first-author + year mentions).
* ``imports``   Python file -> Python file (``import`` / ``from ... import``).
* ``wikilink``  Obsidian ``[[target]]`` links.
* ``link``      Markdown relative links.
* ``includes``  LaTeX ``\\input`` / ``\\include``.

Edges are stored by :class:`research_rag.store.IndexStore` in an ``edges``
table. Everything here is corpus agnostic and pure standard library.
"""

from __future__ import annotations

import ast
import posixpath
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import PurePosixPath
from typing import Iterable, Sequence
from urllib.parse import unquote

from research_rag.chunking import document_body
from research_rag.models import Document, SourceType
from research_rag.store import StoreError

PAPER_TYPES = {SourceType.PAPERS, SourceType.ZOTERO}
NOTE_TYPES = {SourceType.NOTES}

KIND_CITES = "cites"
KIND_MENTIONS = "mentions"
KIND_IMPORTS = "imports"
KIND_WIKILINK = "wikilink"
KIND_LINK = "link"
KIND_INCLUDES = "includes"
KINDS = (KIND_CITES, KIND_MENTIONS, KIND_IMPORTS, KIND_WIKILINK, KIND_LINK, KIND_INCLUDES)

_TITLE_THRESHOLD = 0.9
_MIN_TITLE_CHARS = 12

_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>;,]+)", re.I)
_ARXIV = re.compile(
    r"arxiv[:\s/]*((?:\d{4}\.\d{4,5})(?:v\d+)?|[a-z][a-z-]+/\d{7}(?:v\d+)?)", re.I
)
_CITE = re.compile(r"\\cite[a-zA-Z]*\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")
_INPUT = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")
_WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_MD_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_REF_HEADING = re.compile(
    r"(?im)^\s*(?:\d+\.?\s*)?(?:references|bibliography|referencias|bibliograf[ií]a|"
    r"works cited|literature cited)\s*$"
)
_REF_START = re.compile(r"^\s*(?:\[\d+\]|\d+\.\s|[A-Z][\w'’.-]+,\s+[A-Z]\.|[A-Z][\w'’.-]+\s+et\s+al)")
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.I)


@dataclass
class _Doc:
    reference: str
    source_type: SourceType
    source_key: str
    title: str
    body: str
    metadata: dict

    @property
    def suffix(self) -> str:
        return PurePosixPath(self.source_key).suffix.lower()


@dataclass
class _PaperTarget:
    reference: str
    title: str
    title_norm: str
    dois: tuple[str, ...]
    arxivs: tuple[str, ...]
    author: str
    year: str


@dataclass
class _Index:
    targets: list[_PaperTarget] = field(default_factory=list)
    by_doi: dict[str, list[str]] = field(default_factory=dict)
    by_arxiv: dict[str, list[str]] = field(default_factory=dict)
    by_cite: dict[str, list[str]] = field(default_factory=dict)


# --------------------------------------------------------------------- helpers
def _doc(document: Document) -> _Doc:
    return _Doc(
        reference=f"{document.source_type.value}:{document.source_key}",
        source_type=document.source_type,
        source_key=document.source_key,
        title=document.title or "",
        body=document_body(document),
        metadata=document.metadata or {},
    )


def _fold(text: object) -> str:
    value = unicodedata.normalize("NFKD", str(text or ""))
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = re.sub(r"[^a-z0-9]+", " ", value.casefold())
    return " ".join(value.split())


def _squash(text: str) -> str:
    return text.replace(" ", "")


def _dois(text: str) -> list[str]:
    found: list[str] = []
    for match in _DOI.finditer(text or ""):
        value = match.group(1).rstrip(".,;:)]}").casefold()
        if value and value not in found:
            found.append(value)
    return found


def _arxivs(text: str) -> list[str]:
    found: list[str] = []
    for match in _ARXIV.finditer(text or ""):
        value = match.group(1).casefold()
        if value not in found:
            found.append(value)
    return found


def _targets(papers: Sequence[_Doc]) -> list[_PaperTarget]:
    targets = []
    for paper in papers:
        dois = list(_dois(str(paper.metadata.get("doi") or "")))
        for doi in _dois(paper.body[:8000]):
            if doi not in dois:
                dois.append(doi)
        arxiv_value = str(paper.metadata.get("arxiv") or "")
        if arxiv_value and "arxiv" not in arxiv_value.casefold():
            arxiv_value = f"arxiv:{arxiv_value}"
        arxivs = list(_arxivs(arxiv_value))
        for arxiv in _arxivs(paper.body[:8000]):
            if arxiv not in arxivs:
                arxivs.append(arxiv)
        authors = paper.metadata.get("authors") or []
        if isinstance(authors, str):
            authors = [authors]
        author = ""
        if authors:
            first = str(authors[0]).strip()
            author = first.split()[-1] if first.split() else ""
        year = str(paper.metadata.get("year") or "")
        targets.append(_PaperTarget(
            reference=paper.reference, title=paper.title, title_norm=_fold(paper.title),
            dois=tuple(dois), arxivs=tuple(arxivs), author=author, year=year,
        ))
    return targets


def _title_matchable(title_norm: str) -> bool:
    return len(title_norm) >= _MIN_TITLE_CHARS and (
        len(title_norm.split()) >= 3 or len(title_norm) >= 20
    )


def _window_ratio(title_norm: str, entry_norm: str) -> float:
    wanted, words = title_norm.split(), entry_norm.split()
    if not wanted or not words:
        return 0.0
    if len(words) < len(wanted):
        return SequenceMatcher(None, title_norm, entry_norm).ratio()
    best = 0.0
    for start in range(len(words) - len(wanted) + 1):
        candidate = " ".join(words[start:start + len(wanted)])
        best = max(best, SequenceMatcher(None, title_norm, candidate).ratio())
    return best


def _title_in(title_norm: str, text_norm: str) -> bool:
    if not _title_matchable(title_norm) or not text_norm:
        return False
    return title_norm in text_norm or _squash(title_norm) in _squash(text_norm)


def _fuzzy_entry(title_norm: str, entries: Iterable[str]) -> str | None:
    if not _title_matchable(title_norm):
        return None
    for entry in entries:
        entry_norm = _fold(entry)
        if not entry_norm:
            continue
        if _title_in(title_norm, entry_norm):
            return entry
        if _window_ratio(title_norm, entry_norm) >= _TITLE_THRESHOLD:
            return entry
    return None


def _reference_entries(body: str) -> tuple[list[str], str]:
    matches = list(_REF_HEADING.finditer(body))
    if not matches:
        return [], ""
    text = body[matches[-1].end():]
    entries: list[str] = []
    current: list[str] = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line:
            if current:
                entries.append(" ".join(current))
                current = []
            continue
        if current and _REF_START.match(line):
            entries.append(" ".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        entries.append(" ".join(current))
    return entries, text


def _add(edges: list[dict], seen: set[tuple[str, str, str]], src: str, dst: str,
         kind: str, evidence: str) -> None:
    if not src or not dst or src == dst:
        return
    key = (src, dst, kind)
    if key in seen:
        return
    seen.add(key)
    edges.append({"src": src, "dst": dst, "kind": kind, "evidence": " ".join(evidence.split())[:500]})


# --------------------------------------------------------------- paper citation
def _citation_evidence(target: _PaperTarget, refs_norm: str, entries: list[str]) -> str | None:
    for doi in target.dois:
        if _fold(doi) in refs_norm:
            return f"doi: {doi}"
    for arxiv in target.arxivs:
        if _fold(arxiv) in refs_norm:
            return f"arxiv: {arxiv}"
    if _title_in(target.title_norm, refs_norm):
        return f"reference mentions: {target.title}"
    entry = _fuzzy_entry(target.title_norm, entries)
    if entry:
        return f"reference: {entry[:200]}"
    return None


def _paper_citations(edges: list[dict], seen: set[tuple[str, str, str]],
                     papers: Sequence[_Doc], targets: Sequence[_PaperTarget]) -> None:
    for source in papers:
        entries, section = _reference_entries(source.body)
        if not section:
            continue
        refs_norm = _fold(section)
        for target in targets:
            if target.reference == source.reference:
                continue
            evidence = _citation_evidence(target, refs_norm, entries)
            if evidence:
                _add(edges, seen, source.reference, target.reference, KIND_CITES, evidence)


# --------------------------------------------------------------------- BibTeX
def _bib_entries(body: str) -> Iterable[tuple[str, dict[str, str]]]:
    for match in re.finditer(r"@\w+\s*\{", body):
        start = match.end() - 1
        depth, end = 0, None
        for index in range(start, len(body)):
            char = body[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index
                    break
        if end is None:
            continue
        key, _, rest = body[start + 1:end].partition(",")
        fields: dict[str, str] = {}
        for field_match in re.finditer(r"(\w+)\s*=\s*\{([^{}]*)\}", rest):
            fields[field_match.group(1).casefold()] = " ".join(field_match.group(2).split())
        for field_match in re.finditer(r"(\w+)\s*=\s*\"([^\"]*)\"", rest):
            fields.setdefault(field_match.group(1).casefold(), " ".join(field_match.group(2).split()))
        if key.strip():
            yield key.strip(), fields


def _bib_index(docs: Sequence[_Doc], targets: Sequence[_PaperTarget]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for doc in docs:
        if doc.suffix != ".bib":
            continue
        for key, fields in _bib_entries(doc.body):
            doi = (_dois(fields.get("doi", "")) or [None])[0]
            title = _fold(fields.get("title", ""))
            for target in targets:
                matched = (doi and doi in target.dois) or (title and title == target.title_norm)
                if not matched and title:
                    matched = _window_ratio(title, target.title_norm) >= _TITLE_THRESHOLD
                if matched:
                    index.setdefault(key.casefold(), []).append(target.reference)
                    break
    for target in targets:
        key = target.reference.split(":", 1)[1]
        for alias in (key.casefold(), PurePosixPath(key).stem.casefold()):
            index.setdefault(alias, []).append(target.reference)
    return index


# ---------------------------------------------------------------- code mentions
def _author_year(body: str, target: _PaperTarget) -> bool:
    if len(target.author) < 3 or not target.year:
        return False
    pattern = re.compile(
        r"\b" + re.escape(target.author) + r"\b[^.\n]{0,80}?\b" + re.escape(target.year) + r"\b",
        re.I,
    )
    return bool(pattern.search(body))


def _code_mentions(edges: list[dict], seen: set[tuple[str, str, str]], docs: Sequence[_Doc],
                   index: _Index) -> None:
    for doc in docs:
        if doc.source_type is not SourceType.CODE or doc.suffix == ".bib":
            continue
        body = doc.body
        for match in _CITE.finditer(body):
            for key in match.group(1).split(","):
                key = key.strip().casefold()
                for target in index.by_cite.get(key, []):
                    _add(edges, seen, doc.reference, target, KIND_MENTIONS, f"\\cite{{{key}}}")
        body_norm = _fold(body)
        for doi in _dois(body):
            for target in index.by_doi.get(doi, []):
                _add(edges, seen, doc.reference, target, KIND_MENTIONS, f"doi: {doi}")
        for arxiv in _arxivs(body):
            for target in index.by_arxiv.get(arxiv, []):
                _add(edges, seen, doc.reference, target, KIND_MENTIONS, f"arxiv: {arxiv}")
        for target in index.targets:
            if target.reference == doc.reference:
                continue
            if _title_in(target.title_norm, body_norm):
                _add(edges, seen, doc.reference, target.reference, KIND_MENTIONS,
                     f"title: {target.title}")
            elif _author_year(body, target):
                _add(edges, seen, doc.reference, target.reference, KIND_MENTIONS,
                     f"{target.author} {target.year}")


# --------------------------------------------------------------- Python imports
def _module_name(source_key: str) -> str:
    path = source_key[:-3] if source_key.lower().endswith(".py") else source_key
    parts = [part for part in path.split("/") if part]
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _module_target(name: str, modules: dict[str, str]) -> str | None:
    parts = [part for part in name.split(".") if part]
    while parts:
        candidate = ".".join(parts)
        if candidate in modules:
            return modules[candidate]
        parts.pop()
    return None


def _relative_module(source_module: str, level: int, module: str | None,
                     is_package: bool) -> str:
    parts = source_module.split(".") if source_module else []
    package = parts if is_package else parts[:-1]
    drop = max(0, level - 1)
    base = package[:len(package) - drop] if drop else package
    return ".".join([*base, *( [module] if module else [])])


def _python_imports(edges: list[dict], seen: set[tuple[str, str, str]], docs: Sequence[_Doc]) -> None:
    modules: dict[str, str] = {}
    by_reference: dict[str, _Doc] = {}
    for doc in docs:
        if doc.source_type is SourceType.CODE and doc.suffix == ".py":
            modules.setdefault(_module_name(doc.source_key), doc.reference)
            by_reference[doc.reference] = doc
    for doc in by_reference.values():
        try:
            tree = ast.parse(doc.body)
        except (SyntaxError, ValueError):
            continue
        module_name = _module_name(doc.source_key)
        is_package = doc.source_key.lower().endswith("__init__.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = _module_target(alias.name, modules)
                    if target:
                        _add(edges, seen, doc.reference, target, KIND_IMPORTS, f"import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    module = _relative_module(module_name, node.level, node.module, is_package)
                target = _module_target(module, modules) if module else None
                if target:
                    _add(edges, seen, doc.reference, target, KIND_IMPORTS,
                         f"from {module} import {', '.join(alias.name for alias in node.names)}")
                for alias in node.names:
                    submodule = f"{module}.{alias.name}" if module else alias.name
                    target = _module_target(submodule, modules)
                    if target:
                        _add(edges, seen, doc.reference, target, KIND_IMPORTS,
                             f"from {module} import {alias.name}")


# --------------------------------------------------------------------- notes
@dataclass
class _LinkIndex:
    path: dict[str, list[str]] = field(default_factory=dict)
    stem: dict[str, list[str]] = field(default_factory=dict)
    title: dict[str, list[str]] = field(default_factory=dict)

    def add(self, doc: _Doc) -> None:
        key = doc.source_key.casefold()
        self.path.setdefault(key, []).append(doc.reference)
        self.stem.setdefault(_fold(PurePosixPath(doc.source_key).stem), []).append(doc.reference)
        if doc.title:
            self.title.setdefault(_fold(doc.title), []).append(doc.reference)


def _resolve_path(source_ref: str, target: str, links: _LinkIndex,
                  suffixes: Sequence[str] = ("",)) -> list[str]:
    target = unquote(target.strip())
    target = target.split("#", 1)[0].split("?", 1)[0].replace("\\", "/")
    if not target or _SCHEME.match(target) or target.startswith("/"):
        return []
    source_key = source_ref.split(":", 1)[1]
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(source_key), target))
    candidates = {resolved, target.removeprefix("./")}
    expanded = set(candidates)
    for candidate in candidates:
        for suffix in suffixes:
            if suffix and not candidate.lower().endswith(suffix):
                expanded.add(candidate + suffix)
    for candidate in sorted(expanded):
        found = links.path.get(candidate.casefold())
        if found:
            return found
    return []


def _resolve_wikilink(source_ref: str, target: str, links: _LinkIndex) -> list[str]:
    found = _resolve_path(source_ref, target, links, suffixes=("", ".md", ".tex", ".py"))
    if found:
        return found
    stem = _fold(PurePosixPath(target.strip()).stem)
    return links.stem.get(stem) or links.title.get(stem) or []


def _resolve_cite(key: str, index: _Index) -> list[str]:
    return index.by_cite.get(key.strip().casefold(), [])


def _note_links(edges: list[dict], seen: set[tuple[str, str, str]], docs: Sequence[_Doc],
                index: _Index) -> None:
    links = _LinkIndex()
    for doc in docs:
        links.add(doc)
    for doc in docs:
        is_note = doc.source_type in NOTE_TYPES
        is_tex = doc.suffix == ".tex"
        if is_note:
            for match in _WIKILINK.finditer(doc.body):
                raw = match.group(1).strip()
                for target in _resolve_wikilink(doc.reference, raw, links):
                    _add(edges, seen, doc.reference, target, KIND_WIKILINK, f"[[{raw}]]")
            for match in _MD_LINK.finditer(doc.body):
                raw = match.group(1).strip()
                for target in _resolve_path(doc.reference, raw, links, suffixes=("", ".md", ".tex")):
                    _add(edges, seen, doc.reference, target, KIND_LINK, f"({raw})")
        if is_note or is_tex:
            for match in _CITE.finditer(doc.body):
                raw = match.group(1).strip()
                for key in raw.split(","):
                    key = key.strip()
                    for target in _resolve_cite(key, index):
                        _add(edges, seen, doc.reference, target, KIND_CITES, f"\\cite{{{key}}}")
            if is_tex:
                for match in _INPUT.finditer(doc.body):
                    raw = match.group(1).strip()
                    for target in _resolve_path(doc.reference, raw, links, suffixes=("", ".tex")):
                        _add(edges, seen, doc.reference, target, KIND_INCLUDES,
                             f"\\input{{{raw}}}")


# ------------------------------------------------------------------- builder
def build_edges(documents: Sequence[Document]) -> list[dict]:
    """Extract every deterministic edge for a corpus of normalized documents."""
    docs = [_doc(document) for document in documents]
    papers = [doc for doc in docs if doc.source_type in PAPER_TYPES]
    targets = _targets(papers)
    index = _Index(targets=targets)
    for target in targets:
        for doi in target.dois:
            index.by_doi.setdefault(doi, []).append(target.reference)
        for arxiv in target.arxivs:
            index.by_arxiv.setdefault(arxiv, []).append(target.reference)
    index.by_cite.update(_bib_index(docs, targets))

    edges: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    _paper_citations(edges, seen, papers, targets)
    _code_mentions(edges, seen, docs, index)
    _python_imports(edges, seen, docs)
    _note_links(edges, seen, docs, index)
    edges.sort(key=lambda edge: (edge["src"], edge["kind"], edge["dst"], edge["evidence"]))
    return edges


# ----------------------------------------------------------------- query side
def _safe_neighbors(store, reference: str, kinds: Sequence[str] | None = None) -> list[dict]:
    try:
        return store.neighbors(reference, kinds=kinds)
    except StoreError:
        return []


def expansion_neighbors(store, references: Sequence[str], *, exclude: Iterable[str] = (),
                        kinds: Sequence[str] | None = None, maximum: int = 8,
                        ) -> list[tuple[str, str, str]]:
    """Return ``(source, neighbor, kind)`` pairs for optional retrieval expansion."""
    result: list[tuple[str, str, str]] = []
    seen = set(exclude)
    for source in references:
        for edge in _safe_neighbors(store, source, kinds):
            target = edge["reference"]
            if not target or target in seen:
                continue
            seen.add(target)
            result.append((source, target, edge["kind"]))
            if len(result) >= maximum:
                return result
    return result


def resolve_reference(rows: Sequence[dict], value: str) -> str:
    """Resolve a reference, path or title fragment to one indexed reference."""
    references = {row["reference"] for row in rows}
    wanted = value.strip()
    if wanted in references:
        return wanted
    path = wanted.replace("\\", "/").removeprefix("./")
    if path in references:
        return path
    for prefix in ("code:", "notes:", "papers:", "zotero:"):
        if path.startswith(prefix) and path in references:
            return path
    matches = [ref for ref in sorted(references) if ref.split(":", 1)[1] == path
               or ref.split(":", 1)[1].endswith("/" + path)]
    if len(matches) == 1:
        return matches[0]
    folded = _fold(wanted)
    titles: dict[str, list[str]] = {}
    for row in rows:
        titles.setdefault(_fold(row.get("title") or ""), []).append(row["reference"])
    title_matches = titles.get(folded, [])
    if len(title_matches) == 1:
        return title_matches[0]
    options = sorted(set([*matches, *title_matches]))
    if len(options) > 1:
        shown = ", ".join(options[:8])
        raise ValueError(f"'{value}' matches several indexed documents: {shown}.")
    raise ValueError(f"No indexed document matches {value!r}.")


def neighbor_report(store, reference: str, *, kinds: Sequence[str] | None = None) -> list[dict]:
    """Neighbors of ``reference`` with direction, kind and evidence."""
    return [
        {
            "reference": edge["reference"], "kind": edge["kind"],
            "evidence": edge.get("evidence", ""), "direction": edge["direction"],
        }
        for edge in _safe_neighbors(store, reference, kinds)
    ]


def graph_neighbors(store, rows: Sequence[dict], value: str) -> dict:
    """Resolve ``value`` and return its graph neighborhood."""
    reference = resolve_reference(rows, value)
    return {"reference": reference, "neighbors": neighbor_report(store, reference)}
