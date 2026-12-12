"""Structure-aware chunking of normalized documents into retrieval passages.

Each source kind is split along its own structure instead of fixed word
windows: Python code by top-level function/class (via :mod:`ast`), Markdown by
heading path, LaTeX by sectioning commands and papers by detected section
headings. Long sections are packed from paragraphs (or sentences) with a small
overlap; bibliography sections are marked ``section="References"`` and left
out of retrieval by default.

Every chunk keeps the literal text of the source span it covers, so quotes and
citations remain exact. All rules are generic document-structure heuristics.
"""

from __future__ import annotations

import ast
import csv
import io
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath

from research_rag.models import Document, SourceType

PAGE_BREAK = "\f"
INDEX_COMPANION_MARKER = "\n\n[Retrieval description]\n"
REFERENCES_SECTION = "References"

TARGET_MAX_WORDS = 250
OVERLAP_MAX_WORDS = 80
MIN_SECTION_WORDS = 40
CODE_MAX_LINES = 80
CODE_MAX_WORDS = 400

_WORD = re.compile(r"\S+")
_BLANK_LINES = re.compile(r"\n[ \t\f\r]*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[\"'“(\[]?[A-ZÁÉÍÓÚÜÑ0-9])")
_MD_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_MD_FENCE = re.compile(r"^\s*(```|~~~)")
_TEX_HEADING = re.compile(
    r"^[ \t]*\\(part|chapter|section|subsection|subsubsection)\*?[ \t]*(?:\[[^\]\n]*\])?[ \t]*\{"
)
_TEX_LEVELS = {"part": 0, "chapter": 1, "section": 2, "subsection": 3, "subsubsection": 4}

# Generic section names of scientific papers and theses (English and Spanish),
# compared after case folding and accent removal.
_PAPER_SECTION_NAMES = {
    "abstract", "resumen", "introduction", "introduccion", "background",
    "antecedentes", "related work", "related works", "trabajo relacionado",
    "trabajos relacionados", "estado del arte", "preliminaries", "preliminares",
    "method", "methods", "methodology", "metodologia", "metodo", "metodos",
    "materials and methods", "materiales y metodos", "approach",
    "proposed method", "metodo propuesto", "experiments", "experimental setup",
    "experimental results", "experimentos", "evaluation", "evaluacion",
    "results", "resultados", "results and discussion", "resultados y discusion",
    "discussion", "discusion", "conclusion", "conclusions", "conclusiones",
    "conclusion and future work", "conclusions and future work",
    "conclusiones y trabajo futuro", "limitations", "limitaciones",
    "future work", "trabajo futuro", "acknowledgments", "acknowledgements",
    "acknowledgment", "agradecimientos", "appendix", "appendices", "apendice",
    "anexo", "anexos",
}
_REFERENCE_NAMES = {
    "references", "bibliography", "referencias", "bibliografia",
    "references and notes", "literature cited", "works cited",
    "referencias bibliograficas",
}
_INLINE_ABSTRACT = re.compile(r"^(abstract|resumen)\s*[—–:.\-]\s*\S", re.I)
_NUMBERING = re.compile(r"^(?:(\d{1,2}(?:\.\d{1,2}){0,3})\.?|([IVX]{1,5})\.)\s+(?=\S)")
_APPENDIX = re.compile(r"^(?:appendix|apendice|anexo)\b", re.I)

# Only repair splits that form a known, general heading word. Short standalone
# words are deliberately excluded: they are common in English and Spanish.
_HEADING_WORDS = set(" ".join(_PAPER_SECTION_NAMES).upper().split()) | {
    "ANALYSIS", "ANALYSES", "MAIN", "TASKS", "DATASETS", "BASELINES",
    "SETTINGS", "TRAINING", "GENERATOR", "CRITIC", "MODEL", "INFERENCE",
    "PROBLEM", "FORMALIZATION", "OVERVIEW", "APPROXIMATE", "EFFECTIVENESS",
    "EFFICIENCY", "EMPIRICAL", "CONVERGENCE", "DISCUSSIONS", "EVALUACIONES",
    "ANALISIS", "EXPERIMENTAL", "RESULTADOS", "EVALUACION", "INTRODUCCION",
}
_STANDALONE_FRAGMENTS = {"AN", "AS", "AT", "BE", "BY", "DO", "EN", "ES", "IF", "IN", "IS", "IT", "LA", "LO", "NO", "OF", "ON", "OR", "TO", "UN"}


def _paper_label(text: str) -> str:
    """Clean a detected label without changing its source span."""
    numbered = _NUMBERING.match(text)
    if numbered and len(text.split()) > 6:
        prefix, rest = text[:numbered.end()], text[numbered.end():]
        text = prefix + re.split(r"\.\s+(?=[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+\b)", rest, maxsplit=1)[0]
    words = text.split()
    cleaned = []
    index = 0
    while index < len(words):
        word = words[index]
        if (index + 1 < len(words) and word.isalpha() and word.isupper()
                and len(word) <= 2 and word not in _STANDALONE_FRAGMENTS
                and words[index + 1].isalpha() and words[index + 1].isupper()
                and words[index + 1] not in _HEADING_WORDS
                and word + words[index + 1] in _HEADING_WORDS):
            cleaned.append(word + words[index + 1])
            index += 2
        else:
            cleaned.append(word)
            index += 1
    return " ".join(cleaned[:12] if numbered else cleaned)


@dataclass
class _Section:
    path: str | None
    start: int
    end: int
    excluded: bool = False


class _Layout:
    """Precomputed word/line/page positions of one document body."""

    def __init__(self, body: str, *, pages: bool):
        self.body = body
        self.word_starts = [match.start() for match in _WORD.finditer(body)]
        self.newlines = [index for index, char in enumerate(body) if char == "\n"]
        self.page_breaks = (
            [index for index, char in enumerate(body) if char == PAGE_BREAK] if pages else None
        )

    def words(self, start: int, end: int) -> int:
        return bisect_left(self.word_starts, end) - bisect_left(self.word_starts, start)

    def word_offset(self, start: int) -> int:
        return bisect_left(self.word_starts, start) + 1

    def line(self, position: int) -> int:
        return bisect_right(self.newlines, position - 1) + 1

    def page(self, position: int) -> int | None:
        if self.page_breaks is None:
            return None
        return bisect_right(self.page_breaks, position) + 1


def _normalize(text: str) -> str:
    value = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in value if not unicodedata.combining(char))


def _trim(body: str, start: int, end: int) -> tuple[int, int]:
    while start < end and body[start].isspace():
        start += 1
    while end > start and body[end - 1].isspace():
        end -= 1
    return start, end


def _lines(body: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, text)`` for each line, ``end`` excluding the newline."""
    result = []
    position = 0
    for raw in body.split("\n"):
        result.append((position, position + len(raw), raw))
        position += len(raw) + 1
    return result


# --------------------------------------------------------------- prose units
def _plain_units(layout: _Layout, start: int, end: int) -> list[tuple[int, int]]:
    """Split a span into paragraphs; oversized paragraphs into sentences/words."""
    body = layout.body
    units = []
    cursor = start
    boundaries = [(m.start(), m.end()) for m in _BLANK_LINES.finditer(body, start, end)]
    for gap_start, gap_end in [*boundaries, (end, end)]:
        span = _trim(body, cursor, gap_start)
        cursor = gap_end
        if span[0] < span[1]:
            units.extend(_split_long(layout, *span))
    return units


def _units(layout: _Layout, start: int, end: int) -> list[tuple[int, int]]:
    # Markdown tables are atomic units when they fit the word budget.
    pattern = re.compile(r"(?m)^\s*\|[^\n]*\|[ \t]*\n[ \t]*\|[ :|\-]+\|[ \t]*(?:\n[ \t]*\|[^\n]*\|[ \t]*)*")
    units = []
    cursor = start
    for match in pattern.finditer(layout.body, start, end):
        units.extend(_plain_units(layout, cursor, match.start()))
        units.extend(_split_long(layout, *match.span()))
        cursor = match.end()
    units.extend(_plain_units(layout, cursor, end))
    return units


def _split_long(layout: _Layout, start: int, end: int) -> list[tuple[int, int]]:
    if layout.words(start, end) <= TARGET_MAX_WORDS:
        return [(start, end)]
    body = layout.body
    pieces = []
    cursor = start
    for match in _SENTENCE_END.finditer(body, start, end):
        pieces.append((cursor, match.start()))
        cursor = match.end()
    pieces.append((cursor, end))
    if len(pieces) > 1:
        return [unit for piece in pieces for unit in _split_long(layout, *_trim(body, *piece))
                if unit[0] < unit[1]]
    # A single run-on sentence: fall back to fixed word windows.
    first = bisect_left(layout.word_starts, start)
    last = bisect_left(layout.word_starts, end)
    result = []
    for index in range(first, last, TARGET_MAX_WORDS):
        stop = min(index + TARGET_MAX_WORDS, last)
        piece_end = end if stop == last else layout.word_starts[stop]
        result.append(_trim(body, layout.word_starts[index], piece_end))
    return result


def _pack(layout: _Layout, units: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Greedily pack units into chunks of at most ``TARGET_MAX_WORDS`` words.

    A new chunk repeats the previous chunk's last unit when it is short, which
    gives roughly one paragraph (or sentence) of overlap.
    """
    chunks = []
    current: list[tuple[int, int]] = []
    count = 0
    for unit in units:
        size = layout.words(*unit)
        if current and count + size > TARGET_MAX_WORDS:
            chunks.append((current[0][0], current[-1][1]))
            last = current[-1]
            last_size = layout.words(*last)
            if len(current) > 1 and last_size <= OVERLAP_MAX_WORDS and last_size + size <= TARGET_MAX_WORDS:
                current, count = [last], last_size
            else:
                current, count = [], 0
        current.append(unit)
        count += size
    if current:
        chunks.append((current[0][0], current[-1][1]))
    return chunks


def _merge_tiny(layout: _Layout, sections: list[_Section]) -> list[_Section]:
    """Merge sections shorter than ``MIN_SECTION_WORDS`` into a neighbour.

    A heading with no body of its own (or tiny text before the first real
    section) is merged forward into the next section, which keeps its path;
    other tiny sections are appended to the previous section. Merges never
    cross a page break or the boundary of an excluded (bibliography) section.
    """
    def key(section: _Section) -> tuple:
        return section.excluded, layout.page(section.start)

    def tiny(section: _Section) -> bool:
        return layout.words(section.start, section.end) < MIN_SECTION_WORDS

    def heading_only(section: _Section) -> bool:
        newline = layout.body.find("\n", section.start, section.end)
        return newline < 0 or layout.words(newline, section.end) == 0

    def combine(group: list[_Section]) -> _Section:
        path = max(group, key=lambda s: layout.words(s.start, s.end)).path
        return _Section(path, group[0].start, group[-1].end, group[0].excluded)

    merged: list[_Section] = []
    leading: list[_Section] = []
    for original in sections:
        section = _Section(original.path, original.start, original.end, original.excluded)
        if leading and key(leading[0]) != key(section):
            merged.append(combine(leading))
            leading = []
        if tiny(section):
            if (merged and not leading and not heading_only(section)
                    and key(merged[-1]) == key(section)):
                merged[-1].end = section.end
            else:
                leading.append(section)
            continue
        if leading:
            section.start = leading[0].start
            leading = []
        merged.append(section)
    if leading:
        if merged and key(merged[-1]) == key(leading[0]):
            merged[-1].end = leading[-1].end
        else:
            merged.append(combine(leading))
    return merged


def _prose_chunks(layout: _Layout, sections: list[_Section]) -> list[tuple[_Section, int, int]]:
    result = []
    for section in sections:
        for start, end in _pack(layout, _units(layout, section.start, section.end)):
            result.append((section, start, end))
    return result


# ------------------------------------------------------------ section finders
def _markdown_sections(body: str) -> list[_Section]:
    sections = [_Section(None, 0, len(body))]
    stack: list[tuple[int, str]] = []
    in_fence = False
    for start, _end, text in _lines(body):
        if _MD_FENCE.match(text):
            in_fence = not in_fence
            continue
        match = None if in_fence else _MD_HEADING.match(text)
        if not match:
            continue
        level, title = len(match.group(1)), match.group(2).strip()
        stack = [item for item in stack if item[0] < level] + [(level, title)]
        sections[-1].end = start
        sections.append(_Section(" > ".join(item[1] for item in stack), start, len(body)))
    return [section for section in sections if section.start < section.end]


def _balanced(text: str, open_index: int) -> str | None:
    depth = 0
    for index in range(open_index, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[open_index + 1:index]
    return None


def _clean_tex(title: str) -> str:
    title = re.sub(r"\\[a-zA-Z]+\*?", " ", title)
    title = re.sub(r"[{}~]", " ", title)
    return " ".join(title.split())


def _latex_sections(body: str) -> list[_Section]:
    sections = [_Section(None, 0, len(body))]
    stack: list[tuple[int, str]] = []
    for match in re.finditer(r"(?m)" + _TEX_HEADING.pattern, body):
        raw = _balanced(body, match.end() - 1)
        if raw is None:
            continue
        title = _clean_tex(raw) or match.group(1)
        level = _TEX_LEVELS[match.group(1)]
        stack = [item for item in stack if item[0] < level] + [(level, title)]
        sections[-1].end = match.start()
        sections.append(_Section(" > ".join(item[1] for item in stack), match.start(), len(body)))
    return [section for section in sections if section.start < section.end]


def _paper_heading(line: str) -> tuple[str, int | None, bool] | None:
    """Classify one line as a paper heading.

    Returns ``(label, depth, is_named)``: ``depth`` is the numbering depth for
    numbered headings (``None`` for unnumbered ones) and ``is_named`` tells
    whether the heading is a known generic section name.
    """
    text = " ".join(line.split())
    inline = _INLINE_ABSTRACT.match(_normalize(text))
    if inline:
        return (inline.group(1).capitalize(), None, True)
    if not text:
        return None
    text = _paper_label(text)
    if len(text) > 90:
        return None
    numbering = _NUMBERING.match(text)
    rest = text[numbering.end():] if numbering else text
    name = _normalize(rest).rstrip(":. ").strip()
    if name in _PAPER_SECTION_NAMES or name in _REFERENCE_NAMES or _APPENDIX.match(name) and len(rest.split()) <= 8:
        depth = None
        if numbering and numbering.group(1):
            depth = numbering.group(1).count(".") + 1
        return (text.rstrip(":"), depth, True)
    if not numbering or not numbering.group(1):
        return None
    number = numbering.group(1)
    words = rest.split()
    depth = number.count(".") + 1
    if (
        int(number.split(".")[0]) > 20
        or not rest[0].isupper()
        or rest[-1] in ".,;:"
        or len(words) > (12 if depth > 1 else 7)
        or sum(char.isalpha() for char in rest) < 0.7 * len(rest.replace(" ", ""))
    ):
        return None
    return (text, depth, False)


def _paper_sections(body: str) -> list[_Section]:
    sections = [_Section(None, 0, len(body))]
    stack: list[tuple[int, str]] = []
    in_references = False
    for start, _end, raw in _lines(body):
        heading = _paper_heading(raw.replace(PAGE_BREAK, ""))
        if heading is None:
            continue
        label, depth, named = heading
        name = _normalize(_NUMBERING.sub("", label)).rstrip(":. ").strip()
        is_reference = name in _REFERENCE_NAMES
        if in_references and not named:
            # Numbered lines inside a bibliography are entries, not headings.
            continue
        if is_reference:
            # A bibliography heading early in the text is usually a table of
            # contents entry; only a late one is treated as the reference list.
            excluded = start >= 0.3 * len(body)
            in_references = excluded
            stack = []
            label = REFERENCES_SECTION if excluded else label
        else:
            excluded = False
            in_references = False
            if depth is None:
                stack = [(1, label)]
            else:
                stack = [item for item in stack if item[0] < depth] + [(depth, label)]
            label = " > ".join(item[1] for item in stack)
        sections[-1].end = start
        sections.append(_Section(label, start, len(body), excluded))
    return [section for section in sections if section.start < section.end]


# ---------------------------------------------------------------- code chunks
def _line_windows(lines: list[tuple[int, int, str]], first: int, last: int,
                  layout: _Layout) -> list[tuple[int, int]]:
    """Group lines ``first..last`` (0-based, inclusive) into windows.

    Windows prefer to end at blank lines and never exceed the code limits.
    """
    blocks: list[tuple[int, int]] = []
    block_start = None
    for index in range(first, last + 1):
        blank = not lines[index][2].strip()
        if blank and block_start is not None:
            blocks.append((block_start, index - 1))
            block_start = None
        elif not blank and block_start is None:
            block_start = index
    if block_start is not None:
        blocks.append((block_start, last))

    def size(a: int, b: int) -> tuple[int, int]:
        return b - a + 1, layout.words(lines[a][0], lines[b][1])

    pieces: list[tuple[int, int]] = []
    for a, b in blocks:
        while size(a, b)[0] > CODE_MAX_LINES or size(a, b)[1] > CODE_MAX_WORDS:
            cut = a
            while cut < b and size(a, cut + 1)[0] <= CODE_MAX_LINES and size(a, cut + 1)[1] <= CODE_MAX_WORDS:
                cut += 1
            pieces.append((a, cut))
            a = cut + 1
        pieces.append((a, b))

    windows: list[tuple[int, int]] = []
    for a, b in pieces:
        if windows:
            wa, _ = windows[-1]
            lines_count, words = size(wa, b)
            if lines_count <= CODE_MAX_LINES and words <= CODE_MAX_WORDS:
                windows[-1] = (wa, b)
                continue
        windows.append((a, b))
    return [(lines[a][0], lines[b][1]) for a, b in windows]


def _node_start(node: ast.stmt) -> int:
    decorators = [d.lineno for d in getattr(node, "decorator_list", [])]
    return min([node.lineno, *decorators])


def _python_groups(nodes: list[ast.stmt], lines: list[tuple[int, int, str]],
                   first_line: int, last_line: int, prefix: str | None,
                   ) -> list[tuple[str | None, int, int, ast.stmt | None]]:
    """Group statements into (label, first, last, def-node) runs (1-based lines)."""
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    groups: list[list] = []
    previous_end = first_line - 1
    for node in nodes:
        start = _node_start(node)
        if isinstance(node, defs):
            # Attach the comment block directly above the definition.
            while start - 1 > previous_end and lines[start - 2][2].lstrip().startswith("#"):
                start -= 1
            label = f"{prefix}.{node.name}" if prefix else node.name
            groups.append([label, start, node.end_lineno, node])
        elif groups and groups[-1][3] is None:
            groups[-1][2] = node.end_lineno
        else:
            groups.append([prefix, start, node.end_lineno, None])
        previous_end = node.end_lineno or start
    if not groups:
        return [(prefix, first_line, last_line, None)]
    groups[0][1] = first_line
    for current, following in zip(groups, groups[1:]):
        current[2] = following[1] - 1
    groups[-1][2] = last_line
    return [tuple(group) for group in groups]


def _python_chunks(layout: _Layout) -> list[tuple[str | None, int, int]] | None:
    body = layout.body
    try:
        tree = ast.parse(body)
    except (SyntaxError, ValueError):
        return None
    lines = _lines(body)

    def emit(label, first, last, node) -> list[tuple[str | None, int, int]]:
        while first < last and not lines[last - 1][2].strip():
            last -= 1
        while first < last and not lines[first - 1][2].strip():
            first += 1
        start, end = lines[first - 1][0], lines[last - 1][1]
        if not body[start:end].strip():
            return []
        small = last - first + 1 <= CODE_MAX_LINES and layout.words(start, end) <= CODE_MAX_WORDS
        if small:
            return [(label, start, end)]
        if isinstance(node, ast.ClassDef) and node.body:
            return [chunk for group in _python_groups(node.body, lines, first, last, label)
                    for chunk in emit(*group)]
        return [(label, a, b) for a, b in _line_windows(lines, first - 1, last - 1, layout)]

    result = []
    for group in _python_groups(tree.body, lines, 1, len(lines), None):
        result.extend(emit(*group))
    return result



def _structured_entries(body: str, suffix: str) -> list[tuple[int, int, str]]:
    """Return source line ranges and retrieval-only descriptions for data files."""
    if suffix == ".csv":
        reader = csv.reader(io.StringIO(body, newline=""))
        try:
            headers = next(reader)
            result = []
            previous = reader.line_num
            for row in reader:
                start, end = previous + 1, reader.line_num
                previous = end
                values = " | ".join(f"{key} = {value}" for key, value in zip(headers, row))
                if values:
                    result.append((start, end, values))
            return result
        except csv.Error:
            return []
    try:
        import yaml
        root = yaml.compose(body, Loader=yaml.SafeLoader)
    except Exception:
        # Invalid data remains available through the normal literal chunks.
        return []
    result = []
    def walk(node, path):
        if isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                if isinstance(key, yaml.ScalarNode):
                    walk(value, path + [key.value])
        elif isinstance(node, yaml.SequenceNode):
            for i, value in enumerate(node.value):
                walk(value, path + [str(i)])
        elif isinstance(node, yaml.ScalarNode) and path:
            result.append((node.start_mark.line + 1, node.end_mark.line + 1,
                           f"{'.'.join(path)} = {node.value}"))
    if root is not None:
        walk(root, [])
    return result


def _linearize_tex(text: str) -> str:
    entries = []
    for match in re.finditer(r"\\begin\{tabular\}(?:\[[^]]*\])?\{[^}]*\}(.*?)\\end\{tabular\}", text, re.S):
        table = re.sub(r"(?m)%.*$", "", match.group(1))
        table = re.sub(r"\\(?:hline|toprule|midrule|bottomrule)\b", "", table)
        rows = [[_clean_tex(cell).strip() for cell in row.split("&")] for row in re.split(r"\\\\(?:\[[^]]*\])?", table)]
        rows = [row for row in rows if len(row) > 1 and any(row)]
        if len(rows) < 2:
            continue
        for row in rows[1:]:
            entries.append(row[0] + " | " + " | ".join(f"{h}: {v}" for h, v in zip(rows[0][1:], row[1:])))
    return "\n".join(entries)

# ---------------------------------------------------------------- dispatcher
def _strategy(doc: Document) -> str:
    suffix = PurePosixPath(doc.source_key).suffix.lower()
    if doc.source_type in (SourceType.ZOTERO, SourceType.PAPERS):
        return "paper"
    if suffix in {".md", ".markdown", ".ipynb"}:
        return "markdown"
    if doc.source_type == SourceType.NOTES:
        return "prose"
    if suffix == ".tex":
        return "latex"
    if suffix == ".py":
        return "python"
    return "lines"


def document_body(doc: Document) -> str:
    """Return the source body of a normalized document (without its header)."""
    return doc.content.partition("\n---\n\n")[2]


def chunk_document(doc: Document, *, include_references: bool = False) -> list[dict]:
    """Split one document into passages with structural metadata.

    Each chunk is a dict with ``reference``, ``title``, ``coverage``,
    ``word_offset`` (1-based word position of the chunk start, unique per
    reference), ``body`` (literal source text), ``text`` (body prefixed with
    the title and section path), ``section``, ``page``, ``line_start`` and
    ``line_end``.
    """
    body = document_body(doc)
    reference = f"{doc.source_type.value}:{doc.source_key}"
    coverage = doc.metadata.get("coverage")
    strategy = _strategy(doc)
    layout = _Layout(body, pages=strategy == "paper" and PAGE_BREAK in body)
    with_lines = doc.source_type == SourceType.CODE and not doc.source_key.lower().endswith(".ipynb")

    spans: list[tuple[str | None, int, int, bool]] = []
    if strategy == "python":
        code = _python_chunks(layout)
        if code is None:
            strategy = "lines"
        else:
            spans = [(label, start, end, False) for label, start, end in code]
    if strategy == "lines":
        lines = _lines(body)
        spans = [(None, start, end, False) for start, end in _line_windows(lines, 0, len(lines) - 1, layout)]
    elif strategy in {"markdown", "latex", "paper", "prose"}:
        finder = {
            "markdown": _markdown_sections, "latex": _latex_sections,
            "paper": _paper_sections, "prose": lambda text: [_Section(None, 0, len(text))],
        }[strategy]
        sections = finder(body)
        if strategy == "paper" and layout.page_breaks:
            split_sections = []
            for section in sections:
                cursor = section.start
                for boundary in layout.page_breaks:
                    if cursor <= boundary < section.end:
                        if cursor < boundary:
                            split_sections.append(_Section(section.path, cursor, boundary, section.excluded))
                        cursor = boundary + 1
                if cursor < section.end:
                    split_sections.append(_Section(section.path, cursor, section.end, section.excluded))
            sections = split_sections
        sections = _merge_tiny(layout, sections)
        spans = [(section.path, start, end, section.excluded)
                 for section, start, end in _prose_chunks(layout, sections)]

    chunks = []
    used_offsets: set[int] = set()
    for section, start, end, excluded in spans:
        if excluded and not include_references:
            continue
        start, end = _trim(body, start, end)
        if start >= end:
            continue
        offset = layout.word_offset(start)
        while offset in used_offsets:
            offset += 1
        used_offsets.add(offset)
        text = body[start:end].replace(PAGE_BREAK, "")
        heading = f"{doc.title} — {section}" if section else doc.title
        companion = _linearize_tex(text) if strategy == "latex" else ""
        chunks.append({
            "reference": reference, "title": doc.title, "coverage": coverage,
            "word_offset": offset, "body": text, "text": f"{heading}\n{text}".strip() + (INDEX_COMPANION_MARKER + companion if companion else ""),
            "section": section, "page": layout.page(start),
            "line_start": layout.line(start) if with_lines else None,
            "line_end": layout.line(end - 1) if with_lines else None,
            "excluded": excluded,
        })
    suffix = PurePosixPath(doc.source_key).suffix.lower()
    if doc.source_type == SourceType.CODE and suffix in {".json", ".yaml", ".yml", ".csv"}:
        lines = body.splitlines()
        for first, last, description in _structured_entries(body, suffix):
            start = sum(len(line) + 1 for line in lines[:first - 1])
            offset = layout.word_offset(start)
            while offset in used_offsets:
                offset += 1
            used_offsets.add(offset)
            literal = "\n".join(lines[first - 1:last])
            chunks.append({"reference": reference, "title": doc.title, "coverage": coverage,
                           "word_offset": offset, "body": literal,
                           "text": f"{doc.title}\n{literal}" + INDEX_COMPANION_MARKER + description, "section": None,
                           "page": None, "line_start": first, "line_end": last, "excluded": False})
    if not chunks:
        chunks.append({
            "reference": reference, "title": doc.title, "coverage": coverage,
            "word_offset": 0, "body": "", "text": doc.title, "section": None,
            "page": None, "line_start": None, "line_end": None, "excluded": False,
        })
    return chunks


def iter_chunks(documents: Iterable[Document], *, include_references: bool = False) -> Iterator[dict]:
    """Yield structural chunks for every document (see :func:`chunk_document`)."""
    for doc in documents:
        yield from chunk_document(doc, include_references=include_references)
