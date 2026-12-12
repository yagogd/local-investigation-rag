"""Papers source: a folder of PDF files, read page by page.

Text is extracted with PyMuPDF when it is installed (``pip install
research-rag[pdf]``, better reading order) and with :mod:`pypdf` otherwise.
Pages are joined with a form feed (:data:`research_rag.chunking.PAGE_BREAK`)
so the chunker can attach a page number to every passage.
"""

from __future__ import annotations

import logging
import os
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from research_rag.chunking import PAGE_BREAK, _paper_label
from research_rag.models import Document, SourceType
from research_rag.normalize import build_document
from research_rag.util.fs import EXCLUDED_DIRS
from research_rag.util.gitignore import make_ignorer

logger = logging.getLogger(__name__)

PDF_EXTENSIONS = {".pdf"}
DEFAULT_MAX_PDF_SIZE = 200 * 1024 * 1024
_YEAR = re.compile(r"(19|20)\d{2}")
_BAD_TITLES = re.compile(
    r"^(?:untitled|microsoft word\b|document\d*$|title$|paper$|\S+\.(?:pdf|docx?|dvi|tex))",
    re.I,
)


class PdfError(Exception):
    """Raised when a PDF cannot be read."""


@dataclass
class PdfContent:
    pages: list[str]
    title: str | None = None
    authors: list[str] | None = None
    year: str | None = None
    doi: str | None = None
    arxiv: str | None = None

    @property
    def text(self) -> str:
        """Body text with pages separated by form feeds."""
        return f"\n{PAGE_BREAK}\n".join(page.strip("\n") for page in self.pages)

    @property
    def has_text(self) -> bool:
        return any(page.strip() for page in self.pages)


def _clean_title(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    title = re.sub(r"(?<=\w)-\s+\n?\s*(?=[A-Z]{2,}\b)", "", value)
    title = " ".join(title.split())
    title = re.sub(r"\s+([,.:;!?-])", r"\1", title)
    title = re.sub(r"(?<!\w)([A-Z])\s+([A-Z]{2,})\b", r"\1\2", title)
    # The heading repair also handles known split words; avoid its heading truncation.
    title = _paper_label(title)
    if title.isupper():
        acronyms = {"RAG", "BERT", "NLP", "AI", "LLM", "IR", "DPR"}
        title = re.sub(r"[A-Z]+", lambda m: m.group() if m.group() in acronyms else m.group().capitalize(), title)
    if (len(title) < 4 or len(title) > 300 or _BAD_TITLES.match(title)
            or re.match(r"^arxiv:\s*\d{4}\.\d{4,5}v\d+\s*\[", title, re.I)):
        return None
    return title


def _largest_line(fragments: list[tuple[float, str]]) -> str | None:
    """Pick the text set in the largest font near the top of the first page."""
    fragments = [(size, " ".join(text.split())) for size, text in fragments if text.strip()]
    if len(fragments) < 2:
        return None
    median = statistics.median(size for size, _ in fragments)
    largest = max(size for size, _ in fragments)
    if largest < 1.15 * median:
        return None
    line = " ".join(text for size, text in fragments if size >= largest * 0.95)
    return _clean_title(line) if len(line.split()) >= 2 else None


_ARXIV_ID = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5}(?:v\d+)?)(?!\d)", re.I)
_DOI_ID = re.compile(r"\b10\.\d{4,9}/[^\s\"<>]+", re.I)


def _layout_metadata(lines: list[tuple[float, float, str]], height: float) -> tuple[str | None, list[str]]:
    """Use positioned first-page lines, excluding the lower figure area."""
    lines = sorted((y, size, " ".join(text.split())) for y, size, text in lines
                   if text.strip() and 0 <= y < height * .48 and size > 0)
    candidates = [(y, size, text) for y, size, text in lines
                  if _clean_title(text) and len(text.split()) >= 2
                  and not re.search(r"(?:@|https?://|arxiv:|\babstract\b|\bresumen\b)", text, re.I)
                  and sum(c.isdigit() for c in text) < max(2, len(text) * .15)]
    if not candidates:
        return None, []
    largest = max(size for _, size, _ in candidates)
    selected = [(y, size, text) for y, size, text in candidates if size >= largest * .95]
    first = selected[0][0]
    title_lines = [item for item in selected if item[0] - first < largest * 4]
    title = _clean_title(" ".join(item[2] for item in title_lines))
    end = max(item[0] for item in title_lines)
    authors = []
    for y, size, text in lines:
        if y <= end + 1 or y > end + height * .20:
            continue
        if _ORG.search(text) or re.search(r"\b(abstract|resumen|copyright)\b|https?://", text, re.I):
            break
        if size < largest * .40:
            break
        text = re.sub(r"\S+@\S+", "", text)
        names = _authors(text)
        if names:
            authors.extend(names)
        elif authors:
            break
    return title, authors


def _identifiers(path: Path, first_page: str) -> tuple[str | None, str | None]:
    doi = _DOI_ID.search(first_page)
    arxiv = _ARXIV_ID.search(path.stem) or re.search(
        r"(?:arxiv\s*:\s*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5}(?:v\d+)?)", first_page, re.I)
    return (doi.group().rstrip(".,;:)]}\"'") if doi else None,
            arxiv.group(1) if arxiv else None)


def _metadata_value(metadata, *keys: str):
    for key in keys:
        try:
            value = metadata.get(key) if metadata else None
        except Exception:  # pragma: no cover - defensive against odd PDF metadata
            value = None
        if value:
            return value
    return None


_ORG = re.compile(r"\b(?:anonymous|research|lab|laboratory|university|universidad|institute|department|departamento|laboratorio|affiliation|inc|google|facebook|meta|microsoft|deepmind|ai2)\b|\([A-Z][A-Z0-9-]+\)", re.I)


def _authors(value: object) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    value = unicodedata.normalize("NFC", value)
    marks = {"\u02d8": "\u0306", "\u00b4": "\u0301", "`": "\u0300", "\u02c6": "\u0302", "\u02dc": "\u0303", "\u00a8": "\u0308"}
    value = re.sub(r"([A-Za-z])([\u02d8\u00b4`\u02c6\u02dc\u00a8])([A-Za-z])", lambda m: m[1] + m[3] + marks[m[2]], value)
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"\s+\.", ".", value)
    value = re.sub(r"[\d\u2070\u00b9\u00b2\u00b3\u2074-\u2079*\u2217\u2020\u2021\u2666\u2663\u2665\u2660\u25b3]+", "", value)
    parts = re.split(r"\s*(?:;|,|\band\b|\by\b)\s*", value, flags=re.I)
    return [part.strip() for part in parts if 2 <= len(part.split()) <= 5
            and not _ORG.search(part) and not re.search(r"[:@]", part)
            and all(any(c.isalpha() for c in word) for word in part.split())]


def normalize_pages(pages: list[str]) -> list[str]:
    """Normalize extracted text without losing page boundaries."""
    pages = [unicodedata.normalize("NFKC", p).replace("\u00ad", "") for p in pages]
    lines = [p.splitlines() for p in pages]
    counts = Counter()
    for page in lines:
        nonempty = [line.strip() for line in page if line.strip()]
        counts.update(set(nonempty[:2] + nonempty[-2:]))
    repeated = {line for line, count in counts.items() if count > len(pages) / 2 and len(pages) > 1}
    corpus = "\n".join(pages)
    result = []
    for page in lines:
        nonempty = [i for i, line in enumerate(page) if line.strip()]
        edges = set(nonempty[:2] + nonempty[-2:])
        kept = []
        for i, line in enumerate(page):
            value = line.strip()
            if i in edges and (value in repeated or re.fullmatch(r"(?:page\s+)?\d+", value, re.I)):
                continue
            if re.fullmatch(r"arxiv:\S+(?:\s+\[.*?\])?(?:\s+\d{1,2}\s+\w+\s+\d{4})?", value, re.I):
                continue
            kept.append(line)
        text = "\n".join(kept)
        def unhyphen(match):
            left, right = match.group(1), match.group(2)
            if not right[0].islower() or (len(left) > 1 and left.isupper()):
                return left + "-" + right
            joined, hyphenated = left + right, left + "-" + right
            if hyphenated in corpus and joined not in corpus:
                return left + "-" + right
            return joined
        text = re.sub(r"([^\W\d_]+)-[ \t]*\n[ \t]*([^\W\d_]+)", unhyphen, text)
        # Preserve headings and Markdown tables as individual lines.
        from research_rag.chunking import _paper_heading
        out = []
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                if out and out[-1] != "": out.append("")
            elif (not out or not out[-1] or line.startswith("|") or out[-1].startswith("|")
                  or _paper_heading(line) or _paper_heading(out[-1])):
                out.append(line)
            else:
                out[-1] += " " + line
        result.append("\n".join(out).strip())
    return result


def _order_blocks(blocks: list[tuple]) -> list[tuple]:
    """Order blocks by columns when a clear vertical gutter exists."""
    blocks = [b for b in blocks if len(b) >= 5 and str(b[4]).strip()]
    if len(blocks) < 4:
        return sorted(blocks, key=lambda b: (b[1], b[0]))
    centers = sorted((b[0] + b[2]) / 2 for b in blocks)
    gaps = [(centers[i+1] - centers[i], (centers[i+1] + centers[i]) / 2) for i in range(len(centers)-1)]
    gap, split = max(gaps)
    width = max(b[2] for b in blocks) - min(b[0] for b in blocks)
    left = [b for b in blocks if b[2] <= split]
    right = [b for b in blocks if b[0] >= split]
    spanning = [b for b in blocks if b not in left and b not in right]
    if gap < width * .15 or len(left) < 2 or len(right) < 2:
        return sorted(blocks, key=lambda b: (b[1], b[0]))
    # Full-width blocks divide the page into independent column regions.
    ordered = []
    remaining = left + right
    for block in sorted(spanning, key=lambda b: b[1]):
        before = [b for b in remaining if b[1] < block[1]]
        ordered.extend(sorted(before, key=lambda b: (b in right, b[1], b[0])))
        remaining = [b for b in remaining if b not in before]
        ordered.append(block)
    ordered.extend(sorted(remaining, key=lambda b: (b in right, b[1], b[0])))
    return ordered


def _page_text(page) -> str:
    blocks = list(page.get_text("blocks"))
    try:
        tables = page.find_tables().tables
        for table in tables:
            rows = table.extract()
            if not rows or not rows[0]:
                continue
            def row(values):
                return "| " + " | ".join(str(v or "").replace("\n", " ").replace("|", "\\|") for v in values) + " |"
            markdown = "\n".join([row(rows[0]), row(["---"] * len(rows[0])), *[row(r) for r in rows[1:]]])
            x0, y0, x1, y1 = table.bbox
            blocks = [b for b in blocks if not (x0 <= (b[0]+b[2])/2 <= x1 and y0 <= (b[1]+b[3])/2 <= y1)]
            blocks.append((x0, y0, x1, y1, markdown))
    except (AttributeError, ValueError, RuntimeError):
        pass
    return "\n\n".join(str(b[4]).strip() for b in _order_blocks(blocks))


def _read_with_pymupdf4llm(path: Path) -> PdfContent | None:
    try:
        import pymupdf4llm
    except ImportError:
        return None
    content = _read_with_pymupdf(path)
    if content is None:
        return None
    try:
        pages = pymupdf4llm.to_markdown(str(path), page_chunks=True)
        content.pages = [page.get("text", "") for page in pages]
    except Exception as exc:
        raise PdfError(f"Could not read {path.name}: {exc}") from exc
    return content


def _read_with_pymupdf(path: Path) -> PdfContent | None:
    try:
        import pymupdf  # type: ignore[import-not-found]
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore[import-not-found,no-redef]
        except ImportError:
            return None
    try:
        with pymupdf.open(path) as document:
            pages = [_page_text(page) for page in document]
            lines = []
            height = 0.0
            if len(document):
                height = float(document[0].rect.height)
                for block in document[0].get_text("dict").get("blocks", []):
                    for line in block.get("lines", []):
                        spans = line.get("spans", [])
                        if spans:
                            lines.append((float(line.get("bbox", block.get("bbox", (0, 0, 0, 0)))[1]),
                                          max(float(span.get("size", 0)) for span in spans),
                                          " ".join(span.get("text", "") for span in spans)))
            layout_title, layout_authors = _layout_metadata(lines, height)
            metadata = document.metadata or {}
    except Exception as exc:
        raise PdfError(f"Could not read {path.name}: {exc}") from exc
    return PdfContent(
        pages=pages,
        title=_clean_title(metadata.get("title")) or layout_title,
        authors=_authors(metadata.get("author")) or layout_authors,
        year=_year(metadata.get("creationDate")),
    )


def _read_with_pypdf(path: Path) -> PdfContent:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - pypdf is a declared dependency
        raise PdfError("pypdf is not installed.") from exc
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            reader.decrypt("")
        pages = [page.extract_text() or "" for page in reader.pages]
        metadata = reader.metadata
    except Exception as exc:
        raise PdfError(f"Could not read {path.name}: {exc}") from exc
    lines: list[tuple[float, float, str]] = []
    if reader.pages:
        height = float(reader.pages[0].mediabox.height)
        def visit(text, cm, tm, _font, font_size):
            if text.strip():
                y = height - (tm[5] * cm[3] + cm[5])
                lines.append((y, float(font_size or 0) * abs(cm[3] or 1), text))
        try:
            reader.pages[0].extract_text(visitor_text=visit)
        except Exception:
            lines = []
        # PDF text visitors often emit a separate fragment for each font change
        # (including small capitals and superscript affiliation marks).
        grouped = []
        for y, size, text in lines:
            if grouped and abs(grouped[-1][0] - y) <= 5:
                grouped[-1][1].append((size, text))
            else:
                grouped.append((y, [(size, text)]))
        merged = []
        for y, fragments in grouped:
            size = max(part[0] for part in fragments)
            chunks = []
            for font_size, part in fragments:
                if font_size >= size * .85 or (font_size >= size * .72 and len(part.strip()) > 1):
                    chunks.append(part)
                elif chunks and not chunks[-1].endswith(";"):
                    chunks.append(";")
            text = "".join(chunks)
            merged.append((y, size, text))
        layout_title, layout_authors = _layout_metadata(merged, height)
    else:
        layout_title, layout_authors = None, []
    return PdfContent(
        pages=pages,
        title=_clean_title(_metadata_value(metadata, "/Title")) or layout_title,
        authors=_authors(_metadata_value(metadata, "/Author")) or layout_authors,
        year=_year(_metadata_value(metadata, "/CreationDate")),
    )


def _year(value: object) -> str | None:
    match = _YEAR.search(str(value)) if value else None
    return match.group() if match else None


def read_pdf(path: Path, *, parser: str = "auto") -> PdfContent:
    """Extract per-page text, title and basic metadata from one PDF."""
    if parser not in {"auto", "pypdf", "pymupdf", "pymupdf4llm"}:
        raise ValueError(f"Unknown PDF parser: {parser}")
    if parser == "pypdf":
        content = _read_with_pypdf(path)
    elif parser == "pymupdf4llm":
        content = _read_with_pymupdf4llm(path)
    else:
        content = _read_with_pymupdf(path)
    if content is None:
        if parser != "auto":
            raise PdfError(f"PDF parser {parser} is not installed")
        content = _read_with_pypdf(path)
    elif parser == "auto" and not content.has_text:
        content = _read_with_pypdf(path)
    content.doi, content.arxiv = _identifiers(path, content.pages[0] if content.pages else "")
    if content.arxiv:
        content.year = str(2000 + int(content.arxiv[:2]))
    content.pages = normalize_pages(content.pages)
    content.title = _clean_title(content.title) or _first_line_title(content.pages)
    return content


def _first_line_title(pages: list[str]) -> str | None:
    for line in (pages[0] if pages else "").splitlines()[:5]:
        title = _clean_title(line)
        if title and len(title.split()) >= 3 and not title.endswith("."):
            return title
    return None


def _iter_pdfs(root: Path, max_size: int) -> list[Path]:
    ignore = make_ignorer(root)

    def raise_walk_error(error: OSError) -> None:
        raise error

    results = []
    for folder, directories, filenames in os.walk(root, onerror=raise_walk_error):
        directories[:] = [name for name in directories if name not in EXCLUDED_DIRS]
        for name in filenames:
            path = Path(folder) / name
            if path.suffix.lower() not in PDF_EXTENSIONS:
                continue
            if ignore(path.relative_to(root).as_posix()) or path.stat().st_size > max_size:
                continue
            results.append(path)
    return sorted(results)


def scan_papers(root: Path, *, project: str, max_size: int = DEFAULT_MAX_PDF_SIZE, parser: str = "auto") -> list[Document]:
    """Scan ``root`` and return one Document per readable PDF.

    Unreadable PDFs are skipped with a warning so one broken file never blocks
    a sync. Reference format: ``papers:<relative path>``.
    """
    docs: list[Document] = []
    for path in _iter_pdfs(root, max_size):
        try:
            content = read_pdf(path, parser=parser)
        except PdfError as exc:
            logger.warning("Skipping PDF: %s", exc)
            continue
        rel = path.relative_to(root).as_posix()
        title = content.title or path.stem
        metadata = {
            "coverage": "full_text" if content.has_text else "metadata_only",
            "item_type": "pdf",
            "pages": len(content.pages),
            "authors": content.authors or [],
            "year": content.year,
            "doi": content.doi,
            "arxiv": content.arxiv,
            "extension": ".pdf",
        }
        docs.append(build_document(
            source_type=SourceType.PAPERS, source_key=rel, title=title,
            body=content.text if content.has_text else "", metadata=metadata, project=project,
        ))
    return docs
