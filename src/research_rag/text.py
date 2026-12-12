"""Text comparison helpers for evaluation and corpus validation."""

import re
import unicodedata


def normalize_quote(text: str) -> str:
    """Normalize common extraction differences without changing the source text."""
    text = unicodedata.normalize("NFKC", text).casefold().replace(r"\%", "%")
    text = text.translate(str.maketrans({"\u2013": "-", "\u2014": "-", "\u2010": "-", "\u2011": "-",
                                       "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}))
    text = text.replace("−", "-")
    text = re.sub(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)", "", text)
    # Quotes copied from a PDF viewer keep line-break hyphens as "pas- sages";
    # the parser joins them, so join a hyphen followed by space inside lowercase words too.
    text = re.sub(r"(?<=[^\W\d_])-\s+(?=[^\W\d_])", "", text)
    text = " ".join(text.split())
    return re.sub(r"\s*-\s*(?=\d)", "-", text)


def _matching_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace(r"\%", "%")
    text = text.translate(str.maketrans({"\u2212": "-", "\u2013": "-", "\u2014": "-", "\u2010": "-", "\u2011": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}))
    return re.sub(r"(?<=\w)-\s*(?=\w)", "", text)


def _glue_character(text: str, index: int) -> bool:
    char = text[index]
    if char.isdigit() or (not char.isalnum() and not char.isspace()):
        return True
    if not char.isupper():
        return False
    before = index == 0 or not text[index - 1].isalpha()
    after = index + 1 == len(text) or not text[index + 1].isalpha()
    return after and (before or text[index - 1].islower())


def quote_in(quote: str, text: str) -> bool:
    """Match literal text allowing common PDF hyphenation and spacing artifacts."""
    needle = _matching_text(quote).strip()
    if not needle:
        return False
    source = _matching_text(text)
    pattern = []
    for i, char in enumerate(needle):
        if char.isspace():
            if i and needle[i - 1].isspace():
                continue
            j = i + 1
            while j < len(needle) and needle[j].isspace():
                j += 1
            flexible = ((i > 0 and _glue_character(needle, i - 1)) or
                        (j < len(needle) and _glue_character(needle, j)))
            pattern.append(r"\s*" if flexible else r"\s+")
        else:
            if i and not needle[i - 1].isspace() and (_glue_character(needle, i) or _glue_character(needle, i - 1)):
                pattern.append(r"\s*")
            pattern.append(re.escape(char))
    return re.search("".join(pattern), source, re.IGNORECASE) is not None
