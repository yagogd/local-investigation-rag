"""Ranking léxico BM25 para el corpus FAQ-UNI.

Implementación mínima de Okapi BM25 (Robertson & Zaragoza, 2009). La uso como
línea base porque el benchmark BEIR (Thakur et al., 2021) muestra que BM25
es una línea base muy robusta en evaluación zero-shot, y como generador de
negativos difíciles para el entrenamiento del bi-encoder (ver ``dense.py``).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

_TOKEN = re.compile(r"[a-z0-9áéíóúüñ]+")
STOPWORDS_ES = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por",
    "un", "para", "con", "no", "una", "su", "al", "lo", "como", "más", "o",
}


def tokenize(text: str) -> list[str]:
    """Pasa a minúsculas, normaliza Unicode y elimina stopwords en español."""
    text = unicodedata.normalize("NFC", text.lower())
    return [tok for tok in _TOKEN.findall(text) if tok not in STOPWORDS_ES]


@dataclass
class BM25Index:
    """Índice invertido en memoria con los parámetros k1 y b de ``config.yaml``."""

    k1: float = 0.9
    b: float = 0.4
    doc_ids: list[str] = field(default_factory=list)
    doc_len: list[int] = field(default_factory=list)
    postings: dict[str, dict[int, int]] = field(default_factory=dict)

    def add(self, doc_id: str, text: str) -> None:
        tokens = tokenize(text)
        index = len(self.doc_ids)
        self.doc_ids.append(doc_id)
        self.doc_len.append(len(tokens))
        for term, freq in Counter(tokens).items():
            self.postings.setdefault(term, {})[index] = freq

    @property
    def avgdl(self) -> float:
        return sum(self.doc_len) / len(self.doc_len) if self.doc_len else 0.0

    def idf(self, term: str) -> float:
        """IDF con suavizado +1 para que nunca sea negativo (variante Lucene)."""
        n = len(self.doc_ids)
        df = len(self.postings.get(term, {}))
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        scores: dict[int, float] = {}
        avgdl = self.avgdl
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for doc, freq in self.postings.get(term, {}).items():
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc] / avgdl)
                scores[doc] = scores.get(doc, 0.0) + idf * freq * (self.k1 + 1) / (freq + norm)
        ranked = sorted(scores.items(), key=lambda item: -item[1])[:k]
        return [(self.doc_ids[doc], score) for doc, score in ranked]

    def hard_negative(self, query: str, positive_id: str) -> str | None:
        """Primer documento de BM25 que no es el positivo: negativo difícil."""
        for doc_id, _ in self.search(query, k=20):
            if doc_id != positive_id:
                return doc_id
        return None
