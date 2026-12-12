"""Generación de pares positivos sin etiquetas para pre-entrenar el bi-encoder.

Lo uso para adaptar el modelo multilingüe al dominio de normativa académica
antes del fine-tuning supervisado con las 1.150 preguntas de entrenamiento.
"""

from __future__ import annotations

import random


def random_span(tokens: list[str], rng: random.Random, min_ratio: float, max_ratio: float) -> list[str]:
    """Devuelve una subsecuencia contigua cuya longitud es una fracción del texto."""
    n = len(tokens)
    length = max(1, int(n * rng.uniform(min_ratio, max_ratio)))
    start = rng.randint(0, max(0, n - length))
    return tokens[start:start + length]


def delete_tokens(tokens: list[str], rng: random.Random, prob: float) -> list[str]:
    kept = [tok for tok in tokens if rng.random() >= prob]
    return kept or tokens[:1]


def make_positive_pair(
    text: str,
    seed: int,
    min_ratio: float = 0.1,
    max_ratio: float = 0.5,
    deletion_prob: float = 0.1,
) -> tuple[str, str]:
    """Crea dos vistas del mismo documento como par positivo.

    Las dos vistas se muestrean de forma independiente como fragmentos
    contiguos del mismo texto (pueden solaparse) y después se borra cada token
    con probabilidad ``deletion_prob``. A diferencia del inverse Cloze task,
    consulta y documento siguen la misma distribución.
    """
    rng = random.Random(seed)
    tokens = text.split()
    view_a = delete_tokens(random_span(tokens, rng, min_ratio, max_ratio), rng, deletion_prob)
    view_b = delete_tokens(random_span(tokens, rng, min_ratio, max_ratio), rng, deletion_prob)
    return " ".join(view_a), " ".join(view_b)


def build_pretraining_pairs(chunks: list[str], seed: int = 13) -> list[tuple[str, str]]:
    """Un par por fragmento; la semilla depende del índice para ser reproducible."""
    return [make_positive_pair(chunk, seed * 100_003 + i) for i, chunk in enumerate(chunks)]
