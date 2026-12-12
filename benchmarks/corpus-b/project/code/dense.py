"""Recuperación densa con un bi-encoder y reranking token a token.

El entrenamiento sigue el esquema de Dense Passage Retrieval (Karpukhin et al.,
2020): dos codificadores independientes, similitud por producto escalar y
pérdida contrastiva con negativos in-batch más un negativo difícil de BM25.
Las funciones trabajan sobre matrices numpy ya calculadas por el modelo de
sentence-transformers para no depender de la GPU en los tests.
"""

from __future__ import annotations

import numpy as np


def l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, eps)


def in_batch_loss(
    query_emb: np.ndarray, passage_emb: np.ndarray, temperature: float = 0.05,
) -> float:
    """Pérdida softmax con negativos in-batch (DPR, sección 3.2).

    ``query_emb`` y ``passage_emb`` tienen forma (B, d) y la fila i de pasajes
    es el positivo de la pregunta i. Con ``S = Q P^T`` cada pregunta ve B-1
    negativos gratis, reutilizando el cómputo del batch. Si ``passage_emb``
    trae 2B filas, las B últimas son los negativos difíciles de BM25.
    """
    scores = query_emb @ passage_emb.T / temperature
    scores = scores - scores.max(axis=1, keepdims=True)
    log_probs = scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))
    batch = query_emb.shape[0]
    return float(-log_probs[np.arange(batch), np.arange(batch)].mean())


def dense_search(
    query_vec: np.ndarray, passage_matrix: np.ndarray, ids: list[str], k: int = 100,
) -> list[tuple[str, float]]:
    """Búsqueda exacta por producto interno (MIPS) sobre todos los fragmentos.

    Con 1.480 fragmentos no compensa un índice aproximado tipo HNSW.
    """
    scores = passage_matrix @ query_vec
    top = np.argsort(-scores)[:k]
    return [(ids[i], float(scores[i])) for i in top]


def maxsim_score(query_tokens: np.ndarray, doc_tokens: np.ndarray) -> float:
    """Puntuación de relevancia a nivel de token.

    Cada embedding de token de la consulta (Nq, d) se compara con todos los
    embeddings de token del documento (Nd, d); nos quedamos con la similitud
    máxima de cada token de la consulta y sumamos. Los documentos se pueden
    codificar offline porque consulta y documento no se mezclan hasta este
    paso. Ambos lados deben venir normalizados en L2 (similitud coseno).
    """
    sim = query_tokens @ doc_tokens.T
    return float(sim.max(axis=1).sum())


def rerank_tokens(
    query_tokens: np.ndarray,
    candidates: list[tuple[str, np.ndarray]],
) -> list[tuple[str, float]]:
    """Reordena los candidatos de la primera fase con ``maxsim_score``."""
    scored = [(doc_id, maxsim_score(query_tokens, toks)) for doc_id, toks in candidates]
    return sorted(scored, key=lambda item: -item[1])
