"""Evaluación de los sistemas de recuperación sobre FAQ-UNI.

Métricas: Recall@k, MRR@10 y nDCG@10 (la métrica que usa BEIR, Thakur et al.,
2021). Ejecutar con:

    python evaluate.py --config config.yaml --system hybrid --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import date
from pathlib import Path


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_10(ranked: list[str], relevant: set[str]) -> float:
    """nDCG@10 con relevancia binaria."""
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked[:10], start=1) if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), 10) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_run(run: dict[str, list[str]], qrels: dict[str, set[str]], cutoffs=(1, 5, 10)) -> dict:
    """Promedia las métricas sobre todas las preguntas con juicios."""
    rows = []
    for qid, relevant in qrels.items():
        ranked = run.get(qid, [])
        row = {f"recall@{k}": recall_at_k(ranked, relevant, k) for k in cutoffs}
        row["mrr@10"] = mrr_at_k(ranked, relevant)
        row["ndcg@10"] = ndcg_at_10(ranked, relevant)
        rows.append(row)
    return {metric: round(statistics.mean(r[metric] for r in rows), 3) for metric in rows[0]}


def aggregate_seeds(per_seed: dict[int, dict]) -> dict:
    """Media y desviación típica entre semillas (13, 42, 2024)."""
    metrics = next(iter(per_seed.values())).keys()
    out = {}
    for metric in metrics:
        values = [result[metric] for result in per_seed.values()]
        out[metric] = {
            "mean": round(statistics.mean(values), 3),
            "std": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
        }
    return out


def save_results(results: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"run_{date.today().isoformat()}.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="JSON {qid: [doc ids]}")
    parser.add_argument("--qrels", type=Path, required=True, help="JSON {qid: [doc ids]}")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run = json.loads(args.run.read_text(encoding="utf-8"))
    qrels = {q: set(docs) for q, docs in json.loads(args.qrels.read_text(encoding="utf-8")).items()}
    print(save_results(evaluate_run(run, qrels), args.output_dir))


if __name__ == "__main__":
    main()
