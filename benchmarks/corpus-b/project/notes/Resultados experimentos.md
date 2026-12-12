---
title: Resultados experimentos
tags: [resultados, experimentos, tfm]
fecha: 2026-11-28
---

# Resultados en FAQ-UNI (test, 312 preguntas)

Fichero bruto: `results/run_2026-11-28.json`. Config en `config.yaml`.

| Sistema | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| BM25 | 0.712 | 0.534 | 0.571 |
| Denso zero-shot | 0.648 | 0.471 | 0.509 |
| Denso ajustado (media 3 semillas) | 0.783 | 0.601 | 0.633 |
| Híbrido RRF (media 3 semillas) | 0.825 | 0.648 | 0.679 |

## Por semilla (híbrido RRF)
- semilla 13: MRR@10 0.648
- semilla 42: MRR@10 0.641 (la peor)
- semilla 2024: MRR@10 0.655 (la mejor)

## Observaciones
- El denso sin ajustar pierde contra BM25: cuadra con [[Lectura - BEIR]].
- La fusión lineal de puntuaciones (alpha=0.5) quedó 0.021 de MRR@10 por debajo
  de RRF con la semilla 42, así que me quedo con RRF.
- Reranking por tokens (solo semilla 42): MRR@10 0.662, pero 4.1x más lento.
  Ver [[Reading - ColBERT]].
- Entrenamiento: batch 32, lr 2e-5, 3 épocas, temperatura 0.05, un negativo de BM25.
