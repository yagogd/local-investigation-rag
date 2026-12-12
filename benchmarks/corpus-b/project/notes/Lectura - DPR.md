---
title: Lectura - Dense Passage Retrieval
tags: [lectura, recuperacion-densa, tfm]
paper: karpukhin2020dpr
fecha: 2026-10-07
---

# Lectura: DPR (Karpukhin et al., 2020)

Idea central: con **dos codificadores BERT** separados (uno para preguntas, otro
para pasajes) y producto escalar como similitud basta para ganar a BM25 en QA de
dominio abierto. No hace falta pre-entrenamiento extra tipo ICT, solo pares
pregunta-pasaje.

## Lo que me llevo para el TFM
- El truco de los **negativos in-batch**: en un batch de tamaño B, cada pregunta
  usa los positivos de las demás como negativos. Sale casi gratis.
- Añadir un negativo "difícil" sacado de BM25 ayuda bastante. En mi
  implementación pongo `hard_negatives_per_query: 1` (ver [[Resultados experimentos]]).
- Trocean Wikipedia en bloques de 100 palabras. Yo uso 200 con solapamiento de 40
  porque los artículos del reglamento son largos.
- Indexan con FAISS. Para mis 1.480 fragmentos me sobra la búsqueda exacta.

## Dudas
- ¿Merece la pena un segundo negativo de BM25? Ellos prueban 1 y 2.
- El índice denso tarda mucho más en construirse que el invertido de Lucene;
  en mi caso no es problema por el tamaño.

Relacionado: [[Lectura - BEIR]], [[Plan TFM]]
