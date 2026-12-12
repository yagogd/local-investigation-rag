---
title: Plan TFM
tags: [planificacion, tfm]
actualizado: 2026-12-01
---

# Plan del TFM

Entrega del borrador completo a la tutora: **15 de enero de 2027**.
Defensa prevista: convocatoria de febrero.

## Hecho
- [x] Corpus FAQ-UNI: 1.480 fragmentos, 1.150 preguntas de entrenamiento y 312 de test.
- [x] Baseline BM25 (k1=0.9, b=0.4).
- [x] Fine-tuning del bi-encoder con 3 semillas.
- [x] Híbrido con RRF (k=60).
- [x] Borrador del capítulo de metodología (`tex/memoria.tex`).

## Pendiente
- [ ] Repetir el reranking por tokens con las semillas 13 y 2024.
- [ ] Medir latencia por consulta en el portátil del laboratorio (CPU, sin GPU).
- [ ] Probar el orden de los fragmentos en el prompt (ver [[Reading - Lost in the middle]]).
- [ ] Evaluar respuestas generadas: citas literales y abstención cuando no hay evidencia.
- [ ] Revisar con la tutora la sección de protección de datos ([[RGPD y datos del corpus]]).
- [ ] Escribir el estado del arte (capítulo 2).

## Riesgos
- Si el reranking no mejora con las 3 semillas, lo dejo como trabajo futuro.
- Los juicios de relevancia salen del top-20 de BM25: posible sesgo (ver [[Lectura - BEIR]]).
