---
title: Lectura - BEIR
tags: [lectura, evaluacion, zero-shot]
paper: thakur2021beir
fecha: 2026-10-28
---

# Lectura: BEIR (Thakur et al., 2021)

Benchmark para medir **generalización fuera de dominio** de recuperadores.
Varios dominios y tareas (QA, fact checking, biomédico, argumentos...). Métrica
principal: nDCG@10, que es la que he adoptado también en `evaluate.py`.

Conclusiones que me sirven:
1. BM25 aguanta muy bien en zero-shot. Por eso lo mantengo como baseline y
   dentro del híbrido.
2. Los modelos densos entrenados en MS MARCO caen en dominios con mucho cambio
   respecto al entrenamiento.
3. Rerankers con atención cruzada son los mejores pero caros.

Esto encaja con mi resultado: el denso **sin ajustar** (0.471 de MRR@10) queda
por debajo de BM25 (0.534) en FAQ-UNI. Ver [[Resultados experimentos]].

Pendiente: mirar el sesgo léxico de las anotaciones; mis juicios de relevancia
los hice partiendo del top-20 de BM25, así que puede que favorezcan a BM25.
#pendiente #sesgo
