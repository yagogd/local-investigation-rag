---
title: Lectura - RAG (Lewis et al. 2020)
tags: [lectura, rag, generacion]
paper: lewis2020rag
fecha: 2026-10-14
---

# Lectura: Retrieval-Augmented Generation

Combinan **memoria paramétrica** (un seq2seq preentrenado) con **memoria no
paramétrica** (un índice denso de Wikipedia). El recuperador se inicializa con
[[Lectura - DPR|DPR]].

Dos variantes:
- **RAG-Sequence**: el mismo pasaje para toda la respuesta.
- **RAG-Token**: puede cambiar de pasaje en cada token.

Lo del *hot-swapping* del índice me parece clave para mi caso: si cambia el
reglamento, basta con reindexar sin reentrenar nada. Hay que contarlo en la
memoria como motivación.

> TODO: comprobar en el paper qué partes se ajustan exactamente durante el
> fine-tuning. Creo recordar que lo reentrenaban todo, incluido el índice, pero no
> estoy segura. #pendiente

Ver también: [[Preguntas abiertas]]
