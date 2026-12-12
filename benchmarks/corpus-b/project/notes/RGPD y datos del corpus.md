---
title: RGPD y datos del corpus
tags: [legal, datos, tfm]
fecha: 2026-11-12
---

# Protección de datos del corpus FAQ-UNI

Nada de esto sale en los papers que estoy leyendo; lo apunto tras hablar con
la oficina de protección de datos de la universidad.

- El reglamento académico es público, sin problema.
- Las **preguntas de entrenamiento** salen de correos reales de estudiantes a
  secretaría. Antes de indexarlas hay que **seudonimizar**: quitar nombres, DNI,
  correos y números de expediente. Decisión: script de expresiones regulares +
  revisión manual de una muestra de 100 preguntas.
- Base legal: interés público en la mejora del servicio, con informe favorable
  del delegado de protección de datos (pendiente de firma).
- Conservación: los correos originales se borran al terminar el TFM; solo se
  publica el conjunto seudonimizado.
- No subir nada a APIs externas: todo en local con Ollama.

Pendiente de revisar con la tutora → [[Plan TFM]]
