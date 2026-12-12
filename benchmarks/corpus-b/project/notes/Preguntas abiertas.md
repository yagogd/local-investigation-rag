---
title: Preguntas abiertas
tags: [dudas, tfm]
actualizado: 2026-12-03
---

# Preguntas abiertas

1. ¿El efecto de "perderse en el medio" aparece también con qwen2.5:7b y
   prompts en español? Plan: experimento con el fragmento correcto en las
   posiciones 1, 5 y 10 de 10. Ver [[Reading - Lost in the middle]].
2. ¿Compensa pre-entrenar con pares sin etiquetas (`augment.py`) si ya tengo
   1.150 preguntas anotadas? Hasta ahora no lo he aislado en una ablación.
3. ¿Más pasajes en el contexto ayudan o estorban? Un paper dice que el lector
   mejora al añadir pasajes y otro que se satura pronto. Tengo que mirar si
   comparan lo mismo (encoder-decoder vs decoder-only).
4. ¿Debería el generador poder decir "no lo sé"? Me interesa la idea de decidir
   cuándo recuperar en lugar de recuperar siempre.
5. Which RAG paper actually freezes what? Revisar [[Lectura - RAG Lewis 2020]].
6. ¿Cómo justifico k=60 en RRF? Es el valor por defecto, no lo he ajustado.
