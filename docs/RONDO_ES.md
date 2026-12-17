# Datos para Rondo en español

**Selección del 14 de diciembre de 2026.** Se verificaron muestras locales. La mezcla propuesta para una nueva corrida es 80 % web y 20 % enciclopedia por tokens válidos, con ajuste supervisado posterior. Reservaría la optimización de preferencias para después de evaluar el modelo supervisado. Estas proporciones son un punto de partida.

| Etapa | Fuente elegida | Uso y límites |
|---|---|---|
| Preentrenamiento | [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) · `spa_Latn` | Texto web de distintos dominios. Se exige idioma español con puntuación mínima de 0,8. La calidad de un texto concreto requiere revisión. La ficha declara ODC-By y aplican también las condiciones de Common Crawl. |
| Preentrenamiento | [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) · `20231101.es` | Prosa explicativa y vocabulario técnico. La edición es de 2023 y no cubre hechos recientes. Conservar atribuciones y revisar CC BY-SA 3.0 y GFDL. |
| Ajuste supervisado | [ALIA-2606-SFT](https://huggingface.co/datasets/BSC-LT/ALIA-2606-SFT) · `lang=es` | Instrucciones humanas y sintéticas. Se excluyen tareas de identidad, traducción y otras incompatibles con el piloto. La ficha declara CC BY 4.0 y detalla fuentes subyacentes. |
| Preferencias | [ALIA-2606-DPO-helpfulness](https://huggingface.co/datasets/BSC-LT/ALIA-2606-DPO-helpfulness) · `lang=es` | Pares sintéticos de utilidad con la misma pregunta. Se conservan ambas respuestas completas y distintas. La preferencia no certifica exactitud factual. La ficha declara CC BY 4.0. |

**Candidato regional.** [LatamGPT-Corpus-1.0](https://huggingface.co/datasets/latam-gpt/LatamGPT-Corpus-1.0) permitiría estudiar el español de América Latina. Queda fuera de la mezcla actual. Requiere acceso y revisión de las condiciones por documento. No se descargó.

## Muestras verificadas

- La [auditoría inicial](results/audit-pilot.json) registra 959 documentos web y 324 artículos de entrenamiento. Validación reúne 24 y 5, respectivamente. El primer piloto solo llegó a leer tres artículos largos.
- Para una comparación posterior se excluyeron los documentos ya leídos y se tomó como máximo una ventana por documento. Se retiraron 22 textos web y 27 artículos con coincidencias de 13 palabras consecutivas con validación. La [auditoría de la nueva muestra](results/audit-filtered.json) registra 680 y 244 fragmentos de entrenamiento, con 155 y 50 en validación. La carpeta local es `data/rondo-es-clean`. Esta segunda muestra no se entrenó.
- La muestra de chat verificada es `data/rondo-es-chat`. Contiene 460 conversaciones de entrenamiento y 52 de validación para SFT, más 230 pares de entrenamiento y 26 de validación para DPO. Se agrupó por primera pregunta y no se detectó cruce de preguntas normalizadas entre particiones. El máximo observado es de 511 tokens. Se conservó el tokenizador SmolLM de 49.152 IDs, con Transformers 5.24.0 y Tokenizers 0.23.3 en Linux. La copia preliminar de chat en `data/rondo-es-pilot` se descartó para este fin por diferencias de segmentación.
- Se reservan [PUD español](https://universaldependencies.org/treebanks/es_pud/index.html), [PUD inglés](https://universaldependencies.org/treebanks/en_pud/index.html) y [Belebele](https://huggingface.co/datasets/facebook/belebele) para evaluación. No se detectaron coincidencias de 13 palabras con esas pruebas en las muestras nuevas. El filtro no detecta todas las paráfrasis ni garantiza ausencia de contaminación.

Las revisiones exactas se fijan en [la adquisición](../scripts/acquire_spanish.py). [El auditor](../scripts/audit_spanish.py) conserva recuentos y huellas sin publicar textos. Los archivos locales de datos y pesos se mantienen fuera de Git. No se ha demostrado aún que estas fuentes mejoren el modelo frente al corpus original.
