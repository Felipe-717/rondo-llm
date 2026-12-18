# Datos para Rondo en español

**Mezcla adoptada el 17 de diciembre de 2026.** Proyecto personal: las licencias se registran pero no filtran fuentes. El preentrenamiento mezcla cinco fuentes por tokens objetivo (`--mix web=45 edu=20 wiki=15 books=10 en=10`, valor por defecto de `train_spanish.py` y `rondo_es.sh`). La primera es la principal. Para 400 M de tokens: web 180 M, edu 80 M, wiki 60 M, libros 40 M e inglés 40 M. Los pilotos anteriores de dos fuentes usan `MIX="web=80 wiki=20"`, que reproduce exactamente el plan y los checkpoints previos. Ninguna mezcla ha demostrado aún mejorar el modelo.

**Selección del 14 de diciembre de 2026.** Se verificaron muestras locales. La mezcla propuesta entonces era 80 % web y 20 % enciclopedia por tokens válidos, con ajuste supervisado posterior. Reservaría la optimización de preferencias para después de evaluar el modelo supervisado.

| Etapa | Fuente elegida | Uso y límites |
|---|---|---|
| Preentrenamiento | [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) · `spa_Latn` | Texto web de distintos dominios. Se exige idioma español con puntuación mínima de 0,8. La calidad de un texto concreto requiere revisión. La ficha declara ODC-By y aplican también las condiciones de Common Crawl. |
| Preentrenamiento | [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) · `20231101.es` | Prosa explicativa y vocabulario técnico. La edición es de 2023 y no cubre hechos recientes. Conservar atribuciones y revisar CC BY-SA 3.0 y GFDL. |
| Preentrenamiento (`edu`) | [Latam-GPT FineWeb2 español Edu](https://huggingface.co/datasets/latam-gpt/fineweb2-spa_Latn-edu) | FineWeb2 español con puntuación educativa. Solo `int_score >= 3` (de 0 a 5). Los textos ya adquiridos en `web` se omiten, porque ambos derivan de FineWeb2. Licencia no declarada en la ficha. |
| Preentrenamiento (`books`) | [BDH-Books](https://huggingface.co/datasets/PleIAs/BDH-Books) | Obras de la Biblioteca Digital Hispánica. Solo `Lengua de publicación = spa`, sin música, mapas, grabaciones ni imágenes, y descartando OCR dañado (menos de 70 % de letras y espacios, o más de 30 % de letras sueltas). Dominio público según el editor. |
| Preentrenamiento (`en`) | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) · `sample/10BT` | Texto educativo en inglés, ya filtrado por calidad. ODC-By. |
| Ajuste supervisado | [ALIA-2606-SFT](https://huggingface.co/datasets/BSC-LT/ALIA-2606-SFT) · `lang=es` | Instrucciones humanas y sintéticas. Se excluyen tareas de identidad, traducción y otras incompatibles con el piloto. La ficha declara CC BY 4.0 y detalla fuentes subyacentes. |
| Preferencias | [ALIA-2606-DPO-helpfulness](https://huggingface.co/datasets/BSC-LT/ALIA-2606-DPO-helpfulness) · `lang=es` | Pares sintéticos de utilidad con la misma pregunta. Se conservan ambas respuestas completas y distintas. La preferencia no certifica exactitud factual. La ficha declara CC BY 4.0. |

**Candidato regional.** [LatamGPT-Corpus-1.0](https://huggingface.co/datasets/latam-gpt/LatamGPT-Corpus-1.0) permitiría estudiar el español de América Latina. Queda fuera de la mezcla actual. Requiere acceso y revisión de las condiciones por documento. No se descargó.

## Muestras verificadas

- La [auditoría inicial](results/audit-pilot.json) registra 959 documentos web y 324 artículos de entrenamiento. Validación reúne 24 y 5, respectivamente. El primer piloto solo llegó a leer tres artículos largos.
- Para una comparación posterior se excluyeron los documentos ya leídos y se tomó como máximo una ventana por documento. Se retiraron 22 textos web y 27 artículos con coincidencias de 13 palabras consecutivas con validación. La [auditoría de la nueva muestra](results/audit-filtered.json) registra 680 y 244 fragmentos de entrenamiento, con 155 y 50 en validación. La carpeta local es `data/rondo-es-clean`. Esta segunda muestra no se entrenó.
- La muestra de chat verificada es `data/rondo-es-chat`. Contiene 460 conversaciones de entrenamiento y 52 de validación para SFT, más 230 pares de entrenamiento y 26 de validación para DPO. Se agrupó por primera pregunta y no se detectó cruce de preguntas normalizadas entre particiones. El máximo observado es de 511 tokens. Se conservó el tokenizador SmolLM de 49.152 IDs, con Transformers 5.24.0 y Tokenizers 0.23.3 en Linux. La copia preliminar de chat en `data/rondo-es-pilot` se descartó para este fin por diferencias de segmentación.
- Se reservan [PUD español](https://universaldependencies.org/treebanks/es_pud/index.html), [PUD inglés](https://universaldependencies.org/treebanks/en_pud/index.html) y [Belebele](https://huggingface.co/datasets/facebook/belebele) para evaluación. No se detectaron coincidencias de 13 palabras con esas pruebas en las muestras nuevas. El filtro no detecta todas las paráfrasis ni garantiza ausencia de contaminación.

## Comandos

Las descargas se hacen en el pod, no en la PC local. En orden, para que cada fuente omita textos de las anteriores:

```bash
export DATA=data/rondo-es CONFIG=configs/rondo-es-196m.json
for stage in web wiki edu books en; do bash scripts/rondo_es.sh $stage --download; done  # topes: WEB_ROWS/WEB_BYTES, EDU_ROWS/EDU_BYTES, ...
bash scripts/rondo_es.sh prepare
TARGET=400000000 bash scripts/rondo_es.sh plan   # revisar target_met y by_source antes de train
```

Las revisiones exactas se fijan en [la adquisición](../scripts/acquire_spanish.py). [El auditor](../scripts/audit_spanish.py) conserva recuentos y huellas sin publicar textos. Los archivos locales de datos y pesos se mantienen fuera de Git. No se ha demostrado aún que estas fuentes mejoren el modelo frente al corpus original.
