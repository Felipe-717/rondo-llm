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

## Postentrenamiento y comparación por etapa

Recomiendo preentrenamiento, SFT general, SFT con trazas y GRPO. Mantendría DPO como rama opcional desde las trazas porque ALIA premia utilidad y podría alterar la línea final verificable. Compararía esa rama antes de usarla para inicializar GRPO. [DeepSeekMath, sección 4](https://arxiv.org/html/2402.03300) motiva partir de un modelo instruido para GRPO. La secuencia y los hiperparámetros de Rondo son propuestas experimentales.

Con el preentrenamiento terminado, el tokenizador local y los archivos de chat verificados, conserva el mismo `RUN` de la corrida. Las etapas rechazan salidas existentes. En una corrida que ya tiene SFT, empieza en `reasoning-data`.

```bash
export RUN=runs/rondo-es-196m/x3-s0 CHAT_DATA=data/rondo-es-chat SEED=0
bash scripts/rondo_es.sh sft
REASONING_EXAMPLES=3000 REASONING_HOLDOUT=64 bash scripts/rondo_es.sh reasoning-data
TRACE_STEPS=500 POST_BATCH=1 POST_ACCUM=3 bash scripts/rondo_es.sh sft-reasoning
# Opcional, con suficientes pares o más épocas para alcanzar el tope
DPO_SFT="$RUN/sft-reasoning.pt" bash scripts/rondo_es.sh dpo --steps 250
GRPO_STEPS=100 GRPO_GROUP=8 GRPO_TOKENS=128 bash scripts/rondo_es.sh grpo
EVAL_TOKENS=128 bash scripts/rondo_es.sh eval-stages
```

- **DPO.** AdamW usa `--lr-adamw 5e-6` y `--warmup-steps 10` (variables `DPO_LR` y `DPO_WARMUP`). La tasa sube linealmente y después permanece fija. Es una hipótesis de ajuste a partir de la corrida previa de 250 pasos en la 4090, registrada en `runs/pod-results/export/dpo-log.jsonl`. Con 5e-7 el margen llegó a 0,05 y la precisión a 0,61. Probar diez veces esa tasa aún deja un factor 20 respecto al AdamW de SFT. Comparar `reward_margin` y `reward_accuracy` de los registros `val`, además de la NLL común. Muon sigue apagado en DPO. Sin `DPO_SFT` se conserva el origen histórico `sft.pt`.
- **Trazas.** `REASONING` apunta por defecto a `$CHAT_DATA/reasoning`. Se generan `train.jsonl`, `validation.jsonl` y `test.jsonl` con plantillas distintas. Entrenamiento cubre inventario, compras, reparto exacto, porcentajes, conversión de litros y productos (filas por elementos), y un 30 % de expresiones directas (`Calcula (57 + 35) × 12.`, con precedencia, división exacta y porcentajes). Validación usa biblioteca, huerto y vivero; prueba usa refugio, estadio y granja. Los números no son múltiplos fijos: en el piloto de 21,8M, con todos los valores múltiplos de 10, el modelo multiplicaba por 10 los números de las preguntas. La mitad de las preguntas termina con la instrucción de formato de la evaluación, que se excluye al comparar contra las preguntas fijas. Cada ejemplo contiene de una a seis ecuaciones y termina en `Respuesta: número`. `sft-reasoning` entrena con las trazas más todo `$CHAT_DATA/sft.jsonl` (`sft-mix.jsonl`): sin ese repaso la NLL del chat general subió de 4,84 a 8,43 en el piloto; con él quedó en 4,82. Se comprueba el chat completo hasta 513 tokens y se rechaza cualquier exceso sobre 512. Con semilla 0 y los topes anteriores se midió un máximo de 212 tokens en 3.128 chats con SmolLM. El archivo de prueba queda reservado. SFT toma la validación explícita y usa como máximo una época por defecto.
- **GRPO.** La referencia siempre es `sft-reasoning.pt`. Para empezar desde DPO añadir `--policy "$RUN/dpo.pt"` al comando GRPO. Un paso consume una pregunta, con ocho respuestas generadas en un solo lote a temperatura 0,9, sin top-k. Se conserva la logprobabilidad de cada acción, incluido el cierre. Hay dos actualizaciones por grupo con `--clip 0.2` y `--beta 0.04`. La media se calcula por token de respuesta y después por muestra. El estimador de KL es `exp(d) - d - 1`, con `d = log p_ref - log p` a la misma temperatura y profundidad. Una última línea numérica correcta suma 1, el marcador válido suma 0,05 y agotar el cupo sin cierre resta 0,1. Los grupos constantes omiten incluso el paso del optimizador. Vigilar `zero_variance`, `reward`, `accuracy`, `kl` y `mean_length` en entrenamiento y validación. Si todos los grupos son constantes, no hay aprendizaje. Los topes `GRPO_EVAL`, `GRPO_VAL` y `GRPO_SAVE` valen 50, 4 y 50.
- **Evaluación.** La receta carga base, SFT y los archivos existentes de trazas, DPO y GRPO con la misma configuración. Para elegir otros, usar `python -m scripts.eval_stages --config "$RUN/config.json" --checkpoint base "$RUN/pretrain.pt" --checkpoint sft "$RUN/sft.pt" --output ruta-nueva`. Usa ChatML también para base. [Dieciséis preguntas propias](../scripts/eval_prompts.jsonl) tienen resultados calculados y comprobados en `test_fixed_answers`. La semilla se reinicia por pregunta, con generación voraz y muestreo a 0,8, top-k 40. Se acepta un número solo o una última línea marcada, con coma o punto decimal. Se mide exactitud global y por tipo, fracción con algún tetragrama de tokens repetido y longitud media sin cierre. La NLL por token del asistente incluye el cierre en [ocho chats independientes](../scripts/eval_chat.jsonl), sustituibles con `--validation`. `--repetition-penalty 1.0` está apagada por defecto en evaluación y muestreo. En `EVAL_OUTPUT` (por defecto `$RUN/stages`) revisar primero `blind.jsonl` en orden mezclado y luego `key.json` y `metrics.json`. Es una prueba pequeña, sensible a un solo acierto.

### Fuentes de trazas cortas

Revisiones de la API de Hugging Face y longitudes en **caracteres** de la columna `answer` completa en las primeras cinco filas de entrenamiento del visor. Son muestras, sin estimar percentiles ni cobertura del filtro. Todas tienen `question` y `answer`. MGSM añade `answer_number` y `equation_solution`. No se descargaron corpus completos.

| Fuente y configuración | SHA | Filas train / test | Idioma | Caracteres | Licencia y decisión |
|---|---|---:|---|---:|---|
| [ericrisco/gsm8k-translated-spanish](https://huggingface.co/datasets/ericrisco/gsm8k-translated-spanish) | `7fd35422762f5f61dd16f45903d5d0effa13892b` | 7473 / 1319 | es | 91-302 | Sin declarar en metadatos, original MIT. Elegido por particiones separadas y respuestas de hasta 1,21 mil caracteres en el visor de train. |
| [Danielbrdz/gsm8k-ES](https://huggingface.co/datasets/Danielbrdz/gsm8k-ES) | `827d848323562c8066a71c9c8d49b6d52d8a90d2` | 7473 / sin test | es | 117-296 | MIT. Mismo origen, extremos de 21,5 mil caracteres. |
| [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), main | `740312add88f781978c0658806c59bc2815b9866` | 7473 / 1319 | en | 116-308 | MIT. Requeriría traducción. |
| [juletxara/mgsm](https://huggingface.co/datasets/juletxara/mgsm), es | `b2f13d426afe3be8d69a7e739b36724db8b66bbc` | 8 / 250 | es | 153-258 | CC BY-SA 4.0. Reservar para evaluación por las pocas trazas de entrenamiento. |

La etapa opcional `python -m scripts.acquire_spanish gsm-es --output "$CHAT_DATA/gsm-es.jsonl" --max-rows 1000 --max-examples 256` solo muestra el plan. Añadir `--download` en el pod. Lee únicamente train, elimina anotaciones de calculadora y exige un entero después de `####`. Filtra duplicados, preguntas fijas, marcadores incrustados y chats mayores de 512 tokens con SmolLM. Verificar con `python -m scripts.prepare_spanish "$CHAT_DATA" --verify-chat gsm-es`. Se puede usar como otra fuente de SFT con `--data`. La traducción no tiene verificación aritmética automática y se mantiene separada de GRPO. Se excluyen trazas largas tipo R1.

### Tiempo estimado para 196M en una RTX 4090

Presupuesto orientativo, sin mediciones nuevas en GPU. Para los topes de arriba, generación de datos en CPU 5-60 s, SFT con trazas 2-10 min (500 pasos a 0,24-1,2 s por paso), DPO opcional 2-10 min (250 pasos a 0,48-2,4 s). GRPO genera sin caché, pero las ocho respuestas van en un lote: en el piloto de 21,8M en una RTX 3050 portátil, 48 grupos (40 de entrenamiento y 8 de validación) tardaron 353 s frente a 1.446 s generando una a una. Para 196M en la 4090, calcular unos 10-40 min para 108 grupos, sin medir. Evaluar cinco etapas con 16 preguntas, dos temperaturas y 64 tokens medios tomaría 4-18 min más la NLL. Duplicar la longitud puede más que duplicar el tiempo. Calibrar primero con pocos pasos y medir en el pod.
