# Rondo en inglés, 1.000 millones de tokens

Usar en el pod con Bash, el entorno de entrenamiento de Rondo, PyArrow,
huggingface_hub y datasets. La configuración de 196 M se comparte con
[el perfil español](RONDO_ES.md). Sin PROFILE se conserva el perfil es.
Los SHA y las columnas están en [acquire_spanish.py](../scripts/acquire_spanish.py).
Los objetivos siguen [el informe](DATOS_INGLES.md) con dos ajustes de Felipe.
Se admite un intercambio completo y el margen mínimo de preferencias es 1.

## Preentrenamiento

Partir de rutas nuevas. Cada etapa sin `--download` muestra el plan de adquisición.
Adquirir en serie para excluir por hash los textos de las fuentes anteriores.

```bash
export PROFILE=en SEED=0 VARIANT=x3 TARGET=1000000000
export DATA=data/rondo-en CHAT_DATA=data/rondo-en-chat
export CONFIG=configs/rondo-es-196m.json RUN=runs/rondo-en-196m/x3-s0
bash scripts/rondo_es.sh tokenizer
for stage in edu-en dclm cosmo wiki-en math; do
  bash scripts/rondo_es.sh "$stage" --download || break
done
bash scripts/rondo_es.sh prepare
bash scripts/rondo_es.sh plan
```

Estimaciones con 4 bytes UTF-8 por token y margen para la validación del 2 %,
los filtros, el tokenizador y los lotes completos. Los topes de bytes son de texto
aceptado. Los de filas cuentan entradas examinadas. Se aplica el primero alcanzado.

| Fuente | Tokens útiles | Tope de bytes estimado | Filas máximas estimadas | Variables |
|---|---:|---:|---:|---|
| edu-en | 450 M | 2.200.000.000 | 3.000.000 | EDU_EN_BYTES, EDU_EN_ROWS |
| dclm | 250 M | 1.250.000.000 | 2.000.000 | DCLM_BYTES, DCLM_ROWS |
| cosmo | 150 M | 750.000.000 | 500.000 | COSMO_BYTES, COSMO_ROWS |
| wiki-en | 100 M | 500.000.000 | 1.000.000 | WIKI_EN_BYTES, WIKI_EN_ROWS |
| math | 50 M | 250.000.000 | 500.000 | MATH_BYTES, MATH_ROWS |

La receta exige las cinco fuentes en prepare. Para cambiar los pesos usar
`MIX="edu-en=45 dclm=25 cosmo=15 wiki-en=10 math=5"`. Revisar `target_met`,
`by_source` y `tokens` antes de entrenar. Si falta texto, aumentar el tope que
se agotó y repetir la adquisición en una ruta nueva. El plan respeta el máximo
de tokens útiles y redondea hacia abajo al último lote completo. En ese caso
`target_met` indica que había datos suficientes y `unused_tokens` da la diferencia. Mantener las
mismas variables para reanudar con `train --resume`.

```bash
bash scripts/rondo_es.sh train
bash scripts/rondo_es.sh eval
```

## Postentrenamiento

```bash
bash scripts/rondo_es.sh sft-data --download
bash scripts/rondo_es.sh dpo-data --download
bash scripts/rondo_es.sh gsm-en --download
bash scripts/rondo_es.sh sft
bash scripts/rondo_es.sh reasoning-data
bash scripts/rondo_es.sh sft-reasoning
bash scripts/rondo_es.sh dpo
bash scripts/rondo_es.sh grpo
bash scripts/rondo_es.sh eval-stages
```

- SFT busca 8.000 chats y 400 de validación. Reserva un 20 % para Everyday y
  completa con smol-smoltalk. Conserva el sistema inicial y el prefijo más largo
  que termine en respuesta completa y quepa en 512 tokens ChatML. Variables
  `SFT_ROWS`, `EVERYDAY_ROWS`, `SFT_EXAMPLES` y `SFT_HOLDOUT`.
- DPO busca 2.000 pares y 200 de validación en train_prefs. Exige historial
  común, respuestas distintas, ambas ramas completas y diferencia de puntuación
  de al menos `DPO_MARGIN` (1 por defecto, también `--margin`). Variables
  `DPO_ROWS`, `DPO_EXAMPLES` y `DPO_HOLDOUT`.
- GSM usa solo main/train, 2.000 trazas y 200 de validación. Variables
  `GSM_ROWS`, `GSM_EXAMPLES` y `GSM_HOLDOUT`. Las tres adquisiciones separan
  por hash de la primera pregunta, escriben validación en `*.validation.jsonl`
  y registran filtros en los manifiestos. Si faltan ejemplos se detienen antes
  de escribir. Usar topes de validación positivos en la receta.
- El segundo SFT combina las 2.000 trazas sintéticas, las 2.000 GSM y el
  repaso de los 8.000 chats de entrenamiento durante una época como máximo.
  Validación combina las dos reservas de trazas. DPO y GRPO parten de
  `sft-reasoning.pt` por separado. GRPO usa dos familias adicionales con
  100 problemas y 8 de validación. Definir `GRPO_STEPS` antes de generar
  si se cambia la cuota. El panel interno usa 16 problemas y 8 chats.
  Los datos de prueba quedan fuera de la mezcla de trazas.

## Benchmarks

Elegir el finalista con validación. Usar la misma semilla y las mismas tareas
para base y finalista. Cada salida debe ser nueva.

```bash
bash scripts/rondo_es.sh bench
BENCH_CHECKPOINT="$RUN/grpo.pt" BENCH_OUTPUT="$RUN/bench-grpo.json" bash scripts/rondo_es.sh bench
```

[eval_english.py](../scripts/eval_english.py) fija revisiones, plantillas y tamaños.
Usa texto plano sin demostraciones. Para una ejecución reducida se puede añadir
`--tasks arc_easy boolq --limit 8`. Ajustar `BENCH_BATCH` (8 por defecto) según la GPU.
La muestra completa propone 1.666 preguntas por checkpoint. Los tiempos por tarea
excluyen la carga del dataset y el tiempo total la incluye.

Se suma la logprobabilidad solo de la continuación. Comparar `acc_norm` (por
caracteres de la opción) en HellaSwag y PIQA, y ambas métricas en ARC.
WinoGrande puntúa el sufijo común. BoolQ informa la mayoría observada. LAMBADA
exige acertar todos los tokens de la palabra final. SIQA usa tres respuestas.
MMLU compara letras y calcula la media por materia con dos preguntas de cada una.
GSM8K main/test genera hasta 96 tokens voraces y mide entero final y formato
por separado. El JSON registra índices, revisiones, recortes, omisiones y tamaño
efectivo. El contexto máximo es 512. Las opciones comparten espacio para la
más larga y se descartan ejemplos si el recorte eliminaría la pregunta.
