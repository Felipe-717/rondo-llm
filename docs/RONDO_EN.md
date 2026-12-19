# Rondo en inglés, 1.000 millones de tokens

Usar en el pod con Bash, el entorno de entrenamiento de Rondo, PyArrow,
huggingface_hub y datasets. La configuración de 196 M se comparte con
[el perfil español](RONDO_ES.md). Sin PROFILE se conserva el perfil es.
Los SHA y las columnas están en [acquire_spanish.py](../scripts/acquire_spanish.py).
Los objetivos siguen [el informe](DATOS_INGLES.md) con dos ajustes de Felipe.
Se admite un intercambio completo y el margen mínimo de preferencias es 1.

## Ejecución completa en el pod, en un solo tmux

Pod: Secure Cloud, 1 RTX 4090, plantilla PyTorch con CUDA 12.8 o superior,
60 GB de disco de contenedor y sin volumen. Todo queda en `/workspace/rondo-en`
y se pierde al terminar el pod, así que hay que bajar el export antes.

```bash
git clone https://github.com/Felipe-717/rondo-llm.git && cd rondo-llm
bash scripts/pod_en_tmux.sh        # instala tmux si falta y arranca "all"
tmux attach -t rondo               # ver logs; salir sin detener: Ctrl-b d
```

- **Paneles.** El izquierdo muestra la salida en vivo y el derecho la GPU, el
  disco, la RAM y los últimos logs. El log completo está en `logs/session.log`
  y cada etapa tiene su log en `logs/<fase>-<etapa>.log`.
- **Fases de `all`.**
  1. `setup` y `verify` (entorno CUDA y pruebas FLA).
  2. **Prueba de humo** (20 a 40 min, estimación): unos 12 MB por fuente; busca
     el mayor microlote que cabe (32, 16, 8, 4, con 64 ventanas por paso);
     preentrena 4M tokens y pasa por SFT, trazas, GRPO, DPO y benchmarks
     reducidos.
  3. Escribe `smoke-summary.txt` con tok/s, horas proyectadas para 1B, disco
     libre y aceptación de cada filtro.
  4. Se detiene si la proyección supera `MAX_HOURS` (30) o si quedan menos de
     `MIN_FREE_GB` (40) libres.
  5. **Corrida completa:** 1B tokens (`FULL_TARGET`), evaluación, benchmarks del
     modelo base, post-entrenamiento completo, benchmarks de GRPO y
     `rondo-en-export.tar`.
- **Reanudar.** Si algo falla, el script se detiene en esa etapa. Para reanudar,
  corre `bash scripts/pod_en.sh full` dentro del tmux (o `all`): las etapas con
  marca `.done` se saltan y el preentrenamiento sigue desde su checkpoint, que se
  guarda cada ~10 %.
- **Orca.** `orca-review.md` contiene 50 filas para revisar a mano el entero
  extraído. La revisión no detiene la corrida.
- **Antes de detener el pod.** Bajar el export (`scp -P <puerto>
  root@<host>:/workspace/rondo-en/rondo-en-export.tar .`). Durante el
  preentrenamiento conviene bajar `full/run/pretrain.pt` cada tantas horas.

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
bash scripts/rondo_es.sh orca-en --download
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
  `GSM_ROWS`, `GSM_EXAMPLES` y `GSM_HOLDOUT`.
- Orca-Math es opcional. Ejecutar `sft-data`, luego `gsm-en` y por último
  `orca-en` para excluir preguntas de entrenamiento y validación ya adquiridas.
  Orca examina hasta `ORCA_ROWS=200035` filas y busca `ORCA_EXAMPLES=25000`
  trazas de entrenamiento y `ORCA_HOLDOUT=500` de validación. Cada chat
  completo debe caber en 400 tokens. Las cuatro adquisiciones separan
  por hash de la primera pregunta, escriben validación en `*.validation.jsonl`
  y registran filtros en los manifiestos. Si faltan ejemplos se detienen antes
  de escribir. Usar topes de validación positivos en la receta.
- **Antes de entrenar, revisar a mano 50 filas de Orca en el pod.** Comparar
  pregunta, cálculo y cierre `Answer: N`. La prosa generada por GPT-4-Turbo
  carece de una clave independiente. Se exige que el último número de la
  línea final sea entero y aparezca como `= N` en la traza. Un resultado
  intermedio o un cálculo incorrecto puede pasar el filtro y afectar tanto
  al SFT como a la recompensa de GRPO.
- El segundo SFT combina 2.000 trazas sintéticas, 2.000 GSM y 8.000 chats.
  Si existe `$CHAT_DATA/orca-en.jsonl`, verifica ambos archivos de Orca,
  agrega el entrenamiento a `sft-mix.jsonl` y la reserva a `sft-validation.jsonl`
  junto con las reservas sintética y GSM. Con tres ejemplos por paso y una
  época, 37.000 filas dan 12.333 pasos completos (`TRACE_STEPS` con Orca).
  Sin Orca se mantienen el tope de 12.000 pasos y los 4.000 pasos efectivos.
- DPO y GRPO parten de `sft-reasoning.pt` por separado. El pool de GRPO
  (`grpo-mix.jsonl`) contiene los 100 problemas sintéticos y, de GSM8K y Orca si
  existen, solo las primeras `GRPO_REAL` filas de cada uno (por defecto
  `GRPO_STEPS / 4`, es decir 25). Los archivos ya vienen barajados. Así, en 100
  grupos, unos dos tercios son sintéticos. Con 196M, la mayoría de los grupos de
  Orca y GSM pueden tener recompensa constante y no aportar gradiente: las
  sintéticas dan la señal. Sin el tope, la baraja uniforme sobre 27.100
  preguntas eligió 0 sintéticas en los primeros 100 grupos. Solo se valida con
  los 8 problemas de `grpo-validation.jsonl`.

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
