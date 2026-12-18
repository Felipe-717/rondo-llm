# Revisión de arquitectura y datos de Rondo-ES

17 de diciembre de 2026 · America/Bogota

## Resumen

- Propongo 400 M de objetivos válidos en español, 320 M de FineWeb2-HQ y 80 M de Wikipedia.
- Estimo 6,2 a 7,4 horas de entrenamiento en una 4090, sin preparación ni ajuste. Falta medir Rondo-ES allí.
- Mantendría 196 M, tres pasadas, contexto 512 y SmolLM para la réplica compatible.
- AttnRes ganó por 0,0156 nats en web en el piloto. La prioridad es comprobar si gana también a igual tiempo.
- DeepESP ahorra 41,3 % de tokens en la muestra española. Evaluaría el cambio antes de pagar la corrida.
- Propongo 5.000 conversaciones SFT y, solo si mejora el modelo supervisado, 1.000 pares DPO.

## Mejoras de arquitectura

### Punto de partida verificado

[Modelo](../rondo/model.py), [fábrica](../rondo/factory.py) y configuraciones [piloto](../configs/rondo-es-pilot.json), [principal](../configs/rondo-es-196m.json) y [grande](../configs/rondo-es-500m.json) comparten cabeza de dimensión 64, tres vueltas y AttnRes. Ancho/cabezas/MLP son 256/4/896, 1024/16/3520 y 1792/28/5376. Hay ocho bloques con parámetros propios y 16 ejecuciones por secuencia a tres vueltas. Se ejecutan 12 GDN y cuatro atenciones causales. Los seis GDN físicos usan [FLA en modo chunk](../rondo/fla_gdn.py). El núcleo comparte mezcladores y MLP, pero cada vuelta tiene sus propias consultas de profundidad.

La [bitácora](../BITACORA.md) del 16/12 contabiliza 195.940.544 parámetros, incluidos 50.331.648 del embedding atado (25,7 %) y 67.584 de las 33 lecturas AttnRes. Conservaría bf16, Muon + AdamW, sin memoria de n-gramas ni balance. En el modelo inglés quitar la memoria solo en inferencia empeoró 0,00466 nats en español. Eso no mide entrenar sin ella.

### Prioridades propuestas

Los cambios son para ensayos futuros. ΔP se refiere al principal, frente a la configuración actual. Las variaciones de tokens/s son **hipótesis de planificación**, con el mismo hardware y tokens útiles por actualización. Se basan en bloques ejecutados, ancho de proyección y reducciones adicionales. No son resultados de los artículos ni medidas de GPU. Un signo positivo indica mayor rendimiento.

| Orden | Cambio y lugar | ΔP | Δ tokens/s estimado | Evidencia, riesgo y prueba barata |
|---|---|---:|---:|---|
| 1 | Optimizar las lecturas de `DepthAttention` y exponer `compile_model` en `train_spanish.py` | 0 | 0 a +15 % si fusiona, posible regresión | [Attention Residuals](https://arxiv.org/abs/2603.15031) agrupa fuentes. Riesgo de recompilación y pico de memoria. P1 compara ejecución normal y compilada. |
| 2 | Medir BPE español en `rondo/data.py`, preparación, ChatML y cabeza atada | DeepESP +1.131.520 antes de especiales, BPE 32.768 −16.777.216 | DeepESP ±2 %, 32K +2 a +8 % | [DeepESP](https://huggingface.co/DeepESP/gpt2-spanish) frente a [SmolLM](https://huggingface.co/HuggingFaceTB/SmolLM-135M). Cambian IDs y cobertura inglesa. P2 mide bytes/s y calidad. |
| 3 | `mixed` desde el inicio con ciclo B de [depth.py](../rondo/depth.py) | 0 | +5 a +14 % | [Estudio de agendas](https://arxiv.org/abs/2611.29704) favorece omitir una vuelta como mínimo en su entorno. Menos entrenamiento de la tercera lectura. P3. |
| 4 | Reducir ancho a 768, 12 cabezas, MLP 2624, mantener x3 | ≈ −77 M | +15 a +50 % | [Chinchilla](https://arxiv.org/abs/2203.15556) motiva repartir cómputo entre datos y capacidad. Puede perder conocimiento y aprovechar peor la GPU. P4. |
| 5 | Cambiar el último GDN del núcleo por atención en `RondoLM` y construir cinco GDN en fábrica | ≈ −4,24 M | −10 a +10 % a 512 | [Gated Delta Networks](https://arxiv.org/abs/2412.06464) estudia híbridos. Más acceso directo, mayor coste cuadrático. P5. |
| 6 | Contexto 1024 en config y preparación, conservar RoPE | 0 | −5 a −20 % | [Mistral](https://arxiv.org/abs/2310.06825) trata dependencias largas. Más activaciones y relleno. P6 solo con documentos largos. |
| 7 | Ventana causal 256 en SDPA del núcleo, coda global | 0 | 0 a +3 % con kernel local, posible caída con máscara densa | [Mistral](https://arxiv.org/abs/2310.06825). Riesgo de perder referencias distantes. P6 separado, aplazar. |
| 8 | Conservar QK-norm e inicialización. Si hay inestabilidad, probar por separado en `model.py` | 0 hoy, −256 al quitar QK | 0 hoy, quitar QK 0 a +2 %, cambiar σ ≈ 0 % | [ViT-22B](https://arxiv.org/pdf/2302.05442) aporta evidencia indirecta de estabilidad y [GPT-2](https://github.com/openai/gpt-2/blob/master/src/model.py) un precedente de σ 0,02. P7 vigila logits. |
| 9 | Añadir z-loss en las pérdidas de `train_prepared.py` solo ante deriva | 0 | −2 a −10 % sin fusión | [T5X](https://github.com/google-research/t5x/blob/main/t5x/losses.py) regulariza el normalizador. Riesgos de memoria y sesgo de la pérdida. P7. |
| 10 | Predecir también t+2 con adaptador lineal 1024² sin sesgo y salida atada | +1.048.576 | −10 a −30 % | [Predicción múltiple](https://arxiv.org/abs/2404.19737) usa cabezas adicionales a otra escala. Doble proyección al vocabulario y posible interferencia. P8, aplazar. |

### Qué merece cambiar

**AttnRes.** En el [JSON del piloto](results/loop-modes-pilot.json), las diferencias frente a add fueron −0,01790, −0,01670 y −0,01218 en web, y −0,02589, −0,01012 y −0,00392 en Wikipedia. Solo los tres intervalos web excluyen cero. Fueron 348 pasos, 1,2 M de tokens y 21,8 M de parámetros. En la 3050, el ensayo independiente de 196 M, 2 × 511, forward y backward sin optimizador, pasó de 3.902 a 2.943 tokens/s y de 3,03 a 3,36 GiB. Perder 24,6 % de rendimiento exige **32,6 % más tiempo** por token. A igual tiempo add podría ver 531 M donde AttnRes ve 400 M si se conserva esa relación.

Ya se reutilizan claves normalizadas y se apilan solo puntuaciones. Mantener sumas y softmax FP32. Primero perfilar las reducciones por fuente con formas fijas y compilar solo las lecturas si FLA rompe el grafo. Después agrupar productos de consultas contra bloques cerrados dentro de cada grupo y sumar aparte la fuente parcial cambiante antes del softmax. Evitar reconstruir tensores completos por lectura. El ahorro máximo de volver a add en esa medición sería +32,6 %. No extrapolar el coste distribuido del artículo a una tarjeta.

**Tokenización.** Cálculo CPU de esta revisión sobre las 1.000 líneas de texto por idioma de PUD r2.17, usando los recuentos sin especiales de [compare_tokenizers.py](../scripts/compare_tokenizers.py) y [sus resultados](results/tokenizers.json). Conté secuencias no vacías separadas por espacios en blanco, con puntuación adjunta. Coinciden 125.102 y 110.421 bytes UTF-8. Es una medida de longitud sobre frases paralelas, no de comprensión.

| Muestra | Palabras | SmolLM, tokens y tokens/palabra | DeepESP, tokens y tokens/palabra |
|---|---:|---:|---:|
| Español | 20.507 | 42.421 · 2,069 | 24.912 · 1,215 |
| Inglés | 18.430 | 23.999 · 1,302 | 33.626 · 1,825 |

En español cabrían unas 248 frente a 421 palabras por 512 posiciones sin plantilla. En inglés DeepESP gasta 40,1 % más tokens. Probaría primero el existente de 50.257 IDs (ficha MIT) y después un BPE byte a byte propio de 32.768 IDs incluidos los especiales, entrenado solo en el reparto de entrenamiento. Reducir el vocabulario abarata la salida, pero puede fragmentar más. Descartaría 248.077 y 262.144 IDs de Qwen y Gemma por superar 250 M de pesos solo en la tabla y comprimir peor que DeepESP en esta muestra.

La decisión del 14/12 fue mantener SmolLM. Cualquier migración exige versionar vocabulario y merges, revisar EOS y los IDs 1 y 2, actualizar las comprobaciones de `training_tokenizer`, recodificar manifiestos y chat, comprobar dígitos, espacios, tildes y roundtrip, y entrenar desde cero. Conservar intactos los checkpoints previos. La ganancia en PUD debe repetirse en web, wiki y conversaciones.

**Tamaño y profundidad.** A 400 M hay 2,04 tokens por parámetro único, o 2,75 excluyendo la tabla. La referencia aproximada de 20 de Chinchilla supondría 3.919 M y unas 61 horas a 17.928 tokens/s. Es una comparación orientativa para Transformers densos. Compartir pesos repite cómputo y el vocabulario pesa mucho. El [régimen sobreentrenado](https://arxiv.org/abs/2403.08540) puede convenir al amortizar inferencias de un modelo pequeño. Aquí incluso 675 M serían 3,45 tokens por peso del principal. El piloto a 400 M rondaría 18,3 y el grande 0,8. Descartaría 500 M por ahora.

La variante de 768 estima 37,75 M de tabla más 145,61 M × (768/1024)² de cuerpo, unos 120 M. Verificar con FLA antes de presupuestar. A ancho fijo, x2 ejecuta 12 bloques y elimina ocho lecturas (16.384 pesos), con un posible +15 a +30 % de rendimiento. Preferiría conservar x3 al evaluar y entrenar con 14 bloques medios. Una cuarta vuelta subiría a 20 bloques y añadiría 16.384 pesos, aproximadamente −15 a −20 % de rendimiento. No la financiaría sin ganancia a x3. El ensayo anterior de 180.437 tokens favoreció x3 fijo con otra configuración. El balance es incompatible con AttnRes. Descarto también message por perder en dos semillas web y [JEPA](JEPA_RONDO.md) por requerir objetivos y controles adicionales sin evidencia local de beneficio.

**Mezcladores y estabilidad.** Sustituir un GDN físico de aproximadamente 8,44 M por una atención de 4,19 M cambia tres ejecuciones, de 12/4 a 9/7. Es una estimación por diferencia del total tras descontar tablas, MLP, normas, lecturas y atención. A 512 mantendría la razón actual. Una ventana de 256 solo recorta aproximadamente un cuarto de los pares causales en cada atención afectada. Las proyecciones y MLP siguen intactos. Duplicar longitud cuadruplica pares por secuencia y los duplica por token.

Q y K ya pasan por RMSNorm de 64 canales antes de RoPE. El embedding atado ya usa σ 0,02. El 6/12 la bitácora registró pérdida inicial cercana a 946 con σ 1 y 11,02 tras corregirla. Las consultas de profundidad parten de cero para mezclar uniformemente. No reescalaría todo el residual como si fuera una pila aditiva. En caso de deriva, probar λ = 10⁻⁴ por la media de logsumexp(logits)² en FP32, excluyendo relleno y normalizando por objetivos válidos del grupo. Registrar siempre la NLL sin penalización.

## Mezcla de preentrenamiento

### Presupuesto de una RTX 4090

**Medido anteriormente.** La entrada del 14/12 remite a `runs/pod-results/export/`. En ese directorio local, `RESUMEN.md` y `train.jsonl` dan 675.286.560 objetivos en 28.409,16 s (7,89 h), 23.770/s, microlote 16 y 64 ventanas por paso. El último registro puntual marca 23.762/s. En `probe-summary.json` el ensayo corto de 16 dio 19.903/s. El original inglés con n-gramas se detuvo al agotarse Cosmopedia. Su evaluación separada dio 3,81495 en 2.000 ventanas y la última validación interna 3,93196. Ninguna es una referencia de calidad española.

**Estimación.** Multiplico cada velocidad histórica por 2.943/3.902, luego por segundos de entrenamiento. Resultan 15.012 a 17.928 objetivos/s, 216 a 258 M en 4 h y 432 a 516 M en 8 h. Para 400 M hacen falta 7,40 o 6,20 h respectivamente. Son escenarios, sin garantía de que la relación de la 3050 se mantenga al cambiar modelo, lote, relleno y GPU. Presupuestaría aparte preparación, arranque, evaluaciones adicionales, SFT y DPO. No doy por vigente el crédito de diciembre. Antes de fijar el calendario, medir 30 actualizaciones completas tras calentamiento, con optimizador, memoria máxima y tokens válidos. Si hay ocho horas totales y se reserva una, limitar a min(400 M, 25.200 × velocidad medida) y recalcular cuotas antes de iniciar.

### Cuotas propuestas sobre objetivos útiles

| Fuente y revisión del script | Licencia declarada | Tamaño y selección publicados | Tokens propuestos | Proporción |
|---|---|---|---:|---:|
| [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ), spa_Latn, c0c06e94 | ODC-By 1.0 y condiciones de Common Crawl | 40.057.637 documentos, 515 GB en disco con representaciones. Decil superior según clasificador sobre XLM-R | 320 M | 80 % |
| [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), [20231101.es](https://huggingface.co/datasets/wikimedia/wikipedia/tree/main/20231101.es), b04c8d1c | CC BY-SA 3.0 y GFDL según ficha | 3,49 GB de Parquet. Artículos extraídos, sin puntuación educativa comparable | 80 M | 20 % |
| **Total** | | | **400 M** | **100 %** |

Mantendría la distribución de [RONDO_ES](RONDO_ES.md) para aislar el efecto de arquitectura. El 20 % explicativo protege vocabulario técnico sin convertir una instantánea de 2023 en la única fuente. Inglés deliberado **0 %** por el escaso presupuesto y la segmentación costosa del español. Mediría mezcla incidental de idiomas. Si interesa lectura técnica bilingüe, comparar después 75/20/5 sustituyendo 20 M web por inglés.

**Preparación.** [acquire_spanish.py](../scripts/acquire_spanish.py) fija SHA completos, exige spa con puntuación ≥0,8 en web y descarta textos menores de 300 caracteres, marcas de chat, caracteres de sustitución y exceso de líneas repetidas. La puntuación de idioma no certifica calidad. [acquire_data.py](../scripts/acquire_data.py) y [DATA_ACQUISITION](DATA_ACQUISITION.md) cubren normalización, hashes, partición por documento y manifiestos. Conservar fronteras y un registro lateral de URL, ID, revisión, derechos y transformaciones antes de reducir a id/text. Para Wikipedia guardar título y enlace de atribución. Una licencia de base no despeja derechos de cada página.

Propongo repartir lecturas entre archivos y fechas, revisar 100 textos por fuente con representación latinoamericana, excluir datos personales, plantillas y spam, deduplicar por hash y similitud entre fuentes y quitar coincidencias de 13 palabras con validación y evaluación. Separar por documento antes de cortar ventanas. Reservar 2 % y preparar al menos 352 M y 88 M útiles de entrenamiento como margen. [train_spanish.py](../scripts/train_spanish.py) solo admite dos manifiestos y cuenta grupos completos. Exigir `target_met`, revisar `by_source` y registrar el exceso del último grupo antes de fijar WSD. Una tercera fuente requeriría premezcla trazable o ampliar el planificador.

### Alternativas comprobadas, cuota inicial cero

| Fuente | Tamaño, licencia y tratamiento verificados | Decisión propuesta |
|---|---|---|
| [FineWeb2 normal](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | spa_Latn, 593,82 GB, 441.287.261 documentos, ODC-By y condiciones de Common Crawl. Filtrado lingüístico y deduplicación | Reserva para diversidad regional. HQ deriva de este corpus, excluir IDs compartidos. |
| [Latam-GPT FineWeb2 español Edu](https://huggingface.co/datasets/latam-gpt/fineweb2-spa_Latn-edu) | 880 GB, unos 406 M de filas con puntuaciones incluso bajas. Sin licencia explícita visible en la ficha | Existe una versión puntuada. No asumir un corte educativo ni permiso de redistribución. Tras aclararlos, ensayar 10 % en lugar de HQ, revisar umbral y solapamiento. |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | Inglés, 1,3 billones de tokens, ODC-By 1.0 y Common Crawl. Clasificador educativo | Único candidato para el brazo bilingüe, con validación inglesa independiente. |
| [BSC y PlanTL, archivo BNE](https://huggingface.co/PlanTL-GOB-ES/gpt2-base-bne) | 59 TB WARC, 570 GB tras detección de idioma, limpieza y deduplicación global. Apache-2.0 corresponde al modelo | No pude verificar licencia ni acceso abierto al corpus resultante. Excluir. Los datos ALIA de chat se evalúan aparte. |
| [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX) | 373.845.662.394 tokens españoles según sus autores, limpieza y MinHash. Remite a términos de mC4 y OSCAR | No añadir otra web solapada con obligaciones distintas. |
| [BDH-Books](https://huggingface.co/datasets/PleIAs/BDH-Books) | 37,5 GB, dominio público según el editor, selección histórica y OCR con errores reconocidos | Revisar edición, territorio y OCR por obra. Separar obras completas con [prepare_books](../scripts/prepare_books.py). No usar estilo literario como chat general. |
| [Python-Edu](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), [archivos](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/tree/main/python-edu) | 644 MB de metadatos, puntuación ≥4. ODC-By de la colección y [licencias originales por archivo](https://huggingface.co/datasets/bigcode/the-stack-v2) | Recuperar código desde Software Heritage y gestionar retiradas supera el alcance. |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | MIT, 5,9 MB, problemas humanos multietapa, 7.473 train y 1.319 test en main | Reservar para ajuste verificable. No mezclar respuestas ni pruebas con preentrenamiento. |

## Mezcla de postentrenamiento

**Verificado.** [RONDO_ES](RONDO_ES.md) registra 460/52 conversaciones y 230/26 pares locales de entrenamiento/validación, máximo 511 tokens observados. [DATA_RESEARCH](DATA_RESEARCH.md) documenta alternativas inglesas. Priorizaría español original y evitaría traducir SmolTalk o UltraFeedback en bloque. Las cifras siguientes son **metas de entrenamiento tras filtrar**, con reserva de validación adicional. Los porcentajes cuentan ejemplos dentro de cada etapa. Las longitudes son supuestos para dimensionar el trabajo, sin medición de la mezcla futura.

| Etapa y fuente | Licencia de ficha y origen | Ejemplos o pares | Proporción | Tokens estimados |
|---|---|---:|---:|---:|
| SFT [ALIA instrucciones](https://huggingface.co/datasets/BSC-LT/ALIA-2606-SFT), 1.000 Aya y 500 EIF | CC BY 4.0, Aya Apache-2.0 y EIF Apache-2.0 interno según BSC | 1.500 | 30 % | 120.000 |
| SFT [ALIA preguntas educativas](https://huggingface.co/datasets/BSC-LT/ALIA-2606-SFT), fineweb-edu_qa | CC BY 4.0, Apache-2.0 interno | 1.250 | 25 % | 100.000 |
| SFT [ALIA conversación](https://huggingface.co/datasets/BSC-LT/ALIA-2606-SFT), multiturn-augmentation | CC BY 4.0, Apache-2.0 interno | 750 | 15 % | 60.000 |
| SFT [GSM8K main/train](https://huggingface.co/datasets/openai/gsm8k), traducción revisada | MIT, conservar aviso | 1.000 | 20 % | 80.000 |
| SFT [ALIA safety](https://huggingface.co/datasets/BSC-LT/ALIA-2606-DPO-safety), 250 respuestas elegidas, y [ALIA SFT](https://huggingface.co/datasets/BSC-LT/ALIA-2606-SFT), 250 consultas benignas de Aya | CC BY 4.0, Aya Apache-2.0 | 500 | 10 % | 40.000 |
| **Total SFT** | | **5.000** | **100 %** | **400.000** |
| DPO [ALIA helpfulness](https://huggingface.co/datasets/BSC-LT/ALIA-2606-DPO-helpfulness) | CC BY 4.0 | 800 | 80 % | 128.000 |
| DPO [ALIA safety](https://huggingface.co/datasets/BSC-LT/ALIA-2606-DPO-safety) | CC BY 4.0 | 200 | 20 % | 32.000 |
| **Total DPO opcional** | | **1.000** | **100 %** | **160.000** |

Supongo una época con 80 tokens supervisados de asistente por conversación y 80 por respuesta de cada par. DPO optimiza 1.000 preferencias, no 160.000 etiquetas independientes. El cómputo incluye además prefijos, relleno y ambas pasadas de referencia. Contar etiquetas válidas por origen tras codificar, informar distribución real y reducir el total proporcionalmente si faltan ejemplos. No duplicar ni truncar para llenar cuotas.

**Disponibilidad y filtros publicados.** ALIA SFT ocupa 1,04 GB. Su tabla suma 713.619 conversaciones y 135.512 españolas, incluidas 2.496 Aya, 7.571 EIF, 18.408 QA educativas y 2.123 multivuelta. Aplica reglas básicas a fuentes externas, verificación de restricciones en EIF y juez sintético para QA. Las ampliaciones heredan riesgos de sus originales. Exigir procedencia rastreable, excluir componentes NC, ND o inciertos y mantener avisos por fila. La licencia global no sustituye las condiciones de origen.

Helpfulness (164 MB) elige puntuación 5 frente a 1 a 3. La tabla declara 8.836 en español y 52.081 en total, pero el visor indica 40.786 filas. Safety (21,2 MB) declara 5.875 españolas de 18.033 en doce categorías y elimina preguntas sin contraste seguro/inseguro según juez automático. Contar en la revisión fijada, confirmar idioma y revisar manualmente las preferencias de seguridad, incluidos falsos rechazos. No deducir exactitud de la puntuación.

**Cambios de preparación necesarios.** El flujo actual fija SFT 0b5126c2 y helpfulness f2ab59ee. Faltaría fijar SHA de safety y GSM8K, seleccionar cuotas antes de [normalizar](../scripts/acquire_sft.py) y conservar origen, licencia, ID y familia en archivo lateral. Para SFT de seguridad unir prompt con la respuesta elegida revisada. Nunca incluir la rechazada como texto objetivo. Emparejar casos de rechazo justificado con preguntas inocuas cercanas que merezcan una respuesta útil. Revisar privacidad, estereotipos, variedad dialectal, longitud y exactitud. En conversación exigir al menos dos turnos de usuario y coherencia con el primero.

Conservar los filtros de [adquisición española](../scripts/acquire_spanish.py) por idioma, identidad, FLORES, traducción genérica, contexto largo, marcadores y primera pregunta duplicada. Revisar también variantes de nombres como `open-r1`, que no coincide con `openr1`. Usar lista positiva de orígenes. Mantener conversaciones completas y ambas ramas dentro de 512. Agrupar por primera pregunta normalizada y familia **entre** SFT, DPO y pruebas antes de repartir. El hash de [sft.py](../scripts/sft.py) por sí solo no detecta paráfrasis.

Traducir solo problemas breves de entrenamiento, conservar ID, números y unidades, verificar ecuaciones con un segundo cálculo y pedir explicación de uno a tres pasos con respuesta final. Separar familias antes de traducir. Excluir test, razonamientos extensos OpenR1, traducciones automáticas de seguridad, juegos de palabras y pares de preferencia cuya ordenación pueda invertirse. No usar Belebele para seleccionar variantes.

Aplicar SFT con pérdida solo sobre asistente. Congelar una copia de ese checkpoint para [DPO](../scripts/dpo.py), β = 0,1, mismo prompt, respuestas distintas y profundidad idéntica según la formulación de [DPO](https://arxiv.org/abs/2305.18290). Evaluar primero SFT. Conservarlo si DPO solo eleva el margen sin mejorar respuestas o aumenta rechazos indebidos.

## Pilotos propuestos

**Regla común.** Seguir [PROTOCOLO_BUCLES](PROTOCOLO_BUCLES.md) con 21,8 M en la GPU local de 4 GiB, semillas 0, 1 y 2, inicio desde cero, pesos comunes emparejados, orden idéntico, microlote 1 y acumulación 3. Usar la muestra limpia para el contraste original y reservar otro conjunto por documento para confirmar al ganador. Retirar cruces de 13 palabras y datos del primer piloto. Evaluar el último checkpoint con tres vueltas en web y Wikipedia por separado. Informar NLL ponderada por tokens, IC 95 % con 2.000 remuestreos pareados por documento por semilla, dispersión entre semillas, tokens/s útiles, memoria y tiempo total. Promover solo si la media web baja ≥0,01 nats/token, mejora en las tres semillas y la media wiki no empeora. Es un filtro para replicar. Si se cambia la unidad o profundidad, declarar la desviación.

1. **P1, rendimiento y calidad.** Comparar add y AttnRes a 5 M de objetivos nuevos por brazo y semilla y repetir con tiempo igual, ajustando el calendario a cada horizonte. Aplicar la regla en ambos contrastes antes de pagar por AttnRes. Para compilación exigir equivalencia de logits, pérdida y gradientes frente a ejecución normal con tolerancias fijadas por precisión, sin NaN, y al menos 5 % más tokens/s contando compilación amortizada. Una optimización equivalente no debería mejorar 0,01 nats por sí sola.
2. **P2, BPE.** Primero contar tokens, bytes y conversaciones que caben en 512 sobre los mismos textos reservados. Después comparar a igual texto y por separado a igual tiempo. Usar bits/byte = suma de NLL en nats / (bytes UTF-8 × ln 2), sin especiales y con límites de texto comunes. Convertir el umbral a 0,01 × tokens SmolLM web / (bytes web × ln 2) bits/byte sobre esa validación. Exigir las tres direcciones y wiki sin deterioro en bits/byte. No comparar NLL por token entre vocabularios.
3. **P3, profundidad.** Reproducir A (1,3,3,2,3,3) y B (2,2,3,2,3,3) con `--variant mixed --mixed-fraction 1 --depth-cycle` y los seis enteros separados por espacios. Rotación por actualización, 148 pasos, 444 ventanas, 180.851 objetivos, 1.110 vueltas y 6.216 ejecuciones en ambos. Validación de 60.236 objetivos web y 24.499 wiki. B menos A es el contraste principal. Añadir x3 como control de mayor coste y medir a k=2 solo como diagnóstico. Omitir C y D por incompatibilidad.
4. **P4 y P5, capacidad.** Por separado, pasar de 256/4/896 a 192/3/640 y sustituir un GDN por atención en el piloto original. Repetir la regla a igual texto y a igual tiempo. Si falla la reducción, conservar ancho. El vocabulario domina más en el piloto, por lo que una victoria solo justificaría comparar 120 M y 196 M en la 4090. x2 fijo se evalúa a dos vueltas como alternativa de coste, fuera del contraste primario.
5. **P6, contexto.** Comparar dos ventanas de 512 contra una de 1024 sobre los mismos documentos largos, igualar objetivos comunes y medir recuperación de referencias a más de 512 posiciones. Probar la ventana local por separado contra atención global al mismo contexto. Omitir si no cabe en 4 GiB o si no hay demanda de contexto largo.
6. **P7 y P8, solo con señal previa.** Registrar RMS, máximos de logits, lognormalizador, norma de gradiente y pasos omitidos. Ensayar de uno en uno quitar QK, σ 0,01 frente a 0,02, o z-loss frente a cero. Para t+2 usar peso 0,1, enmascarar límites y relleno, calcular cabezas por separado y evaluar solo t+1. Aplicar la regla común y descartar regresiones a igual tiempo.
7. **Datos y chat.** Con arquitectura fija comparar 80/20 con cada sustitución propuesta por separado bajo la misma regla web/wiki. Para chat usar primero la muestra local para probar el flujo y después reservar 100 casos nuevos por eje de instrucciones, conversación, cálculo, rechazo necesario y petición benigna. Medir cumplimiento, coherencia, exactitud, respuestas inseguras y exceso de rechazos. Comparar SFT y DPO a ciegas con orden aleatorio. Exigir mayoría de victorias entre preferencias decisivas, sin caída en cálculo ni en ambos controles de seguridad. Reportar empates, recuentos e incertidumbre. La NLL de texto libre no sustituye estas pruebas.

## Decisiones pendientes

- **Felipe, presupuesto.** Autorizar gasto y límite de horas en RunPod después de elegir la réplica. No hay contratación ni coste en esta revisión.
- **Felipe, compatibilidad.** Mantener SmolLM por defecto. Solo migrar si P2 compensa recodificación, pérdida de compatibilidad y peor cobertura inglesa.
- **Felipe, derechos y distribución.** Definir si se publicarán pesos o datos y el uso comercial previsto. Revisar atribuciones, condiciones de Common Crawl, Wikipedia y componentes de ALIA. Mantener fuera NC, ND y orígenes sin permiso claro mientras no se resuelva.
- **Felipe, alcance.** Priorizar español general y ciencias. Si se necesita bilingüismo o documentos largos, financiar primero el contraste correspondiente.
