# Bitácora de Rondo LLM

**Current decision (2026-11-21, after handoff receipt):** The owner supplied the missing handoff. HANDOFF.md supersedes the earlier provisional design and the research suggestions below: the first small checkpoint includes GDN, global attention, learned n-gram memory and a shared middle loop. A count baseline is not a prerequisite. USD 6 is available; USD 50 is conditional. No GPU was rented.

**Responsable:** Luna  
**Fecha:** 2026-11-21, Bogotá

## Estado del proyecto

El documento de traspaso (*handoff*) sigue sin localizarse. Hasta esta entrada no se ha entrenado ningún modelo del proyecto, no se ha alquilado GPU y el gasto es de USD 0. Los resultados citados abajo pertenecen a terceros. Para Rondo solo hay una hipótesis y estimaciones de diseño.

## Investigación

- Inkling 2 Mini almacena 24 capas y aplica las 12 centrales tres veces por token, para un total de 48 aplicaciones. Thinking Machines informa que repetir las capas centrales dio mayor precisión que repetir las últimas en 27 de 28 evaluaciones. En la variante de investigación, aumentar las pasadas benefició más al razonamiento de varios pasos que al recuerdo de hechos. [Informe de Thinking Machines](https://thinkingmachines.ai/news/inkling-2-mini/) y [ficha del modelo](https://thinkingmachines.ai/model-card/inkling-2-mini/).
- Hay implementaciones de inferencia con los pesos publicados en [Transformers](https://github.com/huggingface/transformers/pull/51050) y [llama.cpp](https://github.com/ggml-org/llama.cpp/pull/32694). En las fuentes consultadas no se localizó una reproducción independiente del entrenamiento completo de Inkling. En modelos densos de hasta mil millones de parámetros, Ekbote y colaboradores encontraron que repetir el bloque medio ofrecía mejor rendimiento cuando el límite eran los FLOPs de entrenamiento. [How to Loop Your Transformer](https://arxiv.org/abs/2610.40325).
- Infini-gram muestra cómo estimar la probabilidad del siguiente token a partir de coincidencias literales en un corpus. Los autores indexaron en conjunto 5 × 10¹² tokens. Esto motiva incluir un predictor por conteos como referencia para Rondo. [Artículo](https://arxiv.org/abs/2401.17377) y [código de los autores](https://github.com/liujch1998/infini-gram).

## Experimento propuesto

La hipótesis es que compartir los pesos centrales permitirá acercarse a la pérdida de validación del modelo denso usando menos parámetros. La propuesta **1 + 2 × 3 + 1** aplica una capa de entrada, un bloque de dos capas compartidas durante tres pasadas y una capa de salida. Son cuatro capas distintas y ocho aplicaciones por token.

| Modelo | Tamaño estimado | Función en la comparación |
| --- | ---: | --- |
| Transformer con bloque compartido | 10,2 millones de parámetros | Medir el efecto de reutilizar los pesos centrales |
| Transformer denso de ocho capas distintas | 17,3 millones de parámetros | Comparar a igual profundidad efectiva |
| Modelo de n-gramas en CPU | Por conteos | Estimar cuánto predice el contexto local por sí solo |

El corpus propuesto es [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), con [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) como alternativa. Para comparar las pérdidas, los tres modelos usarían el mismo tokenizador y las mismas particiones. El modelo de n-gramas contaría secuencias solo en entrenamiento y usaría suavizado para las continuaciones no vistas.

## Próximo paso

**Pedir el handoff antes de alquilar la GPU.** Con el traspaso disponible, contrastar la configuración y los recuentos estimados. Para presupuestar se anotó una A40 a **USD 0,59/h** como tarifa de referencia pendiente de confirmar.

## Research entry — 2026-11-21 (America/Bogota)

- Author-reported: Qwen3.8-Flash-Next is a 125B MoE with 6B active parameters per token and +51B n-gram tables, combining Gated DeltaNet, sparse attention, and host-prefetched n-gram embeddings. This stack is far beyond Rondo's proposed 10.2M shared-block / 17.3M dense scale; n-gram embeddings are relevant to study, not a direct transplant. [Paper](https://arxiv.org/abs/2608.30320), [repository](https://github.com/QwenLM/Qwen3.8-Flash-Next).
- Author-reported: DeepSeek Engram is deterministic O(1) learned n-gram conditional memory; its paper reports improvements at 27B against iso-parameter and iso-FLOPs MoE baselines. The official demo mocks standard model components and does not validate Rondo. **Proposal:** after the count-based n-gram baseline, evaluate a small Engram-inspired lookup as a separate ablation. [Paper](https://arxiv.org/abs/2601.07372), [repository](https://github.com/deepseek-ai/Engram).
- FLA provides reusable linear-attention and hybrid layers, including Gated DeltaNet, with backend-specific PyTorch/Triton dependencies. **Proposal:** later compare GDN with attention; integration is unverified because this workspace has no model code. [Repository](https://github.com/fla-org/flash-linear-attention).
- No Rondo measurements, training, or spend this session. Next step: continue with the proposed count-based n-gram baseline, then consider the separate lookup ablation.

## User directions — 2026-11-21 (America/Bogota)

- **Plan:** Build a 200M-parameter model targeting A40/L40S GPUs. USD 6 is the initial checkpoint; continue the work with later funds. Use the local GPU and do not download datasets. Environment setup is in progress.
- No measured results are available. **Source:** the user's instruction in this session. **Next step:** continue environment setup.

## Environment update — 2026-11-21 (America/Bogota)

- User-reported: Colab estimate is 3–4h; local GPU is an RTX 3050 with 4GB. Conda `.venv` with Python 3.11 was created; pip installs are in progress. `PHASES.md` was created and supersedes `HANDOFF.md`. No dataset has been downloaded and no paid spend occurred. Next step: finish pip installs.

## Local work — 2026-11-21 (America/Bogota)

- Wired a small GDN reference, a causal n-gram baseline, and a transformer loop.
- Latest CPU test result: 13 passed.
- On the RTX 3050, a synthetic 12-step run reduced loss from 6.421 to 0.5033, with 16.8 MiB peak memory, using the existing torch_gpu environment. This is a synthetic run only.
- The PyTorch installation in .venv is still pending.
- No FLA kernel parity check or 200M-parameter run was completed; no dataset was used and no spend occurred.
- Next step: finish the .venv PyTorch installation, then verify FLA kernel parity before attempting a 200M-parameter run.
## 2026-11-21

- Local development uses the existing `torch_gpu` and Conda `base` environments. Pip installations in the old `.venv` were stopped because downloads were slow.
- Local development includes a generation helper and an approximately 203,016,041-parameter configuration based on the reference GDN.
- Training and resume development are ongoing.
- No datasets or paid compute were used.

## 2026-11-21

- 23 CPU tests passed. A tiny synthetic GPU run saved at step 3 and resumed through step 5.
- ReferenceGDN differs from FLA. There is no production checkpoint, packing is unsafe, and the parameter count is provisional.
- No data or spend.
- User requested phase documentation, a diagram, and a local end-to-end run; the diagram and phase docs are in progress.
- Measured on an RTX 3050 with synthetic data: 7 steps / 224 tokens; training loss 6.9202 → 6.8863 and independent synthetic validation loss 7.2903. Restored the checkpoint; prompt `[3, 4, 1]` generated `[3, 4, 1, 1, 1, 1, 1]`.
- No natural-language or 200M-parameter run; no datasets or expenditure. Next: finish the diagram and phase docs.

## 2026-11-21

- User-reported status, not yet independently validated: WSL Ubuntu 24.04 detected an RTX 3050; no PyTorch was installed. Created `.venv-linux` without modifying the system; pip and the PyTorch download are in progress.
- FLA integration and the production factory/checkpoint remain ongoing. No datasets were used and there was no Runpod expense.

## 2026-11-21 — Final measured update

- **Measured:** CPU tests: 45 passed, 3 skipped. FLA 0.5.2 was installed in an isolated Windows environment with `--no-deps`. Windows Triton compilation fails; FLA GPU parity did not pass. WSL PyTorch download is in progress.
- **Provisional/unvalidated:** current meta-count configuration is 236,775,329 with 10,003,617 memory. Alternatives 1056/16 = 196,014,881 and 1072/8 = 200,776,993 have not been validated.
- The checkpoint helper is not wired into the production trainer. No datasets or charges. Phase 1 is incomplete.

## 2026-11-21 — Final status

- **Implemented / user-reported:** 48 CPU tests passed, with 3 FLA skips. Checkpoint format v2 rejects reordered optimizer parameters and a model device-type change. A synthetic production smoke using the FLA factory and checkpoint is implemented.
- **Not validated:** the synthetic production smoke was not run on GPU. The WSL PyTorch download is very slow and still running; Phase 1 remains incomplete, and actual FLA 200M production has not been trained.
- No dataset or cost.

## 2026-11-21 — Resumed phase 1

- User resumed phase 1. Checking and repairing the interrupted WSL PyTorch installation; FLA validation is in progress.
- No measured outcomes yet and no expense.
## 2026-11-21 (America/Bogota)

Reviewed phase 1 FLA adapter and parity tests. Found that the short eval-mode model test selected `fused_recurrent` instead of the configured chunk mode, and that the chunk parity case used T=9, below the internal chunk size of 64. Test coverage now exercises training/chunk mode, uses T=70 to cross an internal boundary, and includes a CPU fake-layer adapter contract check. No adapter implementation changed. Integration tests were not run; the user will run them next. These coverage changes do not establish GPU behavior, which remains unverified. No expenses. Source: [FLA v0.5.2 gated_deltanet.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/9c8e42e/fla/layers/gated_deltanet.py).

## 2026-11-21 (America/Bogota) — WSL FLA GPU validation

- **Environment (user-reported):** WSL with torch 2.8 + cu128, FLA 0.5.2, Triton 3.4, and local Python headers.
- **Measured GPU results (user-reported):** Actual GPU tests with defaults: 5 passed and 2 failed on final-state `atol`; rerunning with `TRITON_F32_DEFAULT=ieee` yielded 7 passed. A tiny FLA CUDA smoke passed with 32 training tokens and 16 reference tokens. Save/restore produced the exact same continuation, and generation passed. Peak memory was 289,024,512 bytes. Elapsed time was 170.37 seconds including compilation, so no throughput or inference rate was measured.
- **Preliminary / unverified:** Candidate config 1056/16 has a meta-count of 196,014,881 parameters only. Full 200M fit and training, data, and tokenizer remain unverified.
- No credits spent. Next: verify full-scale fit/training readiness and resolve remaining data and tokenizer decisions.

## 2026-11-21 (America/Bogota) — Verification clarification

- This updates the earlier preliminary meta-count status: WSL FLA independently verified candidate 1056/16 at 196,014,881 parameters with memory 9,970,721 (5.09%). Windows full suite: 51 passed, 3 skipped; WSL GPU suite: 7 passed with `TRITON_F32_DEFAULT=ieee`. Full-scale 200M fit/training, data, and tokenizer remain unverified.

## 2026-11-21 (America/Bogota) — Isolated FLA candidate test

- **Measured:** The isolated FLA candidate (width 1056, 16 heads) passed one forward/backward test on an RTX 3050 in WSL with IEEE mode. The first-compilation run took 491.67 seconds.
- Candidate meta-count: 196,014,881 parameters. Full-model fit, sequence length 512, and BF16 remain unverified. No expenditure.

## Sesión de proyecto — 2026-11-22 (America/Bogota)

- Se solicitó avanzar las fases 1 y 2 con subagentes, preparar pruebas BF16 en la GPU local y un pipeline de datos sintéticos exclusivamente local. El trabajo sigue en curso.
- No se midieron resultados en esta sesión; no se descargaron datasets ni hubo gastos.
- Próximo paso: continuar la preparación local de las pruebas BF16 y del pipeline sintético, y registrar resultados cuando se midan.

## 2026-11-22 (America/Bogota) — Cierre de sesión

- **Medido — RTX 3050 local:** smoke FLA BF16 de 32 tokens y 2 pasos completado; reanudación y generación también pasaron. Pico de memoria: 289,464,320 bytes.
- **Medido — recurrencia FLA BF16 en GPU:** 1 prueba pasó contra referencia FP32, con `rtol/atol = 0.05/0.01` para salidas y `0.1/0.02` para gradientes. El estado recurrente se mantiene en FP32. Validado en un solo dispositivo.
- **Medido — pruebas:** suite CPU, 60 pasaron y 6 se omitieron. Una prueba offline del flujo con documentos sintéticos → shards → backward del modelo pasó.
- **Medido — tokenizador local:** revisión fijada `741998…`; se descargaron únicamente seis archivos de tokenizer/configuración. Vocabulario: 49,152 ([referencia HF](https://huggingface.co/HuggingFaceTB/SmolLM-135M/blob/main/tokenizer_config.json)).
- **Prototipo F2 / límites verificados localmente:** JSONL funciona como prototipo, pero aún no implementa mezcla 95:5, mezclado de fuentes, deduplicación, separación por repositorio ni cursor dentro del documento. No está integrado al trainer de producción y no se verificó ajuste GPU de 200M parámetros.
- **Hallazgo verificado en tarjetas HF:** Python-Edu contiene metadatos de blobs SWH; el contenido se obtiene desde Software Heritage. The Stack v2 exige cumplir sus términos, incluido el acuerdo con Software Heritage e INRIA para descargas masivas ([Python-Edu](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/blob/main/README.md), [The Stack v2](https://huggingface.co/datasets/bigcode/the-stack-v2/blob/main/README.md)).
- No se descargaron datasets ni contenido de Python-Edu/Stack; la descarga se limitó a los seis archivos de tokenizer/configuración. Sin costo de RunPod.
- **Pendiente / propuesta:** implementar las reglas de mezcla, deduplicación, separación por repositorio y cursor; integrar el pipeline al trainer de producción y medir el ajuste GPU de 200M. Estos resultados no se presuponen.

## 2026-11-22 (America/Bogota) — Corrección final de verificación

- **Corrección medida:** la suite CPU final quedó en 61 pasaron y 6 se omitieron; esta cifra corrige el conteo previo de 60 pasaron.
- **Medido — flujo offline:** con el tokenizador local fijado en `741998…` (vocabulario 49,152) y datos sintéticos, pasó 1 prueba de JSONL → validar/reanudar → modelo de referencia pequeño con `loss.backward()`.
- **Medido — CLI:** pasaron las pruebas que verifican la detección de corrupción.
- **BF16 — estado:** la primera prueba del kernel BF16 pasó en RTX con modo IEEE. El retest de paridad tras el check más estricto de BF16 nativo sigue en curso; todavía no hay resultado para ese retest.
- **Procedencia:** no se descargó ningún dataset; el snapshot local contiene únicamente seis assets de tokenizer/configuración. La fuente HF citada anteriormente usa una SHA anterior y la revisión más reciente es distinta; no se afirma que coincida exactamente con el snapshot local. Sin gasto pagado.
- **Próximo paso:** terminar el retest de paridad BF16 con el check nativo estricto y registrar su resultado medido.
- **2026-11-22 — Medido:** se repitió la paridad real FLA BF16 con check de soporte nativo y pasó 1 prueba en 143.82 s, con las mismas tolerancias (salidas `rtol/atol = 0.05/0.01`; gradientes `0.1/0.02`); no valida el modelo completo de 196M parámetros ni generó gasto adicional.

## 2026-11-22 (America/Bogota) — Preparación local y búsqueda de datos

- **Autorizado por el usuario:** avanzar localmente con trainer, datos, evaluación y preflight.
- Se delegó la investigación de datasets para SFT y DPO; el trabajo sigue en curso.
- No se descargaron datasets ni se gastó dinero.
- **Próximo paso:** continuar la investigación y la preparación local; registrar hallazgos y verificaciones al completarlos.

## 2026-11-22 (America/Bogota) — Data research handoff

- Created `docs/DATA_RESEARCH.md`, a concise English research handoff for the provisional 196,014,881-parameter Rondo model. Reviewed the linked dataset cards and papers and wrote the handoff; production pipeline integration and dataset-license review remain pending.
- **Recommendations:** stream FineWeb-Edu sample-10BT for English base pretraining; consider FineWeb2 `spa_Latn` if Spanish or multilingual training is in scope. Defer Python-Edu because its HF rows are metadata and code retrieval must follow The Stack v2 file-license and access conditions. Use Smol-SmolTalk as the <1B SFT baseline and UltraFeedback Binarized `train_prefs` for a short, evaluated DPO baseline. Style-specific voice requires original or licensed SFT examples and high-confidence preference pairs.
- Sources are linked inline in `docs/DATA_RESEARCH.md`, including the HF FineWeb-Edu, FineWeb2, SmolLM-Corpus, Smol-SmolTalk, and UltraFeedback cards; The Stack v2 terms; SmolLM2, FineWeb-Edu/FineWeb2, UltraFeedback, DPO and SimPO papers; and TRL SFT/DPO docs.
- No datasets downloaded, no tests run, and no spend incurred. **Next:** main thread to integrate recommendations into the training plan after review.

## 2026-11-22 (America/Bogota) — Hybrid optimizer and scheduler

- **Implemented:** Added `rondo/optim.py` and `tests/test_optim.py`. Parameters are grouped uniquely: Muon for hidden 2D matrices; AdamW for embeddings, memory, norms, heads, and all non-2D parameters. The module provides one checkpoint-compatible hybrid optimizer and a resumable warmup-stable-cosine-decay scheduler.
- **Measured:** Windows Anaconda torch 2.8.0+cpu and WSL torch 2.8.0+cu128 both lack `torch.optim.Muon`. `python -m pytest -p no:cacheprovider tests/test_optim.py -q` passed 4 tests. State roundtrip used a test-only SGD stand-in; native Muon execution was not measured. No compute spend.
- **Decision:** Fail clearly when Muon is unavailable; do not fall back to AdamW. References: [PyTorch 2.8 optimizer docs](https://docs.pytorch.org/docs/2.8/optim.html) and [PyTorch 2.9 Muon docs](https://docs.pytorch.org/docs/2.9/generated/torch.optim.Muon.html).
- **Next:** Trainer can use `build_optimizer(model, muon_lr=..., adamw_lr=...)` and `build_wsd_scheduler(optimizer, total_steps=..., warmup_steps=..., decay_steps=..., min_lr_ratio=...)`. Production requires a PyTorch build exposing `torch.optim.Muon` (documented officially in 2.9) or a separately approved implementation.

## 2026-11-22 (America/Bogota) — Resultado temporal de la sesión

- **Entregables de subagentes:** investigación en `docs/DATA_RESEARCH.md` y traspaso en `HANDOFF_PHASES.md`. Se creó también `docs/COLAB.md`.
- **Implementado:** ventanas de contexto con reanudación dentro del documento; mezclador independiente 95:5, aún sin conectar; y scaffold `train_prepared` de una sola fuente con scheduler WSD, optimizador híbrido sin fallback, límite de pasos por ejecución, metadatos, checkpoints y recorte de gradientes.
- **Disponibilidad:** PyTorch 2.8 no incluye Muon nativo en los entornos locales examinados; el entrenamiento de producción aún no está listo.
- **Medido:** suite local, 93 pruebas pasaron y 7 se omitieron; pruebas CPU enfocadas, 23 pasaron y 1 se omitió.
- **En curso:** prueba GPU del trainer FLA con SGD como sustituto de Muon. Todavía no hay resultado que afirmar.
- No se descargaron datasets ni hubo gastos.
- **Próximo paso:** registrar el resultado de la prueba GPU cuando termine y resolver la disponibilidad de Muon e integración del mezclador antes de producción.

## 2026-11-22 (America/Bogota) — Corrección final

- **Medido:** en WSL local con CUDA, FLA y BF16, pasó 1 prueba en 270.37 s que comparó entrenamiento pequeño con datos preparados sin interrupción frente a ejecución limitada y reanudada. Se usó un monkeypatch de SGD como sustituto de Muon; Muon nativo sigue sin probarse.
- **Medido:** suite CPU completa, 93 pasaron y 7 se omitieron; suite enfocada final, 23 pasaron y 1 se omitió.
- No se probaron el modelo de 200M ni corpus reales. Sin gasto pagado.
- **Próximo paso:** probar Muon nativo y validar el entrenamiento a escala con corpus reales.

## 2026-11-22 (America/Bogota) — Orquestación con subagentes Haiku

- **Nota de proceso:** Luna respondió «bloqueado» al intentar escribir esta entrada; el usuario autorizó que la escriba el orquestador (Claude).
- **Hecho:** se revisaron `HANDOFF.md`, `HANDOFF_PHASES.md` y `BITACORA.md`; se delegaron cinco tareas a subagentes Claude Haiku 5.5 (cuatro con esfuerzo high, una con medium).
- **Medido — mezclador en el trainer:** `scripts/train_prepared.py` acepta `--secondary-manifest` y `--secondary-fraction` (por defecto 0.05, razón 19:1); `rondo/mix.py` admite pesos enteros; el cursor del mezclador se guarda en el checkpoint. En el fixture: 265 tokens primarios y 14 secundarios (94.98% / 5.02%); la reanudación (por tope y por interrupción) coincide con la ejecución sin interrupción; los errores de fracciones inválidas son claros. Pruebas con SGD como sustituto de Muon.
- **Medido — tests de contrato de Fase 1:** `tests/test_phase1_contracts.py`, 8 pruebas CPU (estado token a token, cortes irregulares, sin estado oculto entre llamadas, causalidad en cada posición/corte, GDN distinto por profundidad lógica, gradientes finitos y no nulos en todos los parámetros, cableado de producción con stand-in causal). No revelaron bugs en `rondo/`. No cubren FLA real.
- **Medido — suite CPU:** el orquestador midió 126 pasaron y 7 omitidas en tres corridas seguidas; una corrida previa falló una vez por `PermissionError` transitorio en `os.replace` de `rondo/checkpoint.py` (Windows), no reproducido y sin causa investigada. Tras añadir el script de adquisición, el agente reportó 144 pasaron y 7 omitidas (no repetido por el orquestador).
- **Implementado — adquisición:** `scripts/acquire_data.py` (dry-run por defecto; `--download` explícito; revisión obligatoria como SHA de 40 caracteres; tope obligatorio; split por documento con hash estable; deduplicación exacta; manifiesto de procedencia sin texto crudo) y `docs/DATA_ACQUISITION.md`; 18 pruebas offline.
- **Medido — datos reales (con aprobación explícita del usuario):** se descargaron ~50 MB de `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, revisión `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (punta de `main` el 2026-11-22, obtenida de la API pública de HF; licencia `odc-by` según metadatos de la tarjeta; aplican además los términos de Common Crawl). 10,590 filas leídas, 1 duplicada, 0 inválidas; 10,381 documentos train (49.8 MB) y 207 validación (1.1 MB). Caché HF de 3.4 MB. Sin gasto.
- **Medido — preparación y tokens:** `prepare_data.py` con el tokenizador SmolLM-135M fijado (`741998…`, vocabulario 49,152), 38 s. Train: 10,833,614 tokens, 11 shards, 26,309 ventanas de 512; validación: 237,109 tokens, 1 shard, 573 ventanas. `verify_data.py` verificó manifiesto y shards. Salida en `data/fineweb-edu-50mb-prepared/`. Incidente: el caché `data/hf-home` contiene symlinks de Git Bash que Python de Windows no resuelve; se trabajó con una copia en el scratchpad con hashes coincidentes; el caché no se modificó.
- **Decisiones del usuario:** (1) el estado recurrente de GDN se reinicia por pasada del núcleo (se mantiene lo actual); (2) en modo mezclado el entrenamiento se detiene al agotarse una fuente (se mantiene); (3) actualizar el entorno a PyTorch 2.9 para Muon nativo (agente Haiku en curso, sin resultado al cerrar esta entrada); (4) el primer checkpoint usa solo texto, sin Python-Edu (por licencias/procedencia de The Stack v2 y Software Heritage); el 5% de código queda diferido.
- **Hallazgo pendiente:** el trainer exige BF16 nativo (`require_native_cuda_bf16`) y una T4 de Colab no lo tiene; `docs/COLAB.md` indica detenerse en T4. Para usar T4 haría falta una ruta fp16 con escalado de pérdida (propuesta, no implementada ni medida).
- **No medido:** Muon nativo, GPU/BF16 del modelo de 196M, FLA de producción, entrenamiento con datos reales, Colab. Gasto pagado: USD 0.
- **Próximo paso (propuesta):** añadir precisión fp16 al trainer, preparar el notebook de Colab T4 con compuertas escalonadas y, con el entorno de PyTorch 2.9 verificado, correr paridad FLA y medir el ajuste de 196M.

## 2026-11-22 (America/Bogota) — Entorno PyTorch 2.9, fp16 y notebook Colab T4

- **Medido — entorno WSL nuevo (RTX 3050):** `torch 2.9.1+cu128`, Triton 3.5.1, FLA 0.5.2, Python 3.12.3 en `~/venvs/rondo-torch29`. `torch.optim.Muon` existe y un paso funciona en CPU y CUDA. Tests FLA con `TRITON_F32_DEFAULT=ieee`: 9 pasaron en 172.7 s. No se corrió la suite completa en este entorno (se canceló el agente y su pytest). La primera ronda de Triton falló por falta de `Python.h`; el usuario instaló `python3.12-dev`. `requirements-torch29.txt` guardado. La descarga de torch (900 MB) tomó cerca de 1 hora.
- **Implementado — fp16 para T4:** `--precision {bf16,fp16}` en `scripts/train_prepared.py` (autocast float16 + GradScaler, desescalado antes de recortar, paso saltado ante norma no finita con reintento de la misma ventana y tope de 16 saltos, estado del scaler en el checkpoint). Medido solo en CPU con dobles: 157 pasaron, 8 omitidas. Sin ejecución en GPU. Riesgo conocido: una pérdida no finita en el forward aborta la corrida.
- **Implementado — notebook Colab T4:** `notebooks/rondo_colab_t4.ipynb` (24 celdas, compuertas: GPU, instalación fijada, datos, tests FLA, ajuste de 196M con fp16 y contexto 512, reanudación, tramo corto con checkpoints en Drive, `results.json`), `scripts/package_colab.py` y `docs/COLAB.md` reescrito. Medido: suite 159 pasaron y 8 omitidas (Windows, torch 2.8, medida por el orquestador); empaquetado real de 19.1 MB verificado localmente; el notebook solo se validó por sintaxis. Nunca se ejecutó en Colab.
- **Decisiones del usuario:** estado GDN reiniciado por pasada (se mantiene); parada al agotar una fuente (se mantiene); PyTorch 2.9 para Muon; solo texto en el primer checkpoint; objetivo de integración Colab T4.
- **No medido:** ajuste de 196M en 15 GB, FLA y fp16 en sm75, compatibilidad de ruedas cu128 con el driver de Colab, throughput, pérdida de validación (no existe script de evaluación para el checkpoint FLA). Gasto pagado: USD 0.
- **Próximo paso (propuesta):** `python scripts/package_colab.py`, subir `rondo-llm.zip` a Drive y ejecutar el notebook en T4; registrar `results.json`. Si el modelo no cabe, decidir manualmente un contexto menor o pasar a una GPU con más memoria.

## 2026-11-22 (America/Bogota) — Notebook Colab autocontenido

- **Decisión del usuario:** subir solo el notebook; Colab descarga datos y tokenizador (el proyecto no está en git).
- **Implementado:** `scripts/build_colab_notebook.py` genera `notebooks/rondo_colab_t4.ipynb` (28 celdas, ~102 KB) con el código incrustado (zip determinista de 44,978 bytes, 24 archivos, verificado por sha256 al extraer). Colab descarga el tokenizador SmolLM-135M (revisión `741998…`) y el sample de FineWeb-Edu (revisión `87f09149…`, tope 50 MB, ODC-By 1.0) con `acquire_data.py --download`, prepara y verifica; el resultado se cachea en Drive. `datasets` se fijó a 3.6.0 (versión medida localmente). Se conservan `scripts/package_colab.py` y su test, ya sin uso en el notebook.
- **Medido localmente:** suite 169 pasaron y 8 omitidas (medida por el orquestador tras el cambio, ver cierre de entrada); `prepare_data.py` con los mismos flags reproduce byte a byte el manifiesto y los shards de `data/fineweb-edu-50mb-prepared` (train 10,381 docs / 10,833,614 tokens; validación 207 docs); el tokenizador con solo los 6 archivos carga offline con vocabulario 49,152 (transformers 4.55.2; el notebook fija 5.24.0, no medido).
- **No medido:** todo lo que depende de Colab (arranque T4, instalación y reinicio, descarga real, FLA en sm75, fp16/GradScaler, ajuste de 196M en 15 GB, throughput, reanudación tras desconexión). Gasto: USD 0.
- **Próximo paso:** subir `notebooks/rondo_colab_t4.ipynb` a Colab, elegir T4, ejecutar de arriba abajo (reiniciar sesión tras la instalación y volver a correr secciones 0 y 0b) y registrar `results.json`.

## 2026-12-06 (America/Bogota) — Pipeline para RunPod: entrenamiento, post-entrenamiento y reportes

- **Decisión del usuario:** abandonar Colab T4 y entrenar en RunPod (crédito de USD 13); recrear las etapas de un pipeline de laboratorio a escala mínima (pre-entrenamiento, SFT, DPO corto), con gráficas de loss y pruebas de funcionamiento; enfoque en ciencias; los libros de Camus quedan opcionales hasta que el usuario aporte material con derechos claros.
- **Recomendación (propuesta, no medida):** RTX 4090 de 24 GB (bf16 nativo), Secure Cloud; ~1-2B tokens alcanzables con el crédito; reparto orientativo 85% pre-entrenamiento, 5% SFT, 2% DPO, reserva USD 2. Precios de la GPU de memoria, sin verificar.
- **Datasets (licencias verificadas en las fichas el 2026-12-06):** FineWeb-Edu sample-10BT (ODC-By), Cosmopedia v2 (`HuggingFaceTB/smollm-corpus`, config `cosmopedia-v2`, ODC-By; corrige una cita previa de Apache-2.0 hecha de memoria) como secundario de ciencias (25% por defecto), `HuggingFaceTB/smol-smoltalk` (Apache-2.0) para SFT, `HuggingFaceH4/ultrafeedback_binarized` (MIT) para DPO. Las fichas no declaran los términos de los modelos generadores de los datos sintéticos. Ninguna ficha mostró commit SHA: se fija al descargar. Nada se descargó.
- **Implementado (Terra 6.1 high, tres rondas; su sandbox no ejecuta WSL, las pruebas las corrió el orquestador):** `train_prepared.py` con `--accum-steps`, `--log-file`/`--log-every` (JSONL) y `--eval-every`/`--eval-windows`; `rondo/inference.py`, `rondo/chat.py` (ChatML con ids 1 y 2 verificados), `scripts/evaluate_fla.py`, `scripts/sample.py`, `scripts/plot_training.py`, `scripts/sft.py`, `scripts/dpo.py`, `scripts/acquire_sft.py`, `scripts/prepare_books.py`, `scripts/build_style_sft.py`, `scripts/runpod_pipeline.sh`, `docs/RUNPOD.md`. El orquestador amplió `acquire_data.py` con `--license` y `--synthesize-ids` (Cosmopedia no trae `id`).
- **Hallazgo y corrección (medido):** con el embedding atado y la inicialización por defecto N(0,1), la pérdida inicial era ~946 (esperado ~10.8) y la perplejidad de validación se desbordaba. Se inicializa el embedding con std 0.02 en `rondo/model.py`; tras el cambio la pérdida inicial fue 11.02. `tests/test_integration.py` pasó de 12 a 40 pasos porque el modelo sintético aprende más despacio con esa inicialización.
- **Medido — humo en RTX 3050 (4 GB):** 12 pasos, acumulación 2, bf16: pérdida 11.02 a 8.75, validación 10.37 a 8.59, pico de memoria 4.05 GB; log, evaluación, cuatro gráficas, `summary.json` y muestreo funcionan de punta a punta (el texto muestreado no tiene sentido a 12 pasos). Tokens/s en la 3050 no representativos (~130-220, incluye compilación de Triton).
- **Medido — pruebas:** en WSL con `TRITON_F32_DEFAULT=ieee` y caché HF offline, 195 pasaron y 2 omitidas, más el ajuste de `test_integration` (9 pasaron en el grupo de modelo/integración/fábrica); tests de FLA 8 pasaron (se omiten los de bf16 en la 3050 según el entorno). Sin esa variable, dos tests de FLA fallan por tolerancia. El notebook de Colab se regenera con el Python de WSL (el zip difiere entre zlib de Windows y WSL).
- **No medido / pendiente:** rendimiento en la 4090 (el trainer procesa ventanas de 512 tokens una a una, la acumulación no las apila en un lote: se medirá con la etapa `probe`; si es bajo, apilar ventanas); streaming real de `cosmopedia-v2` con `acquire_data.py`; etapa `anneal` no implementada (el trainer no permite cambiar la mezcla al reanudar ni iniciar desde pesos preentrenados); SFT, DPO y estilo solo con pruebas CPU y modelos diminutos; Camus pendiente de material aportado por el usuario. Gasto: USD 0.
- **Próximo paso (propuesta):** crear el pod, correr `setup`, `verify` y `probe` (~USD 0.20) y decidir tokens según el throughput medido; fijar revisiones de los datasets al descargar.

## 2026-12-06 (America/Bogota) — Repo git local y optimizaciones para la RTX 4090

- **Hecho:** el usuario pidió crear el repo local; `git init` en `main` con `.gitignore` (data/, runs/, tmp/, dist/, `.local-deps/`, `*.pt`, caches). Cuatro Terra 6.1 high trabajaron en paralelo en worktrees (`opt/trainer`, `opt/model`, `opt/pipeline`, `opt/posttrain`); su sandbox no puede escribir en el git compartido ni ejecutar WSL, así que el orquestador hizo los commits y corrió las pruebas. Fusión sin conflictos de texto; las ramas y worktrees se eliminaron.
- **Implementado:** `--micro-batch` con relleno a la derecha e `ignore_index`, pérdida normalizada por tokens del grupo, TF32, sin `.item()` por micro-paso, `--compile` opcional (trainer); AdamW fusionado en CUDA (el modelo ya usaba `scaled_dot_product_attention` y la memoria ya estaba vectorizada); micro-lotes en SFT/DPO; `probe` que barre tamaños de lote, etapa `all`, `AUTO_STOP` (usa `runpodctl` de memoria, no verificado) y `MAX_HOURS` en el pipeline.
- **Conflicto semántico corregido:** el carril del pipeline quitó `TRITON_F32_DEFAULT`, pero el trainer exige que esté definido y lo graba en el checkpoint; el pipeline exporta `tf32` por defecto y `verify` usa `ieee`.
- **Medido (RTX 3050, bf16):** micro-lote 4 con acumulación 2: pérdida 11.01 a 9.15, validación 10.35 a 9.01, pico 7 GB. Rellenar siempre a 512 en CUDA subió los tokens/s válidos de ~80-120 a ~130-185 (~1.4x) frente a longitudes variables; la 3050 no es representativa de la 4090. En CUDA el trainer rellena ahora a la longitud de contexto.
- **Medido — pruebas:** 224 pasaron y 2 omitidas (nbformat y tokenizador en la caché), con una prueba fallida por fixture duplicada en `test_micro_batch` ya corregida (18 pasaron en el grupo afectado).
- **No medido:** rendimiento y mejor tamaño de lote en la 4090 (lo mide `probe`), validez numérica de `tf32` para entrenar, `--compile` con FLA, `AUTO_STOP`, descarga real de Cosmopedia. Gasto: USD 0.
- **Próximo paso (propuesta):** pod con 4090, `setup`, `verify`, `probe` y decidir `TOKENS_TARGET` con el throughput medido.

## 2026-12-14 (America/Bogota) — Diagnóstico de Rondo y piloto en español

Sesión iniciada el 13 de diciembre en Bogotá.

- **Modelo original.** En `runs/pod-results/export/`, `pretrain.pt`, `train.jsonl` y `logs/train.log` registran 196.014.881 parámetros únicos y 675.286.560 tokens. El entrenamiento se detuvo al agotarse Cosmopedia (`source_exhausted`, paso 26.381 de 27.899). La evaluación de `eval.json` dio una perplejidad de 45,37 en 2.000 ventanas de FineWeb-Edu.
- **Medición local.** Con tres pasadas, `scripts/compare_loops.py` midió 3,063 bits por byte en español y 1,405 en inglés sobre 1.000 oraciones por idioma de UD PUD r2.17. En español, la pérdida media por token (NLL) fue 6,26082. Reducir a una pasada la elevó en 0,50337 y desactivar la memoria en 0,00466 (IC pareado del 95 % de +0,00294 a +0,00633). En 573 ventanas de FineWeb-Edu, la perplejidad pasó de 45,78 a 46,07 sin memoria. Estas pruebas modifican la inferencia y dejan abierta la comparación de entrenamientos desde cero.
- **Decisiones y diseño.** Tras comparar Qwen4-compat, Gemma 4 y DeepESP, el usuario eligió mantener SmolLM (49.152 IDs), conservar el modelo original y entrenar desde cero una variante sin tabla de n-gramas. Se incorporaron el balance de ramas según pasada y presupuesto, la mezcla tardía de profundidades dentro de cada actualización y la planificación por ventanas completas. Con FLA 0.5.2 en dispositivo `meta`, los recuentos de `configs/rondo-es-*.json` fueron 21.801.776 para el piloto, 195.879.104 para la variante principal y 499.938.896 para la alternativa en estudio.
- **Muestras locales.** Se prepararon [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) (`spa_Latn`, 959 documentos de entrenamiento y 24 de validación), [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.es`, 324 y 5), [ALIA SFT](https://huggingface.co/datasets/BSC-LT/ALIA-2606-SFT) (512 ejemplos) y [ALIA DPO](https://huggingface.co/datasets/BSC-LT/ALIA-2606-DPO-helpfulness) (256 pares). PyArrow 23.0.1, aislado en `tmp/`, resolvió el fallo de la versión 19.0.0.
- **Papers consultados.** [arXiv 2610.12582](https://arxiv.org/abs/2610.12582), [2611.19446](https://arxiv.org/abs/2611.19446), [2604.21106](https://arxiv.org/abs/2604.21106) y [2612.01267](https://arxiv.org/abs/2612.01267).
- **Piloto de 21,8 M.** Se completaron 15 corridas en la RTX 3050, con cinco variantes, tres semillas y 180.437 tokens por corrida. El modelo de tres pasadas fijas obtuvo la menor NLL media tanto en web (5,94368) como en Wikipedia (6,06891). El balance de ramas no mostró una mejora consistente.
- **Selección final de muestras.** Tras retirar 49 documentos, quedaron 680 fragmentos web para entrenamiento y 155 para validación, y 244 de Wikipedia para entrenamiento y 50 para validación. No se detectaron coincidencias literales de 13 palabras con las pruebas o la validación de entrenamiento. Este control no descarta toda contaminación. Ante una discrepancia de pretokenización en Windows, se repitió el filtrado de chat en Linux. En `data/rondo-es-chat/` quedaron 512 ejemplos de ALIA SFT (460 de entrenamiento y 52 de validación) y 256 pares de ALIA DPO (230 y 26), sin preguntas compartidas entre particiones.
- **Cierre.** A petición del usuario se detuvo la evaluación tras seleccionar y comprobar las muestras. No se entrenó una segunda serie, ni se ejecutaron nuevos entrenamientos SFT, DPO o de los modelos de 196 M y 500 M. Gasto en nube de esta sesión de USD 0. Si se retoma el proyecto, el siguiente paso sería comparar las variantes con las muestras filtradas.

## 2026-12-16 (America/Bogota) — Modos de loop de Inkling 2 Mini y Kimi AttnRes

Entrada escrita por Claude (Opus 5.5), porque Luna no estaba disponible.

- **Revisión.** Se integraron en el commit 13cc887 los cambios sin commit de Astra: variante en español, memoria opcional, profundidad variable y balance de ramas. La suite pasó con 248 pruebas, tras regenerar el notebook.
- **Fuentes.** El [anuncio de Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) y su [ficha](https://thinkingmachines.ai/model-card/inkling-2-mini/) describen dos ideas:
  - *Attention residuals*: cada capa mezcla, con pesos que aprende, las salidas de los bloques anteriores.
  - Un mensaje entre pasadas, regulado por una compuerta que empieza cerrada.

  La especificación exacta se tomó del paper de Kimi, [Attention Residuals, arXiv 2603.15031](https://arxiv.org/abs/2603.15031), ecuaciones 2 a 6 y figura 2. Las fórmulas de la compuerta de Inkling no son oficiales: provienen de [un blog secundario](https://mlx.systems/blog/inkling-2-mini-notes).
- **Implementación (commit 0e4b6a0).** Se añadió `loop_mode` a `RondoLM` y a la factory, con tres valores:
  - `add`: el Rondo original.
  - `message`: cada pasada parte del prelude y suma γ⊙(update del núcleo en la pasada anterior), con γ por canal iniciado en cero.
  - `attnres`: Block AttnRes. Los bloques son el embedding, el prelude, cada pasada del núcleo y la coda. Hay un pseudo-query por subcapa y por pasada, iniciado en cero, y la mezcla se hace en FP32.

  Con las compuertas cerradas, solo la última recibe gradiente hasta que se abre, igual que en Inkling.
- **Medido.** Piloto de 21,8M parámetros en la RTX 3050, con 3 pasadas fijas, 1,2M tokens de `data/rondo-es-pilot` (80 % web, 20 % wiki), 348 pasos y semillas 0 a 2. Se compararon las NLL pareadas a 3 pasadas contra `add` en la validación completa (36,6k tokens web y 25,7k wiki). Los resultados están en `docs/results/loop-modes-pilot.json`.
  - `attnres`, web: −0,018, −0,017 y −0,012 nats. El IC del 95 % excluye el 0 en las tres semillas.
  - `attnres`, wiki: −0,026, −0,010 y −0,004. Los IC incluyen el 0.
  - `attnres` evalúa a unos 22k tok/s, frente a unos 29k de `add`.
  - `message`, web: −0,001, +0,008 y +0,007. Wiki: −0,010, +0,007 y +0,017. Las compuertas solo llegaron a |γ| ≈ 0,005, así que a esta escala funciona casi como una sola pasada.
- **Decisión.** `attnres` cumple la regla de `docs/PROTOCOLO_BUCLES.md`: al menos 0,01 nats en web, las tres semillas a favor y wiki sin empeorar. No se adopta todavía `message`. Una compuerta iniciada en cero necesita mucho más entrenamiento, o una inicialización o tasa de aprendizaje propias.
- **No medido.** Escala de 196M, presupuestos de más tokens, combinar `attnres` con profundidad mixta, efecto en SFT y DPO, y tiempo real de entrenamiento con condiciones de GPU controladas. Gasto en nube: USD 0.
- **Próximo paso (propuesta).** Repetir `attnres` contra `add` con 5 a 10M tokens o con el modelo de 196M antes de usarlo en una corrida grande.
- **Adopción (mismo día).** `loop_mode: "attnres"` pasa a ser el modo de `configs/rondo-es-{pilot,196m,500m}.json`, con `loop_balance: false`. La variante por defecto de `train_spanish` y `rondo_es.sh` cambia a `x3`, porque `balanced` no está definido para `attnres`. `configs/rondo-fla-200m.json` queda intacto, porque corresponde al checkpoint ya entrenado.
- **Optimización de memoria.** La primera versión apilaba en FP32 todos los bloques en cada una de las 33 lecturas. Ahora las claves `unit_rms` se calculan una vez por bloque y la suma ponderada no apila. Al volver a puntuar los 9 checkpoints del piloto, las diferencias contra `add` coinciden hasta unos 1e-4 nats.
- **Medido, tamaño del Rondo propuesto (196M, `attnres`, sin n-gramas).**
  - 195.940.544 parámetros únicos: 50.331.648 de embedding atado y 145.608.896 de backbone. `attnres` añade 67.584 (66 × ancho).
  - Desenrollando las 3 pasadas equivale a 341.480.832 parámetros de cómputo.
  - El estado de AdamW se estima en 1,46 GiB.
  - RTX 3050 Laptop (4 GiB), batch 2 × 511, bf16, forward + backward (`scripts/measure_loop_modes.py`): `add` usa 3,03 GiB de pico y alcanza 3.902 tok/s. `attnres` usa 3,36 GiB y 2.943 tok/s, un 25 % más lento. La versión sin optimizar usaba 4,61 GiB y 273 tok/s.

## 2026-12-17 (America/Bogota) - Verificación de JEPA y encaje en Rondo

- **Revisión.** Se consultaron las seis referencias de `tmp/jepa/nota.md` y sus recursos asociados. El [informe](docs/JEPA_RONDO.md) compara alternativas para el núcleo recurrente y describe cómo evaluarlas en español.
- **Resultados publicados.** En GSM8K, la tabla 3 de [StepJEPA v3](https://arxiv.org/abs/2611.40377v3) registra 9,9 evaluaciones del modelo frente a 31,3 con CoT. La precisión fue del 45,4 % y el 48,5 %, respectivamente. La [versión 3 de JEPA-Reasoner](https://arxiv.org/abs/2512.19171v3) añade a Woodruff a la lista de autores.
- **Verificación de pesos.** La [ficha de Platonic JEPA Wiki BERT-L](https://huggingface.co/galilai-group/platonic-jepa-wiki-bert-l) anuncia 335 M. La suma de las dimensiones multiplicadas de cada tensor de la cabecera de Safetensors dio 334.092.288 parámetros, en coincidencia con la [API](https://huggingface.co/api/models/galilai-group/platonic-jepa-wiki-bert-l).
- **Propuesta y siguiente paso.** Comparar en SFT la pérdida auxiliar JEPA con un control de peso cero, partiendo de los checkpoints del piloto de 21,8 M con `attnres` y tres pasadas, semillas 0 a 2. Usar trazas sintéticas verificadas e intercambiar estados entre problemas para comprobar si afectan la respuesta. No se ejecutaron entrenamientos ni se midió el rendimiento de esta propuesta. Gasto en nube de la sesión de USD 0.

## 2026-12-17 (America/Bogota) - Revisión de arquitectura y datos de Rondo-ES

- **Trabajo y fuentes.** El [informe](docs/REVISION_ARQUITECTURA_DATOS.md) contrasta el código, las configuraciones y los pilotos con la literatura sobre [Attention Residuals](https://arxiv.org/abs/2603.15031) y [escalado](https://arxiv.org/abs/2203.15556), las fichas de los corpus y los registros de RunPod. En [ALIA DPO helpfulness](https://huggingface.co/datasets/BSC-LT/ALIA-2606-DPO-helpfulness) aparecen dos recuentos distintos, 52.081 y 40.786. Hay que contar los pares utilizables en la revisión que se descargue.
- **Verificación de datos existentes.** En las 1.000 frases de PUD español se contaron 20.507 palabras separadas por espacios en blanco. Los [recuentos de tokens](docs/results/tokenizers.json) equivalen a 2,069 tokens por palabra con SmolLM y 1,215 con DeepESP. En inglés el orden se invierte (1,302 y 1,825). El entrenamiento anterior en inglés registró 675.286.560 tokens en 28.409,16 s, unos 23.770 tokens/s de media según `runs/pod-results/export/RESUMEN.md`. La prueba corta con microlote 16 registró 19.903 tokens/s en `probe-summary.json`.
- **Propuesta y estimación.** Mantener SmolLM, contexto 512 y tres pasadas para la referencia. Preparar 400 M de tokens, 80 % de [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) en español y 20 % de [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) en español. Aplicar la relación de velocidades de la RTX 3050 (2.943/3.902) a ambas referencias de la 4090 da entre 6,20 y 7,40 h, sin gastos de tiempo adicionales. Falta medir Rondo-ES en la 4090. Para SFT se proponen 5.000 ejemplos con ALIA, GSM8K traducido y seguridad. El DPO opcional usaría 1.000 pares de ALIA de utilidad y seguridad.
- **Siguiente paso.** Repetir la comparación de AttnRes y suma residual a igual número de tokens y por separado a igual tiempo, contrastar profundidades A/B según el [protocolo](docs/PROTOCOLO_BUCLES.md) y comparar DeepESP en bits por byte. Sin cambios de código, entrenamientos ni mediciones en GPU. Gasto en nube de esta sesión de USD 0.

## 2026-12-17 (America/Bogota) - Mezcla de preentrenamiento de cinco fuentes

Entrada escrita por Claude (Opus 5.5), porque Luna no estaba disponible.

- **Decisión de Felipe.** Proyecto personal: se usan datasets de Hugging Face sin filtrar por licencia. Mezcla adoptada por tokens objetivo: web (FineWeb2-HQ) 45 %, edu (Latam-GPT FineWeb2 español Edu, `int_score >= 3`) 20 %, wiki 15 %, books (BDH-Books, español, sin OCR dañado) 10 % y en (FineWeb-Edu `sample/10BT`) 10 %. Las descargas se hacen en el pod, no en la PC local.
- **Esquemas verificados.** Se leyeron metadatos Parquet y una fila de cada fuente nueva, sin descargar archivos completos. Latam-GPT Edu `afd967ae`, 256 archivos `data/train-*` con `int_score` de 0 a 5. BDH-Books `3f15c52d`, 70 archivos `bdh_N_metadata.parquet` con `complete_text`, `Lengua de publicación` y `Tipo de documento`, sin columna de calidad OCR (incluye partituras). FineWeb-Edu `87f09149`, ODC-By, 14 archivos en `sample/10BT/`.
- **Código.** `rondo/mix.py` mezcla N fuentes con nombre (con dos fuentes conserva exactamente el algoritmo, el reporte y los checkpoints previos; para N > 2 la cota de error es peso máximo × máx(ventana/peso)). `train_prepared.py` acepta `mix_sources`. `train_spanish.py` reemplaza `--wiki-fraction` por `--mix` (por defecto la mezcla de cinco fuentes; `--mix web=80 wiki=20` reproduce el plan anterior). La adquisición agrega las etapas `edu`, `books` y `en`, y cada fuente omite textos ya adquiridos por las otras, porque FineWeb2-HQ y Latam-GPT Edu derivan de FineWeb2. `prepare_spanish.py`, `rondo_es.sh` (`MIX`, nuevas etapas, `eval` de todas las fuentes) y [RONDO_ES](docs/RONDO_ES.md) quedaron actualizados.
- **Ejecutores.** Codex Terra (high) se bloqueó la primera vez por falta de red y de Python en su sandbox. En la segunda ronda escribió la adquisición con el nombre de columna corrupto (`Lengua de publicaciÃ³n`), que habría descartado todos los libros. Claude corrigió eso y escribió la mezcla, la integración y las pruebas.
- **Verificación.** Suite en WSL: 265 pasan, 2 omitidas. Pruebas nuevas: mezcla de cinco fuentes dentro de la cota y reanudable, entrenamiento de tres fuentes igual al plan y reanudable bit a bit, `--mix`, filtros de edu, libros e inglés, y omisión de duplicados entre fuentes. No se descargaron datos ni se entrenó. Gasto en nube: USD 0.
- **Siguiente paso.** En el pod: descargar las cinco fuentes con topes para 400 M de tokens, preparar, revisar `plan` (`target_met`, `by_source`) y una muestra de 100 libros para calibrar el filtro OCR antes de entrenar.

## 2026-12-17 (America/Bogota) - Post-entrenamiento: DPO, evaluación por etapa, SFT con trazas y GRPO

Entrada escrita por Claude (Opus 5.5), porque Luna no estaba disponible.

- **Diagnóstico (medido en `runs/pod-results/`).** El post-entrenamiento anterior no mejoró entre etapas. DPO usaba solo AdamW a 5e-7: en 250 pasos la pérdida fue de 0,693 a 0,674, el margen 0,05 y la precisión de preferencia 0,61, y a temperatura 0 SFT y DPO respondían casi igual. SFT cambió el formato, pero no los hechos, que dependen del modelo base. No había evaluación común entre etapas.
- **Implementado (Astra 6.3 medium; Claude revisó el diff).**
  - DPO por defecto con AdamW 5e-6 y 10 pasos de calentamiento (`DPO_LR`, `DPO_WARMUP`). Es una hipótesis a calibrar en el piloto.
  - `scripts/eval_stages.py` compara base, SFT, SFT con trazas, DPO y GRPO con 16 preguntas fijas de respuesta numérica, NLL de chat, repetición de 4-gramas, longitud y salidas anónimas para comparación a ciegas.
  - `sample_tokens` admite penalización de repetición opcional (apagada por defecto).
  - `scripts/build_reasoning_sft.py` genera problemas en español de 1 a 6 operaciones con traza exacta y `Respuesta: N`, con familias distintas en train, validación y prueba (máximo observado 212 tokens).
  - Etapa opcional `gsm-es` ([ericrisco/gsm8k-translated-spanish](https://huggingface.co/datasets/ericrisco/gsm8k-translated-spanish) `7fd35422`). MGSM español queda reservado para evaluación.
  - `scripts/grpo.py` usa recompensa verificable (acierto + 0,05 por formato − 0,1 por truncado), 8 muestras por pregunta, ventaja normalizada por grupo, recorte de 0,2 y KL k3 contra el SFT con trazas congelado (β 0,04).
  - Etapas `reasoning-data`, `sft-reasoning`, `grpo` y `eval-stages` en `rondo_es.sh`, documentadas en [RONDO_ES](docs/RONDO_ES.md).
- **Verificación.** Suite en WSL: 274 pasan, 2 omitidas. Astra no pudo hacer commit por permisos de `.git`. No se entrenó ni se descargaron datos. Gasto en nube: USD 0.
- **Limitaciones.** GRPO genera sin caché KV, una muestra a la vez: estimado de 25 a 100 min para 100 grupos en la 4090, sin medir. Las filas de `gsm-es` no traen el campo `answer` entero que GRPO necesita, así que por ahora GRPO usa solo las trazas sintéticas.
- **Siguiente paso.** En el piloto de 21,8 M: barrer la tasa de DPO (5e-7, 2e-6, 5e-6) y probar SFT con trazas más GRPO, midiendo con `eval-stages` antes de usar la 4090.

## 2026-12-17 (America/Bogota) - Piloto de post-entrenamiento en 21,8M y correcciones antes del pod

Entrada escrita por Claude (Opus 5.5), porque Luna no estaba disponible.

- **Ronda 1 (medida, RTX 3050 local, checkpoint attnres de 21,8M de `runs/loop-modes`).** Cadena completa sin errores: SFT general 132 s (val 4,43), trazas 5 s, SFT con trazas 322 s (val 1,16 a 0,59), DPO con 5e-7, 2e-6 y 5e-6 (3 épocas sobre 230 pares, unos 210 s cada uno), GRPO de 40 pasos en 1.446 s y evaluación de 7 checkpoints en 1.305 s.
  - **DPO.** La pérdida de entrenamiento bajó más con tasas mayores (0,680; 0,622; 0,545), pero en 26 pares de validación la precisión fue 0,54, 0,46 y 0,42. Es memorización o ruido, no una mejora. DPO sigue siendo opcional.
  - **Exactitud.** Fue 0 en las 16 preguntas para todas las etapas.
  - **Fallos encontrados.** (1) Las trazas usaban solo múltiplos de 10 y el modelo respondía «87 viajeros» como «870 - 160». (2) Faltaban expresiones del tipo «Calcula» y multiplicaciones. (3) Olvido: la NLL del chat general subió de 4,84 a 8,43 tras el SFT con trazas. (4) GRPO era muy lento al generar las respuestas una a una.
- **Correcciones.**
  - El generador usa números arbitrarios, productos, 30 % de expresiones directas con precedencia y la instrucción de formato en la mitad de las preguntas, que se excluye al comparar con la evaluación fija.
  - `sft-reasoning` repasa también `sft.jsonl` general.
  - GRPO genera las 8 respuestas en un solo lote.
  - **Fallo nuevo detectado en la ronda 2 que habría roto GRPO en el pod.** FLA cambia a `fused_recurrent`, que no tiene backward, con entradas de 64 tokens o menos en modo eval, y GRPO entrena en modo eval. `rondo/fla_gdn.py` ahora fuerza `chunk` cuando hay gradientes. Prueba de GPU añadida.
- **Ronda 2 (medida).** SFT con trazas y repaso 320 s (val 1,72 a 1,07, en un conjunto más difícil). GRPO 353 s, unas 4 veces más rápido, con más grupos con señal (zero_variance 0,1 a 0,5 frente a 0,4 a 0,8). Evaluación 565 s.
  - **Olvido corregido.** La NLL del chat fue 4,819 frente a 4,835 del SFT, cuando antes subía a 8,43.
  - **Repetición.** Con temperatura 0,8 bajó de 0,62 a 0,06–0,12, y las respuestas son cortas y con formato.
  - **Exactitud.** Sigue en 0: el modelo de 21,8M no sabe aritmética. Valida la cadena, no la capacidad.
- **Verificación.** Suite en WSL con GPU: 274 pasan, más la prueba nueva de FLA. Notebook regenerado. Nada descargado y gasto en nube USD 0.
- **Siguiente paso.** En el pod, correr el pre de 196M y luego sft, reasoning-data, sft-reasoning, grpo y eval-stages. Dejar DPO como rama opcional.

## 2026-12-18 (America/Bogota) - Datasets en inglés para pre, post y benchmarks

Entrada escrita por Claude (Opus 5.5), porque Luna no estaba disponible.

- **Contexto.** Felipe evalúa pasar la corrida de 1B tokens al inglés, porque los benchmarks estándar están en inglés. Se delegó la búsqueda a Astra 6.3 medium. El informe está en [DATOS_INGLES](docs/DATOS_INGLES.md); Claude lo revisó.
- **Propuesta (sin medir).**
  - **Pre de 1B tokens:** FineWeb-Edu dedup de smollm-corpus 45 %, DCLM 25 %, Cosmopedia v2 15 %, Wikipedia en inglés 10 % y FineMath 4+ 5 %. Se apoya en SmolLM2 (tabla 1: FineWeb-Edu favorece ARC y MMLU, DCLM favorece HellaSwag).
  - **SFT:** 8.000 chats de smol-smoltalk y everyday-conversations.
  - **DPO:** 2.000 pares de UltraFeedback con margen de puntuación de 2 o más.
  - **Trazas y GRPO:** GSM8K train más el generador traducido al inglés.
  - **Benchmarks:** 10 tareas en submuestras, con unos 24 min estimados para dos checkpoints.
- **Datos citados.** La corrida anterior usó 506M tokens de FineWeb-Edu y 169M de Cosmopedia, a 23.770 tok/s. Referencias publicadas: Pythia-160M tiene HellaSwag 29,9 y PIQA 62,0; SmolLM2-135M, HellaSwag 42,1.
- **Riesgos.**
  - En muestras de 5 filas, pocos chats de smol-smoltalk caben en 512 tokens con dos intercambios.
  - Ninguno de los 3 pares de UltraFeedback que cabían tenía margen de 2 o más.
  - Las tasas reales de aceptación se medirán en el pod.
- **Sin cambios de código.** Se listan 7 áreas por tocar. Nada descargado y gasto en nube USD 0.
- **Siguiente paso.** Que Felipe decida inglés o español para el 1B. Si es inglés, implementar el perfil inglés.

## 2026-12-18 (America/Bogota) - Perfil inglés para la corrida de 1B tokens

Entrada escrita por Luna.

- **Decisión.** Felipe eligió inglés para la corrida de 1B tokens. La receta de [RONDO_EN](docs/RONDO_EN.md) se activa con `PROFILE=en` en `scripts/rondo_es.sh`. El español sigue siendo el perfil predeterminado.
- **Implementación.** El pre limita el número de lotes para respetar el tope de 1B tokens. La mezcla prevista es 45 % FineWeb-Edu dedup, 25 % DCLM, 15 % Cosmopedia v2, 10 % Wikipedia en inglés y 5 % FineMath 4+. Se añadieron trazas en inglés, un panel interno y diez tareas de evaluación.
- **Objetivos pendientes de medir.** Se buscan 8.000 conversaciones de entrenamiento con al menos un intercambio completo y 2.000 pares de UltraFeedback. A partir de las muestras de [DATOS_INGLES](docs/DATOS_INGLES.md), se fijó el margen mínimo de DPO en 1 punto. Ninguno de los pares de la muestra que cabían en 512 tokens alcanzaba los 2 puntos propuestos inicialmente.
- **Fuentes verificadas.** Se confirmaron las rutas de las nueve fuentes de pre y post mediante `HfApi.list_repo_files` con las revisiones fijadas, sin descargar shards.
- **Verificación local.** En Windows con Python 3.12 y Torch en CPU, `python -m pytest -q tests --basetemp=tmp/pytest-codex` dio `280 passed, 11 skipped in 56.07s`. Pasaron `bash -n` y `git diff --check`. Se regeneró el notebook de Colab. Con el tokenizador SmolLM y semilla 0 se generaron en `tmp` 2.508 trazas sintéticas (2.000/200/200 para entrenamiento, validación y prueba, más 100/8 para GRPO). El máximo observado fue de 188 tokens.
- **Entrega.** Sin ejecución en el pod ni gastos de nube. Los cambios quedaron sin commit por falta de permiso para crear `.git/index.lock`.
- **Siguiente paso.** Medir en el pod la aceptación de cada fuente, comprobar el plan de lotes con los tokens disponibles y medir los tiempos de entrenamiento y evaluación.

## 2026-12-18 (America/Bogota) - Orca-Math en el perfil inglés

Entrada escrita por Luna.

- **Decisión.** En [la receta inglesa](docs/RONDO_EN.md), ejecutar `orca-en` después de `sft-data` y `gsm-en` para excluir preguntas ya adquiridas. Se excluye también el panel. Se aceptan chats de hasta 400 tokens cuya respuesta entera final aparezca como resultado de una igualdad en la traza.
- **Fuente y muestra.** En las filas 0 a 5 del visor de [Orca-Math](https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k), el extractor rechazó la primera y la última y devolvió 45, 804, 56 y 24 en las demás. La prosa carece de una clave independiente que permita comprobar la respuesta. La revisión fijada es `29255d1770cc4eac66e5e7fa378cba542c026350`.
- **Plan de SFT.** Si existe Orca, se añade a la mezcla y su reserva se incorpora a la validación. Con 2.000 trazas sintéticas, 8.000 chats, 2.000 ejemplos de GSM8K y 25.000 de Orca, una época admite 12.333 pasos completos de tres filas. Es una estimación sin entrenamiento.
- **GRPO.** Se mezclan preguntas con respuesta entera y se conserva la validación propia. En una simulación con Python 3.10 y semilla 0, las 100 sintéticas ocupaban el inicio de un conjunto de 27.100 filas antes de barajar. Ninguna quedó en los primeros 100 grupos. Con 196M parámetros, muchos grupos de GSM8K y Orca podrían dar recompensas constantes y dejar al modelo sin señal de aprendizaje.
- **Verificación local.** Con `HF_HOME=tmp/hf` y la caché de pytest en `tmp`, `python -m pytest -q tests --basetemp=tmp/pytest-codex` dio `294 passed, 10 skipped in 62.83s (0:01:02)`. Pasaron `bash -n` y `git diff --check`. Dos generaciones consecutivas del notebook de Colab produjeron archivos idénticos.
- **Siguiente paso.** Revisar a mano 50 filas en el pod antes de entrenar y medir cuántos grupos de cada fuente aportan gradiente.

## 2026-12-18 (America/Bogota) - Trazas destiladas y ajuste del pool de GRPO

Entrada escrita por Claude (Opus 5.5).

- **Investigación (Terra 6.1 high).** Informe en [TRAZAS_DESTILADAS](docs/TRAZAS_DESTILADAS.md), copiado desde `rondo-investigacion`.
  - Las trazas de R1, QwQ y Gemini (OpenThoughts, OpenR1, OpenMathReasoning) son de 1.000 a 18.000 tokens estimados; no caben en 512.
  - Las cortas útiles son Orca-Math, MetaMathQA y NuminaMath-CoT en su parte escolar.
  - No se encontraron datasets públicos verificables con salidas de Fable o Astra.
  - Longitudes estimadas con 5 filas, sin medir con el tokenizador.
- **Orca-Math en el perfil inglés.** Claude implementó la adquisición; Astra 6.3 medium completó la receta, las pruebas y la documentación.
  - El entero final se acepta solo si la traza lo calcula (`= N`). No hay clave independiente: hay que revisar 50 filas a mano en el pod.
- **Corrección de Claude.** El pool de GRPO limita GSM8K y Orca a `GRPO_STEPS / 4` filas cada uno. Sin tope, la baraja uniforme de 27.100 preguntas eligió 0 sintéticas en 100 grupos, y las sintéticas son las que dan señal a 196M.
- **Verificación.** Suite en WSL: 302 pasan, 2 omitidas. Nada descargado y USD 0.

## 2026-12-18 (America/Bogota) - Orquestador del pod en un solo tmux

Entrada escrita por Claude (Opus 5.5).

- `scripts/pod_en.sh` encadena setup, una prueba de humo y la corrida completa de 1B en inglés.
  - La prueba de humo busca el microlote (OOM salta al siguiente) y proyecta las horas desde los tok/s medidos.
  - Hay un tope de horas y de disco antes de la corrida completa.
  - Cada etapa tiene log y marca `.done`, así que se puede reanudar.
  - Al final genera `orca-review.md` con 50 filas y un export.
- `scripts/pod_en_tmux.sh` abre la sesión `rondo`, con la salida en vivo y la GPU, el disco y la RAM.
- **Error encontrado por la prueba nueva:** con `all`, el `TARGET` de 4M de la prueba de humo pasaba a la corrida completa. Ahora se usa `FULL_TARGET`.
- **Verificación.** `tests/test_pod_en.py` con una receta falsa (sondeo con OOM, salto de etapas hechas, reanudación del entrenamiento, rechazo por horas). Nada se ejecutó en GPU real; la prueba de humo del pod es la primera ejecución con datos reales.

## 2026-12-18 (America/Bogota) - Corrida inglesa en RunPod: prueba de humo y arranque del preentrenamiento

Entrada escrita por Claude (Opus 5.5); Luna no estaba disponible.

- **Pod.**
  - Hardware: 1 RTX 4090 Secure, 250 GB de disco, 64 CPU, torch 2.9.1+cu130 preinstalado.
  - Repo copiado por SSH con `git bundle`; todo corre en la sesión tmux `rondo`.
- **Medido en la prueba de humo.**
  - Lote 16 con acumulación 4 (el de 32 da OOM).
  - Velocidad: 21.243 tok/s con 22,1 GB de pico.
  - Aceptación en los datos de post-entrenamiento:
    - SFT: 215 de 748
    - DPO: 110 de 307
    - GSM8K: 220 de 220
    - Orca: 550 de 2.120 (1.176 sin entero fiable)
- **Errores corregidos** (commit 71c53be):
  - El resultado del entrenamiento contenía una `Fraction` que no se podía serializar a JSON.
  - La shell interactiva de RunPod define `HF_HOME=/workspace/.cache/huggingface`, otra caché sin el tokenizer. Ahora `pod_en.sh` fija `HF_HOME`.
- **Datos completos.**
  - Descarga de las 5 fuentes en unos 16 min y tokenización en 47 min, con 1,25 GB de texto solo de edu-en.
  - Con un 20 % de relleno y la mezcla 45/25/15/10/5, el máximo alcanzable fue 936M tokens, no 1B.
  - Decisión: `FULL_TARGET=936000000`, aceptada por Felipe. Son 35.829 pasos.
- **Estado.** El preentrenamiento arrancó a las 04:01 UTC del 19/12, con una proyección de unas 12–13 h.
- **Pendiente.**
  - Hugging Face avisó de throttling anónimo; no se inició sesión.
  - Revisar a mano `orca-review.md`.
  - Bajar el export antes de detener el pod.
  - Más adelante, subir el `TARGET` por defecto del perfil o adquirir más datos para llegar a 1B real.

## 2026-12-19 (America/Bogota) - Corrida inglesa completa: resultados del pre y del post-entrenamiento

Entrada escrita por Claude (Opus 5.5); Luna no estaba disponible.

- **Ejecución (medida).**
  - La cadena `pod_en.sh all` terminó sin errores el 19/12 a las 22:33 UTC, tras unas 20 h de pod con 1 RTX 4090.
  - Costo aproximado: unos 19 USD a 0,93 USD/h.
  - Duración por etapa:

    | Etapa | Duración |
    |---|---|
    | Pre | 14 h 05 min |
    | SFT | 30 min |
    | SFT con trazas | 2 h 56 min |
    | GRPO | 9 min |
    | DPO | 9 min |
    | Evaluación por etapas | 6 min |

- **Preentrenamiento (medido).**
  - 35.829 pasos y 935.996.224 tokens, con 0 lotes saltados.
  - Mezcla real 45/25/15/10/5, con una desviación de 221 tokens.
  - Velocidad de 18.200 tok/s.
  - La loss pasó de 6,80 a 3,95 al 10 % y se quedó entre 3,7 y 4,0 durante la fase estable del WSD. En la caída final bajó a 3,39.
- **Perplejidad del base con 3 loops (medida).**
  - Por fuente: cosmo 14,1, math 14,2, wiki-en 25,3, edu-en 31,8 y dclm 39,7.
  - En cosmo, con 1 y 2 loops, da 45,6 y 20,8: los loops aportan mucho.
- **Post-entrenamiento (medido).**
  - SFT: loss final 2,01.
  - SFT con trazas: validación de 1,67 a 0,89.
  - GRPO: recompensa entre 0,02 y 0,04, acierto de 0 a 1 %, y en el 70 % de los grupos las 8 muestras tuvieron la misma recompensa, sin señal de aprendizaje.
- **Evaluación por etapas (16 preguntas, temperatura 0).**

  | Etapa | NLL de chat | Repetición | Aciertos |
  |---|---|---|---|
  | base | 4,79 | 100 % | 0/16 |
  | SFT | 3,64 | 69 % | 0/16 |
  | SFT con trazas | 4,07 | 31 % | 0/16 |
  | DPO | 4,17 | 31 % | 0/16 |
  | GRPO | 4,05 | 25 % | 0/16 |

  - A temperatura 0,8, los modelos con trazas, DPO y GRPO aciertan 1/16, una diferencia dentro del ruido.
- **Benchmarks, base frente a GRPO (medidos con muestras de 16 a 256 ejemplos).**

  | Tarea | Base | GRPO |
  |---|---|---|
  | piqa | 63,3 % | 55,1 % |
  | boolq | 60,2 % | 52,3 % |
  | winogrande | 49,2 % | 43,8 % |
  | arc_easy | 45,3 % | 34,0 % |
  | siqa | 39,8 % | 35,9 % |
  | hellaswag | 23,8 % | 23,4 % |
  | mmlu | 23,7 % | 23,7 % |
  | lambada | 19,9 % | 6,6 % |
  | arc_challenge | 13,3 % | 20,3 % |
  | gsm8k | 0 | 0 |

- **Lectura.**
  - El SFT es la mejora clara.
  - Las trazas cortas, DPO y GRPO no enseñan aritmética a 196M y 936M tokens, y producen olvido en las tareas generales.
  - El benchmark del SFT no se corrió.
- **Artefactos.**
  - `runs/rondo-en/rondo-en-export.tar` en la PC (4,9 GB; sha256 `8f41e887…5080`), con 5 checkpoints, logs, métricas y `orca-review.md`.
  - Los logs de `pipeline/` se copiaron aparte.
  - Los datos tokenizados del pod no se bajaron; se regeneran con la cadena.
- **Siguiente paso (propuesta).**
  - Correr `bench` sobre `sft.pt`.
  - Revisar `orca-review.md`.
  - Decidir si el post-entrenamiento de razonamiento vale la pena a esta escala o si conviene un modelo más grande o más tokens.

## 2026-12-19 (America/Bogota) - Comparación de respuestas y publicación del repositorio

Entrada escrita por Claude (Opus 5.5); Luna no estaba disponible.

- **Comparación con la ejecución anterior (medida, RTX 3050 local, inferencia corta).**
  - Haiku repitió las 12 preguntas sencillas con los mismos parámetros que en la ejecución anterior.
  - Con el SFT nuevo, la repetición bajó de 11 a 7 de 12 a temperatura 0, y los errores factuales de 4 a 2. Responde «The capital of France is Paris.».
  - DPO y GRPO responden preguntas de texto con cifras y formato de cálculo.
  - Con 5 preguntas más complejas, ninguno de los dos SFT responde bien.
  - Detalle: `docs/results/preguntas_sencillas.md` y `docs/results/preguntas_complejas.md`.
- **Loss del post-entrenamiento (medida).**
  - SFT: la validación sube de 2,63 a 2,75 en la fase estable y baja a 2,51 en la caída.
  - DPO: sobreajusta; mínimo de 0,64 en el paso 300 y final en 0,77.
- **Publicación.**
  - README nuevo con 6 gráficas en `docs/img`, hallazgos y licencia MIT.
  - Se reescribió el historial con `git filter-repo`: sin líneas de coautor, correo noreply de GitHub y sin rutas locales.
  - Se hizo force push y el repositorio pasó a público. El historial anterior quedó en `runs/backup-antes-de-publicar.bundle`, solo en la PC.
- **Verificación.** Suite en WSL: 303 pruebas pasaron. Falló 1, que necesita el tokenizer en caché (`HF_HOME`).
- **Siguiente paso (propuesta).** Correr `bench` sobre `sft.pt` y probar DPO guardando el mejor checkpoint.
