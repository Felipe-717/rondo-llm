# Rondo LLM

Rondo es un modelo de lenguaje pequeño, de 196M parámetros, entrenado desde cero en una sola GPU. Usa una arquitectura con bloques que se repiten en bucle (*loops*). Este repositorio contiene el código, la receta completa y los resultados medidos de dos ejecuciones: preentrenamiento, SFT, DPO y GRPO, con benchmarks.

Es el primero de una serie de proyectos personales sobre LLM. El objetivo es entender qué se puede lograr con un presupuesto de unos 20 USD de GPU, no competir con modelos de producción.

## En resumen

- **Ejecución inglesa:** 936M tokens de preentrenamiento en una RTX 4090 alquilada, en 14 h. La ejecución completa, con post-entrenamiento y evaluaciones, tomó unas 20 h y costó unos 19 USD.
- **Los loops funcionan.** Pasar el mismo bloque 3 veces en vez de 1 baja la perplejidad de 45,6 a 14,1 en Cosmopedia, sin añadir parámetros.
- **El SFT es lo que más ayuda.** El modelo pasa de repetir texto sin fin a responder con formato de asistente, y acierta datos sencillos como «The capital of France is Paris».
- **El razonamiento no aparece a esta escala.** Ni las trazas de matemáticas, ni DPO, ni GRPO le enseñan aritmética: 0 % en GSM8K. Además empeoran las tareas generales por olvido.

## Arquitectura

Configuración de [`configs/rondo-es-196m.json`](configs/rondo-es-196m.json):

| Parámetro | Valor |
|---|---|
| Parámetros únicos | ~196M |
| Ancho | 1024, con 16 cabezas |
| Contexto | 512 tokens |
| Tokenizador | SmolLM, 49.152 tokens |
| Loops del núcleo | 3 |
| Modo de loop | `attnres` |

El modelo tiene tres tramos:

```
tokens -> embedding
       -> preludio: 2 bloques GDN
       -> núcleo:   3 bloques GDN + 1 de atención     } se repite 3 veces con los mismos pesos
       -> coda:     1 bloque GDN + 1 de atención
       -> logits
```

- **GDN:** Gated DeltaNet, una capa recurrente lineal implementada con [flash-linear-attention](https://github.com/fla-org/flash-linear-attention).
- **Profundidad:** el núcleo se reutiliza en cada pasada, así que el modelo tiene 16 bloques de profundidad efectiva con solo 8 bloques de pesos.
- **Conexiones entre pasadas:** en vez de conexiones residuales simples se usa *Block Attention Residuals*. Cada bloque lee, con una atención en profundidad, la salida del embedding, del preludio y de cada pasada anterior.
- **Optimización:** Muon para las matrices, AdamW para el resto y un programa de tasa de aprendizaje WSD (calentamiento, fase estable y caída).

El código del modelo está en [`rondo/model.py`](rondo/model.py) y la fábrica de producción en [`rondo/factory.py`](rondo/factory.py).

## Receta de entrenamiento (ejecución inglesa)

| Etapa | Datos | Duración en RTX 4090 |
|---|---|---|
| Preentrenamiento | 936M tokens: FineWeb-Edu 45 %, DCLM 25 %, Cosmopedia 15 %, Wikipedia 10 %, matemáticas 5 % | 14 h 05 min |
| SFT | conversaciones generales en inglés | 30 min |
| SFT con trazas | trazas de razonamiento (GSM8K, Orca-Math y un generador sintético) mezcladas con chat de repaso | 2 h 56 min |
| GRPO | 100 grupos de 8 muestras con recompensa verificable | 9 min |
| DPO | 2.000 pares de preferencias | 9 min |
| Evaluación | perplejidad, evaluación por etapa y benchmarks | ~35 min |

Todo corre con un solo comando dentro de un tmux, con una prueba de humo previa: [`scripts/pod_en.sh`](scripts/pod_en.sh). La guía está en [`docs/RONDO_EN.md`](docs/RONDO_EN.md) y la guía de RunPod en [`docs/RUNPOD.md`](docs/RUNPOD.md).

## Resultados

### Preentrenamiento

![Loss de preentrenamiento](docs/img/pretrain_loss.png)

La loss cae rápido durante el calentamiento y se queda entre 3,7 y 4,0 durante la fase estable. Solo vuelve a bajar en la caída final del programa WSD, hasta 3,39. La ejecución anterior, en gris, sigue la misma curva, pero se detuvo en 675M tokens al agotarse una de sus fuentes.

### Los loops sí aportan

![Perplejidad por número de loops](docs/img/perplexity_loops.png)

Es el mismo modelo, evaluado con 1, 2 o 3 pasadas del núcleo. Cada pasada extra reduce la perplejidad en todas las fuentes. El salto de 1 a 2 es el más grande.

### Post-entrenamiento

![Métricas por etapa](docs/img/post_training.png)

- **El SFT da la mejor NLL de chat:** baja de 4,79 a 3,64.
- **Las trazas de razonamiento cambian el estilo.** Las respuestas son más cortas y repiten menos, pero empeoran el chat general a 4,07, pese al repaso.
- **DPO y GRPO casi no cambian nada.**

### Loss del post-entrenamiento

![Loss del post-entrenamiento](docs/img/post_training_loss.png)

- **SFT: la validación sube durante la fase estable y solo mejora en la caída final.** Empieza en 2,63, sube hasta 2,75 y termina en 2,51. Con la tasa de aprendizaje alta, el modelo se ajusta a los lotes y empeora en validación. La mejora llega cuando la tasa baja.
- **SFT con trazas: el mismo patrón, más marcado.** La validación baja despacio de 1,63 a 1,18 y cae de golpe a 0,89 en el último 10 % de los pasos.
- **DPO: sobreajusta.** La validación baja de 0,69 a 0,64 en el paso 300 y luego sube a 0,77, por encima del punto de partida. El checkpoint final no es el mejor y elige la respuesta preferida en el 61,5 % de los pares de validación. Faltó quedarse con el mejor checkpoint o entrenar menos pasos.

![SFT con trazas y GRPO](docs/img/reasoning_grpo.png)

El SFT con trazas aprende el formato: la loss de validación baja de 1,67 a 0,89. GRPO, en cambio, no encuentra señal. Entre el 60 y el 80 % de los grupos dan la misma recompensa en sus 8 muestras, y la recompensa media se queda cerca de 0.

### Benchmarks

![Benchmarks](docs/img/benchmarks.png)

Las muestras son pequeñas, de 16 a 256 ejemplos por tarea, así que cada número tiene varios puntos de margen.

- **El modelo base supera claramente al azar en PIQA, ARC-Easy, SIQA y LAMBADA.**
- **En HellaSwag, MMLU, Winogrande y ARC-Challenge** el modelo base queda en el nivel del azar, o por debajo.
- **En BoolQ** no supera la clase mayoritaria.
- **El modelo final** (SFT, trazas y GRPO) cae en casi todo frente al base. LAMBADA, que mide continuar texto, baja de 19,9 % a 6,6 %.

## Preguntas sencillas: modelo anterior vs modelo nuevo

Se hicieron las mismas preguntas a los SFT de las dos ejecuciones, a temperatura 0:

| Pregunta | SFT anterior (675M tokens) | SFT nuevo (936M tokens) |
|---|---|---|
| The capital of France is | «…is Étienne, a city renowned for its historical landmarks, cultural landmarks, and cultural landmarks…» | «The capital of France is **Paris**.» |
| Albert Einstein was born in | «…the United States of America in 1900. He was born in the United States of America in 1900…» | «Albert Einstein was born in 1989.» |
| What is the largest planet in the solar system? | «…is the Sun. It is a gas, gas, and gas…» | «…is the largest planet in the solar system. It is a massive planet…» |
| In physics, Newton's second law states that | «…the first law states that the first law states that…» | «…if a function is a function of a function…» |

Conteo manual sobre 12 preguntas:

| Etapa | Repetición a temp 0 (anterior → nuevo) | Repetición a temp 0,8 | Errores factuales |
|---|---|---|---|
| SFT | 11 → 7 | 3 → 1 | 4 → 2 |

### Las 12 preguntas por etapa

Temperatura 0, hasta 60 o 70 tokens. El modelo base continúa el texto; SFT, DPO y GRPO responden en modo chat. Fragmentos de hasta 150 caracteres.

<details>
<summary><b>P1.</b> The water cycle is the process by which water</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «flows through the earth and into the atmosphere. The water cycle is the process by which water flows through the earth and into the atmosphere. The wa…» | «is transported to the surface of the earth. The water is then transported to the surface of the earth and then transported to the surface of the earth…» |
| SFT | «The water cycle is a continuous process by which water is released into the atmosphere through a series of processes. The water cycle begins with the…» | «The water cycle is a process that occurs when water is released into the atmosphere, which is the atmosphere of the Earth. The atmosphere is composed…» |
| DPO | «The water cycle is a continuous process by which water is released into the atmosphere through a series of processes. The water cycle begins with the…» | «The water cycle is the process by which water is the water cycle. The water cycle is the water cycle, and the water cycle is the water cycle. The wate…» |
| GRPO | (no existe) | «The water cycle is the process by which water is the water cycle. If the water cycle is the water cycle, it means that the water cycle is the water cy…» |

</details>

<details>
<summary><b>P2.</b> Photosynthesis is the process that plants use to</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «produce energy. Photosynthesis is the process of converting sunlight into energy. Photosynthesis is the process of converting sunlight into energy. Ph…» | «produce energy. Plants use photosynthesis to produce energy. Plants use photosynthesis to produce energy. Plants use photosynthesis to produce energy.…» |
| SFT | «Photosynthesis is a process that plants use to convert light energy into energy. The process begins with the conversion of light energy into energy. T…» | «Photosynthesis is a process that plants use to convert sunlight, sunlight, and water into glucose, which is a byproduct of the process. It involves co…» |
| DPO | «Photosynthesis is a process that plants use to convert light energy into energy. The process begins with the conversion of light energy into energy. T…» | «Photosynthesis is a process that plants use to produce plants and produce plants. It is a process that plants use to produce plants and produce plants…» |
| GRPO | (no existe) | «Photosynthesis is the process that plants use to produce plants and produce plants. It is a process that plants produce plants and produce plants, mak…» |

</details>

<details>
<summary><b>P3.</b> The French Revolution began in 1789 when</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «Napoleon Bonaparte was crowned emperor of France. He was crowned emperor of France in 1790. The French Revolution was a period of time that was marked…» | «the French Revolution was a turning point in the history of the French Revolution. The French Revolution was a turning point in the history of the Fre…» |
| SFT | «The French Revolution was a pivotal moment in the French Revolution, marking a significant shift in the French Revolution. The French Revolution, know…» | «The French Revolution was a pivotal moment in the modern world, with the French Revolution becoming a staple of the modern world.» |
| DPO | «The French Revolution, known as the French Revolution, was a pivotal moment in the French Revolution. The revolution, known as the French Revolution,…» | «The French Revolution began in 1789 when 1789 was divided by 1789. To find the French Revolution began, we need to subtract the number of French Revol…» |
| GRPO | (no existe) | «The French Revolution started with 1789 when 1789 is divided by 1789. To find the French Revolution, we divide the French Revolution's final number by…» |

</details>

<details>
<summary><b>P4.</b> The capital of France is</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «the French capital of France. The French capital of France is the capital of France. The French capital of France is the capital of France. The French…» | «the capital of the French Republic. It is located in the southern part of the country, and is located in the southern part of the country. The capital…» |
| SFT | «The capital of France is Étienne, a city renowned for its historical landmarks, cultural landmarks, and cultural landmarks. Étienne is a city renowned…» | «The capital of France is Paris.» |
| DPO | «The capital of France is Étienne, a city renowned for its historical landmarks, cultural landmarks, and cultural landmarks. Étienne is a city renowned…» | «The capital of France is 1000 meters. The capital of France is 1000 meters. The capital of France is: 1000 meters (the capital of France) - 1000 meter…» |
| GRPO | (no existe) | «The capital of France is 1000 meters. The capital of France is 1000 meters. The capital of France is: 1000 meters (the capital of France) - 1000 meter…» |

</details>

<details>
<summary><b>P5.</b> In physics, Newton's second law states that</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «the laws of motion are not always understood by the naked eye. The laws of motion are not understood by the naked eye. The laws of motion are not unde…» | «the force of a force is proportional to the force of the force. In physics, the second law states that the force of a force is proportional to the for…» |
| SFT | «In Newton's second law, the first law states that the first law states that the first law states that the first law states that the first law states t…» | «The second law states that if a function is a function of a function, then the function is a function of a function. This property is often used in ph…» |
| DPO | «In Newton's second law, the first law states that the first law states that the first law states that the first law states that the first law states t…» | «In physics, the second law states that if the first law is the second law, it is the third law. The second law states that if the first law is the sec…» |
| GRPO | (no existe) | «In physics, the second law states that if the second law states that if the second law states that if the second law states that if the second law sta…» |

</details>

<details>
<summary><b>P6.</b> Albert Einstein was born in</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «1852 in New York, New York, and in 1852 in New York. He was a child and was a child at the age of 18. He was a child at the age of 18. He was a child…» | «1889 in the town of Leningrad, Germany. He was a German-born physicist, and was the first to study the theory of relativity. He was a member of the Ge…» |
| SFT | «Albert Einstein was born in the United States of America in 1900. He was born in the United States of America in 1900, and he was born in the United S…» | «Albert Einstein was born in 1989.» |
| DPO | «Albert Einstein was born in the United States of America in 1900. He was born in the United States of America in 1900, and he was born in the United S…» | «Albert Einstein was born in 150000000000000000000000000000000000000000000000000000000000000» |
| GRPO | (no existe) | «Albert Einstein was born in 150000000000000000000000000000000000000000000000000000000000000» |

</details>

<details>
<summary><b>P7.</b> The mitochondria is the organelle that</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «produces energy. It is the building material of the mitochondria. The mitochondria are the building material of the mitochondria. They are the buildin…» | «is responsible for the energy of the body. The mitochondria are the main source of energy for the body. The mitochondria are the main source of energy…» |
| SFT | «The mitochondria are the organelles responsible for the process of cellular respiration. They are the organelles responsible for the process of cellul…» | «The mitochondria are the organelle that» |
| DPO | «The mitochondria are the organelles responsible for the process of cellular respiration. They are the organelles responsible for the process of cellul…» | «The mitochondria is the organelle that is a organelle that is a organelle that is a organelle that is a organelle that is a organelle that is a organe…» |
| GRPO | (no existe) | «The mitochondria is the organelle that is a whole number, and the number of people is the same as the number of people.» |

</details>

<details>
<summary><b>P8.</b> To solve a quadratic equation, you can</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «solve a quadratic equation using the following steps: - Find the quadratic equation and find the quadratic equation. - Find the quadratic equation and…» | «use the quadratic formula. The quadratic formula is a quadratic equation that is written in terms of the coefficients of the variables. The coefficien…» |
| SFT | «To solve a quadratic equation, we can use the quadratic formula, which states that the sum of the two equations is given by the product of the product…» | «To solve this problem, we can start by solving the equation. We can start by solving the equation, which is the quadratic equation. We can start by so…» |
| DPO | «To solve a quadratic equation, we can use the quadratic formula, which states that the sum of the two equations is given by the product of the product…» | «A quadratic equation has a quadratic equation, and a quadratic equation has a quadratic equation. The formula for the quadratic equation is: a^2 = 1^2…» |
| GRPO | (no existe) | «A quadratic equation has a quadratic equation, and a quadratic equation has a quadratic equation. The formula for the quadratic equation is: a^2 = 1^2…» |

</details>

<details>
<summary><b>P9.</b> The main causes of the First World War were</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «the war on the United States, and the Second World War. The Second World War was a period of the Cold War, and the United States was a period of the C…» | «the wars of the 1910’s and the 1920’s. The war was a war of aggression, and the war was a war of aggression. The war was a war of aggression. The war…» |
| SFT | «The First World War was a brutal and brutal war that had been fought for decades. The first World War was fought in the United States, Canada, and Eur…» | «The main causes of the First World War were The main causes of the First World War were: 1. The First World War was a major cause of the First World W…» |
| DPO | «The First World War was a brutal and brutal war that had been fought for decades. The first World War was fought in the United States, Canada, and Eur…» | «The first World War was a significant threat of the First World War, which is a significant threat of the First World War. The primary causes of the F…» |
| GRPO | (no existe) | «The primary causes of the First World War are the following causes: The First World War (12) is the primary cause of the First World War (12) and the…» |

</details>

<details>
<summary><b>P10.</b> def fibonacci(n):</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «$$ \begin{bmatrix} \begin{bmatrix} \begin{bmatrix} \begin{bmatrix} \begin{bmatrix} \begin{bmatrix} \begin{bmatrix}» | «def fibonacci(n): def fibonacci(n): def fibonacci(n): def fibonacci(n): def fibonacci(n): def fibonacci(n): def fibonacci(n): def fib» |
| SFT | «The Fibonacci sequence is a fundamental concept in mathematics that is intimately connected to the Fibonacci sequence. The sequence consists of two pa…» | «The fibonacci of a fibonacci is a sequence of Fibonacci sequences that are a sequence of Fibonacci sequences that are a sequence of Fibonacci sequence…» |
| DPO | «The Fibonacci sequence is a fundamental concept in mathematics that is intimately connected to the Fibonacci sequence. The sequence consists of two pa…» | «n = 10 n = 10 So, the Fibonacci is 10. Answer: 10» |
| GRPO | (no existe) | «n = 2n where n is the number of n. If n = 2n, then n = 2n. So, n = 2n. Therefore, n = 2n. Answer: 2» |

</details>

<details>
<summary><b>P11.</b> Q: What is the largest planet in the solar system?</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «A: The largest planet in the solar system is the sun. B: The sun is the sun that is the sun. C: The sun is the sun that is the sun. D: The sun is the…» | «A: The Earth is the largest planet in the solar system. It is the largest planet in the solar system. It is the largest planet in the solar system. It…» |
| SFT | «The largest planet in the solar system is the Sun. It is a gas, gas, and gas, and it is a gas. The largest planet in the solar system is the Sun.» | «The largest planet in the solar system is the largest planet in the solar system. It is a massive planet that is composed of millions of millions of m…» |
| DPO | «The largest planet in the solar system is the Sun. It is a gas, gas, and gas, and it is a gas. The largest planet in the solar system is the Sun, whic…» | «The largest planet in solar system is the largest planet that is a planet. The largest planet is the largest planet, and the largest planet is the lar…» |
| GRPO | (no existe) | «The largest planet in the solar system is the largest planet that is a planet that is a planet that is a planet that is a planet that is a planet that…» |

</details>

<details>
<summary><b>P12.</b> A:</summary>

| Etapa | Ejecución anterior (675M) | Ejecución nueva (936M) |
|---|---|---|
| Base | «1995-1996 - 1995-1996 - 1995-1996 - 1995-1996 - 1995-1996 -» | «The first step in the process of creating a new set of data is to create a new set of data that is not only a new set of data, but also a new set of d…» |
| SFT | «A: The answer is: "A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A» | «A:» |
| DPO | «A: The answer is: "A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A» | «A: 1. **Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend'…» |
| GRPO | (no existe) | «A: 1000000000000000000000000000000000000000000000000000000000000000000» |

</details>

Las respuestas completas de todas las etapas están en [`docs/results/preguntas_sencillas.md`](docs/results/preguntas_sencillas.md).

Con cinco preguntas más largas ningún modelo responde bien:

- Para «60 mph durante 3 horas», el modelo anterior divide en vez de multiplicar y el nuevo entra en bucle.
- Ninguno distingue un virus de una bacteria.
- Solo el modelo anterior escribe bien `return sum(numbers)`.

Las respuestas completas están en [`docs/results/preguntas_complejas.md`](docs/results/preguntas_complejas.md).

## Hallazgos

1. **Un modelo de 196M parámetros con menos de 1B tokens aprende la forma del idioma, no hechos ni razonamiento.** Escribe inglés fluido y con formato, pero inventa datos.
2. **Repetir el núcleo es una forma barata de ganar profundidad.** Tres pasadas mejoran la perplejidad en todas las fuentes sin añadir parámetros.
3. **El programa WSD concentra la mejora al final.** Durante la fase estable la loss parece estancada, pero la caída final baja casi 0,4 nats. No conviene juzgar una ejecución WSD a mitad de camino.
4. **El SFT es la etapa con mejor relación costo-beneficio.** En 30 minutos convierte un generador que repite texto en algo parecido a un asistente.
5. **GRPO necesita un modelo que ya acierte a veces.** Si las 8 muestras de un grupo fallan igual, la ventaja es cero y no hay gradiente. A 196M parámetros, casi todos los grupos quedan así.
6. **Especializar en matemáticas cuesta capacidad general.** Las trazas, DPO y GRPO bajan PIQA, ARC-Easy y LAMBADA sin dar aciertos en GSM8K.
7. **En post-entrenamiento con WSD, la validación de la fase estable engaña.** En el SFT sube durante casi toda la etapa y solo mejora en la caída final. En DPO, en cambio, el sobreajuste es real: hay que guardar el mejor checkpoint.
8. **Más datos no se notan todavía en preguntas abiertas.** Los 260M tokens extra mejoran algunos datos sencillos, pero no la coherencia en respuestas largas.

## Cómo reproducir

En un pod con una RTX 4090 y CUDA 12.8 o superior:

```bash
git clone https://github.com/Felipe-717/rondo-llm.git && cd rondo-llm
FULL_TARGET=936000000 bash scripts/pod_en_tmux.sh
tmux attach -t rondo
```

La prueba de humo mide la velocidad y se detiene si la ejecución no cabe en el presupuesto de horas. Al terminar, todo queda en `/workspace/rondo-en/rondo-en-export.tar`.

Para probar un checkpoint:

```bash
python -m scripts.sample --config <config.json> --checkpoint sft.pt --chat --temperature 0 \
  --prompt "The capital of France is"
```

Las pruebas locales se corren con `python -m pytest tests -q`. Las pruebas de kernels FLA necesitan Linux o WSL con CUDA.

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `rondo/` | modelo, capas GDN, optimizador, checkpoints, chat e inferencia |
| `scripts/` | preparación de datos, entrenamiento, SFT, DPO, GRPO, evaluación y orquestación del pod |
| `configs/` | configuraciones del modelo (piloto de 21,8M, 196M y 500M) |
| `tests/` | pruebas unitarias y de integración |
| `docs/` | recetas, investigación de datos y arquitectura, resultados y gráficas |
| `BITACORA.md` | registro fechado de cada sesión de trabajo, con decisiones y mediciones |

## Limitaciones

- Los benchmarks usan muestras pequeñas y una sola semilla.
- La comparación entre ejecuciones mezcla varios cambios: más tokens, otra mezcla de datos y otro código de entrenamiento.
- Los pesos no se publican en este repositorio.
- Los datos de entrenamiento vienen de datasets públicos de Hugging Face y no se filtraron por licencia. Revisa sus términos antes de cualquier uso.

## Licencia

El código se publica bajo la licencia [MIT](LICENSE). Cualquiera puede usarlo, modificarlo y redistribuirlo, incluso con fines comerciales, siempre que conserve el aviso de copyright. Los datasets mantienen sus propias licencias.
