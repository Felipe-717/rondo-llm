# ¿Importa la profundidad mínima al entrenar Rondo?

**Protocolo de la segunda serie · 14 de diciembre de 2026.** Fijado después de ver el piloto con mezcla tardía y antes de entrenar esta serie. Se trata de un experimento local exploratorio. Este documento no constituye un prerregistro externo.

## Hipótesis

[Kolokolov](https://arxiv.org/abs/2611.29704) observó que incluir una sola pasada en algunas actualizaciones cambia lo que aprenden las pasadas posteriores. Aquí se estudia la misma pregunta en un núcleo híbrido con pesos compartidos, un intervalo de profundidades menor y mucha menos información de entrenamiento. La hipótesis es que **sustituir (1, 3) por (2, 2)** durante el aprendizaje reduce la pérdida al evaluar con tres pasadas.

Se cruza esta sustitución con una segunda pregunta. ¿Ayuda a una red pequeña aprender por canal cuánto pesan la atención y la recurrencia en cada pasada? El balance se inicializa en cero y se compara con la misma agenda sin esos vectores.

| Grupo | Dos actualizaciones de tres microlotes | Mínimo | Balance |
|---|---|---:|---|
| A | 1, 3, 3 · 2, 3, 3 | 1 | Desactivado |
| B | 2, 2, 3 · 2, 3, 3 | 2 | Desactivado |
| C | 1, 3, 3 · 2, 3, 3 | 1 | Activado |
| D | 2, 2, 3 · 2, 3, 3 | 2 | Activado |

Todos empiezan a mezclar en el primer paso. El ciclo rota las posiciones dentro de cada actualización. Así cada grupo ejecuta alternativamente siete y ocho pasadas del núcleo por actualización, con la misma forma de entrada después del relleno. El comparador comprueba esta igualdad paso a paso. Cambian las frecuencias de las profundidades, por lo que el contraste identifica el efecto de la **agenda completa**. Los grupos C y D añaden 1.536 parámetros y las multiplicaciones de balance. Igualar el trabajo del núcleo no garantiza tiempos idénticos de GPU.

## Controles y medición

- Semillas 0, 1 y 2. Se conserva el orden de datos y se emparejan las inicializaciones de los pesos comunes. Se entrena siempre desde cero, con contexto de 512, un ejemplo por microlote y tres microlotes por actualización.
- Se excluyen los documentos usados en la primera serie. En el resto se elige por hash un segmento de hasta 513 tokens por documento, se separan por ID los conjuntos y se retiran del entrenamiento los documentos que comparten 13 palabras consecutivas con validación o con las pruebas externas. La [auditoría](results/audit-filtered.json) conserva el antes y el después.
- Se fijan 148 actualizaciones, 444 ventanas y 180.851 objetivos válidos por entrenamiento. Cada grupo realiza 1.110 pasadas del núcleo y 6.216 ejecuciones de bloques por ventana acumuladas. Las tres semillas comparten las mismas 205 ventanas de validación, con 60.236 objetivos web y 24.499 de Wikipedia.
- El resultado primario es la diferencia B − A de pérdida media en nats por token a tres pasadas en web. Se informa Wikipedia por separado. Las diferencias C − A y D − B miden el balance. Se informa la profundidad dos como diagnóstico secundario. El grupo con mínimo dos no se evalúa a profundidad uno.
- Se usa el último checkpoint de cada entrenamiento. El intervalo del 95 % se calcula con 2.000 remuestreos pareados por documento y se pondera por número de tokens. Los intervalos describen el muestreo de textos de una semilla. La variación entre inicializaciones se publica por separado.
- Para priorizar una réplica mayor se pide una reducción media de al menos 0,01 nats en web, dirección favorable en las tres semillas y que la media en Wikipedia no empeore. Es una regla de decisión práctica para esta serie. No se usa como prueba de significación, ni se elige la mejor semilla, ni se ajusta el modelo con Belebele.

La [selección de datos](RONDO_ES.md) describe las fuentes y la muestra preparada. Esta segunda serie quedó pendiente. La primera responde a una pregunta distinta y tiene otra validación.
