# TFG de grado · Detección de intrusiones por flujos

*Guía para una conversación informal con el tutor*

[30 segundos](#en-30-segundos) · [3 minutos](#en-3-minutos) · [Preguntas y respuestas](#preguntas-y-respuestas) · [Para el tutor](#para-preguntar-al-tutor)

## Guía de una página

**La pregunta del TFG**

¿Sigue detectando ataques QR-DQN cuando cambia el tipo de tráfico? ¿Cuántas falsas alarmas genera?

### Qué está implementado

Un **flujo** resume una comunicación ya registrada mediante datos como duración, número de paquetes y bytes. El detector recibe 76 características y 76 indicadores de presencia. La etiqueta queda fuera de la entrada.

**Permitir** marca el flujo como legítimo. **Bloquear** lo marca como ataque. Son predicciones guardadas para evaluación offline. El tráfico real sigue intacto.

*Referencia · [`memoria/capitulos/introduccion.tex`](../../memoria/capitulos/introduccion.tex), líneas 41–45.*

DQN estima el retorno esperado de cada acción. En este TFG, **QR-DQN** estima 200 cuantiles por acción, puntos que describen cómo se reparten los resultados posibles. En la evaluación elige la acción con la media más alta.

| Etiqueta del flujo | Permitir | Bloquear |
|---|---:|---:|
| Legítimo | 0 | −2 |
| Ataque | −5 | +1,5 |

La recompensa da más peso a una omisión que a una falsa alarma. El entorno fija el orden de los flujos. **Gamma = 0** hace que solo cuente la recompensa inmediata. Juntas, estas condiciones describen un bandido contextual sensible al coste.

*Referencias · [`diseno_sistema.tex`](../../memoria/capitulos/diseno_sistema.tex), líneas 277–324, y [`docs/results.md`](../../docs/results.md), línea 22.*

### Qué se midió

Random Forest permite comparar con un clasificador supervisado sobre datos tabulares. En las siete parejas coincidieron las filas y etiquetas de entrenamiento y prueba.

| Prueba en CICIDS2017 | QR-DQN | Random Forest |
|---|---:|---:|
| Aleatoria completa · F1 de ataque | 98,28 % | 99,66 % |
| Por días · sensibilidad | 50,12 % | 8,14 % |
| Por días · falsos positivos sobre benignos | 4,96 % | 0,10 % |

La **sensibilidad** indica qué fracción de los ataques se detecta. La **precisión** indica qué fracción de las alertas corresponde a ataques. La **F1** combina ambas.

*Referencias · [`qrdqn_vs_rf.csv`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/qrdqn_vs_rf.csv), filas `random_full` y `day_full`, y [`docs/reproducibility.md`](../../docs/reproducibility.md), líneas 69–82.*

- **Aleatoria.** El 24,85 % de las filas de prueba coincidía en todas sus características con alguna de entrenamiento. · [`main_duplicate_analysis.json`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/main_duplicate_analysis.json)
- **Por días.** Se entrenó de lunes a miércoles y se evaluó jueves y viernes. · [`day_split.json`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/day_split.json)
- **Por captura.** En cuatro pruebas se reservó un archivo y se entrenó con los otros siete. En PortScan ambos detectaron menos del 0,1 % de los ataques. · [`targeted_holdouts.json`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/targeted_holdouts.json)
- **Laboratorio.** Se evaluó solo el QR-DQN principal congelado. Su F1 de ataque fue del 98,02 % sobre dos millones de flujos de una captura controlada. · [`phase2_fresh_main.json`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/phase2_fresh_main.json)

### Qué queda abierto

Queda por medir el efecto de eliminar coincidencias, aislar la aportación de los cuantiles frente a DQN y repetir la evaluación en otros entornos. La campaña tampoco establece la eficacia del bloqueo en vivo ni la latencia en producción.

*Referencias · [`limitaciones.tex`](../../memoria/capitulos/limitaciones.tex) y [`conclusiones.tex`](../../memoria/capitulos/conclusiones.tex).*

---

## En 30 segundos

En el TFG he probado si un agente puede aprender a reconocer tráfico sospechoso a partir de resúmenes de comunicaciones ya registradas.

Comparé QR-DQN con Random Forest. Con los datos mezclados, Random Forest salió mejor. Al reservar días enteros, QR-DQN detectó más ataques, aunque también dio más falsas alarmas.

Lo que me gustaría comentar contigo es cómo interpretar ese resultado.

---

## En 3 minutos

**El problema**

Lo que más me ha sorprendido del TFG es cuánto cambia la comparación entre los dos modelos según cómo separe los datos.

Trabajo con comunicaciones ya registradas. De cada una tengo un resumen con la duración, el número de paquetes y los bytes intercambiados. A eso le llamo flujo.

El agente decide si permitiría o bloquearía esa comunicación. Todo ocurre offline. Guardo su decisión y la comparo con la etiqueta del flujo.

**Qué aprende el agente**

DQN estima directamente cuánto espera ganar con cada acción. Yo he utilizado QR-DQN, que estima una serie de cuantiles para representar cómo se reparten los posibles resultados.

Imagínate dos autobuses. Uno tarda siempre veinte minutos. El otro tarda diez la mitad de las veces y treinta la otra mitad.

Si me preocupa llegar tarde, prefiero el primero. Si miro solo la media, empatan a veinte minutos. Mi agente elige según la media de los cuantiles.

La recompensa sí refleja una preferencia. Penalizo más dejar pasar un ataque que dar una falsa alarma.

El siguiente flujo ya está fijado, decida lo que decida el agente. Elegí gamma cero para valorar solo la decisión actual. Es un caso de bandido contextual.

**Qué pasó al cambiar la prueba**

Como decido flujo a flujo y tengo etiquetas, elegí un clasificador supervisado como referencia. Comparé QR-DQN y Random Forest sobre los mismos datos.

Al mezclar los días, Random Forest obtuvo mejor F1. Pero casi una cuarta parte de los registros de prueba tenía exactamente las mismas características que algún registro de entrenamiento.

En otra prueba entrené de lunes a miércoles y evalué el jueves y el viernes.

Ahí QR-DQN detectó la mitad de los ataques y Random Forest, un ocho por ciento. A cambio, QR-DQN marcó por error casi cinco de cada cien flujos legítimos. Random Forest, alrededor de uno de cada mil.

**Hasta dónde llega el resultado**

Al reservar capturas enteras, encontré una en la que ambos pasaron por alto casi todos los ataques.

También probé el QR-DQN principal en el laboratorio, sin volver a entrenarlo. La F1 rondó el noventa y ocho por ciento en esa captura concreta. Queda por ver cómo funcionaría en otras redes.

Volviendo a la prueba por días, ¿qué peso le darías en las conclusiones al coste de esas falsas alarmas adicionales?

---

*Fuentes de los dos guiones, fuera de la lectura oral · [`diseno_sistema.tex`](../../memoria/capitulos/diseno_sistema.tex), apartados sobre QR-DQN y descuento, [`qrdqn_vs_rf.csv`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/qrdqn_vs_rf.csv), [`main_duplicate_analysis.json`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/main_duplicate_analysis.json), [`targeted_holdouts.json`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/targeted_holdouts.json) y [`phase2_fresh_main.json`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/phase2_fresh_main.json). El ejemplo de los autobuses es una analogía.*

## Preguntas y respuestas

### 1. ¿Por qué RL si gamma = 0?

Quería estudiar cómo aprende una política a valorar acciones con costes distintos. El entorno da una recompensa según la acción y la etiqueta del flujo. Con gamma cero el agente aprende de esa experiencia sin valorar consecuencias futuras. También es razonable resolverlo mediante clasificación supervisada.

*Referencia · [`diseno_sistema.tex`](../../memoria/capitulos/diseno_sistema.tex), líneas 277–280 y 317–324.*

### 2. ¿Qué representa un cuantil en este problema?

Es un punto de la distribución de recompensas que el agente estima para una acción ante un flujo. La mediana es un ejemplo de cuantil. Esos valores se expresan en unidades de recompensa y no se pueden leer como probabilidades calibradas de ataque.

*Referencia · [`diseno_sistema.tex`](../../memoria/capitulos/diseno_sistema.tex), líneas 282–306.*

### 3. Si al final promedias, ¿para qué sirve aprender la distribución?

La red aprende a representar distintos resultados posibles para cada acción. La política evaluada los resume mediante la media, así que no da un peso especial a los peores casos. Para saber si aprender cuantiles aporta una ventaja aquí, faltaría comparar directamente con DQN.

*Referencias · [`diseno_sistema.tex`](../../memoria/capitulos/diseno_sistema.tex), líneas 285–295, y [`docs/results.md`](../../docs/results.md), líneas 26–40.*

### 4. ¿Por qué esas recompensas?

Quería penalizar más una omisión que una falsa alarma. Es una preferencia experimental. Para saber cuánto explica las diferencias observadas, tendría que cambiar únicamente la recompensa y repetir la comparación.

*Referencias · [`docs/results.md`](../../docs/results.md), línea 22, y [`discusion.tex`](../../memoria/capitulos/discusion.tex), apartado «Qué cambia al separar las capturas».*

### 5. ¿Por qué es justa la comparación con Random Forest?

Los dos resuelven la misma decisión binaria con las mismas características, filas, etiquetas y métricas. Las huellas de entrenamiento y prueba coinciden en cada pareja. Los objetivos de aprendizaje sí difieren. El bosque da más peso a la clase menos frecuente y QR-DQN utiliza la recompensa que fijé.

*Referencias · [`protocolo_experimental.tex`](../../memoria/capitulos/protocolo_experimental.tex), apartado «Random Forest emparejado», y [`docs/reproducibility.md`](../../docs/reproducibility.md), línea 82.*

### 6. ¿Ganó al Random Forest?

Depende de la prueba. En la aleatoria completa, Random Forest obtuvo mejor F1 y menos falsas alarmas. Por días, QR-DQN detectó 122.242 flujos de ataque más y generó 42.326 falsas alarmas adicionales. Para elegir entre ambos habría que valorar el coste de cada error.

*Referencias · [`qrdqn_vs_rf.csv`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/qrdqn_vs_rf.csv) y [`day_split.json`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/day_split.json), matrices de confusión de ambos modelos.*

### 7. ¿El solapamiento explica los buenos resultados de la partición aleatoria?

Encontré 140.708 coincidencias exactas en características entre los 566.149 flujos de prueba y el entrenamiento. Eso limita la interpretación del resultado. Para estimar cuánto influye, repetiría el estudio evitando que registros con las mismas características aparezcan a ambos lados.

*Referencia · [`main_duplicate_analysis.json`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/main_duplicate_analysis.json), apartado `cross_split_leakage_feature_only`.*

### 8. ¿Qué añaden las capturas reservadas a la prueba por días?

Por días cambian varias cosas a la vez, incluida la proporción de ataques. Reservar un archivo permite examinar un escenario concreto. En Web Attacks, QR-DQN detectó 4 de 2.180 ataques y Random Forest, 1.628. En PortScan ambos detectaron menos del 0,1 %. La ventaja por días depende del escenario.

*Referencias · [`targeted_holdouts.json`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/targeted_holdouts.json) y [`limitaciones.tex`](../../memoria/capitulos/limitaciones.tex), apartado «Dependencia entre flujos y cobertura de escenarios».*

### 9. ¿Qué probaste de verdad en el laboratorio?

Apliqué el QR-DQN principal congelado a dos millones de flujos ya registrados y etiquetados por el operador según la actividad prevista. Usé los límites y el escalador aprendidos en entrenamiento. La F1 de ataque fue del 98,02 %, con 8.204 omisiones y 11.698 falsas alarmas. Medí clasificación offline en una captura controlada.

*Referencias · [`phase2_fresh_main.json`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/phase2_fresh_main.json), [`docs/reproducibility.md`](../../docs/reproducibility.md), líneas 42–46, y [`limitaciones.tex`](../../memoria/capitulos/limitaciones.tex), apartado «Formulación y validez externa».*

### 10. ¿Qué harías después?

Primero repetiría la prueba controlando las coincidencias entre entrenamiento y evaluación. Después compararía QR-DQN con DQN en las mismas condiciones para estudiar qué aportan los cuantiles. Para medir la transferencia, utilizaría capturas independientes de otros entornos.

*Propuestas de ampliación a partir de [`limitaciones.tex`](../../memoria/capitulos/limitaciones.tex) y [`conclusiones.tex`](../../memoria/capitulos/conclusiones.tex).*

---

## Para preguntar al tutor

1. ¿Te parece que explique desde el principio que, con este entorno y gamma cero, el problema se parece a un bandido contextual?

2. ¿Cómo presentarías la ventaja de detectar más ataques por días cuando también aumentan tanto las falsas alarmas?

3. Para el alcance de un TFG de grado, ¿darías por cerrada la parte experimental o priorizarías una última comparación con DQN o una prueba sin solapamiento?

---

### Dónde consultar las referencias

Los nombres breves corresponden al repositorio **TFG_CYBER_AI**.

- Los capítulos en formato `.tex` están en `memoria/capitulos/`.
- El índice [`docs/results.md`](../../docs/results.md) enlaza cada resultado con los archivos aceptados. [`docs/reproducibility.md`](../../docs/reproducibility.md) describe las particiones y el preprocesamiento.
- Los archivos `.csv` y `.json` citados están en `runs/final_campaign/aggregates/`, dentro de la campaña `final-experiment-v1-20261128T163450Z`.
