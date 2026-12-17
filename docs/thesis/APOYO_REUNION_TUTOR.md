# Si el tutor me pregunta por el TFG

Tapa la respuesta e intenta explicar el ejemplo en voz alta. Las páginas de referencia corresponden al visor del [PDF de la memoria de 152 páginas](memoria-revision-20261205.pdf).

## Qué hice yo y qué datos ve el detector

### ¿Qué has hecho tú si el algoritmo ya existía?

Usé la versión de QRDQN que viene en una biblioteca de Python llamada sb3-contrib. Preparé los datos, programé cómo recibe cada flujo y cómo se puntúa su decisión, y diseñé las pruebas. Guardé los modelos, las reglas de preparación y cada predicción. Así pude cargar otra vez el detector y comprobar sus respuestas una a una.

### ¿Qué diferencia hay entre el algoritmo, el modelo y el agente?

El **algoritmo** es el método para aprender. El **modelo** es lo que queda después de entrenar con unos datos concretos. Al modelo que observa el flujo y elige una acción lo llamo **agente**. Al entrenar QRDQN con los cinco días y luego solo con los tres primeros, usé el mismo algoritmo y obtuve dos modelos distintos.

### ¿Un flujo equivale a un ataque?

Un **paquete** es un trozo de información que viaja por la red. Un **flujo** resume un grupo de paquetes de una comunicación. Un ataque puede generar muchos flujos. Si cuento cien flujos marcados como ataque, podrían corresponder a un solo incidente.

CICIDS2017 reúne ejemplos de tráfico legítimo y ataques de cinco días. La **etiqueta** es la respuesta que uso como referencia. Agrupé las etiquetas en dos clases, tráfico normal y ataque. Eso me permite decir si el flujo es sospechoso, pero pierdo la distinción entre tipos de ataque.

### ¿Por qué hablas de 152 datos si solo mides 76 cosas?

Uso 76 medidas, como la duración y el número de paquetes, y 76 indicadores que señalan qué datos están disponibles. En CICIDS2017 están las 76 columnas. Si una celda inválida se sustituye por cero al limpiar los datos, la columna sigue contando como presente. En el laboratorio el indicador vale cero si falta la columna o si el valor de ese flujo no es un número válido.

### ¿Cómo puedo decir los nombres sin atascarme?

CICIDS2017 se puede leer «ce, i, ce, i, de, ese, dos mil diecisiete». Después puedes llamarlo «los datos de los cinco días». Para QRDQN basta con «cu, erre, de, cu, ene». Random Forest significa «bosque aleatorio».

**Para localizarlo.** [Entrada del detector, figura 4.2, página 65](memoria-revision-20261205.pdf#page=65). [Preparación de los datos](../../src/canonical_schema.py).

## Cómo aprende a tomar una decisión

### ¿Qué significa aprender por refuerzo en este proyecto?

El agente recibe un flujo y elige **permitir** o **bloquear**. El **entorno** es el programa que presenta ese flujo, consulta la etiqueta y le da una puntuación por la opción que eligió. Esa puntuación se llama **recompensa**. La etiqueta queda fuera de lo que ve el agente al decidir.

| Qué indicaba la etiqueta | Si permite | Si bloquea |
|---|---:|---:|
| Tráfico normal | 0 | −2 |
| Ataque | −5 | +1,5 |

Si permite un ataque, tengo un **falso negativo** o ataque omitido. Si marca como ataque un flujo normal, tengo un **falso positivo** o falsa alarma. En la memoria, permitir aparece como **PERMIT** y bloquear como **BLOCK**. Son decisiones guardadas. Ninguna orden llega a un cortafuegos.

### ¿Por qué elegiste esos puntos? ¿Qué cambia en la práctica?

Quería que pasar por alto un ataque pesara más que generar una falsa alarma. Los puntos reflejan esa preferencia. Para saber cuánto cuesta de verdad cada error tendría que medir sus consecuencias en una red concreta.

**Ejemplo inventado.** Imagina diez flujos que el detector no consigue distinguir entre sí. Siete son normales y tres son ataques.

- Si permite los diez, acierta siete veces. Cada ataque que deja pasar le cuesta cinco puntos. En total pierde 15.
- Si bloquea los diez, acierta solo tres veces. Pierde 14 puntos por las falsas alarmas y gana 4,5 por detectar los ataques. En total pierde 9,5.

En este ejemplo, con «permitir» acierto más veces y con «bloquear» pierdo menos puntos. El detector toma una decisión por flujo. Los diez juntos solo sirven para entender las puntuaciones.

### ¿Por qué no marca todo como ataque?

Porque también pierde puntos cuando marca tráfico normal como ataque. Con diez flujos normales, bloquearlos todos le costaría veinte puntos. Permitirlos todos le costaría cero.

### Si ahora son ocho normales y dos ataques, ¿qué prefieres?

Suponiendo que sigo sin poder distinguirlos, esta vez conviene permitir. Perdería 10 puntos al dejar pasar dos ataques. Si los bloqueara todos, perdería 16 por las falsas alarmas y recuperaría 3 por los dos aciertos. Perdería 13 en total.

**Para localizarlo.** [Puntos y decisiones, tabla 4.2, página 67](memoria-revision-20261205.pdf#page=67). [Entorno que asigna los puntos](../../src/rl_defender_env.py).

## Qué hace QRDQN por dentro

### ¿Por qué elegiste este algoritmo?

Quería que el agente aprendiera cuánto le conviene cada opción teniendo en cuenta que los errores tienen costes distintos. Elegí QRDQN porque permite representar distintos resultados posibles para cada acción. Las siglas vienen de *Quantile Regression Deep Q-Network*.

### Si pierde cinco puntos, ¿qué cambia en el programa?

Al principio prueba las opciones al azar. Eso se llama **exploración**. Guarda ejemplos con el flujo, la acción y la recompensa. Después repasa grupos de ejemplos. Si al permitir esperaba cero y obtuvo −5, hay una diferencia que corregir.

La **red neuronal** combina los datos en varias etapas. Al entrenar se ajustan poco a poco los números que controlan esas combinaciones. Así puede cambiar lo que estima para otros flujos parecidos. Cuando la evalúo, esos ajustes ya están hechos y el agente deja de explorar.

### ¿Qué es un cuantil? ¿Por qué hay doscientos por opción?

Vuelvo al ejemplo de siete flujos normales y tres de ataque. Si los permito todos y ordeno los puntos de peor a mejor, tengo tres valores de −5 y siete ceros. Al principio de la lista veo −5 y en el centro veo 0. Un **cuantil** indica qué valor corresponde a una posición relativa de esa lista ordenada. El del centro es la mediana.

Esa lista sirve para entender la idea. Al decidir no ve una lista de respuestas. La red estima qué puntuación habría en 200 posiciones de ese tipo para cada acción. Puede repetir valores. Los puntos miden recompensa. No indican la probabilidad de ataque. Fijé 200 en la configuración antes de hacer las pruebas. No estudié si otro número habría funcionado mejor.

### ¿En qué se diferencia de DQN si al final haces la media?

DQN aprende directamente la puntuación media que espera de cada opción. QRDQN aprende cómo se reparten las puntuaciones y luego calcula una media por opción para elegir. Si el agente estimara bien los resultados del ejemplo, elegiría bloquear. La media al permitir sería −1,5 puntos por flujo y al bloquear, −0,95. Perdería menos de media.

Para saber qué aportan los cuantiles aquí, tendría que comparar los dos métodos manteniendo lo demás igual. Esa prueba queda pendiente.

**Para localizarlo.** [Red y decisión, figura 4.4, página 72](memoria-revision-20261205.pdf#page=72). [Configuración del agente](../../src/experiment_profiles.py).

## Por qué comparar dos formas de aprender

### Si ya tienes etiquetas, ¿esto no es clasificación?

Sí. Clasificar significa asignar una categoría a cada flujo. Aquí hay dos, normal o ataque. Podía entrenar un modelo directamente con esas etiquetas. Quería estudiar también qué pasaba si el modelo aprendía a valorar las dos acciones a través de los puntos. Por eso probé ambas formas de aprender.

### ¿Qué significa «gamma cero»? ¿Y «bandido contextual»?

Si ante el primer flujo elijo bloquear, el segundo será el mismo que si hubiera elegido permitir. **Gamma** controla cuánto cuentan las recompensas futuras al valorar la acción actual. Al fijar gamma en cero, solo cuenta el resultado de la decisión actual. Puedo seguir aprendiendo de millones de filas.

En la memoria lo llamo **bandido contextual**. Los datos del flujo me dan el contexto. Elijo una opción y recibo puntos por ella. Si un bloqueo real hiciera que alguien dejara de enviar tráfico, aquí no vería ese efecto.

### ¿Cómo funciona Random Forest?

Es una alternativa natural porque mis datos ya están organizados en filas con una etiqueta. Usé 200 árboles de decisión. Cada árbol aprende una secuencia de preguntas a partir de los datos etiquetados. Podría empezar por la duración y luego fijarse en el número de paquetes. El bosque combina las estimaciones de sus árboles para dar una sola respuesta. A esto lo llamo **aprendizaje supervisado** porque aprende de ejemplos con la respuesta conocida.

### ¿Cómo sabes que la comparación es justa?

Hice siete comparaciones. Dos usaron los cinco días mezclados, una con todos los datos de entrenamiento y otra con un millón de filas. En una separé los días y en las cuatro restantes reservé un archivo cada vez. En cada pareja comprobé que coincidieran los datos y las etiquetas de entrenamiento y de prueba.

Lo que cambia es cómo aprenden. El bosque da más peso a la clase menos frecuente y el agente usa los puntos. Si quiero medir solo el efecto de las penalizaciones, tendría que variarlas y dejar lo demás fijo.

**Para localizarlo.** [Decisión de un paso, página 73](memoria-revision-20261205.pdf#page=73). [Comparación con el bosque, página 84](memoria-revision-20261205.pdf#page=84). [Código del bosque](../../src/baseline_random_forest.py).

## Cómo explicar las cifras sin confundirlas

### ¿Por qué reservaste días enteros?

Quería comprobar si lo aprendido servía con tráfico de días distintos. A eso lo llamo **generalizar**. En la **partición aleatoria completa** mezclé los cinco días y mantuve una proporción parecida de ataques al entrenar y al evaluar. En la prueba por días los dos aprendieron de lunes a miércoles. Al pasar al jueves y al viernes cambian también los tipos de ataque y su frecuencia.

| Prueba | Modelo | Detectados | Omitidos | Falsas alarmas |
|---|---|---:|---:|---:|
| Aleatoria | QRDQN | 111.171 | 358 | 3.525 |
| Aleatoria | Bosque | 111.405 | 124 | 626 |
| Por días | QRDQN | 145.927 | 145.212 | 43.192 |
| Por días | Bosque | 23.685 | 267.454 | 866 |

### ¿Cómo puede el bosque tener un 96 % de precisión y detectar solo un 8 %?

Son preguntas distintas. En la prueba por días, el bosque dio pocos avisos en relación con la cantidad de ataques que había.

- **Precisión.** De sus 24.551 avisos, 23.685 correspondían a ataques. Es el 96,47 % de sus avisos.
- **Sensibilidad o recall.** De los 291.139 flujos de ataque que había, encontró esos mismos 23.685. Es el 8,14 %. QRDQN encontró el 50,12 %.
- **Tasa de falsos positivos.** De los 871.074 flujos normales, el bosque marcó por error 866 y QRDQN marcó 43.192. Es un 0,10 % frente a un 4,96 %.

### ¿Qué me dice la F1 de ataque?

La **F1** resume la precisión y la sensibilidad. Una muy baja arrastra el resultado. Con los cinco días mezclados, la F1 de QRDQN fue del 98,28 % y la del bosque, del 99,66 %. Por días, bajaron al 60,77 % y al 15,01 %, respectivamente. La **exactitud** mide el porcentaje total de aciertos, incluidos los flujos normales.

### ¿Entonces con cuál te quedas?

Al mezclar días, el bosque cometió menos errores de ambos tipos. Por días, QRDQN detectó 122.242 flujos de ataque más y produjo 42.326 falsas alarmas más. Para elegir tendría que saber cuánto daño causan las omisiones y cuántos avisos se pueden revisar.

**Para localizarlo.** [Tablas 6.1 y 6.2, páginas 96 y 97](memoria-revision-20261205.pdf#page=96). [Resultados de las siete comparaciones](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/qrdqn_vs_rf.csv).

## Qué hice para que la prueba fuera exigente

### ¿Cómo evitaste darle pistas al detector?

Dejé fuera identificadores, direcciones de red, puertos y horas exactas. Si en un ejercicio un equipo solo genera ataques, su dirección podría delatar la respuesta. Eso sería un atajo. Una **fuga de información** ocurre si al aprender uso pistas que no debería conocer, por ejemplo, datos de la propia prueba.

También ajusté la **escala** solo con el entrenamiento. La duración y el número de paquetes se miden en unidades distintas. Calculé qué valores eran habituales en cada columna y cuánto variaban. Usé esas mismas referencias en la prueba para que esta no influyera en la preparación del modelo.

### ¿Se aprendió los ejemplos de memoria?

En la mezcla aleatoria usé 2.264.594 flujos para entrenar y 566.149 para probar. De esos últimos, 140.708 coincidían en todas sus características con algún flujo de entrenamiento. Es un 24,85 %. Dos flujos distintos pueden dar el mismo resumen. La coincidencia me pone sobre aviso, pero por sí sola no demuestra que memorizara ni cuánto le ayudó.

Para comprobarlo, agruparía las filas con los mismos valores antes de repartir los datos y repetiría los entrenamientos. Si el rendimiento bajara mucho, tendría motivos para pensar que las coincidencias facilitaban la prueba.

### ¿Qué comprobaciones sí hiciste?

Al volver a cargar el QRDQN de la prueba aleatoria completa y aplicar la escala guardada, obtuve las mismas decisiones en los 566.149 flujos. Eso demuestra que pude repetir la evaluación. Aún quedaba por ver si funcionaría con tráfico diferente.

En otro ensayo breve mezclé las etiquetas del entrenamiento para romper la relación entre cada flujo y su respuesta. El detector apenas encontró uno de cada mil flujos de ataque en la prueba. Es un control útil, aunque no descarta todas las formas de fuga.

### ¿Y si tuviste suerte al entrenar?

Entrené QRDQN con un millón de filas y cinco **semillas** distintas. Cada semilla es un número que controla el azar del entrenamiento. Mantuve los mismos datos y la F1 varió entre el 97,77 % y el 98,08 %. En la prueba por días solo usé una semilla. Para conocer la variación ahí tendría que repetirla.

**Para localizarlo.** [Coincidencias, figura 6.6, página 95](memoria-revision-20261205.pdf#page=95). [Validación directa](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/main_direct_validation.json). [Etiquetas mezcladas](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/shuffled_label_validation.json). [Semillas, página 105](memoria-revision-20261205.pdf#page=105).

## Hasta dónde puedo defender el resultado

### ¿Qué aprendiste al reservar un archivo entero?

Probé cuatro archivos, uno por uno. Cada vez entrené los dos modelos con los otros siete. El nombre del archivo identifica el escenario. El detector sigue contestando «normal» o «ataque».

| Archivo reservado | Flujos de ataque | Detectó QRDQN | Detectó el bosque |
|---|---:|---:|---:|
| Ataques web | 2.180 | 4 | 1.628 |
| Infiltración | 36 | 1 | 0 |
| Escaneo de puertos | 158.930 | 141 | 150 |
| Saturación de un servicio (DDoS) | 128.027 | 81.277 | 81.296 |

En el escaneo de puertos se comprueba qué servicios están accesibles en un equipo. Ambos modelos dejaron pasar más del 99,9 % de los flujos de ataque de esa captura. Ese fallo me impide afirmar que cualquiera de los dos funcione bien con todo tipo de tráfico.

### ¿Cómo encaja el buen resultado del laboratorio?

Recuperé el **QRDQN principal**, entrenado con la mezcla de los cinco días. Lo dejé **congelado**, es decir, sin seguir entrenándolo. Usé los límites aprendidos en el entrenamiento para recortar valores extremos y apliqué la escala guardada. En el laboratorio solo evalué a QRDQN.

De 500.000 flujos etiquetados como ataque detectó 491.796 y omitió 8.204. De 1.500.000 normales marcó 11.698 por error. La sensibilidad fue del 98,36 % y la F1 del 98,02 %. Las etiquetas se asignaron según la actividad prevista en un laboratorio aislado. Es una captura distinta, con otras actividades. Su buen resultado y los fallos al reservar días pueden darse a la vez.

### ¿Lo pondrías a bloquear tráfico mañana?

Primero lo probaría en otras redes con permiso y solo registraría avisos. Comprobaría qué se le escapa, cuánto tarda y qué tráfico normal interrumpiría si actuase. Mi experimento mide decisiones sobre datos ya grabados. Queda por medir el efecto de aplicarlas en directo.

### ¿Qué dato te haría cambiar de opinión?

Si al repetir las pruebas por días con otras semanas y otras redes el bosque detectara tantos ataques como el agente y mantuviera menos falsas alarmas, preferiría el bosque para ese uso.

**Para localizarlo.** [Capturas, tabla 6.2, página 97](memoria-revision-20261205.pdf#page=97). [Laboratorio, figura 6.16, página 108](memoria-revision-20261205.pdf#page=108). [Origen de la captura](../../pcaps/README.md).
