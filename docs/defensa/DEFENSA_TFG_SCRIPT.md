# Guion oral de la defensa

> Guion de preparación basado en una evaluación experimental integrada y en el [capítulo de resultados](../../memoria/capitulos/resultados.tex).

## Exposición principal

### 1. Problema y aportación

El trabajo estudia cómo aprender una decisión binaria sobre un flujo de red cuando permitir un ataque y bloquear tráfico benigno tienen costes diferentes. La aportación es un procedimiento reproducible que conecta la representación del flujo, una política sensible al coste y una evaluación con diferentes grados de dificultad.

### 2. Datos y representación

Utilizo CICIDS2017 como banco de pruebas. El adaptador convierte cada flujo a 76 características canónicas y añade 76 indicadores de presencia. El escalador se ajusta con el entrenamiento de cada partición. La máscara señala qué columnas de origen están disponibles. En CICIDS2017, donde el mapeo cubre las 76 características, los indicadores son constantes tras la limpieza. Excluyo identificadores y campos que pueden revelar la etiqueta de forma espuria.

### 3. Decisión y aprendizaje

El entorno presenta un flujo y devuelve una recompensa por permitirlo o bloquearlo. La recompensa premia detectar un ataque con 1,5, penaliza bloquear un benigno con −2 y penaliza permitir un ataque con −5. Permitir un benigno tiene valor cero. QRDQN estima cuantiles de la recompensa asociada a cada acción y decide a partir de su valor medio. Uso `gamma = 0` porque mi decisión no cambia el siguiente flujo. La formulación equivale a un bandido contextual sensible al coste. Random Forest permite preguntar si el método aporta algo frente a una alternativa tabular sólida.

### 4. Resultados y sus límites

En la partición aleatoria completa, QRDQN obtuvo 0,99314 de exactitud, 0,99679 de sensibilidad y 0,98284 de F1 de ataque sobre 566.149 flujos de prueba. Random Forest alcanzó una F1 de 0,99665 en esa misma partición. Son resultados internos: el 24,8535 % de las filas de prueba coincidía exactamente con entrenamiento. En la partición por días, entrenar de lunes a miércoles y evaluar jueves y viernes redujo la sensibilidad de QRDQN al 50,12 %, con una FPR del 4,9585 %. Para estimar la incertidumbre en la partición aleatoria, mantuve fijo el modelo y remuestreé sus predicciones por clase. En la captura reservada de PortScan, ambos modelos omitieron más del 99,9 % de los ataques.

### 5. Evaluación de laboratorio

Para la prueba de laboratorio volví a usar el QRDQN que había entrenado en la partición aleatoria completa. Sobre dos millones de flujos de un laboratorio doméstico cerrado, su sensibilidad fue de 0,98359 y su FPR del 0,77987 %. El operador generó y etiquetó el tráfico según la intención de cada actividad. Las decisiones se registraron offline y la validez externa es limitada. Una evaluación posterior con otros datos requerirá su propio protocolo y resultados.

### 6. Campaña final y cierre

El estudio reúne una sola evaluación experimental con varios análisis complementarios: partición aleatoria completa, partición por días, presupuestos de entrenamiento, sensibilidad a la semilla, cuatro capturas reservadas, comparaciones emparejadas con Random Forest y evaluación de laboratorio. La configuración de QRDQN se mantiene documentada para interpretar la política y sus costes. El sistema permite estudiar una decisión sensible al coste en condiciones reproducibles y observar cuánto cambia el rendimiento al cambiar la exigencia y el origen de los datos.

## Adaptar el tiempo disponible

- **Un minuto.** Presenta la pregunta, el vector de flujo, la decisión sensible al coste y la diferencia entre la partición aleatoria completa, la partición por días y la evaluación de laboratorio.
- **Cinco minutos.** Añade la intuición de QRDQN, el motivo de `gamma = 0`, la comparación con Random Forest y los límites de la evaluación aleatoria y por días.
- **Veinte minutos.** Amplía la explicación del escalado, los duplicados, los controles de la campaña y sus resultados por partición. Usa una figura de trazabilidad para recorrer desde la partición hasta el artefacto.

Contrasta el guion con los [resultados por ejecución](../results.md), el [protocolo experimental](../../memoria/capitulos/protocolo_experimental.tex) y la [procedencia de la captura](../../pcaps/README.md).
