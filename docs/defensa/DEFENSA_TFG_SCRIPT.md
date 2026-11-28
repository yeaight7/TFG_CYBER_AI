# Guion oral de la defensa

## Exposición principal

### 1. Problema y aportación

El trabajo estudia cómo aprender una decisión binaria sobre un flujo de red cuando permitir un ataque y bloquear tráfico benigno tienen costes diferentes. La aportación es un procedimiento reproducible que conecta la representación del flujo, una política sensible al coste y una evaluación con diferentes grados de dificultad.

### 2. Datos y representación

Utilizo CICIDS2017 como banco de pruebas. El adaptador convierte cada flujo a 76 características canónicas y añade 76 indicadores de presencia. El escalador se ajusta con el entrenamiento de cada partición. La máscara señala qué columnas de origen están disponibles. En CICIDS2017, donde el mapeo cubre las 76 características, los indicadores son constantes tras la limpieza. Excluyo identificadores y campos que pueden revelar la etiqueta de forma espuria.

### 3. Decisión y aprendizaje

El entorno presenta un flujo y devuelve una recompensa por permitirlo o bloquearlo. La recompensa premia detectar un ataque con 1,5, penaliza bloquear un benigno con −2 y penaliza permitir un ataque con −5. Permitir un benigno tiene valor cero. QRDQN estima cuantiles de la recompensa asociada a cada acción y decide a partir de su valor medio. Uso `gamma = 0` porque mi decisión no cambia el siguiente flujo. La formulación equivale a un bandido contextual sensible al coste. Random Forest permite preguntar si el método aporta algo frente a una alternativa tabular sólida.

### 4. Evidencia histórica y sus límites

En la ejecución histórica MAIN, sobre 566.149 filas de prueba de una partición aleatoria, obtuve 0,99381 de exactitud, 0,99536 de sensibilidad para ataques y 0,98445 de F1 de ataque. Son resultados internos. El 24,86 % de las filas de prueba coincidía exactamente con alguna fila de entrenamiento, y la proporción llegaba al 40,12 % entre los ataques de prueba. La comprobación C, con separación por días y una red proxy de menor presupuesto, obtuvo 0,52954 de sensibilidad para ataques. Los intervalos bootstrap describen la precisión de muestreo de la evaluación de un modelo fijo.

### 5. Evaluación de laboratorio

La segunda fase aplica el modelo y su escalador a flujos extraídos de paquetes capturados en un laboratorio doméstico cerrado. El operador generó el tráfico y lo etiquetó según la intención de cada actividad. La inferencia produce decisiones y diagnósticos en archivos. La evaluación tiene validez externa limitada.

### 6. Campaña final y cierre

El protocolo preparado separa la nueva ejecución MAIN de la histórica e incluye la partición completa por días, una escalera de tamaños, cinco semillas con presupuesto fijo, cuatro CSV retenidos, comparaciones emparejadas con Random Forest y controles auxiliares. Solo incorporaré cifras finales cuando existan artefactos completos y validados. El sistema permite estudiar una decisión sensible al coste en condiciones reproducibles y observar cuánto cambia el rendimiento cuando aumenta la exigencia de la partición.

## Adaptar el tiempo disponible

- **Un minuto.** Presenta la pregunta, el vector de flujo, la decisión sensible al coste y la diferencia entre evaluación aleatoria, por días y de laboratorio.
- **Cinco minutos.** Añade la intuición de QRDQN, el motivo de `gamma = 0`, la comparación con Random Forest y los límites de la evidencia histórica.
- **Veinte minutos.** Amplía la explicación del escalado, los duplicados, las comprobaciones A/B/C y la separación entre evidencia histórica y campaña final. Usa una figura de trazabilidad para recorrer desde la partición hasta el artefacto.

Contrasta el guion con los [resultados por ejecución](../results.md), el [protocolo experimental](../../memoria/capitulos/protocolo_experimental.tex) y la [procedencia de la captura](../../pcaps/README.md).
