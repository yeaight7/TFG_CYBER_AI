# Guía técnica para preparar la defensa

Usa el [banco de preguntas](Preguntas-del-Tutor-para-verificar-comprension-del-alumno.md) antes de consultar las respuestas. Si das una cifra, acompáñala de la partición, la ejecución y el límite de la comparación.

## Respuestas por tema

| Preguntas | Qué explicar | Error que conviene detectar |
| --- | --- | --- |
| 1–5 · Alcance | Cada observación es un flujo. Las acciones experimentales son `0 = PERMIT` y `1 = BLOCK`. La contribución es integrar una representación canónica, una función de coste y una evaluación trazable. | Confundir la acción registrada con un bloqueo de red o atribuir novedad al algoritmo. |
| 6–10 · Tráfico y datos | Un flujo resume paquetes de una comunicación mediante características de volumen, duración, dirección y tiempos. CICIDS2017 es un entorno de benchmark con registros repetidos, posibles problemas de etiquetado y un dominio acotado. IP, marcas temporales absolutas e identificadores pueden dar atajos. | Inferir seguridad en producción a partir de un resultado interno. |
| 11–15 · Preprocesamiento | El esquema fija 76 valores y 76 indicadores de presencia de columna tras la limpieza. En CICIDS2017 están presentes las 76 columnas. Un campo sin correspondencia se imputa y su indicador vale cero. El escalador se ajusta solo con entrenamiento y se reutiliza en prueba e inferencia. | Interpretar la máscara como indicador de cada celda nula o ajustar el escalador antes de dividir. |
| 16–20 · Formulación | El flujo es el contexto. El entorno usa la etiqueta para asignar recompensa y el agente aprende un valor por acción. Los flujos son registros estáticos y la acción carece de efectos sobre observaciones posteriores. Con `gamma = 0`, el objetivo usa solo la recompensa inmediata. | Presentar el banco de registros como una red que responde a las acciones del agente. |
| 21–25 · Costes | Detectar un ataque vale 1,5. Un falso positivo vale −2, un falso negativo −5 y un verdadero negativo 0. Para evitar ataques omitidos hay que mirar sensibilidad de ataque y FNR junto a FPR, prevalencia y coste. | Usar exactitud global para defender un buen equilibrio. Los pesos son supuestos del experimento. |
| 26–30 · QRDQN | DQN estima el retorno esperado. QRDQN aprende un conjunto de cuantiles y usa su media para elegir la acción. La pérdida de Huber cuantílica pondera el error según el cuantil e incluye una región suave alrededor de cero. Replay y red objetivo son componentes del algoritmo, aunque el término futuro se anule en este perfil. | Confundir cuantiles de recompensa con probabilidades calibradas de ataque, o asumir superioridad por usar RL. |
| 31–35 · Random Forest | Comparar sobre la misma partición y representación, con igual definición de positivos y métricas. Valorar también recursos, tiempo y errores. Un bosque más preciso o más barato puede ser la opción preferible. | Extrapolar superioridad de un modelo a todas las particiones. |
| 36–40 · Validación | La partición aleatoria completa mide rendimiento interno y admite solapamiento de filas. La partición por días y las cuatro capturas reservadas son pruebas más exigentes dentro de CICIDS2017. La evaluación de laboratorio prueba inferencia offline con cambio de dominio y alcance limitado. | Presentar las cuatro capturas como ocho pliegues exhaustivos o tratar las etiquetas del operador como verificación externa. |
| 41–45 · Discusión | Explicar duplicados, cambio de dominio, la falta de dinámica secuencial y la pérdida de tipos de ataque al binarizar. El experimento estudia un prototipo de decisión offline. | Formular una promesa operativa sin evidencia de tráfico, costes y errores en ese entorno. |
| 46–50 · Juicio crítico | Defender una decisión concreta, decir qué alternativa consideraste y explicar qué resultado cambiaría tu interpretación. Por ejemplo, un Random Forest más estable en evaluaciones emparejadas reduciría la justificación empírica de QRDQN. | Repetir definiciones sin vincularlas a decisiones, datos o artefactos. |

## Cómo responder sobre resultados

- **Partición aleatoria completa.** El QRDQN principal alcanzó F1 de ataque 0,98284 en 566.149 flujos de prueba; Random Forest obtuvo 0,99665 en la misma partición. El 24,8535 % de las filas de prueba coincide exactamente con entrenamiento, incluido el 39,9161 % de los ataques.
- **Controles y partición por días.** Al recargar el modelo y el escalador se reprodujeron las predicciones originales; el control con etiquetas de entrenamiento barajadas obtuvo sensibilidad de ataque 0,00100. En la partición por días, QRDQN detectó el 50,12 % de los ataques con FPR del 4,9585 %; Random Forest detectó el 8,14 % con FPR del 0,0994 %.
- **Capturas reservadas.** En PortScan, QRDQN detectó 141 de 158.930 ataques y Random Forest 150; ambos omitieron más del 99,9 %. Son resultados sobre ese archivo reservado, no una evaluación exhaustiva de todas las capturas.
- **Variabilidad.** En la partición aleatoria completa se mantuvo fijo el modelo y se remuestrearon por clase los pares de etiqueta y predicción. El análisis de sensibilidad a la semilla usa cinco entrenamientos con un millón de filas y 1.324.741 pasos solicitados, sobre la misma partición. Ese análisis describe variación de entrenamiento bajo un presupuesto fijo.
- **Evaluación de laboratorio.** Con el modelo de la partición aleatoria completa congelado, se clasificaron dos millones de flujos etiquetados según la actividad prevista por el operador: sensibilidad 0,98359 y FPR 0,77987 %. Es inferencia offline sobre una captura reservada, con validez externa limitada.
- **Trazabilidad.** Cada cifra debe poder vincularse al diseño de la partición, la configuración de QRDQN, las métricas y los artefactos de reproducción.

## Práctica con un tutor

> Haz una pregunta del banco cada vez y espera mi respuesta. Pídeme que justifique una decisión concreta y que cite evidencia cuando dé una cifra. Evalúa precisión técnica, trazabilidad y claridad de 0 a 2 en cada dimensión. Indica mi error más importante, haz una repregunta y ofrece una respuesta breve después de mi segundo intento. Distingue los resultados de campaña, sus particiones y el alcance de laboratorio.

| Puntos | Precisión técnica | Trazabilidad | Claridad |
| --- | --- | --- | --- |
| 0 | La afirmación central es incorrecta. | La cifra o el resultado carecen de fuente. | La respuesta no resuelve la pregunta. |
| 1 | La idea es correcta con una omisión material. | Se cita una fuente sin identificar bien el protocolo o sus límites. | La idea se entiende con ayuda. |
| 2 | La explicación incluye el mecanismo y su alcance. | La afirmación se vincula a la evidencia adecuada y se acota. | La respuesta es concreta y explica por qué. |

## Glosario de repaso

- **Esquema canónico.** Orden y significado común de las características. El adaptador traduce cada origen a esa representación.
- **Cambio de dominio.** Variación en datos y condiciones entre la evaluación de origen y otro día, captura o laboratorio.
- **Fuga y solapamiento.** La fuga introduce información que no estaría disponible al decidir. Una coincidencia exacta entre entrenamiento y prueba reduce la independencia del test; el análisis de duplicados cuantifica esa amenaza.
- **FNR y FPR.** Fracción de ataques permitidos y fracción de benignos bloqueados, respectivamente. La sensibilidad de ataques equivale a uno menos FNR.
- **Bandido contextual.** Una decisión por contexto con recompensa inmediata. En este experimento el flujo siguiente se elige independientemente de la acción.
- **Cuantil.** Valor por debajo del cual cae una fracción determinada de una distribución. La media de los cuantiles estimados aproxima el valor esperado usado para decidir.
- **Configuración de QRDQN.** Conjunto de hiperparámetros fijados para entrenar el agente; no es una etiqueta del modelo ni una medida de rendimiento.

Consulta los [resultados](../results.md), la [matriz congelada](../../experiments/final_experiment_campaign.json), el [protocolo de la memoria](../../memoria/capitulos/protocolo_experimental.tex) y la [procedencia de los flujos](../../pcaps/README.md).
