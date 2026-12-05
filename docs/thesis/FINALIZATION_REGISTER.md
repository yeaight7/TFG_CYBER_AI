# Registro de finalización de la memoria

## Estado y copias

La [fuente canónica](../../memoria/memoria.tex) describe la campaña oficial y su evaluación de laboratorio. El [PDF versionado](../../memoria/memoria.pdf) tiene 188 páginas. El borrador local de revisión, `scratch/memoria-final-20261128/memoria.pdf`, tiene 184. El depósito formal está pendiente.

## Cambios pendientes en la memoria

- [ ] En «Planificación temporal», eliminar de la tabla los hitos «Experimentos preliminares A/B/C», «Captura y pruebas de laboratorio», «Prueba de entrenamiento de QRDQN» y «Pruebas de validación y de Random Forest». Eliminar las mismas entradas de la figura. Conservar la firma, la reunión de inicio, las cinco entregas contractuales y la ejecución oficial del 28–29 de noviembre. [Capítulo de objetivos](../../memoria/capitulos/objetivos_y_alcance.tex) · [Fuente del Gantt](../../memoria/figuras/f1_gantt.tex)
- [ ] En OBJ-08, describir la evaluación de laboratorio en pasado y presentar sus métricas con la población y el etiquetado de esa captura. Precisar que se aplicaron los percentiles de entrenamiento antes del escalador del QRDQN principal y que `clip_z` quedó desactivado. [Objetivos específicos](../../memoria/capitulos/objetivos_y_alcance.tex) · [Configuración aceptada](../../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/phase2_fresh_main/attempt-1/config.json)
- [ ] En las entradas «Recorte por percentiles» y «Recorte por z-score», distinguir la transformación que recibió la captura de la opción de recorte posterior que admite el programa. [Glosario](../../memoria/capitulos/glosario.tex)
- [ ] En [`resultados.tex`, QRDQN y Random Forest por partición](../../memoria/capitulos/resultados.tex), aclarar «un modelo por familia»: hay un modelo de cada familia para cada uno de cuatro archivos reservados, entrenado con los otros siete. Los archivos contienen tráfico benigno y ataques. Distinguir esto del análisis por familia de ataque excluido en RES-D2; no presentarlo como ocho pliegues exhaustivos.
- [ ] En «Inferencia en la captura de laboratorio» y en el párrafo sobre trabajo futuro de las conclusiones, formular una posible réplica en condicional. La evaluación registrada corresponde a `phase2_fresh_main/attempt-1`. Para incorporar otra, identificar su ejecución, entrada, modelo y resultados. [Resultados](../../memoria/capitulos/resultados.tex) · [Conclusiones](../../memoria/capitulos/conclusiones.tex)
- [ ] En «Código, revisión y datos» del anexo A, enlazar la tabla de hashes y el orden de lectura, e identificar la revisión `529d6f8`. En «Caché canónica sin escalar» y «Agregación y generación de figuras», sustituir los marcadores entre ángulos por los comandos de las guías con rutas de revisión nuevas. [Anexo A](../../memoria/capitulos/anexo_a_reproducibilidad.tex) · [Reproducibilidad](../reproducibility.md#official-campaign-split) · [Figuras](FIGURE_AUDIT.md)
- [ ] Verificar la bibliografía de [`memoria.bib`](../../memoria/memoria.bib) contra publicaciones originales, en especial trabajos RL–IDS y referencias ambiguas. Distinguir CICIDS2017 original de versiones reetiquetadas y ajustar las afirmaciones de novedad a la contribución evaluada.

## Comprobaciones antes del depósito

- [ ] El autor confirma la fecha oficial; la [portada](../../memoria/capitulos/portada.tex) indica noviembre de 2026 y «Borrador de trabajo».
- [ ] Reconstruir con pdfLaTeX y Biber en un directorio de revisión fuera de `memoria/`; comprobar errores, referencias, bibliografía, advertencias, figuras y páginas representativas. No sobrescribir el PDF versionado sin decisión explícita.
- [ ] Verificar cifras y figuras frente a los agregados y los intentos aceptados. Mantener visibles el bandido contextual, el solapamiento de filas, el bootstrap con modelo fijo, la variación de filas y pasos en la escalera y la validez limitada del laboratorio. Consultar la [auditoría de figuras](FIGURE_AUDIT.md).
- [ ] Realizar comprobaciones de impresión, accesibilidad y formato de entrega sobre la copia aprobada para depósito.

Los [resultados aceptados](../results.md) permiten comprobar las cifras de cada comparación. La [ficha de la captura](../../pcaps/README.md) identifica el fichero de entrada y explica cómo se asignaron sus etiquetas.
