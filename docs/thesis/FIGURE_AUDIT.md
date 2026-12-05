# Figuras y fuentes de la memoria

## Evaluación

Las nueve figuras de evaluación proceden de las tablas validadas de la campaña. El [manifiesto editorial](../../memoria/figuras/evaluacion/figure_manifest.json) identifica cada PDF, las entradas y sus sumas SHA-256.

| Figura | Qué representa | Fuente |
| --- | --- | --- |
| [Matriz de confusión](../../memoria/figuras/evaluacion/matriz_confusion.pdf) | Recuentos y porcentajes sobre los 566.149 flujos de prueba de la partición aleatoria completa. | [main.json](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/main.json) |
| [Intervalos bootstrap](../../memoria/figuras/evaluacion/intervalos_bootstrap.pdf) | Intervalos del 95 % al remuestrear las predicciones del QRDQN principal. | [main_bootstrap_ci.json](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/main_bootstrap_ci.json) |
| [Coincidencias exactas](../../memoria/figuras/evaluacion/coincidencias_exactas.pdf) | Filas de prueba cuyas características coinciden exactamente con las de alguna fila de entrenamiento. | [main_duplicate_analysis.json](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/main_duplicate_analysis.json) |
| [Partición por días](../../memoria/figuras/evaluacion/particion_por_dias.pdf) | Sensibilidad, F1 de ataque y exactitud balanceada al evaluar jueves y viernes. | [day_split.json](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/day_split.json) |
| [Capturas reservadas](../../memoria/figuras/evaluacion/capturas_reservadas.pdf) | F1 de ataque de QRDQN y Random Forest en cada uno de los cuatro archivos reservados. | [qrdqn_vs_rf.csv](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/qrdqn_vs_rf.csv) |
| [QRDQN y Random Forest](../../memoria/figuras/evaluacion/comparacion_qrdqn_rf.pdf) | Sensibilidad y F1 de ataque en las siete comparaciones emparejadas. | [qrdqn_vs_rf.csv](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/qrdqn_vs_rf.csv) |
| [Tamaño de entrenamiento](../../memoria/figuras/evaluacion/tamano_entrenamiento.pdf) | F1 de ataque y sensibilidad al variar conjuntamente filas y pasos. | [size_ladder.json](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/size_ladder.json) |
| [Semillas del modelo](../../memoria/figuras/evaluacion/semillas_modelo.pdf) | F1 de ataque y sensibilidad para cinco semillas con el mismo millón de filas. | [seed_sensitivity.json](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/seed_sensitivity.json) |
| [Evaluación de laboratorio](../../memoria/figuras/evaluacion/inferencia_laboratorio.pdf) | Métricas y diagnósticos de los flujos de la captura privada. | [phase2_fresh_main.json](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/phase2_fresh_main.json) |

## Entrenamiento y recursos

Para localizar los datos, seguir `artifact_dir` desde la tabla hasta el intento aceptado. El [generador](../../scripts/make_training_figures.py) verifica los tiempos y lee los escalares `rollout/ep_rew_mean`, `train/loss` y `rollout/exploration_rate` de los archivos exportados por TensorBoard. El [manifiesto de entrenamiento](../../memoria/figuras/entrenamiento/manifest.json) vincula las siete salidas con la campaña.

| Figura | Qué representa | Fuente |
| --- | --- | --- |
| [Retorno episódico](../../memoria/figuras/entrenamiento/aprendizaje_retorno.pdf) | Media móvil de hasta 100 episodios en la partición aleatoria completa y en la partición por días. | [Partición aleatoria](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/main.json) · [Días](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/day_split.json) |
| [Pérdida y exploración](../../memoria/figuras/entrenamiento/aprendizaje_perdida_exploracion.pdf) | Series de pérdida y tasa de exploración de ambos entrenamientos completos. | [Partición aleatoria](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/main.json) · [Días](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/day_split.json) |
| [Una captura reservada](../../memoria/figuras/entrenamiento/aprendizaje_escenarios.pdf) | Retorno en entrenamiento para cada uno de los cuatro archivos reservados. | [Capturas](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/targeted_holdouts.json) |
| [Duración de entrenamiento](../../memoria/figuras/entrenamiento/aprendizaje_tiempos.pdf) | Minutos de la fase de entrenamiento tomados de los archivos `timing.json` de las siete parejas. | [Parejas](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/qrdqn_vs_rf.csv) |
| [Seis presupuestos](../../memoria/figuras/entrenamiento/aprendizaje_escala.pdf) | Retorno por paso observado. El presupuesto completo reutiliza el QRDQN principal. | [Tamaños](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/size_ladder.json) |
| [Cinco semillas](../../memoria/figuras/entrenamiento/aprendizaje_semillas.pdf) | Retorno por paso y desviación respecto a la mediana. La semilla 42 reutiliza el entrenamiento de un millón de filas. | [Semillas](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/seed_sensitivity.json) |
| [Uso y potencia de la GPU](../../memoria/figuras/entrenamiento/aprendizaje_gpu.pdf) | 254 muestras del QRDQN principal. El eje temporal mide minutos desde la primera muestra. | [Telemetría](../../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/qrdqn_main_random_full_s42_m42/attempt-1/system_metrics.csv) |

## Generación para revisión

Desde la raíz del repositorio, ejecutar en PowerShell con uv y el entorno bloqueado del proyecto. Los escalares deben estar materializados o disponibles en el almacén local de Git LFS. Cada ejecución crea sus figuras en un directorio de revisión nuevo.

```powershell
$reviewDir = Join-Path 'scratch' ('figuras-' + [guid]::NewGuid().ToString('N'))
$tables = 'runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z'
uv run --locked python scripts/make_final_campaign_thesis_figures.py --editorial --aggregate-dir $tables --output-dir "$reviewDir/evaluacion"
uv run --locked python scripts/make_training_figures.py --output-dir "$reviewDir/entrenamiento"
```

Los PDF publicados se verifican contra sus propios manifiestos. En la reproducción local, las 16 figuras presentaron el mismo texto y los mismos píxeles a 150 ppp que las copias versionadas, con sumas SHA-256 distintas. El [manifiesto de las figuras originales de campaña](../../memoria/figuras/final_campaign/figure_manifest.json) conserva las referencias que utiliza el [generador editorial](../../scripts/make_final_campaign_thesis_figures.py).
