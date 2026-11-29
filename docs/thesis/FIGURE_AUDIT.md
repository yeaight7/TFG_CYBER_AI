# Thesis figure audit

## Evaluation figures

The manuscript uses nine editorial figures from the final campaign. They summarize the complete random partition, fixed-test uncertainty, exact feature overlap, day-based partition, four reserved captures, matched QRDQN/Random Forest results, training-size budgets, model-seed sensitivity and laboratory evaluation. The editorial PDFs and their manifest are in [`memoria/figuras/evaluacion/`](../../memoria/figuras/evaluacion/).

Reproduce the nine PDFs from the validated campaign aggregate with the same generator and arguments:

```powershell
python scripts/make_final_campaign_thesis_figures.py --editorial --aggregate-dir runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z --output-dir memoria/figuras/evaluacion
```

| Manuscript figure | Plotted data and source |
|---|---|
| [Confusion matrix](../../memoria/figuras/evaluacion/matriz_confusion.pdf) | Counts and percentages of the complete test partition from `main.json`. |
| [Bootstrap intervals](../../memoria/figuras/evaluacion/intervalos_bootstrap.pdf) | Fixed-test estimates and 95% stratified bootstrap intervals from `main_bootstrap_ci.json`. |
| [Exact feature matches](../../memoria/figuras/evaluacion/coincidencias_exactas.pdf) | Exact feature overlap between training and test from `main_duplicate_analysis.json`. |
| [Day-based partition](../../memoria/figuras/evaluacion/particion_por_dias.pdf) | Attack recall, attack F1 and balanced accuracy from `day_split.json`. |
| [Reserved captures](../../memoria/figuras/evaluacion/capturas_reservadas.pdf) | Matched attack F1 across four reserved CICIDS2017 captures from `qrdqn_vs_rf.csv`. |
| [Matched QRDQN and Random Forest](../../memoria/figuras/evaluacion/comparacion_qrdqn_rf.pdf) | Attack recall and F1 across seven matched partitions from `qrdqn_vs_rf.csv`. |
| [Training-size budgets](../../memoria/figuras/evaluacion/tamano_entrenamiento.pdf) | QRDQN attack F1 and recall under the proportional budgets in `size_ladder.json`. |
| [Model-seed sensitivity](../../memoria/figuras/evaluacion/semillas_modelo.pdf) | Attack F1 and recall for seeds 42–46 at one million training rows from `seed_sensitivity.json`. |
| [Laboratory evaluation](../../memoria/figuras/evaluacion/inferencia_laboratorio.pdf) | Offline capture metrics and scaling diagnostics from `phase2_fresh_main.json`. |

The editorial figure manifest records the input and output checksums at [`memoria/figuras/evaluacion/figure_manifest.json`](../../memoria/figuras/evaluacion/figure_manifest.json). The campaign specification and accepted aggregates remain available at [`experiments/final_experiment_campaign.json`](../../experiments/final_experiment_campaign.json) and [`runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/`](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/).

The confusion matrix uses raw counts for shading and each cell's share of the complete test set for percentage labels. The archived campaign figures and manifest remain at their original paths under [`memoria/figuras/final_campaign/`](../../memoria/figuras/final_campaign/) and [`memoria/figuras/figures_manifest.json`](../../memoria/figuras/figures_manifest.json); they are retained for provenance, not used as the current manuscript figures.

## Training and resource figures

Seven additional vector figures use accepted campaign attempts. The renderer checks the aggregate inventory, attempt manifests, hashes of scalar exports and telemetry, and the agreement between aggregate timings and each attempt's `timing.json`. From the repository root, run `python scripts/make_training_figures.py` with the project dependencies and Matplotlib installed. Scalar CSVs may be materialized or present in the local Git LFS object store. [Renderer](../../scripts/make_training_figures.py) · [Output checksums](../../memoria/figuras/entrenamiento/manifest.json)

| Figure | Training records and interpretation |
|---|---|
| [Return on complete random and day-based partitions](../../memoria/figuras/entrenamiento/aprendizaje_retorno.pdf) | `rollout/ep_rew_mean` for the principal QRDQN model and the day-based partition. Each point summarizes up to 100 completed episodes from the training partition. |
| [Quantile loss and exploration](../../memoria/figuras/entrenamiento/aprendizaje_perdida_exploracion.pdf) | `train/loss` and `rollout/exploration_rate` from both full-data runs. The shared exploration series is checked for equality. |
| [Returns with one capture reserved](../../memoria/figuras/entrenamiento/aprendizaje_escenarios.pdf) | Four QRDQN return series from the attempts in `targeted_holdouts.json`. Detection metrics on each reserved capture are reported separately. |
| [Training durations](../../memoria/figuras/entrenamiento/aprendizaje_tiempos.pdf) | Seven matched pairs from `qrdqn_vs_rf.csv`. Elapsed minutes come from the training phase of each attempt. |
| [Six training budgets](../../memoria/figuras/entrenamiento/aprendizaje_escala.pdf) | Return by observed step from `size_ladder.json`; the complete-budget point reuses the principal QRDQN model. The shortest run has three return records. |
| [Five model seeds](../../memoria/figuras/entrenamiento/aprendizaje_semillas.pdf) | Return from five `seed_sensitivity.json` attempts, reusing the one-million-row run for seed 42. The second panel shows each seed's deviation from the median at the same recorded step. |
| [GPU use and power](../../memoria/figuras/entrenamiento/aprendizaje_gpu.pdf) | The 254 timestamped device samples in the complete-random-partition attempt's `system_metrics.csv`. The horizontal axis measures elapsed minutes from the first sample. |

## Provenance and verification

- Quantitative geometry is rendered programmatically from validated campaign JSON, CSV and run artifacts. Preserve the declared source file, run configuration, metric and split when checking a plotted claim.
- Archived development figures remain available at their original paths through [`memoria/figuras/figures_manifest.json`](../../memoria/figuras/figures_manifest.json). They are not evidence for the current evaluation results.
- Inspect caption provenance, readable labels and typography in the built PDF. Keep the complete random partition, day-based partition, reserved captures and laboratory evaluation clearly distinguished.
