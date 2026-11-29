# Thesis figure audit

## Final campaign manuscript figures

Nine evaluation figures summarize campaign `final-experiment-v1-20261128T163450Z`. The renderer reads the validated campaign aggregates, and the figure manifest records the input and output checksums. [Renderer](../../scripts/make_final_campaign_thesis_figures.py) · [Validated aggregates](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/) · [November figure manifest](../../memoria/figuras/final_campaign/figure_manifest.json)

| Manuscript figure | Plotted data and source |
|---|---|
| [MAIN confusion matrix](../../memoria/figuras/final_campaign/final_main_confusion_matrix.pdf) | Counts and whole-test percentages from `main.json`. |
| [MAIN bootstrap intervals](../../memoria/figuras/final_campaign/final_main_bootstrap_intervals.pdf) | Fixed-test estimates and 95% stratified bootstrap intervals from `main_bootstrap_ci.json`. |
| [MAIN duplicate analysis](../../memoria/figuras/final_campaign/final_main_duplicate_analysis.pdf) | Exact feature duplicates and training/test overlap from `main_duplicate_analysis.json`. |
| [Full day split](../../memoria/figuras/final_campaign/final_day_generalisation.pdf) | Matched attack recall, attack F1 and balanced accuracy from `day_split.json`. |
| [Training-size ladder](../../memoria/figuras/final_campaign/final_size_ladder.pdf) | QRDQN attack F1 and recall under the proportional training budgets in `size_ladder.json`. |
| [Model-seed sensitivity](../../memoria/figuras/semillas_modelo.pdf) | Attack F1 and recall for seeds 42–46 at 1M training rows from `seed_sensitivity.json`. The manuscript renderer places the legend above the axes. The [archived figure](../../memoria/figuras/final_campaign/final_seed_sensitivity.pdf) retains the campaign checksum. |
| [Targeted holdouts](../../memoria/figuras/final_campaign/final_targeted_holdouts.pdf) | Matched attack F1 across the four retained CSVs from `qrdqn_vs_rf.csv`. |
| [Matched QRDQN and Random Forest](../../memoria/figuras/final_campaign/final_qrdqn_vs_rf.pdf) | Attack recall and F1 across all matched partitions from `qrdqn_vs_rf.csv`. |
| [Phase 2 offline inference](../../memoria/figuras/final_campaign/final_phase2_diagnostics.pdf) | Lab-capture metrics and available scaling diagnostics from `phase2_fresh_main.json`. |

The campaign MAIN matrix uses raw counts for shading and each cell's share of the full test set for percentage labels. The development-run matrices use row-normalised shading and percentages within each true class.

The artifact appendix lists the development runs. The archived figure manifest records the source data for figures F8–F15. [Artifact appendix](../../memoria/capitulos/anexo_d_artefactos.tex) · [Archived figure manifest](../../memoria/figuras/figures_manifest.json)

Figure 5.1 groups the campaign design by evaluation setting. Its accompanying text identifies the two reused QRDQN runs. [Vector diagram](../../memoria/figuras/f18_campana_final.tex) · [Campaign specification](../../experiments/final_experiment_campaign.json)

## Training and resource figures

Seven additional vector figures use the accepted attempts of the same campaign. The renderer checks the aggregate inventory, the attempt manifests and the hashes of the scalar exports and telemetry it reads. For duration comparisons it also checks each aggregate timing against its attempt’s `timing.json`. From the repository root, run `python scripts/make_training_figures.py` with the project dependencies and Matplotlib installed. The scalar CSVs may be materialized or present in the local Git LFS object store. [Renderer](../../scripts/make_training_figures.py) · [Output checksums](../../memoria/figuras/entrenamiento/manifest.json)

| Figure | Training records and interpretation |
|---|---|
| [Return on the two full splits](../../memoria/figuras/entrenamiento/aprendizaje_retorno.pdf) | `rollout/ep_rew_mean` from the MAIN and the full day split. Each point summarizes up to 100 completed episodes from the training partition. |
| [Quantile loss and exploration](../../memoria/figuras/entrenamiento/aprendizaje_perdida_exploracion.pdf) | `train/loss` and `rollout/exploration_rate` from both full runs. The shared exploration series is checked for equality. |
| [Returns with one CSV held out](../../memoria/figuras/entrenamiento/aprendizaje_escenarios.pdf) | Four QRDQN return series from the attempts in `targeted_holdouts.json`. The corresponding held-out test metrics appear separately in the chapter. |
| [Training durations](../../memoria/figuras/entrenamiento/aprendizaje_tiempos.pdf) | Seven pairs from `qrdqn_vs_rf.csv`. Elapsed minutes come from the training phase of each attempt. |
| [Six training budgets](../../memoria/figuras/entrenamiento/aprendizaje_escala.pdf) | Return by observed step from `size_ladder.json`, with the full ladder point resolved to the MAIN. The shortest run has three return records. |
| [Five model seeds](../../memoria/figuras/entrenamiento/aprendizaje_semillas.pdf) | Return from the five `seed_sensitivity.json` attempts, reusing the 1M ladder attempt for seed 42. The second panel shows each seed’s deviation from the median at the same recorded step. |
| [GPU use and power](../../memoria/figuras/entrenamiento/aprendizaje_gpu.pdf) | The 254 timestamped device samples in the MAIN’s `system_metrics.csv`. The horizontal axis measures elapsed minutes from the first sample. |

## Archived September supervision audit

This audit records the figure decisions for the 2026-09-01 supervision draft, before the November campaign.

| Figure or asset | Decision | Reason / action |
|---|---|---|
| F1 project Gantt | IMPROVE | Extended through final-campaign preparation and the supervision draft; final campaign is not shown as completed. |
| F2 system pipeline | IMPROVE | Added the unscaled cache, split/model boundary, train-only scaler, schema 3.0 artifacts, and reuse by Phase 2. |
| F3 agent--environment interaction | KEEP | Clear statement of the binary action and reward semantics; still matches the implementation. |
| F4 canonical observation | KEEP | Concise explanation of the stable 76+76 contract. |
| F5 QRDQN architecture | KEEP | Still matches the frozen `main-v1` network; caption now treats it as profile architecture rather than final-run evidence. |
| F6 CICIDS2017 day composition | KEEP | Artifact-backed dataset context that explains why day separation is meaningful. |
| F7 historical random-split balance | REMOVE FROM MANUSCRIPT | Correct but redundant with prose and not necessary in the final evidence hierarchy; source asset is retained for auditability. |
| F8 historical MAIN training curves | KEEP | Useful process evidence, now labelled historical and not used to claim final convergence. |
| F9 historical MAIN confusion matrix | KEEP | Compact historical reference; final MAIN will receive a newly generated matrix. |
| F10 historical bootstrap intervals | KEEP | Explains fixed-test precision; explicitly not training-seed variance. |
| F11 historical Check C matrix | KEEP TEMPORARILY | Documents the proxy that motivated the full day run; expected to be relegated or removed after final day evidence exists. |
| F12 historical duplicate analysis | KEEP | Material threat-to-validity evidence, clearly scoped to the historical split. |
| F13 historical QRDQN--RF comparison | REPLACE | Removed the unmatched LOO panel and the vertical “pending GPU” mark; now shows only the two historical partitions with an explicit proxy note. |
| F14 historical RF day matrix | KEEP TEMPORARILY | Helps explain the historical RF failure mode; reconsider after the matched final day figure exists. |
| F15 historical Phase 2 diagnostics | KEEP TEMPORARILY | Useful pipeline evidence with limited external validity; final fresh inference will replace it. |
| Synthetic exploratory learning curve (`f16_curva_aprendizaje_exploratoria*`) | REMOVE | Unused and explicitly non-empirical; unsuitable for a quantitative thesis figure. |
| F16 validation ladder | REPLACE | Rebuilt without historical metric callouts as a generalisation hierarchy plus orthogonal size/seed stability study. |
| Synthetic estimated learning curve (`f17_curva_aprendizaje_estimacion_no_empirica*`) | REMOVE | Unused fabricated/interpolated geometry; no place in the manuscript. |
| F17 Phase 2 pipeline | REPLACE | Rebuilt around the fresh MAIN contract, hashes, no scaler refit, diagnostics, and offline-only output. |
| F18 final campaign overview | ADD | Explains MAIN, day, ladder, seeds, holdouts, RF, aliases, and auxiliaries more clearly than prose alone. |
| F19 evidence traceability | ADD | Shows the fail-closed route from frozen specification to a thesis claim. |

### Figures proposed in the September draft

The supervision draft deferred these figures until a complete aggregate existed:

- fresh MAIN training curves and confusion matrix;
- fresh MAIN bootstrap intervals and duplicate analysis;
- full day-split QRDQN/RF comparison and final day confusion matrix;
- size-ladder learning curve;
- model-seed sensitivity distribution;
- four targeted-holdout comparison with support/prevalence context;
- matched QRDQN--Random Forest generalisation comparison;
- fresh Phase 2 metrics and distribution diagnostics.

All quantitative geometry must be rendered programmatically from validated JSON/CSV/run artifacts. Conceptual figures F1--F5 and F16--F19 encode design or relationships, not measured values.

### Provenance and verification

- Historical data figures come from the committed artifacts via [make_thesis_figures.py](../../scripts/make_thesis_figures.py). The [figure manifest](../../memoria/figuras/figures_manifest.json) records source files and plotted values. Verify each retained entry exists and review the values against its source. F8 uses the exported TensorBoard scalar CSVs for the historical MAIN.
- Final figures come from the validated aggregate via [make_final_campaign_thesis_figures.py](../../scripts/make_final_campaign_thesis_figures.py). Render to staging, inspect figures there, and bring them into the manuscript after verifying their inputs and claim scope.
- Use the documented palette for comparisons when feasible. QRDQN uses blue `#2a78d6`, Random Forest uses green `#1baf7a`, benign uses blue and attack uses red `#e34948`. Direct labels carry the values for low-contrast marks. Confusion matrices use a row-normalised blue ramp and annotate both counts and row percentages.
- Inspect caption provenance, readable direct labels and typography in the built PDF. Verify that historical, pending and fresh results are described in their respective contexts.
