# runs/ — Run Artifact Index

Every training/evaluation run persists `config.json` + `metrics.json` (or
`validation_results.json`) under `runs/<category>/<RUN_ID>/`. Authoritative
result claims live in [../docs/results.md](../docs/results.md) and must cite
an artifact here.

| Category | Contents | Status |
|----------|----------|--------|
| `final_campaign/` | [Accepted run artifacts](final_campaign/final-experiment-v1-20261128T163450Z/), [validated JSON/CSV aggregates](final_campaign/aggregates/final-experiment-v1-20261128T163450Z/), and [quantitative thesis figures](../memoria/figuras/final_campaign/) | Final campaign |
| `cicids2017/` | June QRDQN development test, three balanced/scaled Random Forest sweeps, and `test_partition_reference_seed42.json`, the fixed partition manifest. | Development runs |
| `validation/` | Checks A/B/C (`VAL_checks_A_20260212_235443`, `VAL_checks_B_20260212_235736`, `VAL_checks_C_20260213_004847`), `bootstrap_ci_seed42.json`, and `duplicate_analysis_seed42.json`. | Historical controls |
| `phase2/` | Offline lab-traffic inference (`P2v2_pred_20260610_161231_MAIN`) and two earlier domain-shift examples (`P2v2_pred_20260224_004121`, `P2v2_pred_20260408_230318`). | Historical lab evidence |
| `archive/` | Pre-design probes (C0x, `MAIN_*fast*` smoke runs, early Phase-2 probes). Not official results — see [archive/README.md](archive/README.md). | Historical |

The [pre-cleanup revision](https://github.com/yeaight7/TFG_CYBER_AI/tree/529d6f8/runs)
retains the two duplicate A/B reruns, the superseded unbalanced RF prototype,
and the exploratory Optuna study.
