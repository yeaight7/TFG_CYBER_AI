# Consolidated Results Snapshot

This document summarises **artifact-backed** results currently present under `runs/` and `models/`.

## Rules for Reading This Page

- If a metric comes from a committed artifact, it is presented as a measured result.
- If a behaviour changed across runs, the result is tied to the exact `RUN_ID`.
- Historical run metadata must not be confused with the **current code defaults**.
- Use the validated aggregates for final-campaign measurements.

## Final campaign evidence

Campaign `final-experiment-v1-20261128T163450Z` completed with 22 primary training executions, five auxiliary jobs and two aliases. The manuscript calls its full-random-partition QRDQN “QRDQN principal”. Its 3,000,000-timestep training record is `qrdqn_main_random_full_s42_m42`. The [campaign summary](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/campaign_summary.json) records completion and aggregate checksums. See the [accepted run artifacts](../runs/final_campaign/final-experiment-v1-20261128T163450Z/), [validated aggregates](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/) and [generated quantitative figures](../memoria/figuras/final_campaign/).

The four CSV holdouts form a targeted generalisation study. The model-seed block measures sensitivity at a fixed 1M-row and 1,324,741-timestep budget. See the [GPU operating guide](gpu_experimental_environment.md) for the matrix and operating contract.

The manuscript uses the following names. The JSON and CSV tables in the aggregate directory link each measurement to its original training or evaluation record.

| Name in the manuscript | Archived aggregate or specification |
|---|---|
| Configuración de QRDQN | Fixed hyperparameter profile `main-v1` in the experimental specification |
| QRDQN principal · partición aleatoria completa | `main.json` |
| Partición por días | `day_split.json` |
| Cuatro capturas reservadas | `targeted_holdouts.json` |
| Comparación con Random Forest | `qrdqn_vs_rf.csv` |
| Tamaño de entrenamiento · semilla del modelo | `size_ladder.json` and `seed_sensitivity.json` |
| Inferencia en la captura de laboratorio | `phase2_fresh_main.json` |

The final campaign supplies the results reported in the current Spanish manuscript. See the [figure audit](thesis/FIGURE_AUDIT.md) and [thesis finalization register](thesis/FINALIZATION_REGISTER.md).

The following sections retain measurements from development runs and link to the campaign aggregates where relevant. The NSL-KDD section summarizes the earlier experiment notes.

## Current Code Defaults vs Historical Run Settings

The **current codebase defaults** for training and validation are:

```python
REWARD_CONFIG = {
    "tp": 1.5,
    "fp": -2.0,
    "fn": -5.0,
    "omission": 0.0,
}
```

## CICIDS2017 Training Runs

The June run used the full dataset during development. The earlier `C0x` runs are pre-design probes.

### June development run

| Run | Train/test rows | Timesteps | Split | Accuracy | Recall attack | F1 attack | Reward config |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `MAIN` (June) | 2,264,594/566,149 | 3,000,000 | random (fixed test) | **0.99381** | **0.99536** | **0.98445** | `tp=1.5, fp=-2.0, fn=-5.0, om=0.0` |

#### Archived configuration

| Field | Value |
|---|---|
| RUN_ID | `MAIN_qrdqn_cicids2017_canonical_full_random_20260609_193655` |
| Algorithm | QRDQN |
| Dataset | CICIDS2017 |
| Observation size | 152 |
| Train / test | 2,264,594 / 566,149 |
| Device | `cuda` |
| Total timesteps | `3,000,000` |
| Reward config | `tp=1.5, fp=-2.0, fn=-5.0, omission=0.0` |

> **Observation layout (152-dimensional = 76 canonical feature values + 76 missingness-mask values).**
> The observation is `[x_1..x_76, m_1..m_76]`: the first 76 entries are the canonical
> flow-feature values and the second 76 are a presence/absence mask
> (`1 = present/valid`, `0 = missing/imputed`). The mask is computed *after* the upstream
> `fillna(0)` cleaning step in `src/cicids_csv.py` (where `±Inf → NaN → 0`); inside
> `src/canonical_schema.py` it is set to 1 (`mask[:, i] = (~bad).astype(np.float32)`) for every canonical
> feature that has a mapped source column. Because the CICIDS2017 → canonical mapping
> covers all 76 features, **on native CICIDS2017 the mask is constant = 1 for every row**:
> it encodes *source-column presence*, not per-value missingness. The mask only becomes
> informative for cross-domain / Phase 2 lab inference, where some source columns are
> absent and their mask stays 0 — e.g. a legacy NSL-KDD mapping covers only 3 of the 76
> canonical features.

Metrics from `runs/cicids2017/MAIN_qrdqn_cicids2017_canonical_full_random_20260609_193655/metrics.json`:

| Metric | Value |
|---|---|
| Accuracy | `0.99381` |
| Precision attack | `0.97378` |
| Recall attack | `0.99536` |
| F1 attack | `0.98445` |
| Precision benign | `0.99885` |
| Recall benign | `0.99343` |
| F1 benign | `0.99613` |

#### Operational metrics + bootstrap confidence intervals (A4 / A5)

Operational metrics (derived from the confirmed test confusion matrix `tn=451,631 · fp=2,989 · fn=518 · tp=111,011`, total 566,149) and **95% bootstrap confidence intervals** over the fixed seed-42 test set (`runs/validation/bootstrap_ci_seed42.json`, 10,000 stratified resamples, `scripts/bootstrap_ci.py`):

| Metric | Point | 95% CI |
|---|---|---|
| Recall attack (detection) | `0.99536` | `[0.99495, 0.99575]` |
| FPR (benign blocked) | `0.00658` | `[0.00634, 0.00681]` |
| FNR (attacks missed) | `0.00465` | `[0.00425, 0.00505]` |
| Balanced accuracy | `0.99439` | `[0.99416, 0.99462]` |
| MCC | `0.98068` | `[0.98004, 0.98130]` |
| Precision attack | `0.97378` | `[0.97286, 0.97468]` |
| F1 attack | `0.98445` | `[0.98394, 0.98496]` |
| Accuracy | `0.99381` | `[0.99360, 0.99401]` |

The [bootstrap artifact](../runs/validation/bootstrap_ci_seed42.json) records the
saved June model's SHA-256 and an end-to-end replay whose confusion matrix
matched `(451631, 2989, 518, 111011)`. The replay used the
[historical `--from-model` interface](https://github.com/yeaight7/TFG_CYBER_AI/blob/1473ecb/scripts/bootstrap_ci.py).
The intervals quantify test-set sampling precision for this fixed model. The
bootstrap holds the stratified class totals fixed (N⁻=454,620 benign,
N⁺=111,529 attack).

### Historical pre-design probes (C0x)

These exploratory probes predate the fixed experimental design. They used
different `max_rows` and timesteps, and C01/C02 used a different false-positive
reward. Their evidence is retained under [`runs/archive/`](../runs/archive/).

| Run | Rows | Timesteps | Split | Accuracy | Recall attack | F1 attack | Reward config |
|---|---|---|---|---|---|---|---|
| C01 smoke | 50,000 | 5,000 | random | 0.9697 | 0.9996 | 0.9692 | `tp=1.5, fp=-1.0, fn=-5.0, om=0.0` |
| C01 full | 250,000 | 100,000 | random | 0.9962 | 0.9998 | 0.9963 | `tp=1.5, fp=-1.0, fn=-5.0, om=0.0` |
| C02 fast | 100,000 | 10,000 | random | 0.9766 | 0.9996 | 0.9812 | `tp=1.5, fp=-1.0, fn=-5.0, om=0.0` |
| C03 full | 500,000 | 100,000 | random | 0.99859 | 0.99945 | 0.99876 | `tp=1.5, fp=-2.0, fn=-5.0, om=0.0` |

The `Rows` column lists total rows loaded before the split (the historical `max_rows` semantics). C03 is the strongest probe; its detail follows.

#### C03 (best historical probe)

C03 used `max_rows=500000`. Its 100,000-row test set has a benign rate of about 0.434. The June development run used a 566,149-row test set with a benign rate of about 0.803. The different test populations prevent direct comparison.

| Field | Value |
|---|---|
| RUN_ID | `C03_qrdqn_cicids2017_canonical_full_random_20260223_232439` |
| Algorithm | QRDQN |
| Dataset | CICIDS2017 |
| Observation size | 152 |
| Train / test | 400,000 / 100,000 |
| Device | `cuda` |
| Learning rate | `1e-4` |
| Batch size | `2048` |
| Gradient steps | `20` |
| Reward config | `tp=1.5, fp=-2.0, fn=-5.0, omission=0.0` |

Metrics from `runs/archive/cicids2017/C03_qrdqn_cicids2017_canonical_full_random_20260223_232439/metrics.json`:

| Metric | Value |
|---|---|
| Accuracy | `0.99859` |
| Precision attack | `0.99806` |
| Recall attack | `0.99945` |
| F1 attack | `0.99876` |
| Precision benign | `0.99928` |
| Recall benign | `0.99746` |
| F1 benign | `0.99837` |

### Training-Size Benchmark (Fixed Test Partition)

The final campaign varied the training-set size using `--train-max-rows` after
the split and recorded test observation and label hashes in the training
configuration for each ladder run. Timesteps scaled proportionally with train size.

The June development run used alphabetical CSV order. The final campaign used
weekday order. Their 566,149 test labels have the same hash and class counts.
The order change produces different test observations. The June configuration
predates observation hashes. See the
[reproduction details and full hashes](reproducibility.md#why-the-seed-42-reference-differs-from-the-campaign).

These results are an **internal CICIDS2017 benchmark only** — random stratified split with a fixed held-out test partition. They are not comparable to, and must not be mixed with, the Phase 2 offline-inference results, which measure distribution shift on operator-generated lab traffic (real captured packets, closed home lab; limited external validity).

See the [validated size-ladder aggregate](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/size_ladder.json).

## Validation Artifacts

### Check A — Direct Evaluation

Artifact:

- `runs/validation/VAL_checks_A_20260212_235443/validation_results.json`

| Metric | Value |
|---|---|
| Accuracy | `0.9939` |
| Precision attack | `0.98758` |
| Recall attack | `0.99979` |
| F1 attack | `0.99365` |
| TP / FP / FN / TN | `4772 / 60 / 1 / 5167` |

The [Check A configuration](../runs/validation/VAL_checks_A_20260212_235443/config.json)
identifies the C01 full probe and its capped input set.

### Check B — Shuffled Labels

Artifact:

- `runs/validation/VAL_checks_B_20260212_235736/validation_results.json`

| Metric | Value |
|---|---|
| Shuffled accuracy | `0.4773` |
| Majority-class baseline | `0.5227` |
| Leakage detected | `false` |

Interpretation:

- this historical run failed to retain strong accuracy after label shuffling
- the model collapsed to one class under shuffled labels, which is acceptable for this anti-leakage test because performance did not stay artificially high

### Check C — Hard CSV/Day Split

Artifact:

- `runs/validation/VAL_checks_C_20260213_004847/validation_results.json`

| Metric | Value |
|---|---|
| Accuracy | `0.8413509399739979` |
| Precision attack | `0.764791673901073` |
| Recall attack | `0.5295374374439701` |
| F1 attack | `0.6257849253737402` |
| TP / FP / FN / TN | `154169 / 47414 / 136970 / 823660` |
| Train rows | `1,668,530` |
| Test rows | `1,162,213` |

This historical QRDQN run tests generalisation to different capture days.

### Targeted four-holdout campaign workflow

The campaign used `src/validate_leave_one_csv_out.py` for the four locked holdouts: WebAttacks, Infilteration, PortScan, and DDoS. See the [validated targeted-holdout aggregate](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/targeted_holdouts.json).

## Phase 2 Offline Inference

Phase 2 results must always be read per artifact because behaviour changed over time.

### Early v2 Benign-Only Artifact

Artifact:

- `runs/phase2/P2v2_pred_20260224_004121/`

| Field | Value |
|---|---|
| Flows CSV | `pcaps/flows_benign.csv` |
| Block rate | `1.0` |
| Allow rate | `0.0` |
| z abs max | `10.0` |
| z abs mean | `1.1148942708969116` |

This artifact documents a strong domain-shift problem on benign operator-generated lab-capture traffic (real captured packets, closed home lab; limited external validity).

### Later v2 Benign-Only Artifact

Artifact:

- `runs/phase2/P2v2_pred_20260408_230318/`

| Field | Value |
|---|---|
| Flows CSV | `pcaps/flows_benign.csv` |
| Block rate | `0.0` |
| Allow rate | `1.0` |
| z abs max | `10.0` |
| z abs mean | `0.6870886087417603` |

This later artifact shows that Phase 2 behaviour is sensitive to configuration and run conditions, which is exactly why documentation must cite the specific run artifact.

### June lab-capture development run

Artifact:

- `runs/phase2/P2v2_pred_20260610_161231_MAIN/`

| Field | Value |
|---|---|
| Flows CSV | `pcaps/lab_capture_traffic.csv` |
| Model | `models/MAIN_qrdqn_cicids2017_canonical_full_random_20260609_193655.zip` |
| Block rate | `0.252364` |
| Accuracy | `0.991862` |
| Precision attack | `0.97919` |
| Recall attack | `0.988452` |
| F1 attack | `0.983801` |

The historical config records the capture's original filename. The local,
Git-ignored copy is now named `pcaps/lab_capture_traffic.csv`. The committed
run includes the first 10,000 predictions as an audit sample. These metrics
describe the operator-labelled capture in isolation from the internal
CICIDS2017 benchmark. See the [capture provenance](../pcaps/README.md).

## NSL-KDD Historical Benchmark

The maintained historical summary lives in [../experiments/nslkdd_experiments.md](../experiments/nslkdd_experiments.md).

Short version:

| Experiment | Model | Accuracy | Recall attack | FP rate |
|---|---|---|---|---|
| E01 | DQN | `0.7602` | `0.600` | `0.028` |
| E02 | Random Forest | `0.7693` | `0.615` | `0.0267` |
| E05 | DQN | `0.7563` | `0.5955` | `0.0313` |

NSL-KDD remains historical benchmarking material only.

## Artifact Locations

### Training

- `runs/cicids2017/MAIN_qrdqn_cicids2017_canonical_full_random_20260609_193655/` (June development run)
- Historical pre-design probes (C0x):
  - `runs/archive/cicids2017/C01_qrdqn_cicids2017_canonical_smoke_20260212_195959/`
  - `runs/archive/cicids2017/C01_qrdqn_cicids2017_canonical_full_20260212_200218/`
  - `runs/archive/cicids2017/C02_qrdqn_cicids2017_canonical_fast_random_20260223_181122/`
  - `runs/archive/cicids2017/C03_qrdqn_cicids2017_canonical_full_random_20260223_232439/`

### Validation

- `runs/validation/VAL_checks_A_20260212_235443/`
- `runs/validation/VAL_checks_B_20260212_235736/`
- `runs/validation/VAL_checks_C_20260213_004847/`

### Phase 2

- `runs/phase2/P2v2_pred_20260224_004121/`
- `runs/phase2/P2v2_pred_20260408_230318/`
- `runs/phase2/P2v2_pred_20260610_161231_MAIN/`

### Models

- `models/MAIN_qrdqn_cicids2017_canonical_full_random_20260609_193655.zip`
- `models/rf_cicids2017_canonical_20260628_024735.joblib`

## Random Forest development runs

The supervised Random Forest development runs use canonical observations, scaling
and `class_weight="balanced"`. The **Random Split** records the same seed
and class counts as the June QRDQN development run. The **Day Split** uses the same
Mon/Tue/Wed → Thu/Fri file groups as QRDQN Check C. The committed RF run is
`rf_cicids2017_canonical_20260628_024735` (`config.json` and
`metrics.json` per sweep).

The archived run records three balanced/scaled sweeps across the canonical
schema. The retained configurations record the historical splits. See the
[campaign guide](gpu_experimental_environment.md) for the maintained
per-execution workflow.

1. **Random Split (full)** — the saved configuration uses the same seed-42 random split protocol as the June QRDQN run. Its test contains **566,149 rows (benign 454,620 / attack 111,529)**. The historical configurations predate persisted per-run split hashes.
2. **Day Split** — train on Mon/Tue/Wed CSVs (1,668,530 rows), test on Thu/Fri CSVs (1,162,213 rows) — **identical to QRDQN Check C's partition**.
3. **Leave-One-Out (Wednesday test)** — train on 7 CSVs (2,138,040 rows), test on Wednesday (692,703 rows). No QRDQN counterpart artifact committed → RF-only.

Per-sweep artifacts are in [baseline_random_forest_comparison](../runs/cicids2017/baseline_random_forest_comparison/).

### Archived metrics (balanced/scaled, `rf_cicids2017_canonical_20260628_024735`)

| Split | Test rows | Accuracy | F1 Attack | Precision Attack | Recall Attack | Notes |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Random | 566,149 | 0.99872 | 0.99676 | 0.99501 | 0.99853 | Same seed and class counts as the June QRDQN run (F1 attack 0.98445). No per-run row hashes were recorded. |
| Day Split | 1,162,213 (Thu+Fri) | 0.76913 | 0.15005 | 0.96473 | 0.08135 | **Same partition as QRDQN Check C** (train Mon–Wed). Directly comparable: QRDQN Check C recall attack 0.52954 / F1 0.62578 — RF attack recall collapses far more under day-shift. |
| Leave-One-Out | 692,703 (Wed) | 0.63782 | 0.01427 | 0.98482 | 0.00719 | Wednesday held-out; domain-shift stress. RF-only (no committed QRDQN LOO artifact). |
