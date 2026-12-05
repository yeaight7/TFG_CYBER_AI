# GPU Experimental Environment

Use this guide to prepare the compute environment, validate inputs, run the campaign and aggregate its evidence. Accepted measurements belong in the [results index](results.md).

## Scientific contract

- Use the frozen `main-v1` profile and its recorded content hash.
- Preserve 76 canonical feature values plus 76 column-presence indicators (152 observation dimensions).
- Preserve `0 = BENIGN/PERMIT`, `1 = ATTACK/BLOCK`, and rewards `tp=1.5`, `fp=-2.0`, `fn=-5.0`, `omission=0.0`.
- `split_seed` controls random partitioning and nested train subsets; `model_seed` controls model, environment, and runtime RNG.
- Fit a new scaler on each run's final training partition only. Transform its test partition with that scaler.
- Cache canonical unscaled arrays only. Never cache a fitted global scaler.
- Execute one experiment at a time. QRDQN and Random Forest campaign jobs remain sequential.
- Treat model-only checkpoints as recovery diagnostics. Interrupted official training starts a new physical attempt; it is not exact mid-training continuation.

## Principal QRDQN model

The [principal QRDQN result](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/main.json) identifies training run `qrdqn_main_random_full_s42_m42`. It used the complete random training partition, 3,000,000 timesteps, `split_seed=42` and `model_seed=42`.

Find the frozen model and train-only preprocessing in the [accepted artifact index](results.md#frozen-models-and-preprocessing).

## Exact campaign matrix

The locked specification is [final_experiment_campaign.json](../experiments/final_experiment_campaign.json). The campaign trained 15 QRDQN models and seven Random Forest models. Two QRDQN models each appear in a second comparison, giving 24 primary comparison points. Five auxiliary jobs supply the controls and laboratory evaluation.

### QRDQN primary-training points

| Logical ID | Partition / subset | Split seed | Model seed | Requested timesteps | Execution |
|---|---|---:|---:|---:|---|
| `qrdqn_main_random_full_s42_m42` | Full random train / fixed random test | 42 | 42 | 3,000,000 | Principal QRDQN model |
| `qrdqn_day_full_s42_m42` | Monday–Wednesday / Thursday–Friday | N/A to file selection | 42 | 3,000,000 | Trained |
| `qrdqn_ladder_100k_s42_m42` | Nested 100,000-row train / fixed random test | 42 | 42 | 132,474 | Trained |
| `qrdqn_ladder_250k_s42_m42` | Nested 250,000-row train / fixed random test | 42 | 42 | 331,185 | Trained |
| `qrdqn_ladder_500k_s42_m42` | Nested 500,000-row train / fixed random test | 42 | 42 | 662,370 | Trained |
| `qrdqn_ladder_1m_s42_m42` | Nested 1,000,000-row train / fixed random test | 42 | 42 | 1,324,741 | Trained |
| `qrdqn_ladder_2m_s42_m42` | Nested 2,000,000-row train / fixed random test | 42 | 42 | 2,649,482 | Trained |
| `qrdqn_ladder_full_s42_m42` | Full random train / fixed random test | 42 | 42 | 3,000,000 | Reuses the principal QRDQN model |
| `qrdqn_seed_1m_s42_m42` | Same nested 1,000,000 rows / fixed random test | 42 | 42 | 1,324,741 | Alias of 1M ladder run |
| `qrdqn_seed_1m_s42_m43` | Same nested 1,000,000 rows / fixed random test | 42 | 43 | 1,324,741 | Trained |
| `qrdqn_seed_1m_s42_m44` | Same nested 1,000,000 rows / fixed random test | 42 | 44 | 1,324,741 | Trained |
| `qrdqn_seed_1m_s42_m45` | Same nested 1,000,000 rows / fixed random test | 42 | 45 | 1,324,741 | Trained |
| `qrdqn_seed_1m_s42_m46` | Same nested 1,000,000 rows / fixed random test | 42 | 46 | 1,324,741 | Trained |
| `qrdqn_holdout_webattacks_m42` | Hold out WebAttacks CSV; train on other seven | N/A to file selection | 42 | 1,000,000 | Trained |
| `qrdqn_holdout_infilteration_m42` | Hold out Infilteration CSV; train on other seven | N/A to file selection | 42 | 1,000,000 | Trained |
| `qrdqn_holdout_portscan_m42` | Hold out PortScan CSV; train on other seven | N/A to file selection | 42 | 1,000,000 | Trained |
| `qrdqn_holdout_ddos_m42` | Hold out DDoS CSV; train on other seven | N/A to file selection | 42 | 1,000,000 | Trained |

### Random Forest primary-training executions

| Logical ID | Partition / subset | Split seed | Model seed | Execution |
|---|---|---:|---:|---|
| `rf_random_full_s42_m42` | Full random train / fixed random test | 42 | 42 | Trained |
| `rf_random_1m_s42_m42` | Nested 1,000,000-row train / fixed random test | 42 | 42 | Trained |
| `rf_day_full_s42_m42` | Monday–Wednesday / Thursday–Friday | N/A to file selection | 42 | Trained |
| `rf_holdout_webattacks_m42` | Hold out WebAttacks CSV; train on other seven | N/A to file selection | 42 | Trained |
| `rf_holdout_infilteration_m42` | Hold out Infilteration CSV; train on other seven | N/A to file selection | 42 | Trained |
| `rf_holdout_portscan_m42` | Hold out PortScan CSV; train on other seven | N/A to file selection | 42 | Trained |
| `rf_holdout_ddos_m42` | Hold out DDoS CSV; train on other seven | N/A to file selection | 42 | Trained |

There is no Random Forest six-point ladder and no Random Forest multi-seed study.

### Auxiliary jobs

| Logical ID | Purpose | Training budget |
|---|---|---:|
| `main_direct_validation` | Check the principal model's predictions against the saved test labels | None |
| `main_bootstrap_ci` | Fixed-test sampling intervals for the principal model's predictions | None |
| `main_duplicate_analysis` | Count exact duplicates within and across the random training and test partitions | None |
| `shuffled_label_validation_s42_m42` | Lightweight anti-leakage control | 10,000 timesteps |
| `phase2_fresh_main` | Classify laboratory flows with the principal model and its saved preprocessing | None |

## Interpreting the comparisons

The targeted four-holdout generalisation study reserves WebAttacks, Infilteration, PortScan and DDoS in turn. Each model trains on the seven remaining files. Report the support for each reserved capture.

The model-seed block measures **seed sensitivity under a fixed 1M-row / 1,324,741-timestep budget** for model seeds 42–46. Each seed completed 1,324,800 environment steps. The principal QRDQN model was trained with one seed at 3,000,000 timesteps, so its training-seed variance is unknown. Seed 42 reuses the one-million-row training run.

Bootstrap intervals measure fixed-test sampling precision for one trained model, not training-seed variability. Random-split results measure in-distribution performance and do not replace day or targeted-holdout generalisation evidence. Phase 2 remains a separate offline laboratory-domain evaluation and must not be merged with CICIDS2017 internal-test metrics.

## Environment setup

The locked Linux campaign environment uses Python 3.12, PyTorch 2.15.0+cu132, and SB3/sb3-contrib 2.9.2. For a Linux reproduction, use a CUDA 13.2-compatible driver and run the Bash examples from the checkout root. The [reproducibility notes](reproducibility.md) identify the source revision and lock for the recorded environment.

```bash
git lfs pull
uv sync --locked --python 3.12
source .venv/bin/activate
```

Each run records its measured hardware and software environment. See the [recorded environments and dependency setup](reproducibility.md#gpu-experimental-environment).

Materialise the eight curated official CSVs under `datasets/CICIDS2017/` and verify their hashes against [the repository dataset table](reproducibility.md#curated-cicids2017-checksums). Keep raw datasets, generated caches and credentials outside version control.

Keep the official campaign artifacts beneath the clone. Dataset/cache inputs and the external export destination remain configurable filesystem paths:

```bash
export DATASET_ROOT=datasets/CICIDS2017
export CACHE_ROOT=.cache/cicids2017
export ARTIFACT_ROOT=runs/final_campaign
export SNAPSHOT_ROOT=../final-campaign-exports
```

## Cache

Build one canonical unscaled shard per official CSV, then validate all source and array hashes:

```bash
python scripts/build_cicids_cache.py build \
  --dataset-root "$DATASET_ROOT" \
  --cache-root "$CACHE_ROOT" \
  --workers 8

python scripts/build_cicids_cache.py validate \
  --dataset-root "$DATASET_ROOT" \
  --cache-root "$CACHE_ROOT"
```

Building creates missing valid shards. Replacing stale data requires the explicit `--rebuild-stale` flag. Official campaign runs use `cache_policy=require`.

## Optional QRDQN smoke and run telemetry

The standalone synthetic smoke exercises 50,200 timesteps with one-second resource sampling and exports the learning rate and loss. Run it when diagnosing a training environment.

To run the smoke and print its summary:

```bash
uv run python - <<'PY'
import json
from pathlib import Path
from src.gpu_preflight import run_synthetic_artifact_smoke

result = run_synthetic_artifact_smoke(
    artifact_root=Path.home() / "tfg-qrdqn-test-artifacts",
)
print(json.dumps(result, indent=2))
PY
```

Each new QRDQN attempt contains these complementary evidence files:

| Artifact | Purpose |
|---|---|
| `environment.json` | Static runtime-visible CPU, RAM, swap, cgroup, storage, GPU, CUDA, package, Git, OS, and thread inventory |
| `system_metrics.csv` | Timestamped process, CPU, RAM, swap, disk-I/O, GPU-utilisation, VRAM, power, clock, fan, and temperature samples |
| `monitoring.json` | Collection status, warnings, field coverage, and min/max/mean/last numeric summaries |
| `run_summary.json` | Resolved hyperparameters, requested/actual timesteps, device, hardware, metrics, timings, monitoring summary, and latest value of every exported TensorBoard scalar |
| `config.json` | Authoritative resolved run request, frozen profile, seeds, split metadata, and artifact paths |
| `artifact_manifest.json` / `SHA256SUMS` | Required-file contract, inventory, sizes, and integrity hashes |

The returned smoke JSON embeds `run_summary.json`, so learning rate and other resolved hyperparameters and scalar values appear directly in the terminal. The smoke suppresses per-rollout SB3 tables; normal campaign runs retain their existing verbosity. To inspect the newest saved smoke without copying its generated identifier:

```bash
RUN_DIR="$(find "$HOME/tfg-qrdqn-test-artifacts/preflight-smoke" -type f -name run_summary.json -printf '%T@ %h\n' | sort -nr | head -n1 | cut -d' ' -f2-)"
python -m json.tool "$RUN_DIR/environment.json"
python -m json.tool "$RUN_DIR/run_summary.json"
column -s, -t < <(head -n 6 "$RUN_DIR/system_metrics.csv")
```

Interpret CPU counts, memory and storage according to the resources visible to the experiment process.

## Campaign dry-run and execution

A reproduction gets its own campaign ID. The accepted [resolved specification](../runs/final_campaign/final-experiment-v1-20261128T163450Z/campaign_spec_resolved.json) records the input SHA-256, 8,192-row evaluation batches and 4,096-row Phase 2 batches. Supply the private input described in the [capture record](../pcaps/README.md).

```bash
CAMPAIGN_ID="replay-$(date -u +%Y%m%dT%H%M%SZ)"
PHASE2_INPUT=pcaps/lab_capture_traffic.csv
PHASE2_SHA256=0dc635ed3456006f6b155779b50db8efe550b39845df2f3523e3bfd7f2b13872
campaign_args=(
  experiments/final_experiment_campaign.json
  --campaign-id "$CAMPAIGN_ID"
  --dataset-root "$DATASET_ROOT"
  --cache-root "$CACHE_ROOT"
  --artifact-root "$ARTIFACT_ROOT"
  --snapshot-root "$SNAPSHOT_ROOT"
  --phase2-input "$PHASE2_INPUT"
  --phase2-input-sha256 "$PHASE2_SHA256"
)
python scripts/run_campaign.py "${campaign_args[@]}" --dry-run
```

The dry-run prints the dispatch plan. To start that reproduction, use the same command without `--dry-run`. To continue an interrupted reproduction, restore the same campaign ID, input paths and runtime options, then use `--resume`. The runner validates completed attempts, records retries in new attempt directories and resolves both aliases to their trained models.

## Export and recovery

The runner copies each validated physical attempt to the external export root and verifies a per-attempt tarball with its SHA-256 sidecar. A failed export can be retried on resume. For example, to repeat the export of the principal attempt from a reproduction that has completed that run:

```bash
python scripts/export_campaign.py run \
  --run-dir "$ARTIFACT_ROOT/$CAMPAIGN_ID/attempts/qrdqn_main_random_full_s42_m42/attempt-1" \
  --destination "$SNAPSHOT_ROOT" --repository-root .
```

The exporter also supports campaign-wide `snapshot` and `bundle` operations. See `python scripts/export_campaign.py --help` and the [artifact policy](reproducibility.md#experimental-artifact-versioning).

## Verify and render published results

To reconstruct the validated tables from the accepted attempts, materialize the campaign's LFS files and choose a new output directory. This reads the recorded results without loading a model for prediction.

```bash
ACCEPTED_ID=final-experiment-v1-20261128T163450Z
python scripts/aggregate_campaign.py \
  --campaign-dir "runs/final_campaign/$ACCEPTED_ID" \
  --output-dir "scratch/aggregates-$ACCEPTED_ID"
```

To inspect the published tables directly, open the [aggregate directory](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/). The [figure audit](thesis/FIGURE_AUDIT.md) gives the two commands for the nine evaluation PDFs and seven training and resource PDFs used in the manuscript.
