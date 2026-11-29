# Phase 2 Offline Inference

Phase 2 evaluates a trained QRDQN defender on flow features extracted from a
private lab capture. It maps the input to 76 canonical features and 76
availability indicators, then applies the training scaler and records
predictions and diagnostics. The action `BLOCK` is a prediction in this
offline evaluation.

## Inputs and provenance

The June development evaluation of this TFG used two million labelled flows derived from packets
captured in an isolated, operator-controlled home lab. The labels represent
the operator's intent. The result measures performance on that particular
capture. The flow CSV is local and ignored by Git. See the
[capture provenance](../../pcaps/README.md) and
[historical results](../results.md#phase-2-offline-inference).

Use an existing flow CSV, a verified training run, and the corresponding
preprocessing artifacts. The
[canonical schema](../../src/canonical_schema.py) and
[inference entry point](../../scripts/predict_real_traffic_v2.py) define the
feature mapping.

## Replay the historical configuration

With the local capture available and these tracked training artifacts
materialised, the historical model, scaler, percentile bounds, and z-score
clipping can be selected from the repository root:

```bash
uv run --locked python scripts/predict_real_traffic_v2.py \
  --flows pcaps/lab_capture_traffic.csv \
  --run-dir runs/cicids2017/MAIN_qrdqn_cicids2017_canonical_full_random_20260609_193655 \
  --percentiles runs/cicids2017/MAIN_qrdqn_cicids2017_canonical_full_random_20260609_193655/train_percentiles.npz \
  --clip-z 10.0 \
  --export-diagnostics
```

The immutable [historical run configuration](../../runs/phase2/P2v2_pred_20260610_161231_MAIN/config.json)
records the capture's original filename. A replay produces its own run ID.

## Evaluate the fresh campaign model

The final campaign is `final-experiment-v1-20261128T163450Z`.

Follow the [campaign guide](../gpu_experimental_environment.md#campaign-dry-run-and-execution)
to pass the local flow CSV and its SHA-256 to the campaign runner. The Phase 2
job uses the fresh MAIN model and verifies the associated preprocessing. Its
artifact manifest binds the evidence to the source run and its hash.

## Read the evidence

Historical standalone runs store `config.json`, `metrics.json`, prediction
CSV output, and optional diagnostics under `runs/phase2/<RUN_ID>/`. The
historical MAIN retains a limited prediction sample in Git. Fresh campaign
attempts retain `config.json`, `metrics.json`, `diagnostics.json`, and
`predictions.npz` under the campaign attempt directory.

Compare labelled metrics, block rate, and feature diagnostics for the exact
run ID. The historical benign-only examples showed materially different
behaviour. Keep any sensitive standalone metadata export local.
