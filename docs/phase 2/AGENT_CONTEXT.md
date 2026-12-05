# Phase 2 offline inference

Phase 2 classifies flow features extracted from packets captured in a private,
isolated lab. The [inference script](../../scripts/predict_real_traffic_v2.py)
maps each flow to 76 canonical features and 76 column-presence indicators.
It applies the saved training preprocessing and records permit and block as
model predictions. The [project context](../../.github/AGENT_CONTEXT.md)
defines the shared scientific contracts.

## Capture and recorded evidence

The official campaign, `final-experiment-v1-20261128T163450Z`, evaluated the
principal QRDQN on the full two-million-flow lab table. The operator labeled
the traffic according to the intended activity. The official evaluation is
`phase2_fresh_main/attempt-1` and uses the principal model from
`qrdqn_main_random_full_s42_m42/attempt-1`. Its configuration binds the
private input and the training artifacts by SHA-256. It applies the saved
0.5th and 99.5th training percentiles before scaling and records
`clip_z: null`. See the [capture provenance](../../pcaps/README.md),
[validated aggregate](../../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/phase2_fresh_main.json)
and [accepted attempt](../../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/phase2_fresh_main/attempt-1/).

The campaign attempt is the latest evaluation of this frozen model found in
the checkout. A separate evaluation would need its own run ID, source manifest,
input hash and predictions.

## Optional independent inference with the frozen principal model

Run from the repository root with the locked Python environment, an existing
flow CSV and the complete accepted training attempt. Materialize the Git LFS
objects for the training attempt before running inference. The entry point
verifies the training manifest and reuses the saved model, scaler, feature
names and percentile bounds. Set the input path to the flow CSV for the
independent evaluation.

```powershell
$flows = 'pcaps/lab_capture_traffic.csv'
$sourceRun = 'runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/qrdqn_main_random_full_s42_m42/attempt-1'
$runId = 'local-phase2-' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
Get-FileHash -Algorithm SHA256 $flows

$inferenceArgs = @(
    '--flows', $flows
    '--run-dir', $sourceRun
    '--artifact-root', 'runs/phase2'
    '--run-id', $runId
    '--batch-size', '4096'
)
uv run --locked python scripts/predict_real_traffic_v2.py @inferenceArgs
```

When using the campaign input, compare its hash with the
[accepted configuration](../../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/phase2_fresh_main/attempt-1/config.json).
The command uses the recorded preprocessing settings. Each independent run
has its own ID and artifacts. Check `config.json` for the input hash and
source manifest hash, and `metrics.json` and `diagnostics.json` for the
outcome. The run also writes `artifact_manifest.json`, telemetry and
`predictions.npz` with predicted classes and any available truth labels.
The [campaign operating guide](../gpu_experimental_environment.md#campaign-dry-run-and-execution)
covers running the campaign job with a bound input hash.

## Lab and artifact handling

Keep the lab and flow tables private, restrict access to controlled sources
and keep credentials out of the repository. Treat `.gitattributes`,
`.gitignore` and the [artifact policy](../reproducibility.md#experimental-artifact-versioning)
as authoritative for Git LFS, retained run evidence and local-only outputs.
Preserve accepted campaign artifacts byte for byte.
