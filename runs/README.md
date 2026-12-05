# Run artifact index

Start with the [summary and aggregate checksums](final_campaign/aggregates/final-experiment-v1-20261128T163450Z/campaign_summary.json) for `final-experiment-v1-20261128T163450Z`. The [validated JSON and CSV tables](final_campaign/aggregates/final-experiment-v1-20261128T163450Z/) group results by experiment. Resolve each physical row's `artifact_dir` relative to the [campaign directory](final_campaign/final-experiment-v1-20261128T163450Z/). Compare its `manifest_sha256` with that attempt’s `artifact_manifest.json`.

Each accepted attempt records settings in `config.json`, outcomes in `metrics.json` or `validation_results.json`, and its files in the manifest. The [results index](../docs/results.md) links the trained models, preprocessing, controls and recorded laboratory evaluation. The [figure audit](../docs/thesis/FIGURE_AUDIT.md) traces the manuscript figures back to those records.
