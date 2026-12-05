# Project technical context

This TFG evaluates binary intrusion detection on network flows. Phase 1 trains and evaluates QRDQN and Random Forest on curated CICIDS2017 data. Phase 2 classifies previously captured private-lab flows offline. Permit and block are recorded model decisions. See the [documentation index](../docs/README.md) and [Phase 2 context](../docs/phase%202/AGENT_CONTEXT.md).

## Where to find a result

- The one official campaign, `final-experiment-v1-20261128T163450Z`, is complete. Its 15 QRDQN and seven Random Forest trainings cover 24 comparison points. The full training-size point reuses the principal QRDQN model. The seed study reuses the one-million-row model for seed 42. Five auxiliary jobs record direct validation, bootstrap intervals, exact duplicates, a shuffled-label control and offline laboratory inference. [Campaign summary](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/campaign_summary.json)
- Start with the [validated tables](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/). Follow `artifact_dir` to the [accepted attempt](../runs/final_campaign/final-experiment-v1-20261128T163450Z/) and check its manifest SHA-256. Direct validation used attempt 2. Read `config.json` for settings, `metrics.json` or `validation_results.json` for outcomes, `environment.json` for hardware and revision, and `timing.json` for elapsed time by phase.
- At revision `529d6f8`, the campaign loaded eight curated CSVs in weekday order and stratified the full random split with seed 42. The principal attempt fingerprints 2,264,594 training rows and 566,149 test rows before scaling. For a paired comparison, check both observation hashes and both label hashes in the accepted records. [Source order and split fingerprints](../docs/reproducibility.md#official-campaign-split)
- Preserve accepted attempts, aggregates and archived figures byte for byte. Use the repository's Git LFS and line-ending rules when reading checksum-backed files on Windows or Linux. Materialize the LFS objects needed for the task before comparing content hashes. [Artifact policy](../docs/reproducibility.md#experimental-artifact-versioning) · [Git attributes](../.gitattributes)

## Scientific contracts

- An observation contains 76 canonical `float32` features followed by 76 column-presence indicators. All 76 columns are mapped on curated CICIDS2017. An invalid cell can become zero while its column's indicator stays one. Exclude identifiers, IPs, absolute timestamps and ports that act as label proxies. Labels are `int64`: benign = 0, attack = 1.
- Cache unscaled observations. Use `split_seed` for random partitions and nested training subsets, and `model_seed` for training randomness. Apply `train_max_rows` after the split and fit the scaler on the selected training rows alone. An input row cap can change the test set. The split hashes cover unscaled train/test observations and labels. Direct validation reuses the model and scaler. Phase 2 records the training percentile bounds and clipping settings it uses.
- The frozen QRDQN configuration (`main-v1` in code) uses `gamma=0`. Rewards are +1.5 for a detected attack, −2 for a benign flow blocked, −5 for a missed attack and 0 for a benign flow permitted. Preserve profile hashes, input hashes and resume bindings. Document how any protocol change affects comparison with recorded results. [Locked design](../experiments/final_experiment_campaign.json) · [Operating guide](../docs/gpu_experimental_environment.md)
- The [seven paired comparisons](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/qrdqn_vs_rf.csv) use identical training and test rows within each pair. The random split is stratified. The day split trains on Monday–Wednesday and tests on Thursday–Friday. Each of four selected holdouts reserves one capture and trains on the other seven. Report attack precision, recall and F1 alongside confusion counts and the false-positive rate among benign flows. Both models missed over 99.9% of PortScan attacks despite high recall on the random split.
- Bootstrap intervals resample the principal model's fixed test predictions. Training-seed variability comes from seeds 42–46 at one million training rows and 1,324,741 timesteps with a fixed split. The six training-size points change both rows and timesteps. Report the [recorded laboratory evaluation](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/phase2_fresh_main.json) separately from CICIDS2017. Any subsequent inference with frozen models needs its own input, model provenance and run ID.

## Maintained entry points

| Task | Implementation |
| --- | --- |
| Parse, cache, split and scale CICIDS2017 | `src/cicids_csv.py`, `src/canonical_schema.py`, `src/cicids_cache.py`, `src/load_cicids2017.py` |
| Train a defender or supervised baseline | `src/train_rl_defender.py`, `src/qrdqn_experiment.py`, `src/experiment_profiles.py`, `src/rl_defender_env.py`, `src/baseline_random_forest.py` |
| Validate or analyse the principal model | `scripts/validate_main_direct.py`, `scripts/bootstrap_ci.py`, `scripts/analyze_duplicates.py`. The shuffled-label control uses `src/validate_checks.py --checks B`. |
| Run, export and aggregate the campaign | `scripts/run_campaign.py`, `scripts/export_campaign.py`, `scripts/aggregate_campaign.py`. The locked design selects the day split and the four holdouts. |
| Classify laboratory flows | `scripts/predict_real_traffic_v2.py` loads the frozen model and saved preprocessing artifacts. |

The optional synthetic smoke test in `src/gpu_preflight.py` checks learning past warm-up, the loss and learning-rate exports, and the artifact manifest. When using WSL with a Windows checkout, confirm the imported module's `__file__` points into that checkout and check `device_selected` in the smoke output. For campaign hardware and timings, use the accepted attempt: the [principal model's environment](../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/qrdqn_main_random_full_s42_m42/attempt-1/environment.json) records an AMD EPYC 9575F, an NVIDIA RTX PRO 6000 Blackwell Workstation Edition and PyTorch 2.15.0+cu132. [Smoke procedure](../docs/gpu_experimental_environment.md#optional-qrdqn-smoke-and-run-telemetry)

## Manuscript and figures

The [Spanish memoria](../memoria/memoria.tex) is canonical. Use **QRDQN principal** for the trained model, **configuración de QRDQN** for its hyperparameters and **partición aleatoria completa** for the experiment. Technical IDs belong in the [results index](../docs/results.md). The manuscript describes one continuous TFG and its one official campaign.

The [figure audit](../docs/thesis/FIGURE_AUDIT.md) maps nine evaluation PDFs and seven learning, timing and GPU figures to their source records and gives the rendering commands. The [original campaign graphics](../memoria/figuras/final_campaign/) are checksum-backed evidence. Build review copies outside `memoria/` to preserve the tracked PDF. Record manuscript edits and remaining submission work in the [finalization register](../docs/thesis/FINALIZATION_REGISTER.md).
