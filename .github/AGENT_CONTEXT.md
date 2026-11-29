# Project technical context

The project evaluates a binary network-flow defender offline. Phase 1 uses curated CICIDS2017 data. Phase 2 applies a trained model to flow records captured in a private lab. See the [documentation index](../docs/README.md) and [Phase 2 context](../docs/phase%202/AGENT_CONTEXT.md).

## Scientific contracts

- The canonical observation contains 76 `float32` feature values followed by 76 presence indicators. On native curated CICIDS2017 all source columns are mapped. Individual invalid values are imputed before mapping, so a present column can contain an imputed zero. Labels are `int64`, with 0 for benign and 1 for attack. The corresponding defender actions are permit and block.
- Exclude identifiers, IP addresses, absolute timestamps and ports that act as label proxies. Cache only canonical unscaled arrays. Fit the scaler on the selected training partition. Optional Phase 2 clipping is recorded in the inference configuration.
- Use `split_seed` for partitioning and nested train subsets and `model_seed` for model randomness. Train-size comparisons use `train_max_rows` after the split. An input row cap changes the test partition. The [fixed seed-42 reference](../runs/cicids2017/test_partition_reference_seed42.json) records the historical alphabetically ordered code path. The campaign uses official weekday order. The archived fresh MAIN confirms the weekday-order hash. Use each job’s own split and the campaign’s existing checks. See the [hash comparison](../docs/reproducibility.md#why-the-seed-42-reference-differs-from-the-campaign).
- The frozen `main-v1` profile defines the current QRDQN configuration, including rewards for a true positive (1.5), false positive (−2), false negative (−5) and omission (0). Use the individual run config for historical reward settings.
- Preserve the random split, Mon–Wed / Thu–Fri split and four targeted file holdouts as distinct comparisons. The model-seed study covers seeds 42–46 at 1M training rows and 1,324,741 timesteps. Report results from operator-generated lab traffic separately.

## Code entry points

| Behavior | Owner |
| --- | --- |
| Feature mapping and presence indicators | `src/canonical_schema.py` |
| Source CSV preparation, cache validation, train/test partitioning | `src/cicids_csv.py`, `src/cicids_cache.py`, `src/load_cicids2017.py` |
| Defender actions, rewards and frozen training profile | `src/rl_defender_env.py`, `src/experiment_profiles.py` |
| QRDQN training | `src/train_rl_defender.py --profile main-v1`, `src/qrdqn_experiment.py` |
| Random Forest baseline and targeted holdouts | `src/baseline_random_forest.py`, `src/validate_leave_one_csv_out.py` |
| Direct, shuffled-label and day-split validation | `src/validate_checks.py` and the [campaign operating guide](../docs/gpu_experimental_environment.md) |
| Phase 2 offline inference | `scripts/predict_real_traffic_v2.py` |
| Campaign execution, export and aggregation | `scripts/run_campaign.py`, `scripts/export_campaign.py`, `scripts/aggregate_campaign.py` |

## Evidence and reproducibility

The [locked matrix](../experiments/final_experiment_campaign.json) defines 22 primary training executions, five auxiliary jobs and two logical aliases. Preserve profile hashes, split hashes, resume bindings, manifest/checksum verification, and the ability to read historical artifacts. Each meaningful training or evaluation run has an exact run ID, config and metrics or validation results.

Use the [results index](../docs/results.md) to find measurements. Report thesis results from campaign `final-experiment-v1-20261128T163450Z`. Cite the June development test only for provenance. Update thesis results and figures from validated artifacts through the [finalization register](../docs/thesis/FINALIZATION_REGISTER.md).

When changing a reward, split, preprocessing step, mapping or evaluation protocol, document its effect on current behavior and reproducibility of historical results.
