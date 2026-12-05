# Reproducibility Notes

## GPU experimental environment

The final campaign used Python 3.12, PyTorch 2.15.0+cu132, and SB3/sb3-contrib 2.9.2. `pyproject.toml` declares the dependencies and `uv.lock` pins their resolution. Linux uses the PyTorch CUDA 13.2 wheel index. Other platforms use the CPU index.

```bash
uv sync --locked --python 3.12
```

Use `uv sync --locked --extra dev` for tests and lint. Per-run environment metadata records the installed packages, hardware, host driver, CUDA runtime and storage. Use the archived run’s recorded revision and environment to reproduce the experiment. [GPU environment and campaign workflow](gpu_experimental_environment.md)

The principal QRDQN attempt records revision `529d6f803629c51bd92c3127b25a32ad96e0ce2e`, Python 3.12.3, an AMD EPYC 9575F CPU, an NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPU, PyTorch 2.15.0+cu132 and CUDA 13.2. The principal training took 7,616.40 seconds at 393.89 timesteps/s. Consult the environment of each attempt when interpreting hardware and timings. [Principal environment](../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/qrdqn_main_random_full_s42_m42/attempt-1/environment.json) · [Principal timings](../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/qrdqn_main_random_full_s42_m42/attempt-1/timing.json)

For pip-only installations, run `python -m pip install -r requirements.txt` with Python 3.12. The file lists locked runtime dependencies. Regenerate it after updating `uv.lock`:

```bash
uv export --locked --format requirements-txt --no-emit-project --no-default-groups \
  --no-annotate --no-hashes --emit-index-url --output-file requirements.txt
```

## Experimental artifact versioning

Campaign artifact roots intended for later evidence commits must be placed under the repository, for example `runs/final_campaign/`. Final models, retained checkpoints, TensorBoard events, joblib files, source datasets, PCAPs, existing prediction CSV evidence, and TensorBoard scalar CSVs use Git LFS. Small configs, metrics, environment metadata, manifests, checksums, logs, monitoring, timings, system metrics, run summaries, feature importances, and aggregate CSVs use normal Git.

New QRDQN runs keep static and dynamic execution evidence separate but cross-referenced. `environment.json` captures the runtime-visible hardware and software inventory at startup. `system_metrics.csv` records timestamped process/system/GPU samples, while `monitoring.json` records collection errors, field coverage, and numeric aggregates. `run_summary.json` is a generated, checksum-backed discovery view of the authoritative config, hardware, actual timestep count, metrics, timings, monitoring, and every exported TensorBoard scalar's latest value. Each manifest declares its own required artifacts.

Future per-row `runs/**/predictions*.csv` exports and downloaded `.tar.gz` bundles remain ignored. Existing committed prediction CSVs remain tracked. Use Git status, Git LFS, `.gitattributes` and `.gitignore` to identify files eligible for versioning.

After each validated physical campaign run, the generic filesystem exporter copies the complete sealed run directory outside the repository and creates a verified per-run `.tar.gz` plus SHA-256 sidecar. The copy includes Git, Git LFS, ignored, untracked, checkpoint, TensorBoard, log, monitoring, and prediction outputs because the complete physical run directory is the source. This is manual download/recovery convenience. A same-filesystem sibling destination is valid. A mounted volume, network share, or other mounted external destination works through the same filesystem-path interface.

To verify an official table, check its hash in the campaign summary and follow `artifact_dir` to the accepted attempt under the campaign directory. Compare that attempt’s `artifact_manifest.json` with the aggregate’s `manifest_sha256`, then compare the required files against the hashes and sizes in the manifest. The archived original specification uses the SHA-256 of canonical JSON with sorted keys and compact separators. The state, cache manifest and run files use their bytes. Use the repository’s line-ending attributes and verify Git LFS payloads. A pointer’s OID identifies the expected SHA-256, while the actual bytes can be checked in the checkout or local LFS object store. [Campaign summary](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/campaign_summary.json) · [Archived specification](../runs/final_campaign/final-experiment-v1-20261128T163450Z/campaign_spec_original.json) · [Campaign state](../runs/final_campaign/final-experiment-v1-20261128T163450Z/campaign_state.json) · [Git attributes](../.gitattributes) · [Results and accepted attempts](results.md#final-campaign-evidence)

To materialize the frozen campaign models, scalers and other LFS files for verification, run the following command at the repository root.

```sh
git lfs pull --include="runs/final_campaign/final-experiment-v1-20261128T163450Z/**"
```

The offline inference command verifies the source manifest and required file hashes before loading the model and scaler. [Artifact checks](../src/artifact_integrity.py)

## Preprocessing: training vs Phase-2 inference

For the principal QRDQN, training fits a StandardScaler to the selected training rows and applies it to the internal CICIDS2017 test. These inputs are standardized without clipping. Training also saves the 0.5th and 99.5th percentiles of the 76 unscaled canonical features. [Training implementation](../src/qrdqn_experiment.py) · [Frozen scaler](../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/qrdqn_main_random_full_s42_m42/attempt-1/scaler.joblib) · [Frozen training percentiles](../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/qrdqn_main_random_full_s42_m42/attempt-1/train_percentiles.npz) · [Manifest](../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/qrdqn_main_random_full_s42_m42/attempt-1/artifact_manifest.json)

The official Phase 2 run clipped the lab feature values to those bounds before applying the same scaler. Its config records `clip_z: null`, so it applied no additional clipping after scaling. The config binds the model, scaler, feature names, training percentiles and manifest of the principal QRDQN, as well as the private `lab_capture_traffic.csv` input (864,249,235 bytes, SHA-256 `0dc635ed3456006f6b155779b50db8efe550b39845df2f3523e3bfd7f2b13872`). [Official Phase 2 config](../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/phase2_fresh_main/attempt-1/config.json) · [Offline inference evidence](results.md#official-phase-2-evaluation)

## Dataset attribution, terms, and provenance

CICIDS2017 is attributed to the Canadian Institute for Cybersecurity, University of New Brunswick. The repository stores the curated flow CSVs in Git LFS. Original exports are kept locally. [Project notice](../NOTICE) · [Dataset terms](https://www.unb.ca/cic/datasets/ids-2017.html)

### Curated CICIDS2017 checksums

The table lists the exact concatenation order of the official campaign. These byte sizes and SHA-256 values identify the curated files. The upstream exports have their own columns and checksums.

| Order | File | Bytes | SHA-256 |
|---:|---|---:|---|
| 1 | `Monday-WorkingHours.pcap_ISCX.csv` | 176,927,918 | `852c4beb34eda186f32561fa79df7a0747e92e1a6535b01270820dd9ffe17f34` |
| 2 | `Tuesday-WorkingHours.pcap_ISCX.csv` | 135,078,995 | `52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851` |
| 3 | `Wednesday-workingHours.pcap_ISCX.csv` | 225,166,395 | `893c27dc968bf7a8adef1689f90be55ca4a4dc3088fb63d6ff247ac56856df2a` |
| 4 | `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 52,023,263 | `d67066211fb1689c78406f1506f4c44704ecb92088353d5c96d96d6474eb819d` |
| 5 | `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 83,102,436 | `6bcda3857c2504676034e3ea57762d38393cc734cb377a726bd5cb153961b1b5` |
| 6 | `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 58,316,725 | `53a41c24d570ea83b7ac55b2e94df94e7a8216aeb80a2af0246b6bc8bb543000` |
| 7 | `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 76,906,168 | `ca1824c51bfbb7b3c72290a11be04366ba8815878c6a1cc5c44cb1cee269e99b` |
| 8 | `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 77,123,859 | `6ff1580f5f81c0ae28a26f7631721018577f5f7c5e0feac28b795fcfe7b411ee` |

Verify the files with `Get-FileHash -Algorithm SHA256 -Path 'datasets/CICIDS2017/*.csv'` in PowerShell or `sha256sum datasets/CICIDS2017/*.csv` in Bash.

## Official campaign split

The official campaign reads the eight curated files in the exact weekday order shown in the [checksum table](#curated-cicids2017-checksums). It concatenates 2,830,743 rows before making the stratified 80/20 train/test split with `split_seed=42`. The full train partition contains 2,264,594 rows (1,818,477 benign and 446,117 attacks). The test partition contains 566,149 rows (454,620 benign and 111,529 attacks). The separate `model_seed=42` controls randomness in the principal QRDQN training. [Principal QRDQN config](../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/qrdqn_main_random_full_s42_m42/attempt-1/config.json) · [Official cache manifest](../runs/final_campaign/final-experiment-v1-20261128T163450Z/cache_manifest.json)

The `canonical_unscaled_v1` contract hashes the dtype, shape and contiguous bytes of each unscaled array. Observations contain 76 canonical `float32` flow values followed by 76 presence indicators. Labels are `int64`, with benign = 0 and attack = 1. The scaler is fitted after the split on the selected training rows. [Array hash implementation](../src/cicids_cache.py) · [Split implementation](../src/load_cicids2017.py)

| Array | Shape | SHA-256 |
|---|---|---|
| Training observations | `(2264594, 152)` | `906f992b36ebe3eb27c02702f393f2e5d91368ba5e8af9656ddbba13d5c871f3` |
| Training labels | `(2264594,)` | `cc8ea3a0656c238f96423015963e433c9bad94368506da936622b64b5ed596f8` |
| Test observations | `(566149, 152)` | `4547bef30001d8bc2c92a4c95885a07e7b60be31d908045d6c4c65931ff4d9d3` |
| Test labels | `(566149,)` | `f447be3b9d7da083ef953e38534408b6db03635e5bb8aae8f1f8173c0aa876b2` |

The size study subsets the training side by a stratified nested prefix, retaining the full random test. The seed study keeps the one-million-row training subset and same test. The day split uses the first three CSVs for training (1,668,530 rows) and the last five for testing (1,162,213 rows). Each targeted holdout tests one reserved capture (WebAttacks, Infilteration, PortScan or DDoS) and trains on the other seven. The QRDQN and Random Forest attempts in each of the seven matched comparisons record the same training and test fingerprints for observations and labels. [Size study](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/size_ladder.json) · [Seed study](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/seed_sensitivity.json) · [Day split](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/day_split.json) · [Holdouts](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/targeted_holdouts.json) · [Matched pairs](../runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/qrdqn_vs_rf.csv)

## Verification

CI installs the locked test dependencies on Python 3.12, runs pytest and runs Ruff. Synthetic CSV fixtures exercise the schema, seed-controlled splits, raw/cache parity, nested train sets and train-only scaling.

To reproduce the training-size protocol locally, materialize the curated LFS files and run `uv run python scripts/verify_fixed_test_split.py`. This optional command checks that taking a subset of the training rows leaves the test split intact. Campaign recording, resume and scientific validation use the campaign’s own configuration, run manifests and recorded observations.

See the [Spanish thesis build checklist](thesis/FINALIZATION_REGISTER.md) for the PDF and its evidence.
