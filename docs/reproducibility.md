# Reproducibility Notes

## GPU experimental environment

The final campaign uses Python 3.12, PyTorch 2.15.0+cu132, and SB3/sb3-contrib 2.9.2. `pyproject.toml` declares the dependencies and `uv.lock` pins their resolution. Linux uses the PyTorch CUDA 13.2 wheel index. Other platforms use the CPU index.

```bash
uv sync --locked --python 3.12
```

Use `uv sync --locked --extra dev` for tests and lint. The original campaign dependency files, including the exploratory tuning extra, are available at revision `529d6f8`. The [GPU environment guide](gpu_experimental_environment.md) covers the campaign and artifact workflow. Per-run environment metadata records the installed packages, hardware, host driver, CUDA runtime, and storage alongside the input and artifact hashes. Use the original run’s recorded revision and environment for exact historical replay.

The archived MAIN attempt for campaign `final-experiment-v1-20261128T163450Z` records an AMD EPYC 9575F CPU, an NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPU, PyTorch 2.15.0+cu132 and CUDA 13.2 in `environment.json`. Consult the environment of each attempt when interpreting hardware or timing.

For pip-only installations, run `python -m pip install -r requirements.txt` with Python 3.12. The file lists locked runtime dependencies. Regenerate it after updating `uv.lock`:

```bash
uv export --locked --format requirements-txt --no-emit-project --no-default-groups \
  --no-annotate --no-hashes --emit-index-url --output-file requirements.txt
```

## CUDA 13.0 reference environment

For a same-host comparison, create an isolated environment from the `pyproject.toml` and `uv.lock` at commit `baa7257`. That revision pins Python 3.12, PyTorch 2.12.1+cu130, and SB3/sb3-contrib 2.8.0. Use its Python interpreter to run the benchmark from the current checkout. Keep the checkpoint, prepared observations, runtime options, and FP32 matmul precision consistent across comparisons.

Both stacks completed the QRDQN smoke test on a GeForce RTX 5090 Laptop GPU and produced identical actions from the fixed checkpoint. The short throughput measurements overlapped.

PyTorch 2.15 publishes CUDA 13.2 wheels for Python 3.12. Use NVIDIA's CUDA compatibility guidance when checking the actual host driver. [PyTorch release notes](https://github.com/pytorch/pytorch/releases/tag/v2.15.0) · [PyTorch wheel index](https://download.pytorch.org/whl/cu132/torch/) · [NVIDIA CUDA 13.2.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-toolkit-release-notes/index.html)

## Experimental artifact versioning

Campaign artifact roots intended for later evidence commits must be placed under the repository, for example `runs/final_campaign/`. Final models, retained checkpoints, TensorBoard events, joblib files, source datasets, PCAPs, existing prediction CSV evidence, and TensorBoard scalar CSVs use Git LFS. Small configs, metrics, environment metadata, manifests, checksums, logs, monitoring, timings, system metrics, run summaries, feature importances, and aggregate CSVs use normal Git.

New QRDQN runs keep static and dynamic execution evidence separate but cross-referenced. `environment.json` captures the runtime-visible hardware and software inventory at startup. `system_metrics.csv` records timestamped process/system/GPU samples, while `monitoring.json` records collection errors, field coverage, and numeric aggregates. `run_summary.json` is a generated, checksum-backed discovery view of the authoritative config, hardware, actual timestep count, metrics, timings, monitoring, and every exported TensorBoard scalar's latest value. Historical manifests remain valid because each manifest declares its own required artifacts.

Future per-row `runs/**/predictions*.csv` exports and downloaded `.tar.gz` bundles remain ignored. Existing committed prediction CSVs remain tracked. Git status, Git LFS, `.gitattributes`, and `.gitignore` determine which files are committed; there is no second manual import step.

After each validated physical campaign run, the generic filesystem exporter copies the complete sealed run directory outside the repository and creates a verified per-run `.tar.gz` plus SHA-256 sidecar. The copy includes Git, Git LFS, ignored, untracked, checkpoint, TensorBoard, log, monitoring, and prediction outputs because the complete physical run directory is the source. This is manual download/recovery convenience, not proof of off-host or independent durability; a same-filesystem sibling destination is valid. A mounted volume, network share, or other mounted external destination works through the same filesystem-path interface.

## Environment of the June development test

The June development test recorded its hardware and software in the following file.

```text
runs/cicids2017/MAIN_qrdqn_cicids2017_canonical_full_random_20260609_193655/environment.json
```

Git checks out the four manifest-backed JSON files in this historical MAIN with CRLF on all platforms, matching their checksums. Other runs retain their own declared integrity contracts.

That run used a machine with an NVIDIA GeForce RTX 3090 Ti and Linux. The artifact records Python 3.12.11, PyTorch 2.12.1+cu130, CUDA 13.0 and SB3/sb3-contrib 2.8.0.

## PyTorch Advisory Handling

PyTorch is an intentional dependency. The project imports `torch` directly and QRDQN/SB3 require it.

Repository scan status:

- No direct `torch.jit` usage.
- No direct `torch.jit.script` usage.
- No direct TorchScript save/load path.
- No direct `torch.load` usage.
- Model loading uses `QRDQN.load` / `DQN.load`, and scaler loading uses `joblib.load`; default CLI paths must resolve through `artifact_manifest.json` and pass SHA-256 verification before deserialization. Ad-hoc local artifacts require the explicit `--allow-unsafe-artifacts` override.

## Preprocessing: training vs Phase-2 inference

Training and the internal CICIDS2017 test evaluation use **StandardScaler only, with no clipping**: `src/qrdqn_experiment.py` computes the `p0.5 / p99.5` train percentiles and persists them, but the model is fit and evaluated on un-clipped, standardized features.

The fresh campaign Phase 2 entry uses the fresh MAIN's saved percentile bounds before scaling and the configured z-score clipping after scaling. The standalone historical inference path uses the supplied train-percentile file when requested. The historical [labeled Phase 2 config](../runs/phase2/P2v2_pred_20260610_161231_MAIN/config.json) records its clipping settings. Changing clipping changes the features presented to the policy. Even with identical transforms, the internal CICIDS2017 partition and the labeled lab capture remain separate evaluation populations.

## Dataset attribution, terms, and provenance

CICIDS2017 is attributed to the Canadian Institute for Cybersecurity, University of New Brunswick. Consult the [project notice](../NOTICE) and [original dataset terms](https://www.unb.ca/cic/datasets/ids-2017.html). The repository contains the curated flow CSVs under Git LFS. Original exports are kept locally. Historical NSL-KDD benchmark notes are in the [experiment archive](../experiments/nslkdd_experiments.md).

### Curated CICIDS2017 checksums

These SHA-256 values identify the curated inputs used in this project. The upstream CSVs have different columns and hashes.

| File | Bytes | SHA-256 |
|---|---|---|
| `Monday-WorkingHours.pcap_ISCX.csv` | 176,927,918 | `852c4beb34eda186f32561fa79df7a0747e92e1a6535b01270820dd9ffe17f34` |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | 135,078,995 | `52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851` |
| `Wednesday-workingHours.pcap_ISCX.csv` | 225,166,395 | `893c27dc968bf7a8adef1689f90be55ca4a4dc3088fb63d6ff247ac56856df2a` |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 52,023,263 | `d67066211fb1689c78406f1506f4c44704ecb92088353d5c96d96d6474eb819d` |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 83,102,436 | `6bcda3857c2504676034e3ea57762d38393cc734cb377a726bd5cb153961b1b5` |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 58,316,725 | `53a41c24d570ea83b7ac55b2e94df94e7a8216aeb80a2af0246b6bc8bb543000` |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 76,906,168 | `ca1824c51bfbb7b3c72290a11be04366ba8815878c6a1cc5c44cb1cee269e99b` |
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 77,123,859 | `6ff1580f5f81c0ae28a26f7631721018577f5f7c5e0feac28b795fcfe7b411ee` |

Verify locally with `sha256sum datasets/CICIDS2017/*.csv` (or `Get-FileHash -Algorithm SHA256`).

## Verification

CI installs the locked development environment on Python 3.12, runs pytest and runs Ruff. Synthetic CSV fixtures exercise the schema, seed-controlled splits, raw/cache parity, nested train sets and train-only scaling.

To reproduce the training-size protocol locally, materialize the curated LFS files and run `uv run python scripts/verify_fixed_test_split.py`. This optional command checks that taking a subset of the training rows leaves the test split intact. Campaign recording, resume and scientific validation use the campaign’s own configuration, run manifests and recorded observations.

### Why the seed-42 reference differs from the campaign

The June [seed-42 manifest](../runs/cicids2017/test_partition_reference_seed42.json) records the code at `02b1fd28`, where the random-split loader sorted the CSVs by filename. The campaign baseline at `529d6f8` reads the same files in weekday order before the stratified split. Both have 566,149 test labels, including 111,529 attacks. Assigning the same shuffled indices to differently ordered inputs selects different observations.

| Source order | Unscaled 566,149-row test observation SHA-256 |
| --- | --- |
| Alphabetical (June reference) | `cb175377f462672b3aeb3ad3dd8bff3ab506d8663755cb336d40f3ef9765035b` |
| Official weekday order (local campaign baseline and cleanup) | `4547bef30001d8bc2c92a4c95885a07e7b60be31d908045d6c4c65931ff4d9d3` |

The archived fresh MAIN from campaign `final-experiment-v1-20261128T163450Z` (logical run `qrdqn_main_random_full_s42_m42`, attempt 1) records the same test observation hash as the weekday-order reproduction. Its `config.json` records the eight source CSVs, `main-v1`, split and model seeds 42, and the `canonical_unscaled_v1` hash contract. Its test label hash is `f447be3b9d7da083ef953e38534408b6db03635e5bb8aae8f1f8173c0aa876b2`, which also matches the June reference.

The June hashes document the historical protocol. The campaign’s direct validation uses its own fresh MAIN as the reference. For matched QRDQN and Random Forest pairs the existing aggregation checks compare the two runs’ test hashes. Day splits, targeted holdouts and the Phase 2 capture use their own inputs. The historical difference requires no migration, training repeat or change to run status.

The [Spanish thesis build checklist](thesis/FINALIZATION_REGISTER.md) covers the PDF and its evidence. Retired training commands, the NSL-KDD adapter and tuning tools remain available at revision `529d6f8`. Research notes and drafts are recoverable from Git history.
