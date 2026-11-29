# TFG_CYBER_AI

This undergraduate thesis evaluates an offline network-flow defender. A QRDQN policy chooses whether to permit or block each flow. Experiments on CICIDS2017 compare the policy with a supervised Random Forest baseline. A separate evaluation applies the trained policy to flow records captured in an isolated home lab.

| Start here | What you can inspect |
| --- | --- |
| [Current Spanish thesis source](memoria/memoria.tex) · [Earlier draft PDF](memoria/memoria.pdf) | Research question, method, results and limitations |
| [Results](docs/results.md) · [Run artifacts](runs/README.md) | Each measured claim and the evidence for its specific run |
| [Reproducibility](docs/reproducibility.md) · [Campaign operating guide](docs/gpu_experimental_environment.md) | Locked environment, inputs, experiment commands and verification |
| [Spanish defense materials](docs/defensa/README.md) | Oral script, practice questions and tutor’s answer guide |

## How to read the experiments

The defender receives 76 canonical flow features and 76 presence indicators. It never observes the ground-truth label. Identifiers, timestamps and ports that can reveal the label are excluded. The random split measures in-dataset performance. Day splits and four targeted file holdouts test generalization across captures. Lab results use operator-labeled traffic and have limited external validity.

The thesis reports results from the final campaign, `final-experiment-v1-20261128T163450Z`. Its MAIN run and comparisons are documented in the [campaign matrix](experiments/final_experiment_campaign.json) and [results index](docs/results.md#final-campaign-evidence). The June development run remains traceable through its [configuration](runs/cicids2017/MAIN_qrdqn_cicids2017_canonical_full_random_20260609_193655/config.json) and [metrics](runs/cicids2017/MAIN_qrdqn_cicids2017_canonical_full_random_20260609_193655/metrics.json).

## Reproduce the workflow

Install Python 3.12, uv and Git LFS. From the repository root:

```sh
git lfs pull
uv sync --locked --extra dev --python 3.12
uv run pytest tests/
uv run ruff check .
```

To inspect the training interface without starting an experiment, run `uv run python src/train_rl_defender.py --help`. The maintained launcher uses `--profile main-v1`. The [GPU guide](docs/gpu_experimental_environment.md) covers cache validation, the campaign dry-run, training and export. The [Phase 2 guide](docs/phase%202/phase2_plan.md) identifies the private flow CSV required for offline inference.

The [documentation index](docs/README.md) links to the technical contracts and thesis build checks. The [experiment history](experiments/README.md) records earlier protocols and what their results can support.

## License and data

Original code and documentation are licensed under [AGPL-3.0](LICENSE). The curated CICIDS2017 files and dataset-derived artifacts have separate attribution and use terms. See the [project notice](NOTICE) and [curated file checksums](docs/reproducibility.md#curated-cicids2017-checksums).
