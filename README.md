# TFG_CYBER_AI

This Spanish undergraduate thesis evaluates an offline intrusion detector. A QRDQN policy classifies each network flow as permit or block. Random Forest provides a supervised comparison on seven matched CICIDS2017 partitions. The campaign also evaluated the frozen QRDQN on flow records from an isolated home lab.

| What to inspect | Where to start |
| --- | --- |
| Accepted measurements | [Results and comparisons](docs/results.md) · [Validated campaign summary](runs/final_campaign/aggregates/final-experiment-v1-20261128T163450Z/campaign_summary.json) |
| Frozen models, scalers and feature order | [Files in the accepted attempts](docs/results.md#frozen-models-and-preprocessing) |
| Inputs, splits and reproduction | [Official campaign split](docs/reproducibility.md#official-campaign-split) · [Campaign operating guide](docs/gpu_experimental_environment.md) · [Offline laboratory evaluation](docs/phase%202/AGENT_CONTEXT.md) |
| Sources for the 16 manuscript figures | [Figure audit and rendering commands](docs/thesis/FIGURE_AUDIT.md) |
| Spanish manuscript and remaining work | [LaTeX source](memoria/memoria.tex) · [Tracked draft PDF](memoria/memoria.pdf) · [Finalization register](docs/thesis/FINALIZATION_REGISTER.md) · [Defense materials](docs/defensa/README.md) |

## Experimental design

The official campaign, `final-experiment-v1-20261128T163450Z`, trained 15 QRDQN models and seven Random Forest models. Two QRDQN models each supplied a second comparison point, giving 24 points from 22 trained models. Five auxiliary jobs covered direct validation, bootstrap intervals, exact duplicates, shuffled labels and offline laboratory evaluation. [Locked design](experiments/final_experiment_campaign.json)

The defender receives 76 canonical flow features and 76 column-presence indicators. The random split measures performance within CICIDS2017. A split by day and four targeted capture holdouts measure transfer across captures. The private laboratory evaluation uses operator labels and reports its own results. [Run artifact index](runs/README.md)

## Local verification

From the repository root with Git LFS, Python 3.12 and uv installed, run the following commands.

```sh
git lfs pull
uv sync --locked --extra dev --python 3.12
uv run --locked pytest tests/
uv run --locked ruff check .
```

The [documentation index](docs/README.md) links the technical contracts and manuscript materials.

## License and data

Original code and documentation are licensed under [AGPL-3.0](LICENSE). The curated CICIDS2017 files and dataset-derived artifacts have separate attribution and use terms. See the [project notice](NOTICE) and [curated file checksums](docs/reproducibility.md#curated-cicids2017-checksums).
