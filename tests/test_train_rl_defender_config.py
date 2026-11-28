import random
import subprocess
import sys
from pathlib import Path

import pytest

from src.train_rl_defender import parse_args


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_default_and_explicit_seeds_and_timesteps():
    defaults = parse_args(["--profile", "main-v1"])
    assert (defaults.split_seed, defaults.model_seed, defaults.timesteps) == (42, 42, 3_000_000)

    explicit = parse_args(
        ["--profile", "main-v1", "--split-seed", "7", "--model-seed", "99", "--timesteps", "1000"]
    )
    assert (explicit.split_seed, explicit.model_seed, explicit.timesteps) == (7, 99, 1000)


@pytest.mark.parametrize("entrypoint", [("src/train_rl_defender.py",), ("-m", "src.train_rl_defender")])
def test_cli_help_works_without_loading_ml_dependencies(entrypoint):
    result = subprocess.run(
        [sys.executable, "-S", *entrypoint, "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "--profile {main-v1}" in result.stdout
    assert "--cache-root" in result.stdout


@pytest.mark.parametrize(
    "flags",
    [
        ("--smoke",),
        ("--preset", "full"),
        ("--max-rows", "1000"),
        ("--no-canonical",),
        ("--seed", "17"),
        ("--training-profile", "main-experiment"),
    ],
)
def test_retired_flags_are_rejected_before_loading_ml_dependencies(tmp_path, flags):
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "src/train_rl_defender.py",
            "--profile",
            "main-v1",
            "--artifact-root",
            str(tmp_path / "runs"),
            *flags,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert f"unrecognized arguments: {flags[0]}" in result.stderr
    assert not (tmp_path / "runs").exists()


def test_cli_requires_explicit_profile(capsys):
    with pytest.raises(SystemExit) as exc_info:
        parse_args([])

    assert exc_info.value.code == 2
    assert "arguments are required: --profile" in capsys.readouterr().err


def test_model_seed_deterministically_controls_python_numpy_and_torch_rngs():
    import numpy as np
    import torch

    from src.qrdqn_experiment import seed_model_rngs

    seed_model_rngs(73)
    first = (random.random(), np.random.random(), torch.rand(1).item())

    seed_model_rngs(73)
    second = (random.random(), np.random.random(), torch.rand(1).item())

    seed_model_rngs(74)
    third = (random.random(), np.random.random(), torch.rand(1).item())

    assert first == second
    assert first != third


def test_cli_exposes_single_run_contract(tmp_path):
    parsed = parse_args(
        [
            "--profile",
            "main-v1",
            "--split-mode",
            "exact-holdout",
            "--holdout-csv",
            "held-out.csv",
            "--dataset-root",
            str(tmp_path / "dataset"),
            "--cache-root",
            str(tmp_path / "cache"),
            "--cache-policy",
            "require",
            "--artifact-root",
            str(tmp_path / "artifacts"),
            "--run-id",
            "example-run",
            "--checkpoint-freq",
            "500000",
            "--checkpoint-keep",
            "2",
            "--monitor-interval",
            "30",
        ]
    )

    assert parsed.profile == "main-v1"
    assert parsed.split_mode == "exact-holdout"
    assert parsed.holdout_csv == "held-out.csv"
    assert parsed.dataset_root == tmp_path / "dataset"
    assert parsed.cache_root == tmp_path / "cache"
    assert parsed.cache_policy == "require"
    assert parsed.artifact_root == tmp_path / "artifacts"
    assert parsed.run_id == "example-run"
    assert parsed.checkpoint_keep == 2
    assert parsed.monitor_interval == 30
