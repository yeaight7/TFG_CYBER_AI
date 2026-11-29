"""Train one artifact-tracked QRDQN run with the frozen main-v1 profile."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence


_REPO_ROOT = Path(__file__).resolve().parent.parent
if __package__ in {None, ""}:  # Support direct execution by the campaign runner.
    sys.path.insert(0, str(_REPO_ROOT))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the main-v1 QRDQN defender on CICIDS2017.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--split-mode",
        type=str,
        default="random",
        choices=["random", "day", "exact-holdout"],
        help="Split mode: random, day, or one exact held-out official CSV.",
    )
    parser.add_argument(
        "--train-days", nargs="+", default=None,
        help="Day patterns for training (split-mode=day). Default: Monday Tuesday Wednesday",
    )
    parser.add_argument(
        "--test-days", nargs="+", default=None,
        help="Day patterns for testing (split-mode=day). Default: Thursday Friday",
    )
    parser.add_argument(
        "--holdout-csv",
        default=None,
        help="Exact official CSV filename required by --split-mode exact-holdout.",
    )
    parser.add_argument(
        "--timesteps", type=int, default=3_000_000,
        help="Total timesteps for training. Default: 3,000,000.",
    )
    parser.add_argument(
        "--train-max-rows", type=int, default=None,
        help=(
            "Benchmark: subsample only the TRAIN partition after the split; "
            "the test partition stays identical to the full run."
        ),
    )
    parser.add_argument(
        "--split-seed", type=int, default=42,
        help="Seed for random partitioning and nested train subsets. Default: 42",
    )
    parser.add_argument(
        "--model-seed", type=int, default=42,
        help="Seed for Python/NumPy/PyTorch/SB3/model/environment RNG. Default: 42",
    )
    parser.add_argument(
        "--profile",
        choices=["main-v1"],
        required=True,
        help="Use the frozen main-v1 experiment profile.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=_REPO_ROOT / "datasets" / "CICIDS2017",
        help="Configurable CICIDS2017 dataset root.",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=None,
        help="Canonical unscaled cache root.",
    )
    parser.add_argument(
        "--cache-policy",
        choices=["off", "prefer", "require"],
        default="require",
        help="Cache policy for the single-run API. Official runs use require.",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=_REPO_ROOT / "runs" / "cicids2017",
        help="Root under which the run directory is created.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Explicit physical run ID. Defaults to a timestamped MAIN identifier.",
    )
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=None,
        help=(
            "Save model checkpoints every N timesteps. 0 disables. "
            "main-v1 official default is 500k for runs of at least 1M timesteps."
        ),
    )
    parser.add_argument(
        "--checkpoint-keep",
        type=int,
        default=2,
        help="Number of newest verified model-only checkpoints to retain. Default: 2",
    )
    parser.add_argument(
        "--monitor-interval",
        type=float,
        default=30.0,
        help="Resource-monitoring interval in seconds. Default: 30",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        help=(
            "Set torch.set_num_threads(N) for CPU-side PyTorch work. "
            "Default leaves PyTorch runtime default unchanged."
        ),
    )
    parser.add_argument(
        "--torch-inter-op-threads",
        type=int,
        default=None,
        help=(
            "Set torch.set_num_interop_threads(N) when possible. "
            "Default leaves PyTorch runtime default unchanged."
        ),
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=8192,
        help="Batch size for deterministic test-set evaluation. Default: 8192",
    )
    parser.add_argument("--campaign-id", default=None)
    parser.add_argument("--logical-run-id", default=None)
    parser.add_argument("--attempt", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    from src.qrdqn_experiment import QRDQNRunConfig, run_qrdqn_experiment

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = args.run_id or f"MAIN_qrdqn_cicids2017_canonical_{args.split_mode}_{timestamp}"
    config = QRDQNRunConfig(
        artifact_root=args.artifact_root,
        run_id=run_id,
        dataset_root=args.dataset_root,
        cache_root=args.cache_root,
        cache_policy=args.cache_policy,
        split_mode=args.split_mode,
        split_seed=args.split_seed,
        model_seed=args.model_seed,
        profile_id=args.profile,
        timesteps=args.timesteps,
        train_max_rows=args.train_max_rows,
        holdout_csv=args.holdout_csv,
        train_days=None if args.train_days is None else tuple(args.train_days),
        test_days=None if args.test_days is None else tuple(args.test_days),
        checkpoint_freq=args.checkpoint_freq,
        checkpoint_keep=args.checkpoint_keep,
        monitor_interval=args.monitor_interval,
        eval_batch_size=args.eval_batch_size,
        torch_threads=args.torch_threads,
        torch_inter_op_threads=args.torch_inter_op_threads,
        campaign_id=args.campaign_id,
        logical_run_id=args.logical_run_id,
        attempt=args.attempt,
    )
    run_qrdqn_experiment(config)


if __name__ == "__main__":
    main()
