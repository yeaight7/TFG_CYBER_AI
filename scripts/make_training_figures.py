"""Render the thesis training figures from the accepted November campaign."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from datetime import datetime
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.make_final_campaign_thesis_figures import _style  # noqa: E402
from src.artifact_integrity import sha256_file  # noqa: E402
from src.campaign_aggregation import validate_aggregate_directory  # noqa: E402

CAMPAIGN = "final-experiment-v1-20261128T163450Z"
MAIN = "qrdqn_main_random_full_s42_m42"
RAW = ROOT / "runs" / "final_campaign" / CAMPAIGN
AGGREGATES = RAW.parent / "aggregates" / CAMPAIGN
GROUPS = (
    "main",
    "day_split",
    "size_ladder",
    "seed_sensitivity",
    "targeted_holdouts",
    "random_forest",
)


def physical_runs():
    """Resolve the aggregate rows once, with each physical training counted once."""
    summary = validate_aggregate_directory(AGGREGATES)
    if summary["campaign_id"] != CAMPAIGN:
        raise ValueError("Unexpected campaign ID")
    runs = {}
    for group in GROUPS:
        rows = json.loads((AGGREGATES / f"{group}.json").read_bytes())["rows"]
        for row in rows:
            if row["classification"] == "primary_model_training":
                runs[row["logical_run_id"]] = row
    return runs


@cache
def local_lfs_objects():
    location = subprocess.check_output(
        ["git", "rev-parse", "--git-path", "lfs/objects"], cwd=ROOT, text=True
    ).strip()
    return ROOT / location


class TrainingEvidence:
    """Check each input against its accepted attempt without changing the checkout."""

    def __init__(self, runs):
        self.runs = runs

    @cache
    def inventory(self, run_id):
        row = self.runs[run_id]
        path = RAW / row["artifact_dir"] / "artifact_manifest.json"
        if sha256_file(path) != row["manifest_sha256"]:
            raise ValueError(f"Unexpected attempt manifest: {path}")
        return json.loads(path.read_bytes())["inventory"]

    def read(self, run_id, relative_path):
        record = self.inventory(run_id)[relative_path]
        path = RAW / self.runs[run_id]["artifact_dir"] / relative_path
        data = path.read_bytes()
        if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
            oid = record["sha256"]
            if f"oid sha256:{oid}".encode() not in data.splitlines():
                raise ValueError(f"LFS pointer disagrees with the attempt manifest: {path}")
            obj = local_lfs_objects() / oid[:2] / oid[2:4] / oid
            if not obj.is_file():
                raise FileNotFoundError(f"Fetch the training scalar with Git LFS: {path}")
            data = obj.read_bytes()
        if (
            len(data) != record["size_bytes"]
            or hashlib.sha256(data).hexdigest() != record["sha256"]
        ):
            raise ValueError(f"Attempt checksum mismatch: {path}")
        return data

    @cache
    def exports(self, run_id):
        document = json.loads(
            self.read(run_id, "tensorboard_scalars/tensorboard_scalar_export_manifest.json")
        )
        return {entry["tag"]: entry for entry in document["exported_scalars"]}

    @cache
    def series(self, run_id, tag):
        entry = self.exports(run_id)[tag]
        data = self.read(run_id, f"tensorboard_scalars/{entry['csv']}")
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
        steps = np.array([int(row["step"]) for row in rows])
        values = np.array([float(row["value"]) for row in rows])
        if (
            len(rows) != entry["rows"]
            or not rows
            or np.any(np.diff(steps) <= 0)
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid scalar series: {run_id} {tag}")
        return steps, values


def plot_gpu(evidence, save):
    data = evidence.read(MAIN, "system_metrics.csv")
    samples = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    time = [datetime.fromisoformat(row["timestamp"]) for row in samples]
    minutes = np.array([(t - time[0]).total_seconds() / 60 for t in time])
    fig, axes = plt.subplots(2, 1, figsize=(5.55, 3.45), sharex=True, layout="constrained")
    for ax, field, unit, color in zip(
        axes,
        ("gpu_utilization_percent", "gpu_power_watts"),
        ("Uso de GPU (%)", "Potencia (W)"),
        ("#1863a5", "#a14a22"),
    ):
        values = [float(row[field]) for row in samples]
        ax.plot(minutes, values, color=color, linewidth=0.75, marker=".", markersize=2.5)
        ax.set_ylabel(unit)
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 104)
    axes[-1].set_xlim(-1, minutes[-1] + 1)
    axes[-1].set_xlabel("Minutos desde la primera muestra")
    save(fig, "aprendizaje_gpu")


def plot_primary(series, save):
    """Render the recorded QRDQN training scalars for the two full splits."""
    main = "qrdqn_main_random_full_s42_m42"
    day = "qrdqn_day_full_s42_m42"
    comparisons = (
        (main, "Partición aleatoria (principal)", "#195889", "-", "o"),
        (day, "Partición por días", "#A94C0A", (0, (3, 2)), "s"),
    )
    exploration_steps, exploration_values = series(main, "rollout/exploration_rate")
    day_steps, day_values = series(day, "rollout/exploration_rate")
    if not (
        np.array_equal(exploration_steps, day_steps)
        and np.array_equal(exploration_values, day_values)
    ):
        raise ValueError("Los registros de exploración difieren entre particiones")

    def style_axis(ax, *, x_max):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#A2ABB3")
        ax.tick_params(axis="both", length=3, width=0.7, color="#73808B", pad=4)
        ax.set_axisbelow(True)
        ax.grid(False)
        ax.grid(axis="y", color="#E0E5EA", linewidth=0.55)
        ax.set_xlim(0, x_max)
        ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3], ["0", "0,5", "1", "1,5", "2", "2,5", "3"])

    def plot_comparison(ax, tag, *, label_endpoint=False):
        for index, (run_id, label, color, linestyle, marker) in enumerate(comparisons):
            steps, values = series(run_id, tag)
            x = steps / 1_000_000
            ax.plot(
                x,
                values,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=2.2,
                markeredgewidth=0,
                linewidth=1.5,
                label=label,
            )
            if label_endpoint:
                endpoint = f"{values[-1]:,.0f}".replace(",", "\u202f")
                ax.annotate(
                    endpoint,
                    (x[-1], values[-1]),
                    xytext=(5, 5 if index == 0 else -5),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    color=color,
                    fontsize=9,
                    fontweight="medium",
                )

    width = 14 / 2.54
    x_label = "Pasos de entorno (millones)"
    with plt.rc_context(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "axes.labelsize": 9,
            "axes.labelcolor": "#263747",
            "xtick.color": "#394957",
            "ytick.color": "#394957",
            "text.color": "#263747",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
        }
    ):
        fig, ax = plt.subplots(figsize=(width, 7.0 / 2.54))
        fig.subplots_adjust(left=0.177, right=0.98, bottom=0.19, top=0.95)
        style_axis(ax, x_max=3.37)
        ax.axhline(0, color="#8D9AA6", linewidth=0.85, zorder=1)
        plot_comparison(ax, "rollout/ep_rew_mean", label_endpoint=True)
        ax.set_ylim(-12_350, 3_450)
        ax.set_yticks(
            [-12_000, -9_000, -6_000, -3_000, 0, 3_000],
            ["−12\u202f000", "−9\u202f000", "−6\u202f000", "−3\u202f000", "0", "3\u202f000"],
        )
        ax.set_ylabel("Retorno medio por episodio")
        ax.set_xlabel(x_label)
        ax.legend(loc="lower right", frameon=False, fontsize=8.5, handlelength=2.4)
        save(fig, "aprendizaje_retorno")

        fig, (loss_ax, exploration_ax) = plt.subplots(
            2,
            1,
            figsize=(width, 9.3 / 2.54),
            sharex=True,
            gridspec_kw={"height_ratios": [2, 1]},
        )
        fig.subplots_adjust(left=0.15, right=0.98, bottom=0.145, top=0.96, hspace=0.16)
        style_axis(loss_ax, x_max=3.05)
        style_axis(exploration_ax, x_max=3.05)
        plot_comparison(loss_ax, "train/loss")
        loss_ax.tick_params(axis="x", bottom=False, labelbottom=False)
        loss_ax.set_ylim(0, 8.5)
        loss_ax.set_yticks([0, 2, 4, 6, 8])
        loss_ax.set_ylabel("Pérdida cuantil de Huber")
        loss_ax.legend(loc="upper right", frameon=False, fontsize=8.5, handlelength=2.4)

        x = exploration_steps / 1_000_000
        y = exploration_values * 100
        exploration_ax.plot(
            x,
            y,
            color="#376054",
            linewidth=1.5,
            marker="o",
            markersize=2,
            markeredgewidth=0,
        )
        exploration_ax.set_ylim(-4, 101)
        exploration_ax.set_yticks([0, 50, 100], ["0 %", "50 %", "100 %"])
        exploration_ax.set_ylabel("ε programada")
        exploration_ax.set_xlabel(x_label)
        exploration_ax.annotate(
            "2 % en ambas particiones",
            (x[-1], y[-1]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="#376054",
        )
        save(fig, "aprendizaje_perdida_exploracion")


def plot_sensitivity(runs, series, save):
    """Renderiza las trayectorias de recompensa de semillas y escala."""
    seed_ids = ["qrdqn_ladder_1m_s42_m42"] + [
        f"qrdqn_seed_1m_s42_m{seed}" for seed in range(43, 47)
    ]
    ladder_ids = [
        f"qrdqn_ladder_{size}_s42_m42" for size in ("100k", "250k", "500k", "1m", "2m")
    ] + ["qrdqn_main_random_full_s42_m42"]
    ladder_labels = ("100 mil", "250 mil", "500 mil", "1 millón", "2 millones", "Completo (MAIN)")
    # La curva del peldaño de 1 millón conserva el mismo estilo en ambas figuras.
    blue = ("#0072B2", "-", "o")
    green = ("#00835C", "--", "s")
    orange = ("#B64700", "-.", "^")
    purple = ("#8A4E90", ":", "D")
    brown = ("#75574A", "-", "v")
    gray = ("#39495E", "--", "P")
    seed_styles = (blue, green, orange, purple, brown)
    ladder_styles = (brown, purple, orange, blue, green, gray)
    trajectories = {
        run_id: series(run_id, "rollout/ep_rew_mean")
        for run_id in dict.fromkeys([*seed_ids, *ladder_ids])
    }

    def setup(ax, title, x_limits, x_ticks):
        ax.set_title(title, loc="left", fontsize=10, fontweight="semibold", pad=5)
        ax.set_xlim(*x_limits)
        ax.set_xticks(x_ticks, [f"{x:g}".replace(".", ",") for x in x_ticks])
        ax.grid(color="#E4E9EE", linewidth=0.6)
        ax.axhline(0, color="#85909B", linewidth=0.7, zorder=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#A9B5BF")
        ax.tick_params(labelsize=8, length=3, color="#85909B")

    def reward_axis(ax):
        ax.set_ylabel("Recompensa media\npor episodio", fontsize=9)
        ax.set_yticks(
            [-12_000, -8_000, -4_000, 0, 2_000], ["−12 000", "−8 000", "−4 000", "0", "2 000"]
        )
        ax.set_ylim(-12_350, 3_000)

    fig, (overview, difference) = plt.subplots(
        2,
        1,
        figsize=(14 / 2.54, 4.6),
        layout="constrained",
        gridspec_kw={"height_ratios": (1.2, 1)},
    )
    seed_steps = trajectories[seed_ids[0]][0]
    if any(not np.array_equal(trajectories[run_id][0], seed_steps) for run_id in seed_ids):
        raise ValueError(
            "Los registros de las cinco semillas deben compartir los pasos observados."
        )
    seed_median = np.median([trajectories[run_id][1] for run_id in seed_ids], axis=0)
    seed_xticks = np.arange(7) * 0.2
    setup(overview, "Trayectorias con un presupuesto común", (0, 1.355), seed_xticks)
    setup(difference, "Diferencia respecto a la mediana en cada registro", (0, 1.355), seed_xticks)
    reward_axis(overview)
    difference.set_ylabel("Diferencia de\nrecompensa", fontsize=9)
    difference.set_xlabel("Pasos de interacción (millones)", fontsize=9)
    overview.tick_params(labelbottom=False)
    for run_id, (color, line, marker) in zip(seed_ids, seed_styles):
        steps, reward = trajectories[run_id]
        label = str(runs[run_id]["model_seed"])
        overview.plot(steps / 1e6, reward, color=color, ls=line, lw=1.4)
        difference.plot(
            steps / 1e6,
            reward - seed_median,
            label=label,
            color=color,
            ls=line,
            lw=1.15,
            marker=marker,
            markersize=3.4,
            markevery=2,
            markeredgewidth=0.6,
        )
    overview.legend(
        *difference.get_legend_handles_labels(),
        title="Semilla del modelo",
        title_fontsize=8,
        ncols=5,
        fontsize=8,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.39),
        borderaxespad=0,
        columnspacing=1.5,
        handlelength=2.1,
    )
    save(fig, "aprendizaje_semillas")

    fig, (overview, detail) = plt.subplots(
        2,
        1,
        figsize=(14 / 2.54, 4.8),
        layout="constrained",
        gridspec_kw={"height_ratios": (1.05, 1)},
    )
    setup(overview, "Horizonte completo de cada ejecución", (0, 3.065), np.arange(7) * 0.5)
    setup(detail, "Primeros 320 000 pasos", (0, 0.335), np.arange(5) * 0.08)
    reward_axis(overview)
    reward_axis(detail)
    overview.set_xlabel("Pasos de interacción (millones)", fontsize=9)
    detail.set_xlabel("Pasos de interacción (millones)", fontsize=9)

    for run_id, label, (color, line, marker) in zip(ladder_ids, ladder_labels, ladder_styles):
        steps, reward = trajectories[run_id]
        hollow = run_id == ladder_ids[0]
        points = {
            "marker": "o" if hollow else marker,
            "markeredgewidth": 0.9,
            "markerfacecolor": "none" if hollow else color,
        }
        overview.plot(
            steps / 1e6,
            reward,
            color=color,
            ls=line,
            lw=1.45,
            label=label,
            markevery=[-1],
            markersize=7 if hollow else 4,
            **points,
        )
        early = steps <= 320_000
        detail.plot(
            steps[early] / 1e6,
            reward[early],
            color=color,
            ls=line,
            lw=1.35,
            markersize=7 if hollow else 3.7,
            zorder=4 if hollow else 3,
            **points,
        )
    overview.legend(
        title="Filas de entrenamiento",
        title_fontsize=8,
        ncols=3,
        fontsize=8,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.47),
        borderaxespad=0,
        columnspacing=1.5,
        handlelength=2.2,
    )
    save(fig, "aprendizaje_escala")


def plot_scenarios(runs, series, save):
    """Plot retained-file training returns and the seven matched training durations."""
    holdouts = [
        ("qrdqn_holdout_webattacks_m42", "Web Attacks"),
        ("qrdqn_holdout_infilteration_m42", "Infiltration"),
        ("qrdqn_holdout_portscan_m42", "PortScan"),
        ("qrdqn_holdout_ddos_m42", "DDoS"),
    ]
    fig, axes = plt.subplots(
        2, 2, figsize=(5.55, 3.9), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (run_id, label) in zip(axes.flat, holdouts):
        steps, values = series(run_id, "rollout/ep_rew_mean")
        x = steps / 1_000_000
        ax.axhline(0, color="#89959c", lw=0.7)
        ax.plot(x, values, color="#195889", lw=1.5, marker=".", markersize=3)
        ax.set_title(label, loc="left", fontweight="semibold")
        ax.set_ylim(-12200, 2800)
        ax.set_xticks([0, 0.5, 1], ["0", "0,5", "1"])
        ax.set_yticks([-12000, -8000, -4000, 0], ["−12 000", "−8 000", "−4 000", "0"])
        last = f"{values[-1]:,.0f}".replace(",", " ")
        ax.set_title(f"Final  {last}", loc="right", fontsize=8, color="#195889")
    fig.supxlabel("Pasos de interacción (millones)", fontsize=9)
    fig.supylabel("Retorno medio por episodio", fontsize=9)
    save(fig, "aprendizaje_escenarios")

    # Solo se comparan las siete parejas aceptadas; la fase es training en
    # ambas familias, aunque el presupuesto se mide en unidades distintas.
    scenario_labels = {
        "random_full": "Aleatoria completa",
        "random_1m": "Aleatoria, 1 millón",
        "day_full": "Por días",
        "holdout_webattacks": "Web Attacks",
        "holdout_infilteration": "Infiltration",
        "holdout_portscan": "PortScan",
        "holdout_ddos": "DDoS",
    }
    with (AGGREGATES / "qrdqn_vs_rf.csv").open(encoding="utf-8", newline="") as source:
        pairs = list(csv.DictReader(source))
    fig, ax = plt.subplots(figsize=(14 / 2.54, 3.8), constrained_layout=True)
    q_times, rf_times, labels = [], [], []
    for pair in pairs:
        qrow = runs[pair["qrdqn_logical_run_id"]]
        rrow = runs[pair["rf_logical_run_id"]]
        qtrain = qrow["timings"]["phases"]["training"]
        rtrain = rrow["timings"]["phases"]["training"]
        q_times.append(qtrain["duration_seconds"] / 60)
        rf_times.append(rtrain["duration_seconds"] / 60)
        labels.append(scenario_labels[pair["comparison_id"]])
    y = np.arange(len(labels))
    for yi, qmin, rfmin in zip(y, q_times, rf_times):
        ax.plot([rfmin, qmin], [yi, yi], color="#bbbbbb", lw=1.2, zorder=1)
    ax.scatter(q_times, y, s=35, marker="o", color="#0072B2", label="QRDQN", zorder=2)
    ax.scatter(rf_times, y, s=35, marker="s", color="#D55E00", label="RF", zorder=2)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Duración medida de la fase de entrenamiento (minutos)")
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([0.2, 0.5, 1, 5, 10, 50, 100], ["0,2", "0,5", "1", "5", "10", "50", "100"])
    ax.grid(axis="x", color="#d9d9d9", lw=0.6)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.5)
    save(fig, "aprendizaje_tiempos")


def render(output):
    output = output.resolve()
    if any(
        output.is_relative_to(folder)
        for folder in (RAW.parent, ROOT / "memoria/figuras/final_campaign")
    ):
        raise ValueError("The output directory is inside the archived campaign evidence")
    runs = physical_runs()
    evidence = TrainingEvidence(runs)
    for run_id, row in runs.items():
        if json.loads(evidence.read(run_id, "timing.json")) != row["timings"]:
            raise ValueError(f"Timing mismatch: {run_id}")

    outputs = {}

    def save(fig, stem):
        path = staging / (stem + ".pdf")
        fig.savefig(path, metadata={"Title": stem, "CreationDate": None, "ModDate": None})
        outputs[path.name] = sha256_file(path)
        plt.close(fig)

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        _style(plt)
        plt.rcParams.update(
            {"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
        )
        plot_primary(evidence.series, save)
        plot_sensitivity(runs, evidence.series, save)
        plot_scenarios(runs, evidence.series, save)
        plot_gpu(evidence, save)
        manifest = {
            "campaign_id": CAMPAIGN,
            "campaign_summary_sha256": sha256_file(AGGREGATES / "campaign_summary.json"),
            "outputs_sha256": outputs,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        for filename in (*outputs, "manifest.json"):
            (staging / filename).replace(output / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "memoria/figuras/entrenamiento")
    render(parser.parse_args().output_dir)
