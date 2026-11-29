"""Render thesis-quality final figures from a complete campaign aggregate.

The script is intentionally fail-closed: it validates aggregate checksums and
campaign completeness before importing plotting code or creating an output
directory. It has no example-data or partial-campaign mode.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

if __package__ in {None, ""}:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.campaign_aggregation import (  # noqa: E402
    AGGREGATE_FILES,
    CampaignAggregationError,
    validate_aggregate_directory,
    validate_output_path,
)


BLUE = "#2A78D6"
AQUA = "#1BAF7A"
RED = "#E34948"
INK = "#0B0B0B"
MUTED = "#52514E"
GRID = "#E1E0D9"
OUTPUT_STEMS = (
    "final_main_confusion_matrix",
    "final_main_bootstrap_intervals",
    "final_main_duplicate_analysis",
    "final_day_generalisation",
    "final_size_ladder",
    "final_seed_sensitivity",
    "final_targeted_holdouts",
    "final_qrdqn_vs_rf",
    "final_phase2_diagnostics",
)
EDITORIAL_STEMS = {
    "final_main_confusion_matrix": "matriz_confusion",
    "final_main_bootstrap_intervals": "intervalos_bootstrap",
    "final_main_duplicate_analysis": "coincidencias_exactas",
    "final_day_generalisation": "particion_por_dias",
    "final_size_ladder": "tamano_entrenamiento",
    "final_seed_sensitivity": "semillas_modelo",
    "final_targeted_holdouts": "capturas_reservadas",
    "final_qrdqn_vs_rf": "comparacion_qrdqn_rf",
    "final_phase2_diagnostics": "inferencia_laboratorio",
}
SCENARIO_LABELS = {
    "random_full": "Aleatoria completa",
    "random_1m": "Aleatoria, 1 millón",
    "day_full": "Por días",
    "holdout_webattacks": "Web Attacks",
    "holdout_infilteration": "Infiltration",
    "holdout_portscan": "PortScan",
    "holdout_ddos": "DDoS",
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render PDF/SVG/PNG thesis figures only from a checksum-validated, "
            "complete final-campaign aggregate."
        )
    )
    parser.add_argument("--aggregate-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--editorial", action="store_true", help="Render Spanish editorial PDFs for the thesis.")
    return parser.parse_args(argv)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise CampaignAggregationError(f"Expected JSON object: {path.name}")
    return payload


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CampaignAggregationError(f"Missing numeric value for {label}")
    return float(value)


def _csv_number(value: Any, *, label: str) -> float:
    if value in (None, ""):
        raise CampaignAggregationError(f"Missing numeric value for {label}")
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise CampaignAggregationError(f"Invalid numeric value for {label}") from error


def _rows(document: Mapping[str, Any], *, label: str) -> list[dict[str, Any]]:
    value = document.get("rows")
    if not isinstance(value, list) or not value or not all(isinstance(row, dict) for row in value):
        raise CampaignAggregationError(f"Missing aggregate rows for {label}")
    return value


def _metric(row: Mapping[str, Any], name: str) -> float:
    metrics = row.get("metrics")
    if not isinstance(metrics, Mapping):
        raise CampaignAggregationError(f"Missing metrics for {row.get('logical_run_id')}")
    return _number(metrics.get(name), label=f"{row.get('logical_run_id')}.{name}")


def _style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 1.0,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _despine(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig: Any, directory: Path, stem: str, *, editorial: bool = False) -> list[str]:
    produced: list[str] = []
    for suffix in (("pdf",) if editorial else ("pdf", "svg", "png")):
        path = directory / f"{stem}.{suffix}"
        options: dict[str, Any] = {"dpi": 240}
        if suffix == "pdf":
            options["metadata"] = {
                "Title": stem,
                "Author": "TFG_CYBER_AI",
                "Creator": "make_final_campaign_thesis_figures.py",
                "CreationDate": None,
                "ModDate": None,
            }
        elif suffix == "svg":
            options["metadata"] = {"Title": stem, "Date": None}
        elif suffix == "png":
            options["metadata"] = {"Software": "make_final_campaign_thesis_figures.py"}
        fig.savefig(path, format=suffix, **options)
        produced.append(path.name)
    return produced


def _grouped_bars(
    ax: Any,
    labels: Sequence[str],
    left: Sequence[float],
    right: Sequence[float],
    *,
    left_label: str = "QRDQN",
    right_label: str = "Random Forest",
) -> None:
    import numpy as np

    x = np.arange(len(labels))
    width = 0.36
    ax.bar(x - width / 2, left, width, color=BLUE, label=left_label)
    ax.bar(x + width / 2, right, width, color=AQUA, label=right_label)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.03)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    _despine(ax)


def _fig_main_cm(plt: Any, data: Mapping[str, Any], *, editorial: bool = False) -> Any:
    import numpy as np

    row = _rows(data["main"], label="main")[0]
    matrix = np.array(
        [
            [_metric(row, "tn"), _metric(row, "fp")],
            [_metric(row, "fn"), _metric(row, "tp")],
        ]
    )
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    if editorial:
        edges = np.arange(3) - 0.5
        ax.pcolormesh(edges, edges, matrix, cmap="Blues")
        ax.set_aspect("equal")
        ax.invert_yaxis()
    else:
        ax.imshow(matrix, cmap="Blues")
    total = matrix.sum()
    for i in range(2):
        for j in range(2):
            count = f"{int(matrix[i, j]):,}"
            fraction = f"{matrix[i, j] / total:.2%}"
            if editorial:
                count = count.replace(",", "\u202f")
                fraction = fraction.replace(".", ",").replace("%", " %")
            ax.text(
                j,
                i,
                f"{count}\n{fraction}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] > matrix.max() * 0.45 else INK,
                fontweight="bold",
            )
    ax.set_xticks([0, 1], ["Permitir", "Bloquear"] if editorial else ["PERMIT", "BLOCK"])
    ax.set_yticks([0, 1], ["Benigno", "Ataque"] if editorial else ["BENIGN", "ATTACK"])
    ax.set_xlabel("Decisión")
    ax.set_ylabel("Clase real")
    ax.set_title("Partición aleatoria completa" if editorial else "MAIN final · matriz de confusión")
    ax.grid(False)
    return fig


def _fig_bootstrap(plt: Any, data: Mapping[str, Any], *, editorial: bool = False) -> Any:
    result = data["bootstrap"].get("result")
    ci = result.get("metrics_ci") if isinstance(result, Mapping) else None
    wanted = [
        ("accuracy", "Exactitud"),
        ("balanced_accuracy", "Exactitud equilibrada" if editorial else "Exactitud bal."),
        ("mcc", "MCC"),
        ("recall_attack", "Sensibilidad al ataque" if editorial else "Recall ataque"),
        ("f1_attack", "F1 de ataque" if editorial else "F1 ataque"),
        ("fpr", "FPR"),
        ("fnr", "FNR"),
    ]
    available = [(key, label, ci.get(key)) for key, label in wanted if isinstance(ci, Mapping) and isinstance(ci.get(key), Mapping)]
    if not available:
        raise CampaignAggregationError("Fresh MAIN bootstrap has no plottable intervals")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), layout="constrained")
    for ax, errors, title in zip(axes, (False, True), ("Métricas de clasificación", "Tasas de error")):
        labels, points, low, high = [], [], [], []
        for key, label, record in available:
            if (key in {"fpr", "fnr"}) != errors:
                continue
            labels.append(label)
            points.append(_number(record.get("point"), label=f"bootstrap.{key}.point"))
            low.append(_number(record.get("ci95_low"), label=f"bootstrap.{key}.ci95_low"))
            high.append(_number(record.get("ci95_high"), label=f"bootstrap.{key}.ci95_high"))
        y = list(range(len(labels)))
        errors_low = [point - bound for point, bound in zip(points, low)]
        errors_high = [bound - point for point, bound in zip(points, high)]
        ax.errorbar(points, y, xerr=[errors_low, errors_high], fmt="o", color=BLUE, capsize=3)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel("Valor e IC bootstrap al 95 %")
        ax.set_title(title)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        _despine(ax)
    fig.suptitle(
        "Intervalos en la partición aleatoria completa"
        if editorial else "MAIN final · precisión sobre el test fijo"
    )
    return fig


def _fig_duplicates(plt: Any, data: Mapping[str, Any], *, editorial: bool = False) -> Any:
    result = data["duplicates"].get("result")
    if not isinstance(result, Mapping):
        raise CampaignAggregationError("Fresh MAIN duplicate result is missing")
    leakage = result.get("cross_split_leakage_feature_only")
    if not isinstance(leakage, Mapping):
        raise CampaignAggregationError("Fresh MAIN cross-split duplicate result is missing")
    overall = result.get("overall_duplicates_feature_only")
    if not isinstance(overall, Mapping):
        raise CampaignAggregationError("Fresh MAIN overall duplicate result is missing")
    labels = [
        "Test ya presente\nen train",
        "Duplicados\nen total",
        "Ataques test\nya en train",
        "Benignos test\nya en train",
    ]
    if editorial:
        labels = [
            "Prueba con\ncoincidencia",
            "Duplicados\nen el conjunto",
            "Ataques con\ncoincidencia",
            "Benignos con\ncoincidencia",
        ]
    values = [
        _number(leakage.get("pct_of_test"), label="duplicates.pct_of_test"),
        _number(overall.get("duplicate_pct"), label="duplicates.duplicate_pct"),
        _number(leakage.get("attack_pct_of_test_attacks"), label="duplicates.attack_pct_of_test_attacks"),
        _number(leakage.get("benign_pct_of_test_benigns"), label="duplicates.benign_pct_of_test_benigns"),
    ]
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    bars = ax.bar(labels, values, color=[BLUE, AQUA, RED, "#898781"][: len(values)])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f} %", ha="center", va="bottom")
    ax.set_ylabel("Porcentaje de filas")
    ax.set_title(
        "Partición aleatoria completa · coincidencias exactas"
        if editorial else "MAIN final · duplicados exactos"
    )
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    _despine(ax)
    return fig


def _fig_day(plt: Any, data: Mapping[str, Any], *, editorial: bool = False) -> Any:
    rows = _rows(data["day"], label="day split")
    by_model = {row.get("model_family"): row for row in rows}
    qrdqn, rf = by_model.get("qrdqn"), by_model.get("random_forest")
    if not isinstance(qrdqn, Mapping) or not isinstance(rf, Mapping):
        raise CampaignAggregationError("Day split lacks matched QRDQN/RF rows")
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    labels = (
        ["Sensibilidad\nal ataque", "F1 de ataque", "Exactitud\nequilibrada"]
        if editorial else ["Recall ataque", "F1 ataque", "Exactitud bal."]
    )
    _grouped_bars(ax, labels, [_metric(qrdqn, "recall_attack"), _metric(qrdqn, "f1_attack"), _metric(qrdqn, "balanced_accuracy")], [_metric(rf, "recall_attack"), _metric(rf, "f1_attack"), _metric(rf, "balanced_accuracy")])
    ax.set_title("Partición por días" if editorial else "Partición completa por días")
    ax.legend(loc="upper right")
    return fig


def _fig_ladder(plt: Any, data: Mapping[str, Any], *, editorial: bool = False) -> Any:
    rows = _rows(data["ladder"], label="size ladder")
    x = [int(row.get("train_rows") or row.get("train_max_rows")) for row in rows]
    fig, ax = plt.subplots(figsize=(6.1, 3.5))
    f1 = [_metric(row, "f1_attack") for row in rows]
    recall = [_metric(row, "recall_attack") for row in rows]
    ax.plot(x, f1, marker="o", color=BLUE, label="F1 de ataque" if editorial else "F1 ataque")
    ax.plot(x, recall, marker="s", color=AQUA, label="Sensibilidad al ataque" if editorial else "Recall ataque")
    ax.set_xscale("log")
    lower, upper = min(*f1, *recall), max(*f1, *recall)
    margin = max(0.001, 0.12 * (upper - lower))
    ax.set_ylim(max(0, lower - margin), min(1.003, upper + margin))
    ax.set_xlabel("Filas de entrenamiento (escala logarítmica)")
    ax.set_ylabel("Métrica")
    ax.set_title(
        "QRDQN · tamaño y presupuesto de entrenamiento"
        if editorial else "QRDQN · escalera de tamaño y presupuesto proporcional"
    )
    ax.legend(loc="lower right")
    _despine(ax)
    return fig


def _fig_seeds(plt: Any, data: Mapping[str, Any], *, editorial: bool = False) -> Any:
    rows = _rows(data["seeds"], label="seed sensitivity")
    seeds = [int(row["model_seed"]) for row in rows]
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    f1 = [_metric(row, "f1_attack") for row in rows]
    recall = [_metric(row, "recall_attack") for row in rows]
    ax.plot(seeds, f1, marker="o", color=BLUE, label="F1 de ataque" if editorial else "F1 ataque")
    ax.plot(seeds, recall, marker="s", color=AQUA, label="Sensibilidad al ataque" if editorial else "Recall ataque")
    ax.set_xticks(seeds)
    lower, upper = min(*f1, *recall), max(*f1, *recall)
    margin = max(0.001, 0.12 * (upper - lower))
    ax.set_ylim(max(0, lower - margin), min(1.003, upper + margin))
    ax.set_xlabel(
        "Semilla del modelo (semilla de partición: 42)"
        if editorial else "Semilla del modelo (split seed = 42)"
    )
    ax.set_ylabel("Métrica")
    ax.set_title(
        "QRDQN con un millón de filas"
        if editorial else "QRDQN · sensibilidad a semilla en 1M de filas", pad=22
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, borderaxespad=0)
    _despine(ax)
    return fig


def _fig_holdouts(plt: Any, data: Mapping[str, Any], *, editorial: bool = False) -> Any:
    rows = [row for row in data["comparisons"] if str(row.get("comparison_id", "")).startswith("holdout_")]
    if len(rows) != 4:
        raise CampaignAggregationError("Expected four matched targeted holdouts")
    names = (
        [SCENARIO_LABELS[row["comparison_id"]] for row in rows]
        if editorial else [
            str(row["comparison_id"]).removeprefix("holdout_").replace("infilteration", "infiltration").title()
            for row in rows
        ]
    )
    fig, ax = plt.subplots(figsize=(6.3, 3.5))
    _grouped_bars(ax, names, [_csv_number(row.get("qrdqn_f1_attack"), label="holdout qrdqn f1") for row in rows], [_csv_number(row.get("rf_f1_attack"), label="holdout rf f1") for row in rows])
    ax.set_title("Capturas reservadas · F1 de ataque" if editorial else "Cuatro escenarios retenidos · F1 de ataque")
    ax.legend(loc="upper center", ncol=2)
    return fig


def _fig_comparison(plt: Any, data: Mapping[str, Any], *, editorial: bool = False) -> Any:
    rows = data["comparisons"]
    labels = [str(row["comparison_id"]).replace("holdout_", "").replace("random_", "random ").replace("day_full", "día") for row in rows]
    if editorial:
        line_breaks = {"random_full": "Aleatoria\ncompleta", "random_1m": "Aleatoria\n1 millón"}
        labels = [
            line_breaks.get(row["comparison_id"], SCENARIO_LABELS[row["comparison_id"]])
            for row in rows
        ]
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.7), sharex=True)
    sensitivity = "Sensibilidad al ataque" if editorial else "Recall de ataque"
    for ax, metric, title in ((axes[0], "recall_attack", sensitivity), (axes[1], "f1_attack", "F1 de ataque")):
        _grouped_bars(ax, labels, [_csv_number(row.get(f"qrdqn_{metric}"), label=f"qrdqn {metric}") for row in rows], [_csv_number(row.get(f"rf_{metric}"), label=f"rf {metric}") for row in rows])
        ax.set_title(title, loc="left")
    axes[0].legend(loc="upper right")
    axes[1].tick_params(axis="x", rotation=0 if editorial else 25)
    fig.suptitle(
        "QRDQN y Random Forest por escenario" if editorial else "Comparaciones emparejadas QRDQN--Random Forest",
        y=1.01,
    )
    fig.tight_layout()
    return fig


def _fig_phase2(plt: Any, data: Mapping[str, Any], *, editorial: bool = False) -> Any:
    result = data["phase2"].get("result")
    diagnostics = data["phase2"].get("diagnostics")
    if not isinstance(result, Mapping) or not isinstance(diagnostics, Mapping):
        raise CampaignAggregationError("Fresh Phase 2 result or diagnostics are missing")
    candidates = [
        ("accuracy", "Exactitud"),
        ("recall_attack", "Sensibilidad\nal ataque" if editorial else "Recall ataque"),
        ("f1_attack", "F1 de ataque" if editorial else "F1 ataque"),
        ("block_rate", "Tasa de bloqueo"),
    ]
    metrics = [(key, label, float(result[key])) for key, label in candidates if isinstance(result.get(key), (int, float)) and not isinstance(result.get(key), bool)]
    if not metrics:
        raise CampaignAggregationError("Fresh Phase 2 has no plottable metrics")
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    bars = ax.bar([label for _, label, _ in metrics], [value for _, _, value in metrics], color=[BLUE, AQUA, BLUE, RED][: len(metrics)])
    for bar, (_, _, value) in zip(bars, metrics):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom")
    ax.set_ylim(0, 1.08)
    ax.set_title("Inferencia en la captura de laboratorio" if editorial else "Fase 2 fresca · inferencia offline")
    ax.set_ylabel("Valor")
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    note = []
    for key, label in (("z_abs_max", "máx |z|"), ("z_abs_mean", "media |z|")):
        if isinstance(diagnostics.get(key), (int, float)):
            note.append(f"{label}: {float(diagnostics[key]):.3f}")
    if note:
        ax.text(0.99, -0.17, " · ".join(note), transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=8)
    _despine(ax)
    return fig


def _load_data(aggregate_dir: Path) -> dict[str, Any]:
    return {
        "main": _read_json(aggregate_dir / "main.json"),
        "bootstrap": _read_json(aggregate_dir / "main_bootstrap_ci.json"),
        "duplicates": _read_json(aggregate_dir / "main_duplicate_analysis.json"),
        "day": _read_json(aggregate_dir / "day_split.json"),
        "ladder": _read_json(aggregate_dir / "size_ladder.json"),
        "seeds": _read_json(aggregate_dir / "seed_sensitivity.json"),
        "phase2": _read_json(aggregate_dir / "phase2_fresh_main.json"),
        "comparisons": _read_csv(aggregate_dir / "qrdqn_vs_rf.csv"),
    }


def _editorial_references(
    repo_root: Path, campaign_id: str, aggregate_inputs: Mapping[str, Any]
) -> dict[str, Any]:
    archive = repo_root / "memoria/figuras/final_campaign"
    manifest_path = archive / "figure_manifest.json"
    manifest = _read_json(manifest_path)
    if manifest["campaign_id"] != campaign_id:
        raise CampaignAggregationError("Archived figures are from a different campaign")
    if manifest["aggregate_inputs"] != aggregate_inputs:
        raise CampaignAggregationError("Aggregate inputs differ from the archived figure manifest")
    figures = {}
    for original, editorial in EDITORIAL_STEMS.items():
        path = archive / f"{original}.pdf"
        record = manifest["outputs"][path.name]
        if _sha256(path) != record["sha256"] or path.stat().st_size != record["size_bytes"]:
            raise CampaignAggregationError(f"Archived figure does not match its manifest: {path}")
        figures[f"{editorial}.pdf"] = {"path": path.relative_to(repo_root).as_posix(), **record}
    return {
        "reference_manifest": {
            "path": manifest_path.relative_to(repo_root).as_posix(),
            "sha256": _sha256(manifest_path),
        },
        "reference_figures": figures,
    }


def render(aggregate_dir: Path, output_dir: Path, *, editorial: bool = False) -> dict[str, Any]:
    aggregate_dir = aggregate_dir.resolve()
    output_dir = output_dir.resolve()
    repo_root = Path(__file__).resolve().parent.parent
    summary = validate_aggregate_directory(aggregate_dir)
    editorial_destination = editorial and output_dir == repo_root / "memoria/figuras/evaluacion"
    if not editorial_destination:
        output_dir = validate_output_path(output_dir, repo_root=repo_root, source_dir=aggregate_dir)
    aggregate_inputs = {
        filename: {
            "sha256": _sha256(aggregate_dir / filename),
            "size_bytes": (aggregate_dir / filename).stat().st_size,
        }
        for filename in AGGREGATE_FILES
    }
    references = (
        _editorial_references(repo_root, summary["campaign_id"], aggregate_inputs)
        if editorial else {}
    )
    aggregate_location = (
        aggregate_dir.relative_to(repo_root).as_posix()
        if editorial and aggregate_dir.is_relative_to(repo_root)
        else str(aggregate_dir)
    )
    data = _load_data(aggregate_dir)

    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    builders: Sequence[tuple[str, Callable[..., Any]]] = (
        (OUTPUT_STEMS[0], _fig_main_cm),
        (OUTPUT_STEMS[1], _fig_bootstrap),
        (OUTPUT_STEMS[2], _fig_duplicates),
        (OUTPUT_STEMS[3], _fig_day),
        (OUTPUT_STEMS[4], _fig_ladder),
        (OUTPUT_STEMS[5], _fig_seeds),
        (OUTPUT_STEMS[6], _fig_holdouts),
        (OUTPUT_STEMS[7], _fig_comparison),
        (OUTPUT_STEMS[8], _fig_phase2),
    )
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=output_dir.parent))
    try:
        files: list[str] = []
        with plt.rc_context({"pdf.fonttype": 42} if editorial else {}):
            for stem, builder in builders:
                figure = builder(plt, data, editorial=editorial)
                output_stem = EDITORIAL_STEMS[stem] if editorial else stem
                files.extend(_save(figure, temporary, output_stem, editorial=editorial))
                plt.close(figure)
        manifest = {
            "schema_version": 1,
            "campaign_id": summary.get("campaign_id"),
            "campaign_complete": True,
            "aggregate_dir": aggregate_location,
            "aggregate_inputs": aggregate_inputs,
            "outputs": {
                filename: {"sha256": _sha256(temporary / filename), "size_bytes": (temporary / filename).stat().st_size}
                for filename in files
            },
            "notes": "All geometry is rendered from the validated aggregate; no example-data mode exists.",
        }
        if editorial:
            manifest.update({"edition": "editorial", **references})
        manifest_name = "figure_manifest.json"
        (temporary / manifest_name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if editorial_destination and output_dir.is_dir():
            for filename in (*files, manifest_name):
                (temporary / filename).replace(output_dir / filename)
        else:
            temporary.replace(output_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    finally:
        if temporary.exists():
            temporary.rmdir()
    stems = EDITORIAL_STEMS.values() if editorial else OUTPUT_STEMS
    return {"output_dir": str(output_dir), "figures": list(stems), "manifest": manifest_name}


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = render(args.aggregate_dir, args.output_dir, editorial=args.editorial)
    except (CampaignAggregationError, OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
