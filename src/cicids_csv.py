"""CSV selection and unscaled feature preparation shared by training and cache builds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

if __package__:
    from .canonical_schema import (
        CICIDS2017_TO_CANON,
        map_to_canonical,
    )
else:
    from canonical_schema import (
        CICIDS2017_TO_CANON,
        map_to_canonical,
    )


DEFAULT_DATASET_ROOT = Path(__file__).resolve().parent.parent / "datasets" / "CICIDS2017"


# Preserve Git LFS file order for seed-based splits and manifest hashes.
OFFICIAL_CSV_NAMES: Tuple[str, ...] = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)
_OFFICIAL_CSV_NAMES_LOWER = {name.lower() for name in OFFICIAL_CSV_NAMES}
_OFFICIAL_CICIDS2017_CSV_ORDER = {name.lower(): idx for idx, name in enumerate(OFFICIAL_CSV_NAMES)}


@dataclass(frozen=True)
class CICIDSLoadConfig:
    """Settings for loading, preprocessing and selecting a CICIDS2017 split."""

    local_dir: Path = DEFAULT_DATASET_ROOT
    chunksize: int = 250_000
    max_rows: Optional[int] = None
    sample_frac: Optional[float] = None
    label_col: str = "Label"
    benign_value: str = "BENIGN"
    drop_identifier_cols: bool = True
    scale: bool = True
    use_canonical: bool = True
    test_size: float = 0.2
    random_state: int = 42
    allow_non_official_csvs: bool = False

    # "prefer" falls back to raw input if validation fails. "require" fails closed.
    cache_root: Optional[Path] = None
    cache_policy: str = "off"


def list_csv_files(root: Path) -> List[Path]:
    csvs = sorted(root.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"No se encontraron CSVs en: {root}. "
            "Comprueba que el directorio contiene archivos .csv de CICIDS2017."
        )
    return csvs


def list_cicids2017_csv_files(local_dir: Optional[Path] = None) -> List[Path]:
    """
    Lista únicamente los 8 CSVs oficiales de CICIDS2017 en orden determinista.

    Parameters
    ----------
    local_dir : Path or None
        Directorio que contiene los CSVs. Si es ``None``, usa
        ``datasets/CICIDS2017/`` relativo a la raíz del repo.
    """
    csvs = list_csv_files(local_dir or DEFAULT_DATASET_ROOT)

    official_csvs = [path for path in csvs if path.name.lower() in _OFFICIAL_CSV_NAMES_LOWER]
    if len(official_csvs) != len(OFFICIAL_CSV_NAMES):
        available_names = {path.name.lower() for path in csvs}
        missing = [name for name in OFFICIAL_CSV_NAMES if name.lower() not in available_names]
        raise FileNotFoundError(
            "No se encontraron los 8 CSVs oficiales de CICIDS2017. "
            f"Faltan: {missing}. Directorio: {local_dir or DEFAULT_DATASET_ROOT}"
        )

    return sorted(official_csvs, key=lambda path: _OFFICIAL_CICIDS2017_CSV_ORDER[path.name.lower()])


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _find_label_column(df: pd.DataFrame, preferred: str) -> str:
    cols = {c.lower(): c for c in df.columns}
    if preferred.lower() in cols:
        return cols[preferred.lower()]
    # fallback: cualquier columna que se llame "label" ignorando espacios
    for c in df.columns:
        if str(c).strip().lower() == "label":
            return c
    raise ValueError(f"No se encontró columna de etiqueta. Columnas disponibles: {list(df.columns)[:20]} ...")


def _drop_identifier_like_columns(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    # Mantén label; elimina columnas típicas que generan leakage o no son útiles como features.
    # Destination Port se elimina porque puede actuar como proxy de la etiqueta
    # (ciertos ataques usan puertos específicos, causando data leakage).
    drop_exact = {
        "Flow ID", "Timestamp",
        "Source IP", "Destination IP",
        "Src IP", "Dst IP",
        "Source Port", "Destination Port",
        "External IP",
    }
    out = df.copy()
    for c in list(out.columns):
        if c == label_col:
            continue
        c_norm = str(c).strip()
        if c_norm in drop_exact:
            out.drop(columns=[c], inplace=True)
            continue
        # Cualquier columna con "ip" (pero no puertos), o "flow id", o "timestamp"
        low = c_norm.lower()
        if (" ip" in low) or (low.endswith("ip")) or ("flow id" in low) or ("timestamp" in low):
            out.drop(columns=[c], inplace=True)
    return out


def _coerce_numeric_features(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c == label_col:
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _clean_rows(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    out = df.copy()
    # Impute before canonical mapping. The mask therefore records source-column
    # presence, including columns whose individual invalid values became zero.
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    feat_cols = [c for c in out.columns if c != label_col]
    out[feat_cols] = out[feat_cols].fillna(0)
    out.dropna(subset=[label_col], inplace=True)
    return out


def _load_all_csvs(csv_paths: List[Path], cfg: CICIDSLoadConfig) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    loaded = 0

    for p in csv_paths:
        for chunk in pd.read_csv(p, chunksize=cfg.chunksize, low_memory=True, encoding_errors="ignore"):
            chunk = _normalize_columns(chunk)

            if cfg.max_rows is not None:
                remaining = cfg.max_rows - loaded
                if remaining <= 0:
                    break
                if len(chunk) > remaining:
                    chunk = chunk.iloc[:remaining].copy()

            frames.append(chunk)
            loaded += len(chunk)

            if cfg.max_rows is not None and loaded >= cfg.max_rows:
                break

        if cfg.max_rows is not None and loaded >= cfg.max_rows:
            break

    df = pd.concat(frames, ignore_index=True)
    return df


def _load_csv_with_row_limit(path: Path, cfg: CICIDSLoadConfig, row_limit: Optional[int] = None) -> pd.DataFrame:
    """Carga un CSV individual con límite opcional de filas por archivo."""
    frames: List[pd.DataFrame] = []
    loaded = 0

    for chunk in pd.read_csv(path, chunksize=cfg.chunksize, low_memory=True, encoding_errors="ignore"):
        chunk = _normalize_columns(chunk)

        if row_limit is not None:
            remaining = row_limit - loaded
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk.iloc[:remaining].copy()

        frames.append(chunk)
        loaded += len(chunk)

        if row_limit is not None and loaded >= row_limit:
            break

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def prepare_cicids_features(
    df: pd.DataFrame,
    cfg: CICIDSLoadConfig,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Limpia CICIDS2017 y devuelve X, y y nombres de features."""
    label_col = _find_label_column(df, cfg.label_col)

    labels = df[label_col].astype(str).str.strip().str.upper()
    y = (labels != cfg.benign_value.upper()).astype(np.int64)

    Xdf = df.drop(columns=[label_col]).copy()

    if cfg.drop_identifier_cols:
        Xdf[label_col] = df[label_col]
        Xdf = _drop_identifier_like_columns(Xdf, label_col=label_col).drop(columns=[label_col])

    tmp = Xdf.copy()
    tmp[label_col] = y
    tmp = _coerce_numeric_features(tmp, label_col=label_col)
    tmp = _clean_rows(tmp, label_col=label_col)

    y_clean = tmp[label_col].to_numpy(dtype=np.int64)
    X_clean_df = tmp.drop(columns=[label_col])

    non_numeric = [c for c in X_clean_df.columns if not pd.api.types.is_numeric_dtype(X_clean_df[c])]
    if non_numeric:
        X_clean_df = X_clean_df.drop(columns=non_numeric)

    if cfg.sample_frac is not None:
        if not (0.0 < cfg.sample_frac <= 1.0):
            raise ValueError("sample_frac debe estar en (0, 1].")
        idx = np.random.default_rng(cfg.random_state).choice(
            len(X_clean_df),
            size=int(len(X_clean_df) * cfg.sample_frac),
            replace=False,
        )
        X_clean_df = X_clean_df.iloc[idx].reset_index(drop=True)
        y_clean = y_clean[idx]

    if cfg.use_canonical:
        result = map_to_canonical(X_clean_df, CICIDS2017_TO_CANON)
        X_clean = result.combined
        feature_names = result.feature_names
        print(
            f"[CICIDS2017] Canonical mapping: "
            f"{result.n_present}/{result.n_present + result.n_missing} features present"
        )
    else:
        feature_names = list(X_clean_df.columns)
        X_clean = X_clean_df.to_numpy(dtype=np.float32)

    return X_clean, y_clean, feature_names


def read_cicids_csvs(
    csv_paths: List[Path], cfg: CICIDSLoadConfig, max_rows_per_csv: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Read unscaled observations, labels and feature names in source order."""
    if max_rows_per_csv is None:
        df = _load_all_csvs(csv_paths, cfg)
    else:
        frames = [
            _load_csv_with_row_limit(path, cfg, row_limit=max_rows_per_csv)
            for path in csv_paths
        ]
        df = pd.concat(frames, ignore_index=True)

    return prepare_cicids_features(df, cfg)
