from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

if __package__:
    from .cicids_cache import (
        CacheValidationError,
        load_cached_csvs,
        sha256_array,
    )
else:
    from cicids_cache import (
        CacheValidationError,
        load_cached_csvs,
        sha256_array,
    )

if __package__:
    from .cicids_csv import (
        CICIDSLoadConfig, DEFAULT_DATASET_ROOT, OFFICIAL_CSV_NAMES, list_cicids2017_csv_files, list_csv_files,
        read_cicids_csvs,
    )
else:
    from cicids_csv import (
        CICIDSLoadConfig, DEFAULT_DATASET_ROOT, OFFICIAL_CSV_NAMES, list_cicids2017_csv_files, list_csv_files,
        read_cicids_csvs,
    )


_OFFICIAL_CICIDS2017_DAY_ALIASES: dict[str, list[str]] = {}
for csv_name in OFFICIAL_CSV_NAMES:
    day = csv_name.partition("-")[0].lower()
    _OFFICIAL_CICIDS2017_DAY_ALIASES.setdefault(day, []).append(csv_name)


_SplitArrays = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[StandardScaler], List[str]]


def _select_csv_files(local_dir: Path, cfg: CICIDSLoadConfig) -> List[Path]:
    if cfg.allow_non_official_csvs:
        return list_csv_files(local_dir)
    return list_cicids2017_csv_files(local_dir)


def _resolve_official_csv_selectors(selectors: List[str], all_csvs: List[Path]) -> List[Path]:
    csv_map = {path.name.lower(): path for path in all_csvs}
    resolved: List[Path] = []
    seen: set[str] = set()

    for selector in selectors:
        key = selector.strip().lower()
        names = _OFFICIAL_CICIDS2017_DAY_ALIASES.get(key)
        if names is None:
            if key not in csv_map:
                raise ValueError(
                    "CSV selector must be an official day alias or exact official filename. "
                    f"Got '{selector}'. Aliases: {sorted(_OFFICIAL_CICIDS2017_DAY_ALIASES)}. "
                    f"Files: {[path.name for path in all_csvs]}"
                )
            names = (csv_map[key].name,)

        for name in names:
            name_key = name.lower()
            if name_key in seen:
                raise ValueError(f"CSV duplicado en la selección: '{name}'")
            resolved.append(csv_map[name_key])
            seen.add(name_key)

    return resolved


def _resolve_legacy_csv_patterns(patterns: List[str], all_csvs: List[Path]) -> List[Path]:
    matched: List[Path] = []
    for path in all_csvs:
        name = path.name.lower()
        if any(pattern.lower() in name for pattern in patterns):
            matched.append(path)
    return matched


def _load_and_process_csv_paths(
    csv_paths: List[Path],
    cfg: CICIDSLoadConfig,
    max_rows_per_csv: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], str | None]:
    """Carga una lista de CSVs, aplica preprocesado y devuelve X, y y features."""
    if not csv_paths:
        raise ValueError(
            "No se han proporcionado archivos CSV para cargar en CICIDS2017. "
            "Verifica la ruta del dataset o la selección de CSVs."
        )

    if max_rows_per_csv is not None and max_rows_per_csv <= 0:
        raise ValueError("max_rows_per_csv debe ser > 0.")

    if cfg.cache_policy not in ("off", "prefer", "require"):
        raise ValueError(
            "cache_policy must be 'off', 'prefer', or 'require'; "
            f"got '{cfg.cache_policy}'"
        )

    cache_incompatibilities = []
    if not cfg.use_canonical:
        cache_incompatibilities.append("use_canonical must be true")
    if not cfg.drop_identifier_cols:
        cache_incompatibilities.append("drop_identifier_cols must be true")
    if cfg.label_col.strip().lower() != "label":
        cache_incompatibilities.append("label_col must be 'Label'")
    if cfg.benign_value.strip().upper() != "BENIGN":
        cache_incompatibilities.append("benign_value must be 'BENIGN'")
    if cfg.allow_non_official_csvs:
        cache_incompatibilities.append("allow_non_official_csvs must be false")
    if cfg.cache_root is None:
        cache_incompatibilities.append("cache_root is required")

    if cfg.cache_policy != "off" and not cache_incompatibilities:
        assert cfg.cache_root is not None
        try:
            observations, labels, feature_names, manifest_hash = load_cached_csvs(
                dataset_root=cfg.local_dir,
                cache_root=cfg.cache_root,
                csv_paths=csv_paths,
                max_rows=cfg.max_rows if max_rows_per_csv is None else None,
                max_rows_per_csv=max_rows_per_csv,
                sample_frac=cfg.sample_frac,
                sample_seed=cfg.random_state,
            )
            return observations, labels, feature_names, manifest_hash
        except CacheValidationError:
            if cfg.cache_policy == "require":
                raise
            print("[CICIDS2017] Cache unavailable or invalid; using uncached CSV path")
    elif cfg.cache_policy == "require":
        raise CacheValidationError(
            "cache cannot satisfy this loader configuration: "
            + "; ".join(cache_incompatibilities)
        )

    return (*read_cicids_csvs(csv_paths, cfg, max_rows_per_csv), None)


def _resolve_exact_csv_names(csv_names: List[str], all_csvs: List[Path]) -> List[Path]:
    """Resuelve nombres exactos de CSV a rutas reales, preservando el orden de entrada."""
    csv_map = {path.name.lower(): path for path in all_csvs}
    resolved: List[Path] = []
    seen: set[str] = set()

    for csv_name in csv_names:
        key = csv_name.strip().lower()
        if key not in csv_map:
            raise ValueError(
                f"CSV '{csv_name}' no encontrado. Disponibles: {[path.name for path in all_csvs]}"
            )
        if key in seen:
            raise ValueError(f"CSV duplicado en la selección exacta: '{csv_name}'")
        resolved.append(csv_map[key])
        seen.add(key)

    return resolved


def load_cicids2017_binary(cfg: Optional[CICIDSLoadConfig] = None) -> _SplitArrays:
    """Load a stratified train/test split of CICIDS2017."""
    return _load_cicids2017_binary(cfg)[0]


def _load_cicids2017_binary(
    cfg: Optional[CICIDSLoadConfig],
) -> tuple[_SplitArrays, str | None]:
    """
    Carga CICIDS2017 desde directorio local y lo adapta al esquema canónico.

    Devuelve:
      X_train, y_train, X_test, y_test, scaler, feature_names

    - X: float32, shape (n_samples, NUM_OBSERVATION_FEATURES) cuando use_canonical=True
    - y: int64, 0=BENIGN, 1=ATTACK
    - scaler: StandardScaler ajustado en train (o None si no se escaló)
    - feature_names: lista de nombres (features canónicas + máscara de missingness)
    """
    cfg = cfg or CICIDSLoadConfig()

    local_dir = Path(cfg.local_dir)
    if not local_dir.exists():
        raise FileNotFoundError(
            f"Directorio de CICIDS2017 no encontrado: {local_dir}. "
            "Descarga el dataset y colócalo en datasets/CICIDS2017/."
        )

    csvs = _select_csv_files(local_dir, cfg)
    print(f"[CICIDS2017] Cargando {len(csvs)} archivos CSV desde {local_dir}")

    X_clean, y_clean, feature_names, manifest_hash = _load_and_process_csv_paths(csvs, cfg)

    # Split estratificado
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean,
        y_clean,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y_clean,
    )

    scaler: Optional[StandardScaler] = None
    if cfg.scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train).astype(np.float32)
        X_test = scaler.transform(X_test).astype(np.float32)

    return (X_train, y_train, X_test, y_test, scaler, feature_names), manifest_hash


def load_cicids2017_csv_split(
    train_csvs: List[str],
    test_csvs: List[str],
    cfg: Optional[CICIDSLoadConfig] = None,
) -> _SplitArrays:
    """Load train/test partitions selected by day aliases or official CSV names."""
    return _load_cicids2017_csv_split(train_csvs, test_csvs, cfg)[0]


def _load_cicids2017_csv_split(
    train_csvs: List[str],
    test_csvs: List[str],
    cfg: Optional[CICIDSLoadConfig],
) -> tuple[_SplitArrays, str | None]:
    """
    Carga CICIDS2017 separando por archivos CSV (train vs test).

    En lugar de hacer train_test_split aleatorio, usa CSVs específicos para
    cada split. Esto es más realista porque los CSVs representan distintos
    días/tipos de tráfico.

    Parameters
    ----------
    train_csvs : list of str
        Day aliases or exact official CSV names for training.
        Ejemplo: ["Monday", "Tuesday", "Wednesday"]
    test_csvs : list of str
        Day aliases or exact official CSV names for test.
        Ejemplo: ["Thursday", "Friday"]
    cfg : CICIDSLoadConfig, optional
        Configuración de carga (se ignoran test_size y random_state del split).

    Returns
    -------
    X_train, y_train, X_test, y_test, scaler, feature_names
    """
    cfg = cfg or CICIDSLoadConfig()
    local_dir = Path(cfg.local_dir)
    if not local_dir.exists():
        raise FileNotFoundError(
            f"Directorio de CICIDS2017 no encontrado: {local_dir}. "
            "Descarga el dataset y colócalo en datasets/CICIDS2017/."
        )

    all_csvs = _select_csv_files(local_dir, cfg)
    if cfg.allow_non_official_csvs:
        train_paths = _resolve_legacy_csv_patterns(train_csvs, all_csvs)
        test_paths = _resolve_legacy_csv_patterns(test_csvs, all_csvs)
    else:
        train_paths = _resolve_official_csv_selectors(train_csvs, all_csvs)
        test_paths = _resolve_official_csv_selectors(test_csvs, all_csvs)

    if not train_paths:
        raise ValueError(f"Ningun CSV coincide con train_csvs={train_csvs}. Disponibles: {[p.name for p in all_csvs]}")
    if not test_paths:
        raise ValueError(f"Ningun CSV coincide con test_csvs={test_csvs}. Disponibles: {[p.name for p in all_csvs]}")
    overlap = {path.name for path in train_paths} & {path.name for path in test_paths}
    if overlap:
        raise ValueError(f"Train y test no pueden compartir CSVs: {sorted(overlap)}")

    print(f"[CSV-split] Train CSVs ({len(train_paths)}): {[p.name for p in train_paths]}")
    print(f"[CSV-split] Test  CSVs ({len(test_paths)}): {[p.name for p in test_paths]}")
    X_train, y_train, feature_names, manifest_hash = _load_and_process_csv_paths(train_paths, cfg)
    X_test, y_test, _, test_hash = _load_and_process_csv_paths(test_paths, cfg)
    if manifest_hash != test_hash:
        raise CacheValidationError("Cache identity changed between train and test loading")

    scaler: Optional[StandardScaler] = None
    if cfg.scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train).astype(np.float32)
        X_test = scaler.transform(X_test).astype(np.float32)

    print(f"[CSV-split] Train: {X_train.shape} (benign={int((y_train==0).sum())}, attack={int((y_train==1).sum())})")
    print(f"[CSV-split] Test:  {X_test.shape} (benign={int((y_test==0).sum())}, attack={int((y_test==1).sum())})")

    return (X_train, y_train, X_test, y_test, scaler, feature_names), manifest_hash


def load_cicids2017_exact_csv_split(
    train_csv_names: List[str],
    test_csv_names: List[str],
    cfg: Optional[CICIDSLoadConfig] = None,
    max_rows_per_csv: Optional[int] = None,
) -> _SplitArrays:
    """Load train/test partitions selected by exact CSV names."""
    return _load_cicids2017_exact_csv_split(train_csv_names, test_csv_names, cfg, max_rows_per_csv)[0]


def _load_cicids2017_exact_csv_split(
    train_csv_names: List[str],
    test_csv_names: List[str],
    cfg: Optional[CICIDSLoadConfig],
    max_rows_per_csv: Optional[int] = None,
) -> tuple[_SplitArrays, str | None]:
    """
    Carga CICIDS2017 separando por nombres exactos de archivo CSV.

    A diferencia de ``load_cicids2017_csv_split()``, aquí los nombres deben
    corresponder exactamente a archivos reales del dataset. Este modo está
    pensado para validaciones leave-one-CSV-out.

    Parameters
    ----------
    train_csv_names : list of str
        Nombres exactos de los CSVs para entrenamiento.
    test_csv_names : list of str
        Nombres exactos de los CSVs para test.
    cfg : CICIDSLoadConfig, optional
        Configuración de carga y preprocesado.
    max_rows_per_csv : int or None
        Límite opcional de filas por CSV. Si se indica, se aplica de forma
        independiente a cada archivo para evitar sesgo por orden de lectura.
        No puede usarse a la vez que ``cfg.max_rows``; en ese caso se lanza
        ``ValueError`` para evitar ignorar límites de forma silenciosa.
    """
    cfg = cfg or CICIDSLoadConfig()
    local_dir = Path(cfg.local_dir)
    if not local_dir.exists():
        raise FileNotFoundError(
            f"Directorio de CICIDS2017 no encontrado: {local_dir}. "
            "Descarga el dataset y colócalo en datasets/CICIDS2017/."
        )

    all_csvs = _select_csv_files(local_dir, cfg)
    train_paths = _resolve_exact_csv_names(train_csv_names, all_csvs)
    test_paths = _resolve_exact_csv_names(test_csv_names, all_csvs)

    overlap = {path.name for path in train_paths} & {path.name for path in test_paths}
    if overlap:
        raise ValueError(f"Train y test no pueden compartir CSVs exactos: {sorted(overlap)}")

    if max_rows_per_csv is not None and cfg.max_rows is not None:
        raise ValueError(
            "max_rows_per_csv y cfg.max_rows no pueden usarse simultáneamente; "
            "elige solo uno de los dos límites."
        )

    effective_cfg = replace(cfg, max_rows=None) if max_rows_per_csv is not None else cfg

    print(f"[Exact-CSV-split] Train CSVs ({len(train_paths)}): {[p.name for p in train_paths]}")
    print(f"[Exact-CSV-split] Test  CSVs ({len(test_paths)}): {[p.name for p in test_paths]}")
    if max_rows_per_csv is not None:
        print(f"[Exact-CSV-split] Max rows per CSV: {max_rows_per_csv}")

    X_train, y_train, feature_names, manifest_hash = _load_and_process_csv_paths(
        train_paths,
        effective_cfg,
        max_rows_per_csv=max_rows_per_csv,
    )
    X_test, y_test, _, test_hash = _load_and_process_csv_paths(
        test_paths,
        effective_cfg,
        max_rows_per_csv=max_rows_per_csv,
    )
    if manifest_hash != test_hash:
        raise CacheValidationError("Cache identity changed between train and test loading")

    scaler: Optional[StandardScaler] = None
    if cfg.scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train).astype(np.float32)
        X_test = scaler.transform(X_test).astype(np.float32)

    print(
        f"[Exact-CSV-split] Train: {X_train.shape} "
        f"(benign={int((y_train==0).sum())}, attack={int((y_train==1).sum())})"
    )
    print(
        f"[Exact-CSV-split] Test:  {X_test.shape} "
        f"(benign={int((y_test==0).sum())}, attack={int((y_test==1).sum())})"
    )

    return (X_train, y_train, X_test, y_test, scaler, feature_names), manifest_hash


# ──────────────────────────────────────────────────────────────
# Unified split API
# ──────────────────────────────────────────────────────────────

DEFAULT_TRAIN_DAYS: List[str] = ["Monday", "Tuesday", "Wednesday"]
DEFAULT_TEST_DAYS: List[str] = ["Thursday", "Friday"]

# Preset defaults for max_rows when the user does not provide --max-rows
_PRESET_MAX_ROWS: Dict[str, Dict[str, Optional[int]]] = {
    "fast": {"random": 100_000, "day": 100_000},
    "full": {"random": None, "day": None},
}

# Versioned identifier for the train-only subsampling strategy used by
# ``train_max_rows`` (recorded in split metadata for auditability).
SUBSAMPLE_METHOD_STRATIFIED_NESTED_PREFIX = "stratified_nested_prefix_v1"


def _sha256_of_array(arr: np.ndarray) -> str:
    """
    SHA-256 content hash of an ndarray, prefixed with dtype and shape so that
    arrays with identical bytes but different layout do not collide.
    """
    return sha256_array(arr)


def _stratified_nested_prefix_indices(
    y_train: np.ndarray,
    n: int,
    split_seed: int,
) -> np.ndarray:
    """
    Deterministic, stratified, *nested* train subsample indices.

    Per-class seeded permutations are drawn in a fixed order (benign first,
    then attack) so the RNG stream consumed does not depend on ``n``: any two
    sizes share the same permutations, and prefixes nest (500k ⊂ 1M ⊂ full).
    Class allocation ``round(n * attack_ratio)`` is monotone in ``n``, so
    nesting holds as set inclusion. Returned indices are sorted ascending to
    preserve the original row order of the train partition.
    """
    n_total = int(len(y_train))
    if n <= 0 or n >= n_total:
        raise ValueError(
            f"train_max_rows must be in (0, n_train={n_total}); got {n}. "
            "Use train_max_rows=None for the full run."
        )

    benign_idx = np.flatnonzero(y_train == 0)
    attack_idx = np.flatnonzero(y_train == 1)

    attack_ratio = len(attack_idx) / n_total
    n_attack = int(round(n * attack_ratio))
    # Defensive clamp (unreachable with real CICIDS2017 proportions).
    n_attack = min(max(n_attack, n - len(benign_idx)), len(attack_idx), n)
    n_benign = n - n_attack

    rng = np.random.default_rng(split_seed)
    benign_perm = rng.permutation(benign_idx)
    attack_perm = rng.permutation(attack_idx)

    selected = np.concatenate([benign_perm[:n_benign], attack_perm[:n_attack]])
    return np.sort(selected)


def load_cicids2017_split(
    split_mode: str = "random",
    preset: str = "fast",
    seed: Optional[int] = None,
    max_rows: Optional[int] = None,
    train_max_rows: Optional[int] = None,
    train_days: Optional[List[str]] = None,
    test_days: Optional[List[str]] = None,
    scale: bool = True,
    use_canonical: bool = True,
    allow_non_official_csvs: bool = False,
    split_seed: Optional[int] = None,
    local_dir: Optional[Path] = None,
    cache_root: Optional[Path] = None,
    cache_policy: str = "off",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[StandardScaler], List[str], Dict[str, Any]]:
    """
    Unified CICIDS2017 loader with split-mode and preset support.

    Parameters
    ----------
    split_mode : ``"random"`` | ``"day"``
        ``"random"`` — stratified 80/20 train-test split (current default behaviour).
        ``"day"`` — group split by CSV / day.
    preset : ``"fast"`` | ``"full"``
        ``"fast"`` — lightweight defaults (capped rows) for quick iteration.
        ``"full"`` — load all available rows for the chosen split.
    seed : int or None
        Legacy alias for ``split_seed``. Cannot be combined with it.
    split_seed : int or None
        Seed used exclusively for the random partition and nested train subset.
        Defaults to 42 when neither seed argument is supplied.
    max_rows : int or None
        Explicit cap on rows loaded.  When *None*, the preset default is used.
    train_max_rows : int or None
        Benchmark mode: subsample only the *train* partition AFTER the split,
        using a deterministic stratified nested prefix (500k ⊂ 1M ⊂ full).
        The test partition stays byte-identical to the ``train_max_rows=None``
        run for the same seed/preset.  Requires the effective ``max_rows`` to
        be *None* (i.e. ``preset="full"`` without an explicit ``max_rows``),
        because a capped row load would change the test partition.
    train_days : list[str] or None
        Day patterns for training (only used when *split_mode="day"*).
        Defaults to ``["Monday", "Tuesday", "Wednesday"]``.
    test_days : list[str] or None
        Day patterns for testing (only used when *split_mode="day"*).
        Defaults to ``["Thursday", "Friday"]``.
    scale : bool
        Whether to fit a ``StandardScaler`` on the train split.
    use_canonical : bool
        Whether to map features to the canonical schema (76 + 76 mask = 152).
    allow_non_official_csvs : bool
        Opt-in legacy mode that loads/matches any ``*.csv`` in the dataset dir.
    local_dir : Path or None
        Configurable dataset root. Defaults to ``datasets/CICIDS2017``.
    cache_root : Path or None
        Configurable canonical unscaled cache root.
    cache_policy : ``"off"`` | ``"prefer"`` | ``"require"``
        Cache consumption policy. Invalid cache data is never consumed.

    Returns
    -------
    X_train, y_train, X_test, y_test, scaler, feature_names, metadata
        ``metadata`` is a plain dict with counts, rates, and split info that
        can be serialised straight to JSON.
    """
    if split_mode not in ("random", "day"):
        raise ValueError(f"split_mode must be 'random' or 'day', got '{split_mode}'")
    if preset not in ("fast", "full"):
        raise ValueError(f"preset must be 'fast' or 'full', got '{preset}'")
    if seed is not None and split_seed is not None:
        raise ValueError("seed and split_seed cannot be combined")

    resolved_split_seed = 42 if seed is None and split_seed is None else (
        seed if seed is not None else split_seed
    )
    assert resolved_split_seed is not None

    # Resolve effective max_rows
    effective_max_rows = max_rows if max_rows is not None else _PRESET_MAX_ROWS[preset][split_mode]

    if train_max_rows is not None and effective_max_rows is not None:
        raise ValueError(
            "train_max_rows requires the full dataset: use preset='full' (or "
            "max_rows=None); a capped max_rows would change the test partition."
        )

    cfg = CICIDSLoadConfig(
        local_dir=local_dir or DEFAULT_DATASET_ROOT,
        max_rows=effective_max_rows,
        use_canonical=use_canonical,
        # Unified loader hashes canonical arrays before any scaling, then fits
        # one scaler on the final selected train partition below.
        scale=False,
        random_state=resolved_split_seed,
        allow_non_official_csvs=allow_non_official_csvs,
        cache_root=cache_root,
        cache_policy=cache_policy,
    )

    if split_mode == "random":
        csv_files = [path.name for path in _select_csv_files(Path(cfg.local_dir), cfg)]
        split, manifest_hash = _load_cicids2017_binary(cfg)
        day_info: Dict[str, Any] = {"csv_files": csv_files}
    else:
        effective_train_days = train_days or DEFAULT_TRAIN_DAYS
        effective_test_days = test_days or DEFAULT_TEST_DAYS
        all_csvs = _select_csv_files(Path(cfg.local_dir), cfg)
        if cfg.allow_non_official_csvs:
            train_paths = _resolve_legacy_csv_patterns(effective_train_days, all_csvs)
            test_paths = _resolve_legacy_csv_patterns(effective_test_days, all_csvs)
        else:
            train_paths = _resolve_official_csv_selectors(effective_train_days, all_csvs)
            test_paths = _resolve_official_csv_selectors(effective_test_days, all_csvs)
        split, manifest_hash = _load_cicids2017_csv_split(
            train_csvs=effective_train_days,
            test_csvs=effective_test_days,
            cfg=cfg,
        )
        day_info = {
            "train_days": effective_train_days,
            "test_days": effective_test_days,
            "train_csv_files": [path.name for path in train_paths],
            "test_csv_files": [path.name for path in test_paths],
        }

    X_train, y_train, X_test, y_test, scaler, feature_names = split

    # Train-only subsample (benchmark mode): test partition untouched.
    n_train_full = int(len(y_train))
    subsample_method: Optional[str] = None
    if train_max_rows is not None:
        sel = _stratified_nested_prefix_indices(y_train, train_max_rows, resolved_split_seed)
        X_train = X_train[sel]
        y_train = y_train[sel]
        subsample_method = SUBSAMPLE_METHOD_STRATIFIED_NESTED_PREFIX

    raw_train_hash = _sha256_of_array(X_train)
    raw_test_hash = _sha256_of_array(X_test)
    train_label_hash = _sha256_of_array(y_train)
    test_label_hash = _sha256_of_array(y_test)

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train).astype(np.float32)
        X_test = scaler.transform(X_test).astype(np.float32)

    # Build metadata dict (JSON-safe)
    metadata: Dict[str, Any] = {
        "split_mode": split_mode,
        "preset": preset,
        "seed": resolved_split_seed,
        "split_seed": resolved_split_seed,
        "max_rows": effective_max_rows,
        "train_max_rows": train_max_rows,
        "n_train_full": n_train_full,
        "subsample_method": subsample_method,
        "scale": bool(scale),
        "array_hash_contract": (
            "canonical_unscaled_v1" if use_canonical else "unscaled_noncanonical_v1"
        ),
        "allow_non_official_csvs": bool(allow_non_official_csvs),
        "cache_policy": cache_policy,
        "cache_manifest_sha256": manifest_hash,
        "csv_selection_policy": "legacy_all_csvs" if allow_non_official_csvs else "official_cicids2017_8_csvs",
        "test_set_sha256": raw_test_hash,
        "y_test_sha256": test_label_hash,
        "train_set_sha256": raw_train_hash,
        "y_train_sha256": train_label_hash,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "train_benign": int((y_train == 0).sum()),
        "train_attack": int((y_train == 1).sum()),
        "test_benign": int((y_test == 0).sum()),
        "test_attack": int((y_test == 1).sum()),
        "train_benign_rate": float((y_train == 0).mean()),
        "train_attack_rate": float((y_train == 1).mean()),
        "test_benign_rate": float((y_test == 0).mean()),
        "test_attack_rate": float((y_test == 1).mean()),
        **day_info,
    }

    return X_train, y_train, X_test, y_test, scaler, feature_names, metadata


if __name__ == "__main__":
    # Smoke test rápido con datos locales
    cfg = CICIDSLoadConfig(max_rows=50_000, sample_frac=None)
    X_train, y_train, X_test, y_test, scaler, feats = load_cicids2017_binary(cfg)
    print(f"CICIDS2017: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"CICIDS2017: X_test ={X_test.shape}, y_test ={y_test.shape}")
    print(f"Features ({len(feats)}): {feats[:5]} ... {feats[-5:]}")
    benign_rate = (y_train == 0).mean()
    attack_rate = (y_train == 1).mean()
    print(f"Train benign rate: {benign_rate:.4f}, attack rate: {attack_rate:.4f}")
