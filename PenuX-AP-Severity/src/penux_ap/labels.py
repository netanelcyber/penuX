"""Target column detection and label binarization."""
import logging
import warnings

import pandas as pd

from penux_ap.config import LIKELY_TARGET_COLUMNS

log = logging.getLogger(__name__)

_POSITIVE_LABELS = {"1", "yes", "true", "sap", "severe", "1.0"}
_NEGATIVE_LABELS = {"0", "no", "false", "non-sap", "non_sap", "nonsap", "non-severe", "non_severe", "0.0"}


def detect_target_column(df: pd.DataFrame) -> str:
    """Detect the most likely target column in a DataFrame."""
    cols = list(df.columns)
    for candidate in LIKELY_TARGET_COLUMNS:
        if candidate in cols:
            return candidate
    lower_map = {c.lower(): c for c in cols}
    for candidate in LIKELY_TARGET_COLUMNS:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    for candidate in LIKELY_TARGET_COLUMNS:
        for col in cols:
            if candidate in col.lower():
                return col
    raise ValueError(
        f"Cannot detect target column. Columns: {cols}. "
        "Use --target-column to specify."
    )


def binarize_target(series: pd.Series) -> pd.Series:
    """Convert common label formats to 0/1 integers.

    Handles: 0/1, yes/no, true/false, SAP/non-SAP, severe/non-severe.
    """
    unique = series.dropna().unique()
    n_unique = len(unique)

    if n_unique > 2:
        warnings.warn(
            f"Target has {n_unique} unique values: {unique[:10]}. "
            "Binarization may not be meaningful. Proceeding with numeric cast.",
            UserWarning,
            stacklevel=2,
        )

    # Already numeric 0/1
    if pd.api.types.is_numeric_dtype(series):
        vals = set(series.dropna().unique())
        if vals <= {0, 1, 0.0, 1.0}:
            return series.astype(float).astype("Int64")
        warnings.warn(f"Numeric target has values outside {{0,1}}: {vals}", UserWarning, stacklevel=2)
        return series

    str_series = series.astype(str).str.strip().str.lower()
    result = pd.Series(index=series.index, dtype="Int64")
    for idx, val in str_series.items():
        if val in _POSITIVE_LABELS:
            result[idx] = 1
        elif val in _NEGATIVE_LABELS:
            result[idx] = 0
        else:
            result[idx] = pd.NA
    n_na = result.isna().sum()
    if n_na > 0:
        log.warning("Binarization produced %d NA values from unrecognized labels.", n_na)
    return result


def normalize_sap_target(series: pd.Series, positive_value: int) -> pd.Series:
    """Map a documented binary source label to canonical SAP=1, non-SAP=0.

    The caller must supply the source's documented positive class; class
    frequency is not evidence of clinical meaning. Unknown nonmissing labels
    fail closed instead of being dropped silently. Missing outcomes stay NA.
    """
    if positive_value not in (0, 1):
        raise ValueError("Documented positive_value must be 0 or 1")
    raw = binarize_target(series)
    bad = series.notna() & (raw.isna() | ~raw.isin([0, 1]))
    if bad.any():
        raise ValueError("Unexpected nonbinary outcome labels; audit source first")
    raw = raw.astype("Int64")
    return raw if positive_value == 1 else 1 - raw


def validate_source_positive_value(data_path, target_column: str, positive_value: int) -> None:
    """Reject an incorrect mapping for the two registered public source files."""
    from pathlib import Path

    known = {
        "ap_lnn_sanitized.csv": "严重程度",
        "ap_multiml_sanitized.csv": "Diagnostic Result",
    }
    filename = Path(data_path).name
    if filename in known and (target_column != known[filename] or positive_value != 0):
        raise ValueError(
            f"{filename} requires target {known[filename]!r} and --positive-value 0; "
            "see data/public_sanitized/SOURCES.md and source publications."
        )


def describe_target(series: pd.Series) -> dict:
    """Return a summary of the target distribution."""
    counts = series.value_counts(dropna=False).to_dict()
    n_total = len(series)
    n_missing = int(series.isna().sum())
    return {
        "n_total": n_total,
        "n_missing": n_missing,
        "n_classes": int(series.nunique(dropna=True)),
        "value_counts": {str(k): int(v) for k, v in counts.items()},
        "positive_rate": float((series == 1).mean()) if pd.api.types.is_numeric_dtype(series) else None,
    }
