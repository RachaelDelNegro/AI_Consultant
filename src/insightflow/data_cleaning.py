"""Deterministic, side-effect-free dataset cleaning."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .schema import SchemaMapping


@dataclass
class CleaningResult:
    data: pd.DataFrame
    column_mapping: dict[str, str]
    blank_rows_removed: int = 0
    numeric_coercion_failures: dict[str, int] = field(default_factory=dict)


def normalize_column_name(name: object) -> str:
    """Convert a source header into a stable snake_case identifier."""

    text = unicodedata.normalize("NFKD", str(name)).strip()
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", text).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "unnamed_column"


def normalize_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Normalize headers and reject ambiguous normalization collisions."""

    mapping = {str(column): normalize_column_name(column) for column in frame.columns}
    normalized = list(mapping.values())
    duplicates = sorted({name for name in normalized if normalized.count(name) > 1})
    if duplicates:
        raise ValueError(
            "Column-name normalization produced duplicates: " + ", ".join(duplicates)
        )
    result = frame.copy()
    result.columns = normalized
    return result, mapping


def is_numeric_like(series: pd.Series, threshold: float = 0.95) -> bool:
    """Return whether a column is numeric or overwhelmingly parses as numeric."""

    if pd.api.types.is_numeric_dtype(series):
        return True
    trimmed = series.astype("string").str.strip().replace("", pd.NA).dropna()
    if trimmed.empty:
        return False
    parsed_rate = pd.to_numeric(trimmed, errors="coerce").notna().mean()
    return bool(parsed_rate >= threshold)


def _trim_text(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip().replace("", pd.NA)
    # Object + np.nan is the most broadly supported input for sklearn imputers.
    return cleaned.astype(object).where(cleaned.notna(), np.nan)


def clean_dataset(
    frame: pd.DataFrame,
    schema: SchemaMapping,
    *,
    columns_already_normalized: bool = False,
    require_target: bool = True,
) -> CleaningResult:
    """Clean a mapped dataset while preserving its reporting identifier."""

    if columns_already_normalized:
        cleaned = frame.copy()
        mapping = {str(column): str(column) for column in frame.columns}
    else:
        cleaned, mapping = normalize_columns(frame)

    text_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in text_columns:
        cleaned[column] = _trim_text(cleaned[column])

    before = len(cleaned)
    cleaned = cleaned.dropna(how="all").reset_index(drop=True)
    blank_rows_removed = before - len(cleaned)

    required = list(schema.features) + list(schema.protected_attributes)
    if schema.id_column:
        required.append(schema.id_column)
    if require_target:
        required.append(schema.target)
    missing = sorted(set(required) - set(cleaned.columns))
    if missing:
        raise ValueError(f"Dataset is missing mapped columns: {', '.join(missing)}")

    coercion_failures: dict[str, int] = {}
    for column in schema.numeric_features:
        if column not in cleaned:
            continue
        original_non_null = cleaned[column].notna()
        converted = pd.to_numeric(cleaned[column], errors="coerce")
        failures = int((original_non_null & converted.isna()).sum())
        if failures:
            coercion_failures[column] = failures
        cleaned[column] = converted

    for column in schema.categorical_features:
        if column in cleaned:
            cleaned[column] = _trim_text(cleaned[column])

    # IDs are preserved as source values and never converted into model features.
    if schema.id_column and schema.id_column in cleaned and cleaned[schema.id_column].dtype == object:
        cleaned[schema.id_column] = _trim_text(cleaned[schema.id_column])

    return CleaningResult(
        data=cleaned,
        column_mapping=mapping,
        blank_rows_removed=blank_rows_removed,
        numeric_coercion_failures=coercion_failures,
    )
