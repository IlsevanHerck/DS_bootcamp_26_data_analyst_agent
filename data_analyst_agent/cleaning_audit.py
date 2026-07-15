"""Utilities for auditing row-level cleaning changes."""

from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd

ALTERATION_FLAG_COLUMN = "was_altered"


def _normalize_value(value) -> object:
    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.normalize().date().isoformat()

    if isinstance(value, (datetime, date)):
        if isinstance(value, datetime):
            return value.date().isoformat()
        return value.isoformat()

    if isinstance(value, str):
        stripped = value.strip()
        try:
            parsed = pd.to_datetime(stripped, errors="raise")
            if isinstance(parsed, pd.Timestamp):
                return parsed.normalize().date().isoformat()
        except (ValueError, TypeError):
            pass
        return stripped

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    return value


def _find_row_key_column(df: pd.DataFrame) -> Optional[str]:
    """Return the first column whose values uniquely identify rows."""
    for column in df.columns:
        if df[column].is_unique:
            return column
    return None


def _rows_equal_in_columns(
    left: pd.Series,
    right: pd.Series,
    columns: list[str],
) -> bool:
    for column in columns:
        left_value = _normalize_value(left[column])
        right_value = _normalize_value(right[column])
        if left_value != right_value:
            return False
    return True


def _has_altered_datapoint(
    raw_row: pd.Series,
    cleaned_row: pd.Series,
    columns: list[str],
) -> bool:
    return not _rows_equal_in_columns(raw_row, cleaned_row, columns)


def _flags_with_row_key(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    shared_columns: list[str],
    key_column: str,
) -> list[bool]:
    compare_columns = [column for column in shared_columns if column != key_column]
    cleaned_by_key = cleaned_df.set_index(key_column, drop=False)
    flags: list[bool] = []

    for _, raw_row in raw_df.iterrows():
        key = raw_row[key_column]
        if key not in cleaned_by_key.index:
            flags.append(False)
            continue

        cleaned_match = cleaned_by_key.loc[key]
        if isinstance(cleaned_match, pd.DataFrame):
            cleaned_row = cleaned_match.iloc[0]
        else:
            cleaned_row = cleaned_match

        flags.append(
            _has_altered_datapoint(raw_row, cleaned_row, compare_columns),
        )

    return flags


def _flags_with_row_matching(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    shared_columns: list[str],
) -> list[bool]:
    """Match rows without a unique key by exact then best partial match."""
    cleaned_rows = [row for _, row in cleaned_df.iterrows()]
    used = [False] * len(cleaned_rows)
    flags: list[bool] = []

    for _, raw_row in raw_df.iterrows():
        exact_idx = None
        for index, cleaned_row in enumerate(cleaned_rows):
            if used[index]:
                continue
            if _rows_equal_in_columns(raw_row, cleaned_row, shared_columns):
                exact_idx = index
                break

        if exact_idx is not None:
            flags.append(False)
            used[exact_idx] = True
            continue

        best_idx = None
        best_equal_count = -1
        for index, cleaned_row in enumerate(cleaned_rows):
            if used[index]:
                continue
            equal_count = sum(
                _normalize_value(raw_row[column])
                == _normalize_value(cleaned_row[column])
                for column in shared_columns
            )
            if equal_count > best_equal_count:
                best_equal_count = equal_count
                best_idx = index

        if best_idx is None or best_equal_count == 0:
            flags.append(False)
            continue

        cleaned_row = cleaned_rows[best_idx]
        diff_count = sum(
            _normalize_value(raw_row[column])
            != _normalize_value(cleaned_row[column])
            for column in shared_columns
        )
        is_same_row = best_equal_count + diff_count == len(shared_columns)

        if is_same_row and diff_count > 0:
            flags.append(True)
            used[best_idx] = True
        else:
            flags.append(False)

    return flags


def build_cleaning_change_report(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    key_column: Optional[str] = None,
    flag_column: str = ALTERATION_FLAG_COLUMN,
) -> pd.DataFrame:
    """Add a boolean flag to the raw data indicating altered data points.

    A row is marked ``True`` only when at least one shared-column value was
    changed during cleaning. Dropped rows, dropped duplicate rows, and rows
    where only full columns were removed from the dataset are marked ``False``.
    """
    shared_columns = [
        column for column in raw_df.columns if column in cleaned_df.columns
    ]
    if not shared_columns:
        raise ValueError(
            "No shared columns between raw and cleaned data to compare.",
        )

    resolved_key = key_column
    if resolved_key is None:
        resolved_key = _find_row_key_column(raw_df)

    if resolved_key is not None and resolved_key in cleaned_df.columns:
        flags = _flags_with_row_key(
            raw_df,
            cleaned_df,
            shared_columns,
            resolved_key,
        )
    else:
        flags = _flags_with_row_matching(raw_df, cleaned_df, shared_columns)

    report_df = raw_df.copy()
    report_df[flag_column] = flags
    return report_df
