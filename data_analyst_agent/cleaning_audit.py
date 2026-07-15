"""Utilities for auditing row-level cleaning changes."""

from collections import Counter
from typing import Optional

import pandas as pd

ALTERATION_FLAG_COLUMN = "was_altered_or_dropped"


def _normalize_value(value) -> object:
    if pd.isna(value):
        return None
    return value


def _row_signature(row: pd.Series, columns: list[str]) -> tuple:
    return tuple(_normalize_value(row[col]) for col in columns)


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
            flags.append(True)
            continue

        cleaned_match = cleaned_by_key.loc[key]
        if isinstance(cleaned_match, pd.DataFrame):
            cleaned_row = cleaned_match.iloc[0]
        else:
            cleaned_row = cleaned_match

        flags.append(
            not _rows_equal_in_columns(raw_row, cleaned_row, compare_columns),
        )

    return flags


def _flags_with_multiset_matching(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    shared_columns: list[str],
) -> list[bool]:
    """Match unchanged rows by value; remaining rows are altered or dropped."""
    cleaned_signatures = Counter(
        _row_signature(row, shared_columns)
        for _, row in cleaned_df.iterrows()
    )
    flags: list[bool] = []

    for _, raw_row in raw_df.iterrows():
        signature = _row_signature(raw_row, shared_columns)
        if cleaned_signatures[signature] > 0:
            flags.append(False)
            cleaned_signatures[signature] -= 1
        else:
            flags.append(True)

    return flags


def build_cleaning_change_report(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    key_column: Optional[str] = None,
    flag_column: str = ALTERATION_FLAG_COLUMN,
) -> pd.DataFrame:
    """Add a boolean flag to the raw data indicating row-level cleaning changes.

    A row is marked ``True`` when it was dropped or when any value changed in
    columns that also exist in the cleaned output. Dropped columns alone do not
    mark a row as changed.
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
        flags = _flags_with_multiset_matching(raw_df, cleaned_df, shared_columns)

    report_df = raw_df.copy()
    report_df[flag_column] = flags
    return report_df
