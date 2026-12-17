"""Очищення даних, групові зведення, обчислення NumPy та кореляція Пірсона."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from labs.lab05.parsing import RAW_COLUMNS

REJECTED_COLUMNS = [*RAW_COLUMNS, "reason"]
GROUP_SUMMARY_COLUMNS = [
    "group",
    "rows",
    "known_y",
    "missing_y",
    "mean_y",
    "median_y",
    "above_count",
]
VALID_GROUPS = frozenset({"group-1", "group-2", "group-3", "group-4"})
ALLOWED_MISSING_Y = frozenset({"", "—"})
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class AnalysisError(ValueError):
    """Базова помилка етапу очищення або обчислень."""


class EmptyCleanDataError(AnalysisError):
    """Після очищення не залишилося жодного придатного рядка."""


class CalculationError(AnalysisError):
    """Отримано NaN або нескінченність у фінальних числових обчисленнях."""


@dataclass(frozen=True)
class AnalysisResult:
    """Повний набір результатів аналізу для запису у файли."""

    clean_df: pd.DataFrame
    rejected_df: pd.DataFrame
    group_summary_df: pd.DataFrame
    summary: dict[str, Any]


def _normalize_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if pd.isna(value):
        return ""
    return str(value).strip()


def _is_valid_date(date_text: str) -> bool:
    if not DATE_PATTERN.fullmatch(date_text):
        return False
    try:
        date.fromisoformat(date_text)
    except ValueError:
        return False
    return True


def _parse_non_negative_number(text: str) -> float | None:
    if not text:
        return None
    normalized = text.replace(",", ".")
    numeric = pd.to_numeric(normalized, errors="coerce")
    if pd.isna(numeric):
        return None
    value = float(numeric)
    if not math.isfinite(value) or value < 0:
        return None
    return value


def clean_records(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Застосовує правила очищення розділу 3.3 та рахує показники якості."""
    working_df = raw_df.reindex(columns=RAW_COLUMNS).copy()
    valid_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []

    for row in working_df.to_dict(orient="records"):
        record_id = _normalize_text(row["record_id"])
        observed_at = _normalize_text(row["observed_at"])
        group = _normalize_text(row["group"])
        raw_x = _normalize_text(row["x"])
        raw_y = _normalize_text(row["y"])

        reason: str | None = None
        parsed_x: float | None = None
        parsed_y: float = math.nan

        if not record_id:
            reason = "missing_record_id"
        elif not _is_valid_date(observed_at):
            reason = "invalid_observed_at"
        elif group not in VALID_GROUPS:
            reason = "invalid_group"
        else:
            parsed_x = _parse_non_negative_number(raw_x)
            if parsed_x is None:
                reason = "invalid_x"
            elif raw_y in ALLOWED_MISSING_Y:
                parsed_y = math.nan
            else:
                maybe_y = _parse_non_negative_number(raw_y)
                if maybe_y is None:
                    reason = "invalid_y"
                else:
                    parsed_y = maybe_y

        if reason is not None:
            rejected_rows.append({**row, "reason": reason})
            continue

        valid_rows.append(
            {
                "source_file": row["source_file"],
                "card_index": int(row["card_index"]),
                "record_id": record_id,
                "observed_at": observed_at,
                "group": group,
                "x": parsed_x,
                "y": parsed_y,
            }
        )

    rejected_df = pd.DataFrame(rejected_rows, columns=REJECTED_COLUMNS)
    valid_df = pd.DataFrame(valid_rows, columns=RAW_COLUMNS)

    if valid_df.empty:
        clean_df = pd.DataFrame(columns=RAW_COLUMNS)
        duplicate_count = 0
    else:
        clean_df = valid_df.drop_duplicates(subset=["record_id"], keep="first").copy()
        duplicate_count = len(valid_df) - len(clean_df)
        clean_df["observed_at"] = pd.to_datetime(
            clean_df["observed_at"], format="%Y-%m-%d"
        )
        clean_df["x"] = clean_df["x"].astype(float)
        clean_df["y"] = clean_df["y"].astype(float)

    raw_count = len(working_df)
    rejected_count = len(rejected_df)
    clean_count = len(clean_df)
    missing_y_count = int(clean_df["y"].isna().sum()) if clean_count else 0

    if raw_count != rejected_count + duplicate_count + clean_count:
        raise CalculationError(
            "Порушено контрольну рівність: "
            "raw_count != rejected_count + duplicate_count + clean_count."
        )

    quality = {
        "raw_count": raw_count,
        "rejected_count": rejected_count,
        "duplicate_count": duplicate_count,
        "clean_count": clean_count,
        "missing_y_count": missing_y_count,
    }
    return clean_df, rejected_df, quality


def build_group_summary(clean_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Будує зведення по групах, відсортоване за group за зростанням."""
    if clean_df.empty:
        return pd.DataFrame(columns=GROUP_SUMMARY_COLUMNS)

    summary_df = (
        clean_df.groupby("group", sort=True)
        .agg(
            rows=("y", "size"),
            known_y=("y", "count"),
            mean_y=("y", "mean"),
            median_y=("y", "median"),
            above_count=("y", lambda col: int((col.dropna() >= threshold).sum())),
        )
        .reset_index()
    )
    summary_df["missing_y"] = summary_df["rows"] - summary_df["known_y"]
    return summary_df[GROUP_SUMMARY_COLUMNS]


def compute_numpy_summary(clean_df: pd.DataFrame) -> dict[str, float | None]:
    """Обчислює загальні середнє та стандартне відхилення (ddof=0) для відомих y."""
    known_y = clean_df["y"].dropna().to_numpy(dtype=float)
    if known_y.size == 0:
        return {"mean_y": None, "std_y": None}

    if not np.all(np.isfinite(known_y)):
        raise CalculationError("Масив відомих y містить нескінченні значення.")

    mean_y = float(np.mean(known_y))
    std_y = float(np.std(known_y, ddof=0))
    if not (math.isfinite(mean_y) and math.isfinite(std_y)):
        raise CalculationError("Середнє або стандартне відхилення є NaN/Inf.")

    return {"mean_y": mean_y, "std_y": std_y}


def compute_correlation(df: pd.DataFrame) -> dict[str, Any]:
    """Обчислює коефіцієнт кореляції Пірсона на повних парах (x, y)."""
    mask = df["x"].notna() & df["y"].notna()
    x_vals = df.loc[mask, "x"].to_numpy(dtype=float)
    y_vals = df.loc[mask, "y"].to_numpy(dtype=float)
    pairs = int(x_vals.size)

    if pairs < 3:
        return {"pairs": pairs, "r": None, "status": "insufficient_data"}

    if np.all(x_vals == x_vals[0]) or np.all(y_vals == y_vals[0]):
        return {"pairs": pairs, "r": None, "status": "constant_input"}

    result = pearsonr(x_vals, y_vals)
    r_value = float(result.statistic)
    if not math.isfinite(r_value):
        raise CalculationError("Коефіцієнт кореляції Пірсона є NaN/Inf.")

    return {"pairs": pairs, "r": r_value, "status": "ok"}


def analyze_dataset(
    raw_df: pd.DataFrame,
    *,
    variant: int,
    threshold: float,
) -> AnalysisResult:
    """Виконує повний аналіз первинної таблиці та формує вихідні структури."""
    clean_df, rejected_df, quality = clean_records(raw_df)
    if clean_df.empty:
        raise EmptyCleanDataError(
            "Після очищення не залишилося жодного придатного рядка."
        )

    group_summary_df = build_group_summary(clean_df, threshold=threshold)
    numpy_summary = compute_numpy_summary(clean_df)

    by_group = {
        group_name: compute_correlation(clean_df[clean_df["group"] == group_name])
        for group_name in sorted(clean_df["group"].unique())
    }
    correlation = {
        "overall": compute_correlation(clean_df),
        "by_group": by_group,
    }

    summary = {
        "variant": int(variant),
        "threshold": threshold,
        "quality": quality,
        "numpy_summary": numpy_summary,
        "correlation": correlation,
    }
    return AnalysisResult(
        clean_df=clean_df,
        rejected_df=rejected_df,
        group_summary_df=group_summary_df,
        summary=summary,
    )