"""Contracts and exceptions for SPCTC."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class SpctcDataError(ValueError):
    """Raised when the archive is missing or its two tables do not align."""


@dataclass(frozen=True)
class MaterialRecords:
    """Engineered features, target, formula, element set and family of every record, with the audit."""

    features: pd.DataFrame
    target: pd.Series
    groups: pd.DataFrame
    audit: dict
    family_df: pd.DataFrame


@dataclass(frozen=True)
class SpctcEvaluationReport:
    """Scores per validation scheme, leave-one-family-out results and out-of-fold predictions."""

    scheme_df: pd.DataFrame
    family_holdout_df: pd.DataFrame
    predictions_df: pd.DataFrame
