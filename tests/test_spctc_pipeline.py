"""Unit tests for SPCTC: family rules, element sets, audit, fold grouping and the real archive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.spctc_config import ARCHIVE_NAME
from src.core.spctc_contracts import MaterialRecords
from src.evaluation.tc_evaluation import _splits
from src.ingestion.material_loader import assign_family, audit_records, element_sets, load_material_records

ARCHIVE = Path(__file__).resolve().parent.parent / "data" / "raw" / ARCHIVE_NAME
ELEMENTS = ["Cu", "O", "Fe", "As", "Se", "P", "Te", "Mg", "B", "Y", "Ba", "Nb"]


def _elements(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{e: row.get(e, 0.0) for e in ELEMENTS} for row in rows])


def test_family_rules() -> None:
    table = _elements([{"Y": 1, "Ba": 2, "Cu": 3, "O": 7}, {"Fe": 1, "Se": 1}, {"Mg": 1, "B": 2}, {"Nb": 3}])
    assert assign_family(table).tolist() == ["cuprate", "iron-based", "MgB2-type", "other"]


def test_element_set_ignores_proportions() -> None:
    table = _elements([{"Y": 1, "Ba": 2, "Cu": 3, "O": 7}, {"Y": 1, "Ba": 2, "Cu": 3, "O": 6.5}])
    sets = element_sets(table)
    assert sets.iloc[0] == sets.iloc[1] == "Ba-Cu-O-Y"


def test_audit_measures_spread_within_a_formula() -> None:
    features = pd.DataFrame({"a": [1.0, 1.0, 2.0]})
    groups = pd.DataFrame({"material": ["X", "X", "Y"], "element_set": ["s", "s", "t"]})
    audit = audit_records(features, pd.Series([10.0, 30.0, 5.0]), groups)
    assert audit["records_with_repeated_formula"] == 2 and audit["median_tc_spread_same_formula_k"] == 20.0


def test_grouped_folds_never_split_an_element_set() -> None:
    n = 50
    groups = pd.DataFrame({"material": [f"m{i}" for i in range(n)], "element_set": [f"s{i % 7}" for i in range(n)],
                           "family": "other"})
    records = MaterialRecords(features=pd.DataFrame({"a": np.arange(n)}), target=pd.Series(np.zeros(n)),
                              groups=groups, audit={}, family_df=pd.DataFrame())
    for train_idx, test_idx in _splits(records, "element_set"):
        assert not set(groups["element_set"].iloc[train_idx]) & set(groups["element_set"].iloc[test_idx])


@pytest.mark.skipif(not ARCHIVE.exists(), reason="archive not downloaded")
def test_real_archive_aligns() -> None:
    records = load_material_records(ARCHIVE)
    assert len(records.features) == 21263 and records.features.shape[1] == 81
    assert records.audit["unique_formulas"] == 15542
