"""Read both tables of the archive, check they align, and derive formula, element set and family per record."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.core.spctc_config import EXPECTED_ROWS, FEATURES_FILE, FORMULAS_FILE, SOURCE_URL, TARGET
from src.core.spctc_contracts import MaterialRecords, SpctcDataError

NON_ELEMENT_COLUMNS: tuple[str, ...] = (TARGET, "material")


def ensure_archive(archive_path: Path) -> Path:
    """Download the UCI archive once if it is not on disk."""
    if archive_path.exists():
        return archive_path
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(SOURCE_URL, archive_path)
    return archive_path


def assign_family(elements: pd.DataFrame) -> pd.Series:
    """Cuprate (Cu and O), iron-based (Fe with As, Se, P or Te), MgB2-type (Mg and B), otherwise other."""
    has = elements.gt(0)
    cuprate = has["Cu"] & has["O"]
    iron = has["Fe"] & (has["As"] | has["Se"] | has["P"] | has["Te"]) & ~cuprate
    mgb2 = has["Mg"] & has["B"] & ~cuprate & ~iron
    family = pd.Series("other", index=elements.index)
    return family.mask(cuprate, "cuprate").mask(iron, "iron-based").mask(mgb2, "MgB2-type")


def element_sets(elements: pd.DataFrame) -> pd.Series:
    """Sorted list of elements present, e.g. 'Ba-Cu-O-Y', regardless of proportions."""
    present = elements.gt(0)
    return present.apply(lambda row: "-".join(sorted(elements.columns[row.to_numpy()])), axis=1)


def audit_records(features: pd.DataFrame, target: pd.Series, groups: pd.DataFrame) -> dict:
    """Repeated formulas, identical feature rows with different targets, and the spread within a formula."""
    repeated = groups["material"].duplicated(keep=False)
    spread = target.groupby(groups["material"]).agg(lambda s: s.max() - s.min())[groups["material"].value_counts() > 1]
    feature_dupes = features.duplicated(keep=False)
    return {"records": len(features), "unique_formulas": int(groups["material"].nunique()),
            "records_with_repeated_formula": int(repeated.sum()), "element_sets": int(groups["element_set"].nunique()),
            "records_sharing_identical_features": int(feature_dupes.sum()),
            "median_tc_spread_same_formula_k": round(float(spread.median()), 1),
            "share_repeated_formulas_spread_over_10k_pct": round(100 * float((spread > 10).mean()), 1)}


def load_material_records(archive_path: Path) -> MaterialRecords:
    """Load and align the 81 engineered features with the formula table."""
    with zipfile.ZipFile(ensure_archive(archive_path)) as archive:
        features = pd.read_csv(archive.open(FEATURES_FILE))
        formulas = pd.read_csv(archive.open(FORMULAS_FILE))
    if len(features) != EXPECTED_ROWS or not features[TARGET].equals(formulas[TARGET]):
        raise SpctcDataError("The two tables are not row-aligned")
    elements = formulas.drop(columns=list(NON_ELEMENT_COLUMNS))
    groups = pd.DataFrame({"material": formulas["material"], "element_set": element_sets(elements),
                           "family": assign_family(elements)})
    target = features.pop(TARGET)
    family_df = (pd.DataFrame({"family": groups["family"], "tc": target}).groupby("family")["tc"]
                 .agg(records="size", mean_tc="mean", median_tc="median", max_tc="max").round(1).reset_index())
    return MaterialRecords(features=features, target=target, groups=groups,
                           audit=audit_records(features, target, groups), family_df=family_df)
