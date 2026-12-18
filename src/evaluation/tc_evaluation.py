"""Shuffled, formula-grouped and element-set-grouped K-fold, then leave-one-family-out."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from src.core.spctc_config import HELD_OUT_FAMILIES, N_FOLDS, ModelConfig
from src.core.spctc_contracts import MaterialRecords, SpctcEvaluationReport
from src.modeling.tc_models import fit_predict

SCHEMES: dict[str, str] = {"shuffled": "Shuffled records", "material": "Grouped by formula",
                           "element_set": "Grouped by element set"}


def _rmse(errors: np.ndarray) -> float:
    """Root mean squared error in kelvin."""
    return round(float(np.sqrt(np.mean(errors ** 2))), 2)


def _splits(records: MaterialRecords, scheme: str):
    """Fold indices for one scheme."""
    if scheme == "shuffled":
        return KFold(N_FOLDS, shuffle=True, random_state=0).split(records.features)
    return GroupKFold(N_FOLDS).split(records.features, groups=records.groups[scheme])


def out_of_fold(records: MaterialRecords, scheme: str, settings: ModelConfig) -> np.ndarray:
    """Out-of-fold predictions for one scheme."""
    predicted = np.zeros(len(records.target))
    for train_idx, test_idx in _splits(records, scheme):
        train = (records.features.iloc[train_idx], records.target.iloc[train_idx])
        predicted[test_idx] = fit_predict(train, records.features.iloc[test_idx], settings)
    return predicted


def score_scheme(records: MaterialRecords, predicted: np.ndarray, scheme: str) -> dict:
    """RMSE, R², and RMSE on the records whose formula appears more than once."""
    errors = records.target.to_numpy() - predicted
    repeated = records.groups["material"].duplicated(keep=False).to_numpy()
    r2 = 1 - np.sum(errors ** 2) / np.sum((records.target - records.target.mean()) ** 2)
    return {"scheme": SCHEMES[scheme], "rmse_k": _rmse(errors), "r2": round(float(r2), 3),
            "rmse_repeated_formulas_k": _rmse(errors[repeated]), "rmse_single_formulas_k": _rmse(errors[~repeated])}


def hold_out_family(records: MaterialRecords, family: str, settings: ModelConfig) -> dict:
    """Train on every other family and predict this one, as if it had not been discovered."""
    is_family = (records.groups["family"] == family).to_numpy()
    train = (records.features[~is_family], records.target[~is_family])
    predicted = fit_predict(train, records.features[is_family], settings)
    actual = records.target[is_family].to_numpy()
    return {"family": family, "records": int(is_family.sum()), "mean_tc_k": round(float(actual.mean()), 1),
            "mean_predicted_k": round(float(predicted.mean()), 1), "rmse_k": _rmse(actual - predicted),
            "share_above_30k_pct": round(100 * float((actual > 30).mean()), 1),
            "share_predicted_above_30k_pct": round(100 * float((predicted > 30).mean()), 1)}


def build_spctc_evaluation_report(records: MaterialRecords, settings: ModelConfig) -> SpctcEvaluationReport:
    """Run the three K-fold schemes and the three family hold-outs."""
    predictions = {scheme: out_of_fold(records, scheme, settings) for scheme in SCHEMES}
    scheme_df = pd.DataFrame([score_scheme(records, predictions[s], s) for s in SCHEMES])
    family_df = pd.DataFrame([hold_out_family(records, f, settings) for f in HELD_OUT_FAMILIES])
    predictions_df = pd.DataFrame({"actual": records.target, "family": records.groups["family"], **predictions})
    return SpctcEvaluationReport(scheme_df=scheme_df, family_holdout_df=family_df, predictions_df=predictions_df)
