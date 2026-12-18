"""LightGBM regressor for the critical temperature and a mean-per-family baseline."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.core.spctc_config import ModelConfig


def build_regressor(settings: ModelConfig) -> lgb.LGBMRegressor:
    """Unfitted LightGBM regressor."""
    return lgb.LGBMRegressor(n_estimators=settings.n_estimators, learning_rate=settings.learning_rate,
                             num_leaves=settings.num_leaves, random_state=settings.random_state, verbose=-1, n_jobs=4)


def fit_predict(train: tuple[pd.DataFrame, pd.Series], test_features: pd.DataFrame, settings: ModelConfig) -> np.ndarray:
    """Fit on (features, target) and predict the test features."""
    model = build_regressor(settings)
    model.fit(*train)
    return model.predict(test_features)
