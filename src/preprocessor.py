"""Shared preprocessing pipeline for training and inference.

Categorical HTTP methods are one-hot encoded with ``handle_unknown="ignore"``
(so unseen methods such as ``PUT`` become an all-zero one-hot block instead of
raising at inference time). Numeric features are imputed with the training
median; the imputer is necessary for optional behavioral fields missing in
single-request inference.

Numeric scaling is intentionally disabled for the production pipelines:
Isolation Forest splits on raw feature thresholds and is invariant to strictly
monotone per-feature transformations such as ``StandardScaler`` (verified
empirically by the scaling check in ``src.train_model``). The
``scale_numeric=True`` option exists only for that verification experiment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_extractor import (
    CORE_PROFILE,
    feature_columns_for_profile,
    numeric_features_for_profile,
    validate_profile,
)

__all__ = [
    "CATEGORICAL_FEATURES",
    "build_preprocessor",
    "fit_preprocessor",
    "preprocessor_feature_names",
]

CATEGORICAL_FEATURES: tuple[str, ...] = ("method",)


def build_preprocessor(
    profile: str = CORE_PROFILE,
    *,
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Build an unfitted preprocessing :class:`ColumnTransformer` for ``profile``."""
    validate_profile(profile)
    numeric_features = list(numeric_features_for_profile(profile))
    categorical_features = list(CATEGORICAL_FEATURES)

    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
                categorical_features,
            ),
            ("num", Pipeline(steps=numeric_steps), numeric_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_preprocessor(
    X_train: pd.DataFrame,
    profile: str = CORE_PROFILE,
    *,
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Fit and return a preprocessing transformer on training features only."""
    validate_profile(profile)
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train bir pandas.DataFrame olmalıdır.")
    expected = list(feature_columns_for_profile(profile))
    missing = [column for column in expected if column not in X_train.columns]
    if missing:
        raise ValueError("Ön işleme girdisinde eksik özellik sütunları var: " + ", ".join(missing))
    preprocessor = build_preprocessor(profile, scale_numeric=scale_numeric)
    preprocessor.fit(X_train.loc[:, expected])
    return preprocessor


def preprocessor_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return the output feature names after a fitted preprocessor."""
    return [str(name) for name in preprocessor.get_feature_names_out()]
