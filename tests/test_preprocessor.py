"""Tests for the shared preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_extractor import (
    BEHAVIORAL_PROFILE,
    CORE_FEATURE_COLUMNS,
    CORE_PROFILE,
    extract_feature_frame,
)
from src.preprocessor import (
    build_preprocessor,
    fit_preprocessor,
    preprocessor_feature_names,
)


def _core_train_frame() -> pd.DataFrame:
    return extract_feature_frame(
        [
            {"method": "GET", "url": "/tienda1/index.jsp"},
            {"method": "GET", "url": "/tienda1/index.jsp?x=1"},
            {"method": "POST", "url": "/tienda1/login"},
            {"method": "POST", "url": "/tienda1/login?y=2"},
        ]
    )


def test_build_preprocessor_rejects_unknown_profile() -> None:
    with pytest.raises(ValueError, match="Desteklenmeyen"):
        build_preprocessor("nope")


def test_core_preprocessor_output_shape_names_and_values() -> None:
    train = _core_train_frame()
    preprocessor = fit_preprocessor(train, CORE_PROFILE)
    names = preprocessor_feature_names(preprocessor)
    assert names == ["method_GET", "method_POST", *CORE_FEATURE_COLUMNS[1:]]
    transformed = preprocessor.transform(train)
    assert transformed.shape == (4, 2 + 14)
    assert isinstance(transformed, np.ndarray)
    assert not np.isnan(transformed).any()
    # Categorical one-hot: GET -> [1, 0], POST -> [0, 1].
    np.testing.assert_array_equal(transformed[:2, :2], [[1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_array_equal(transformed[2:, :2], [[0.0, 1.0], [0.0, 1.0]])
    # Numeric features are passed through unchanged (no scaling in production).
    np.testing.assert_allclose(transformed[:, 2:], train[list(CORE_FEATURE_COLUMNS[1:])].to_numpy())


def test_unseen_method_becomes_zero_one_hot_block() -> None:
    train = _core_train_frame()
    preprocessor = fit_preprocessor(train, CORE_PROFILE)
    unseen = extract_feature_frame([{"method": "DELETE", "url": "/tienda1/item/1"}])
    transformed = preprocessor.transform(unseen)
    assert transformed.shape[0] == 1
    np.testing.assert_array_equal(transformed[0, :2], [0.0, 0.0])
    assert not np.isnan(transformed).any()


def test_imputer_uses_training_median_for_missing_behavioral_values() -> None:
    train_requests = [
        {
            "method": "GET",
            "url": "/a",
            "status_code": 200,
            "request_rate": 10.0,
            "failed_request_ratio": 0.0,
        },
        {
            "method": "GET",
            "url": "/a?x=1",
            "status_code": 404,
            "request_rate": 30.0,
            "failed_request_ratio": 0.5,
        },
        {
            "method": "GET",
            "url": "/a?x=2",
            "status_code": 500,
            "request_rate": 20.0,
            "failed_request_ratio": 1.0,
        },
    ]
    train = extract_feature_frame(train_requests, profile=BEHAVIORAL_PROFILE)
    preprocessor = fit_preprocessor(train, BEHAVIORAL_PROFILE)
    names = preprocessor_feature_names(preprocessor)
    all_numeric = names[1:]  # train has only GET, so one categorical output column
    numeric_names = list(train.columns[1:])
    assert all_numeric == numeric_names

    # Missing values at inference must use medians fit on training only.
    inference = extract_feature_frame(
        [{"method": "GET", "url": "/a"}],
        profile=BEHAVIORAL_PROFILE,
    )
    transformed = preprocessor.transform(inference)
    assert not np.isnan(transformed).any()
    transformed_by_name = dict(zip(names, transformed[0], strict=True))
    assert transformed_by_name["status_code"] == 404.0
    assert transformed_by_name["request_rate"] == 20.0
    assert transformed_by_name["failed_request_ratio"] == 0.5

    # Fitting on an expanded sample changes medians; test data never affects fit.
    larger_train = extract_feature_frame(
        [
            *train_requests,
            {
                "method": "GET",
                "url": "/a?x=3",
                "status_code": 404,
                "request_rate": 30.0,
                "failed_request_ratio": 0.5,
            },
        ],
        profile=BEHAVIORAL_PROFILE,
    )
    preprocessor_larger = fit_preprocessor(larger_train, BEHAVIORAL_PROFILE)
    transformed_larger = preprocessor_larger.transform(inference)
    larger_dict = dict(
        zip(preprocessor_feature_names(preprocessor_larger), transformed_larger[0], strict=True)
    )
    assert larger_dict["request_rate"] == 25.0


def test_missing_behavioral_column_in_training_is_imputed_with_zero_fallback() -> None:
    # Only core columns present in a behavioral frame: SimpleImputer keep_empty_features.
    train = extract_feature_frame(
        [{"method": "GET", "url": "/a"}, {"method": "POST", "url": "/b"}],
        profile=BEHAVIORAL_PROFILE,
    )
    preprocessor = fit_preprocessor(train, BEHAVIORAL_PROFILE)
    transformed = preprocessor.transform(train)
    assert not np.isnan(transformed).any()


def test_scale_numeric_option_is_optional_and_standardizes() -> None:
    train = _core_train_frame()
    unscaled = fit_preprocessor(train, CORE_PROFILE)
    scaled = fit_preprocessor(train, CORE_PROFILE, scale_numeric=True)
    unscaled_values = unscaled.transform(train)[:, 2:]
    scaled_values = scaled.transform(train)[:, 2:]
    # Unscaled numeric columns keep raw values; scaled numeric columns are standardized.
    np.testing.assert_allclose(scaled_values.mean(axis=0), 0.0, atol=1e-9)
    assert not np.allclose(unscaled_values, scaled_values)
    assert preprocessor_feature_names(scaled) == preprocessor_feature_names(unscaled)


def test_fit_preprocessor_validates_input_type_and_columns() -> None:
    train = _core_train_frame()
    with pytest.raises(TypeError):
        fit_preprocessor(train.to_numpy(), CORE_PROFILE)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="eksik özellik sütunları"):
        fit_preprocessor(train.drop(columns=["url_length"]), CORE_PROFILE)
