"""Tests for M11 optimization helpers: thresholds, ablation and bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_extractor import (
    CORE_NUMERIC_FEATURES,
    CORE_V2_NUMERIC_FEATURES,
    EXTENDED_NUMERIC_FEATURES,
)
from src.m11_experiment import metrics_payload, profile_view
from src.m11_optimization import (
    ablation_feature_variants,
    build_pipeline_for_columns,
    calibrate_method_thresholds,
    compute_thresholded_metrics,
    effective_thresholds_for_methods,
    method_breakdown_with_thresholds,
    stratified_bootstrap_cis,
)
from src.train_model import compute_binary_metrics


def test_compute_thresholded_metrics_scalar_matches_train_model_parity() -> None:
    y = np.array([0, 0, 1, 1, 1, 0], dtype=np.int64)
    scores = np.array([0.1, 0.5, 0.4, 0.8, 0.7, 0.2], dtype=np.float64)
    reference = compute_binary_metrics(y, scores, 0.5)
    result = compute_thresholded_metrics(y, scores, 0.5)
    for key, value in reference.items():
        assert result[key] == value
    assert result["threshold_scheme"] == "global_single_threshold"


def test_compute_thresholded_metrics_per_record_uses_strict_rule() -> None:
    y = np.array([0, 0, 1, 1, 1, 0], dtype=np.int64)
    scores = np.array([0.1, 0.5, 0.4, 0.8, 0.7, 0.2], dtype=np.float64)
    thresholds = np.array([0.5, 0.5, 0.4, 0.8, 0.6, 0.2], dtype=np.float64)
    result = compute_thresholded_metrics(y, scores, thresholds)
    # Strict comparisons: 0.5 > 0.5 false, 0.4 > 0.4 false, 0.8 > 0.8 false, 0.2 > 0.2 false.
    assert result["tp"] == 1  # only score 0.7 > 0.6
    assert result["fp"] == 0
    assert result["tn"] == 3
    assert result["fn"] == 2
    assert result["threshold"] is None
    assert result["threshold_scheme"] == "per_method_effective_thresholds"
    assert result["effective_threshold_values"] == [0.2, 0.4, 0.5, 0.6, 0.8]


def test_compute_thresholded_metrics_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="thresholds"):
        compute_thresholded_metrics([0, 1], [0.1, 0.2], [0.5])
    with pytest.raises(ValueError, match="boş olamaz"):
        compute_thresholded_metrics([], [], 0.5)


def test_effective_thresholds_for_methods_is_case_insensitive_with_fallback() -> None:
    methods = ["get", "POST", "PUT", "PATCH"]
    thresholds = effective_thresholds_for_methods(methods, {"GET": 0.2, "post": 0.3}, 0.5)
    assert thresholds.tolist() == [0.2, 0.3, 0.5, 0.5]


def test_calibrate_method_thresholds_support_gating_and_fallback() -> None:
    # GET meets support, POST has too few anomalous records, PUT has no normal records.
    methods_normal = ["GET"] * 10 + ["POST"] * 10 + ["PUT"] * 0
    scores_normal = [0.1 + 0.01 * index for index in range(10)] + [
        0.2 + 0.01 * index for index in range(10)
    ]
    methods_anomalous = ["GET"] * 8 + ["POST"] * 2 + ["PUT"] * 4
    scores_anomalous = (
        [0.8 + 0.01 * index for index in range(8)]
        + [
            0.9,
            0.95,
        ]
        + [0.7, 0.75, 0.8, 0.85]
    )
    result = calibrate_method_thresholds(
        methods_normal,
        scores_normal,
        methods_anomalous,
        scores_anomalous,
        target_fpr=0.2,
        min_normal=5,
        min_anomalous=4,
    )
    assert set(result["method_thresholds"]) == {"GET"}
    assert result["method_details"]["GET"]["eligible"] is True
    assert result["method_details"]["POST"]["eligible"] is False
    assert result["method_details"]["POST"]["reason"] == "insufficient_support_fallback_global"
    assert result["method_details"]["POST"]["threshold"] == pytest.approx(
        result["global_calibration"]["threshold"]
    )
    assert "PUT" not in result["method_details"]
    assert result["fallback_methods"] == ["PUT", "unknown"]
    assert result["method_thresholds"]["GET"] > 0.0


def test_method_breakdown_with_thresholds_per_method_and_undefined_fpr() -> None:
    methods = ["GET", "GET", "POST", "POST", "PUT"]
    y = [0, 1, 0, 1, 1]
    scores = [0.4, 0.9, 0.4, 0.9, 0.9]
    thresholds = [0.5, 0.5, 0.3, 0.3, 0.5]
    rows = method_breakdown_with_thresholds(methods, y, scores, thresholds)
    by_method = {row["method"]: row for row in rows}
    assert by_method["GET"]["anomaly_recall"] == pytest.approx(1.0)
    assert by_method["GET"]["normal_fpr"] == pytest.approx(0.0)
    assert by_method["POST"]["normal_fpr"] == pytest.approx(1.0)
    assert by_method["POST"]["anomaly_recall"] == pytest.approx(1.0)
    assert by_method["PUT"]["normal_fpr"] is None
    assert by_method["PUT"]["fpr_defined"] is False
    assert by_method["PUT"]["anomaly_recall"] == pytest.approx(1.0)


def test_ablation_variants_are_ordered_and_unique() -> None:
    variants = ablation_feature_variants()
    ids = [variant["variant"] for variant in variants]
    assert len(ids) == len(set(ids))
    assert "core_v1_baseline" in ids
    assert "core_v2_exported" in ids
    assert "extended_exported" in ids
    by_id = {variant["variant"]: variant for variant in variants}
    assert by_id["core_v1_baseline"]["numeric_features"] == list(CORE_NUMERIC_FEATURES)
    assert by_id["core_v2_exported"]["numeric_features"] == list(CORE_V2_NUMERIC_FEATURES)
    assert by_id["extended_exported"]["numeric_features"] == list(EXTENDED_NUMERIC_FEATURES)
    for variant in variants:
        features = variant["numeric_features"]
        assert len(features) == len(set(features))
        assert "method" not in features
    assert (
        len(by_id["extended_minus_body_length"]["numeric_features"])
        == len(EXTENDED_NUMERIC_FEATURES) - 1
    )


def test_build_pipeline_for_columns_fits_requested_order() -> None:
    frame = pd.DataFrame(
        {
            "method": ["GET", "POST", "GET", "POST"] * 15,
            "url_length": np.linspace(10.0, 80.0, 60),
            "query_length": np.linspace(0.0, 30.0, 60),
        }
    )
    pipeline = build_pipeline_for_columns(
        ["url_length", "query_length"],
        n_estimators=5,
        max_samples=1.0,
        max_features=1.0,
        seed=7,
        n_jobs=1,
    )
    pipeline.fit(frame)
    output_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    assert output_names == ["method_GET", "method_POST", "url_length", "query_length"]
    scores = -pipeline.score_samples(frame.iloc[:3])
    assert scores.shape == (3,)
    assert np.isfinite(scores).all()


def test_profile_view_preserves_exported_column_order() -> None:
    columns = ("method", *EXTENDED_NUMERIC_FEATURES)
    extended = pd.DataFrame({column: [1.0] for column in columns})
    extended["method"] = ["GET"]
    core_v2 = profile_view(extended, "core-http-v2")
    assert list(core_v2.columns) == ["method", *CORE_V2_NUMERIC_FEATURES]
    with pytest.raises(ValueError, match="eksik sütunlar"):
        profile_view(extended.drop(columns=["url_length"]), "core-http-v1")


def test_metrics_payload_reports_global_and_effective_metrics() -> None:
    predictions = {
        "y": np.array([0, 0, 0, 1, 1], dtype=np.int64),
        "scores": np.array([0.2, 0.4, 0.7, 0.8, 0.9], dtype=np.float64),
        "thresholds": np.array([0.5, 0.5, 0.85, 0.85, 0.85], dtype=np.float64),
        "methods": np.array(["GET", "GET", "POST", "POST", "POST"]),
    }
    payload = metrics_payload(
        model_id="demo",
        model_label="Demo",
        profile="extended-http-v1",
        model_version="1.0-test",
        predictions=predictions,
        global_threshold=0.5,
        method_thresholds={"POST": 0.85},
        threshold_scheme="method_aware",
    )
    assert payload["global_metrics"]["fp"] == 1
    assert payload["global_metrics"]["tp"] == 2
    assert payload["effective_metrics"]["fp"] == 0
    assert payload["effective_metrics"]["tp"] == 1
    assert payload["effective_metrics"]["fn"] == 1
    assert payload["effective_metrics"]["threshold_scheme"] == "per_method_effective_thresholds"
    by_method = {row["method"]: row for row in payload["by_method_effective"]}
    assert by_method["POST"]["tp"] == 1
    assert by_method["POST"]["fp"] == 0
    assert by_method["POST"]["effective_threshold_values"] == [0.85]


def test_stratified_bootstrap_cis_is_deterministic_and_has_reference_differences() -> None:
    rng = np.random.default_rng(3)
    y = np.array([0] * 40 + [1] * 40, dtype=np.int64)
    baseline_scores = np.concatenate([rng.normal(0.2, 0.1, 40), rng.normal(0.6, 0.2, 40)])
    candidate_scores = np.concatenate([rng.normal(0.2, 0.1, 40), rng.normal(0.9, 0.2, 40)])
    model_predictions = {
        "baseline": (baseline_scores, 0.5),
        "candidate": (candidate_scores, np.full(len(y), 0.5)),
    }
    first = stratified_bootstrap_cis(
        y, model_predictions, n_iterations=60, seed=11, confidence=0.95, reference="baseline"
    )
    second = stratified_bootstrap_cis(
        y, model_predictions, n_iterations=60, seed=11, confidence=0.95, reference="baseline"
    )
    assert first == second
    assert set(first["models"]) == {"baseline", "candidate"}
    for model in ("baseline", "candidate"):
        for metric in ("precision", "recall", "f1_score", "fpr", "roc_auc", "pr_auc"):
            interval = first["models"][model][metric]
            assert interval["lower"] <= interval["point"] <= interval["upper"]
            assert 0.0 <= interval["lower"] <= 1.0
            assert 0.0 <= interval["upper"] <= 1.0
    difference = first["differences_vs_reference"]["candidate"]["f1_score"]
    assert difference["point"] > 0.0
    assert difference["lower"] <= difference["upper"]
    assert 0.0 <= difference["probability_greater_than_zero"] <= 1.0


def test_stratified_bootstrap_cis_rejects_invalid_inputs() -> None:
    y = np.array([0, 1, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="her iki sınıf"):
        stratified_bootstrap_cis([1, 1, 1], {"m": ([0.1, 0.2, 0.3], 0.5)}, n_iterations=5)
    with pytest.raises(ValueError, match="uyuşmuyor"):
        stratified_bootstrap_cis(y, {"m": ([0.1, 0.2], 0.5)}, n_iterations=5)
    with pytest.raises(ValueError, match="reference"):
        stratified_bootstrap_cis(y, {"m": ([0.1, 0.2, 0.3], 0.5)}, reference="missing")
