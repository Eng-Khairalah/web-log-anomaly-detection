"""Computation engine for the M11 optimization experiment.

The module contains deterministic building blocks used by
``scripts/m11_optimization_experiment.py``: validation-only grid search,
feature ablation, method-aware threshold selection, artifact persistence and
inference parity checks. It never touches the official test partitions.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.feature_extractor import (
    extract_feature_frame,
    feature_columns_for_profile,
    feature_schema_version_for_profile,
    numeric_features_for_profile,
)
from src.m11_optimization import (
    ABLATION_REFERENCE_PARAMS,
    ABLATION_VARIANTS,
    build_pipeline_for_columns,
    build_profile_pipeline,
    calibrate_method_thresholds,
    compute_thresholded_metrics,
    effective_thresholds_for_methods,
    method_breakdown_with_thresholds,
)
from src.predictor import CoreHttpV2Predictor, ExtendedHttpPredictor
from src.preprocessor import preprocessor_feature_names
from src.train_model import (
    ARTIFACT_VERSION,
    SCORE_DEFINITION,
    _atomic_write_json,
    _save_model_artifact,
    calibrate_threshold,
    compute_anomaly_scores,
    compute_binary_metrics,
)

__all__ = [
    "CANDIDATE_ARTIFACT_FILENAMES",
    "CANDIDATE_METADATA_FILENAMES",
    "CANDIDATE_MODEL_VERSIONS",
    "GRID",
    "SEED",
    "TARGET_FPR",
    "artifact_predictions",
    "metrics_payload",
    "pipeline_predictions",
    "predictor_parity_check",
    "profile_view",
    "run_feature_ablation",
    "run_grid_search",
    "save_candidate_artifact",
    "threshold_scheme_analysis",
]

GRID: dict[str, list[Any]] = {
    "n_estimators": [100, 200, 300],
    "max_samples": [0.33, 0.5, 0.75, 1.0],
    "max_features": [0.2, 0.3, 0.4, 0.5],
}
TARGET_FPR = 0.05
SEED = 42
CANDIDATE_MODEL_VERSIONS: dict[str, str] = {
    CoreHttpV2Predictor.EXPECTED_PROFILE: CoreHttpV2Predictor.DEFAULT_MODEL_VERSION,
    ExtendedHttpPredictor.EXPECTED_PROFILE: ExtendedHttpPredictor.DEFAULT_MODEL_VERSION,
}
CANDIDATE_ARTIFACT_FILENAMES: dict[str, str] = {
    CoreHttpV2Predictor.EXPECTED_PROFILE: CoreHttpV2Predictor.ARTIFACT_FILENAME,
    ExtendedHttpPredictor.EXPECTED_PROFILE: ExtendedHttpPredictor.ARTIFACT_FILENAME,
}
CANDIDATE_METADATA_FILENAMES: dict[str, str] = {
    CoreHttpV2Predictor.EXPECTED_PROFILE: CoreHttpV2Predictor.METADATA_FILENAME,
    ExtendedHttpPredictor.EXPECTED_PROFILE: ExtendedHttpPredictor.METADATA_FILENAME,
}


def profile_view(extended_frame: pd.DataFrame, profile: str) -> pd.DataFrame:
    """Return the ordered feature columns of ``profile`` from an extended frame."""
    columns = list(feature_columns_for_profile(profile))
    missing = [column for column in columns if column not in extended_frame.columns]
    if missing:
        raise ValueError(f"Genişletilmiş çerçevede eksik sütunlar: {missing}")
    return extended_frame.loc[:, columns].reset_index(drop=True)


def frame_requests(frame: pd.DataFrame, *, include_body: bool) -> list[dict[str, Any]]:
    """Convert a dataset frame to ``request-schema-v1`` dictionaries."""
    methods = frame["method"].astype(str).tolist()
    urls = frame["url"].astype(str).tolist()
    if include_body:
        if "body" not in frame.columns:
            raise ValueError("Gövde gerektiren profil için çerçevede 'body' sütunu yok.")
        bodies = ["" if pd.isna(value) else str(value) for value in frame["body"].tolist()]
        return [
            {"method": method, "url": url, "body": body}
            for method, url, body in zip(methods, urls, bodies, strict=True)
        ]
    return [{"method": method, "url": url} for method, url in zip(methods, urls, strict=True)]


def _unpack_predictor_results(
    predictor: Any,
    results: Sequence[Mapping[str, Any]],
    expected_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(results) != expected_rows:
        raise RuntimeError(
            f"Tahminci {expected_rows} kayıt beklenirken {len(results)} sonuç döndürdü."
        )
    scores = np.empty(expected_rows, dtype=np.float64)
    thresholds = np.empty(expected_rows, dtype=np.float64)
    for index, result in enumerate(results):
        if result["profile"] != predictor.profile:
            raise RuntimeError(f"Tahmin profili uyuşmuyor (kayıt #{index}).")
        if result["model_version"] != predictor.model_version:
            raise RuntimeError(f"Tahmin model sürümü uyuşmuyor (kayıt #{index}).")
        score = float(result["anomaly_score"])
        threshold = float(result["threshold"])
        if not (np.isfinite(score) and np.isfinite(threshold)):
            raise RuntimeError(f"Sonlu olmayan skor veya eşik (kayıt #{index}).")
        if bool(result["is_anomaly"]) != (score > threshold):
            raise RuntimeError(f"Karar 'skor > eşik' kuralıyla tutarsız (kayıt #{index}).")
        if result["label"] != ("anomaly" if score > threshold else "normal"):
            raise RuntimeError(f"Etiket karar ile tutarsız (kayıt #{index}).")
        scores[index] = score
        thresholds[index] = threshold
    return scores, thresholds


def artifact_predictions(
    predictor: Any,
    normal_frame: pd.DataFrame,
    anomalous_frame: pd.DataFrame,
    *,
    include_body: bool,
) -> dict[str, Any]:
    """Score normal/anomalous frames through the public predictor batch API."""
    normal_results = predictor.predict_batch(
        frame_requests(normal_frame, include_body=include_body)
    )
    anomalous_results = predictor.predict_batch(
        frame_requests(anomalous_frame, include_body=include_body)
    )
    scores_normal, thresholds_normal = _unpack_predictor_results(
        predictor, normal_results, len(normal_frame)
    )
    scores_anomalous, thresholds_anomalous = _unpack_predictor_results(
        predictor, anomalous_results, len(anomalous_frame)
    )
    methods_normal = normal_frame["method"].astype(str).str.upper().to_numpy()
    methods_anomalous = anomalous_frame["method"].astype(str).str.upper().to_numpy()
    y = np.concatenate(
        [
            np.zeros(len(normal_frame), dtype=np.int64),
            np.ones(len(anomalous_frame), dtype=np.int64),
        ]
    )
    return {
        "y": y,
        "scores": np.concatenate([scores_normal, scores_anomalous]),
        "thresholds": np.concatenate([thresholds_normal, thresholds_anomalous]),
        "methods": np.concatenate([methods_normal, methods_anomalous]),
        "scores_normal": scores_normal,
        "scores_anomalous": scores_anomalous,
        "profile": predictor.profile,
        "model_version": predictor.model_version,
        "global_threshold": float(predictor.threshold),
        "method_thresholds": predictor.method_thresholds,
    }


def pipeline_predictions(
    pipeline: Any,
    profile: str,
    normal_frame: pd.DataFrame,
    anomalous_frame: pd.DataFrame,
    threshold: float,
) -> dict[str, Any]:
    """Score frames with an in-memory fitted pipeline plus a scalar threshold."""
    features_normal = extract_feature_frame(normal_frame, profile=profile)
    features_anomalous = extract_feature_frame(anomalous_frame, profile=profile)
    scores_normal = compute_anomaly_scores(pipeline, features_normal)
    scores_anomalous = compute_anomaly_scores(pipeline, features_anomalous)
    y = np.concatenate(
        [
            np.zeros(len(normal_frame), dtype=np.int64),
            np.ones(len(anomalous_frame), dtype=np.int64),
        ]
    )
    methods_normal = normal_frame["method"].astype(str).str.upper().to_numpy()
    methods_anomalous = anomalous_frame["method"].astype(str).str.upper().to_numpy()
    return {
        "y": y,
        "scores": np.concatenate([scores_normal, scores_anomalous]),
        "thresholds": np.full(len(y), float(threshold), dtype=np.float64),
        "methods": np.concatenate([methods_normal, methods_anomalous]),
        "scores_normal": scores_normal,
        "scores_anomalous": scores_anomalous,
        "profile": profile,
        "model_version": "m11-refit",
        "global_threshold": float(threshold),
        "method_thresholds": {},
    }


def metrics_payload(
    *,
    model_id: str,
    model_label: str,
    profile: str,
    model_version: str,
    predictions: Mapping[str, Any],
    global_threshold: float,
    method_thresholds: Mapping[str, float] | None = None,
    threshold_scheme: str = "global",
) -> dict[str, Any]:
    """Build JSON-serializable global/effective metrics and method breakdown."""
    y = np.asarray(predictions["y"], dtype=np.int64)
    scores = np.asarray(predictions["scores"], dtype=np.float64)
    thresholds = np.asarray(predictions["thresholds"], dtype=np.float64)
    methods = np.asarray(predictions["methods"])
    global_metrics = compute_binary_metrics(y, scores, float(global_threshold))
    effective_metrics = compute_thresholded_metrics(y, scores, thresholds)
    return {
        "model_id": model_id,
        "model_label": model_label,
        "profile": profile,
        "model_version": model_version,
        "threshold_scheme": threshold_scheme,
        "global_threshold": float(global_threshold),
        "method_thresholds": dict(method_thresholds or {}),
        "effective_threshold_values": effective_metrics["effective_threshold_values"],
        "global_metrics": global_metrics,
        "effective_metrics": effective_metrics,
        "by_method_effective": method_breakdown_with_thresholds(methods, y, scores, thresholds),
        "by_method_global": method_breakdown_with_thresholds(
            methods, y, scores, float(global_threshold)
        ),
    }


def run_feature_ablation(
    *,
    train_frame: pd.DataFrame,
    val_normal_frame: pd.DataFrame,
    val_anomalous_frame: pd.DataFrame,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Fit every ordered feature subset with the reference configuration on validation."""
    y_val = np.concatenate(
        [
            np.zeros(len(val_normal_frame), dtype=np.int64),
            np.ones(len(val_anomalous_frame), dtype=np.int64),
        ]
    )
    rows: list[dict[str, Any]] = []
    params = ABLATION_REFERENCE_PARAMS
    started = time.perf_counter()
    for variant in ABLATION_VARIANTS:
        numeric_features = list(variant["numeric_features"])
        columns = ["method", *numeric_features]
        pipeline = build_pipeline_for_columns(
            numeric_features,
            n_estimators=int(params["n_estimators"]),
            max_samples=params["max_samples"],
            max_features=float(params["max_features"]),
            seed=SEED,
            n_jobs=n_jobs,
        )
        fit_started = time.perf_counter()
        pipeline.fit(train_frame.loc[:, columns])
        fit_seconds = time.perf_counter() - fit_started
        scores_normal = compute_anomaly_scores(pipeline, val_normal_frame.loc[:, columns])
        scores_anomalous = compute_anomaly_scores(pipeline, val_anomalous_frame.loc[:, columns])
        calibration = calibrate_threshold(scores_normal, scores_anomalous, target_fpr=TARGET_FPR)
        metrics = compute_binary_metrics(
            y_val,
            np.concatenate([scores_normal, scores_anomalous]),
            calibration["threshold"],
        )
        rows.append(
            {
                "variant": variant["variant"],
                "description": variant["description"],
                "group": variant["group"],
                "n_numeric_features": len(numeric_features),
                "numeric_features": "|".join(numeric_features),
                "n_estimators": int(params["n_estimators"]),
                "max_samples": params["max_samples"],
                "max_features": float(params["max_features"]),
                "contamination": params["contamination"],
                "bootstrap": False,
                "random_state": int(params["random_state"]),
                "fit_seconds": round(float(fit_seconds), 4),
                "threshold": calibration["threshold"],
                "validation_precision": metrics["precision"],
                "validation_recall": metrics["recall"],
                "validation_f1_score": metrics["f1_score"],
                "validation_accuracy": metrics["accuracy"],
                "validation_balanced_accuracy": metrics["balanced_accuracy"],
                "validation_fpr": metrics["fpr"],
                "validation_roc_auc": metrics["roc_auc"],
                "validation_pr_auc": metrics["pr_auc"],
                "validation_tp": metrics["tp"],
                "validation_tn": metrics["tn"],
                "validation_fp": metrics["fp"],
                "validation_fn": metrics["fn"],
            }
        )
    return {
        "reference_configuration": {
            "n_estimators": int(params["n_estimators"]),
            "max_samples": params["max_samples"],
            "max_features": float(params["max_features"]),
            "contamination": params["contamination"],
            "bootstrap": False,
            "random_state": int(params["random_state"]),
            "target_fpr": TARGET_FPR,
            "selection_data": "val_normal + val_anomalous only",
        },
        "rows": rows,
        "total_seconds": round(float(time.perf_counter() - started), 4),
    }


def run_grid_search(
    *,
    profile: str,
    train_frame: pd.DataFrame,
    val_normal_frame: pd.DataFrame,
    val_anomalous_frame: pd.DataFrame,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Exhaustive validation-only grid search for one exported profile."""
    y_val = np.concatenate(
        [
            np.zeros(len(val_normal_frame), dtype=np.int64),
            np.ones(len(val_anomalous_frame), dtype=np.int64),
        ]
    )
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_key: tuple[float, float] | None = None
    n_numeric = len(numeric_features_for_profile(profile))
    schema_version = feature_schema_version_for_profile(profile)
    search_started = time.perf_counter()
    for n_estimators in GRID["n_estimators"]:
        for max_samples in GRID["max_samples"]:
            for max_features in GRID["max_features"]:
                pipeline = build_profile_pipeline(
                    profile,
                    n_estimators=int(n_estimators),
                    max_samples=max_samples,
                    max_features=float(max_features),
                    seed=SEED,
                    n_jobs=n_jobs,
                )
                fit_started = time.perf_counter()
                pipeline.fit(train_frame)
                fit_seconds = time.perf_counter() - fit_started
                scores_normal = compute_anomaly_scores(pipeline, val_normal_frame)
                scores_anomalous = compute_anomaly_scores(pipeline, val_anomalous_frame)
                calibration = calibrate_threshold(
                    scores_normal, scores_anomalous, target_fpr=TARGET_FPR
                )
                metrics = compute_binary_metrics(
                    y_val,
                    np.concatenate([scores_normal, scores_anomalous]),
                    calibration["threshold"],
                )
                candidate_index = len(rows)
                hyperparameters = {
                    "n_estimators": int(n_estimators),
                    "max_samples": max_samples
                    if isinstance(max_samples, str)
                    else float(max_samples),
                    "max_features": float(max_features),
                    "contamination": "auto",
                    "bootstrap": False,
                    "random_state": SEED,
                }
                row = {
                    "profile": profile,
                    "candidate_index": candidate_index,
                    "feature_schema_version": schema_version,
                    "n_numeric_features": n_numeric,
                    "n_estimators": int(n_estimators),
                    "max_samples": hyperparameters["max_samples"],
                    "max_features": float(max_features),
                    "contamination": "auto",
                    "bootstrap": False,
                    "random_state": SEED,
                    "fit_seconds": round(float(fit_seconds), 4),
                    "threshold": calibration["threshold"],
                    "target_fpr": TARGET_FPR,
                    "validation_precision": metrics["precision"],
                    "validation_recall": metrics["recall"],
                    "validation_f1_score": metrics["f1_score"],
                    "validation_accuracy": metrics["accuracy"],
                    "validation_balanced_accuracy": metrics["balanced_accuracy"],
                    "validation_specificity": metrics["specificity"],
                    "validation_fpr": metrics["fpr"],
                    "validation_roc_auc": metrics["roc_auc"],
                    "validation_pr_auc": metrics["pr_auc"],
                    "validation_tp": metrics["tp"],
                    "validation_tn": metrics["tn"],
                    "validation_fp": metrics["fp"],
                    "validation_fn": metrics["fn"],
                    "selected": False,
                }
                rows.append(row)
                key = (
                    float(metrics["pr_auc"]) if metrics["pr_auc"] is not None else -1.0,
                    float(metrics["roc_auc"]) if metrics["roc_auc"] is not None else -1.0,
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best = {
                        "profile": profile,
                        "candidate_index": candidate_index,
                        "row": row,
                        "hyperparameters": hyperparameters,
                        "pipeline": pipeline,
                        "scores_normal": scores_normal,
                        "scores_anomalous": scores_anomalous,
                        "threshold_calibration": calibration,
                        "validation_metrics": metrics,
                    }
    if best is None:
        raise RuntimeError("M11 grid search hiçbir aday üretemedi.")
    rows[best["candidate_index"]]["selected"] = True
    return {
        "profile": profile,
        "grid": GRID,
        "target_fpr": TARGET_FPR,
        "selection_metric": "validation_pr_auc (tie-break: validation_roc_auc; earliest grid order)",
        "threshold_policy": "maximize_validation_f1_subject_to_fpr_budget",
        "candidates_evaluated": len(rows),
        "total_seconds": round(float(time.perf_counter() - search_started), 4),
        "rows": rows,
        "best": best,
    }


def threshold_scheme_analysis(
    *,
    methods_normal: Sequence[Any] | np.ndarray,
    scores_normal: Sequence[float] | np.ndarray,
    methods_anomalous: Sequence[Any] | np.ndarray,
    scores_anomalous: Sequence[float] | np.ndarray,
    target_fpr: float = TARGET_FPR,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Compare global vs method-aware validation decisions and select a scheme."""
    calibration = calibrate_method_thresholds(
        methods_normal,
        scores_normal,
        methods_anomalous,
        scores_anomalous,
        target_fpr=target_fpr,
    )
    global_threshold = float(calibration["global_calibration"]["threshold"])
    available = dict(calibration["method_thresholds"])
    eff_n = effective_thresholds_for_methods(methods_normal, available, global_threshold)
    eff_a = effective_thresholds_for_methods(methods_anomalous, available, global_threshold)
    y_val = np.concatenate(
        [
            np.zeros(len(scores_normal), dtype=np.int64),
            np.ones(len(scores_anomalous), dtype=np.int64),
        ]
    )
    combined_scores = np.concatenate([scores_normal, scores_anomalous])
    global_metrics = compute_binary_metrics(y_val, combined_scores, global_threshold)
    method_aware_metrics = compute_thresholded_metrics(
        y_val, combined_scores, np.concatenate([eff_n, eff_a])
    )
    choose_method_aware = bool(
        available
        and method_aware_metrics["f1_score"] > global_metrics["f1_score"] + 1e-12
        and method_aware_metrics["fpr"] <= float(target_fpr) + 1e-12
    )
    if choose_method_aware:
        selected_scheme = "method_aware"
        selected_thresholds = available
        selected_metrics = method_aware_metrics
        selected_eff_n, selected_eff_a = eff_n, eff_a
    else:
        selected_scheme = "global"
        selected_thresholds = {}
        selected_metrics = global_metrics
        selected_eff_n = np.full(len(scores_normal), global_threshold, dtype=np.float64)
        selected_eff_a = np.full(len(scores_anomalous), global_threshold, dtype=np.float64)
    analysis = {
        **calibration,
        "decision_rule": (
            "method_aware selected only if validation F1 is strictly higher than global "
            "and validation FPR stays within the target budget; otherwise global; "
            "PUT/unknown methods always fall back to the global threshold"
        ),
        "global_metrics": global_metrics,
        "method_aware_metrics": method_aware_metrics,
        "selected_scheme": selected_scheme,
        "selected_method_thresholds": selected_thresholds,
        "selected_validation_metrics": selected_metrics,
    }
    return analysis, selected_eff_n, selected_eff_a


def save_candidate_artifact(
    *,
    profile: str,
    model_version: str,
    artifact_filename: str,
    metadata_filename: str,
    models_dir: Path,
    pipeline: Any,
    hyperparameters: Mapping[str, Any],
    selected_candidate_index: int,
    grid_candidates_evaluated: int,
    global_threshold: float,
    global_calibration: Mapping[str, Any],
    threshold_analysis: Mapping[str, Any],
    selected_method_thresholds: Mapping[str, float],
    validation_global_metrics: Mapping[str, Any],
    validation_effective_metrics: Mapping[str, Any],
    training_rows: int,
    validation_normal_rows: int,
    validation_anomalous_rows: int,
    trained_at_utc: str,
    protocol_version: str,
    extra_metadata: Mapping[str, Any],
) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    """Persist a new M11 candidate bundle + metadata without touching M10 files."""
    feature_columns = list(feature_columns_for_profile(profile))
    numeric_features = list(numeric_features_for_profile(profile))
    schema_version = feature_schema_version_for_profile(profile)
    pre_names = preprocessor_feature_names(pipeline.named_steps["preprocessor"])
    bundle: dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "model_version": model_version,
        "profile": profile,
        "feature_schema_version": schema_version,
        "feature_columns": feature_columns,
        "categorical_features": ["method"],
        "numeric_features": numeric_features,
        "preprocessor_output_features": pre_names,
        "pipeline": pipeline,
        "threshold": float(global_threshold),
        "threshold_direction": "greater_than",
        "score_definition": SCORE_DEFINITION,
        "threshold_scheme": str(threshold_analysis["selected_scheme"]),
        "threshold_calibration": dict(global_calibration),
        "hyperparameters": dict(hyperparameters),
        "random_seed": SEED,
        "training_rows": int(training_rows),
        "trained_at_utc": trained_at_utc,
        "protocol_version": protocol_version,
        "candidate_status": "M11 candidate; default predictor unchanged; explicit selection required",
    }
    if selected_method_thresholds:
        bundle["method_thresholds"] = {
            str(key).upper(): float(value) for key, value in selected_method_thresholds.items()
        }
    artifact_path, artifact_info = _save_model_artifact(
        bundle=bundle,
        models_dir=models_dir,
        artifact_filename=artifact_filename,
    )
    metadata: dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "model_version": model_version,
        "profile": profile,
        "feature_schema_version": schema_version,
        "model_family": "IsolationForest",
        "candidate_status": (
            "M11 aday modeli; varsayılan tahminci değiştirilmedi; açık seçim gerekir"
        ),
        "trained_at_utc": trained_at_utc,
        "score_definition": SCORE_DEFINITION,
        "threshold_direction": "greater_than",
        "threshold": float(global_threshold),
        "threshold_scheme": str(threshold_analysis["selected_scheme"]),
        "threshold_calibration": dict(global_calibration),
        "threshold_analysis": dict(threshold_analysis),
        "hyperparameters": dict(hyperparameters),
        "hyperparameter_selection": {
            "protocol_version": protocol_version,
            "selection_metric": (
                "validation_pr_auc (tie-break: validation_roc_auc; earliest grid order)"
            ),
            "threshold_policy": "maximize_validation_f1_subject_to_fpr_budget",
            "target_fpr": TARGET_FPR,
            "grid": GRID,
            "candidates_evaluated": int(grid_candidates_evaluated),
            "selected_candidate_index": int(selected_candidate_index),
        },
        "training": {
            "training_rows": int(training_rows),
            "training_anomalous_rows": 0,
            "validation_normal_rows": int(validation_normal_rows),
            "validation_anomalous_rows": int(validation_anomalous_rows),
            "random_seed": SEED,
            "split_seed": SEED,
            "protocol_version": protocol_version,
            "numeric_scaling": False,
        },
        "feature_columns": feature_columns,
        "categorical_features": ["method"],
        "numeric_features": numeric_features,
        "preprocessor_output_features": pre_names,
        "validation_metrics_global": dict(validation_global_metrics),
        "validation_metrics_effective": dict(validation_effective_metrics),
        "artifact": artifact_info,
    }
    if selected_method_thresholds:
        metadata["method_thresholds"] = {
            str(key).upper(): float(value) for key, value in selected_method_thresholds.items()
        }
    metadata.update(extra_metadata)
    metadata_path = models_dir / metadata_filename
    _atomic_write_json(metadata_path, metadata)
    return artifact_path, metadata_path, artifact_info, metadata


def predictor_parity_check(
    *,
    predictor: Any,
    normal_frame: pd.DataFrame,
    anomalous_frame: pd.DataFrame,
    expected_scores_normal: Sequence[float] | np.ndarray,
    expected_scores_anomalous: Sequence[float] | np.ndarray,
    expected_thresholds_normal: Sequence[float] | np.ndarray,
    expected_thresholds_anomalous: Sequence[float] | np.ndarray,
    include_body: bool,
) -> dict[str, Any]:
    """Verify predictor batch scoring matches the in-memory selected pipeline."""
    predictions = artifact_predictions(
        predictor, normal_frame, anomalous_frame, include_body=include_body
    )
    expected_scores = np.concatenate(
        [
            np.asarray(expected_scores_normal, dtype=np.float64),
            np.asarray(expected_scores_anomalous, dtype=np.float64),
        ]
    )
    expected_thresholds = np.concatenate(
        [
            np.asarray(expected_thresholds_normal, dtype=np.float64),
            np.asarray(expected_thresholds_anomalous, dtype=np.float64),
        ]
    )
    score_diff = np.abs(predictions["scores"] - expected_scores)
    threshold_diff = np.abs(predictions["thresholds"] - expected_thresholds)
    expected_decisions = expected_scores > expected_thresholds
    actual_decisions = predictions["scores"] > predictions["thresholds"]
    return {
        "records_checked": int(len(expected_scores)),
        "max_abs_score_diff": float(np.max(score_diff)) if len(score_diff) else 0.0,
        "max_abs_threshold_diff": (float(np.max(threshold_diff)) if len(threshold_diff) else 0.0),
        "decision_agreement": bool(np.array_equal(expected_decisions, actual_decisions)),
        "scores_match_within_1e-9": bool(len(score_diff) == 0 or float(np.max(score_diff)) <= 1e-9),
        "thresholds_match_within_1e-9": bool(
            len(threshold_diff) == 0 or float(np.max(threshold_diff)) <= 1e-9
        ),
    }
