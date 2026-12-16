"""M11 optimization helpers: metrics, method-aware thresholds, bootstrap, ablation.

All functions in this module are deterministic and side-effect free. They are
shared by ``scripts/m11_optimization_experiment.py`` and the M11 unit tests.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.feature_extractor import (
    CORE_NUMERIC_FEATURES,
    CORE_V2_NUMERIC_FEATURES,
    EXTENDED_BODY_FEATURES,
    EXTENDED_NUMERIC_FEATURES,
    EXTENDED_URL_FEATURES,
    validate_profile,
)
from src.preprocessor import CATEGORICAL_FEATURES, build_preprocessor
from src.train_model import THRESHOLD_POLICY, calibrate_threshold, compute_binary_metrics

__all__ = [
    "ABLATION_REFERENCE_PARAMS",
    "ABLATION_VARIANTS",
    "METHOD_THRESHOLD_METHODS",
    "METHOD_THRESHOLD_MIN_ANOMALOUS",
    "METHOD_THRESHOLD_MIN_NORMAL",
    "THRESHOLD_SENSITIVITY_BUDGETS",
    "ablation_feature_variants",
    "build_pipeline_for_columns",
    "build_profile_pipeline",
    "calibrate_method_thresholds",
    "compute_thresholded_metrics",
    "effective_thresholds_for_methods",
    "method_breakdown_with_thresholds",
    "stratified_bootstrap_cis",
]

METHOD_THRESHOLD_METHODS: tuple[str, ...] = ("GET", "POST")
METHOD_THRESHOLD_MIN_NORMAL = 100
METHOD_THRESHOLD_MIN_ANOMALOUS = 50
THRESHOLD_SENSITIVITY_BUDGETS: tuple[float, ...] = (0.01, 0.03, 0.05, 0.10, 0.20)
ABLATION_REFERENCE_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "max_samples": 0.75,
    "max_features": 0.4,
    "contamination": "auto",
    "bootstrap": False,
    "random_state": 42,
}


def ablation_feature_variants() -> list[dict[str, Any]]:
    """Return the validation-only feature ablation variants with ordered columns."""
    extended = list(EXTENDED_NUMERIC_FEATURES)

    def _without(*names: str) -> list[str]:
        return [column for column in extended if column not in set(names)]

    return [
        {
            "variant": "core_v1_baseline",
            "description": "core-http-v1 (14 temel URL özelliği)",
            "group": "baseline_core_v1",
            "numeric_features": list(CORE_NUMERIC_FEATURES),
        },
        {
            "variant": "core_v2_exported",
            "description": "core-http-v2 (3 URL ek özelliği)",
            "group": "core_v2",
            "numeric_features": list(CORE_V2_NUMERIC_FEATURES),
        },
        {
            "variant": "core_url5_no_body",
            "description": "core + 5 URL ek özelliği (gövde yok)",
            "group": "ablation_url",
            "numeric_features": [*CORE_NUMERIC_FEATURES, *EXTENDED_URL_FEATURES],
        },
        {
            "variant": "core_plus_body4",
            "description": "core + 4 gövde özelliği (URL ek yok)",
            "group": "ablation_body",
            "numeric_features": [*CORE_NUMERIC_FEATURES, *EXTENDED_BODY_FEATURES],
        },
        {
            "variant": "extended_exported",
            "description": "extended-http-v1 (5 URL + 4 gövde)",
            "group": "extended_http_v1",
            "numeric_features": extended,
        },
        {
            "variant": "extended_minus_body_encoded_ratio",
            "description": "extended - body_encoded_ratio",
            "group": "ablation_body_leave_one_out",
            "numeric_features": _without("body_encoded_ratio"),
        },
        {
            "variant": "extended_minus_body_special_char_ratio",
            "description": "extended - body_special_char_ratio",
            "group": "ablation_body_leave_one_out",
            "numeric_features": _without("body_special_char_ratio"),
        },
        {
            "variant": "extended_minus_body_non_alnum_ratio_ns",
            "description": "extended - body_non_alnum_ratio_ns",
            "group": "ablation_body_leave_one_out",
            "numeric_features": _without("body_non_alnum_ratio_ns"),
        },
        {
            "variant": "extended_minus_body_length",
            "description": "extended - body_length",
            "group": "ablation_body_leave_one_out",
            "numeric_features": _without("body_length"),
        },
        {
            "variant": "extended_minus_query_param_value_length_mean",
            "description": "extended - query_param_value_length_mean",
            "group": "ablation_url_leave_one_out",
            "numeric_features": _without("query_param_value_length_mean"),
        },
        {
            "variant": "extended_minus_query_entropy",
            "description": "extended - query_entropy",
            "group": "ablation_url_leave_one_out",
            "numeric_features": _without("query_entropy"),
        },
    ]


ABLATION_VARIANTS: tuple[dict[str, Any], ...] = tuple(ablation_feature_variants())


def _build_custom_preprocessor(numeric_features: Sequence[str]) -> ColumnTransformer:
    numeric_list = list(numeric_features)
    if not numeric_list:
        raise ValueError("numeric_features boş olamaz.")
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
                list(CATEGORICAL_FEATURES),
            ),
            (
                "num",
                Pipeline(
                    steps=[("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
                ),
                numeric_list,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline_for_columns(
    numeric_features: Sequence[str],
    *,
    n_estimators: int,
    max_samples: str | float,
    max_features: float,
    seed: int = 42,
    n_jobs: int = -1,
) -> Pipeline:
    """Build a fitted-ready pipeline for an arbitrary ordered numeric feature subset."""
    return Pipeline(
        [
            ("preprocessor", _build_custom_preprocessor(numeric_features)),
            (
                "model",
                IsolationForest(
                    n_estimators=int(n_estimators),
                    max_samples=max_samples,
                    max_features=float(max_features),
                    contamination="auto",
                    bootstrap=False,
                    random_state=int(seed),
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )


def build_profile_pipeline(
    profile: str,
    *,
    n_estimators: int,
    max_samples: str | float,
    max_features: float,
    seed: int = 42,
    n_jobs: int = -1,
) -> Pipeline:
    """Build a fitted-ready pipeline using the exported preprocessing for ``profile``."""
    validate_profile(profile)
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(profile)),
            (
                "model",
                IsolationForest(
                    n_estimators=int(n_estimators),
                    max_samples=max_samples,
                    max_features=float(max_features),
                    contamination="auto",
                    bootstrap=False,
                    random_state=int(seed),
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )


def compute_thresholded_metrics(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    thresholds: float | Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Compute binary metrics with a scalar or per-record strict threshold.

    A record is predicted anomalous iff ``score > threshold`` with the effective
    threshold for that record. Scalar thresholds delegate to
    :func:`src.train_model.compute_binary_metrics` to preserve exact parity.
    """
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64)
    t = np.asarray(thresholds, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s):
        raise ValueError("y_true ve scores aynı uzunlukta 1-B diziler olmalıdır.")
    if len(y) == 0:
        raise ValueError("y_true ve scores boş olamaz.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true yalnızca 0 (normal) ve 1 (anomali) içermelidir.")
    if not np.isfinite(s).all():
        raise ValueError("scores sonlu sayılar içermelidir.")
    if t.ndim == 0:
        t = np.full(len(y), float(t), dtype=np.float64)
    elif t.ndim != 1 or len(t) != len(y):
        raise ValueError("thresholds skaler veya scores ile aynı uzunlukta olmalıdır.")
    if not np.isfinite(t).all():
        raise ValueError("thresholds sonlu sayılar içermelidir.")

    scalar = bool(np.all(t == t[0]))
    if scalar:
        result = compute_binary_metrics(y, s, float(t[0]))
        result["threshold_scheme"] = "global_single_threshold"
        result["effective_threshold_values"] = [float(t[0])]
        return result

    predicted = s > t
    actual = y == 1
    tp = int(np.sum(predicted & actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    tn = int(np.sum(~predicted & ~actual))
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    has_both_classes = bool(np.any(actual) and np.any(~actual))
    balanced_accuracy = (recall + specificity) / 2.0 if has_both_classes else 0.0
    roc_auc: float | None = None
    pr_auc: float | None = None
    if has_both_classes:
        roc_auc = float(roc_auc_score(y, s))
        pr_auc = float(average_precision_score(y, s))

    return {
        "threshold": None,
        "threshold_scheme": "per_method_effective_thresholds",
        "effective_threshold_values": sorted({float(value) for value in t.tolist()}),
        "score_direction": "higher_is_more_anomalous",
        "decision_rule": (
            "predicted anomaly iff anomaly_score > effective_threshold (strict, per method)"
        ),
        "positive_class": "anomaly",
        "n_samples": int(total),
        "n_actual_anomalies": int(np.sum(actual)),
        "n_actual_normals": int(np.sum(~actual)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "confusion_matrix_labels": {
            "rows": ["normal", "anomaly"],
            "columns": ["normal", "anomaly"],
        },
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "tpr": float(recall),
        "specificity": float(specificity),
        "tnr": float(specificity),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "f1_score": float(f1),
        "f1": float(f1),
        "balanced_accuracy": float(balanced_accuracy),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "auc_defined": has_both_classes,
        "zero_division_policy": "undefined ratios are reported as 0.0",
    }


def effective_thresholds_for_methods(
    methods: Sequence[Any] | np.ndarray,
    method_thresholds: Mapping[str, float],
    global_threshold: float,
) -> np.ndarray:
    """Map each record's HTTP method to an override threshold or the global fallback."""
    normalized = {
        str(key).strip().upper(): float(value) for key, value in method_thresholds.items()
    }
    return np.asarray(
        [
            normalized.get(str(method).strip().upper(), float(global_threshold))
            for method in methods
        ],
        dtype=np.float64,
    )


def calibrate_method_thresholds(
    methods_normal: Sequence[Any] | np.ndarray,
    scores_normal: Sequence[float] | np.ndarray,
    methods_anomalous: Sequence[Any] | np.ndarray,
    scores_anomalous: Sequence[float] | np.ndarray,
    *,
    target_fpr: float = 0.05,
    min_normal: int = METHOD_THRESHOLD_MIN_NORMAL,
    min_anomalous: int = METHOD_THRESHOLD_MIN_ANOMALOUS,
) -> dict[str, Any]:
    """Calibrate global plus supported GET/POST thresholds on validation only."""
    mn = np.asarray([str(method).strip().upper() for method in methods_normal])
    ma = np.asarray([str(method).strip().upper() for method in methods_anomalous])
    sn = np.asarray(scores_normal, dtype=np.float64)
    sa = np.asarray(scores_anomalous, dtype=np.float64)
    if not (len(mn) == len(sn) and len(ma) == len(sa)):
        raise ValueError("Metot ve skor dizileri aynı uzunlukta olmalıdır.")
    if len(mn) == 0 or len(ma) == 0:
        raise ValueError("Doğrulama normal ve anomali dizileri boş olamaz.")

    global_calibration = calibrate_threshold(sn, sa, target_fpr=target_fpr)
    method_thresholds: dict[str, float] = {}
    method_details: dict[str, dict[str, Any]] = {}
    for method in METHOD_THRESHOLD_METHODS:
        normal_mask = mn == method
        anomalous_mask = ma == method
        n_normal = int(np.sum(normal_mask))
        n_anomalous = int(np.sum(anomalous_mask))
        support_ok = n_normal >= int(min_normal) and n_anomalous >= int(min_anomalous)
        if support_ok:
            calibration = calibrate_threshold(
                sn[normal_mask], sa[anomalous_mask], target_fpr=target_fpr
            )
            method_thresholds[method] = float(calibration["threshold"])
            method_details[method] = {
                "method": method,
                "eligible": True,
                "reason": "support_ok",
                "n_normal": n_normal,
                "n_anomalous": n_anomalous,
                "min_normal": int(min_normal),
                "min_anomalous": int(min_anomalous),
                "threshold": float(calibration["threshold"]),
                "calibration": calibration,
            }
        else:
            method_details[method] = {
                "method": method,
                "eligible": False,
                "reason": "insufficient_support_fallback_global",
                "n_normal": n_normal,
                "n_anomalous": n_anomalous,
                "min_normal": int(min_normal),
                "min_anomalous": int(min_anomalous),
                "threshold": float(global_calibration["threshold"]),
                "calibration": None,
            }
    return {
        "policy": THRESHOLD_POLICY,
        "target_fpr": float(target_fpr),
        "min_normal_support": int(min_normal),
        "min_anomalous_support": int(min_anomalous),
        "eligible_methods": list(METHOD_THRESHOLD_METHODS),
        "fallback_methods": ["PUT", "unknown"],
        "global_calibration": global_calibration,
        "method_thresholds": method_thresholds,
        "method_details": method_details,
    }


def method_breakdown_with_thresholds(
    methods: Sequence[Any] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    thresholds: float | Sequence[float] | np.ndarray,
) -> list[dict[str, Any]]:
    """Per-HTTP-method detection breakdown honoring per-record thresholds."""
    method_array = np.asarray([str(method) for method in methods])
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    t = np.asarray(thresholds, dtype=np.float64)
    if t.ndim == 0:
        t = np.full(len(y), float(t), dtype=np.float64)
    if not (len(method_array) == len(y) == len(s) == len(t)) or len(y) == 0:
        raise ValueError("Metot, etiket, skor ve eşik dizileri aynı uzunlukta ve boş olamaz.")
    order = ("GET", "POST", "PUT")
    present = sorted(
        set(method_array.tolist()),
        key=lambda name: (order.index(name) if name in order else len(order), name),
    )
    rows: list[dict[str, Any]] = []
    for method in present:
        mask = method_array == method
        ym = y[mask]
        sm = s[mask]
        tm = t[mask]
        metrics = compute_thresholded_metrics(ym, sm, tm)
        n_normal = int(np.sum(ym == 0))
        n_anomalous = int(np.sum(ym == 1))
        tp = metrics["tp"]
        fp = metrics["fp"]
        recall = tp / n_anomalous if n_anomalous > 0 else None
        fpr = fp / n_normal if n_normal > 0 else None
        specificity = (n_normal - fp) / n_normal if n_normal > 0 else None
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        f1_score = (
            2.0 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and (precision + recall) > 0
            else None
        )
        rows.append(
            {
                "method": method,
                "n_normal": n_normal,
                "n_anomalous": n_anomalous,
                "tp": tp,
                "fp": fp,
                "fn": metrics["fn"],
                "tn": metrics["tn"],
                "anomaly_recall": recall,
                "normal_fpr": fpr,
                "specificity": specificity,
                "precision": precision,
                "f1_score": f1_score,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": (
                    (recall + specificity) / 2.0
                    if recall is not None and specificity is not None
                    else None
                ),
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "recall_defined": n_anomalous > 0,
                "fpr_defined": n_normal > 0,
                "effective_threshold_values": sorted({float(value) for value in tm.tolist()}),
            }
        )
    return rows


def _metric_values(y: np.ndarray, scores: np.ndarray, thresholds: np.ndarray) -> dict[str, float]:
    actual = y == 1
    predicted = scores > thresholds
    tp = int(np.sum(predicted & actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    tn = int(np.sum(~predicted & ~actual))
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    both = bool(np.any(actual) and np.any(~actual))
    bounded = {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "accuracy": (tp + tn) / total,
        "balanced_accuracy": (recall + specificity) / 2.0 if both else 0.0,
        "fpr": fpr,
        "specificity": specificity,
    }
    roc_auc = float(roc_auc_score(y, scores)) if both else float("nan")
    pr_auc = float(average_precision_score(y, scores)) if both else float("nan")
    result = {key: float(min(1.0, max(0.0, value))) for key, value in bounded.items()}
    result["roc_auc"] = min(1.0, max(0.0, roc_auc)) if both else roc_auc
    result["pr_auc"] = min(1.0, max(0.0, pr_auc)) if both else pr_auc
    return result


def stratified_bootstrap_cis(
    y_true: Sequence[int] | np.ndarray,
    model_predictions: Mapping[str, tuple[Sequence[float] | np.ndarray, Any]],
    *,
    n_iterations: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
    reference: str | None = None,
) -> dict[str, Any]:
    """Fixed-seed stratified bootstrap 95% CIs for thresholded metrics and AUCs.

    ``model_predictions`` maps a model id to ``(scores, thresholds)`` where
    thresholds is a scalar or per-record array. Class counts are preserved by
    resampling normal and anomalous records separately.
    """
    if n_iterations < 1:
        raise ValueError("n_iterations en az 1 olmalıdır.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence 0 ile 1 arasında olmalıdır.")
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if len(y) == 0 or not np.isin(y, [0, 1]).all():
        raise ValueError("y_true boş olmayan 0/1 dizisi olmalıdır.")
    normal_indices = np.flatnonzero(y == 0)
    anomalous_indices = np.flatnonzero(y == 1)
    if len(normal_indices) == 0 or len(anomalous_indices) == 0:
        raise ValueError("Bootstrap için her iki sınıf da bulunmalıdır.")
    if not model_predictions:
        raise ValueError("En az bir model tahmini gereklidir.")
    if reference is not None and reference not in model_predictions:
        raise ValueError("reference model_predictions içinde bulunmalıdır.")

    normalized: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for model_id, (raw_scores, raw_thresholds) in model_predictions.items():
        scores = np.asarray(raw_scores, dtype=np.float64)
        thresholds = np.asarray(raw_thresholds, dtype=np.float64)
        if thresholds.ndim == 0:
            thresholds = np.full(len(y), float(thresholds), dtype=np.float64)
        if len(scores) != len(y) or len(thresholds) != len(y):
            raise ValueError(f"{model_id} skor/eşik uzunluğu y_true ile uyuşmuyor.")
        if not (np.isfinite(scores).all() and np.isfinite(thresholds).all()):
            raise ValueError(f"{model_id} skor/eşikleri sonlu olmalıdır.")
        normalized[str(model_id)] = (scores, thresholds)

    metric_names = (
        "precision",
        "recall",
        "f1_score",
        "accuracy",
        "balanced_accuracy",
        "fpr",
        "specificity",
        "roc_auc",
        "pr_auc",
    )
    samples: dict[str, dict[str, np.ndarray]] = {
        model_id: {name: np.empty(n_iterations, dtype=np.float64) for name in metric_names}
        for model_id in normalized
    }
    rng = np.random.default_rng(int(seed))
    for iteration in range(n_iterations):
        sample_indices = np.concatenate(
            [
                rng.choice(normal_indices, size=len(normal_indices), replace=True),
                rng.choice(anomalous_indices, size=len(anomalous_indices), replace=True),
            ]
        )
        y_sample = y[sample_indices]
        for model_id, (scores, thresholds) in normalized.items():
            values = _metric_values(y_sample, scores[sample_indices], thresholds[sample_indices])
            for name in metric_names:
                samples[model_id][name][iteration] = values[name]

    alpha = (1.0 - float(confidence)) / 2.0
    quantiles = (alpha, 1.0 - alpha)
    intervals: dict[str, dict[str, Any]] = {}
    point_values: dict[str, dict[str, float]] = {}
    for model_id, (scores, thresholds) in normalized.items():
        point_values[model_id] = _metric_values(y, scores, thresholds)
        model_intervals: dict[str, Any] = {}
        for name in metric_names:
            array = samples[model_id][name]
            finite = array[np.isfinite(array)]
            if finite.size == 0:
                model_intervals[name] = {
                    "point": point_values[model_id][name],
                    "lower": None,
                    "upper": None,
                }
            else:
                lower, upper = np.quantile(finite, quantiles)
                model_intervals[name] = {
                    "point": float(point_values[model_id][name]),
                    "lower": float(lower),
                    "upper": float(upper),
                }
        intervals[model_id] = model_intervals

    payload: dict[str, Any] = {
        "n_iterations": int(n_iterations),
        "seed": int(seed),
        "confidence": float(confidence),
        "method": "stratified percentile bootstrap (normal and anomalous resampled separately)",
        "models": intervals,
    }
    if reference is not None:
        reference_key = str(reference)
        differences: dict[str, dict[str, Any]] = {}
        for model_id in normalized:
            if model_id == reference_key:
                continue
            model_diffs: dict[str, Any] = {}
            for name in metric_names:
                diff = samples[model_id][name] - samples[reference_key][name]
                finite = diff[np.isfinite(diff)]
                if finite.size == 0:
                    lower = upper = None
                else:
                    lower, upper = np.quantile(finite, quantiles)
                model_diffs[name] = {
                    "point": float(
                        point_values[model_id][name] - point_values[reference_key][name]
                    ),
                    "lower": None if lower is None else float(lower),
                    "upper": None if upper is None else float(upper),
                    "probability_greater_than_zero": (
                        float(np.mean(finite > 0)) if finite.size else None
                    ),
                }
            differences[model_id] = model_diffs
        payload["reference_model"] = reference_key
        payload["differences_vs_reference"] = differences
    return payload
