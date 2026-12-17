"""Isolation Forest training, validation-only model selection and persistence.

Training protocol (leakage controlled)
--------------------------------------
1. Parse the official CSIC 2010 files and split them deterministically
   (``src.dataset_loader.split_csic_dataset``). The held-out test partitions
   (``normalTrafficTest`` + remaining ``anomalousTrafficTest``) are never read
   by this module.
2. Fit each candidate pipeline on the training normal requests only
   (preprocessing is fit inside the pipeline on training data only).
3. Score validation normal + validation anomalous requests with
   ``anomaly_score = -IsolationForest.score_samples(X)`` (larger = more
   anomalous).
4. Calibrate the decision threshold on validation only: among thresholds with
   empirical validation FPR <= ``target_fpr`` (default 0.05), pick the one that
   maximizes validation F1 (ties: lower FPR, higher recall, higher threshold).
5. Select hyperparameters by validation PR-AUC (tie-break validation ROC-AUC),
   never by test data.
6. Persist a Joblib bundle (fitted Pipeline + threshold + schema + version) and
   a human-readable metadata JSON with hashes and all validation metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.dataset_loader import (
    EXPECTED_FILES,
    load_csic_dataset,
    split_csic_dataset,
)
from src.feature_extractor import (
    CORE_PROFILE,
    FEATURE_SCHEMA_VERSION,
    extract_feature_frame,
    feature_columns_for_profile,
    numeric_features_for_profile,
)
from src.preprocessor import build_preprocessor, preprocessor_feature_names

__all__ = [
    "ARTIFACT_VERSION",
    "BEHAVIORAL_ARTIFACT_FILENAME",
    "BEHAVIORAL_METADATA_FILENAME",
    "BEHAVIORAL_MODEL_VERSION",
    "CORE_ARTIFACT_FILENAME",
    "CORE_METADATA_FILENAME",
    "CORE_MODEL_VERSION",
    "DEFAULT_GRID",
    "DEFAULT_SEED",
    "DEFAULT_TARGET_FPR",
    "SCORE_DEFINITION",
    "calibrate_threshold",
    "compute_anomaly_scores",
    "compute_binary_metrics",
    "run_hyperparameter_search",
    "train_core_model",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_VERSION = "1"
CORE_MODEL_VERSION = "1.0.0"
BEHAVIORAL_MODEL_VERSION = "1.0.0-behavioral"
CORE_ARTIFACT_FILENAME = "isolation_forest.joblib"
CORE_METADATA_FILENAME = "model_metadata.json"
BEHAVIORAL_ARTIFACT_FILENAME = "isolation_forest_behavioral.joblib"
BEHAVIORAL_METADATA_FILENAME = "model_metadata_behavioral.json"
DEFAULT_SEED = 42
DEFAULT_TARGET_FPR = 0.05
SCORE_DEFINITION = (
    "anomaly_score = -IsolationForest.score_samples(X); larger = more anomalous; "
    "is_anomaly = anomaly_score > threshold"
)
THRESHOLD_POLICY = "maximize_validation_f1_subject_to_fpr_budget"
SELECTION_METRIC = "validation_pr_auc (tie-break: validation_roc_auc)"
CONTAMINATION_CANDIDATES: tuple[str | float, ...] = ("auto", 0.01, 0.05, 0.10)
DEFAULT_GRID: dict[str, list[Any]] = {
    "n_estimators": [100, 200, 300],
    "max_samples": ["auto", 0.5, 0.75, 1.0],
    "max_features": [0.5, 0.75, 1.0],
}
KNOWN_LIMITATIONS = [
    "Birincil model (core-http-v1) yalnızca HTTP metodu ve normalize edilmiş URL'yi kullanır; "
    "CSIC 2010'da durum kodu, zaman damgası, istemci IP'si, istek hızı ve yanıt bilgisi yoktur "
    "ve eğitimde uydurulmaz.",
    "CSIC 2010 anormal isteklerinin önemli bir bölümü (POST/PUT) saldırı yükünü gövdede taşır; "
    "birincil profil gövdeyi görmediği için bu istekleri yalnızca URL istatistikleriyle "
    "değerlendirebilir ve tipik olarak kaçırır.",
    "Resmi normalTrafficTraining ve normalTrafficTest dosyaları arasında doğal istek tekrarları "
    "vardır; resmi test bölümü bozulmadan bırakılmıştır, ayrıca duyarlılık analizi raporlanır.",
    "Eşik doğrulama setinde FPR <= 0.05 kısıtı altında F1 en büyüklemesiyle kalibre edilmiştir; "
    "gerçek üretim trafiğinde dağılım kayması nedeniyle FPR/TPR farklı olabilir.",
    "anomaly_score bir olasılık değildir; yalnızca göreli anormallik sıralaması ve eşik kararı "
    "için kullanılır.",
    "Tamamlayıcı behavioral-v1 modeli yalnızca sentetik simülasyon verisiyle eğitilir; gerçek "
    "CSIC 2010 sonuçlarıyla karıştırılmaz ve saha doğrulaması yapılmamıştır.",
]
REFERENCES = [
    {
        "key": "liu2008",
        "citation": (
            "Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. "
            "Proceedings of the 8th IEEE International Conference on Data Mining (ICDM), 413-422."
        ),
        "doi": "10.1109/ICDM.2008.17",
    },
    {
        "key": "liu2012",
        "citation": (
            "Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2012). Isolation-Based Anomaly Detection. "
            "ACM Transactions on Knowledge Discovery from Data, 6(1), Article 3."
        ),
        "doi": "10.1145/2133360.2133363",
    },
    {
        "key": "csic2010",
        "citation": (
            "Torrano-Gimenez, C., Perez-Villegas, A., & Alvarez Maranon, G. (2010). "
            "HTTP Dataset CSIC 2010. Information Security Institute, Spanish National Research "
            "Council (CSIC). http://www.iec.csic.es/dataset/"
        ),
        "url": "http://www.iec.csic.es/dataset/",
    },
    {
        "key": "pedregosa2011",
        "citation": (
            "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. "
            "Journal of Machine Learning Research, 12, 2825-2830."
        ),
    },
    {
        "key": "chandola2009",
        "citation": (
            "Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly Detection: A Survey. "
            "ACM Computing Surveys, 41(3), Article 15."
        ),
        "doi": "10.1145/1541880.1541882",
    },
]


def _to_builtin(value: Any) -> Any:
    """Recursively convert NumPy/pandas scalars into JSON-serializable Python values."""
    if isinstance(value, Mapping):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_to_builtin(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        result = float(value)
        return None if not math.isfinite(result) else result
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    return value


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(_to_builtin(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp_path.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_file_checksums(raw_dir: Path) -> dict[str, dict[str, Any]]:
    checksums: dict[str, dict[str, Any]] = {}
    for filename in EXPECTED_FILES:
        path = raw_dir / filename
        if path.is_file():
            checksums[filename] = {
                "size_bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
    return checksums


def compute_anomaly_scores(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return ``anomaly_score = -score_samples`` (higher means more anomalous)."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("pipeline bir sklearn.pipeline.Pipeline olmalıdır.")
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features bir pandas.DataFrame olmalıdır.")
    samples = np.asarray(pipeline.score_samples(features), dtype=np.float64)
    return -samples


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute thresholded binary metrics with explicit zero-denominator handling.

    The positive class is anomaly (``1``). A record is predicted anomalous iff
    ``score > threshold`` (strict). Precision/recall/F1 and rates whose
    denominator is zero are reported as ``0.0`` rather than raising or being
    omitted; ROC-AUC and PR-AUC are ``None`` when only one class is present.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s):
        raise ValueError("y_true ve scores aynı uzunlukta 1-B diziler olmalıdır.")
    if len(y) == 0:
        raise ValueError("y_true ve scores boş olamaz.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true yalnızca 0 (normal) ve 1 (anomali) içermelidir.")
    if not np.isfinite(s).all():
        raise ValueError("scores sonlu sayılar içermelidir.")
    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise ValueError("threshold sonlu bir sayı olmalıdır.")

    predicted = s > threshold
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
        "threshold": threshold,
        "score_direction": "higher_is_more_anomalous",
        "decision_rule": "predicted anomaly iff anomaly_score > threshold (strict)",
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


def calibrate_threshold(
    scores_normal: Sequence[float] | np.ndarray,
    scores_anomalous: Sequence[float] | np.ndarray,
    *,
    target_fpr: float = DEFAULT_TARGET_FPR,
) -> dict[str, Any]:
    """Calibrate a strict ``score > threshold`` decision threshold on validation.

    Policy ``maximize_validation_f1_subject_to_fpr_budget``: among candidate
    thresholds with empirical validation FPR <= ``target_fpr``, choose the one
    maximizing validation F1. Ties prefer lower FPR, then higher recall, then
    higher threshold. Thresholds are unique observed scores (the decision set
    only changes at observed score values because the comparison is strict).
    """
    if not 0.0 < float(target_fpr) < 1.0:
        raise ValueError("target_fpr 0 ile 1 arasında olmalıdır (0 ve 1 hariç).")
    sn = np.asarray(scores_normal, dtype=np.float64)
    sa = np.asarray(scores_anomalous, dtype=np.float64)
    if sn.ndim != 1 or sa.ndim != 1 or len(sn) == 0 or len(sa) == 0:
        raise ValueError("Doğrulama normal ve anomali skorları boş olamaz.")
    if not (np.isfinite(sn).all() and np.isfinite(sa).all()):
        raise ValueError("Doğrulama skorları sonlu olmalıdır.")

    sn_sorted = np.sort(sn)
    sa_sorted = np.sort(sa)
    candidates = np.unique(np.concatenate([sn, sa]))
    n_normal = len(sn)
    n_anomaly = len(sa)

    best_key: tuple[float, float, float, float] | None = None
    best_row: dict[str, Any] | None = None

    for threshold in candidates:
        threshold_float = float(threshold)
        fp = n_normal - int(np.searchsorted(sn_sorted, threshold_float, side="right"))
        fpr = fp / n_normal
        if fpr > float(target_fpr) + 1e-12:
            continue
        tp = n_anomaly - int(np.searchsorted(sa_sorted, threshold_float, side="right"))
        fn = n_anomaly - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        key = (f1, -fpr, recall, threshold_float)
        if best_key is None or key > best_key:
            best_key = key
            best_row = {
                "threshold": threshold_float,
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "precision": float(precision),
                "recall": float(recall),
                "fpr": float(fpr),
                "f1_score": float(f1),
            }

    if best_row is None:
        # Unreachable for target_fpr in (0, 1): threshold = max(normal) gives FPR 0.
        fallback = float(np.max(sn))
        best_row = {
            "threshold": fallback,
            "tp": 0,
            "fp": 0,
            "fn": n_anomaly,
            "precision": 0.0,
            "recall": 0.0,
            "fpr": 0.0,
            "f1_score": 0.0,
        }

    return {
        "policy": THRESHOLD_POLICY,
        "target_fpr": float(target_fpr),
        "threshold": float(best_row["threshold"]),
        "decision_rule": "anomaly iff score > threshold (strict)",
        "validation_normal_rows": int(n_normal),
        "validation_anomalous_rows": int(n_anomaly),
        "validation_tp": int(best_row["tp"]),
        "validation_fp": int(best_row["fp"]),
        "validation_fn": int(best_row["fn"]),
        "validation_tn": int(n_normal - best_row["fp"]),
        "validation_precision": float(best_row["precision"]),
        "validation_recall": float(best_row["recall"]),
        "validation_fpr": float(best_row["fpr"]),
        "validation_f1_score": float(best_row["f1_score"]),
        "candidates_considered": int(len(candidates)),
    }


def _build_candidate_pipeline(
    *,
    n_estimators: int,
    max_samples: str | float,
    max_features: float,
    seed: int,
    n_jobs: int,
    contamination: str | float = "auto",
    scale_numeric: bool = False,
    profile: str = CORE_PROFILE,
) -> Pipeline:
    preprocessor = build_preprocessor(profile, scale_numeric=scale_numeric)
    model = IsolationForest(
        n_estimators=int(n_estimators),
        max_samples=max_samples,
        max_features=float(max_features),
        contamination=contamination,
        bootstrap=False,
        random_state=int(seed),
        n_jobs=n_jobs,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def run_hyperparameter_search(
    X_train: pd.DataFrame,
    X_val_normal: pd.DataFrame,
    X_val_anomalous: pd.DataFrame,
    *,
    profile: str = CORE_PROFILE,
    seed: int = DEFAULT_SEED,
    target_fpr: float = DEFAULT_TARGET_FPR,
    grid: Mapping[str, Sequence[Any]] | None = None,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Evaluate the hyperparameter grid on validation and return the selection."""
    active_grid = {key: list(values) for key, values in (grid or DEFAULT_GRID).items()}
    required_keys = {"n_estimators", "max_samples", "max_features"}
    if set(active_grid) != required_keys:
        raise ValueError(
            "Hiperparametre ızgarası n_estimators, max_samples ve max_features içermelidir."
        )
    if (
        not active_grid["n_estimators"]
        or not active_grid["max_samples"]
        or not active_grid["max_features"]
    ):
        raise ValueError("Hiperparametre ızgarası boş olamaz.")

    y_val = np.concatenate(
        [np.zeros(len(X_val_normal), dtype=np.int64), np.ones(len(X_val_anomalous), dtype=np.int64)]
    )
    candidates: list[dict[str, Any]] = []
    best_key: tuple[float, float] | None = None
    best_index: int | None = None
    best_pipeline: Pipeline | None = None
    best_scores: dict[str, np.ndarray] | None = None
    best_candidate: dict[str, Any] | None = None
    search_started = time.perf_counter()

    for n_estimators in active_grid["n_estimators"]:
        for max_samples in active_grid["max_samples"]:
            for max_features in active_grid["max_features"]:
                fit_started = time.perf_counter()
                pipeline = _build_candidate_pipeline(
                    n_estimators=int(n_estimators),
                    max_samples=max_samples,
                    max_features=float(max_features),
                    seed=seed,
                    n_jobs=n_jobs,
                    contamination="auto",
                    profile=profile,
                )
                pipeline.fit(X_train)
                fit_seconds = time.perf_counter() - fit_started

                scores_normal = compute_anomaly_scores(pipeline, X_val_normal)
                scores_anomalous = compute_anomaly_scores(pipeline, X_val_anomalous)
                calibration = calibrate_threshold(
                    scores_normal, scores_anomalous, target_fpr=target_fpr
                )
                metrics = compute_binary_metrics(
                    y_val,
                    np.concatenate([scores_normal, scores_anomalous]),
                    calibration["threshold"],
                )
                candidate = {
                    "candidate_index": len(candidates),
                    "hyperparameters": {
                        "n_estimators": int(n_estimators),
                        "max_samples": max_samples
                        if isinstance(max_samples, str)
                        else float(max_samples),
                        "max_features": float(max_features),
                        "contamination": "auto",
                        "bootstrap": False,
                        "random_state": int(seed),
                    },
                    "fit_seconds": round(float(fit_seconds), 4),
                    "threshold": calibration["threshold"],
                    "threshold_calibration": calibration,
                    "validation_metrics": metrics,
                }
                candidates.append(candidate)

                pr_auc = metrics["pr_auc"]
                roc_auc = metrics["roc_auc"]
                key = (
                    float(pr_auc) if pr_auc is not None else float("-inf"),
                    float(roc_auc) if roc_auc is not None else float("-inf"),
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best_index = candidate["candidate_index"]
                    best_pipeline = pipeline
                    best_scores = {"normal": scores_normal, "anomalous": scores_anomalous}
                    best_candidate = candidate

    if best_pipeline is None or best_index is None or best_scores is None or best_candidate is None:
        raise RuntimeError("Hiperparametre araması hiçbir aday üretemedi.")

    return {
        "profile": profile,
        "grid": active_grid,
        "target_fpr": float(target_fpr),
        "selection_metric": SELECTION_METRIC,
        "threshold_policy": THRESHOLD_POLICY,
        "candidates_evaluated": len(candidates),
        "total_search_seconds": round(float(time.perf_counter() - search_started), 4),
        "candidates": candidates,
        "best_candidate_index": int(best_index),
        "best_candidate": best_candidate,
        "best_pipeline": best_pipeline,
        "best_scores": best_scores,
        "y_val": y_val,
    }


def _contamination_sensitivity(
    *,
    selected_pipeline: Pipeline,
    selected_scores: Mapping[str, np.ndarray],
    X_train: pd.DataFrame,
    X_val_normal: pd.DataFrame,
    X_val_anomalous: pd.DataFrame,
    profile: str,
    seed: int,
    n_jobs: int,
) -> list[dict[str, Any]]:
    """Show that contamination only moves scikit-learn's built-in offset/threshold."""
    model_params = selected_pipeline.named_steps["model"].get_params()
    structural = {
        "n_estimators": int(model_params["n_estimators"]),
        "max_samples": model_params["max_samples"],
        "max_features": float(model_params["max_features"]),
    }
    preprocessor = selected_pipeline.named_steps["preprocessor"]
    X_train_pre = preprocessor.transform(X_train)
    X_val_normal_pre = preprocessor.transform(X_val_normal)
    X_val_anomalous_pre = preprocessor.transform(X_val_anomalous)
    y_val = np.concatenate(
        [np.zeros(len(X_val_normal), dtype=np.int64), np.ones(len(X_val_anomalous), dtype=np.int64)]
    )
    reference = np.concatenate([selected_scores["normal"], selected_scores["anomalous"]])

    entries: list[dict[str, Any]] = []
    for contamination in CONTAMINATION_CANDIDATES:
        model = IsolationForest(
            n_estimators=structural["n_estimators"],
            max_samples=structural["max_samples"],
            max_features=structural["max_features"],
            contamination=contamination,
            bootstrap=False,
            random_state=int(seed),
            n_jobs=n_jobs,
        )
        model.fit(X_train_pre)
        scores_normal = -np.asarray(model.score_samples(X_val_normal_pre), dtype=np.float64)
        scores_anomalous = -np.asarray(model.score_samples(X_val_anomalous_pre), dtype=np.float64)
        scores = np.concatenate([scores_normal, scores_anomalous])
        max_diff = float(np.max(np.abs(scores - reference))) if len(scores) else 0.0
        builtin_threshold = -float(model.offset_)
        metrics = compute_binary_metrics(y_val, scores, builtin_threshold)
        entries.append(
            {
                "contamination": contamination,
                "builtin_offset": float(model.offset_),
                "builtin_threshold": builtin_threshold,
                "max_abs_score_diff_vs_selected": max_diff,
                "note": (
                    "contamination only changes scikit-learn's offset_ (built-in threshold); "
                    "tree structure and anomaly scores are unchanged"
                ),
                "validation_metrics_at_builtin_threshold": metrics,
            }
        )
    return entries


def _scaling_check(
    *,
    selected_pipeline: Pipeline,
    selected_scores: Mapping[str, np.ndarray],
    X_train: pd.DataFrame,
    X_val_normal: pd.DataFrame,
    X_val_anomalous: pd.DataFrame,
    profile: str,
    seed: int,
    n_jobs: int,
) -> dict[str, Any]:
    """Fit an identical model with StandardScaler and compare validation scores."""
    model_params = selected_pipeline.named_steps["model"].get_params()
    scaled_pipeline = _build_candidate_pipeline(
        n_estimators=int(model_params["n_estimators"]),
        max_samples=model_params["max_samples"],
        max_features=float(model_params["max_features"]),
        seed=seed,
        n_jobs=n_jobs,
        contamination="auto",
        scale_numeric=True,
        profile=profile,
    )
    started = time.perf_counter()
    scaled_pipeline.fit(X_train)
    fit_seconds = time.perf_counter() - started
    scaled_normal = compute_anomaly_scores(scaled_pipeline, X_val_normal)
    scaled_anomalous = compute_anomaly_scores(scaled_pipeline, X_val_anomalous)
    scaled_scores = np.concatenate([scaled_normal, scaled_anomalous])
    reference = np.concatenate([selected_scores["normal"], selected_scores["anomalous"]])
    abs_diff = np.abs(scaled_scores - reference)
    max_abs_diff = float(np.max(abs_diff)) if len(abs_diff) else 0.0
    return {
        "production_uses_numeric_scaling": False,
        "explanation": (
            "Isolation Forest splits on per-feature thresholds and is invariant to monotone "
            "scaling; an otherwise identical StandardScaler pipeline is fit only to verify this "
            "empirically on validation scores."
        ),
        "standard_scaler_fit_seconds": round(float(fit_seconds), 4),
        "max_abs_score_difference": max_abs_diff,
        "mean_abs_score_difference": float(np.mean(abs_diff)) if len(abs_diff) else 0.0,
        "scores_equal_within_1e-12": bool(max_abs_diff <= 1e-12),
    }


def _library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def _save_model_artifact(
    *,
    bundle: Mapping[str, Any],
    models_dir: Path,
    artifact_filename: str,
) -> tuple[Path, dict[str, Any]]:
    """Atomically write the Joblib artifact and return its path and integrity info."""
    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = models_dir / artifact_filename
    tmp_path = artifact_path.with_suffix(artifact_path.suffix + ".tmp")
    joblib.dump(dict(bundle), tmp_path, compress=3)
    digest = sha256_file(tmp_path)
    size_bytes = int(tmp_path.stat().st_size)
    tmp_path.replace(artifact_path)
    artifact_info = {
        "file": artifact_filename,
        "sha256": digest,
        "size_bytes": size_bytes,
        "compression": "joblib compress=3",
    }
    return artifact_path, artifact_info


def train_core_model(
    *,
    raw_dir: str | Path = REPO_ROOT / "data" / "raw",
    models_dir: str | Path = REPO_ROOT / "models",
    metrics_dir: str | Path = REPO_ROOT / "reports" / "metrics",
    seed: int = DEFAULT_SEED,
    target_fpr: float = DEFAULT_TARGET_FPR,
    n_jobs: int = -1,
    run_checks: bool = True,
    grid: Mapping[str, Sequence[Any]] | None = None,
) -> dict[str, Any]:
    """Train, calibrate, persist and report the primary ``core-http-v1`` model."""
    raw_path = Path(raw_dir)
    models_path = Path(models_dir)
    metrics_path = Path(metrics_dir)
    total_started = time.perf_counter()

    load_started = time.perf_counter()
    frame = load_csic_dataset(raw_path)
    split_started = time.perf_counter()
    splits = split_csic_dataset(frame, seed=seed)
    split_seconds = time.perf_counter() - split_started
    feature_started = time.perf_counter()
    X_train = extract_feature_frame(splits.train, profile=CORE_PROFILE)
    X_val_normal = extract_feature_frame(splits.validation_normal, profile=CORE_PROFILE)
    X_val_anomalous = extract_feature_frame(splits.validation_anomalous, profile=CORE_PROFILE)
    feature_seconds = time.perf_counter() - feature_started
    load_seconds = split_started - load_started

    split_audit = splits.audit
    validation_normal_rows = int(len(splits.validation_normal))
    validation_anomalous_rows = int(len(splits.validation_anomalous))
    training_rows = int(len(splits.train))
    # Release raw/split frames before the grid search; test partitions were never extracted.
    del splits, frame

    search = run_hyperparameter_search(
        X_train,
        X_val_normal,
        X_val_anomalous,
        profile=CORE_PROFILE,
        seed=seed,
        target_fpr=target_fpr,
        grid=DEFAULT_GRID if grid is None else grid,
        n_jobs=n_jobs,
    )
    best_pipeline: Pipeline = search["best_pipeline"]
    best_candidate: dict[str, Any] = search["best_candidate"]
    best_scores: dict[str, np.ndarray] = search["best_scores"]
    best_metrics = best_candidate["validation_metrics"]
    calibration = best_candidate["threshold_calibration"]
    threshold = float(best_candidate["threshold"])
    best_params = best_pipeline.named_steps["model"].get_params()

    scaling_result: dict[str, Any] | None = None
    contamination_result: list[dict[str, Any]] | None = None
    if run_checks:
        scaling_result = _scaling_check(
            selected_pipeline=best_pipeline,
            selected_scores=best_scores,
            X_train=X_train,
            X_val_normal=X_val_normal,
            X_val_anomalous=X_val_anomalous,
            profile=CORE_PROFILE,
            seed=seed,
            n_jobs=n_jobs,
        )
        contamination_result = _contamination_sensitivity(
            selected_pipeline=best_pipeline,
            selected_scores=best_scores,
            X_train=X_train,
            X_val_normal=X_val_normal,
            X_val_anomalous=X_val_anomalous,
            profile=CORE_PROFILE,
            seed=seed,
            n_jobs=n_jobs,
        )

    trained_at_utc = datetime.now(UTC).isoformat(timespec="seconds")
    feature_columns = list(feature_columns_for_profile(CORE_PROFILE))
    numeric_features = list(numeric_features_for_profile(CORE_PROFILE))
    categorical_features = ["method"]
    preprocessor_names = preprocessor_feature_names(best_pipeline.named_steps["preprocessor"])
    checksums = dataset_file_checksums(raw_path)

    bundle: dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "model_version": CORE_MODEL_VERSION,
        "profile": CORE_PROFILE,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_columns": feature_columns,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "preprocessor_output_features": preprocessor_names,
        "pipeline": best_pipeline,
        "threshold": threshold,
        "threshold_direction": "greater_than",
        "score_definition": SCORE_DEFINITION,
        "threshold_calibration": calibration,
        "hyperparameters": {
            "n_estimators": int(best_params["n_estimators"]),
            "max_samples": (
                best_params["max_samples"]
                if isinstance(best_params["max_samples"], str)
                else float(best_params["max_samples"])
            ),
            "max_features": float(best_params["max_features"]),
            "contamination": "auto",
            "bootstrap": False,
            "random_state": int(seed),
        },
        "random_seed": int(seed),
        "training_rows": training_rows,
        "trained_at_utc": trained_at_utc,
        "dataset_checksums": checksums,
    }

    validation_results_payload = {
        "generated_at_utc": trained_at_utc,
        "model_version": CORE_MODEL_VERSION,
        "profile": CORE_PROFILE,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "split_seed": int(seed),
        "random_state": int(seed),
        "target_fpr": float(target_fpr),
        "threshold_policy": THRESHOLD_POLICY,
        "selection_metric": SELECTION_METRIC,
        "grid": search["grid"],
        "candidates_evaluated": int(search["candidates_evaluated"]),
        "total_search_seconds": float(search["total_search_seconds"]),
        "best_candidate_index": int(search["best_candidate_index"]),
        "best_hyperparameters": best_candidate["hyperparameters"],
        "best_threshold": threshold,
        "best_threshold_calibration": calibration,
        "best_validation_metrics": best_metrics,
        "candidates": search["candidates"],
    }

    metadata: dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "model_version": CORE_MODEL_VERSION,
        "profile": CORE_PROFILE,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "model_family": "IsolationForest",
        "trained_at_utc": trained_at_utc,
        "score_definition": SCORE_DEFINITION,
        "threshold_direction": "greater_than",
        "threshold": threshold,
        "threshold_calibration": calibration,
        "hyperparameters": bundle["hyperparameters"],
        "hyperparameter_selection": {
            "selection_metric": SELECTION_METRIC,
            "threshold_policy": THRESHOLD_POLICY,
            "target_fpr": float(target_fpr),
            "grid": search["grid"],
            "candidates_evaluated": int(search["candidates_evaluated"]),
            "best_candidate_index": int(search["best_candidate_index"]),
            "best_hyperparameters": best_candidate["hyperparameters"],
            "best_candidate_validation_metrics": best_metrics,
        },
        "training": {
            "training_rows": training_rows,
            "training_normal_rows": training_rows,
            "training_anomalous_rows": 0,
            "validation_normal_rows": validation_normal_rows,
            "validation_anomalous_rows": validation_anomalous_rows,
            "random_seed": int(seed),
            "split_seed": int(seed),
            "numeric_scaling": False,
            "load_seconds": round(float(load_seconds), 4),
            "split_seconds": round(float(split_seconds), 4),
            "feature_extraction_seconds": round(float(feature_seconds), 4),
            "hyperparameter_search_seconds": float(search["total_search_seconds"]),
            "total_training_seconds": round(float(time.perf_counter() - total_started), 4),
        },
        "dataset": {
            "name": "HTTP Dataset CSIC 2010",
            "raw_files": checksums,
            "audit_path": "reports/metrics/dataset_audit.json",
            "split_statistics_path": "reports/metrics/split_statistics.json",
            "split_strategy": split_audit["strategy"],
            "split_counts": split_audit["counts"],
            "split_duplicate_checks": split_audit["duplicate_checks"],
            "test_partitions_used_during_training": False,
        },
        "feature_columns": feature_columns,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "preprocessor_output_features": preprocessor_names,
        "validation_metrics": best_metrics,
        "scaling_check": scaling_result,
        "contamination_sensitivity": contamination_result,
        "training_environment": _library_versions(),
        "known_limitations": KNOWN_LIMITATIONS,
        "references": REFERENCES,
    }

    artifact_path, artifact_info = _save_model_artifact(
        bundle=bundle,
        models_dir=models_path,
        artifact_filename=CORE_ARTIFACT_FILENAME,
    )
    metadata_path = models_path / CORE_METADATA_FILENAME
    metadata["artifact"] = artifact_info
    metadata["reports"] = {
        "validation_results_json": "reports/metrics/validation_results.json",
        "validation_results_csv": "reports/metrics/validation_results.csv",
        "dataset_audit_json": "reports/metrics/dataset_audit.json",
        "split_statistics_json": "reports/metrics/split_statistics.json",
    }
    _atomic_write_json(metadata_path, metadata)

    _atomic_write_json(metrics_path / "validation_results.json", validation_results_payload)
    # Flattened validation candidates CSV for tables / figures.
    csv_rows: list[dict[str, Any]] = []
    for candidate in search["candidates"]:
        params = candidate["hyperparameters"]
        metrics = candidate["validation_metrics"]
        calib = candidate["threshold_calibration"]
        csv_rows.append(
            {
                "candidate_index": candidate["candidate_index"],
                "n_estimators": params["n_estimators"],
                "max_samples": params["max_samples"],
                "max_features": params["max_features"],
                "contamination": params["contamination"],
                "threshold": candidate["threshold"],
                "target_fpr": calib["target_fpr"],
                "validation_fpr": calib["validation_fpr"],
                "validation_precision": metrics["precision"],
                "validation_recall": metrics["recall"],
                "validation_f1_score": metrics["f1_score"],
                "validation_accuracy": metrics["accuracy"],
                "validation_roc_auc": metrics["roc_auc"],
                "validation_pr_auc": metrics["pr_auc"],
                "validation_balanced_accuracy": metrics["balanced_accuracy"],
                "validation_tp": metrics["tp"],
                "validation_tn": metrics["tn"],
                "validation_fp": metrics["fp"],
                "validation_fn": metrics["fn"],
                "fit_seconds": candidate["fit_seconds"],
                "selected": candidate["candidate_index"] == search["best_candidate_index"],
            }
        )
    pd.DataFrame(csv_rows).to_csv(
        metrics_path / "validation_results.csv", index=False, lineterminator="\n"
    )
    _atomic_write_json(metrics_path / "split_statistics.json", split_audit)

    return {
        "artifact_path": str(artifact_path),
        "metadata_path": str(metadata_path),
        "metadata": metadata,
        "validation_results": validation_results_payload,
    }


def _format_console_summary(result: Mapping[str, Any]) -> list[str]:
    metadata = result["metadata"]
    threshold = metadata["threshold"]
    metrics = metadata["validation_metrics"]
    params = metadata["hyperparameters"]
    calibration = metadata["threshold_calibration"]
    env = metadata["training_environment"]
    lines = [
        "Birincil Isolation Forest modeli (core-http-v1) eğitildi.",
        f"  Eğitim kaydı              : {metadata['training']['training_rows']:,}",
        f"  Doğrulama normal/anormal  : {metadata['training']['validation_normal_rows']:,} / "
        f"{metadata['training']['validation_anomalous_rows']:,}",
        f"  Seçilen hiperparametreler : n_estimators={params['n_estimators']}, "
        f"max_samples={params['max_samples']}, max_features={params['max_features']}, "
        f"contamination={params['contamination']}",
        f"  Kalibre eşik              : {threshold:.6f} "
        f"(hedef FPR <= {calibration['target_fpr']:.2f}, gerçekleşen doğrulama FPR="
        f"{calibration['validation_fpr']:.4f})",
        f"  Doğrulama metrikleri      : precision={metrics['precision']:.4f}, "
        f"recall={metrics['recall']:.4f}, F1={metrics['f1_score']:.4f}, "
        f"ROC-AUC={metrics['roc_auc']:.4f}, PR-AUC={metrics['pr_auc']:.4f}",
        f"  Artefakt                  : {result['artifact_path']}",
        f"  Metadata                  : {result['metadata_path']}",
        f"  Kütüphaneler              : scikit-learn {env['scikit-learn']}, numpy {env['numpy']}, "
        f"pandas {env['pandas']}",
    ]
    return lines


def _configure_stdout() -> None:
    """Make Turkish console output safe on Windows code pages and capture streams."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(
        description="CSIC 2010 Isolation Forest eğitimi ve doğrulama tabanlı eşik kalibrasyonu"
    )
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--metrics-dir", type=Path, default=REPO_ROOT / "reports" / "metrics")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--target-fpr", type=float, default=DEFAULT_TARGET_FPR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--skip-checks",
        action="store_true",
        help="Ölçekleme ve contamination doğrulama deneylerini atla",
    )
    parser.add_argument(
        "--include-behavioral",
        action="store_true",
        help="Sentetik davranışsal (behavioral-v1) modelini de eğit ve kaydet",
    )
    args = parser.parse_args(argv)

    try:
        result = train_core_model(
            raw_dir=args.raw_dir,
            models_dir=args.models_dir,
            metrics_dir=args.metrics_dir,
            seed=args.seed,
            target_fpr=args.target_fpr,
            n_jobs=args.n_jobs,
            run_checks=not args.skip_checks,
        )
    except Exception as exc:  # noqa: BLE001 - CLI reports a clean Turkish error
        print(f"[HATA] Model eğitimi başarısız: {exc}")
        return 1

    for line in _format_console_summary(result):
        print(line)

    if args.include_behavioral:
        try:
            from src.behavioral_data import (  # local import avoids cycles at module import
                train_behavioral_model,
            )
        except ImportError as exc:
            print(f"[HATA] Davranışsal model modülü bulunamadı: {exc}")
            return 1
        try:
            behavioral_result = train_behavioral_model(
                models_dir=args.models_dir,
                metrics_dir=args.metrics_dir,
                seed=args.seed,
                target_fpr=args.target_fpr,
                n_jobs=args.n_jobs,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[HATA] Davranışsal model eğitimi başarısız: {exc}")
            return 1
        print("\nTamamlayıcı sentetik davranışsal model (behavioral-v1) eğitildi.")
        print(f"  Artefakt : {behavioral_result['artifact_path']}")
        print(f"  Metadata : {behavioral_result['metadata_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
