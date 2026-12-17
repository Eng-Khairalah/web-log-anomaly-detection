"""Held-out CSIC 2010 evaluation, synthetic scenario evaluation and Turkish figures.

This module never fits or selects a model. It loads the frozen artifacts through
``src.predictor.Predictor`` (primary ``core-http-v1``, trained on real CSIC 2010)
and, optionally, ``src.predictor.BehavioralPredictor`` (supplementary
``behavioral-v1``, trained on synthetic local simulation data) and evaluates them
on partitions that were not used during training or model selection.

Output separation
-----------------
* ``reports/metrics/heldout_test_results.json`` (+ CSV files) contains ONLY real
  CSIC 2010 held-out test metrics for the primary model.
* ``reports/metrics/scenario_eval_results.json`` (+ CSV files) contains ONLY
  synthetic behavioral-v1 scenario metrics. Real and synthetic metrics are never
  merged or presented as a single performance number.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src.behavioral_data import BEHAVIORAL_FIXTURE_FILES, load_behavioral_jsonl
from src.dataset_loader import DatasetSplits, load_csic_dataset, split_csic_dataset
from src.feature_extractor import BEHAVIORAL_PROFILE, CORE_PROFILE
from src.predictor import BehavioralPredictor, Predictor
from src.train_model import _atomic_write_json, compute_binary_metrics, sha256_file

__all__ = [
    "BehavioralScenarioEvaluation",
    "CoreEvaluation",
    "build_method_breakdown",
    "build_sensitivity_analyses",
    "evaluate_behavioral_scenarios",
    "evaluate_core_model",
    "plot_behavioral_figures",
    "plot_core_figures",
    "plot_hyperparameter_search",
    "plot_validation_threshold",
    "run_evaluation",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"
DEFAULT_METRICS_DIR = REPO_ROOT / "reports" / "metrics"
DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "figures"

CATEGORY_LABELS_TR: dict[str, str] = {
    "normal": "Normal (Yanlış Pozitif)",
    "sql_injection": "SQL Enjeksiyonu",
    "xss": "XSS",
    "directory_scan": "Dizin Tarama",
}
HTTP_METHOD_ORDER = ("GET", "POST", "PUT")
SCORE_DECISION_RULE = "predicted anomaly iff anomaly_score > threshold (strict)"
PARITY_TOLERANCE = 1e-9

COLOR_NORMAL = "#2b8cbe"
COLOR_ANOMALY = "#d7301f"
COLOR_THRESHOLD = "#333333"
COLOR_MUTED = "#8c6bb1"
SCORE_QUANTILES = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class CoreEvaluation:
    """Real CSIC 2010 evaluation payload plus arrays needed for figures."""

    payload: dict[str, Any]
    y_test: np.ndarray
    test_scores: np.ndarray
    test_methods: np.ndarray
    normal_scores: np.ndarray
    anomalous_scores: np.ndarray
    roc_fpr: np.ndarray
    roc_tpr: np.ndarray
    roc_thresholds: np.ndarray
    pr_recall: np.ndarray
    pr_precision: np.ndarray
    validation_scores_normal: np.ndarray
    validation_scores_anomalous: np.ndarray


@dataclass
class BehavioralScenarioEvaluation:
    """Synthetic scenario payload plus decisions for figures."""

    payload: dict[str, Any]
    categories: np.ndarray
    labels: np.ndarray
    scores: np.ndarray
    decisions: np.ndarray


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def _frame_requests(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {"method": method, "url": url}
        for method, url in zip(frame["method"].astype(str), frame["url"].astype(str), strict=True)
    ]


def _unpack_predictions(
    results: Sequence[Mapping[str, Any]], *, threshold: float, profile: str
) -> tuple[np.ndarray, np.ndarray]:
    """Validate predictor output consistency and convert to score/decision arrays."""
    count = len(results)
    scores = np.empty(count, dtype=np.float64)
    decisions = np.empty(count, dtype=bool)
    for index, result in enumerate(results):
        if result["profile"] != profile:
            raise RuntimeError(
                f"Tahmin profili beklenen {profile!r} değil: {result['profile']!r} "
                f"(kayıt #{index})."
            )
        if float(result["threshold"]) != float(threshold):
            raise RuntimeError(f"Tahmin eşiği artefakt eşiğiyle uyuşmuyor (kayıt #{index}).")
        score = float(result["anomaly_score"])
        if not math.isfinite(score):
            raise RuntimeError(f"Sonlu olmayan anomali skoru üretildi (kayıt #{index}).")
        scores[index] = score
        decisions[index] = bool(result["is_anomaly"])
    expected = scores > float(threshold)
    if not np.array_equal(decisions, expected):
        raise RuntimeError("Tahmin kararı 'anomali_score > eşik' kuralıyla tutarsız.")
    return scores, decisions


def _score_frames(
    predictor: Predictor | BehavioralPredictor,
    normal_frame: pd.DataFrame | None = None,
    anomalous_frame: pd.DataFrame | None = None,
    *,
    requests: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, np.ndarray]:
    """Score one request list or a normal/anomalous frame pair through a Predictor."""
    if requests is not None:
        results = predictor.predict_batch(requests)
        scores, decisions = _unpack_predictions(
            results, threshold=predictor.threshold, profile=predictor.profile
        )
        return {"scores": scores, "decisions": decisions}
    if normal_frame is None or anomalous_frame is None:
        raise ValueError("Either requests or both normal_frame and anomalous_frame are required.")
    normal_results = predictor.predict_batch(_frame_requests(normal_frame))
    anomalous_results = predictor.predict_batch(_frame_requests(anomalous_frame))
    scores_normal, decisions_normal = _unpack_predictions(
        normal_results, threshold=predictor.threshold, profile=predictor.profile
    )
    scores_anomalous, decisions_anomalous = _unpack_predictions(
        anomalous_results, threshold=predictor.threshold, profile=predictor.profile
    )
    return {
        "normal_scores": scores_normal,
        "anomalous_scores": scores_anomalous,
        "normal_decisions": decisions_normal,
        "anomalous_decisions": decisions_anomalous,
    }


def _distribution_summary(scores: Sequence[float] | np.ndarray, threshold: float) -> dict[str, Any]:
    array = np.asarray(scores, dtype=np.float64)
    if array.ndim != 1 or len(array) == 0:
        raise ValueError("Dağılım özeti için boş olmayan 1-B skor dizisi gerekir.")
    if not np.isfinite(array).all():
        raise ValueError("Dağılım özeti için skorlar sonlu olmalıdır.")
    summary: dict[str, Any] = {
        "n": int(len(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "median": float(np.median(array)),
        "threshold": float(threshold),
        "count_above_threshold": int(np.sum(array > threshold)),
        "fraction_above_threshold": float(np.mean(array > threshold)),
        "quantiles": {
            f"q{int(round(quantile * 100)):02d}": float(np.quantile(array, quantile))
            for quantile in SCORE_QUANTILES
        },
    }
    return summary


def build_method_breakdown(
    methods: Sequence[str] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    """Compute per-HTTP-method detection and false-positive statistics.

    Undefined per-method ratios (for example FPR when a method has no normal
    records in the subset) are reported as ``None`` and flagged with explicit
    ``n_normal`` / ``n_anomalous`` counts.
    """
    method_array = np.asarray([str(method) for method in methods])
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not (len(method_array) == len(y) == len(s)) or len(y) == 0:
        raise ValueError("Metot, etiket ve skor dizileri aynı uzunlukta ve boş olmamalıdır.")
    threshold = float(threshold)
    present = sorted(
        set(method_array.tolist()),
        key=lambda name: (
            HTTP_METHOD_ORDER.index(name) if name in HTTP_METHOD_ORDER else len(HTTP_METHOD_ORDER),
            name,
        ),
    )
    rows: list[dict[str, Any]] = []
    for method in present:
        mask = method_array == method
        ym = y[mask]
        sm = s[mask]
        n_normal = int(np.sum(ym == 0))
        n_anomalous = int(np.sum(ym == 1))
        flagged = sm > threshold
        tp = int(np.sum(flagged & (ym == 1)))
        fp = int(np.sum(flagged & (ym == 0)))
        fn = int(np.sum(~flagged & (ym == 1)))
        tn = int(np.sum(~flagged & (ym == 0)))
        metrics = compute_binary_metrics(ym, sm, threshold)
        precision: float | None = tp / (tp + fp) if (tp + fp) > 0 else None
        recall: float | None = tp / n_anomalous if n_anomalous > 0 else None
        fpr: float | None = fp / n_normal if n_normal > 0 else None
        specificity: float | None = tn / n_normal if n_normal > 0 else None
        f1: float | None = (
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
                "fn": fn,
                "tn": tn,
                "anomaly_recall": recall,
                "normal_fpr": fpr,
                "specificity": specificity,
                "precision": precision,
                "f1_score": f1,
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
            }
        )
    return rows


def build_sensitivity_analyses(
    *,
    normal_frame: pd.DataFrame,
    normal_scores: Sequence[float] | np.ndarray,
    anomalous_frame: pd.DataFrame,
    anomalous_scores: Sequence[float] | np.ndarray,
    threshold: float,
    train_fingerprints: set[str],
    train_and_validation_fingerprints: set[str],
) -> dict[str, Any]:
    """Evaluate fixed-threshold metrics excluding test-normal train/validation overlaps.

    All anomalous records are always retained. Only held-out normal records whose
    request fingerprint was already present in the training partition (or in
    training plus validation-normal) are excluded, as a leakage sensitivity check
    on top of the untouched official test evaluation.
    """
    sn = np.asarray(normal_scores, dtype=np.float64)
    sa = np.asarray(anomalous_scores, dtype=np.float64)
    if len(normal_frame) != len(sn) or len(anomalous_frame) != len(sa):
        raise ValueError("Normal/anormal çerçeve ve skor uzunlukları uyuşmuyor.")
    if "request_fingerprint" not in normal_frame.columns:
        raise ValueError("normal_frame 'request_fingerprint' sütunu içermelidir.")
    normal_fps = normal_frame["request_fingerprint"].astype(str).reset_index(drop=True)
    threshold = float(threshold)

    variants_spec: list[tuple[str, np.ndarray]] = [
        ("official_test_retained_all", np.ones(len(sn), dtype=bool)),
        (
            "exclude_train_overlap_test_normal",
            ~normal_fps.isin(train_fingerprints).to_numpy(),
        ),
        (
            "exclude_train_and_validation_normal_overlap",
            ~normal_fps.isin(train_and_validation_fingerprints).to_numpy(),
        ),
    ]

    analyses: dict[str, Any] = {}
    baseline_metrics: dict[str, Any] | None = None
    for name, keep_mask in variants_spec:
        kept_normal_scores = sn[keep_mask]
        y = np.concatenate(
            [
                np.zeros(len(kept_normal_scores), dtype=np.int64),
                np.ones(len(sa), dtype=np.int64),
            ]
        )
        scores = np.concatenate([kept_normal_scores, sa])
        metrics = compute_binary_metrics(y, scores, threshold)
        entry: dict[str, Any] = {
            "excluded_normal_records": int(np.sum(~keep_mask)),
            "retained_normal_records": int(np.sum(keep_mask)),
            "retained_anomalous_records": int(len(sa)),
            "threshold": threshold,
            "decision_rule": SCORE_DECISION_RULE,
            "metrics": metrics,
        }
        if baseline_metrics is None:
            baseline_metrics = metrics
        else:
            entry["delta_vs_official"] = {
                "fpr": float(metrics["fpr"] - baseline_metrics["fpr"]),
                "precision": float(metrics["precision"] - baseline_metrics["precision"]),
                "f1_score": float(metrics["f1_score"] - baseline_metrics["f1_score"]),
                "accuracy": float(metrics["accuracy"] - baseline_metrics["accuracy"]),
                "specificity": float(metrics["specificity"] - baseline_metrics["specificity"]),
                "recall": float(metrics["recall"] - baseline_metrics["recall"]),
            }
        analyses[name] = entry
    return analyses


def _validation_parity_check(
    recomputed: Mapping[str, Any], stored: Mapping[str, Any]
) -> dict[str, Any]:
    integer_keys = [
        "n_samples",
        "n_actual_anomalies",
        "n_actual_normals",
        "tp",
        "tn",
        "fp",
        "fn",
    ]
    float_keys = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "fpr",
        "fnr",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
    ]
    integer_matches: dict[str, bool] = {}
    float_differences: dict[str, float | None] = {}
    passed = True
    for key in integer_keys:
        matched = int(recomputed[key]) == int(stored[key])
        integer_matches[key] = matched
        passed = passed and matched
    for key in float_keys:
        left = recomputed.get(key)
        right = stored.get(key)
        if left is None or right is None:
            matched = left is None and right is None
            float_differences[key] = 0.0 if matched else None
        else:
            difference = abs(float(left) - float(right))
            float_differences[key] = difference
            matched = difference <= PARITY_TOLERANCE
        passed = passed and matched
    max_diff = max(
        (value for value in float_differences.values() if value is not None), default=0.0
    )
    return {
        "passed": bool(passed),
        "integer_matches": integer_matches,
        "float_abs_differences": float_differences,
        "max_float_abs_difference": float(max_diff),
        "tolerance": PARITY_TOLERANCE,
        "note": (
            "Doğrulama bölümü Predictor API'siyle yeniden skorlandı ve metadata'daki "
            "eğitim-zamanı doğrulama metrikleriyle karşılaştırıldı (eğitim/çıkarım tutarlılığı)."
        ),
    }


# ---------------------------------------------------------------------------
# Core CSIC 2010 evaluation
# ---------------------------------------------------------------------------


def evaluate_core_model(
    predictor: Predictor,
    splits: DatasetSplits,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> CoreEvaluation:
    """Evaluate the frozen primary model on validation (parity) and held-out test."""
    if predictor.profile != CORE_PROFILE:
        raise ValueError(f"Birincil değerlendirme {CORE_PROFILE!r} profili bekler.")
    active_metadata: Mapping[str, Any] = predictor.metadata if metadata is None else metadata
    if active_metadata.get("profile") != CORE_PROFILE:
        raise ValueError("Metadata profili core-http-v1 değil.")
    threshold = float(predictor.threshold)
    if not math.isclose(threshold, float(active_metadata["threshold"]), rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError("Predictor eşiği metadata eşiğiyle uyuşmuyor.")
    if active_metadata.get("dataset", {}).get("test_partitions_used_during_training") is not False:
        raise RuntimeError(
            "Metadata test bölümlerinin eğitimde kullanılmadığını doğrulamıyor; değerlendirme "
            "durduruldu."
        )

    # 1) Validation re-scoring (integrity/parity check; not model selection).
    validation = _score_frames(predictor, splits.validation_normal, splits.validation_anomalous)
    y_val = np.concatenate(
        [
            np.zeros(len(validation["normal_scores"]), dtype=np.int64),
            np.ones(len(validation["anomalous_scores"]), dtype=np.int64),
        ]
    )
    scores_val = np.concatenate([validation["normal_scores"], validation["anomalous_scores"]])
    validation_metrics = compute_binary_metrics(y_val, scores_val, threshold)
    stored_validation_metrics = active_metadata.get("validation_metrics")
    if not isinstance(stored_validation_metrics, Mapping):
        raise RuntimeError("Model metadata doğrulama metriklerini içermiyor.")
    parity = _validation_parity_check(validation_metrics, stored_validation_metrics)
    if not parity["passed"]:
        raise RuntimeError(
            "Doğrulama parity kontrolü başarısız: Predictor skorları metadata doğrulama "
            "metrikleriyle uyuşmuyor."
        )
    val_methods = np.concatenate(
        [
            splits.validation_normal["method"].astype(str).to_numpy(),
            splits.validation_anomalous["method"].astype(str).to_numpy(),
        ]
    )
    validation_by_method = build_method_breakdown(val_methods, y_val, scores_val, threshold)

    # 2) Held-out test evaluation (frozen threshold, no further fitting).
    test = _score_frames(predictor, splits.test_normal, splits.test_anomalous)
    y_test = np.concatenate(
        [
            np.zeros(len(test["normal_scores"]), dtype=np.int64),
            np.ones(len(test["anomalous_scores"]), dtype=np.int64),
        ]
    )
    test_scores = np.concatenate([test["normal_scores"], test["anomalous_scores"]])
    test_methods = np.concatenate(
        [
            splits.test_normal["method"].astype(str).to_numpy(),
            splits.test_anomalous["method"].astype(str).to_numpy(),
        ]
    )
    test_metrics = compute_binary_metrics(y_test, test_scores, threshold)
    test_by_method = build_method_breakdown(test_methods, y_test, test_scores, threshold)

    train_fps = set(splits.train["request_fingerprint"].astype(str))
    validation_fps = set(splits.validation_normal["request_fingerprint"].astype(str))
    sensitivity = build_sensitivity_analyses(
        normal_frame=splits.test_normal.reset_index(drop=True),
        normal_scores=test["normal_scores"],
        anomalous_frame=splits.test_anomalous.reset_index(drop=True),
        anomalous_scores=test["anomalous_scores"],
        threshold=threshold,
        train_fingerprints=train_fps,
        train_and_validation_fingerprints=train_fps | validation_fps,
    )

    roc_fpr, roc_tpr, roc_thresholds = roc_curve(y_test, test_scores)
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, test_scores)

    split_counts = {
        "train_normal": int(len(splits.train)),
        "validation_normal": int(len(splits.validation_normal)),
        "validation_anomalous": int(len(splits.validation_anomalous)),
        "test_normal": int(len(splits.test_normal)),
        "test_anomalous": int(len(splits.test_anomalous)),
    }
    test_prevalence = float(np.mean(y_test == 1))
    interpretation_notes = [
        (
            "Birincil model (core-http-v1) yalnızca HTTP metodu ve normalize edilmiş URL'den "
            "çıkarılan 15 özelliği kullanır; gövde, durum kodu, IP, zaman damgası ve istek hızı "
            "CSIC 2010'da yoktur ve modele verilmez."
        ),
        (
            "POST/PUT anomali isteklerinin yükü büyük ölçüde gövdede taşındığından bu metotlarda "
            "duyarlılık URL tabanlı özelliklerin sınırı nedeniyle düşüktür; sonuçlar bu sınırlamayı "
            "gizlemeden raporlanır."
        ),
        (
            "Resmi test normal dosyası eğitim normal istekleriyle doğal parmak izi örtüşmeleri "
            "içerir; resmi test bozulmadan değerlendirilmiş, ayrıca bu örtüşmeleri dışlayan "
            "duyarlılık analizleri sunulmuştur."
        ),
        (
            "Eşik doğrulama setinde kalibre edilmiş ve test değerlendirmesinde sabit tutulmuştur; "
            "ROC/PR eğrileri yalnızca sıralama kalitesini betimler, test üzerinde eşik seçimi "
            "yapılmamıştır."
        ),
    ]
    payload: dict[str, Any] = {
        "evaluation_id": "csic2010_heldout_core_http_v1",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "evaluation_type": "held_out_test",
        "data_source": {
            "dataset": "HTTP Dataset CSIC 2010",
            "real_data": True,
            "synthetic_data": False,
            "split_seed": int(active_metadata["training"]["split_seed"]),
            "split_counts": split_counts,
            "test_prevalence_anomaly": test_prevalence,
            "held_out_during_training_and_selection": True,
            "note": (
                "Bu dosyadaki tüm metrikler gerçek CSIC 2010 verisine aittir. Sentetik "
                "behavioral-v1 sonuçları ayrı dosyalarda tutulur ve bu metriklerle birleştirilmez."
            ),
        },
        "model": {
            "profile": CORE_PROFILE,
            "model_version": active_metadata.get("model_version"),
            "artifact_sha256": active_metadata.get("artifact", {}).get("sha256"),
            "hyperparameters": active_metadata.get("hyperparameters"),
            "threshold_source": (
                "Validation setinde FPR <= hedef kısıtı altında F1 en büyüklemesiyle kalibre "
                "edilmiş sabit eşik."
            ),
        },
        "threshold": threshold,
        "decision_rule": SCORE_DECISION_RULE,
        "test_metrics": test_metrics,
        "test_by_http_method": test_by_method,
        "test_score_summary": {
            "threshold": threshold,
            "normal": _distribution_summary(test["normal_scores"], threshold),
            "anomalous": _distribution_summary(test["anomalous_scores"], threshold),
        },
        "sensitivity_analyses": sensitivity,
        "validation_parity_check": parity,
        "validation_metrics_recomputed": validation_metrics,
        "validation_by_http_method": validation_by_method,
        "interpretation_notes": interpretation_notes,
    }
    return CoreEvaluation(
        payload=payload,
        y_test=y_test,
        test_scores=test_scores,
        test_methods=test_methods,
        normal_scores=test["normal_scores"],
        anomalous_scores=test["anomalous_scores"],
        roc_fpr=roc_fpr,
        roc_tpr=roc_tpr,
        roc_thresholds=roc_thresholds,
        pr_recall=pr_recall,
        pr_precision=pr_precision,
        validation_scores_normal=validation["normal_scores"],
        validation_scores_anomalous=validation["anomalous_scores"],
    )


# ---------------------------------------------------------------------------
# Behavioral synthetic scenario evaluation
# ---------------------------------------------------------------------------


def evaluate_behavioral_scenarios(
    predictor: BehavioralPredictor,
    rows: Sequence[Mapping[str, Any]],
    *,
    metadata: Mapping[str, Any] | None = None,
    fixture_path: Path | None = None,
) -> BehavioralScenarioEvaluation:
    """Evaluate the supplementary synthetic behavioral model on scenario fixtures."""
    if predictor.profile != BEHAVIORAL_PROFILE:
        raise ValueError(f"Davranışsal değerlendirme {BEHAVIORAL_PROFILE!r} profili bekler.")
    if not rows:
        raise ValueError("Senaryo değerlendirmesi boş kayıt listesiyle yapılamaz.")
    active_metadata: Mapping[str, Any] = predictor.metadata if metadata is None else metadata
    threshold = float(predictor.threshold)

    categories = np.array([str(row["category"]) for row in rows])
    raw_labels = [str(row["label"]) for row in rows]
    unknown_labels = sorted(set(raw_labels) - {"normal", "anomaly"})
    if unknown_labels:
        raise ValueError(f"Bilinmeyen senaryo etiketi: {unknown_labels}")
    labels = np.array([1 if label == "anomaly" else 0 for label in raw_labels], dtype=np.int64)
    if np.any((categories == "normal") & (labels != 0)):
        raise ValueError("'normal' kategorisindeki kayıtlar 'normal' etiketli olmalıdır.")

    scored = _score_frames(predictor, requests=rows)
    scores = scored["scores"]
    decisions = scored["decisions"]
    overall_metrics = compute_binary_metrics(labels, scores, threshold)

    normal_mask = labels == 0
    normal_scores = scores[normal_mask]
    total_normal = int(np.sum(normal_mask))
    total_flagged_normal = int(np.sum(decisions[normal_mask]))
    by_category: list[dict[str, Any]] = []
    for category in sorted(
        set(categories.tolist()),
        key=lambda name: (
            0 if name == "normal" else 1,
            list(CATEGORY_LABELS_TR).index(name)
            if name in CATEGORY_LABELS_TR
            else len(CATEGORY_LABELS_TR),
            name,
        ),
    ):
        mask = categories == category
        category_scores = scores[mask]
        category_decisions = decisions[mask]
        entry: dict[str, Any] = {
            "category": category,
            "display_name_tr": CATEGORY_LABELS_TR.get(category, category),
            "is_anomaly_category": bool(category != "normal"),
            "n_rows": int(np.sum(mask)),
            "n_flagged": int(np.sum(category_decisions)),
            "detection_rate": float(np.mean(category_decisions)),
            "score_mean": float(np.mean(category_scores)),
            "score_median": float(np.median(category_scores)),
            "score_min": float(np.min(category_scores)),
            "score_max": float(np.max(category_scores)),
        }
        if category == "normal":
            entry["definition"] = "Normal kayıtlarda tespit oranı yanlış pozitif oranıdır (FPR)."
            entry["vs_normal_metrics"] = None
        else:
            pair_mask = (labels == 0) | mask
            pair_metrics = compute_binary_metrics(labels[pair_mask], scores[pair_mask], threshold)
            entry["definition"] = (
                "Anomali kayıtlarda tespit oranı kategori duyarlılığıdır (recall)."
            )
            entry["vs_normal_metrics"] = {
                "tp": pair_metrics["tp"],
                "fp": pair_metrics["fp"],
                "fn": pair_metrics["fn"],
                "tn": pair_metrics["tn"],
                "recall": pair_metrics["recall"],
                "fpr": pair_metrics["fpr"],
                "precision": pair_metrics["precision"],
                "f1_score": pair_metrics["f1_score"],
                "roc_auc": pair_metrics["roc_auc"],
                "pr_auc": pair_metrics["pr_auc"],
            }
        by_category.append(entry)

    fixture_info: dict[str, Any] = {}
    if fixture_path is not None and fixture_path.is_file():
        fixture_info = {
            "path": _relative_path(fixture_path),
            "sha256": sha256_file(fixture_path),
            "bytes": int(fixture_path.stat().st_size),
        }
    payload: dict[str, Any] = {
        "evaluation_id": "synthetic_scenario_behavioral_v1",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "evaluation_type": "held_out_synthetic_scenario",
        "data_source": {
            "type": "synthetic_local_simulation",
            "dataset": "Synthetic behavioral local simulation",
            "real_data": False,
            "real_csic_data_used": False,
            "fixture": fixture_info,
            "note": (
                "Bu dosyadaki tüm metrikler deterministik sentetik yerel simülasyon verisine "
                "aittir; CSIC 2010 gerçek veri sonuçlarıyla karşılaştırılmaz veya tek bir "
                "performans skorunda birleştirilmez."
            ),
        },
        "model": {
            "profile": BEHAVIORAL_PROFILE,
            "model_version": active_metadata.get("model_version"),
            "artifact_sha256": active_metadata.get("artifact", {}).get("sha256"),
            "hyperparameters": active_metadata.get("hyperparameters"),
            "threshold_source": (
                "Sentetik doğrulama setinde FPR <= hedef kısıtı altında F1 en büyüklemesiyle "
                "kalibre edilmiş sabit eşik."
            ),
        },
        "threshold": threshold,
        "decision_rule": SCORE_DECISION_RULE,
        "n_rows": int(len(rows)),
        "label_counts": {
            "normal": int(np.sum(labels == 0)),
            "anomaly": int(np.sum(labels == 1)),
        },
        "category_counts": {
            str(key): int(value) for key, value in sorted(Counter(categories.tolist()).items())
        },
        "scenario_metrics": overall_metrics,
        "by_category": by_category,
        "normal_summary": {
            "n": total_normal,
            "flagged": total_flagged_normal,
            "fpr": float(total_flagged_normal / total_normal) if total_normal else None,
            "score_mean": float(np.mean(normal_scores)) if total_normal else None,
        },
        "interpretation_notes": [
            (
                "Bu sonuçlar yalnızca sentetik simülasyon dağılımı için geçerlidir ve gerçek "
                "sahada doğrulanmamıştır."
            ),
            (
                "Dizin tarama kayıtları request_rate, failed_request_ratio ve status_code "
                "sinyalleriyle ayrıştırılır; bu alanlar sağlanmazsa model medyan doldurma yapar."
            ),
            (
                "Gerçek CSIC 2010 birincil model metrikleri heldout_test_results.json dosyasındadır "
                "ve bu dosyadaki sentetik metriklerle karıştırılmamalıdır."
            ),
        ],
    }
    return BehavioralScenarioEvaluation(
        payload=payload,
        categories=categories,
        labels=labels,
        scores=scores,
        decisions=decisions,
    )


# ---------------------------------------------------------------------------
# Turkish figures
# ---------------------------------------------------------------------------


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.unicode_minus": False,
        }
    )


def _save_figure(fig: plt.Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _format_threshold(value: float) -> str:
    return f"{value:.4f}"


def _plot_confusion_matrix_figure(
    metrics: Mapping[str, Any],
    *,
    title: str,
    output_path: Path,
    note: str | None = None,
    class_labels: tuple[str, str] = ("Normal", "Anomali"),
) -> Path:
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.imshow(matrix, cmap="Blues", aspect="equal")
    max_value = max(int(matrix.max()), 1)
    for row in range(2):
        for col in range(2):
            value = int(matrix[row, col])
            row_total = int(matrix[row].sum())
            share = value / row_total if row_total else 0.0
            text_color = "white" if value > max_value * 0.55 else "#1a1a1a"
            ax.text(
                col,
                row,
                f"{value:,}\n(%{share * 100:.1f})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold",
            )
    ax.set_xticks([0, 1], labels=class_labels)
    ax.set_yticks([0, 1], labels=class_labels)
    ax.set_xlabel("Tahmin Edilen Sınıf")
    ax.set_ylabel("Gerçek Sınıf")
    full_title = title
    if note:
        full_title = f"{title}\n{note}"
    ax.set_title(full_title)
    ax.grid(False)
    fig.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04, label="Kayıt Sayısı")
    return _save_figure(fig, output_path)


def _plot_roc_figure(
    fpr: np.ndarray, tpr: np.ndarray, roc_auc: float, *, title: str, output_path: Path
) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot(fpr, tpr, color=COLOR_ANOMALY, linewidth=2.2, label=f"Model (ROC-AUC = {roc_auc:.4f})")
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color=COLOR_MUTED,
        linewidth=1.2,
        label="Rastgele sınıflandırıcı",
    )
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("Yanlış Pozitif Oranı (FPR)")
    ax.set_ylabel("Gerçek Pozitif Oranı (TPR / Duyarlılık)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return _save_figure(fig, output_path)


def _plot_pr_figure(
    recall: np.ndarray,
    precision: np.ndarray,
    average_precision: float,
    *,
    title: str,
    output_path: Path,
    prevalence: float | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot(
        recall,
        precision,
        color=COLOR_NORMAL,
        linewidth=2.2,
        label=f"Model (PR-AUC = {average_precision:.4f})",
    )
    if prevalence is not None:
        ax.axhline(
            prevalence,
            linestyle="--",
            color=COLOR_MUTED,
            linewidth=1.2,
            label=f"Anomali oranı (taban çizgisi = {prevalence:.4f})",
        )
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("Duyarlılık (Recall)")
    ax.set_ylabel("Kesinlik (Precision)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    return _save_figure(fig, output_path)


def _plot_score_distribution_figure(
    normal_scores: np.ndarray,
    anomalous_scores: np.ndarray,
    threshold: float,
    *,
    title: str,
    output_path: Path,
    note: str | None = None,
) -> Path:
    combined = np.concatenate([normal_scores, anomalous_scores])
    bins = np.linspace(float(combined.min()), float(combined.max()), 61)
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.hist(normal_scores, bins=bins, color=COLOR_NORMAL, alpha=0.7, label="Normal istekler")
    ax.hist(anomalous_scores, bins=bins, color=COLOR_ANOMALY, alpha=0.62, label="Anomali istekleri")
    ax.axvline(
        threshold,
        color=COLOR_THRESHOLD,
        linestyle="--",
        linewidth=1.7,
        label=f"Kalibre eşik = {_format_threshold(threshold)}",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Anomali Skoru (yüksek = daha anormal)")
    ax.set_ylabel("İstek Sayısı (log ölçek)")
    full_title = title
    if note:
        full_title = f"{title}\n{note}"
    ax.set_title(full_title)
    ax.legend(loc="upper right", framealpha=0.95)
    return _save_figure(fig, output_path)


def _plot_method_breakdown_figure(
    by_method: Sequence[Mapping[str, Any]], *, title: str, output_path: Path
) -> Path:
    methods = [str(row["method"]) for row in by_method]
    recalls = [
        float(row["anomaly_recall"]) if row.get("anomaly_recall") is not None else np.nan
        for row in by_method
    ]
    fprs = [
        float(row["normal_fpr"]) if row.get("normal_fpr") is not None else np.nan
        for row in by_method
    ]
    positions = np.arange(len(methods), dtype=float)
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    bars_recall = ax.bar(
        positions - width / 2,
        np.nan_to_num(recalls, nan=0.0),
        width,
        color=COLOR_ANOMALY,
        alpha=0.85,
        label="Anomali tespit oranı (TPR)",
    )
    bars_fpr = ax.bar(
        positions + width / 2,
        np.nan_to_num(fprs, nan=0.0),
        width,
        color=COLOR_NORMAL,
        alpha=0.85,
        label="Yanlış pozitif oranı (FPR)",
    )
    for bar, value in zip(bars_recall, recalls, strict=True):
        text = "%" + f"{value * 100:.1f}" if not np.isnan(value) else "Anomali yok"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(float(np.nan_to_num(value, nan=0.0)) + 0.02, 1.02),
            text,
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    for bar, value in zip(bars_fpr, fprs, strict=True):
        other_text = "%" + f"{value * 100:.1f}" if not np.isnan(value) else "Normal yok"
        height = float(np.nan_to_num(value, nan=0.0)) + 0.02 if not np.isnan(value) else 0.08
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            other_text,
            ha="center",
            va="bottom",
            fontsize=8.5 if not np.isnan(value) else 7.8,
            color=COLOR_THRESHOLD if not np.isnan(value) else COLOR_MUTED,
        )
    ax.set_xticks(positions, labels=methods)
    ax.set_ylim(0.0, 1.12)
    ax.set_xlabel("HTTP Metodu")
    ax.set_ylabel("Oran")
    ax.set_title(title)
    ax.legend(loc="upper right")
    return _save_figure(fig, output_path)


def plot_validation_threshold(
    normal_scores: np.ndarray,
    anomalous_scores: np.ndarray,
    threshold: float,
    output_path: Path,
) -> Path:
    return _plot_score_distribution_figure(
        normal_scores,
        anomalous_scores,
        threshold,
        title="Doğrulama Seti — Skor Dağılımı ve Kalibre Edilmiş Eşik",
        output_path=output_path,
        note="Eşik yalnızca doğrulama setinde kalibre edilmiştir; test seti bu seçimde kullanılmaz.",
    )


def plot_hyperparameter_search(validation_results: Mapping[str, Any], output_path: Path) -> Path:
    candidates = list(validation_results["candidates"])
    best_index = int(validation_results["best_candidate_index"])
    x_values = np.array(
        [float(candidate["validation_metrics"]["pr_auc"]) for candidate in candidates]
    )
    y_values = np.array(
        [float(candidate["validation_metrics"]["f1_score"]) for candidate in candidates]
    )
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.scatter(
        x_values,
        y_values,
        s=46,
        color=COLOR_NORMAL,
        alpha=0.8,
        edgecolors="white",
        linewidths=0.6,
        label=f"Doğrulama adayları (n = {len(candidates)})",
    )
    selected = candidates[best_index]
    best_x = float(selected["validation_metrics"]["pr_auc"])
    best_y = float(selected["validation_metrics"]["f1_score"])
    ax.scatter(
        [best_x],
        [best_y],
        s=170,
        marker="*",
        color=COLOR_ANOMALY,
        edgecolors="#5c0f08",
        linewidths=0.8,
        zorder=5,
        label="Seçilen aday",
    )
    params = selected["hyperparameters"]
    ax.annotate(
        (
            f"Seçilen: n_estimators={params['n_estimators']}, "
            f"max_samples={params['max_samples']}, max_features={params['max_features']}"
        ),
        xy=(best_x, best_y),
        xytext=(-12, 18),
        textcoords="offset points",
        ha="right",
        fontsize=8.5,
        arrowprops={"arrowstyle": "->", "color": COLOR_THRESHOLD, "linewidth": 0.9},
    )
    ax.set_xlabel("Doğrulama PR-AUC")
    ax.set_ylabel("Doğrulama F1 (kalibre eşikte)")
    ax.set_title("Doğrulama Seti — Hiperparametre Adaylarının Karşılaştırması")
    ax.text(
        0.5,
        -0.18,
        "Yalnızca doğrulama seti kullanılmıştır; test seti hiperparametre seçiminde ve eşik "
        "kalibrasyonunda kullanılmaz.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.6,
        color=COLOR_THRESHOLD,
    )
    ax.legend(loc="lower right")
    return _save_figure(fig, output_path)


def plot_core_figures(evaluation: CoreEvaluation, figures_dir: Path) -> list[Path]:
    """Render all Turkish figures for the real CSIC 2010 held-out evaluation."""
    _configure_plot_style()
    payload = evaluation.payload
    metrics = payload["test_metrics"]
    threshold = float(payload["threshold"])
    paths: list[Path] = []
    paths.append(
        _plot_confusion_matrix_figure(
            metrics,
            title="CSIC 2010 Test Seti — Karışıklık Matrisi (core-http-v1)",
            note=f"Sabit eşik = {_format_threshold(threshold)} | Gerçek veri",
            output_path=figures_dir / "core_test_confusion_matrix.png",
        )
    )
    paths.append(
        _plot_roc_figure(
            evaluation.roc_fpr,
            evaluation.roc_tpr,
            float(metrics["roc_auc"]),
            title="CSIC 2010 Test Seti — ROC Eğrisi (core-http-v1)",
            output_path=figures_dir / "core_test_roc_curve.png",
        )
    )
    paths.append(
        _plot_pr_figure(
            evaluation.pr_recall,
            evaluation.pr_precision,
            float(metrics["pr_auc"]),
            title="CSIC 2010 Test Seti — Kesinlik-Duyarlılık Eğrisi (core-http-v1)",
            output_path=figures_dir / "core_test_precision_recall_curve.png",
            prevalence=float(payload["data_source"]["test_prevalence_anomaly"]),
        )
    )
    paths.append(
        _plot_score_distribution_figure(
            evaluation.normal_scores,
            evaluation.anomalous_scores,
            threshold,
            title="CSIC 2010 Test Seti — Anomali Skoru Dağılımı",
            output_path=figures_dir / "core_test_score_distribution.png",
            note="Normal ve anomali test kayıtları; skor bir olasılık değildir.",
        )
    )
    paths.append(
        _plot_method_breakdown_figure(
            payload["test_by_http_method"],
            title="CSIC 2010 Test Seti — HTTP Metoduna Göre Tespit Oranları",
            output_path=figures_dir / "core_test_method_breakdown.png",
        )
    )
    paths.append(
        plot_validation_threshold(
            evaluation.validation_scores_normal,
            evaluation.validation_scores_anomalous,
            threshold,
            figures_dir / "validation_score_threshold.png",
        )
    )
    return paths


def plot_behavioral_figures(
    evaluation: BehavioralScenarioEvaluation, figures_dir: Path
) -> list[Path]:
    """Render Turkish figures for the synthetic behavioral-v1 scenario evaluation."""
    _configure_plot_style()
    payload = evaluation.payload
    metrics = payload["scenario_metrics"]
    threshold = float(payload["threshold"])
    paths: list[Path] = []
    paths.append(
        _plot_confusion_matrix_figure(
            metrics,
            title="Sentetik Senaryo Değerlendirmesi — Karışıklık Matrisi",
            note=f"behavioral-v1 | Sabit eşik = {_format_threshold(threshold)} | Sentetik veri",
            output_path=figures_dir / "behavioral_scenario_confusion_matrix.png",
        )
    )

    category_rows = list(payload["by_category"])
    labels = [str(row["display_name_tr"]) for row in category_rows]
    rates = [float(row["detection_rate"]) for row in category_rows]
    colors = [
        COLOR_NORMAL if not row["is_anomaly_category"] else COLOR_ANOMALY for row in category_rows
    ]
    positions = np.arange(len(category_rows), dtype=float)
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    bars = ax.bar(positions, rates, color=colors, alpha=0.88, width=0.62)
    for bar, rate in zip(bars, rates, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 0.02,
            f"%{rate * 100:.1f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_xticks(positions, labels=labels, rotation=12, ha="right")
    ax.set_ylim(0.0, 1.12)
    ax.set_xlabel("Kategori")
    ax.set_ylabel("Tespit Oranı (Normal için FPR)")
    ax.set_title(
        "Sentetik Senaryo Değerlendirmesi (behavioral-v1) —\nKategori Bazlı Tespit Oranları"
    )
    ax.text(
        0.5,
        -0.3,
        "Sentetik yerel simülasyon verisi; gerçek CSIC 2010 sonuçlarından ayrıdır ve sahada "
        "doğrulanmamıştır.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        color=COLOR_THRESHOLD,
    )
    paths.append(_save_figure(fig, figures_dir / "behavioral_scenario_category_rates.png"))
    return paths


# ---------------------------------------------------------------------------
# Metrics persistence
# ---------------------------------------------------------------------------


def _write_csv(rows: Sequence[Mapping[str, Any]], path: Path, columns: Sequence[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([{column: row.get(column) for column in columns} for row in rows])
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


def _summary_row(
    variant: str,
    metrics: Mapping[str, Any],
    *,
    excluded_normal_records: int,
    retained_normal_records: int,
    retained_anomalous_records: int,
) -> dict[str, Any]:
    return {
        "variant": variant,
        "excluded_normal_records": excluded_normal_records,
        "retained_normal_records": retained_normal_records,
        "retained_anomalous_records": retained_anomalous_records,
        "threshold": metrics["threshold"],
        "n_samples": metrics["n_samples"],
        "tp": metrics["tp"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "accuracy": metrics["accuracy"],
        "specificity": metrics["specificity"],
        "fpr": metrics["fpr"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
    }


SUMMARY_COLUMNS = [
    "variant",
    "excluded_normal_records",
    "retained_normal_records",
    "retained_anomalous_records",
    "threshold",
    "n_samples",
    "tp",
    "tn",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1_score",
    "accuracy",
    "specificity",
    "fpr",
    "balanced_accuracy",
    "roc_auc",
    "pr_auc",
]
METHOD_COLUMNS = [
    "split",
    "method",
    "n_normal",
    "n_anomalous",
    "tp",
    "fp",
    "fn",
    "tn",
    "anomaly_recall",
    "normal_fpr",
    "specificity",
    "precision",
    "f1_score",
    "accuracy",
    "balanced_accuracy",
    "roc_auc",
    "pr_auc",
]
CATEGORY_COLUMNS = [
    "category",
    "display_name_tr",
    "is_anomaly_category",
    "n_rows",
    "n_flagged",
    "detection_rate",
    "score_mean",
    "score_median",
    "score_min",
    "score_max",
    "vs_normal_tp",
    "vs_normal_fp",
    "vs_normal_fn",
    "vs_normal_tn",
    "vs_normal_recall",
    "vs_normal_fpr",
    "vs_normal_precision",
    "vs_normal_f1_score",
    "vs_normal_roc_auc",
    "vs_normal_pr_auc",
]


def _flatten_category_row(row: Mapping[str, Any]) -> dict[str, Any]:
    flattened = {key: row.get(key) for key in CATEGORY_COLUMNS if not key.startswith("vs_normal_")}
    vs = row.get("vs_normal_metrics")
    if isinstance(vs, Mapping):
        for key in (
            "tp",
            "fp",
            "fn",
            "tn",
            "recall",
            "fpr",
            "precision",
            "f1_score",
            "roc_auc",
            "pr_auc",
        ):
            flattened[f"vs_normal_{key}"] = vs.get(key)
    return flattened


def run_evaluation(
    *,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    fixtures_dir: str | Path = DEFAULT_FIXTURES_DIR,
    metrics_dir: str | Path = DEFAULT_METRICS_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    include_behavioral: bool = True,
    generate_figures: bool = True,
) -> dict[str, Any]:
    """Run full held-out evaluation and persist metrics (JSON+CSV) and figures."""
    raw_path = Path(raw_dir)
    models_path = Path(models_dir)
    fixtures_path = Path(fixtures_dir)
    metrics_path = Path(metrics_dir)
    figures_path = Path(figures_dir)
    started = time.perf_counter()

    predictor = Predictor(models_path)
    metadata = predictor.metadata
    seed = int(metadata["training"]["split_seed"])
    frame = load_csic_dataset(raw_path)
    splits = split_csic_dataset(frame, seed=seed)
    core = evaluate_core_model(predictor, splits, metadata=metadata)
    timings: dict[str, float] = {}
    timings["load_and_core_evaluation_seconds"] = round(float(time.perf_counter() - started), 4)

    core_figure_paths: list[Path] = []
    behavioral_payload: dict[str, Any] | None = None
    behavioral_figure_paths: list[Path] = []
    behavioral_evaluation: BehavioralScenarioEvaluation | None = None
    behavioral_predictor: BehavioralPredictor | None = None
    if include_behavioral:
        behavioral_started = time.perf_counter()
        behavioral_predictor = BehavioralPredictor(models_path)
        scenario_path = fixtures_path / BEHAVIORAL_FIXTURE_FILES["scenario_eval"]
        if not scenario_path.is_file():
            raise FileNotFoundError(
                f"Senaryo fixture dosyası bulunamadı: {scenario_path}. "
                "Önce 'python -m src.behavioral_data' çalıştırın."
            )
        scenario_rows = load_behavioral_jsonl(scenario_path)
        behavioral_evaluation = evaluate_behavioral_scenarios(
            behavioral_predictor,
            scenario_rows,
            metadata=behavioral_predictor.metadata,
            fixture_path=scenario_path,
        )
        behavioral_payload = behavioral_evaluation.payload
        timings["behavioral_scenario_evaluation_seconds"] = round(
            float(time.perf_counter() - behavioral_started), 4
        )

    figure_started = time.perf_counter()
    if generate_figures:
        core_figure_paths = plot_core_figures(core, figures_path)
        hyper_path = metrics_path / "validation_results.json"
        if hyper_path.is_file():
            validation_payload = json.loads(hyper_path.read_text(encoding="utf-8"))
            core_figure_paths.append(
                plot_hyperparameter_search(
                    validation_payload, figures_path / "validation_hyperparameter_search.png"
                )
            )
        if behavioral_evaluation is not None:
            behavioral_figure_paths = plot_behavioral_figures(behavioral_evaluation, figures_path)
    timings["figure_generation_seconds"] = round(float(time.perf_counter() - figure_started), 4)

    core.payload["figures"] = [_relative_path(path) for path in core_figure_paths]
    core.payload["evaluation_seconds"] = round(float(time.perf_counter() - started), 4)

    write_started = time.perf_counter()
    metrics_path.mkdir(parents=True, exist_ok=True)
    files_written: list[str] = []

    def _remember(path: Path) -> None:
        files_written.append(_relative_path(path))

    _atomic_write_json(metrics_path / "heldout_test_results.json", core.payload)
    _remember(metrics_path / "heldout_test_results.json")

    sensitivity = core.payload["sensitivity_analyses"]
    summary_rows: list[dict[str, Any]] = [
        _summary_row(
            "official_test_retained_all",
            core.payload["test_metrics"],
            excluded_normal_records=0,
            retained_normal_records=int(len(splits.test_normal)),
            retained_anomalous_records=int(len(splits.test_anomalous)),
        )
    ]
    for variant in (
        "exclude_train_overlap_test_normal",
        "exclude_train_and_validation_normal_overlap",
    ):
        entry = sensitivity[variant]
        summary_rows.append(
            _summary_row(
                variant,
                entry["metrics"],
                excluded_normal_records=int(entry["excluded_normal_records"]),
                retained_normal_records=int(entry["retained_normal_records"]),
                retained_anomalous_records=int(entry["retained_anomalous_records"]),
            )
        )
    summary_path = _write_csv(
        summary_rows, metrics_path / "heldout_test_summary.csv", SUMMARY_COLUMNS
    )
    _remember(summary_path)

    method_rows = [
        {"split": "heldout_test", **row} for row in core.payload["test_by_http_method"]
    ] + [
        {"split": "validation_recheck", **row} for row in core.payload["validation_by_http_method"]
    ]
    by_method_path = _write_csv(
        method_rows, metrics_path / "heldout_test_by_method.csv", METHOD_COLUMNS
    )
    _remember(by_method_path)

    roc_path = _write_csv(
        [
            {"fpr": float(fpr), "tpr": float(tpr), "threshold": float(threshold)}
            for fpr, tpr, threshold in zip(
                core.roc_fpr, core.roc_tpr, core.roc_thresholds, strict=True
            )
        ],
        metrics_path / "heldout_roc_curve.csv",
        ["fpr", "tpr", "threshold"],
    )
    _remember(roc_path)
    pr_path = _write_csv(
        [
            {"recall": float(recall), "precision": float(precision)}
            for recall, precision in zip(core.pr_recall, core.pr_precision, strict=True)
        ],
        metrics_path / "heldout_precision_recall_curve.csv",
        ["recall", "precision"],
    )
    _remember(pr_path)

    if behavioral_evaluation is not None and behavioral_payload is not None:
        behavioral_payload["figures"] = [_relative_path(path) for path in behavioral_figure_paths]
        behavioral_payload["evaluation_seconds"] = round(float(time.perf_counter() - started), 4)
        _atomic_write_json(metrics_path / "scenario_eval_results.json", behavioral_payload)
        _remember(metrics_path / "scenario_eval_results.json")
        scenario_summary_row = {
            "evaluation_id": behavioral_payload["evaluation_id"],
            "data_type": "synthetic_local_simulation",
            "real_csic_data": False,
            "threshold": behavioral_payload["threshold"],
            **{
                key: behavioral_payload["scenario_metrics"][key]
                for key in (
                    "n_samples",
                    "tp",
                    "tn",
                    "fp",
                    "fn",
                    "precision",
                    "recall",
                    "f1_score",
                    "accuracy",
                    "specificity",
                    "fpr",
                    "balanced_accuracy",
                    "roc_auc",
                    "pr_auc",
                )
            },
        }
        scenario_summary_path = _write_csv(
            [scenario_summary_row],
            metrics_path / "scenario_eval_summary.csv",
            [
                "evaluation_id",
                "data_type",
                "real_csic_data",
                "threshold",
                "n_samples",
                "tp",
                "tn",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1_score",
                "accuracy",
                "specificity",
                "fpr",
                "balanced_accuracy",
                "roc_auc",
                "pr_auc",
            ],
        )
        _remember(scenario_summary_path)
        scenario_category_path = _write_csv(
            [_flatten_category_row(row) for row in behavioral_payload["by_category"]],
            metrics_path / "scenario_eval_by_category.csv",
            CATEGORY_COLUMNS,
        )
        _remember(scenario_category_path)

    timings["metrics_writing_seconds"] = round(float(time.perf_counter() - write_started), 4)
    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": "python -m src.evaluate",
        "timings_seconds": timings,
        "models": {
            "core": {
                "profile": predictor.profile,
                "model_version": predictor.model_version,
                "threshold": float(predictor.threshold),
                "artifact_sha256": metadata["artifact"]["sha256"],
            },
            "behavioral": (
                {
                    "profile": behavioral_predictor.profile,
                    "model_version": behavioral_predictor.model_version,
                    "threshold": float(behavioral_predictor.threshold),
                    "artifact_sha256": behavioral_predictor.metadata["artifact"]["sha256"],
                }
                if behavioral_predictor is not None and include_behavioral
                else None
            ),
        },
        "files": {
            "real_csic2010_metrics": [
                _relative_path(metrics_path / "heldout_test_results.json"),
                _relative_path(metrics_path / "heldout_test_summary.csv"),
                _relative_path(metrics_path / "heldout_test_by_method.csv"),
                _relative_path(metrics_path / "heldout_roc_curve.csv"),
                _relative_path(metrics_path / "heldout_precision_recall_curve.csv"),
            ],
            "synthetic_behavioral_metrics": (
                [
                    _relative_path(metrics_path / "scenario_eval_results.json"),
                    _relative_path(metrics_path / "scenario_eval_summary.csv"),
                    _relative_path(metrics_path / "scenario_eval_by_category.csv"),
                ]
                if behavioral_payload is not None
                else []
            ),
            "figures": [
                _relative_path(path) for path in [*core_figure_paths, *behavioral_figure_paths]
            ],
        },
        "separation_policy": (
            "Gerçek CSIC 2010 (core-http-v1) ve sentetik (behavioral-v1) metrikleri ayrı "
            "dosyalarda tutulur; tek bir birleşik performans skoru olarak sunulmaz."
        ),
        "all_files_written": files_written,
    }
    _atomic_write_json(metrics_path / "evaluation_manifest.json", manifest)
    return {
        "heldout_results": core.payload,
        "scenario_results": behavioral_payload,
        "manifest": manifest,
        "core_evaluation": core,
        "behavioral_evaluation": behavioral_evaluation,
        "total_seconds": round(float(time.perf_counter() - started), 4),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def _format_console_summary(result: Mapping[str, Any]) -> list[str]:
    heldout = result["heldout_results"]
    metrics = heldout["test_metrics"]
    lines = [
        "Nihai değerlendirme tamamlandı.",
        f"  CSIC 2010 test (gerçek veri, core-http-v1): n={metrics['n_samples']:,}, "
        f"eşik={heldout['threshold']:.6f}",
        f"    Kesinlik={metrics['precision']:.4f}, Duyarlılık={metrics['recall']:.4f}, "
        f"F1={metrics['f1_score']:.4f}, Doğruluk={metrics['accuracy']:.4f}, "
        f"FPR={metrics['fpr']:.4f}",
        f"    ROC-AUC={metrics['roc_auc']:.4f}, PR-AUC={metrics['pr_auc']:.4f}, "
        f"TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}, TN={metrics['tn']}",
        f"  Doğrulama parity kontrolü: {'GEÇTİ' if heldout['validation_parity_check']['passed'] else 'BAŞARISIZ'}",
    ]
    for variant in (
        "exclude_train_overlap_test_normal",
        "exclude_train_and_validation_normal_overlap",
    ):
        entry = heldout["sensitivity_analyses"][variant]
        m = entry["metrics"]
        lines.append(
            f"  Duyarlılık ({variant}): dışlanan normal={entry['excluded_normal_records']:,}, "
            f"FPR={m['fpr']:.4f}, Kesinlik={m['precision']:.4f}, Duyarlılık={m['recall']:.4f}, "
            f"F1={m['f1_score']:.4f}"
        )
    scenario = result.get("scenario_results")
    if scenario:
        sm = scenario["scenario_metrics"]
        lines.extend(
            [
                "  Sentetik senaryo (behavioral-v1, CSIC 2010'dan AYRI): "
                f"n={sm['n_samples']:,}, eşik={scenario['threshold']:.6f}",
                f"    Kesinlik={sm['precision']:.4f}, Duyarlılık={sm['recall']:.4f}, "
                f"F1={sm['f1_score']:.4f}, FPR={sm['fpr']:.4f}, ROC-AUC={sm['roc_auc']:.4f}",
            ]
        )
        for row in scenario["by_category"]:
            lines.append(
                f"    {row['category']}: n={row['n_rows']}, tespit oranı={row['detection_rate']:.4f}"
            )
    lines.append(f"  Toplam değerlendirme süresi: {result['total_seconds']} sn")
    return lines


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(
        description=(
            "CSIC 2010 held-out test değerlendirmesi, sentetik senaryo değerlendirmesi ve "
            "Türkçe grafik üretimi"
        )
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_FIXTURES_DIR)
    parser.add_argument("--metrics-dir", type=Path, default=DEFAULT_METRICS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument(
        "--skip-behavioral",
        action="store_true",
        help="Sentetik behavioral-v1 senaryo değerlendirmesini atla",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Grafik üretimini atla (yalnızca metrik dosyaları)",
    )
    args = parser.parse_args(argv)
    try:
        result = run_evaluation(
            raw_dir=args.raw_dir,
            models_dir=args.models_dir,
            fixtures_dir=args.fixtures_dir,
            metrics_dir=args.metrics_dir,
            figures_dir=args.figures_dir,
            include_behavioral=not args.skip_behavioral,
            generate_figures=not args.skip_figures,
        )
    except Exception as exc:  # noqa: BLE001 - CLI reports a clean Turkish error
        print(f"[HATA] Değerlendirme başarısız: {exc}")
        return 1
    for line in _format_console_summary(result):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
