"""M11.2 root-cause diagnostics on M10 development/validation data only.

The held-out official test partitions are never scored here.  Outputs feed the
root-cause report and are restricted to aggregate statistics.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.dataset_loader import load_csic_dataset, split_csic_dataset  # noqa: E402
from src.feature_extractor import CORE_NUMERIC_FEATURES, CORE_PROFILE, extract_feature_frame  # noqa: E402
from src.predictor import Predictor  # noqa: E402
from src.train_model import (  # noqa: E402
    SCORE_DEFINITION,
    calibrate_threshold,
    compute_binary_metrics,
)

OUTPUT_JSON = REPO_ROOT / "reports" / "optimization" / "root_cause_analysis_data.json"
VALIDATION_RESULTS_CSV = REPO_ROOT / "reports" / "metrics" / "validation_results.csv"
SPECIAL_CHARS = frozenset("'\"<>();{}[]|\\^$`")
PERCENT_ESCAPE_CHARS = frozenset("%")


def _quantiles(array: np.ndarray) -> dict[str, float]:
    values = np.asarray(array, dtype=np.float64)
    names = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
    return {
        "n": int(len(values)),
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "max": float(np.max(values)),
        **{f"q{int(q * 100):02d}": float(np.quantile(values, q)) for q in names},
    }


def _body_stats(body: Any) -> dict[str, float]:
    text = "" if body is None else str(body)
    decoded = unquote(text, encoding="utf-8", errors="replace")
    counts = Counter(decoded)
    length = len(text)
    decoded_length = len(decoded)
    entropy = (
        -sum(
            (count / decoded_length) * math.log2(count / decoded_length)
            for count in counts.values()
        )
        if decoded_length
        else 0.0
    )
    return {
        "length": float(length),
        "decoded_length": float(decoded_length),
        "param_count": float(len([p for p in text.split("&") if p]) if text else 0),
        "percent_count": float(text.count("%")),
        "special_count": float(sum(1 for ch in decoded if ch in SPECIAL_CHARS)),
        "special_ratio": float(sum(1 for ch in decoded if ch in SPECIAL_CHARS) / decoded_length)
        if decoded_length
        else 0.0,
        "entropy": float(entropy),
    }


def _summarize_body(frame: pd.DataFrame) -> dict[str, Any]:
    bodies = frame["body"].tolist()
    stats = [_body_stats(body) for body in bodies]
    has_body = np.array([s["length"] > 0 for s in stats], dtype=bool)
    result: dict[str, Any] = {
        "records": int(len(frame)),
        "records_with_nonempty_body": int(has_body.sum()),
        "share_with_nonempty_body": float(has_body.mean()) if len(frame) else 0.0,
    }
    for key in (
        "length",
        "decoded_length",
        "param_count",
        "percent_count",
        "special_count",
        "special_ratio",
        "entropy",
    ):
        values = np.array([s[key] for s in stats], dtype=np.float64)
        result[key] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "q95": float(np.quantile(values, 0.95)),
        }
    return result


def _method_metrics(
    frame: pd.DataFrame, scores: np.ndarray, threshold: float
) -> dict[str, dict[str, Any]]:
    labels = frame["label"].to_numpy(dtype=np.int64)
    methods = frame["method"].astype(str).to_numpy()
    metrics: dict[str, dict[str, Any]] = {}
    for method in sorted(set(methods.tolist())):
        mask = methods == method
        ym = labels[mask]
        sm = scores[mask]
        normal = sm[ym == 0]
        anomalous = sm[ym == 1]
        flagged = sm > threshold
        tp = int(np.sum(flagged & (ym == 1)))
        fp = int(np.sum(flagged & (ym == 0)))
        fn = int(np.sum(~flagged & (ym == 1)))
        tn = int(np.sum(~flagged & (ym == 0)))
        entry: dict[str, Any] = {
            "n_normal": int(len(normal)),
            "n_anomalous": int(len(anomalous)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "recall": float(tp / len(anomalous)) if len(anomalous) else None,
            "fpr": float(fp / len(normal)) if len(normal) else None,
            "roc_auc": None,
            "pr_auc": None,
            "share_of_all_false_negatives": None,
        }
        if len(normal) and len(anomalous):
            from sklearn.metrics import average_precision_score, roc_auc_score

            entry["roc_auc"] = float(roc_auc_score(ym, sm))
            entry["pr_auc"] = float(average_precision_score(ym, sm))
        if len(normal):
            entry["normal_score"] = _quantiles(normal)
        if len(anomalous):
            entry["anomalous_score"] = _quantiles(anomalous)
        metrics[method] = entry
    total_fn = sum(entry["fn"] for entry in metrics.values())
    if total_fn:
        for entry in metrics.values():
            entry["share_of_all_false_negatives"] = float(entry["fn"] / total_fn)
    return metrics


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    started = time.perf_counter()
    frame = load_csic_dataset(REPO_ROOT / "data" / "raw")
    splits = split_csic_dataset(frame, seed=42)
    predictor = Predictor(REPO_ROOT / "models")
    metadata = predictor.metadata
    threshold = float(predictor.threshold)

    # Only M10 validation partitions (development data) are scored.
    val_normal = splits.validation_normal
    val_anomalous = splits.validation_anomalous
    requests = [
        {"method": method, "url": url}
        for method, url in zip(
            list(val_normal["method"].astype(str)) + list(val_anomalous["method"].astype(str)),
            list(val_normal["url"].astype(str)) + list(val_anomalous["url"].astype(str)),
            strict=True,
        )
    ]
    results = predictor.predict_batch(requests)
    scores = np.array([float(item["anomaly_score"]) for item in results], dtype=np.float64)
    n_norm = len(val_normal)
    normal_scores = scores[:n_norm]
    anomalous_scores = scores[n_norm:]
    val_frame = pd.concat([val_normal, val_anomalous], ignore_index=True)
    labels = val_frame["label"].to_numpy(dtype=np.int64)
    overall = compute_binary_metrics(labels, scores, threshold)
    by_method = _method_metrics(val_frame, scores, threshold)

    # Threshold sensitivity on validation only.
    budgets = (0.01, 0.03, 0.05, 0.10, 0.20)
    budget_rows: list[dict[str, Any]] = []
    for budget in budgets:
        calib = calibrate_threshold(normal_scores, anomalous_scores, target_fpr=budget)
        budget_rows.append(
            {
                "target_fpr": budget,
                "threshold": calib["threshold"],
                "validation_fpr": calib["validation_fpr"],
                "validation_precision": calib["validation_precision"],
                "validation_recall": calib["validation_recall"],
                "validation_f1": calib["validation_f1_score"],
                "validation_tp": calib["validation_tp"],
                "validation_fp": calib["validation_fp"],
                "validation_fn": calib["validation_fn"],
            }
        )

    # Core v1 feature distributions on validation by method/label.
    val_features = extract_feature_frame(val_frame, profile=CORE_PROFILE)
    val_features["label"] = labels
    val_features["method"] = val_frame["method"].astype(str).to_numpy()
    feature_distributions: dict[str, dict[str, dict[str, float]]] = {}
    for method in sorted(val_features["method"].unique()):
        method_subset = val_features[val_features["method"] == method]
        feature_distributions[method] = {}
        for label_name, label_value in (("normal", 0), ("anomalous", 1)):
            subset = method_subset[method_subset["label"] == label_value]
            if subset.empty:
                continue
            feature_distributions[method][label_name] = {
                column: {
                    "mean": float(subset[column].mean()),
                    "median": float(subset[column].median()),
                    "std": float(subset[column].std(ddof=0)),
                }
                for column in CORE_NUMERIC_FEATURES
            }

    # Training-normal feature variance / correlation redundancy.
    train_features = extract_feature_frame(splits.train, profile=CORE_PROFILE)
    numeric_train = train_features[list(CORE_NUMERIC_FEATURES)]
    corr = numeric_train.corr().abs()
    high_corr_pairs: list[dict[str, Any]] = []
    columns = list(CORE_NUMERIC_FEATURES)
    for i, left in enumerate(columns):
        for right in columns[i + 1 :]:
            value = float(corr.loc[left, right])
            if math.isfinite(value) and value >= 0.90:
                high_corr_pairs.append({"left": left, "right": right, "abs_correlation": value})
    high_corr_pairs.sort(key=lambda row: row["abs_correlation"], reverse=True)
    feature_stats = {
        column: {
            "mean": float(numeric_train[column].mean()),
            "std": float(numeric_train[column].std(ddof=0)),
            "min": float(numeric_train[column].min()),
            "max": float(numeric_train[column].max()),
            "zero_variance": bool(numeric_train[column].nunique() <= 1),
        }
        for column in CORE_NUMERIC_FEATURES
    }

    # POST/PUT body & URL structure on development data.
    normal_train = splits.train
    normal_train_urls = {
        method: sorted(normal_train[normal_train["method"] == method]["url"].unique().tolist())
        for method in ("GET", "POST", "PUT")
    }
    anomalous_val_urls = {
        method: sorted(val_anomalous[val_anomalous["method"] == method]["url"].unique().tolist())
        for method in ("GET", "POST", "PUT")
    }
    url_overlap = {}
    for method in ("GET", "POST", "PUT"):
        left = set(normal_train_urls[method])
        right = set(anomalous_val_urls[method])
        url_overlap[method] = {
            "normal_train_unique_urls": len(left),
            "validation_anomalous_unique_urls": len(right),
            "shared_urls": len(left & right),
            "validation_anomalous_records_with_url_seen_in_normal_train": int(
                val_anomalous[val_anomalous["method"] == method]["url"].isin(left).sum()
            ),
            "validation_anomalous_records": int((val_anomalous["method"] == method).sum()),
        }
    body_structure = {
        "normal_train_GET": _summarize_body(normal_train[normal_train["method"] == "GET"]),
        "normal_train_POST": _summarize_body(normal_train[normal_train["method"] == "POST"]),
        "normal_train_PUT": {
            "records": int((normal_train["method"] == "PUT").sum()),
            "note": "No normal PUT records exist anywhere in CSIC 2010.",
        },
        "validation_anomalous_GET": _summarize_body(
            val_anomalous[val_anomalous["method"] == "GET"]
        ),
        "validation_anomalous_POST": _summarize_body(
            val_anomalous[val_anomalous["method"] == "POST"]
        ),
        "validation_anomalous_PUT": _summarize_body(
            val_anomalous[val_anomalous["method"] == "PUT"]
        ),
    }

    preprocessor = predictor._pipeline.named_steps["preprocessor"]  # noqa: SLF001
    cat_encoder = preprocessor.named_transformers_["cat"]
    learned_categories = {
        str(category): int(index)
        for index, category in enumerate(cat_encoder.categories_[0].tolist())
    }
    # Unknown method one-hot behavior verified directly through the preprocessor.
    unknown_features = extract_feature_frame(
        [{"method": "PUT", "url": "/tienda1/publico/autenticar.jsp"}], profile=CORE_PROFILE
    )
    unknown_transformed = preprocessor.transform(unknown_features)
    method_onehot_width = len(learned_categories)
    method_onehot_put = [float(v) for v in unknown_transformed[0, :method_onehot_width]]
    missing_counts = {
        column: int(pd.isna(splits.train[column]).sum())
        for column in ("method", "url", "body")
        if column in splits.train.columns
    }

    # Duplicate/imbalance structure on development data (no test inspection).
    train_fp = normal_train["request_fingerprint"].astype(str)
    val_fp = val_anomalous["request_fingerprint"].astype(str)
    duplicate_summary = {
        "m10_train_records": int(len(normal_train)),
        "m10_train_unique_fingerprints": int(train_fp.nunique()),
        "m10_train_duplicate_records_beyond_first": int(len(normal_train) - train_fp.nunique()),
        "m10_train_share_duplicate_records": float(1.0 - train_fp.nunique() / len(normal_train)),
        "validation_normal_records": int(len(val_normal)),
        "validation_normal_unique_fingerprints": int(
            val_normal["request_fingerprint"].astype(str).nunique()
        ),
        "validation_anomalous_records": int(len(val_anomalous)),
        "validation_anomalous_unique_fingerprints": int(val_fp.nunique()),
        "validation_anomalous_duplicate_records_beyond_first": int(
            len(val_anomalous) - val_fp.nunique()
        ),
        "validation_anomalous_share_duplicate_records": float(
            1.0 - val_fp.nunique() / len(val_anomalous)
        ),
        "m10_train_label_distribution": {"normal": int(len(normal_train)), "anomalous": 0},
        "note": (
            "Isolation Forest training uses normal-only records by design; validation contains "
            "both classes for threshold calibration."
        ),
    }

    # Hyperparameter search sensitivity from stored M10 validation CSV.
    search_summary: dict[str, Any] = {}
    if VALIDATION_RESULTS_CSV.is_file():
        search_df = pd.read_csv(VALIDATION_RESULTS_CSV)
        selected_rows = search_df[search_df["selected"].astype(bool)]
        search_summary = {
            "candidates": int(len(search_df)),
            "validation_pr_auc_min": float(search_df["validation_pr_auc"].min()),
            "validation_pr_auc_max": float(search_df["validation_pr_auc"].max()),
            "validation_f1_min": float(search_df["validation_f1_score"].min()),
            "validation_f1_max": float(search_df["validation_f1_score"].max()),
            "validation_fpr_min": float(search_df["validation_fpr"].min()),
            "validation_fpr_max": float(search_df["validation_fpr"].max()),
            "selected_candidate_index": int(selected_rows["candidate_index"].iloc[0])
            if len(selected_rows)
            else None,
            "selected_validation_pr_auc": float(selected_rows["validation_pr_auc"].iloc[0])
            if len(selected_rows)
            else None,
        }

    false_negative_gap = anomalous_scores <= threshold
    false_negative_gaps = threshold - anomalous_scores[false_negative_gap]
    false_positive_gaps = normal_scores[normal_scores > threshold] - threshold

    payload: dict[str, Any] = {
        "analysis_id": "m11_root_cause_analysis",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_scope": {
            "scored_data": "M10 validation partitions only (development data)",
            "validation_normal_records": int(len(val_normal)),
            "validation_anomalous_records": int(len(val_anomalous)),
            "official_test_scored": False,
            "note": (
                "The previously observed official test was not inspected or scored for this "
                "analysis; individual held-out test samples were not used."
            ),
        },
        "baseline_model": {
            "profile": predictor.profile,
            "model_version": predictor.model_version,
            "artifact_sha256": metadata["artifact"]["sha256"],
            "threshold": threshold,
            "score_definition": SCORE_DEFINITION,
        },
        "validation_overall": overall,
        "validation_by_method": by_method,
        "score_distributions": {
            "normal": _quantiles(normal_scores),
            "anomalous": _quantiles(anomalous_scores),
            "false_negative_score_gap_below_threshold": _quantiles(false_negative_gaps),
            "false_positive_score_gap_above_threshold": _quantiles(false_positive_gaps),
        },
        "threshold_sensitivity": budget_rows,
        "feature_distributions_by_method": feature_distributions,
        "feature_stats_training_normal": feature_stats,
        "feature_redundancy": {
            "high_abs_correlation_threshold": 0.90,
            "high_corr_pairs": high_corr_pairs,
        },
        "http_method_structure": {
            "normal_train_method_counts": {
                str(k): int(v)
                for k, v in normal_train["method"].astype(str).value_counts().sort_index().items()
            },
            "normal_train_urls": normal_train_urls,
            "validation_anomalous_urls": anomalous_val_urls,
            "url_overlap": url_overlap,
            "body_structure": body_structure,
        },
        "preprocessing_behavior": {
            "learned_method_categories": learned_categories,
            "put_onehot_output": method_onehot_put,
            "put_becomes_all_zero_one_hot": bool(all(v == 0.0 for v in method_onehot_put)),
            "numeric_scaling": False,
            "training_missing_counts": missing_counts,
        },
        "duplicates_and_imbalance": duplicate_summary,
        "hyperparameter_search_summary": search_summary,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "observed_findings": [
            (
                "Validation anomali kayıtlarının "
                f"{by_method.get('POST', {}).get('share_of_all_false_negatives', 0.0):.1%} kadarı "
                "POST, "
                f"{by_method.get('GET', {}).get('share_of_all_false_negatives', 0.0):.1%} kadarı "
                "GET ve "
                f"{by_method.get('PUT', {}).get('share_of_all_false_negatives', 0.0):.1%} kadarı "
                "PUT kayıtlarından oluşan yanlış negatiflerdir."
            ),
            "Eğitim normal verisinde hiç PUT kaydı yoktur; one-hot kodlayıcı PUT'u tümü sıfır "
            "vektörüne eşler.",
            "POST/PUT anomali URL yolları büyük ölçüde normal POST URL kümesiyle aynıdır; "
            "ayırt edici içerik istek gövdesindedir.",
            "Validation normal ve anomali skor dağılımları geniş ölçüde örtüşür; bu nedenle "
            "global eşik FPR bütçesi altında duyarlılığı sınırlar.",
            "Normal eğitim kayıtlarının yaklaşık dörtte üçü parmak izi tekrarıdır; grup bazlı "
            "bölümleme olmadan sızıntı oluşur.",
        ],
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Root-cause data written: {OUTPUT_JSON}")
    print(json.dumps(payload["validation_overall"], indent=2))
    print(
        "by_method",
        {
            k: {
                kk: vv
                for kk, vv in v.items()
                if kk in ("n_normal", "n_anomalous", "tp", "fp", "fn", "tn", "recall", "fpr")
            }
            for k, v in by_method.items()
        },
    )
    print(
        "threshold budgets",
        [
            (
                r["target_fpr"],
                round(r["threshold"], 4),
                round(r["validation_recall"], 4),
                round(r["validation_precision"], 4),
                round(r["validation_f1"], 4),
            )
            for r in budget_rows
        ],
    )
    print("url overlap", url_overlap)
    print("high corr pairs", len(high_corr_pairs), high_corr_pairs[:5])
    print("duplicates", duplicate_summary)
    print("elapsed", payload["elapsed_seconds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
