"""M11 end-to-end optimization experiment on grouped internal CSIC 2010 splits.

Run with: ``python scripts/m11_optimization_experiment.py``

Follows ``reports/optimization/M11_EVALUATION_PROTOCOL.md``: selection and
threshold calibration use M11 grouped validation partitions only; the official
CSIC test partitions are scored only after candidate artifacts are frozen and
are reported as a descriptive benchmark, never as new independent validation.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.dataset_loader import load_csic_dataset, split_csic_dataset  # noqa: E402
from src.feature_extractor import (  # noqa: E402
    CORE_PROFILE,
    CORE_V2_PROFILE,
    EXTENDED_PROFILE,
    extract_feature_frame,
)
from src.m11_experiment import (  # noqa: E402
    CANDIDATE_ARTIFACT_FILENAMES,
    CANDIDATE_METADATA_FILENAMES,
    CANDIDATE_MODEL_VERSIONS,
    GRID,
    SEED,
    TARGET_FPR,
    artifact_predictions,
    frame_requests,
    metrics_payload,
    pipeline_predictions,
    predictor_parity_check,
    profile_view,
    run_feature_ablation,
    run_grid_search,
    save_candidate_artifact,
    threshold_scheme_analysis,
)
from src.m11_optimization import (  # noqa: E402
    THRESHOLD_SENSITIVITY_BUDGETS,
    compute_binary_metrics,
    stratified_bootstrap_cis,
)
from src.m11_plots import (  # noqa: E402
    plot_baseline_vs_candidate,
    plot_confusion_matrices,
    plot_false_negative_reduction,
    plot_feature_ablation,
    plot_hyperparameter_search,
    plot_latency_and_model_size,
    plot_method_detection,
    plot_precision_recall_curves,
    plot_threshold_sensitivity,
)
from src.m11_protocol import M11_PROTOCOL_VERSION, build_m11_development_splits  # noqa: E402
from src.predictor import (  # noqa: E402
    CoreHttpV2Predictor,
    ExtendedHttpPredictor,
    Predictor,
    select_predictor,
)
from src.train_model import (  # noqa: E402
    _atomic_write_json,
    calibrate_threshold,
    sha256_file,
)

MODELS_DIR = REPO_ROOT / "models"
RAW_DIR = REPO_ROOT / "data" / "raw"
OPT_DIR = REPO_ROOT / "reports" / "optimization"
FIG_DIR = REPO_ROOT / "reports" / "figures" / "optimization"

HYPERPARAMETER_CSV = OPT_DIR / "hyperparameter_search.csv"
ABLATION_CSV = OPT_DIR / "feature_ablation.csv"
SENSITIVITY_CSV = OPT_DIR / "threshold_sensitivity.csv"
SENSITIVITY_JSON = OPT_DIR / "threshold_sensitivity.json"
INTERNAL_JSON = OPT_DIR / "internal_eval_results.json"
INTERNAL_CSV = OPT_DIR / "internal_eval_summary.csv"
OFFICIAL_JSON = OPT_DIR / "official_test_descriptive_results.json"
OFFICIAL_CSV = OPT_DIR / "official_test_descriptive_summary.csv"
LATENCY_JSON = OPT_DIR / "latency_benchmark.json"
LATENCY_CSV = OPT_DIR / "latency_benchmark.csv"
METHOD_CSV = OPT_DIR / "method_detection.csv"
SELECTION_JSON = OPT_DIR / "candidate_selection.json"
MANIFEST_JSON = OPT_DIR / "experiment_manifest.json"

MODEL_SPECS: dict[str, dict[str, str]] = {
    "baseline_m10": {
        "label": "M10 temel modeli (core-http-v1)",
        "profile": CORE_PROFILE,
        "model_version": "1.0.0",
    },
    "baseline_m11_refit": {
        "label": "M11 yeniden eğitim (core-http-v1)",
        "profile": CORE_PROFILE,
        "model_version": "m11-refit-core-http-v1",
    },
    "core_v2": {
        "label": "Aday core-http-v2",
        "profile": CORE_V2_PROFILE,
        "model_version": CANDIDATE_MODEL_VERSIONS[CORE_V2_PROFILE],
    },
    "extended": {
        "label": "Aday extended-http-v1",
        "profile": EXTENDED_PROFILE,
        "model_version": CANDIDATE_MODEL_VERSIONS[EXTENDED_PROFILE],
    },
}
PROFILE_TO_MODEL_ID = {
    CORE_PROFILE: "baseline_m11_refit",
    CORE_V2_PROFILE: "core_v2",
    EXTENDED_PROFILE: "extended",
}


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def _write_json(path: Path, payload: Any) -> Path:
    _atomic_write_json(path, payload)
    return path


def _write_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
    return path


def _file_entry(path: Path) -> dict[str, Any]:
    return {
        "path": _relative(path),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def _library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _git_value(args: list[str]) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return None


def _flatten_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "precision",
        "recall",
        "f1_score",
        "accuracy",
        "balanced_accuracy",
        "specificity",
        "fpr",
        "fnr",
        "roc_auc",
        "pr_auc",
        "tp",
        "tn",
        "fp",
        "fn",
    )
    return {f"{prefix}_{key}": metrics.get(key) for key in keys}


def _evaluate_models(
    *,
    dataset_name: str,
    arrays_by_model: dict[str, dict[str, Any]],
    configs: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    models: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for model_id in ("baseline_m10", "baseline_m11_refit", "core_v2", "extended"):
        arrays = arrays_by_model[model_id]
        config = configs[model_id]
        payload = metrics_payload(
            model_id=model_id,
            model_label=MODEL_SPECS[model_id]["label"],
            profile=MODEL_SPECS[model_id]["profile"],
            model_version=config["model_version"],
            predictions=arrays,
            global_threshold=float(config["global_threshold"]),
            method_thresholds=config["method_thresholds"],
            threshold_scheme=config["threshold_scheme"],
        )
        models[model_id] = payload
        row: dict[str, Any] = {
            "dataset": dataset_name,
            "model_id": model_id,
            "model_label": payload["model_label"],
            "profile": payload["profile"],
            "model_version": payload["model_version"],
            "threshold_scheme": payload["threshold_scheme"],
            "global_threshold": payload["global_threshold"],
            "effective_threshold_values": "|".join(
                f"{value:.12g}" for value in payload["effective_threshold_values"]
            ),
        }
        row.update(_flatten_metrics("effective", payload["effective_metrics"]))
        row.update(_flatten_metrics("global", payload["global_metrics"]))
        summary_rows.append(row)
    return models, summary_rows


def _measure_latency(
    *,
    predictors: dict[str, Any],
    normal_frame: pd.DataFrame,
    anomalous_frame: pd.DataFrame,
) -> dict[str, Any]:
    normal = normal_frame.reset_index(drop=True)
    get_rows = normal[normal["method"].astype(str).str.upper() == "GET"].iloc[[0]]
    post_rows = normal[normal["method"].astype(str).str.upper() == "POST"].iloc[[0]]
    batch_frame = pd.concat([normal_frame.head(500), anomalous_frame.head(500)], ignore_index=True)
    results: dict[str, Any] = {}
    for model_id in ("baseline_m10", "core_v2", "extended"):
        predictor = predictors[model_id]
        include_body = model_id == "extended"
        get_request = frame_requests(get_rows, include_body=include_body)[0]
        post_request = frame_requests(post_rows, include_body=include_body)[0]
        batch_requests = frame_requests(batch_frame, include_body=include_body)
        for _ in range(5):
            predictor.predict(get_request)
            predictor.predict(post_request)
        get_latencies: list[float] = []
        post_latencies: list[float] = []
        for _ in range(200):
            started = time.perf_counter()
            predictor.predict(get_request)
            get_latencies.append((time.perf_counter() - started) * 1000.0)
            started = time.perf_counter()
            predictor.predict(post_request)
            post_latencies.append((time.perf_counter() - started) * 1000.0)
        for _ in range(3):
            predictor.predict_batch(batch_requests)
        batch_totals: list[float] = []
        for _ in range(10):
            started = time.perf_counter()
            batch_results = predictor.predict_batch(batch_requests)
            batch_totals.append((time.perf_counter() - started) * 1000.0)
            if len(batch_results) != len(batch_requests):
                raise RuntimeError("Toplu gecikme ölçümünde sonuç sayısı uyuşmuyor.")
        artifact = predictor.metadata["artifact"]
        results[model_id] = {
            "model_id": model_id,
            "label": MODEL_SPECS[model_id]["label"],
            "profile": predictor.profile,
            "model_version": predictor.model_version,
            "artifact_filename": artifact["file"],
            "artifact_sha256": artifact["sha256"],
            "artifact_size_bytes": int(artifact["size_bytes"]),
            "single_get": {
                "repeats": 200,
                "median_ms": float(np.median(get_latencies)),
                "mean_ms": float(np.mean(get_latencies)),
                "p95_ms": float(np.percentile(get_latencies, 95)),
            },
            "single_post": {
                "repeats": 200,
                "median_ms": float(np.median(post_latencies)),
                "mean_ms": float(np.mean(post_latencies)),
                "p95_ms": float(np.percentile(post_latencies, 95)),
            },
            "batch": {
                "records": len(batch_requests),
                "repeats": 10,
                "median_total_ms": float(np.median(batch_totals)),
                "median_ms_per_record": float(np.median(batch_totals) / len(batch_requests)),
                "mean_ms_per_record": float(np.mean(batch_totals) / len(batch_requests)),
            },
        }
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "method": (
            "time.perf_counter; single-record calls after 5 warm-up calls (200 repeats); "
            "batch of 1000 records after 3 warm-up calls (10 repeats); median reported"
        ),
        "models": results,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_started = time.perf_counter()
    phases: dict[str, float] = {}
    generated_files: list[Path] = []

    # 1. Load data and build M11 grouped development splits.
    phase_started = time.perf_counter()
    frame = load_csic_dataset(RAW_DIR)
    parts = build_m11_development_splits(frame, seed=SEED)
    ext_frames = {
        name: extract_feature_frame(parts[name], profile=EXTENDED_PROFILE)
        for name in ("train_normal", "val_normal", "val_anomalous")
    }
    for profile in (CORE_PROFILE, CORE_V2_PROFILE):
        direct = extract_feature_frame(parts["val_anomalous"], profile=profile)
        subset = profile_view(ext_frames["val_anomalous"], profile)
        pd.testing.assert_frame_equal(direct.reset_index(drop=True), subset)
    validation_frames = {
        profile: {
            name: profile_view(ext_frames[name], profile)
            for name in ("train_normal", "val_normal", "val_anomalous")
        }
        for profile in (CORE_PROFILE, CORE_V2_PROFILE, EXTENDED_PROFILE)
    }
    phases["load_split_feature_seconds"] = round(time.perf_counter() - phase_started, 4)
    print(f"[M11] splits ready ({phases['load_split_feature_seconds']:.1f}s)")

    # 2. Feature ablation with fixed reference hyperparameters.
    phase_started = time.perf_counter()
    ablation = run_feature_ablation(
        train_frame=ext_frames["train_normal"],
        val_normal_frame=ext_frames["val_normal"],
        val_anomalous_frame=ext_frames["val_anomalous"],
    )
    generated_files.append(_write_csv(ablation["rows"], ABLATION_CSV))
    phases["feature_ablation_seconds"] = round(time.perf_counter() - phase_started, 4)
    print(f"[M11] feature ablation done ({phases['feature_ablation_seconds']:.1f}s)")

    # 3. Exhaustive validation-only grid search for three profiles.
    phase_started = time.perf_counter()
    grid_results: dict[str, Any] = {}
    search_rows: list[dict[str, Any]] = []
    for profile in (CORE_PROFILE, CORE_V2_PROFILE, EXTENDED_PROFILE):
        profile_started = time.perf_counter()
        result = run_grid_search(
            profile=profile,
            train_frame=validation_frames[profile]["train_normal"],
            val_normal_frame=validation_frames[profile]["val_normal"],
            val_anomalous_frame=validation_frames[profile]["val_anomalous"],
        )
        grid_results[profile] = result
        search_rows.extend(result["rows"])
        best_row = result["best"]["row"]
        print(
            f"[M11] grid {profile}: {result['candidates_evaluated']} candidates "
            f"({time.perf_counter() - profile_started:.1f}s), best "
            f"PR-AUC={best_row['validation_pr_auc']:.4f} "
            f"n={best_row['n_estimators']} ms={best_row['max_samples']} "
            f"mf={best_row['max_features']}"
        )
    generated_files.append(_write_csv(search_rows, HYPERPARAMETER_CSV))
    phases["grid_search_seconds"] = round(time.perf_counter() - phase_started, 4)

    # 4. Freeze selection, thresholds and candidate artifacts (validation only).
    phase_started = time.perf_counter()
    trained_at_utc = datetime.now(UTC).isoformat(timespec="seconds")
    val_methods_normal = parts["val_normal"]["method"].astype(str).str.upper().to_numpy()
    val_methods_anomalous = parts["val_anomalous"]["method"].astype(str).str.upper().to_numpy()
    profile_states: dict[str, dict[str, Any]] = {}
    selection_payload: dict[str, Any] = {
        "generated_at_utc": trained_at_utc,
        "protocol_version": M11_PROTOCOL_VERSION,
        "random_seed": SEED,
        "target_fpr": TARGET_FPR,
        "grid": GRID,
        "selection_metric": "validation_pr_auc (tie-break: validation_roc_auc; earliest grid order)",
        "threshold_policy": "maximize_validation_f1_subject_to_fpr_budget",
        "ablation_reference_configuration": ablation["reference_configuration"],
        "feature_ablation_rows": ablation["rows"],
        "profiles": {},
    }
    for profile in (CORE_PROFILE, CORE_V2_PROFILE, EXTENDED_PROFILE):
        result = grid_results[profile]
        best = result["best"]
        model_id = PROFILE_TO_MODEL_ID[profile]
        if profile == CORE_PROFILE:
            global_threshold = float(best["threshold_calibration"]["threshold"])
            global_metrics = best["validation_metrics"]
            eff_n = np.full(len(best["scores_normal"]), global_threshold, dtype=np.float64)
            eff_a = np.full(len(best["scores_anomalous"]), global_threshold, dtype=np.float64)
            selected_method_thresholds: dict[str, float] = {}
            threshold_analysis: dict[str, Any] = {
                "policy": "maximize_validation_f1_subject_to_fpr_budget",
                "target_fpr": TARGET_FPR,
                "global_calibration": best["threshold_calibration"],
                "global_metrics": best["validation_metrics"],
                "method_aware_metrics": None,
                "method_thresholds": {},
                "selected_thresholds": {},
                "selected_scheme": "global",
                "selected_validation_metrics": best["validation_metrics"],
                "decision_rule": "protocol-matched baseline refit uses the single global threshold",
            }
            journal_name = "core-http-v1 (yeniden eğitim)"
        else:
            threshold_analysis, eff_n, eff_a = threshold_scheme_analysis(
                methods_normal=val_methods_normal,
                scores_normal=best["scores_normal"],
                methods_anomalous=val_methods_anomalous,
                scores_anomalous=best["scores_anomalous"],
                target_fpr=TARGET_FPR,
            )
            global_threshold = float(threshold_analysis["global_calibration"]["threshold"])
            global_metrics = threshold_analysis["global_metrics"]
            selected_method_thresholds = dict(threshold_analysis["selected_method_thresholds"])
            journal_name = profile
        model_version = (
            MODEL_SPECS[model_id]["model_version"]
            if profile == CORE_PROFILE
            else CANDIDATE_MODEL_VERSIONS[profile]
        )
        state: dict[str, Any] = {
            "model_id": model_id,
            "model_label": MODEL_SPECS[model_id]["label"],
            "profile": profile,
            "model_version": model_version,
            "pipeline": best["pipeline"],
            "global_threshold": global_threshold,
            "method_thresholds": selected_method_thresholds,
            "threshold_scheme": "global"
            if profile == CORE_PROFILE
            else str(threshold_analysis["selected_scheme"]),
            "selected_candidate_index": int(best["candidate_index"]),
            "hyperparameters": dict(best["hyperparameters"]),
            "validation_scores_normal": best["scores_normal"],
            "validation_scores_anomalous": best["scores_anomalous"],
            "validation_effective_thresholds_normal": eff_n,
            "validation_effective_thresholds_anomalous": eff_a,
            "validation_global_metrics": global_metrics,
            "validation_effective_metrics": best["validation_metrics"]
            if profile == CORE_PROFILE
            else threshold_analysis["selected_validation_metrics"],
            "threshold_analysis": threshold_analysis,
            "artifact": None,
        }
        profile_summary: dict[str, Any] = {
            "model_id": model_id,
            "profile": profile,
            "model_version": model_version,
            "selected_candidate_index": int(best["candidate_index"]),
            "selected_candidate": best["row"],
            "hyperparameters": dict(best["hyperparameters"]),
            "candidates_evaluated": int(result["candidates_evaluated"]),
            "selection_seconds": float(result["total_seconds"]),
            "global_threshold": global_threshold,
            "threshold_scheme": state["threshold_scheme"],
            "selected_method_thresholds": selected_method_thresholds,
            "threshold_analysis": threshold_analysis,
            "validation_metrics_global": global_metrics,
            "validation_metrics_effective": state["validation_effective_metrics"],
            "artifact": None,
            "artifact_path": None,
            "metadata_path": None,
        }
        if profile in (CORE_V2_PROFILE, EXTENDED_PROFILE):
            artifact_path, metadata_path, artifact_info, metadata = save_candidate_artifact(
                profile=profile,
                model_version=model_version,
                artifact_filename=CANDIDATE_ARTIFACT_FILENAMES[profile],
                metadata_filename=CANDIDATE_METADATA_FILENAMES[profile],
                models_dir=MODELS_DIR,
                pipeline=best["pipeline"],
                hyperparameters=best["hyperparameters"],
                selected_candidate_index=int(best["candidate_index"]),
                grid_candidates_evaluated=int(result["candidates_evaluated"]),
                global_threshold=global_threshold,
                global_calibration=threshold_analysis["global_calibration"],
                threshold_analysis=threshold_analysis,
                selected_method_thresholds=selected_method_thresholds,
                validation_global_metrics=global_metrics,
                validation_effective_metrics=state["validation_effective_metrics"],
                training_rows=len(parts["train_normal"]),
                validation_normal_rows=len(parts["val_normal"]),
                validation_anomalous_rows=len(parts["val_anomalous"]),
                trained_at_utc=trained_at_utc,
                protocol_version=M11_PROTOCOL_VERSION,
                extra_metadata={
                    "protocol": {
                        "name": M11_PROTOCOL_VERSION,
                        "selection_partitions": ["val_normal", "val_anomalous"],
                        "official_test_used_for_selection": False,
                    },
                    "candidate_notice": (
                        "Bu M11 adayı varsayılan Predictor'ı değiştirmez; açık seçim "
                        "select_predictor(profile) ile yapılır."
                    ),
                    "known_limitations": [
                        "extended-http-v1 gövde (body) alanı olmayan erişim loglarında "
                        "kullanılamaz; eksik veya null gövde reddedilir.",
                        "core-http-v2 erişim logu uyumludur ancak gövde tabanlı POST "
                        "saldırılarını çözemez.",
                        "Metot bazlı eşikler yalnızca yeterli doğrulama desteği olan "
                        "GET/POST için uygulanır; PUT/bilinmeyen metotlar global eşiğe döner.",
                        "Resmi CSIC 2010 test bölümü M10'da gözlemlendiği için M11 resmi "
                        "test sonuçları betimseldir, yeni bağımsız doğrulama değildir.",
                    ],
                    "reports": {
                        "optimization_report": "reports/optimization/M11_OPTIMIZATION_REPORT.md",
                        "manifest": "reports/optimization/experiment_manifest.json",
                    },
                },
            )
            predictor = select_predictor(profile, model_dir=MODELS_DIR)
            parity = predictor_parity_check(
                predictor=predictor,
                normal_frame=parts["val_normal"],
                anomalous_frame=parts["val_anomalous"],
                expected_scores_normal=best["scores_normal"],
                expected_scores_anomalous=best["scores_anomalous"],
                expected_thresholds_normal=eff_n,
                expected_thresholds_anomalous=eff_a,
                include_body=profile == EXTENDED_PROFILE,
            )
            if not (
                parity["scores_match_within_1e-9"]
                and parity["thresholds_match_within_1e-9"]
                and parity["decision_agreement"]
            ):
                raise RuntimeError(f"{profile} artefakt eşlik (parity) kontrolü başarısız.")
            expected_thresholds = {
                str(key).upper(): float(value) for key, value in selected_method_thresholds.items()
            }
            if predictor.method_thresholds != expected_thresholds:
                raise RuntimeError(f"{profile} metot eşikleri artefaktta uyuşmuyor.")
            state["artifact"] = artifact_info
            state["parity"] = parity
            profile_summary["artifact"] = artifact_info
            profile_summary["artifact_path"] = _relative(artifact_path)
            profile_summary["metadata_path"] = _relative(metadata_path)
            profile_summary["parity_check"] = parity
            profile_summary["metadata_sha256"] = sha256_file(metadata_path)
            generated_files.extend([artifact_path, metadata_path])
        profile_states[profile] = state
        selection_payload["profiles"][profile] = profile_summary
        print(
            f"[M11] frozen {journal_name}: threshold={global_threshold:.6f} "
            f"scheme={state['threshold_scheme']} "
            f"validation_F1={state['validation_effective_metrics']['f1_score']:.4f}"
        )
    generated_files.append(_write_json(SELECTION_JSON, selection_payload))
    phases["freeze_and_artifact_seconds"] = round(time.perf_counter() - phase_started, 4)

    # 5. Internal grouped evaluation (after freeze).
    phase_started = time.perf_counter()
    eval_normal = parts["eval_normal"]
    eval_anomalous = parts["eval_anomalous"]
    baseline_m10_predictor = Predictor(MODELS_DIR)
    core_v2_predictor = CoreHttpV2Predictor(MODELS_DIR)
    extended_predictor = ExtendedHttpPredictor(MODELS_DIR)
    internal_arrays: dict[str, dict[str, Any]] = {
        "baseline_m10": artifact_predictions(
            baseline_m10_predictor, eval_normal, eval_anomalous, include_body=False
        ),
        "baseline_m11_refit": pipeline_predictions(
            profile_states[CORE_PROFILE]["pipeline"],
            CORE_PROFILE,
            eval_normal,
            eval_anomalous,
            profile_states[CORE_PROFILE]["global_threshold"],
        ),
        "core_v2": artifact_predictions(
            core_v2_predictor, eval_normal, eval_anomalous, include_body=False
        ),
        "extended": artifact_predictions(
            extended_predictor, eval_normal, eval_anomalous, include_body=True
        ),
    }
    internal_configs = {
        "baseline_m10": {
            "model_version": baseline_m10_predictor.model_version,
            "global_threshold": baseline_m10_predictor.threshold,
            "method_thresholds": {},
            "threshold_scheme": "global",
        },
        "baseline_m11_refit": {
            "model_version": profile_states[CORE_PROFILE]["model_version"],
            "global_threshold": profile_states[CORE_PROFILE]["global_threshold"],
            "method_thresholds": {},
            "threshold_scheme": "global",
        },
        "core_v2": {
            "model_version": core_v2_predictor.model_version,
            "global_threshold": core_v2_predictor.threshold,
            "method_thresholds": core_v2_predictor.method_thresholds,
            "threshold_scheme": profile_states[CORE_V2_PROFILE]["threshold_scheme"],
        },
        "extended": {
            "model_version": extended_predictor.model_version,
            "global_threshold": extended_predictor.threshold,
            "method_thresholds": extended_predictor.method_thresholds,
            "threshold_scheme": profile_states[EXTENDED_PROFILE]["threshold_scheme"],
        },
    }
    internal_models, internal_summary_rows = _evaluate_models(
        dataset_name="m11_internal_eval",
        arrays_by_model=internal_arrays,
        configs=internal_configs,
    )
    internal_payload: dict[str, Any] = {
        "evaluation_id": "m11_internal_grouped_evaluation",
        "evaluation_type": "internal_grouped_evaluation",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol_version": M11_PROTOCOL_VERSION,
        "decision_rule": "anomaly_score > effective_threshold (strict)",
        "data": {
            "normal_records": int(len(eval_normal)),
            "anomalous_records": int(len(eval_anomalous)),
            "total_records": int(len(eval_normal) + len(eval_anomalous)),
            "normal_method_distribution": {
                str(k): int(v)
                for k, v in eval_normal["method"].astype(str).value_counts().sort_index().items()
            },
            "anomalous_method_distribution": {
                str(k): int(v)
                for k, v in eval_anomalous["method"].astype(str).value_counts().sort_index().items()
            },
            "note": (
                "M11 grouped internal evaluation partitions; official test partitions were "
                "not used for feature, hyperparameter or threshold selection."
            ),
        },
        "models": internal_models,
    }
    print(f"[M11] internal eval scoring done ({time.perf_counter() - phase_started:.1f}s)")

    # 6. Bootstrap confidence intervals on internal evaluation.
    bootstrap_started = time.perf_counter()
    bootstrap_payload = stratified_bootstrap_cis(
        internal_arrays["baseline_m10"]["y"],
        {
            model_id: (arrays["scores"], arrays["thresholds"])
            for model_id, arrays in internal_arrays.items()
        },
        n_iterations=1000,
        seed=SEED,
        confidence=0.95,
        reference="baseline_m10",
    )
    internal_payload["bootstrap_confidence_intervals"] = bootstrap_payload
    generated_files.append(_write_json(INTERNAL_JSON, internal_payload))
    generated_files.append(_write_csv(internal_summary_rows, INTERNAL_CSV))
    phases["internal_eval_and_bootstrap_seconds"] = round(
        time.perf_counter() - bootstrap_started, 4
    )
    print(f"[M11] bootstrap CIs done ({phases['internal_eval_and_bootstrap_seconds']:.1f}s)")

    # 7. Threshold sensitivity budgets (calibration on validation only).
    phase_started = time.perf_counter()
    sensitivity_rows: list[dict[str, Any]] = []
    for profile in (CORE_PROFILE, CORE_V2_PROFILE, EXTENDED_PROFILE):
        model_id = PROFILE_TO_MODEL_ID[profile]
        best = grid_results[profile]["best"]
        val_scores_n = best["scores_normal"]
        val_scores_a = best["scores_anomalous"]
        val_y = np.concatenate(
            [
                np.zeros(len(val_scores_n), dtype=np.int64),
                np.ones(len(val_scores_a), dtype=np.int64),
            ]
        )
        val_scores = np.concatenate([val_scores_n, val_scores_a])
        eval_arrays = internal_arrays[model_id]
        for budget in THRESHOLD_SENSITIVITY_BUDGETS:
            calibration = calibrate_threshold(val_scores_n, val_scores_a, target_fpr=float(budget))
            threshold = float(calibration["threshold"])
            val_metrics = compute_binary_metrics(val_y, val_scores, threshold)
            eval_metrics = compute_binary_metrics(
                eval_arrays["y"], eval_arrays["scores"], threshold
            )
            row: dict[str, Any] = {
                "profile": profile,
                "model_id": model_id,
                "model_label": MODEL_SPECS[model_id]["label"],
                "target_fpr_budget": float(budget),
                "threshold": threshold,
                "selected_budget": bool(abs(float(budget) - TARGET_FPR) < 1e-12),
                "decision_scheme": "global_threshold_for_sensitivity_analysis",
            }
            row.update(_flatten_metrics("validation", val_metrics))
            row.update(_flatten_metrics("internal_eval", eval_metrics))
            sensitivity_rows.append(row)
    generated_files.append(_write_csv(sensitivity_rows, SENSITIVITY_CSV))
    generated_files.append(
        _write_json(
            SENSITIVITY_JSON,
            {
                "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "protocol_version": M11_PROTOCOL_VERSION,
                "calibration_data": "val_normal + val_anomalous only",
                "decision_scheme": "global_threshold_for_sensitivity_analysis",
                "budgets": list(THRESHOLD_SENSITIVITY_BUDGETS),
                "rows": sensitivity_rows,
            },
        )
    )
    phases["threshold_sensitivity_seconds"] = round(time.perf_counter() - phase_started, 4)

    # 8. Latency and artifact size measurements.
    phase_started = time.perf_counter()
    latency_payload = _measure_latency(
        predictors={
            "baseline_m10": baseline_m10_predictor,
            "core_v2": core_v2_predictor,
            "extended": extended_predictor,
        },
        normal_frame=eval_normal,
        anomalous_frame=eval_anomalous,
    )
    generated_files.append(_write_json(LATENCY_JSON, latency_payload))
    latency_rows = []
    for model_id in ("baseline_m10", "core_v2", "extended"):
        item = latency_payload["models"][model_id]
        latency_rows.append(
            {
                "model_id": model_id,
                "label": item["label"],
                "profile": item["profile"],
                "model_version": item["model_version"],
                "artifact_filename": item["artifact_filename"],
                "artifact_sha256": item["artifact_sha256"],
                "artifact_size_bytes": item["artifact_size_bytes"],
                "single_get_median_ms": item["single_get"]["median_ms"],
                "single_get_p95_ms": item["single_get"]["p95_ms"],
                "single_post_median_ms": item["single_post"]["median_ms"],
                "single_post_p95_ms": item["single_post"]["p95_ms"],
                "batch_records": item["batch"]["records"],
                "batch_median_total_ms": item["batch"]["median_total_ms"],
                "batch_median_ms_per_record": item["batch"]["median_ms_per_record"],
            }
        )
    generated_files.append(_write_csv(latency_rows, LATENCY_CSV))
    phases["latency_seconds"] = round(time.perf_counter() - phase_started, 4)

    # 9. Official test descriptive post-freeze benchmark only.
    phase_started = time.perf_counter()
    official_splits = split_csic_dataset(frame, seed=SEED)
    test_normal = official_splits.test_normal
    test_anomalous = official_splits.test_anomalous
    official_arrays: dict[str, dict[str, Any]] = {
        "baseline_m10": artifact_predictions(
            baseline_m10_predictor, test_normal, test_anomalous, include_body=False
        ),
        "baseline_m11_refit": pipeline_predictions(
            profile_states[CORE_PROFILE]["pipeline"],
            CORE_PROFILE,
            test_normal,
            test_anomalous,
            profile_states[CORE_PROFILE]["global_threshold"],
        ),
        "core_v2": artifact_predictions(
            core_v2_predictor, test_normal, test_anomalous, include_body=False
        ),
        "extended": artifact_predictions(
            extended_predictor, test_normal, test_anomalous, include_body=True
        ),
    }
    official_models, official_summary_rows = _evaluate_models(
        dataset_name="official_test_descriptive",
        arrays_by_model=official_arrays,
        configs=internal_configs,
    )
    baseline_snapshot = json.loads((OPT_DIR / "baseline_snapshot.json").read_text(encoding="utf-8"))
    expected_baseline = baseline_snapshot["primary_model"]["official_test_metrics"]
    actual_baseline = official_models["baseline_m10"]["global_metrics"]
    count_keys = ("tp", "tn", "fp", "fn")
    rate_keys = ("precision", "recall", "f1_score", "fpr", "roc_auc", "pr_auc")
    reproduction_check = {
        "counts_match": all(
            int(actual_baseline[key]) == int(expected_baseline[key]) for key in count_keys
        ),
        "rates_match_within_1e-9": all(
            abs(float(actual_baseline[key]) - float(expected_baseline[key])) <= 1e-9
            for key in rate_keys
        ),
        "expected": {key: expected_baseline[key] for key in (*count_keys, *rate_keys)},
        "actual": {key: actual_baseline[key] for key in (*count_keys, *rate_keys)},
    }
    if not (reproduction_check["counts_match"] and reproduction_check["rates_match_within_1e-9"]):
        raise RuntimeError("M10 temel model resmi test sonuçları yeniden üretilemedi.")
    official_payload: dict[str, Any] = {
        "evaluation_id": "m11_official_test_descriptive_benchmark",
        "evaluation_type": "descriptive_post_freeze_benchmark",
        "is_independent_confirmation": False,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol_version": M11_PROTOCOL_VERSION,
        "warning": (
            "Resmi CSIC 2010 test bölümü M10 aşamasında gözlemlenmiştir. Bu dosyadaki "
            "M11 sonuçları yalnızca dondurma sonrası betimsel kıyaslamadır; yeni ve "
            "bağımsız bir doğrulama olarak sunulamaz."
        ),
        "decision_rule": "anomaly_score > effective_threshold (strict)",
        "data": {
            "dataset": "HTTP Dataset CSIC 2010",
            "normal_records": int(len(test_normal)),
            "anomalous_records": int(len(test_anomalous)),
            "total_records": int(len(test_normal) + len(test_anomalous)),
            "previously_observed_in_m10": True,
            "used_for_selection": False,
        },
        "models": official_models,
        "baseline_m10_reproduction_check": reproduction_check,
    }
    generated_files.append(_write_json(OFFICIAL_JSON, official_payload))
    generated_files.append(_write_csv(official_summary_rows, OFFICIAL_CSV))
    phases["official_descriptive_seconds"] = round(time.perf_counter() - phase_started, 4)
    print(
        f"[M11] descriptive official benchmark done ({phases['official_descriptive_seconds']:.1f}s)"
    )

    # 10. Method detection CSV across both evaluation datasets.
    method_started = time.perf_counter()
    method_rows: list[dict[str, Any]] = []
    for dataset_key, payload in (
        ("m11_internal_eval", internal_payload),
        ("official_test_descriptive", official_payload),
    ):
        for model_id, model_payload in payload["models"].items():
            for row in model_payload["by_method_effective"]:
                flattened = {
                    "dataset": dataset_key,
                    "model_id": model_id,
                    "model_label": model_payload["model_label"],
                    "method": row["method"],
                    "n_normal": row["n_normal"],
                    "n_anomalous": row["n_anomalous"],
                    "tp": row["tp"],
                    "fp": row["fp"],
                    "fn": row["fn"],
                    "tn": row["tn"],
                    "anomaly_recall": row["anomaly_recall"],
                    "normal_fpr": row["normal_fpr"],
                    "specificity": row["specificity"],
                    "precision": row["precision"],
                    "f1_score": row["f1_score"],
                    "accuracy": row["accuracy"],
                    "balanced_accuracy": row["balanced_accuracy"],
                    "roc_auc": row["roc_auc"],
                    "pr_auc": row["pr_auc"],
                    "effective_threshold_values": "|".join(
                        f"{value:.12g}" for value in row["effective_threshold_values"]
                    ),
                }
                method_rows.append(flattened)
    generated_files.append(_write_csv(method_rows, METHOD_CSV))
    phases["method_detection_seconds"] = round(time.perf_counter() - method_started, 4)

    # 11. Required Turkish figures.
    phase_started = time.perf_counter()
    figures = [
        plot_baseline_vs_candidate(
            internal_payload,
            official_payload,
            FIG_DIR / "baseline_vs_candidate_metrics.png",
        ),
        plot_precision_recall_curves(
            internal_arrays,
            official_arrays,
            internal_payload,
            official_payload,
            FIG_DIR / "precision_recall_curves.png",
        ),
        plot_threshold_sensitivity(sensitivity_rows, FIG_DIR / "threshold_sensitivity.png"),
        plot_method_detection(internal_payload, FIG_DIR / "method_detection_rates.png"),
        plot_confusion_matrices(
            internal_payload, official_payload, FIG_DIR / "confusion_matrices.png"
        ),
        plot_feature_ablation(ablation["rows"], FIG_DIR / "feature_ablation.png"),
        plot_hyperparameter_search(search_rows, FIG_DIR / "hyperparameter_search.png"),
        plot_latency_and_model_size(latency_payload, FIG_DIR / "latency_and_model_size.png"),
        plot_false_negative_reduction(
            internal_payload,
            official_payload,
            FIG_DIR / "false_negative_reduction.png",
        ),
    ]
    generated_files.extend(figures)
    phases["figures_seconds"] = round(time.perf_counter() - phase_started, 4)

    # 12. Manifest with hashes, environment and protection checks.
    baseline_artifact_path = MODELS_DIR / "isolation_forest.joblib"
    behavioral_artifact_path = MODELS_DIR / "isolation_forest_behavioral.joblib"
    actual_baseline_sha = sha256_file(baseline_artifact_path)
    actual_behavioral_sha = sha256_file(behavioral_artifact_path)
    expected_baseline_sha = baseline_snapshot["primary_model"]["artifact_sha256"]
    expected_behavioral_sha = baseline_snapshot["supplementary_synthetic_model"]["artifact_sha256"]
    if actual_baseline_sha != expected_baseline_sha:
        raise RuntimeError("M10 birincil model artefaktı değişmiş.")
    if actual_behavioral_sha != expected_behavioral_sha:
        raise RuntimeError("M10 behavioral model artefaktı değişmiş.")
    unique_files: list[Path] = []
    seen: set[Path] = set()
    for path in generated_files:
        resolved = path.resolve()
        if resolved not in seen and path.is_file():
            seen.add(resolved)
            unique_files.append(path)
    manifest = {
        "manifest_id": "m11-optimization-experiment-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol_version": M11_PROTOCOL_VERSION,
        "script": "scripts/m11_optimization_experiment.py",
        "command": "python scripts/m11_optimization_experiment.py",
        "git": {
            "branch": _git_value(["rev-parse", "--abbrev-ref", "HEAD"]),
            "head_commit": _git_value(["rev-parse", "HEAD"]),
        },
        "environment": {
            **_library_versions(),
            "platform": platform.platform(),
        },
        "seeds": {
            "split_seed": SEED,
            "model_random_state": SEED,
            "bootstrap_seed": SEED,
        },
        "data_protocol": {
            "name": M11_PROTOCOL_VERSION,
            "selection_data": ["val_normal", "val_anomalous"],
            "internal_evaluation_data": ["eval_normal", "eval_anomalous"],
            "official_test_role": "descriptive_post_freeze_benchmark_only",
            "official_test_previously_observed_in_m10": True,
            "normal_scaling_used": False,
        },
        "hyperparameter_grid": GRID,
        "feature_ablation_reference": ablation["reference_configuration"],
        "threshold_policy": {
            "global": "maximize_validation_f1_subject_to_fpr_budget",
            "target_fpr": TARGET_FPR,
            "method_thresholds": {
                "methods": ["GET", "POST"],
                "min_validation_normal": 100,
                "min_validation_anomalous": 50,
                "fallback": ["PUT", "unknown"],
            },
        },
        "threshold_sensitivity_budgets": list(THRESHOLD_SENSITIVITY_BUDGETS),
        "bootstrap": {
            "iterations": bootstrap_payload["n_iterations"],
            "confidence": bootstrap_payload["confidence"],
            "reference_model": bootstrap_payload["reference_model"],
            "method": bootstrap_payload["method"],
        },
        "selected_profiles": {
            profile: {
                "model_id": selection_payload["profiles"][profile]["model_id"],
                "model_version": selection_payload["profiles"][profile]["model_version"],
                "selected_candidate_index": selection_payload["profiles"][profile][
                    "selected_candidate_index"
                ],
                "hyperparameters": selection_payload["profiles"][profile]["hyperparameters"],
                "global_threshold": selection_payload["profiles"][profile]["global_threshold"],
                "threshold_scheme": selection_payload["profiles"][profile]["threshold_scheme"],
                "selected_method_thresholds": selection_payload["profiles"][profile][
                    "selected_method_thresholds"
                ],
                "artifact": selection_payload["profiles"][profile]["artifact"],
            }
            for profile in (CORE_PROFILE, CORE_V2_PROFILE, EXTENDED_PROFILE)
        },
        "m10_baseline_artifacts_unchanged": {
            "core_artifact_sha256_before_after_equal": True,
            "core_artifact_sha256": actual_baseline_sha,
            "behavioral_artifact_sha256_before_after_equal": True,
            "behavioral_artifact_sha256": actual_behavioral_sha,
        },
        "outputs": [_file_entry(path) for path in sorted(unique_files, key=_relative)],
        "runtime_seconds": {
            **phases,
            "total_seconds": round(time.perf_counter() - run_started, 4),
        },
    }
    _write_json(MANIFEST_JSON, manifest)
    print(
        f"[M11] manifest written; total runtime {manifest['runtime_seconds']['total_seconds']:.1f}s"
    )


if __name__ == "__main__":
    main()
