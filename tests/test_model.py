"""Tests for training, metric computation, threshold calibration and persistence."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from src.feature_extractor import (
    CORE_FEATURE_COLUMNS,
    CORE_NUMERIC_FEATURES,
    CORE_PROFILE,
    extract_feature_frame,
)
from src.predictor import (
    BehavioralPredictor,
    InvalidRequestError,
    ModelArtifactError,
    Predictor,
)
from src.train_model import (
    DEFAULT_GRID,
    SCORE_DEFINITION,
    calibrate_threshold,
    compute_anomaly_scores,
    compute_binary_metrics,
    run_hyperparameter_search,
    train_core_model,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Metrics and calibration
# ---------------------------------------------------------------------------


def test_compute_binary_metrics_exact_confusion_and_rates() -> None:
    metrics = compute_binary_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.8], 0.5)
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tn"] == 1
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["tpr"] == 0.5
    assert metrics["specificity"] == 0.5
    assert metrics["fpr"] == 0.5
    assert metrics["f1_score"] == 0.5
    assert metrics["balanced_accuracy"] == 0.5
    assert metrics["roc_auc"] is not None and 0.0 <= metrics["roc_auc"] <= 1.0
    assert metrics["pr_auc"] is not None and 0.0 <= metrics["pr_auc"] <= 1.0


def test_compute_binary_metrics_strict_threshold_and_zero_denominators() -> None:
    boundary = compute_binary_metrics([0, 1], [0.5, 0.5], 0.5)
    assert boundary["tp"] == 0 and boundary["fp"] == 0 and boundary["fn"] == 1
    assert boundary["tn"] == 1
    assert boundary["precision"] == 0.0
    assert boundary["recall"] == 0.0
    assert boundary["f1_score"] == 0.0
    assert boundary["specificity"] == 1.0
    assert boundary["fpr"] == 0.0
    assert boundary["accuracy"] == 0.5

    all_positive = compute_binary_metrics([0, 1], [0.9, 0.9], 0.1)
    assert all_positive["tp"] == 1 and all_positive["fp"] == 1
    assert all_positive["tn"] == 0 and all_positive["fn"] == 0
    assert all_positive["precision"] == 0.5
    assert all_positive["recall"] == 1.0
    assert all_positive["specificity"] == 0.0
    assert all_positive["fpr"] == 1.0
    assert all_positive["balanced_accuracy"] == 0.5

    all_normal = compute_binary_metrics([0, 0], [0.1, 0.2], 0.5)
    assert all_normal["precision"] == 0.0
    assert all_normal["recall"] == 0.0
    assert all_normal["f1_score"] == 0.0
    assert all_normal["roc_auc"] is None
    assert all_normal["pr_auc"] is None
    assert all_normal["auc_defined"] is False


def test_compute_binary_metrics_single_positive_class_auc_undefined() -> None:
    metrics = compute_binary_metrics([1, 1], [0.2, 0.9], 0.5)
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
    assert metrics["balanced_accuracy"] == 0.0
    assert metrics["tp"] == 1 and metrics["fn"] == 1
    assert metrics["recall"] == 0.5
    assert metrics["precision"] == 1.0
    assert metrics["f1_score"] == pytest.approx(2 / 3)


def test_compute_binary_metrics_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_binary_metrics([], [], 0.5)
    with pytest.raises(ValueError):
        compute_binary_metrics([0, 1], [0.5], 0.5)
    with pytest.raises(ValueError):
        compute_binary_metrics([0, 2], [0.1, 0.2], 0.5)
    with pytest.raises(ValueError):
        compute_binary_metrics([0, 1], [0.1, float("nan")], 0.5)
    with pytest.raises(ValueError):
        compute_binary_metrics([0, 1], [0.1, 0.2], float("inf"))


def test_calibrate_threshold_respects_fpr_budget_and_strict_rule() -> None:
    scores_normal = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    scores_anomalous = np.array([0.35, 0.45, 0.55, 0.65])
    calibration = calibrate_threshold(scores_normal, scores_anomalous, target_fpr=0.2)
    assert calibration["threshold"] == pytest.approx(0.4)
    assert calibration["policy"] == "maximize_validation_f1_subject_to_fpr_budget"
    assert calibration["validation_fpr"] == pytest.approx(0.2)
    assert calibration["validation_tp"] == 3
    assert calibration["validation_fp"] == 1
    assert calibration["validation_fn"] == 1
    assert calibration["validation_tn"] == 4
    assert calibration["validation_precision"] == pytest.approx(0.75)
    assert calibration["validation_recall"] == pytest.approx(0.75)
    assert calibration["validation_f1_score"] == pytest.approx(0.75)

    metrics = compute_binary_metrics(
        [0, 0, 0, 0, 0, 1, 1, 1, 1],
        np.concatenate([scores_normal, scores_anomalous]),
        calibration["threshold"],
    )
    assert metrics["f1_score"] == pytest.approx(calibration["validation_f1_score"])
    assert metrics["fpr"] == pytest.approx(calibration["validation_fpr"])
    # Score exactly equal to the threshold is predicted normal (strict >).
    equal = compute_binary_metrics([1], [calibration["threshold"]], calibration["threshold"])
    assert equal["tp"] == 0 and equal["fn"] == 1


def test_calibrate_threshold_when_anomalies_score_lower() -> None:
    calibration = calibrate_threshold([0.1, 0.2], [0.05, 0.07], target_fpr=0.1)
    assert calibration["threshold"] == pytest.approx(0.2)
    assert calibration["validation_fp"] == 0
    assert calibration["validation_tp"] == 0
    assert calibration["validation_f1_score"] == 0.0


def test_calibrate_threshold_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        calibrate_threshold([0.1], [0.2], target_fpr=0.0)
    with pytest.raises(ValueError):
        calibrate_threshold([0.1], [0.2], target_fpr=1.0)
    with pytest.raises(ValueError):
        calibrate_threshold([], [0.2])
    with pytest.raises(ValueError):
        calibrate_threshold([0.1], [])
    with pytest.raises(ValueError):
        calibrate_threshold([0.1, float("nan")], [0.2])


# ---------------------------------------------------------------------------
# Hyperparameter search / training persistence
# ---------------------------------------------------------------------------


def _synthetic_core_arrays() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    normal_template = [
        {"method": "GET", "url": f"/tienda1/catalogo.jsp?categoria={i % 7}&pagina={i % 4}"}
        for i in range(80)
    ]
    val_normal = extract_feature_frame(
        [{"method": "GET", "url": f"/tienda1/catalogo.jsp?categoria={i % 5}"} for i in range(30)]
    )
    val_anomalous = extract_feature_frame(
        [
            {
                "method": "GET",
                "url": f"/tienda1/buscar.jsp?q=%27%20OR%201%3D1--&x=%3Cscript%3E{i}%3C/script%3E",
            }
            for i in range(20)
        ]
    )
    return extract_feature_frame(normal_template), val_normal, val_anomalous


def test_run_hyperparameter_search_selects_max_pr_auc_on_validation_only() -> None:
    train, val_normal, val_anomalous = _synthetic_core_arrays()
    grid = {
        "n_estimators": [15, 30],
        "max_samples": [1.0],
        "max_features": [1.0],
    }
    search = run_hyperparameter_search(
        train,
        val_normal,
        val_anomalous,
        profile=CORE_PROFILE,
        seed=7,
        target_fpr=0.1,
        grid=grid,
        n_jobs=1,
    )
    assert search["candidates_evaluated"] == 2
    assert len(search["candidates"]) == 2
    assert search["selection_metric"] == "validation_pr_auc (tie-break: validation_roc_auc)"
    # Selected candidate is the one with the highest validation PR-AUC (ROC-AUC tie-break).
    keys = []
    for candidate in search["candidates"]:
        metrics = candidate["validation_metrics"]
        keys.append(
            (
                metrics["pr_auc"] if metrics["pr_auc"] is not None else float("-inf"),
                metrics["roc_auc"] if metrics["roc_auc"] is not None else float("-inf"),
            )
        )
    expected_index = int(np.argmax([k for k in keys]))
    assert search["best_candidate_index"] == expected_index
    assert search["best_candidate"]["candidate_index"] == expected_index
    assert isinstance(search["best_pipeline"], Pipeline)
    assert search["best_candidate"]["validation_metrics"]["n_samples"] == 50
    # No test partition is involved: only validation normal/anomalous arrays are supplied.
    with pytest.raises(ValueError):
        run_hyperparameter_search(
            train, val_normal, val_anomalous, grid={"n_estimators": [10]}, n_jobs=1
        )


def test_train_core_model_persists_consistent_artifacts_and_reports(
    tiny_core_model: dict[str, object],
) -> None:
    models_dir: Path = tiny_core_model["models_dir"]  # type: ignore[assignment]
    metrics_dir: Path = tiny_core_model["metrics_dir"]  # type: ignore[assignment]
    artifact_path = models_dir / "isolation_forest.joblib"
    metadata_path = models_dir / "model_metadata.json"
    assert artifact_path.is_file()
    assert metadata_path.is_file()
    assert (metrics_dir / "validation_results.json").is_file()
    assert (metrics_dir / "validation_results.csv").is_file()
    assert (metrics_dir / "split_statistics.json").is_file()

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    bundle = joblib.load(artifact_path)
    assert isinstance(bundle, dict)
    for key in (
        "artifact_version",
        "model_version",
        "profile",
        "feature_schema_version",
        "feature_columns",
        "categorical_features",
        "numeric_features",
        "pipeline",
        "threshold",
        "threshold_direction",
        "score_definition",
        "random_seed",
        "training_rows",
        "trained_at_utc",
    ):
        assert key in bundle
    assert bundle["profile"] == CORE_PROFILE
    assert bundle["model_version"] == "1.0.0"
    assert bundle["feature_columns"] == list(CORE_FEATURE_COLUMNS)
    assert bundle["numeric_features"] == list(CORE_NUMERIC_FEATURES)
    assert bundle["threshold_direction"] == "greater_than"
    assert bundle["score_definition"] == SCORE_DEFINITION
    assert metadata["artifact"]["sha256"] == _sha256(artifact_path)
    assert metadata["artifact"]["size_bytes"] == artifact_path.stat().st_size
    assert metadata["threshold"] == bundle["threshold"]
    assert metadata["profile"] == CORE_PROFILE
    assert metadata["feature_schema_version"] == "1.0"
    assert metadata["training"]["numeric_scaling"] is False
    assert metadata["training"]["training_anomalous_rows"] == 0
    assert metadata["dataset"]["test_partitions_used_during_training"] is False
    assert metadata["validation_metrics"]["n_samples"] == (
        metadata["training"]["validation_normal_rows"]
        + metadata["training"]["validation_anomalous_rows"]
    )

    pipeline = bundle["pipeline"]
    assert isinstance(pipeline, Pipeline)
    assert isinstance(pipeline.named_steps["preprocessor"], ColumnTransformer)
    assert isinstance(pipeline.named_steps["model"], IsolationForest)
    assert metadata["preprocessor_output_features"] == [
        str(name) for name in pipeline.named_steps["preprocessor"].get_feature_names_out()
    ]
    assert metadata["validation_metrics"]["decision_rule"].startswith("predicted anomaly iff")

    validation_results = json.loads(
        (metrics_dir / "validation_results.json").read_text(encoding="utf-8")
    )
    assert validation_results["candidates_evaluated"] == 4
    assert validation_results["grid"] == {
        "n_estimators": [20, 40],
        "max_samples": [0.5, 1.0],
        "max_features": [1.0],
    }
    assert (
        validation_results["best_candidate_index"]
        == metadata["hyperparameter_selection"]["best_candidate_index"]
    )
    assert validation_results["best_threshold"] == metadata["threshold"]
    assert len(validation_results["candidates"]) == 4
    csv = pd.read_csv(metrics_dir / "validation_results.csv")
    assert len(csv) == 4
    assert csv["selected"].sum() == 1
    assert {
        "validation_precision",
        "validation_recall",
        "validation_f1_score",
        "validation_fpr",
    } <= set(csv.columns)

    scaling_check = metadata["scaling_check"]
    assert scaling_check["production_uses_numeric_scaling"] is False
    assert scaling_check["scores_equal_within_1e-12"] is True
    assert scaling_check["max_abs_score_difference"] <= 1e-12

    sensitivity = {entry["contamination"]: entry for entry in metadata["contamination_sensitivity"]}
    assert set(sensitivity) == {"auto", 0.01, 0.05, 0.1}
    for entry in sensitivity.values():
        assert entry["max_abs_score_diff_vs_selected"] <= 1e-12
    # contamination changes only the built-in threshold/offset, not the fitted scores.
    assert sensitivity["auto"]["builtin_threshold"] == pytest.approx(0.5)
    assert len({round(entry["builtin_threshold"], 8) for entry in sensitivity.values()}) > 1

    assert metadata["training_environment"]["scikit-learn"]
    assert metadata["known_limitations"]
    assert len(metadata["references"]) >= 4


def test_train_core_model_is_deterministic_with_same_seed(
    tiny_core_model: dict[str, object], tmp_path: Path
) -> None:
    raw_dir: Path = tiny_core_model["raw_dir"]  # type: ignore[assignment]
    grid = {"n_estimators": [20], "max_samples": [0.5], "max_features": [1.0]}
    first = train_core_model(
        raw_dir=raw_dir,
        models_dir=tmp_path / "m1",
        metrics_dir=tmp_path / "r1",
        seed=42,
        n_jobs=1,
        run_checks=False,
        grid=grid,
    )
    second = train_core_model(
        raw_dir=raw_dir,
        models_dir=tmp_path / "m2",
        metrics_dir=tmp_path / "r2",
        seed=42,
        n_jobs=1,
        run_checks=False,
        grid=grid,
    )
    assert first["metadata"]["threshold"] == second["metadata"]["threshold"]
    assert first["metadata"]["validation_metrics"] == second["metadata"]["validation_metrics"]
    predictor_one = Predictor(tmp_path / "m1")
    predictor_two = Predictor(tmp_path / "m2")
    requests = [
        {"method": "GET", "url": "/tienda1/publico/catalogo.jsp?categoria=3&pagina=1"},
        {"method": "POST", "url": "/tienda1/publico/anadir.jsp?id=2"},
        {"method": "PUT", "url": "/tienda1/api/item?id=9"},
    ]
    assert predictor_one.predict_batch(requests) == predictor_two.predict_batch(requests)


def test_default_grid_is_well_formed() -> None:
    assert set(DEFAULT_GRID) == {"n_estimators", "max_samples", "max_features"}
    assert 100 in DEFAULT_GRID["n_estimators"]
    assert "auto" in DEFAULT_GRID["max_samples"]
    assert 1.0 in DEFAULT_GRID["max_features"]


# ---------------------------------------------------------------------------
# Predictor API (request-schema-v1 -> prediction-result-v1)
# ---------------------------------------------------------------------------


def test_predictor_output_contract_and_score_direction(
    tiny_core_model: dict[str, object],
) -> None:
    models_dir: Path = tiny_core_model["models_dir"]  # type: ignore[assignment]
    predictor = Predictor(models_dir)
    assert predictor.profile == CORE_PROFILE
    assert predictor.model_version == "1.0.0"
    metadata = predictor.metadata
    assert predictor.threshold == metadata["threshold"]

    payload_request = {
        "method": "GET",
        "url": "/tienda1/publico/producto.jsp?id=1%20UNION%20SELECT%20usuario,clave%20FROM%20usuarios--",
    }
    result = predictor.predict(payload_request)
    assert set(result) == {
        "anomaly_score",
        "threshold",
        "is_anomaly",
        "label",
        "model_version",
        "profile",
    }
    assert isinstance(result["anomaly_score"], float)
    assert isinstance(result["threshold"], float)
    assert isinstance(result["is_anomaly"], bool)
    assert result["threshold"] == predictor.threshold
    assert result["model_version"] == "1.0.0"
    assert result["profile"] == CORE_PROFILE
    assert result["is_anomaly"] is (result["anomaly_score"] > result["threshold"])
    assert result["label"] == ("anomaly" if result["is_anomaly"] else "normal")
    assert math.isfinite(result["anomaly_score"])
    json.dumps(result)  # all values must be plain JSON-serializable Python types

    # Threshold equality must be treated as normal (strict >).
    threshold_probe = Predictor(models_dir)
    threshold_probe._threshold = result["anomaly_score"]  # noqa: SLF001 - boundary unit test
    boundary = threshold_probe.predict(payload_request)
    assert boundary["is_anomaly"] is False
    assert boundary["label"] == "normal"

    # Metadata property returns a defensive copy.
    metadata["threshold"] = -999.0
    assert predictor.metadata["threshold"] != -999.0


def test_predict_batch_preserves_order_and_matches_single_predictions(
    tiny_core_model: dict[str, object],
) -> None:
    models_dir: Path = tiny_core_model["models_dir"]  # type: ignore[assignment]
    predictor = Predictor(models_dir)
    requests = [
        {"method": "GET", "url": "/tienda1/index.jsp"},
        {"method": "POST", "url": "/tienda1/publico/anadir.jsp?id=2"},
        {
            "method": "GET",
            "url": "http://localhost:8080/tienda1/publico/catalogo.jsp?categoria=%27%20OR%201%3D1--",
        },
        {"method": "PUT", "url": "/tienda1/api/items/42"},
    ]
    batch = predictor.predict_batch(requests)
    assert len(batch) == len(requests)
    assert batch == [predictor.predict(request) for request in requests]
    assert predictor.predict_batch([]) == []
    # Generator inputs are accepted as well.
    assert predictor.predict_batch(iter(requests)) == batch


def test_core_predictor_ignores_optional_fields_and_extra_keys(
    tiny_core_model: dict[str, object],
) -> None:
    models_dir: Path = tiny_core_model["models_dir"]  # type: ignore[assignment]
    predictor = Predictor(models_dir)
    base = {"method": "GET", "url": "/tienda1/publico/catalogo.jsp?categoria=2"}
    rich = {
        **base,
        "timestamp": "2026-12-16T10:15:30+03:00",
        "client_ip": "192.0.2.10",
        "status_code": 404,
        "request_length": 321,
        "body": "q=1",
        "user_agent": "Mozilla/5.0",
        "request_rate": 42.0,
        "failed_request_ratio": 0.9,
        "label": "anomaly",
        "category": "sql_injection",
        "scenario_id": "ignored",
    }
    assert predictor.predict(rich) == predictor.predict(base)
    # Method is case-insensitive and normalized to uppercase.
    assert predictor.predict({"method": "get", "url": base["url"]}) == predictor.predict(base)
    # Absolute and origin URL forms are equivalent.
    absolute = {
        "method": "GET",
        "url": f"http://localhost:8080{base['url']}",
    }
    assert predictor.predict(absolute) == predictor.predict(base)
    # Unseen method at training time (PUT one-hot all-zero) is scored without error.
    unseen = predictor.predict({"method": "PUT", "url": "/tienda1/api/items/42"})
    assert unseen["profile"] == CORE_PROFILE
    assert isinstance(unseen["anomaly_score"], float)


def test_predictor_validation_errors_are_turkish_and_atomic(
    tiny_core_model: dict[str, object],
) -> None:
    models_dir: Path = tiny_core_model["models_dir"]  # type: ignore[assignment]
    predictor = Predictor(models_dir)

    with pytest.raises(InvalidRequestError) as single_error:
        predictor.predict({"method": "GET"})
    assert "url" in str(single_error.value)
    assert not str(single_error.value).startswith("Kayıt #")

    with pytest.raises(InvalidRequestError, match=r"Kayıt #1: 'url' alanı"):
        predictor.predict_batch(
            [
                {"method": "GET", "url": "/ok"},
                {"method": "GET", "url": ""},
                {"method": "GET", "url": "/never-scored"},
            ]
        )
    with pytest.raises(InvalidRequestError, match="predict_batch"):
        predictor.predict_batch({"method": "GET", "url": "/ok"})  # type: ignore[arg-type]
    with pytest.raises(InvalidRequestError):
        predictor.predict({"method": "GET", "url": "/ok", "client_ip": "not-an-ip"})  # type: ignore[arg-type]
    with pytest.raises(InvalidRequestError):
        predictor.predict("not-a-mapping")  # type: ignore[arg-type]


def test_predictor_serialization_parity_and_reload(
    tiny_core_model: dict[str, object], tmp_path: Path
) -> None:
    models_dir: Path = tiny_core_model["models_dir"]  # type: ignore[assignment]
    predictor = Predictor(models_dir)
    requests = [
        {"method": "GET", "url": "/tienda1/index.jsp"},
        {"method": "GET", "url": "/tienda1/publico/buscar.jsp?q=%3Cscript%3Ealert(1)%3C/script%3E"},
        {"method": "POST", "url": "/tienda1/publico/anadir.jsp?id=2"},
    ]
    reloaded = Predictor(models_dir)
    assert predictor.predict_batch(requests) == reloaded.predict_batch(requests)

    # Scores from the persisted pipeline equal predictor outputs and bundle threshold is used.
    artifact_path = models_dir / "isolation_forest.joblib"
    bundle = joblib.load(artifact_path)
    features = extract_feature_frame(requests, profile=CORE_PROFILE)
    raw_scores = -bundle["pipeline"].score_samples(features)
    outputs = predictor.predict_batch(requests)
    np.testing.assert_allclose(
        [output["anomaly_score"] for output in outputs], raw_scores, rtol=0.0, atol=1e-15
    )
    assert all(output["threshold"] == bundle["threshold"] for output in outputs)

    # Re-saving/reloading the bundle in another directory preserves predictions.
    copy_dir = tmp_path / "models_copy"
    shutil.copytree(models_dir, copy_dir)
    assert Predictor(copy_dir).predict_batch(requests) == outputs


def test_predictor_artifact_errors(tiny_core_model: dict[str, object], tmp_path: Path) -> None:
    models_dir: Path = tiny_core_model["models_dir"]  # type: ignore[assignment]

    with pytest.raises(ModelArtifactError, match="bulunamadı"):
        Predictor(tmp_path / "does-not-exist")

    # Profile mismatch: behavioral predictor on core artifacts renamed for its loader.
    profile_dir = tmp_path / "profile_mismatch"
    profile_dir.mkdir()
    shutil.copy2(
        models_dir / "isolation_forest.joblib", profile_dir / "isolation_forest_behavioral.joblib"
    )
    shutil.copy2(models_dir / "model_metadata.json", profile_dir / "model_metadata_behavioral.json")
    with pytest.raises(ModelArtifactError, match="profil"):
        BehavioralPredictor(profile_dir)
    # BehavioralPredictor on a directory that lacks its artifact reports the missing file.
    with pytest.raises(ModelArtifactError, match="bulunamadı"):
        BehavioralPredictor(models_dir)

    # Tampered artifact bytes are detected by SHA-256 verification.
    tampered = tmp_path / "tampered"
    shutil.copytree(models_dir, tampered)
    artifact_path = tampered / "isolation_forest.joblib"
    data = bytearray(artifact_path.read_bytes())
    data[0] ^= 0xFF
    artifact_path.write_bytes(bytes(data))
    with pytest.raises(ModelArtifactError, match="SHA-256"):
        Predictor(tampered)

    # Invalid metadata JSON.
    bad_json = tmp_path / "bad_json"
    shutil.copytree(models_dir, bad_json)
    (bad_json / "model_metadata.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ModelArtifactError, match="metadata"):
        Predictor(bad_json)

    # Metadata threshold mismatch with the artifact.
    bad_threshold = tmp_path / "bad_threshold"
    shutil.copytree(models_dir, bad_threshold)
    metadata_file = bad_threshold / "model_metadata.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    metadata["threshold"] = float(metadata["threshold"]) - 0.01
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ModelArtifactError, match="eşik"):
        Predictor(bad_threshold)

    # Missing metadata file.
    missing_meta = tmp_path / "missing_meta"
    shutil.copytree(models_dir, missing_meta)
    (missing_meta / "model_metadata.json").unlink()
    with pytest.raises(ModelArtifactError, match="metadata"):
        Predictor(missing_meta)

    # Corrupt bundle with matching metadata hash.
    bad_bundle = tmp_path / "bad_bundle"
    shutil.copytree(models_dir, bad_bundle)
    bundle_path = bad_bundle / "isolation_forest.joblib"
    joblib.dump({"artifact_version": "1"}, bundle_path)
    meta_file = bad_bundle / "model_metadata.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["artifact"]["sha256"] = _sha256(bundle_path)
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ModelArtifactError, match="eksik alanlar"):
        Predictor(bad_bundle)


def test_compute_anomaly_scores_matches_score_samples_and_validates(
    tiny_core_model: dict[str, object],
) -> None:
    models_dir: Path = tiny_core_model["models_dir"]  # type: ignore[assignment]
    bundle = joblib.load(models_dir / "isolation_forest.joblib")
    pipeline = bundle["pipeline"]
    features = extract_feature_frame([{"method": "GET", "url": "/tienda1/index.jsp"}])
    expected = -pipeline.score_samples(features)
    np.testing.assert_allclose(compute_anomaly_scores(pipeline, features), expected)
    with pytest.raises(TypeError):
        compute_anomaly_scores(pipeline, features.to_numpy())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_anomaly_scores("not-a-pipeline", features)  # type: ignore[arg-type]
