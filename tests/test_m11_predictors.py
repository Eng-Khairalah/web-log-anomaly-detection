"""Tests for M11 candidate profiles, predictors and per-method thresholds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from src.feature_extractor import (
    BEHAVIORAL_PROFILE,
    CORE_PROFILE,
    CORE_V2_PROFILE,
    EXTENDED_PROFILE,
    extract_feature_frame,
    feature_columns_for_profile,
    feature_schema_version_for_profile,
    numeric_features_for_profile,
)
from src.predictor import (
    PREDICTOR_CLASSES,
    BehavioralPredictor,
    CoreHttpV2Predictor,
    ExtendedHttpPredictor,
    InvalidRequestError,
    ModelArtifactError,
    Predictor,
    select_predictor,
)
from src.preprocessor import build_preprocessor


def _training_requests(profile: str) -> list[dict[str, str]]:
    requests: list[dict[str, str]] = []
    for index in range(40):
        if index % 3 == 0:
            requests.append(
                {
                    "method": "POST",
                    "url": f"/tienda1/publico/anadir.jsp?id={index % 5}",
                    "body": f"nombre=Producto{index}&precio={10 + index}",
                }
            )
        else:
            requests.append(
                {
                    "method": "GET",
                    "url": f"/tienda1/publico/catalogo.jsp?categoria={index % 4}&pagina=1",
                    "body": "",
                }
            )
    if profile == EXTENDED_PROFILE:
        for request in requests:
            request.setdefault("body", "")
    return requests


def _write_candidate_model(
    model_dir: Path,
    predictor_class: type[CoreHttpV2Predictor] | type[ExtendedHttpPredictor],
    *,
    model_version: str,
    method_thresholds: dict[str, float] | None = None,
    metadata_override: dict[str, object] | None = None,
    bundle_override: dict[str, object] | None = None,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    profile = predictor_class.EXPECTED_PROFILE
    requests = _training_requests(profile)
    features = extract_feature_frame(requests, profile=profile)
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(profile)),
            (
                "model",
                IsolationForest(
                    n_estimators=10,
                    max_samples=1.0,
                    max_features=1.0,
                    contamination="auto",
                    bootstrap=False,
                    random_state=7,
                    n_jobs=1,
                ),
            ),
        ]
    )
    pipeline.fit(features)
    feature_columns = list(feature_columns_for_profile(profile))
    numeric_features = list(numeric_features_for_profile(profile))
    preprocessor_names = [
        str(name) for name in pipeline.named_steps["preprocessor"].get_feature_names_out()
    ]
    bundle: dict[str, object] = {
        "artifact_version": "1",
        "model_version": model_version,
        "profile": profile,
        "feature_schema_version": feature_schema_version_for_profile(profile),
        "feature_columns": feature_columns,
        "categorical_features": ["method"],
        "numeric_features": numeric_features,
        "preprocessor_output_features": preprocessor_names,
        "pipeline": pipeline,
        "threshold": 0.5,
        "threshold_direction": "greater_than",
    }
    if method_thresholds is not None:
        bundle["method_thresholds"] = dict(method_thresholds)
    if bundle_override:
        bundle.update(bundle_override)
    artifact_path = model_dir / predictor_class.ARTIFACT_FILENAME
    joblib.dump(bundle, artifact_path)

    metadata: dict[str, object] = {
        "artifact_version": "1",
        "model_version": model_version,
        "profile": profile,
        "feature_schema_version": feature_schema_version_for_profile(profile),
        "threshold": 0.5,
        "feature_columns": feature_columns,
        "artifact": {
            "file": predictor_class.ARTIFACT_FILENAME,
            "sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
            "size_bytes": artifact_path.stat().st_size,
        },
    }
    if method_thresholds is not None:
        metadata["method_thresholds"] = dict(method_thresholds)
    if metadata_override:
        metadata.update(metadata_override)
    (model_dir / predictor_class.METADATA_FILENAME).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return model_dir


def test_predictor_registry_preserves_default_and_adds_explicit_candidates() -> None:
    assert PREDICTOR_CLASSES[CORE_PROFILE] is Predictor
    assert PREDICTOR_CLASSES[BEHAVIORAL_PROFILE] is BehavioralPredictor
    assert PREDICTOR_CLASSES[CORE_V2_PROFILE] is CoreHttpV2Predictor
    assert PREDICTOR_CLASSES[EXTENDED_PROFILE] is ExtendedHttpPredictor
    with pytest.raises(ValueError, match="Desteklenmeyen"):
        select_predictor("unknown-profile")
    # Explicit selection returns the matching predictor class.
    assert Predictor.EXPECTED_PROFILE == CORE_PROFILE
    assert CoreHttpV2Predictor.DEFAULT_MODEL_VERSION == "2.0.0-candidate"
    assert ExtendedHttpPredictor.DEFAULT_MODEL_VERSION == "1.0.0-extended-candidate"


def test_core_v2_predictor_scores_without_body_and_matches_pipeline(tmp_path: Path) -> None:
    model_dir = _write_candidate_model(
        tmp_path / "core_v2",
        CoreHttpV2Predictor,
        model_version="2.0.0-candidate",
    )
    predictor = select_predictor(CORE_V2_PROFILE, model_dir=model_dir)
    assert isinstance(predictor, CoreHttpV2Predictor)
    assert predictor.profile == CORE_V2_PROFILE
    assert predictor.method_thresholds == {}

    request = {"method": "GET", "url": "/tienda1/publico/buscar.jsp?q=%27%3Btest"}
    result = predictor.predict(request)
    assert set(result) == {
        "anomaly_score",
        "threshold",
        "is_anomaly",
        "label",
        "model_version",
        "profile",
    }
    assert result["profile"] == CORE_V2_PROFILE
    assert result["model_version"] == "2.0.0-candidate"
    assert result["threshold"] == predictor.threshold == 0.5
    assert result["is_anomaly"] is (result["anomaly_score"] > 0.5)

    features = extract_feature_frame([request], profile=CORE_V2_PROFILE)
    bundle = joblib.load(model_dir / CoreHttpV2Predictor.ARTIFACT_FILENAME)
    raw_score = float(-bundle["pipeline"].score_samples(features)[0])
    assert result["anomaly_score"] == pytest.approx(raw_score, abs=1e-15)


def test_extended_predictor_requires_explicit_body_atomic_batch(tmp_path: Path) -> None:
    model_dir = _write_candidate_model(
        tmp_path / "extended",
        ExtendedHttpPredictor,
        model_version="1.0.0-extended-candidate",
    )
    predictor = ExtendedHttpPredictor(model_dir)
    assert predictor.profile == EXTENDED_PROFILE

    with pytest.raises(InvalidRequestError, match="body"):
        predictor.predict({"method": "GET", "url": "/a"})
    with pytest.raises(InvalidRequestError, match="body"):
        predictor.predict({"method": "GET", "url": "/a", "body": None})
    with pytest.raises(InvalidRequestError, match="body"):
        predictor.predict({"method": "GET", "url": "/a", "body": 123})

    empty_body = predictor.predict({"method": "GET", "url": "/a", "body": ""})
    assert empty_body["profile"] == EXTENDED_PROFILE
    assert isinstance(empty_body["anomaly_score"], float)

    ok = {"method": "POST", "url": "/tienda1/publico/anadir.jsp?id=1", "body": "a=1"}
    with pytest.raises(InvalidRequestError, match=r"Kayıt #1"):
        predictor.predict_batch([ok, {"method": "GET", "url": "/a"}])
    assert predictor.predict_batch([ok]) == [predictor.predict(ok)]


def test_method_thresholds_are_applied_with_global_fallback(tmp_path: Path) -> None:
    thresholds = {"GET": -1000.0, "POST": 1000.0}
    model_dir = _write_candidate_model(
        tmp_path / "extended_thresholds",
        ExtendedHttpPredictor,
        model_version="1.0.0-extended-candidate",
        method_thresholds=thresholds,
    )
    predictor = ExtendedHttpPredictor(model_dir)
    assert predictor.threshold == 0.5
    assert predictor.method_thresholds == thresholds

    requests = [
        {"method": "get", "url": "/tienda1/publico/catalogo.jsp?id=1", "body": ""},
        {"method": "POST", "url": "/tienda1/publico/anadir.jsp?id=1", "body": "precio=1"},
        {"method": "PUT", "url": "/tienda1/api/items/7", "body": "id=7"},
    ]
    batch = predictor.predict_batch(requests)
    assert [item["threshold"] for item in batch] == [-1000.0, 1000.0, 0.5]
    assert batch[0]["is_anomaly"] is True
    assert batch[1]["is_anomaly"] is False
    assert batch[2]["is_anomaly"] is (batch[2]["anomaly_score"] > 0.5)
    for item in batch:
        assert item["is_anomaly"] is (item["anomaly_score"] > item["threshold"])
        assert item["label"] == ("anomaly" if item["is_anomaly"] else "normal")
        json.dumps(item)

    # Defensive copy of per-method thresholds.
    copied = predictor.method_thresholds
    copied["GET"] = 42.0
    assert predictor.method_thresholds["GET"] == -1000.0


def test_method_threshold_metadata_mismatch_is_rejected(tmp_path: Path) -> None:
    mismatch_dir = _write_candidate_model(
        tmp_path / "mismatch",
        ExtendedHttpPredictor,
        model_version="1.0.0-extended-candidate",
        method_thresholds={"GET": 0.2, "POST": 0.4},
        metadata_override={"method_thresholds": {"GET": 0.3, "POST": 0.4}},
    )
    with pytest.raises(ModelArtifactError, match="eşi"):
        ExtendedHttpPredictor(mismatch_dir)

    missing_meta_dir = _write_candidate_model(
        tmp_path / "missing_meta_thresholds",
        ExtendedHttpPredictor,
        model_version="1.0.0-extended-candidate",
        method_thresholds={"GET": 0.2},
        metadata_override={"method_thresholds": None},
    )
    with pytest.raises(ModelArtifactError, match="method_thresholds"):
        ExtendedHttpPredictor(missing_meta_dir)


MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def test_committed_m11_artifacts_load_and_metadata_is_consistent() -> None:
    default = Predictor(MODELS_DIR)
    assert default.profile == CORE_PROFILE
    assert default.model_version == "1.0.0"
    assert default.threshold == pytest.approx(0.5384403345598547)
    assert default.method_thresholds == {}
    assert default.metadata["feature_schema_version"] == "1.0"

    specs = {
        CORE_V2_PROFILE: (CoreHttpV2Predictor, "2.0.0-candidate"),
        EXTENDED_PROFILE: (ExtendedHttpPredictor, "1.0.0-extended-candidate"),
    }
    for profile, (expected_cls, expected_version) in specs.items():
        predictor = select_predictor(profile, model_dir=MODELS_DIR)
        assert type(predictor) is expected_cls
        assert predictor.profile == profile
        assert predictor.model_version == expected_version
        metadata = predictor.metadata
        assert metadata["feature_schema_version"] == "1.1"
        assert predictor.threshold == pytest.approx(metadata["threshold"])
        assert predictor.method_thresholds == metadata["method_thresholds"]
        assert set(predictor.method_thresholds) == {"GET", "POST"}
        artifact_path = MODELS_DIR / metadata["artifact"]["file"]
        assert artifact_path.stat().st_size == metadata["artifact"]["size_bytes"]
        assert (
            hashlib.sha256(artifact_path.read_bytes()).hexdigest() == metadata["artifact"]["sha256"]
        )


def test_committed_candidate_predictors_apply_effective_thresholds() -> None:
    extended = ExtendedHttpPredictor(MODELS_DIR)
    with pytest.raises(InvalidRequestError, match="body"):
        extended.predict({"method": "GET", "url": "/tienda1/index.jsp"})
    results = extended.predict_batch(
        [
            {"method": "GET", "url": "/tienda1/index.jsp", "body": ""},
            {
                "method": "POST",
                "url": "/tienda1/publico/anadir.jsp?id=3",
                "body": "nombre=%3Cscript%3Ealert(1)%3C/script%3E",
            },
        ]
    )
    assert [item["threshold"] for item in results] == [
        extended.method_thresholds["GET"],
        extended.method_thresholds["POST"],
    ]
    for item in results:
        assert item["is_anomaly"] is (item["anomaly_score"] > item["threshold"])
        assert item["profile"] == EXTENDED_PROFILE
        assert set(item) == {
            "anomaly_score",
            "threshold",
            "is_anomaly",
            "label",
            "model_version",
            "profile",
        }
