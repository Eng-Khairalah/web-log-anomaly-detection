"""Prediction API for Person 2 integration (``request-schema-v1`` input).

``Predictor`` wraps the primary CSIC-trained ``core-http-v1`` Isolation Forest
artifact; ``BehavioralPredictor`` wraps the supplementary synthetic-only
``behavioral-v1`` artifact. Both validate every request, use the same feature
extraction path as training (``src.feature_extractor.extract_feature_frame``),
and return ``prediction-result-v1`` dictionaries.

Security note
-------------
Joblib artifacts are pickle-based. Only trusted local artifacts produced by
``python -m src.train_model`` should be loaded; never load artifacts from
untrusted sources. This class verifies the SHA-256 recorded in the metadata
JSON against the artifact bytes and validates schema/version consistency before
scoring.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from src.feature_extractor import (
    BEHAVIORAL_PROFILE,
    CORE_PROFILE,
    CORE_V2_PROFILE,
    EXTENDED_PROFILE,
    InvalidRequestError,
    extract_feature_frame,
    feature_columns_for_profile,
    feature_schema_version_for_profile,
    numeric_features_for_profile,
    validate_request_record,
)

__all__ = [
    "BehavioralPredictor",
    "CoreHttpV2Predictor",
    "DEFAULT_MODEL_DIR",
    "ExtendedHttpPredictor",
    "InvalidRequestError",
    "ModelArtifactError",
    "PREDICTOR_CLASSES",
    "Predictor",
    "select_predictor",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = REPO_ROOT / "models"
ARTIFACT_VERSION = "1"


class ModelArtifactError(RuntimeError):
    """Raised when a model artifact or its metadata is missing, corrupt or inconsistent."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


class _BasePredictor:
    """Shared artifact loading/validation and prediction logic."""

    EXPECTED_PROFILE: str = CORE_PROFILE
    DEFAULT_MODEL_VERSION: str = "1.0.0"
    ARTIFACT_FILENAME: str = "isolation_forest.joblib"
    METADATA_FILENAME: str = "model_metadata.json"

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self._model_dir = Path(DEFAULT_MODEL_DIR if model_dir is None else model_dir)
        self._artifact_path = self._model_dir / self.ARTIFACT_FILENAME
        self._metadata_path = self._model_dir / self.METADATA_FILENAME
        self._load_and_validate()

    # ------------------------------------------------------------------ loading
    def _error(self, message: str) -> ModelArtifactError:
        return ModelArtifactError(f"Model artefaktı yüklenemedi ({self._model_dir}): {message}")

    def _load_and_validate(self) -> None:
        if not self._model_dir.is_dir():
            raise self._error(
                "model dizini bulunamadı. Önce 'python -m src.train_model' çalıştırın."
            )
        if not self._artifact_path.is_file():
            raise self._error(f"model dosyası bulunamadı: {self._artifact_path.name}")
        if not self._metadata_path.is_file():
            raise self._error(f"metadata dosyası bulunamadı: {self._metadata_path.name}")

        try:
            metadata = json.loads(self._metadata_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise self._error("metadata JSON dosyası okunamadı veya geçersiz.") from exc
        if not isinstance(metadata, dict):
            raise self._error("metadata JSON bir nesne (object) olmalıdır.")

        artifact_meta = metadata.get("artifact")
        if not isinstance(artifact_meta, dict):
            raise self._error("metadata içinde 'artifact' bilgisi eksik.")
        expected_sha = artifact_meta.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise self._error("metadata içindeki artefakt SHA-256 değeri geçersiz.")
        try:
            actual_sha = _sha256_file(self._artifact_path)
        except OSError as exc:
            raise self._error("model dosyası okunamadı.") from exc
        if actual_sha.lower() != expected_sha.lower():
            raise self._error("model dosyası SHA-256 özeti metadata ile eşleşmiyor.")

        try:
            bundle = joblib.load(self._artifact_path)
        except Exception as exc:  # noqa: BLE001 - surface any unpickling failure uniformly
            raise self._error("Joblib model dosyası açılamadı veya bozuk.") from exc
        if not isinstance(bundle, dict):
            raise self._error("Joblib artefaktı beklenen sözlük yapısında değil.")

        required_keys = (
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
        )
        missing = [key for key in required_keys if key not in bundle]
        if missing:
            raise self._error("artefaktta eksik alanlar var: " + ", ".join(missing))

        if str(bundle["artifact_version"]) != ARTIFACT_VERSION:
            raise self._error(f"desteklenmeyen artefakt sürümü: {bundle['artifact_version']!r}.")
        profile = bundle["profile"]
        if profile != self.EXPECTED_PROFILE:
            raise self._error(
                f"artefakt profili {profile!r}; bu sınıf {self.EXPECTED_PROFILE!r} bekler."
            )
        expected_schema_version = feature_schema_version_for_profile(self.EXPECTED_PROFILE)
        if bundle["feature_schema_version"] != expected_schema_version:
            raise self._error(
                "artefakt özellik şeması sürümü kod ile uyumsuz: "
                f"{bundle['feature_schema_version']!r} != {expected_schema_version!r}."
            )
        if bundle["threshold_direction"] != "greater_than":
            raise self._error("desteklenmeyen eşik yönü; 'greater_than' bekleniyordu.")
        if not _is_finite_number(bundle["threshold"]):
            raise self._error("artefakttaki eşik değeri sonlu bir sayı değil.")

        expected_columns = list(feature_columns_for_profile(self.EXPECTED_PROFILE))
        if list(bundle["feature_columns"]) != expected_columns:
            raise self._error("artefakt özellik sütunları beklenen şema ile uyumsuz.")
        if list(bundle["categorical_features"]) != ["method"]:
            raise self._error("artefakt kategorik özellik listesi beklenen şema ile uyumsuz.")
        expected_numeric = list(numeric_features_for_profile(self.EXPECTED_PROFILE))
        if list(bundle["numeric_features"]) != expected_numeric:
            raise self._error("artefakt sayısal özellik listesi beklenen şema ile uyumsuz.")

        pipeline = bundle["pipeline"]
        if not isinstance(pipeline, Pipeline):
            raise self._error("artefakttaki 'pipeline' bir sklearn Pipeline değil.")
        if "preprocessor" not in pipeline.named_steps or "model" not in pipeline.named_steps:
            raise self._error("pipeline 'preprocessor' ve 'model' adımlarını içermelidir.")
        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]
        if not isinstance(preprocessor, ColumnTransformer):
            raise self._error("pipeline 'preprocessor' adımı ColumnTransformer değil.")
        if not isinstance(model, IsolationForest):
            raise self._error("pipeline 'model' adımı IsolationForest değil.")
        try:
            output_names = [str(name) for name in preprocessor.get_feature_names_out()]
        except Exception as exc:  # noqa: BLE001 - unfitted/broken preprocessor
            raise self._error("pipeline ön işleyicisi fit edilmemiş veya bozuk.") from exc
        if (
            "preprocessor_output_features" in bundle
            and list(bundle["preprocessor_output_features"]) != output_names
        ):
            raise self._error("artefakt ön işleyici çıktı özellikleri tutarsız.")
        if len(output_names) != int(getattr(model, "n_features_in_", -1)):
            raise self._error("pipeline ön işleyici çıktı sayısı model girdisiyle uyuşmuyor.")

        # Cross-check metadata JSON against the bundle.
        if metadata.get("model_version") != bundle["model_version"]:
            raise self._error("metadata model sürümü artefakt ile uyuşmuyor.")
        if metadata.get("profile") != bundle["profile"]:
            raise self._error("metadata profili artefakt ile uyuşmuyor.")
        if metadata.get("feature_schema_version") != bundle["feature_schema_version"]:
            raise self._error("metadata özellik şeması sürümü artefakt ile uyuşmuyor.")
        if list(metadata.get("feature_columns", [])) != expected_columns:
            raise self._error("metadata özellik sütunları artefakt ile uyuşmuyor.")
        meta_threshold = metadata.get("threshold")
        if not _is_finite_number(meta_threshold) or not math.isclose(
            float(meta_threshold), float(bundle["threshold"]), rel_tol=0.0, abs_tol=1e-12
        ):
            raise self._error("metadata eşik değeri artefakt ile uyuşmuyor.")
        if not isinstance(bundle["model_version"], str) or not bundle["model_version"].strip():
            raise self._error("artefakt model sürümü geçersiz.")

        method_thresholds = self._validate_method_thresholds(
            bundle.get("method_thresholds"), metadata.get("method_thresholds")
        )

        self._pipeline: Pipeline = pipeline
        self._threshold = float(bundle["threshold"])
        self._method_thresholds: dict[str, float] = method_thresholds
        self._model_version = str(bundle["model_version"])
        self._profile = str(bundle["profile"])
        self._metadata = metadata

    def _validate_method_thresholds(
        self, bundle_value: Any, metadata_value: Any
    ) -> dict[str, float]:
        """Validate optional per-method thresholds and cross-check metadata."""
        if bundle_value is None and metadata_value is None:
            return {}
        if not isinstance(bundle_value, Mapping):
            raise self._error("artefakttaki 'method_thresholds' bir nesne (mapping) olmalıdır.")
        if not isinstance(metadata_value, Mapping):
            raise self._error(
                "metadata içindeki 'method_thresholds' bir nesne (mapping) olmalıdır."
            )
        if set(bundle_value) != set(metadata_value):
            raise self._error("metadata metot eşikleri artefakt ile uyuşmuyor.")
        normalized: dict[str, float] = {}
        for raw_method, raw_threshold in bundle_value.items():
            if not isinstance(raw_method, str) or not raw_method.strip():
                raise self._error("metot eşiği anahtarı boş olmayan bir metin olmalıdır.")
            method_key = raw_method.strip().upper()
            if method_key in normalized:
                raise self._error("artefaktta yinelenen metot eşiği anahtarı var.")
            if not _is_finite_number(raw_threshold) or isinstance(raw_threshold, bool):
                raise self._error("artefakttaki metot eşiği sonlu bir sayı değil.")
            meta_threshold = metadata_value.get(raw_method)
            if meta_threshold is None:
                meta_threshold = metadata_value.get(method_key)
            if not _is_finite_number(meta_threshold) or not math.isclose(
                float(meta_threshold), float(raw_threshold), rel_tol=0.0, abs_tol=1e-12
            ):
                raise self._error("metadata metot eşiği artefakt ile uyuşmuyor.")
            normalized[method_key] = float(raw_threshold)
        return normalized

    # ---------------------------------------------------------------- properties
    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def profile(self) -> str:
        return self._profile

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def method_thresholds(self) -> dict[str, float]:
        """Return a copy of the optional per-method threshold overrides."""
        return dict(self._method_thresholds)

    @property
    def metadata(self) -> dict[str, Any]:
        """Return a deep copy of the validated metadata JSON."""
        return copy.deepcopy(self._metadata)

    def _threshold_for_method(self, method: Any) -> float:
        key = str(method).strip().upper()
        return float(self._method_thresholds.get(key, self._threshold))

    # ---------------------------------------------------------------- prediction
    def _score_features(self, features: pd.DataFrame) -> list[dict[str, Any]]:
        if features.empty:
            return []
        scores = -np.asarray(self._pipeline.score_samples(features), dtype=np.float64)
        methods = features["method"].astype(str).tolist()
        results: list[dict[str, Any]] = []
        for raw_score, method in zip(scores, methods, strict=True):
            score = float(raw_score)
            if not math.isfinite(score):
                raise self._error("model sonlu olmayan bir anomali skoru üretti.")
            threshold = self._threshold_for_method(method)
            is_anomaly = bool(score > threshold)
            results.append(
                {
                    "anomaly_score": score,
                    "threshold": threshold,
                    "is_anomaly": is_anomaly,
                    "label": "anomaly" if is_anomaly else "normal",
                    "model_version": self._model_version,
                    "profile": self._profile,
                }
            )
        return results

    def predict(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and score one ``request-schema-v1`` mapping."""
        if not isinstance(request, Mapping):
            raise InvalidRequestError("İstek kaydı bir sözlük (mapping) olmalıdır.")
        validated = validate_request_record(request, profile=self._profile)
        features = extract_feature_frame([validated], profile=self._profile)
        return self._score_features(features)[0]

    def predict_batch(self, requests: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Validate all records first, then score them batch-wise preserving order."""
        if isinstance(requests, (Mapping, str, bytes, bytearray)):
            raise InvalidRequestError(
                "predict_batch bir istek kaydı listesi bekler; tek kayıt için predict kullanın."
            )
        try:
            items = list(requests)
        except TypeError as exc:
            raise InvalidRequestError("predict_batch bir istek kaydı listesi bekler.") from exc
        if not items:
            return []
        features = extract_feature_frame(items, profile=self._profile)
        return self._score_features(features)


class Predictor(_BasePredictor):
    """Primary model predictor (profile ``core-http-v1``, trained on CSIC 2010)."""

    EXPECTED_PROFILE = CORE_PROFILE
    DEFAULT_MODEL_VERSION = "1.0.0"
    ARTIFACT_FILENAME = "isolation_forest.joblib"
    METADATA_FILENAME = "model_metadata.json"


class BehavioralPredictor(_BasePredictor):
    """Supplementary synthetic-only predictor (profile ``behavioral-v1``)."""

    EXPECTED_PROFILE = BEHAVIORAL_PROFILE
    DEFAULT_MODEL_VERSION = "1.0.0-behavioral"
    ARTIFACT_FILENAME = "isolation_forest_behavioral.joblib"
    METADATA_FILENAME = "model_metadata_behavioral.json"


class CoreHttpV2Predictor(_BasePredictor):
    """M11 access-log-compatible candidate predictor (profile ``core-http-v2``)."""

    EXPECTED_PROFILE = CORE_V2_PROFILE
    DEFAULT_MODEL_VERSION = "2.0.0-candidate"
    ARTIFACT_FILENAME = "isolation_forest_core_v2.joblib"
    METADATA_FILENAME = "model_metadata_core_v2.json"


class ExtendedHttpPredictor(_BasePredictor):
    """M11 body-aware candidate predictor (profile ``extended-http-v1``).

    Requires an explicitly supplied ``body`` string (empty string allowed) on
    every request; missing or null bodies are rejected.
    """

    EXPECTED_PROFILE = EXTENDED_PROFILE
    DEFAULT_MODEL_VERSION = "1.0.0-extended-candidate"
    ARTIFACT_FILENAME = "isolation_forest_extended.joblib"
    METADATA_FILENAME = "model_metadata_extended.json"


PREDICTOR_CLASSES: dict[str, type[_BasePredictor]] = {
    CORE_PROFILE: Predictor,
    BEHAVIORAL_PROFILE: BehavioralPredictor,
    CORE_V2_PROFILE: CoreHttpV2Predictor,
    EXTENDED_PROFILE: ExtendedHttpPredictor,
}


def select_predictor(
    profile: str = CORE_PROFILE,
    model_dir: str | Path | None = None,
) -> _BasePredictor:
    """Explicitly select a predictor by profile name.

    The default remains ``core-http-v1`` (``Predictor``); M11 candidates are
    never selected implicitly.
    """
    predictor_class = PREDICTOR_CLASSES.get(profile)
    if predictor_class is None:
        supported = ", ".join(PREDICTOR_CLASSES)
        raise ValueError(f"Desteklenmeyen tahminci profili: {profile!r}. Desteklenen: {supported}.")
    return predictor_class(model_dir=model_dir)
