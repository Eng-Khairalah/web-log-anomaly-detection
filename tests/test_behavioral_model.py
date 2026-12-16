"""Tests for the synthetic behavioral fixtures, trainer and behavioral predictor."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from src.behavioral_data import (
    BEHAVIORAL_CATEGORIES,
    BEHAVIORAL_FIXTURE_FILES,
    EVAL_CATEGORY_ROWS,
    EVAL_NORMAL_ROWS,
    TRAIN_NORMAL_ROWS,
    VAL_CATEGORY_ROWS,
    VAL_NORMAL_ROWS,
    generate_behavioral_dataset,
    load_behavioral_jsonl,
    train_behavioral_model,
    write_behavioral_fixtures,
)
from src.feature_extractor import (
    BEHAVIORAL_FEATURE_COLUMNS,
    BEHAVIORAL_PROFILE,
    CORE_PROFILE,
    extract_feature_frame,
)
from src.predictor import BehavioralPredictor, ModelArtifactError, Predictor
from src.train_model import BEHAVIORAL_ARTIFACT_FILENAME, BEHAVIORAL_METADATA_FILENAME

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_generator_is_deterministic_and_covers_expected_categories() -> None:
    first = generate_behavioral_dataset(seed=42)
    second = generate_behavioral_dataset(seed=42)
    assert first == second
    assert first == generate_behavioral_dataset(seed=42)

    assert len(first["train"]) == TRAIN_NORMAL_ROWS
    assert len(first["validation"]) == VAL_NORMAL_ROWS + 3 * VAL_CATEGORY_ROWS
    assert len(first["scenario_eval"]) == EVAL_NORMAL_ROWS + 3 * EVAL_CATEGORY_ROWS
    assert all(row["label"] == "normal" for row in first["train"])
    assert {row["category"] for row in first["train"]} == {"normal"}

    for split in ("validation", "scenario_eval"):
        rows = first[split]
        counts = {category: 0 for category in BEHAVIORAL_CATEGORIES}
        for row in rows:
            counts[row["category"]] += 1
            assert row["label"] == ("normal" if row["category"] == "normal" else "anomaly")
        assert counts["normal"] == (VAL_NORMAL_ROWS if split == "validation" else EVAL_NORMAL_ROWS)
        for anomaly_category in ("sql_injection", "xss", "directory_scan"):
            assert counts[anomaly_category] == (
                VAL_CATEGORY_ROWS if split == "validation" else EVAL_CATEGORY_ROWS
            )

    # Every generated row is valid input for the shared behavioral extraction path.
    frame = extract_feature_frame(first["validation"], profile=BEHAVIORAL_PROFILE)
    assert list(frame.columns) == [
        "method",
        *[name for name in BEHAVIORAL_FEATURE_COLUMNS if name != "method"],
    ]
    assert not frame.isna().any().any()


def test_write_fixtures_and_committed_repository_fixtures_match_generator(tmp_path: Path) -> None:
    paths = write_behavioral_fixtures(tmp_path, seed=42)
    assert set(paths) == {"train", "validation", "scenario_eval"}
    for split, filename in BEHAVIORAL_FIXTURE_FILES.items():
        written = paths[split]
        assert written.name == filename
        assert written.read_text(encoding="utf-8").endswith("\n")
        committed = REPO_ROOT / "data" / "fixtures" / filename
        assert committed.is_file(), f"missing committed fixture {committed}"
        assert _sha256(written) == _sha256(committed)

    loaded = load_behavioral_jsonl(paths["validation"])
    assert len(loaded) == VAL_NORMAL_ROWS + 3 * VAL_CATEGORY_ROWS
    assert all("sample_id" in row for row in loaded)


def test_load_behavioral_jsonl_rejects_malformed_files(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad_json.jsonl"
    bad_json.write_text(
        '{"method": "GET", "url": "/a", "label": "normal", "category": "normal"}\n{not-json}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="geçersiz JSON"):
        load_behavioral_jsonl(bad_json)

    not_object = tmp_path / "not_object.jsonl"
    not_object.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON nesnesi"):
        load_behavioral_jsonl(not_object)

    missing_key = tmp_path / "missing_key.jsonl"
    missing_key.write_text('{"method": "GET", "url": "/a", "label": "normal"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="'category' alanı eksik"):
        load_behavioral_jsonl(missing_key)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="boş fixture"):
        load_behavioral_jsonl(empty)


def test_behavioral_training_persists_separate_synthetic_artifacts(
    tiny_behavioral_model: dict[str, object],
) -> None:
    models_dir: Path = tiny_behavioral_model["models_dir"]  # type: ignore[assignment]
    metrics_dir: Path = tiny_behavioral_model["metrics_dir"]  # type: ignore[assignment]
    result = tiny_behavioral_model["result"]
    assert isinstance(result, dict)

    artifact_path = models_dir / BEHAVIORAL_ARTIFACT_FILENAME
    metadata_path = models_dir / BEHAVIORAL_METADATA_FILENAME
    assert artifact_path.is_file()
    assert metadata_path.is_file()
    assert not (models_dir / "isolation_forest.joblib").exists()
    assert not (models_dir / "model_metadata.json").exists()
    assert (metrics_dir / "validation_results_behavioral.json").is_file()
    assert (metrics_dir / "validation_results_behavioral.csv").is_file()

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["profile"] == BEHAVIORAL_PROFILE
    assert metadata["model_version"] == "1.0.0-behavioral"
    assert metadata["artifact"]["file"] == BEHAVIORAL_ARTIFACT_FILENAME
    assert metadata["artifact"]["sha256"] == _sha256(artifact_path)
    assert metadata["data_source"]["type"] == "synthetic_local_simulation"
    assert metadata["data_source"]["real_csic_data_used"] is False
    assert metadata["data_source"]["network_access_used"] is False
    assert metadata["dataset"]["real_csic_data_used"] is False
    assert metadata["feature_columns"] == list(BEHAVIORAL_FEATURE_COLUMNS)
    assert {"status_code", "request_rate", "failed_request_ratio"} <= set(
        metadata["feature_columns"]
    )
    assert metadata["training"]["training_anomalous_rows"] == 0
    assert metadata["training"]["training_rows"] == 180
    assert metadata["training"]["validation_normal_rows"] == 70
    assert metadata["training"]["validation_anomalous_rows"] == 140
    assert metadata["validation_metrics"]["n_samples"] == 210
    assert metadata["threshold_calibration"]["target_fpr"] == pytest.approx(0.10)
    assert metadata["threshold_calibration"]["validation_fpr"] <= 0.10 + 1e-12
    assert metadata["scaling_check"]["scores_equal_within_1e-12"] is True
    assert any("sentetik" in item.lower() for item in metadata["known_limitations"])
    assert metadata["references"]

    validation_payload = json.loads(
        (metrics_dir / "validation_results_behavioral.json").read_text(encoding="utf-8")
    )
    assert validation_payload["data_source"] == "synthetic_local_simulation"
    assert validation_payload["real_csic_data_used"] is False
    assert validation_payload["candidates_evaluated"] == 4
    assert validation_payload["best_threshold"] == metadata["threshold"]
    assert len(validation_payload["candidates"]) == 4


def test_behavioral_trainer_rejects_non_normal_training_rows(
    tmp_path: Path, tiny_behavioral_model: dict[str, object]
) -> None:
    fixtures_dir = tmp_path / "fixtures"
    shutil.copytree(tiny_behavioral_model["fixtures_dir"], fixtures_dir)  # type: ignore[arg-type]
    train_path = fixtures_dir / BEHAVIORAL_FIXTURE_FILES["train"]
    lines = train_path.read_text(encoding="utf-8").splitlines()
    poisoned = json.loads(lines[0])
    poisoned["label"] = "anomaly"
    lines[0] = json.dumps(poisoned)
    train_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="yalnızca normal"):
        train_behavioral_model(
            fixtures_dir=fixtures_dir,
            models_dir=tmp_path / "models",
            metrics_dir=tmp_path / "metrics",
            grid={"n_estimators": [10], "max_samples": [1.0], "max_features": [1.0]},
            n_jobs=1,
        )


def test_behavioral_predictor_contract_and_unknown_method_tolerance(
    tiny_behavioral_model: dict[str, object],
) -> None:
    models_dir: Path = tiny_behavioral_model["models_dir"]  # type: ignore[assignment]
    predictor = BehavioralPredictor(models_dir)
    assert predictor.profile == BEHAVIORAL_PROFILE
    assert predictor.model_version == "1.0.0-behavioral"

    scan = {
        "method": "GET",
        "url": "/backup/probe1",
        "status_code": 404,
        "request_rate": 80.0,
        "failed_request_ratio": 0.9,
    }
    normal = {
        "method": "GET",
        "url": "/tienda1/publico/catalogo.jsp?categoria=2",
        "status_code": 200,
        "request_rate": 2.5,
        "failed_request_ratio": 0.0,
    }
    scan_result = predictor.predict(scan)
    normal_result = predictor.predict(normal)
    assert set(scan_result) == {
        "anomaly_score",
        "threshold",
        "is_anomaly",
        "label",
        "model_version",
        "profile",
    }
    assert scan_result["profile"] == BEHAVIORAL_PROFILE
    assert scan_result["model_version"] == "1.0.0-behavioral"
    assert scan_result["threshold"] == predictor.threshold
    assert scan_result["is_anomaly"] is (scan_result["anomaly_score"] > predictor.threshold)
    assert normal_result["is_anomaly"] is (normal_result["anomaly_score"] > predictor.threshold)
    assert scan_result["anomaly_score"] > normal_result["anomaly_score"]
    json.dumps(scan_result, allow_nan=False)

    # Missing behavioral extras are imputed with training medians instead of failing.
    core_request = {"method": "GET", "url": "/tienda1/publico/catalogo.jsp"}
    core_only = predictor.predict(core_request)
    assert core_only["profile"] == BEHAVIORAL_PROFILE

    batch = predictor.predict_batch([scan, normal, core_request])
    assert batch == [scan_result, normal_result, core_only]
    assert predictor.predict_batch([]) == []

    # Wrong profile / missing artifact is rejected cleanly.
    with pytest.raises(ModelArtifactError, match="bulunamadı"):
        Predictor(models_dir)
    alias_dir = models_dir.parent / "core_aliased_behavioral"
    alias_dir.mkdir()
    (alias_dir / "isolation_forest.joblib").write_bytes(
        (models_dir / BEHAVIORAL_ARTIFACT_FILENAME).read_bytes()
    )
    (alias_dir / "model_metadata.json").write_bytes(
        (models_dir / BEHAVIORAL_METADATA_FILENAME).read_bytes()
    )
    with pytest.raises(ModelArtifactError, match="profil"):
        Predictor(alias_dir)


def test_behavioral_scenario_eval_fixture_separates_directory_scans(
    tiny_behavioral_model: dict[str, object],
) -> None:
    fixtures_dir: Path = tiny_behavioral_model["fixtures_dir"]  # type: ignore[assignment]
    models_dir: Path = tiny_behavioral_model["models_dir"]  # type: ignore[assignment]
    rows = load_behavioral_jsonl(fixtures_dir / BEHAVIORAL_FIXTURE_FILES["scenario_eval"])
    predictor = BehavioralPredictor(models_dir)
    results = predictor.predict_batch(rows)
    flagged_scans = [
        result["is_anomaly"]
        for row, result in zip(rows, results, strict=True)
        if row["category"] == "directory_scan"
    ]
    flagged_normals = [
        result["is_anomaly"]
        for row, result in zip(rows, results, strict=True)
        if row["category"] == "normal"
    ]
    assert sum(flagged_scans) / len(flagged_scans) == 1.0
    assert sum(flagged_normals) / len(flagged_normals) <= 0.1
    # Core profile constant remains separate from behavioral.
    assert CORE_PROFILE != BEHAVIORAL_PROFILE
