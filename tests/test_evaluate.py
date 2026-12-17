"""Tests for held-out evaluation, sensitivity analysis, scenario evaluation and figures."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from src.behavioral_data import BEHAVIORAL_FIXTURE_FILES, load_behavioral_jsonl
from src.dataset_loader import load_csic_dataset, split_csic_dataset
from src.evaluate import (
    _format_console_summary,
    build_method_breakdown,
    build_sensitivity_analyses,
    evaluate_behavioral_scenarios,
    evaluate_core_model,
    run_evaluation,
)
from src.predictor import BehavioralPredictor, Predictor


def test_build_method_breakdown_handles_zero_denominators() -> None:
    rows = build_method_breakdown(
        methods=["PUT", "POST", "GET", "GET"],
        y_true=[1, 1, 0, 1],
        scores=[0.8, 0.1, 0.2, 0.9],
        threshold=0.5,
    )
    assert [row["method"] for row in rows] == ["GET", "POST", "PUT"]

    get_row, post_row, put_row = rows
    assert get_row["n_normal"] == 1 and get_row["n_anomalous"] == 1
    assert get_row["tp"] == 1 and get_row["fp"] == 0 and get_row["fn"] == 0
    assert get_row["tn"] == 1
    assert get_row["anomaly_recall"] == 1.0
    assert get_row["normal_fpr"] == 0.0
    assert get_row["precision"] == 1.0
    assert get_row["f1_score"] == 1.0
    assert get_row["accuracy"] == 1.0
    assert get_row["balanced_accuracy"] == 1.0
    assert get_row["roc_auc"] == 1.0
    assert get_row["pr_auc"] == 1.0
    assert get_row["recall_defined"] is True and get_row["fpr_defined"] is True

    assert post_row["n_normal"] == 0 and post_row["n_anomalous"] == 1
    assert post_row["tp"] == 0 and post_row["fn"] == 1
    assert post_row["anomaly_recall"] == 0.0
    assert post_row["normal_fpr"] is None
    assert post_row["specificity"] is None
    assert post_row["precision"] is None
    assert post_row["f1_score"] is None
    assert post_row["balanced_accuracy"] is None
    assert post_row["fpr_defined"] is False

    assert put_row["n_normal"] == 0 and put_row["n_anomalous"] == 1
    assert put_row["tp"] == 1 and put_row["fn"] == 0
    assert put_row["anomaly_recall"] == 1.0
    assert put_row["precision"] == 1.0
    assert put_row["normal_fpr"] is None
    assert put_row["roc_auc"] is None and put_row["pr_auc"] is None
    assert put_row["fpr_defined"] is False

    with pytest.raises(ValueError):
        build_method_breakdown(["GET"], [0, 1], [0.1, 0.2], 0.5)
    with pytest.raises(ValueError):
        build_method_breakdown([], [], [], 0.5)


def _sensitivity_inputs() -> dict[str, object]:
    normal_frame = pd.DataFrame(
        {
            "request_fingerprint": ["fp-a", "fp-b", "fp-c", "fp-d"],
            "method": ["GET"] * 4,
        }
    )
    anomalous_frame = pd.DataFrame(
        {
            "request_fingerprint": ["fp-x", "fp-y"],
            "method": ["GET", "POST"],
        }
    )
    return {
        "normal_frame": normal_frame,
        "normal_scores": [0.6, 0.4, 0.4, 0.55],
        "anomalous_frame": anomalous_frame,
        "anomalous_scores": [0.8, 0.2],
        "threshold": 0.5,
    }


def test_build_sensitivity_analyses_excludes_normal_overlaps_only() -> None:
    inputs = _sensitivity_inputs()
    analyses = build_sensitivity_analyses(
        **inputs,  # type: ignore[arg-type]
        train_fingerprints={"fp-a"},
        train_and_validation_fingerprints={"fp-a", "fp-b"},
    )
    assert set(analyses) == {
        "official_test_retained_all",
        "exclude_train_overlap_test_normal",
        "exclude_train_and_validation_normal_overlap",
    }

    official = analyses["official_test_retained_all"]
    assert official["excluded_normal_records"] == 0
    assert official["retained_normal_records"] == 4
    assert official["retained_anomalous_records"] == 2
    official_metrics = official["metrics"]
    assert official_metrics["tn"] == 2 and official_metrics["fp"] == 2
    assert official_metrics["tp"] == 1 and official_metrics["fn"] == 1
    assert official_metrics["fpr"] == pytest.approx(0.5)
    assert official_metrics["recall"] == pytest.approx(0.5)
    assert official_metrics["precision"] == pytest.approx(1 / 3)
    assert official_metrics["f1_score"] == pytest.approx(0.4)

    train_excluded = analyses["exclude_train_overlap_test_normal"]
    assert train_excluded["excluded_normal_records"] == 1
    assert train_excluded["retained_normal_records"] == 3
    assert train_excluded["retained_anomalous_records"] == 2
    train_metrics = train_excluded["metrics"]
    assert train_metrics["fp"] == 1 and train_metrics["tn"] == 2
    assert train_metrics["tp"] == 1 and train_metrics["fn"] == 1
    assert train_metrics["fpr"] == pytest.approx(1 / 3)
    assert train_metrics["recall"] == pytest.approx(0.5)
    assert train_metrics["precision"] == pytest.approx(0.5)
    assert train_excluded["delta_vs_official"]["recall"] == 0.0
    assert train_excluded["delta_vs_official"]["fpr"] == pytest.approx(1 / 3 - 0.5)
    assert train_excluded["delta_vs_official"]["precision"] == pytest.approx(0.5 - 1 / 3)

    both_excluded = analyses["exclude_train_and_validation_normal_overlap"]
    assert both_excluded["excluded_normal_records"] == 2
    assert both_excluded["retained_normal_records"] == 2
    both_metrics = both_excluded["metrics"]
    assert both_metrics["fp"] == 1 and both_metrics["tn"] == 1
    assert both_metrics["fpr"] == pytest.approx(0.5)
    assert both_metrics["tp"] == 1 and both_metrics["fn"] == 1
    assert both_metrics["recall"] == pytest.approx(0.5)


def test_build_sensitivity_analyses_validates_inputs() -> None:
    inputs = _sensitivity_inputs()
    bad_scores = dict(inputs)
    bad_scores["normal_scores"] = [0.1]
    with pytest.raises(ValueError, match="uzunlukları"):
        build_sensitivity_analyses(
            **bad_scores,  # type: ignore[arg-type]
            train_fingerprints=set(),
            train_and_validation_fingerprints=set(),
        )
    bad_frame = dict(inputs)
    bad_frame["normal_frame"] = pd.DataFrame({"method": ["GET"] * 4})
    with pytest.raises(ValueError, match="request_fingerprint"):
        build_sensitivity_analyses(
            **bad_frame,  # type: ignore[arg-type]
            train_fingerprints=set(),
            train_and_validation_fingerprints=set(),
        )


def test_evaluate_core_model_refuses_metadata_claiming_test_usage(
    tiny_core_model: dict[str, object],
) -> None:
    models_dir: Path = tiny_core_model["models_dir"]  # type: ignore[assignment]
    raw_dir: Path = tiny_core_model["raw_dir"]  # type: ignore[assignment]
    predictor = Predictor(models_dir)
    metadata = predictor.metadata
    metadata["dataset"]["test_partitions_used_during_training"] = True
    frame = load_csic_dataset(raw_dir)
    splits = split_csic_dataset(frame, seed=int(metadata["training"]["split_seed"]))
    with pytest.raises(RuntimeError, match="test bölümlerinin"):
        evaluate_core_model(predictor, splits, metadata=metadata)


def test_run_evaluation_core_only_persists_metrics_and_turkish_figures(
    tiny_core_model: dict[str, object], tmp_path: Path
) -> None:
    raw_dir: Path = tiny_core_model["raw_dir"]  # type: ignore[assignment]
    models_dir: Path = tiny_core_model["models_dir"]  # type: ignore[assignment]
    train_metrics_dir: Path = tiny_core_model["metrics_dir"]  # type: ignore[assignment]
    output_metrics = tmp_path / "metrics"
    output_figures = tmp_path / "figures"
    output_metrics.mkdir()
    shutil.copy2(
        train_metrics_dir / "validation_results.json",
        output_metrics / "validation_results.json",
    )

    result = run_evaluation(
        raw_dir=raw_dir,
        models_dir=models_dir,
        metrics_dir=output_metrics,
        figures_dir=output_figures,
        include_behavioral=False,
        generate_figures=True,
    )
    assert result["scenario_results"] is None
    heldout = result["heldout_results"]

    expected_metrics_files = {
        "heldout_test_results.json",
        "heldout_test_summary.csv",
        "heldout_test_by_method.csv",
        "heldout_roc_curve.csv",
        "heldout_precision_recall_curve.csv",
        "evaluation_manifest.json",
    }
    for name in expected_metrics_files:
        path = output_metrics / name
        assert path.is_file(), f"missing {name}"
        assert path.stat().st_size > 0
    assert not (output_metrics / "scenario_eval_results.json").exists()

    expected_figures = {
        "core_test_confusion_matrix.png",
        "core_test_roc_curve.png",
        "core_test_precision_recall_curve.png",
        "core_test_score_distribution.png",
        "core_test_method_breakdown.png",
        "validation_score_threshold.png",
        "validation_hyperparameter_search.png",
    }
    for name in expected_figures:
        path = output_figures / name
        assert path.is_file(), f"missing figure {name}"
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert path.stat().st_size > 5_000
    assert len(heldout["figures"]) == len(expected_figures)
    assert not (output_figures / "behavioral_scenario_confusion_matrix.png").exists()

    # Metrics payload.
    assert heldout["evaluation_type"] == "held_out_test"
    assert heldout["data_source"]["real_data"] is True
    assert heldout["data_source"]["synthetic_data"] is False
    assert heldout["data_source"]["held_out_during_training_and_selection"] is True
    assert heldout["data_source"]["dataset"] == "HTTP Dataset CSIC 2010"
    assert heldout["model"]["profile"] == "core-http-v1"
    assert heldout["threshold"] == Predictor(models_dir).threshold
    metrics = heldout["test_metrics"]
    assert metrics["n_samples"] == metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"]
    assert metrics["decision_rule"].startswith("predicted anomaly iff")
    assert heldout["validation_parity_check"]["passed"] is True
    assert heldout["validation_parity_check"]["max_float_abs_difference"] == 0.0

    # Expected test size comes from the deterministic tiny split.
    metadata = Predictor(models_dir).metadata
    frame = load_csic_dataset(raw_dir)
    splits = split_csic_dataset(frame, seed=int(metadata["training"]["split_seed"]))
    assert metrics["n_samples"] == len(splits.test_normal) + len(splits.test_anomalous)
    assert all(row["method"] in {"GET", "POST", "PUT"} for row in heldout["test_by_http_method"])

    # CSV outputs agree with the JSON payload.
    summary = pd.read_csv(output_metrics / "heldout_test_summary.csv")
    assert list(summary["variant"]) == [
        "official_test_retained_all",
        "exclude_train_overlap_test_normal",
        "exclude_train_and_validation_normal_overlap",
    ]
    official_row = summary.iloc[0]
    assert int(official_row["n_samples"]) == metrics["n_samples"]
    assert int(official_row["tp"]) == metrics["tp"]
    assert int(official_row["fp"]) == metrics["fp"]
    assert float(official_row["f1_score"]) == pytest.approx(metrics["f1_score"])
    sensitivity = heldout["sensitivity_analyses"]
    assert (
        int(summary.iloc[1]["excluded_normal_records"])
        == sensitivity["exclude_train_overlap_test_normal"]["excluded_normal_records"]
    )
    assert int(summary.iloc[2]["excluded_normal_records"]) >= int(
        summary.iloc[1]["excluded_normal_records"]
    )
    by_method = pd.read_csv(output_metrics / "heldout_test_by_method.csv")
    assert set(by_method["split"]) == {"heldout_test", "validation_recheck"}
    assert len(by_method) == len(heldout["test_by_http_method"]) + len(
        heldout["validation_by_http_method"]
    )
    roc_points = pd.read_csv(output_metrics / "heldout_roc_curve.csv")
    assert {"fpr", "tpr", "threshold"} <= set(roc_points.columns)
    assert len(roc_points) >= 2
    pr_points = pd.read_csv(output_metrics / "heldout_precision_recall_curve.csv")
    assert {"recall", "precision"} <= set(pr_points.columns)
    assert len(pr_points) >= 2

    # Manifest.
    manifest = result["manifest"]
    assert manifest["models"]["core"]["profile"] == "core-http-v1"
    assert manifest["models"]["behavioral"] is None
    assert len(manifest["files"]["figures"]) == len(expected_figures)
    assert manifest["files"]["synthetic_behavioral_metrics"] == []
    assert "ayrı" in manifest["separation_policy"]

    # JSON file on disk contains no NaNs (allow_nan=False would fail on NaN tokens).
    raw_json = (output_metrics / "heldout_test_results.json").read_text(encoding="utf-8")
    json.loads(raw_json)
    assert "NaN" not in raw_json and "Infinity" not in raw_json

    summary_lines = _format_console_summary(result)
    joined = "\n".join(summary_lines)
    assert "CSIC 2010 test (gerçek veri, core-http-v1)" in joined
    assert "Doğrulama parity kontrolü: GEÇTİ" in joined
    assert "Sentetik senaryo" not in joined


def test_run_evaluation_with_behavioral_keeps_real_and_synthetic_outputs_separate(
    tiny_core_model: dict[str, object],
    tiny_behavioral_model: dict[str, object],
    tmp_path: Path,
) -> None:
    raw_dir: Path = tiny_core_model["raw_dir"]  # type: ignore[assignment]
    core_models_dir: Path = tiny_core_model["models_dir"]  # type: ignore[assignment]
    behavioral_models_dir: Path = tiny_behavioral_model["models_dir"]  # type: ignore[assignment]
    fixtures_dir: Path = tiny_behavioral_model["fixtures_dir"]  # type: ignore[assignment]
    core_train_metrics: Path = tiny_core_model["metrics_dir"]  # type: ignore[assignment]

    combined_models = tmp_path / "models"
    combined_models.mkdir()
    for source_dir in (core_models_dir, behavioral_models_dir):
        for path in source_dir.iterdir():
            if path.is_file():
                shutil.copy2(path, combined_models / path.name)

    output_metrics = tmp_path / "metrics"
    output_figures = tmp_path / "figures"
    output_metrics.mkdir()
    shutil.copy2(
        core_train_metrics / "validation_results.json",
        output_metrics / "validation_results.json",
    )

    result = run_evaluation(
        raw_dir=raw_dir,
        models_dir=combined_models,
        fixtures_dir=fixtures_dir,
        metrics_dir=output_metrics,
        figures_dir=output_figures,
        include_behavioral=True,
        generate_figures=True,
    )
    scenario = result["scenario_results"]
    assert scenario is not None
    heldout = result["heldout_results"]

    # Real held-out test payload remains strictly real-data only.
    assert heldout["data_source"]["real_data"] is True
    assert heldout["data_source"]["synthetic_data"] is False
    assert "scenario_metrics" not in heldout
    # Synthetic payload remains strictly synthetic-only.
    assert scenario["data_source"]["type"] == "synthetic_local_simulation"
    assert scenario["data_source"]["real_data"] is False
    assert scenario["data_source"]["real_csic_data_used"] is False
    assert scenario["model"]["profile"] == "behavioral-v1"
    assert scenario["model"]["model_version"] == "1.0.0-behavioral"
    assert scenario["n_rows"] == 60
    assert scenario["label_counts"] == {"normal": 30, "anomaly": 30}
    assert scenario["category_counts"] == {"directory_scan": 30, "normal": 30}

    code = result["behavioral_evaluation"]
    assert code is not None
    scenario_metrics = scenario["scenario_metrics"]
    assert scenario_metrics["n_samples"] == 60
    assert scenario_metrics["tn"] + scenario_metrics["fp"] == 30
    assert scenario_metrics["tp"] + scenario_metrics["fn"] == 30
    categories = {row["category"]: row for row in scenario["by_category"]}
    assert set(categories) == {"normal", "directory_scan"}
    assert categories["normal"]["is_anomaly_category"] is False
    assert categories["normal"]["detection_rate"] <= 0.10 + 1e-12
    assert categories["directory_scan"]["is_anomaly_category"] is True
    assert categories["directory_scan"]["detection_rate"] == 1.0
    assert categories["directory_scan"]["vs_normal_metrics"]["tp"] == 30
    assert categories["directory_scan"]["vs_normal_metrics"]["fn"] == 0

    # Files and figures are separate and all generated.
    for name in (
        "heldout_test_results.json",
        "heldout_test_summary.csv",
        "scenario_eval_results.json",
        "scenario_eval_summary.csv",
        "scenario_eval_by_category.csv",
        "evaluation_manifest.json",
    ):
        assert (output_metrics / name).is_file(), f"missing {name}"
    scenario_json = json.loads(
        (output_metrics / "scenario_eval_results.json").read_text(encoding="utf-8")
    )
    assert scenario_json["evaluation_id"] == "synthetic_scenario_behavioral_v1"
    assert scenario_json["threshold"] == BehavioralPredictor(combined_models).threshold
    for name in (
        "behavioral_scenario_confusion_matrix.png",
        "behavioral_scenario_category_rates.png",
    ):
        figure = output_figures / name
        assert figure.is_file()
        assert figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert figure.stat().st_size > 5_000
    assert len(heldout["figures"]) == 7
    manifest = result["manifest"]
    assert manifest["models"]["behavioral"]["profile"] == "behavioral-v1"
    real_files = set(manifest["files"]["real_csic2010_metrics"])
    synthetic_files = set(manifest["files"]["synthetic_behavioral_metrics"])
    assert real_files and synthetic_files
    assert real_files.isdisjoint(synthetic_files)
    assert len(manifest["files"]["figures"]) == 9
    joined = "\n".join(_format_console_summary(result))
    assert "CSIC 2010 test (gerçek veri, core-http-v1)" in joined
    assert "Sentetik senaryo (behavioral-v1, CSIC 2010'dan AYRI)" in joined


def test_behavioral_scenario_evaluation_rejects_invalid_rows(
    tiny_behavioral_model: dict[str, object],
) -> None:
    models_dir: Path = tiny_behavioral_model["models_dir"]  # type: ignore[assignment]
    predictor = BehavioralPredictor(models_dir)
    with pytest.raises(ValueError, match="boş kayıt"):
        evaluate_behavioral_scenarios(predictor, [])
    with pytest.raises(ValueError, match="Bilinmeyen senaryo etiketi"):
        evaluate_behavioral_scenarios(
            predictor,
            [
                {
                    "method": "GET",
                    "url": "/a",
                    "label": "maybe",
                    "category": "normal",
                }
            ],
        )
    with pytest.raises(ValueError, match="'normal' kategorisindeki"):
        evaluate_behavioral_scenarios(
            predictor,
            [
                {
                    "method": "GET",
                    "url": "/a",
                    "label": "anomaly",
                    "category": "normal",
                }
            ],
        )


def test_scenario_fixture_rows_load_and_cover_expected_categories(
    tiny_behavioral_model: dict[str, object],
) -> None:
    fixtures_dir: Path = tiny_behavioral_model["fixtures_dir"]  # type: ignore[assignment]
    rows = load_behavioral_jsonl(fixtures_dir / BEHAVIORAL_FIXTURE_FILES["scenario_eval"])
    assert len(rows) == 60
    assert {row["category"] for row in rows} == {"normal", "directory_scan"}
    assert all(
        row["label"] == ("normal" if row["category"] == "normal" else "anomaly") for row in rows
    )
