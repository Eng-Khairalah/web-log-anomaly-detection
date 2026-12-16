"""Create the read-only M10 baseline snapshot for M11 (no large-file copies)."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "reports" / "optimization"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _library_versions() -> dict[str, str]:
    import joblib
    import matplotlib
    import numpy
    import pandas
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    core_meta = _load_json(REPO_ROOT / "models" / "model_metadata.json")
    beh_meta = _load_json(REPO_ROOT / "models" / "model_metadata_behavioral.json")
    heldout = _load_json(REPO_ROOT / "reports" / "metrics" / "heldout_test_results.json")
    scenario = _load_json(REPO_ROOT / "reports" / "metrics" / "scenario_eval_results.json")
    validation = _load_json(REPO_ROOT / "reports" / "metrics" / "validation_results.json")
    split_stats = _load_json(REPO_ROOT / "reports" / "metrics" / "split_statistics.json")
    evaluation_manifest = _load_json(REPO_ROOT / "reports" / "metrics" / "evaluation_manifest.json")

    core_artifact = REPO_ROOT / "models" / core_meta["artifact"]["file"]
    behavioral_artifact = REPO_ROOT / "models" / beh_meta["artifact"]["file"]
    snapshot: dict[str, Any] = {
        "snapshot_id": "m10-baseline-core-http-v1",
        "snapshot_version": "m11-baseline-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "purpose": (
            "Immutable read-only reference snapshot of the verified M0-M10 delivery before M11 "
            "optimization. Large artifacts and historical evaluation files are referenced, not "
            "copied or overwritten."
        ),
        "git": {
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "original_commit_sha": _git("rev-parse", "HEAD"),
            "remote_branch_head": _git("rev-parse", "origin/feature/ml-pipeline"),
            "pull_request": "https://github.com/Eng-Khairalah/web-log-anomaly-detection/pull/1",
        },
        "primary_model": {
            "profile": core_meta["profile"],
            "model_version": core_meta["model_version"],
            "feature_schema_version": core_meta["feature_schema_version"],
            "artifact_path": f"models/{core_meta['artifact']['file']}",
            "artifact_sha256": _sha256(core_artifact),
            "artifact_size_bytes": int(core_artifact.stat().st_size),
            "metadata_path": "models/model_metadata.json",
            "threshold": core_meta["threshold"],
            "score_definition": core_meta["score_definition"],
            "decision_rule": "predicted anomaly iff anomaly_score > threshold (strict)",
            "feature_columns": core_meta["feature_columns"],
            "hyperparameters": core_meta["hyperparameters"],
            "threshold_policy": core_meta["threshold_calibration"]["policy"],
            "threshold_target_fpr": core_meta["threshold_calibration"]["target_fpr"],
            "validation_metrics_path": "reports/metrics/validation_results.json",
            "validation_metrics": core_meta["validation_metrics"],
            "official_test_metrics_path": "reports/metrics/heldout_test_results.json",
            "official_test_metrics": heldout["test_metrics"],
            "official_test_by_method": heldout["test_by_http_method"],
            "official_test_evaluation_generated_at_utc": heldout["generated_at_utc"],
            "official_test_status": (
                "already observed during M10; descriptive benchmark only in M11, not a new "
                "independent confirmation"
            ),
            "training_rows": core_meta["training"]["training_rows"],
            "trained_at_utc": core_meta["trained_at_utc"],
        },
        "supplementary_synthetic_model": {
            "profile": beh_meta["profile"],
            "model_version": beh_meta["model_version"],
            "data_source": "synthetic_local_simulation",
            "artifact_path": f"models/{beh_meta['artifact']['file']}",
            "artifact_sha256": _sha256(behavioral_artifact),
            "artifact_size_bytes": int(behavioral_artifact.stat().st_size),
            "metadata_path": "models/model_metadata_behavioral.json",
            "threshold": beh_meta["threshold"],
            "validation_metrics": beh_meta["validation_metrics"],
            "scenario_eval_results_path": "reports/metrics/scenario_eval_results.json",
            "scenario_eval_metrics": scenario["scenario_metrics"],
            "note": (
                "Trained only on deterministic synthetic local simulation data; never mixed with "
                "real CSIC 2010 metrics."
            ),
        },
        "dependencies": {
            "requirements_file": "requirements.txt",
            "pinned_requirements_sha256": _sha256(REPO_ROOT / "requirements.txt"),
            "training_environment_from_artifact_metadata": core_meta["training_environment"],
            "current_environment": _library_versions(),
        },
        "dataset_and_protocol": {
            "dataset_audit_path": "reports/metrics/dataset_audit.json",
            "split_statistics_path": "reports/metrics/split_statistics.json",
            "evaluation_manifest_path": "reports/metrics/evaluation_manifest.json",
            "split_counts": split_stats["counts"],
            "seed": split_stats["seed"],
            "heldout_test_m20_protocol": "heldout_test_results.json",
            "m11_protocol": "reports/optimization/m11_protocol.json",
            "m11_protocol_official_test_used": False,
        },
        "historical_evidence_files": {
            "reports/metrics/heldout_test_results.json": _sha256(
                REPO_ROOT / "reports" / "metrics" / "heldout_test_results.json"
            ),
            "reports/metrics/scenario_eval_results.json": _sha256(
                REPO_ROOT / "reports" / "metrics" / "scenario_eval_results.json"
            ),
            "reports/metrics/validation_results.json": _sha256(
                REPO_ROOT / "reports" / "metrics" / "validation_results.json"
            ),
            "reports/metrics/evaluation_manifest.json": _sha256(
                REPO_ROOT / "reports" / "metrics" / "evaluation_manifest.json"
            ),
            "models/isolation_forest.joblib": _sha256(core_artifact),
            "models/isolation_forest_behavioral.joblib": _sha256(behavioral_artifact),
        },
        "m11_policy": {
            "preserve_original_artifacts": True,
            "preserve_official_test_results_unchanged": True,
            "default_predictor_unchanged": "core-http-v1 via Predictor",
            "never_mix_real_and_synthetic_metrics": True,
            "no_fabricated_metrics": True,
        },
        "source_validation_summary": {
            "candidates_evaluated": validation["candidates_evaluated"],
            "best_threshold": validation["best_threshold"],
            "best_hyperparameters": validation["best_hyperparameters"],
            "best_validation_metrics": validation["best_validation_metrics"],
        },
        "evaluation_manifest_source_summary": {
            "generated_at_utc": evaluation_manifest["generated_at_utc"],
            "timings_seconds": evaluation_manifest.get("timings_seconds"),
            "separation_policy": evaluation_manifest.get("separation_policy"),
        },
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "baseline_snapshot.json"
    json_path.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# M11 Baseline Anlık Görüntüsü (M10 — `core-http-v1`)",
        "",
        f"- **Anlık görüntü kimliği:** `{snapshot['snapshot_id']}` (`{snapshot['snapshot_version']}`)",
        f"- **Oluşturma (UTC):** {snapshot['generated_at_utc']}",
        f"- **Özgün commit:** `{snapshot['git']['original_commit_sha']}` "
        f"(`{snapshot['git']['branch']}`)",
        f"- **PR:** {snapshot['git']['pull_request']}",
        "",
        "Bu dosya M11 optimizasyonundan önce doğrulanmış M10 tesliminin değiştirilemez referans",
        "özetidir. Büyük artefaktlar ve geçmiş değerlendirme dosyaları kopyalanmamış, yalnızca",
        "yol ve SHA-256 ile referanslanmıştır; özgün dosyalar korunmuştur.",
        "",
        "## Birincil model (gerçek CSIC 2010)",
        "",
        "| Alan | Değer |",
        "|---|---|",
        f"| Profil / sürüm | `{core_meta['profile']}` / `{core_meta['model_version']}` |",
        f"| Özellik şeması | `{core_meta['feature_schema_version']}` |",
        f"| Artefakt | `models/{core_meta['artifact']['file']}` "
        f"({core_meta['artifact']['size_bytes']:,} bayt) |",
        f"| SHA-256 | `{snapshot['primary_model']['artifact_sha256']}` |",
        f"| Eşik | `{core_meta['threshold']}` |",
        "| Karar kuralı | `anomaly_score > threshold` (kesin büyüktür) |",
        f"| Eğitim kaydı | {core_meta['training']['training_rows']:,} normal |",
        "",
        "### M10 resmi dokunulmamış test sonuçları (tarihsel, değiştirilmedi)",
        "",
        "| Metrik | Değer |",
        "|---|---:|",
        f"| N | {heldout['test_metrics']['n_samples']:,} |",
        f"| TP / TN / FP / FN | {heldout['test_metrics']['tp']:,} / "
        f"{heldout['test_metrics']['tn']:,} / {heldout['test_metrics']['fp']:,} / "
        f"{heldout['test_metrics']['fn']:,} |",
        f"| Kesinlik | {heldout['test_metrics']['precision']:.4f} |",
        f"| Duyarlılık | {heldout['test_metrics']['recall']:.4f} |",
        f"| F1 | {heldout['test_metrics']['f1_score']:.4f} |",
        f"| Doğruluk | {heldout['test_metrics']['accuracy']:.4f} |",
        f"| FPR | {heldout['test_metrics']['fpr']:.4f} |",
        f"| ROC-AUC | {heldout['test_metrics']['roc_auc']:.4f} |",
        f"| PR-AUC | {heldout['test_metrics']['pr_auc']:.4f} |",
        "",
        "## Tamamlayıcı sentetik model (`behavioral-v1`, gerçek CSIC'den ayrı)",
        "",
        f"- Artefakt: `models/{beh_meta['artifact']['file']}`; SHA-256: "
        f"`{snapshot['supplementary_synthetic_model']['artifact_sha256']}`",
        f"- Eşik: `{beh_meta['threshold']}`",
        f"- Senaryo değerlendirmesi (`reports/metrics/scenario_eval_results.json`): "
        f"kesinlik {scenario['scenario_metrics']['precision']:.4f}, duyarlılık "
        f"{scenario['scenario_metrics']['recall']:.4f}, F1 "
        f"{scenario['scenario_metrics']['f1_score']:.4f}.",
        "",
        "## Koruma politikası",
        "",
        "- Özgün `core-http-v1` ve `behavioral-v1` artefaktları ile M10 resmi test dosyaları",
        "  değiştirilmez; M11 çıktıları `reports/optimization/` altında ayrı tutulur.",
        "- M11 iç değerlendirmesi yalnızca geliştirme verisinden yeni gruplanmış bölümler kullanır",
        "  (`reports/optimization/m11_protocol.json`); resmi test yalnızca dondurma sonrası betimsel",
        "  kıyaslama içindir.",
        "- Sentetik `behavioral-v1` metrikleri hiçbir zaman gerçek CSIC metrikleriyle birleştirilmez.",
        "- Makine-okunur tam anlık görüntü: `reports/optimization/baseline_snapshot.json`.",
        "",
    ]
    md_path = OUTPUT_DIR / "baseline_snapshot.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Baseline snapshot written: {json_path}")
    print(f"Baseline markdown written: {md_path}")
    print(f"Original commit: {snapshot['git']['original_commit_sha']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
