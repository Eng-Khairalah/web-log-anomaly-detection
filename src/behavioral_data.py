"""Deterministic synthetic behavioral data generator and ``behavioral-v1`` trainer.

IMPORTANT SEPARATION
--------------------
Everything produced by this module is **synthetic local simulation data**. It
is not real CSIC 2010 traffic and its metrics are never mixed with the primary
``core-http-v1`` CSIC 2010 evaluation. The synthetic data exists to exercise
the supplementary behavioral profile (``status_code``, ``request_rate``,
``failed_request_ratio`` plus core URL features), especially directory-scan
detection, and to provide controlled offline scenario fixtures for Person 2.

No network access is performed or required. Vulnerable systems are never
contacted; payload-like request targets are inert text strings.

Fixtures (written by ``python -m src.behavioral_data``):
* ``data/fixtures/behavioral_train.jsonl`` — normal-only training traffic
* ``data/fixtures/behavioral_val.jsonl`` — normal + anomalous validation mix
* ``data/fixtures/scenario_eval.jsonl`` — held-out labelled scenario evaluation
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.feature_extractor import (
    BEHAVIORAL_PROFILE,
    FEATURE_SCHEMA_VERSION,
    extract_feature_frame,
    feature_columns_for_profile,
    numeric_features_for_profile,
)
from src.preprocessor import preprocessor_feature_names
from src.train_model import (
    ARTIFACT_VERSION,
    BEHAVIORAL_ARTIFACT_FILENAME,
    BEHAVIORAL_METADATA_FILENAME,
    BEHAVIORAL_MODEL_VERSION,
    DEFAULT_GRID,
    DEFAULT_SEED,
    DEFAULT_TARGET_FPR,
    REFERENCES,
    SCORE_DEFINITION,
    SELECTION_METRIC,
    THRESHOLD_POLICY,
    _atomic_write_json,
    _configure_stdout,
    _library_versions,
    _save_model_artifact,
    _scaling_check,
    run_hyperparameter_search,
    sha256_file,
)

__all__ = [
    "BEHAVIORAL_CATEGORIES",
    "BEHAVIORAL_FIXTURE_FILES",
    "BEHAVIORAL_LIMITATIONS",
    "TRAIN_NORMAL_ROWS",
    "VAL_CATEGORY_ROWS",
    "VAL_NORMAL_ROWS",
    "EVAL_CATEGORY_ROWS",
    "EVAL_NORMAL_ROWS",
    "generate_behavioral_dataset",
    "load_behavioral_jsonl",
    "train_behavioral_model",
    "write_behavioral_fixtures",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"

BEHAVIORAL_CATEGORIES: tuple[str, ...] = (
    "normal",
    "sql_injection",
    "xss",
    "directory_scan",
)
BEHAVIORAL_FIXTURE_FILES: dict[str, str] = {
    "train": "behavioral_train.jsonl",
    "validation": "behavioral_val.jsonl",
    "scenario_eval": "scenario_eval.jsonl",
}
TRAIN_NORMAL_ROWS = 1_500
VAL_NORMAL_ROWS = 450
VAL_CATEGORY_ROWS = 300
EVAL_NORMAL_ROWS = 500
EVAL_CATEGORY_ROWS = 250

BEHAVIORAL_LIMITATIONS = [
    "Bu model yalnızca src/behavioral_data.py tarafından üretilen deterministik sentetik yerel "
    "simülasyon verisiyle eğitilmiştir; gerçek CSIC 2010 verisiyle eğitilmemiştir ve gerçek "
    "trafik üzerinde saha doğrulaması yapılmamıştır.",
    "Sentetik veri üretimi kural tabanlıdır; model bu simülasyon dağılımının örüntülerini "
    "öğrenir, gerçek dünyadaki tüm davranışsal saldırıları temsil ettiği iddia edilemez.",
    "Dizin tarama tespiti request_rate ve failed_request_ratio alanlarına dayanır; bu alanlar "
    "sağlanmadığında model eğitim medyanıyla doldurma yapar ve davranışsal hassasiyet azalır. "
    "Bu alanları Kişi 2'nin akış toplulaştırıcısı üretmelidir.",
    "Anomali skoru bir olasılık değildir; eşik doğrulama setinde FPR <= 0.05 kısıtı altında "
    "F1 en büyüklemesiyle kalibre edilmiştir.",
    "Bu modele ait hiçbir metrik CSIC 2010 gerçek veri sonuçlarıyla birleştirilmez veya "
    "karşılaştırmalı tek bir performans skoru olarak sunulmaz.",
]


def _make_row(
    *,
    method: str,
    url: str,
    status_code: int,
    request_rate: float,
    failed_request_ratio: float,
    label: str,
    category: str,
) -> dict[str, Any]:
    return {
        "method": method,
        "url": url,
        "status_code": int(status_code),
        "request_rate": round(float(request_rate), 2),
        "failed_request_ratio": round(float(failed_request_ratio), 4),
        "label": label,
        "category": category,
    }


def _normal_row(rng: random.Random) -> dict[str, Any]:
    templates = (
        "http://localhost:8080/tienda1/index.jsp",
        "http://localhost:8080/tienda1/publico/catalogo.jsp?categoria={cat}&pagina={page}",
        "http://localhost:8080/tienda1/publico/producto.jsp?id={pid}&detalle=1",
        "http://localhost:8080/tienda1/publico/registro.jsp?paso={step}",
        "http://localhost:8080/tienda1/publico/contacto.jsp",
    )
    roll = rng.random()
    if roll < 0.03:
        # Occasional legitimate broken link in normal browsing.
        url = f"http://localhost:8080/tienda1/publico/pagina{1 + rng.randrange(5)}.jsp"
        status_code = 404
        failed_ratio = rng.uniform(0.02, 0.12)
        method = "GET"
    elif roll < 0.20:
        product_id = 1 + rng.randrange(40)
        url = f"http://localhost:8080/tienda1/publico/anadir.jsp?id={product_id}"
        status_code = rng.choice([200, 200, 302])
        failed_ratio = rng.uniform(0.0, 0.04)
        method = "POST"
    else:
        template = templates[rng.randrange(len(templates))]
        url = template.format(
            cat=1 + rng.randrange(6),
            page=1 + rng.randrange(5),
            pid=1 + rng.randrange(40),
            step=1 + rng.randrange(3),
        )
        status_code = rng.choice([200, 200, 200, 200, 302])
        failed_ratio = rng.uniform(0.0, 0.05)
        method = "GET"
    rate = max(0.5, rng.uniform(0.5, 12.0))
    return _make_row(
        method=method,
        url=url,
        status_code=status_code,
        request_rate=rate,
        failed_request_ratio=failed_ratio,
        label="normal",
        category="normal",
    )


def _sql_injection_row(rng: random.Random) -> dict[str, Any]:
    token = rng.randrange(1, 60)
    payloads = (
        f"/tienda1/publico/catalogo.jsp?categoria=1%27%20OR%20%271%27%3D%271&pagina={1 + token % 5}",
        f"/tienda1/publico/producto.jsp?id={token}%20UNION%20SELECT%20usuario,clave%20FROM%20usuarios--",
        f"/tienda1/publico/buscar.jsp?q=%27%3B%20DROP%20TABLE%20usuarios%3B--&n={token}",
        f"/tienda1/login.jsp?usuario=admin%27--&clave=x{token}",
        f"/tienda1/publico/catalogo.jsp?categoria=1%20AND%201%3D1&orden={token}",
        f"/tienda1/publico/buscar.jsp?q=1%27%20OR%201%3D1--&ref={token}",
    )
    if rng.random() < 0.12:
        payload = payloads[rng.randrange(len(payloads))].replace("%27", "'")
    else:
        payload = payloads[rng.randrange(len(payloads))]
    method = "POST" if rng.random() < 0.1 else "GET"
    status_code = rng.choice([200, 200, 200, 404, 500])
    failed_ratio = rng.uniform(0.0, 0.25) if status_code < 400 else rng.uniform(0.15, 0.55)
    rate = rng.uniform(1.0, 28.0)
    return _make_row(
        method=method,
        url=f"http://localhost:8080{payload}",
        status_code=status_code,
        request_rate=rate,
        failed_request_ratio=failed_ratio,
        label="anomaly",
        category="sql_injection",
    )


def _xss_row(rng: random.Random) -> dict[str, Any]:
    token = rng.randrange(1, 80)
    payloads = (
        f"/tienda1/publico/buscar.jsp?q=%3Cscript%3Ealert({token})%3C/script%3E",
        f"/tienda1/publico/comentario.jsp?texto=%3Cimg%20src=x%20onerror=alert({token})%3E",
        "/tienda1/publico/buscar.jsp?q=%22%3E%3Cscript%3Edocument.cookie%3C/script%3E",
        f"/tienda1/publico/catalogo.jsp?categoria=%3Cb%3Ex{token}%3C/b%3E%3Cscript%3Ealert(1)%3C/script%3E",
        f"/tienda1/publico/buscar.jsp?q=javascript:alert({token})",
        f"/tienda1/publico/perfil.jsp?nombre=%3Csvg%20onload=alert({token})%3E",
    )
    payload = payloads[rng.randrange(len(payloads))]
    method = "POST" if rng.random() < 0.1 else "GET"
    status_code = rng.choice([200, 200, 200, 404])
    failed_ratio = rng.uniform(0.0, 0.2) if status_code < 400 else rng.uniform(0.1, 0.35)
    rate = rng.uniform(1.0, 24.0)
    return _make_row(
        method=method,
        url=f"http://localhost:8080{payload}",
        status_code=status_code,
        request_rate=rate,
        failed_request_ratio=failed_ratio,
        label="anomaly",
        category="xss",
    )


def _directory_scan_row(rng: random.Random) -> dict[str, Any]:
    paths = (
        "/admin",
        "/admin/login",
        "/administrator",
        "/backup",
        "/backup.zip",
        "/wp-admin",
        "/wp-login.php",
        "/.env",
        "/config.php",
        "/phpmyadmin",
        "/server-status",
        "/db.sql",
        "/old/",
        "/test/",
        "/tienda1/backup/",
        "/tienda1/admin/",
        "/.git/config",
        "/xmlrpc.php",
    )
    suffix = rng.randrange(0, 4)
    base = paths[rng.randrange(len(paths))]
    url_path = base if suffix == 0 else f"{base}{'_' + str(suffix) if '.' not in base else ''}"
    if suffix != 0 and "." in base:
        url_path = f"{base}?probe={suffix}"
    status_code = rng.choice([404, 404, 404, 404, 403, 403, 200])
    rate = rng.uniform(35.0, 160.0)
    failed_ratio = rng.uniform(0.68, 1.0)
    return _make_row(
        method="GET",
        url=f"http://localhost:8080{url_path}",
        status_code=status_code,
        request_rate=rate,
        failed_request_ratio=failed_ratio,
        label="anomaly",
        category="directory_scan",
    )


def generate_behavioral_dataset(seed: int = DEFAULT_SEED) -> dict[str, list[dict[str, Any]]]:
    """Return deterministic ``train``, ``validation`` and ``scenario_eval`` rows."""
    rng = random.Random(int(seed))
    generators = {
        "sql_injection": _sql_injection_row,
        "xss": _xss_row,
        "directory_scan": _directory_scan_row,
    }

    def build_split(
        *,
        prefix: str,
        n_normal: int,
        n_category: int,
        include_anomalies: bool,
    ) -> list[dict[str, Any]]:
        rows = [_normal_row(rng) for _ in range(n_normal)]
        if include_anomalies:
            for category in ("sql_injection", "xss", "directory_scan"):
                generator = generators[category]
                rows.extend(generator(rng) for _ in range(n_category))
        rng.shuffle(rows)
        output: list[dict[str, Any]] = []
        for index, row in enumerate(rows):
            enriched = dict(row)
            enriched["sample_id"] = f"{prefix}-{index:06d}"
            output.append(enriched)
        return output

    return {
        "train": build_split(
            prefix="behavioral_train",
            n_normal=TRAIN_NORMAL_ROWS,
            n_category=0,
            include_anomalies=False,
        ),
        "validation": build_split(
            prefix="behavioral_val",
            n_normal=VAL_NORMAL_ROWS,
            n_category=VAL_CATEGORY_ROWS,
            include_anomalies=True,
        ),
        "scenario_eval": build_split(
            prefix="scenario_eval",
            n_normal=EVAL_NORMAL_ROWS,
            n_category=EVAL_CATEGORY_ROWS,
            include_anomalies=True,
        ),
    }


def write_behavioral_fixtures(
    output_dir: str | Path = DEFAULT_FIXTURES_DIR,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Path]:
    """Write deterministic JSONL fixtures and return their paths."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    dataset = generate_behavioral_dataset(seed=seed)
    paths: dict[str, Path] = {}
    for split, filename in BEHAVIORAL_FIXTURE_FILES.items():
        path = directory / filename
        lines = [json.dumps(row, ensure_ascii=False) for row in dataset[split]]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        paths[split] = path
    return paths


def load_behavioral_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL fixture file and validate basic labeled-row structure."""
    file_path = Path(path)
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{file_path.name}:{line_number}: geçersiz JSON satırı") from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"{file_path.name}:{line_number}: satır bir JSON nesnesi olmalıdır"
                )
            for key in ("method", "url", "label", "category"):
                if key not in row:
                    raise ValueError(f"{file_path.name}:{line_number}: '{key}' alanı eksik")
            rows.append(row)
    if not rows:
        raise ValueError(f"{file_path.name}: boş fixture dosyası")
    return rows


def _category_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("category", "unknown")) for row in rows)
    return {category: int(counts.get(category, 0)) for category in BEHAVIORAL_CATEGORIES}


def train_behavioral_model(
    *,
    fixtures_dir: str | Path = DEFAULT_FIXTURES_DIR,
    models_dir: str | Path = REPO_ROOT / "models",
    metrics_dir: str | Path = REPO_ROOT / "reports" / "metrics",
    seed: int = DEFAULT_SEED,
    target_fpr: float = DEFAULT_TARGET_FPR,
    n_jobs: int = -1,
    grid: Mapping[str, Sequence[Any]] | None = None,
    fixture_seed: int | None = None,
) -> dict[str, Any]:
    """Train, calibrate and persist the synthetic-only ``behavioral-v1`` model."""
    fixtures_path = Path(fixtures_dir)
    models_path = Path(models_dir)
    metrics_path = Path(metrics_dir)
    total_started = time.perf_counter()
    fixture_seed_value = int(seed if fixture_seed is None else fixture_seed)

    fixture_paths = {
        split: fixtures_path / filename for split, filename in BEHAVIORAL_FIXTURE_FILES.items()
    }
    if not all(path.is_file() for path in fixture_paths.values()):
        write_behavioral_fixtures(fixtures_path, seed=fixture_seed_value)

    train_rows = load_behavioral_jsonl(fixture_paths["train"])
    validation_rows = load_behavioral_jsonl(fixture_paths["validation"])
    scenario_eval_rows = load_behavioral_jsonl(fixture_paths["scenario_eval"])

    invalid_train = [row for row in train_rows if row.get("label") != "normal"]
    if invalid_train:
        raise ValueError(
            "behavioral_train.jsonl yalnızca normal (label='normal') kayıtlar içermelidir; "
            "Isolation Forest normal-ağırlıklı eğitim beklenir."
        )
    validation_normal = [row for row in validation_rows if row.get("label") == "normal"]
    validation_anomalous = [row for row in validation_rows if row.get("label") == "anomaly"]
    if not validation_normal or not validation_anomalous:
        raise ValueError("behavioral_val.jsonl hem normal hem anomali doğrulama kaydı içermelidir.")

    feature_started = time.perf_counter()
    X_train = extract_feature_frame(train_rows, profile=BEHAVIORAL_PROFILE)
    X_val_normal = extract_feature_frame(validation_normal, profile=BEHAVIORAL_PROFILE)
    X_val_anomalous = extract_feature_frame(validation_anomalous, profile=BEHAVIORAL_PROFILE)
    feature_seconds = time.perf_counter() - feature_started

    search = run_hyperparameter_search(
        X_train,
        X_val_normal,
        X_val_anomalous,
        profile=BEHAVIORAL_PROFILE,
        seed=seed,
        target_fpr=target_fpr,
        grid=DEFAULT_GRID if grid is None else grid,
        n_jobs=n_jobs,
    )
    best_pipeline = search["best_pipeline"]
    best_candidate = search["best_candidate"]
    best_scores = search["best_scores"]
    best_metrics = best_candidate["validation_metrics"]
    calibration = best_candidate["threshold_calibration"]
    threshold = float(best_candidate["threshold"])
    best_params = best_pipeline.named_steps["model"].get_params()

    scaling_result = _scaling_check(
        selected_pipeline=best_pipeline,
        selected_scores=best_scores,
        X_train=X_train,
        X_val_normal=X_val_normal,
        X_val_anomalous=X_val_anomalous,
        profile=BEHAVIORAL_PROFILE,
        seed=seed,
        n_jobs=n_jobs,
    )

    trained_at_utc = datetime.now(UTC).isoformat(timespec="seconds")
    feature_columns = list(feature_columns_for_profile(BEHAVIORAL_PROFILE))
    numeric_features = list(numeric_features_for_profile(BEHAVIORAL_PROFILE))
    categorical_features = ["method"]
    preprocessor_names = preprocessor_feature_names(best_pipeline.named_steps["preprocessor"])

    hyperparameters = {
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
    }

    bundle: dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "model_version": BEHAVIORAL_MODEL_VERSION,
        "profile": BEHAVIORAL_PROFILE,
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
        "hyperparameters": hyperparameters,
        "random_seed": int(seed),
        "training_rows": int(len(train_rows)),
        "trained_at_utc": trained_at_utc,
        "data_source": "synthetic_local_simulation",
    }

    fixture_info: dict[str, dict[str, Any]] = {}
    for split, path in fixture_paths.items():
        rows = {
            "train": train_rows,
            "validation": validation_rows,
            "scenario_eval": scenario_eval_rows,
        }[split]
        fixture_info[BEHAVIORAL_FIXTURE_FILES[split]] = {
            "path": f"data/fixtures/{BEHAVIORAL_FIXTURE_FILES[split]}",
            "records": int(len(rows)),
            "category_counts": _category_counts(rows),
            "label_counts": {
                str(key): int(value)
                for key, value in sorted(Counter(str(row["label"]) for row in rows).items())
            },
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }

    validation_results_payload = {
        "generated_at_utc": trained_at_utc,
        "model_version": BEHAVIORAL_MODEL_VERSION,
        "profile": BEHAVIORAL_PROFILE,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "data_source": "synthetic_local_simulation",
        "real_csic_data_used": False,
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
        "model_version": BEHAVIORAL_MODEL_VERSION,
        "profile": BEHAVIORAL_PROFILE,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "model_family": "IsolationForest",
        "trained_at_utc": trained_at_utc,
        "score_definition": SCORE_DEFINITION,
        "threshold_direction": "greater_than",
        "threshold": threshold,
        "threshold_calibration": calibration,
        "hyperparameters": hyperparameters,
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
            "training_rows": int(len(train_rows)),
            "training_normal_rows": int(len(train_rows)),
            "training_anomalous_rows": 0,
            "validation_normal_rows": int(len(validation_normal)),
            "validation_anomalous_rows": int(len(validation_anomalous)),
            "random_seed": int(seed),
            "fixture_seed": fixture_seed_value,
            "numeric_scaling": False,
            "feature_extraction_seconds": round(float(feature_seconds), 4),
            "hyperparameter_search_seconds": float(search["total_search_seconds"]),
            "total_training_seconds": round(float(time.perf_counter() - total_started), 4),
        },
        "data_source": {
            "type": "synthetic_local_simulation",
            "generator": "src/behavioral_data.py",
            "generator_function": "generate_behavioral_dataset",
            "generator_seed": fixture_seed_value,
            "real_csic_data_used": False,
            "network_access_used": False,
            "fixtures": fixture_info,
            "note": (
                "Bu model ve metrikleri tamamen sentetiktir; CSIC 2010 gerçek veri sonuçlarıyla "
                "asla karıştırılmaz. Sahada doğrulanmamıştır."
            ),
        },
        "dataset": {
            "name": "Synthetic behavioral local simulation",
            "real_csic_data_used": False,
            "fixture_files": fixture_info,
        },
        "feature_columns": feature_columns,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "preprocessor_output_features": preprocessor_names,
        "validation_metrics": best_metrics,
        "scaling_check": scaling_result,
        "training_environment": _library_versions(),
        "known_limitations": BEHAVIORAL_LIMITATIONS,
        "references": REFERENCES,
    }

    artifact_path, artifact_info = _save_model_artifact(
        bundle=bundle,
        models_dir=models_path,
        artifact_filename=BEHAVIORAL_ARTIFACT_FILENAME,
    )
    metadata_path = models_path / BEHAVIORAL_METADATA_FILENAME
    metadata["artifact"] = artifact_info
    metadata["reports"] = {
        "validation_results_json": "reports/metrics/validation_results_behavioral.json",
        "validation_results_csv": "reports/metrics/validation_results_behavioral.csv",
        "scenario_eval_fixture": "data/fixtures/scenario_eval.jsonl",
    }
    _atomic_write_json(metadata_path, metadata)

    _atomic_write_json(
        metrics_path / "validation_results_behavioral.json", validation_results_payload
    )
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
                "validation_tp": metrics["tp"],
                "validation_tn": metrics["tn"],
                "validation_fp": metrics["fp"],
                "validation_fn": metrics["fn"],
                "fit_seconds": candidate["fit_seconds"],
                "selected": candidate["candidate_index"] == search["best_candidate_index"],
            }
        )
    pd.DataFrame(csv_rows).to_csv(
        metrics_path / "validation_results_behavioral.csv", index=False, lineterminator="\n"
    )

    return {
        "artifact_path": str(artifact_path),
        "metadata_path": str(metadata_path),
        "metadata": metadata,
        "validation_results": validation_results_payload,
        "fixture_info": fixture_info,
    }


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(
        description="Sentetik davranışsal (behavioral-v1) fixture verilerini üret"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIXTURES_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    try:
        paths = write_behavioral_fixtures(args.output_dir, seed=args.seed)
    except Exception as exc:  # noqa: BLE001
        print(f"[HATA] Sentetik fixture'lar üretilemedi: {exc}")
        return 1
    print("Sentetik davranışsal fixture'lar üretildi (yalnızca yerel simülasyon):")
    for split, path in paths.items():
        rows = load_behavioral_jsonl(path)
        counts = _category_counts(rows)
        print(f"  {split:14s}: {len(rows):5d} kayıt -> {path} | kategoriler={counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
