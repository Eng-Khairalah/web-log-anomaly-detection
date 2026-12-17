"""Shared pytest fixtures and deterministic tiny CSIC-formatted test data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.behavioral_data import (
    BEHAVIORAL_FIXTURE_FILES,
    train_behavioral_model,
)
from src.train_model import train_core_model


def _request_block(method: str, target: str, body: str = "") -> str:
    headers = [
        f"{method} {target} HTTP/1.1",
        "Host: localhost:8080",
        "User-Agent: tiny-fixture-agent",
    ]
    if body:
        headers.append("Content-Type: application/x-www-form-urlencoded")
        headers.append(f"Content-Length: {len(body.encode('latin-1'))}")
    block = "\r\n".join(headers) + "\r\n\r\n"
    if body:
        block += body
    return block + "\r\n\r\n"


def write_tiny_csic_files(
    raw_dir: Path, *, normal_train: int = 240, normal_test: int = 40, anomalous: int = 80
) -> None:
    """Write tiny synthetic CSIC-formatted files for fast unit tests."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    training_blocks: list[str] = []
    for index in range(normal_train):
        if index % 4 == 0:
            product = index % 11
            body = f"id={product}&nombre=Producto{index % 7}&precio={10 + index % 90}"
            target = f"http://localhost:8080/tienda1/publico/anadir.jsp?id={product}"
            training_blocks.append(_request_block("POST", target, body))
        elif index % 4 == 1:
            target = (
                "http://localhost:8080/tienda1/publico/catalogo.jsp?"
                f"categoria={index % 9}&pagina={index % 5}"
            )
            training_blocks.append(_request_block("GET", target))
        elif index % 4 == 2:
            target = f"http://localhost:8080/tienda1/publico/producto.jsp?id={index % 23}&detalle=1"
            training_blocks.append(_request_block("GET", target))
        else:
            target = f"http://localhost:8080/tienda1/publico/registro.jsp?paso={index % 4}"
            training_blocks.append(_request_block("GET", target))
    (raw_dir / "normalTrafficTraining.txt").write_bytes("".join(training_blocks).encode("latin-1"))

    test_blocks: list[str] = []
    for index in range(normal_test):
        target = (
            "http://localhost:8080/tienda1/publico/catalogo.jsp?"
            f"categoria={index % 7}&pagina={index % 3}&test=1"
        )
        test_blocks.append(_request_block("GET", target))
    (raw_dir / "normalTrafficTest.txt").write_bytes("".join(test_blocks).encode("latin-1"))

    anomalous_blocks: list[str] = []
    payloads = [
        "/tienda1/publico/catalogo.jsp?categoria=%27%20OR%20%271%27%3D%271&pagina=1",
        "/tienda1/publico/buscar.jsp?q=%3Cscript%3Ealert(1)%3C/script%3E&x=1",
        "/tienda1/publico/producto.jsp?id=1%20UNION%20SELECT%20usuario,clave%20FROM%20usuarios--",
        "/tienda1/publico/catalogo.jsp?categoria=../../../../etc/passwd&archivo=1",
    ]
    for index in range(anomalous):
        if index % 5 == 0:
            body = "nombre=%27%3B+DROP+TABLE+usuarios%3B--&precio=1"
            target = "http://localhost:8080/tienda1/publico/anadir.jsp?id=1"
            anomalous_blocks.append(_request_block("POST", target, body))
        else:
            payload = payloads[index % len(payloads)]
            anomalous_blocks.append(
                _request_block("GET", f"http://localhost:8080{payload}&n={index}")
            )
    (raw_dir / "anomalousTrafficTest.txt").write_bytes("".join(anomalous_blocks).encode("latin-1"))


@pytest.fixture(scope="session")
def tiny_core_model(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Train once on tiny synthetic CSIC-formatted data with a reduced grid."""
    base = tmp_path_factory.mktemp("tiny_core_model")
    raw_dir = base / "raw"
    write_tiny_csic_files(raw_dir)
    models_dir = base / "models"
    metrics_dir = base / "metrics"
    result = train_core_model(
        raw_dir=raw_dir,
        models_dir=models_dir,
        metrics_dir=metrics_dir,
        seed=42,
        target_fpr=0.10,
        n_jobs=1,
        run_checks=True,
        grid={
            "n_estimators": [20, 40],
            "max_samples": [0.5, 1.0],
            "max_features": [1.0],
        },
    )
    return {
        "raw_dir": raw_dir,
        "models_dir": models_dir,
        "metrics_dir": metrics_dir,
        "result": result,
    }


def _behavioral_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "method": "GET",
        "url": "/tienda1/index.jsp",
        "status_code": 200,
        "request_rate": 3.0,
        "failed_request_ratio": 0.0,
        "label": "normal",
        "category": "normal",
    }
    row.update(overrides)
    return row


def write_tiny_behavioral_fixtures(directory: Path) -> None:
    """Write small synthetic behavioral JSONL fixtures for tests."""
    import json

    directory.mkdir(parents=True, exist_ok=True)
    train: list[dict[str, object]] = []
    for index in range(180):
        if index % 3 == 0:
            train.append(
                _behavioral_row(
                    method="POST",
                    url=f"/tienda1/publico/anadir.jsp?id={1 + index % 15}",
                    status_code=302,
                    request_rate=1.0 + (index % 7) * 0.4,
                    failed_request_ratio=0.0,
                )
            )
        else:
            train.append(
                _behavioral_row(
                    url=(
                        f"/tienda1/publico/catalogo.jsp?categoria={1 + index % 6}"
                        f"&pagina={1 + index % 4}"
                    ),
                    status_code=200 if index % 9 else 404,
                    request_rate=1.0 + (index % 9) * 0.6,
                    failed_request_ratio=0.0 if index % 9 else 0.03,
                )
            )
    validation: list[dict[str, object]] = []
    for index in range(70):
        validation.append(
            _behavioral_row(
                url=f"/tienda1/publico/producto.jsp?id={1 + index % 12}&detalle=1",
                status_code=200,
                request_rate=2.0 + (index % 8) * 0.5,
            )
        )
    for index in range(60):
        validation.append(
            _behavioral_row(
                url=f"/admin/probe{index}",
                status_code=404,
                request_rate=60.0 + (index % 20),
                failed_request_ratio=0.85,
                label="anomaly",
                category="directory_scan",
            )
        )
    for index in range(40):
        validation.append(
            _behavioral_row(
                url=(
                    f"/tienda1/publico/catalogo.jsp?categoria=1%27%20OR%20%271%27%3D%271&n={index}"
                ),
                status_code=200,
                request_rate=4.0 + (index % 5),
                failed_request_ratio=0.05,
                label="anomaly",
                category="sql_injection",
            )
        )
    for index in range(40):
        validation.append(
            _behavioral_row(
                url=f"/tienda1/publico/buscar.jsp?q=%3Cscript%3Ealert({index})%3C/script%3E",
                status_code=200,
                request_rate=5.0 + (index % 5),
                failed_request_ratio=0.05,
                label="anomaly",
                category="xss",
            )
        )
    eval_rows: list[dict[str, object]] = []
    for index in range(30):
        eval_rows.append(
            _behavioral_row(
                url=f"/tienda1/publico/catalogo.jsp?categoria={index % 5}",
                status_code=200,
                request_rate=2.5,
            )
        )
    for index in range(30):
        eval_rows.append(
            _behavioral_row(
                url=f"/backup/probe{index}",
                status_code=404,
                request_rate=80.0,
                failed_request_ratio=0.9,
                label="anomaly",
                category="directory_scan",
            )
        )
    for filename, rows in (
        (BEHAVIORAL_FIXTURE_FILES["train"], train),
        (BEHAVIORAL_FIXTURE_FILES["validation"], validation),
        (BEHAVIORAL_FIXTURE_FILES["scenario_eval"], eval_rows),
    ):
        content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
        (directory / filename).write_text(content, encoding="utf-8", newline="\n")


@pytest.fixture(scope="session")
def tiny_behavioral_model(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Train once on tiny synthetic behavioral fixtures with a reduced grid."""
    base = tmp_path_factory.mktemp("tiny_behavioral")
    fixtures_dir = base / "fixtures"
    write_tiny_behavioral_fixtures(fixtures_dir)
    models_dir = base / "models"
    metrics_dir = base / "metrics"
    result = train_behavioral_model(
        fixtures_dir=fixtures_dir,
        models_dir=models_dir,
        metrics_dir=metrics_dir,
        seed=11,
        target_fpr=0.10,
        n_jobs=1,
        grid={
            "n_estimators": [25, 50],
            "max_samples": [0.75, 1.0],
            "max_features": [1.0],
        },
    )
    return {
        "fixtures_dir": fixtures_dir,
        "models_dir": models_dir,
        "metrics_dir": metrics_dir,
        "result": result,
    }
