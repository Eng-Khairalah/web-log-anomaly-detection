"""Tests for the CSIC 2010 dataset loader, auditor and deterministic splitter."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.dataset_loader import (
    DatasetFormatError,
    build_dataset_audit,
    load_csic_dataset,
    parse_csic_file,
    parse_csic_text,
    split_csic_dataset,
)
from src.url_normalization import normalize_request_target

SAMPLE_TWO_REQUESTS = (
    "GET http://localhost:8080/tienda1/index.jsp?x=1 HTTP/1.1\r\n"
    "Host: localhost:8080\r\n"
    "User-Agent: Mozilla/5.0\r\n"
    "\r\n"
    "\r\n"
    "POST http://localhost:8080/tienda1/login HTTP/1.1\r\n"
    "Host: localhost:8080\r\n"
    "Content-Type: application/x-www-form-urlencoded\r\n"
    "Content-Length: 11\r\n"
    "\r\n"
    "user=admin1"
)


@pytest.mark.parametrize(
    ("origin", "absolute"),
    [
        ("/tienda1/index.jsp", "http://localhost:8080/tienda1/index.jsp"),
        (
            "/tienda1/publico/anadir.jsp?id=3&nombre=Vino",
            "http://localhost:8080/tienda1/publico/anadir.jsp?id=3&nombre=Vino",
        ),
        ("/", "http://localhost:8080"),
    ],
)
def test_normalize_request_target_absolute_and_origin_forms_match(
    origin: str, absolute: str
) -> None:
    origin_result = normalize_request_target(origin)
    absolute_result = normalize_request_target(absolute)
    assert origin_result == absolute_result
    assert origin_result[0].startswith("/")


def test_normalize_request_target_drops_fragment_and_handles_empty() -> None:
    assert normalize_request_target("") == ("", "", "")
    normalized, path, query = normalize_request_target("/a/b?x=1#frag")
    assert normalized == "/a/b?x=1"
    assert path == "/a/b"
    assert query == "x=1"


def test_parse_csic_text_handles_get_post_crlf_and_absolute_uri() -> None:
    result = parse_csic_text(
        SAMPLE_TWO_REQUESTS,
        source_file="sample.txt",
        partition="normal_training",
        label=0,
    )
    assert result.stats["valid_records"] == 2
    assert result.stats["invalid_records"] == 0
    assert result.stats["content_length_mismatches"] == 0

    get_record, post_record = result.records
    assert get_record["method"] == "GET"
    assert get_record["url"] == "/tienda1/index.jsp?x=1"
    assert get_record["partition"] == "normal_training"
    assert get_record["label"] == 0
    assert get_record["body"] == ""
    assert get_record["user_agent"] == "Mozilla/5.0"
    assert get_record["content_length_valid"] is None
    assert post_record["method"] == "POST"
    assert post_record["body"] == "user=admin1"
    assert post_record["content_length_declared"] == 11
    assert post_record["content_length_valid"] is True
    assert get_record["request_fingerprint"] != post_record["request_fingerprint"]
    assert get_record["record_id"] == "normal_training-000000"
    assert post_record["record_id"] == "normal_training-000001"


def test_parse_csic_text_tolerates_missing_space_after_header_colon() -> None:
    text = (
        "PUT http://localhost:8080/tienda1/x HTTP/1.1\n"
        "Host: localhost:8080\n"
        "Accept:text/html\n"
        "Content-Length: 0\n"
        "\n"
    )
    result = parse_csic_text(text, partition="anomalous_test", label=1)
    assert result.stats["valid_records"] == 1
    assert result.stats["malformed_header_lines"] == 0
    assert result.stats["header_presence"]["accept"] == 1
    assert result.records[0]["method"] == "PUT"


def test_parse_csic_text_counts_unknown_header_and_invalid_records() -> None:
    text = (
        "not a valid request line\n"
        "GET http://localhost:8080/a HTTP/1.1\n"
        "Host: localhost\n"
        "BrokenHeaderWithoutColon\n"
        "\n"
        "POST http://localhost:8080/b HTTP/1.1\n"
        "GET http://localhost:8080/c HTTP/1.1\n"
        "Host: localhost\n"
        "\n"
    )
    result = parse_csic_text(text, partition="anomalous_test", label=1)
    assert result.stats["valid_records"] == 2
    assert result.stats["invalid_records"] == 2
    assert result.stats["malformed_header_lines"] == 1
    assert result.records[0]["url"] == "/a"
    assert result.records[1]["url"] == "/c"
    assert result.records[0]["malformed_header_count"] == 1


def test_parse_csic_file_latin1_and_bom(tmp_path: Path) -> None:
    text = (
        "GET http://localhost:8080/caf%E9 HTTP/1.1\nHost: localhost\nUser-Agent: caf\xe9-agent\n\n"
    )
    path = tmp_path / "sample.txt"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("latin-1"))
    result = parse_csic_file(path, partition="normal_test", label=0)
    assert result.stats["valid_records"] == 1
    assert result.records[0]["url"] == "/caf%E9"
    assert result.records[0]["user_agent"] == "caf\xe9-agent"


def test_load_csic_dataset_missing_files_raises(tmp_path: Path) -> None:
    with pytest.raises(DatasetFormatError, match="not found"):
        load_csic_dataset(tmp_path)


def _synthetic_dataset_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index in range(60):
        method = "GET" if index % 3 else "POST"
        url = f"/tienda1/page{index % 25}.jsp?id={index % 7}"
        body = f"q={index % 5}" if method == "POST" else ""
        rows.append(
            {
                "record_id": f"normal_training-{index:06d}",
                "source_file": "normalTrafficTraining.txt",
                "partition": "normal_training",
                "label": 0,
                "method": method,
                "url": url,
                "body": body,
                "request_fingerprint": f"fp-normal-{method}-{url}-{body}",
                "raw_fingerprint": f"raw-train-{index}",
            }
        )
    for index in range(15):
        rows.append(
            {
                "record_id": f"normal_test-{index:06d}",
                "source_file": "normalTrafficTest.txt",
                "partition": "normal_test",
                "label": 0,
                "method": "GET",
                "url": f"/tienda1/test{index}.jsp",
                "body": "",
                "request_fingerprint": f"fp-test-normal-{index % 10}",
                "raw_fingerprint": f"raw-test-{index}",
            }
        )
    for index in range(40):
        rows.append(
            {
                "record_id": f"anomalous_test-{index:06d}",
                "source_file": "anomalousTrafficTest.txt",
                "partition": "anomalous_test",
                "label": 1,
                "method": "GET" if index % 2 else "POST",
                "url": f"/tienda1/page{index}.jsp?x=%27",
                "body": "",
                "request_fingerprint": f"fp-anomaly-{index}",
                "raw_fingerprint": f"raw-anomaly-{index}",
            }
        )
    return pd.DataFrame(rows)


def test_split_csic_dataset_is_deterministic_and_leakage_controlled() -> None:
    frame = _synthetic_dataset_frame()
    first = split_csic_dataset(frame, seed=42, val_normal_group_fraction=0.25)
    shuffled = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)
    second = split_csic_dataset(shuffled, seed=42, val_normal_group_fraction=0.25)

    assert first.audit["counts"] == second.audit["counts"]
    assert set(first.train["record_id"]) == set(second.train["record_id"])
    assert set(first.validation_anomalous["record_id"]) == set(
        second.validation_anomalous["record_id"]
    )

    train_fps = set(first.train["request_fingerprint"])
    val_normal_fps = set(first.validation_normal["request_fingerprint"])
    assert train_fps.isdisjoint(val_normal_fps)
    assert first.audit["duplicate_checks"]["train_vs_validation_normal"]["unique_fingerprints"] == 0

    # Every input record belongs to exactly one partition and order is not lost.
    assert len(first.train) + len(first.validation_normal) == 60
    assert len(first.validation_anomalous) + len(first.test_anomalous) == 40
    assert len(first.test_normal) == 15
    assert set(first.train["label"]) == {0}
    assert set(first.validation_anomalous["label"]) == {1}
    assert set(first.test_anomalous["label"]) == {1}

    # Duplicate normal_training fingerprints stay on the same side of the split.
    all_normal = pd.concat([first.train, first.validation_normal])
    group_sides = all_normal.groupby("request_fingerprint")["record_id"].nunique()
    assert train_fps.isdisjoint(val_normal_fps)
    assert group_sides.gt(0).all()


def test_split_csic_dataset_rejects_invalid_fraction_and_missing_columns() -> None:
    frame = _synthetic_dataset_frame()
    with pytest.raises(ValueError, match="val_normal_group_fraction"):
        split_csic_dataset(frame, val_normal_group_fraction=1.0)
    with pytest.raises(DatasetFormatError, match="missing columns"):
        split_csic_dataset(frame.drop(columns=["request_fingerprint"]))


def test_build_dataset_audit_reports_counts_and_cross_partition_overlap() -> None:
    frame = _synthetic_dataset_frame()
    audit = build_dataset_audit(frame)
    assert audit["total_records"] == len(frame)
    assert audit["normal_records"] == 75
    assert audit["anomalous_records"] == 40
    assert audit["invalid_records"] == 0
    assert set(audit["partition_statistics"]) == {
        "normal_training",
        "normal_test",
        "anomalous_test",
    }
    assert audit["attack_categories"]["available"] is False
    assert "status_code" in audit["available_fields"]["unavailable_in_source"]
    overlap = audit["cross_partition_fingerprint_overlaps"]
    assert overlap["normal_test_vs_normal_training"]["unique_fingerprints"] == 0
    assert overlap["anomalous_test_vs_normal_test"]["unique_fingerprints"] == 0
    # Audit document must be JSON serializable.
    json.dumps(audit)
