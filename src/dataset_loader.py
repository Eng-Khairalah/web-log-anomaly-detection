"""CSIC 2010 HTTP dataset loader, validator, auditor and deterministic splitter.

The CSIC 2010 release consists of three raw HTTP request files:

* ``normalTrafficTraining.txt`` — 36,000 normal requests (training partition)
* ``normalTrafficTest.txt`` — 36,000 normal requests (test partition)
* ``anomalousTrafficTest.txt`` — 25,065 anomalous requests (test partition)

Each record is a raw HTTP/1.1 request (absolute-form request target, headers,
optional body). Requests are separated by blank lines; the next record starts
at a line matching ``METHOD <target> HTTP/x.y``. Records are separated
reliably by scanning for those request-start lines instead of naively
splitting on blank lines (POST requests contain a mandatory blank line
between headers and body).

Labels are binary and come exclusively from official file membership. The
release provides **no** per-record attack-category labels, status codes,
timestamps, client IP addresses or request rates; those fields are therefore
never invented.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.url_normalization import normalize_request_target

__all__ = [
    "DEFAULT_SEED",
    "EXPECTED_FILES",
    "VAL_ANOMALY_FRACTION",
    "VAL_NORMAL_GROUP_FRACTION",
    "DatasetFormatError",
    "DatasetSplits",
    "ParseResult",
    "build_dataset_audit",
    "load_csic_dataset",
    "parse_csic_file",
    "parse_csic_text",
    "split_csic_dataset",
]

EXPECTED_FILES: dict[str, dict[str, Any]] = {
    "normalTrafficTraining.txt": {"partition": "normal_training", "label": 0},
    "normalTrafficTest.txt": {"partition": "normal_test", "label": 0},
    "anomalousTrafficTest.txt": {"partition": "anomalous_test", "label": 1},
}

DATASET_COLUMNS: list[str] = [
    "record_id",
    "source_file",
    "partition",
    "label",
    "method",
    "url",
    "raw_target",
    "http_version",
    "body",
    "user_agent",
    "content_type",
    "content_length_declared",
    "content_length_valid",
    "header_count",
    "malformed_header_count",
    "request_bytes",
    "request_fingerprint",
    "raw_fingerprint",
]

DEFAULT_SEED = 42
VAL_NORMAL_GROUP_FRACTION = 0.20
VAL_ANOMALY_FRACTION = 0.40

# HTTP method token, a non-empty request target, and an HTTP version.
REQUEST_LINE_RE = re.compile(r"^([!#$%&'*+\-.^_`|~0-9A-Za-z]+) (\S+) (HTTP/\d(?:\.\d)?)$")
# Well-formed header line ("Name: value" or "Name:" with optional whitespace).
HEADER_RE = re.compile(r"^([!#$%&'*+\-.^_`|~0-9A-Za-z]+):\s*(.*)$")
# Tolerated but malformed header line ("Accept:text/html" — no space after colon).
TOLERANT_HEADER_RE = re.compile(r"^([A-Za-z0-9\-]+):(.*)$")


class DatasetFormatError(Exception):
    """Raised when the CSIC dataset is missing, unreadable or has no valid records."""


@dataclass
class ParseResult:
    """Result of parsing a single CSIC text file or string."""

    records: list[dict[str, Any]]
    stats: dict[str, Any]


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("latin-1", errors="replace")).hexdigest()


def _empty_stats(source_file: str, partition: str, label: int, total_lines: int) -> dict[str, Any]:
    return {
        "source_file": source_file,
        "partition": partition,
        "label": label,
        "total_lines": total_lines,
        "valid_records": 0,
        "invalid_records": 0,
        "malformed_header_lines": 0,
        "content_length_mismatches": 0,
        "header_presence": {},
        "invalid_examples": [],
        "encoding": "latin-1",
    }


def parse_csic_text(
    text: str,
    *,
    source_file: str = "inline",
    partition: str = "anomalous_test",
    label: int = 1,
    start_index: int = 0,
) -> ParseResult:
    """Parse CSIC-formatted text into validated request records and parse statistics.

    Malformed blocks (invalid request line, missing header/body separator) are
    counted in ``stats["invalid_records"]`` with examples and are not emitted as
    records. They are never silently treated as normal traffic. Header lines
    missing the space after the colon are tolerated (as present in the CSIC
    PUT requests) and counted in ``malformed_header_lines``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if text.startswith("\ufeff"):
        text = text[1:]
    normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized_text.split("\n")
    stats = _empty_stats(source_file, partition, label, len(lines))
    header_presence: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    invalid_examples: list[dict[str, Any]] = []

    index = 0
    line_count = len(lines)
    record_number = start_index

    while index < line_count:
        line = lines[index]
        if not line.strip():
            index += 1
            continue

        match = REQUEST_LINE_RE.match(line)
        if match is None:
            stats["invalid_records"] += 1
            if len(invalid_examples) < 5:
                invalid_examples.append(
                    {"line": index + 1, "reason": "invalid request line", "content": line[:120]}
                )
            index += 1
            while index < line_count and REQUEST_LINE_RE.match(lines[index]) is None:
                index += 1
            continue

        method = match.group(1).upper()
        raw_target = match.group(2)
        http_version = match.group(3)

        index += 1
        header_lines: list[str] = []
        blank_found = False
        while index < line_count:
            current = lines[index]
            if REQUEST_LINE_RE.match(current) is not None:
                break
            if current == "":
                blank_found = True
                index += 1
                break
            header_lines.append(current)
            index += 1

        if not blank_found:
            stats["invalid_records"] += 1
            if len(invalid_examples) < 5:
                invalid_examples.append(
                    {
                        "line": index,
                        "reason": "missing header/body separator",
                        "content": line[:120],
                    }
                )
            continue

        body_lines: list[str] = []
        while index < line_count and REQUEST_LINE_RE.match(lines[index]) is None:
            body_lines.append(lines[index])
            index += 1
        while body_lines and body_lines[-1] == "":
            body_lines.pop()
        body = "\n".join(body_lines)

        headers: dict[str, str] = {}
        malformed_headers = 0
        for header_line in header_lines:
            header_match = HEADER_RE.match(header_line)
            if header_match is not None:
                name = header_match.group(1)
                value = header_match.group(2).strip()
            else:
                tolerant_match = TOLERANT_HEADER_RE.match(header_line)
                malformed_headers += 1
                stats["malformed_header_lines"] += 1
                if tolerant_match is None:
                    continue
                name = tolerant_match.group(1)
                value = tolerant_match.group(2).strip()
            key = name.lower()
            headers[key] = value
            header_presence[key] += 1

        content_length_declared: int | None = None
        content_length_valid: bool | None = None
        raw_content_length = headers.get("content-length")
        if raw_content_length is not None:
            try:
                content_length_declared = int(raw_content_length)
            except ValueError:
                content_length_valid = False
                content_length_declared = None
                malformed_headers += 1
                stats["malformed_header_lines"] += 1
            else:
                body_bytes = len(body.encode("latin-1", errors="replace"))
                content_length_valid = content_length_declared == body_bytes
                if not content_length_valid:
                    stats["content_length_mismatches"] += 1

        normalized_url, _, _ = normalize_request_target(raw_target)
        canonical_block = "\n".join([line, *header_lines, "", body])
        request_fingerprint = _sha256_text(f"{method}\n{normalized_url}\n{body}")

        records.append(
            {
                "record_id": f"{partition}-{record_number:06d}",
                "source_file": source_file,
                "partition": partition,
                "label": int(label),
                "method": method,
                "url": normalized_url,
                "raw_target": raw_target,
                "http_version": http_version,
                "body": body,
                "user_agent": headers.get("user-agent"),
                "content_type": headers.get("content-type"),
                "content_length_declared": content_length_declared,
                "content_length_valid": content_length_valid,
                "header_count": len(header_lines),
                "malformed_header_count": malformed_headers,
                "request_bytes": len(canonical_block.encode("latin-1", errors="replace")),
                "request_fingerprint": request_fingerprint,
                "raw_fingerprint": _sha256_text(canonical_block),
            }
        )
        record_number += 1

    stats["valid_records"] = len(records)
    stats["header_presence"] = dict(sorted(header_presence.items()))
    stats["invalid_examples"] = invalid_examples
    return ParseResult(records=records, stats=stats)


def parse_csic_file(
    path: str | Path,
    *,
    partition: str,
    label: int,
    start_index: int = 0,
) -> ParseResult:
    """Read a CSIC raw text file (Latin-1 bytes) and parse it."""
    file_path = Path(path)
    if not file_path.is_file():
        raise DatasetFormatError(f"CSIC file not found: {file_path}")
    raw = file_path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    text = raw.decode("latin-1")
    return parse_csic_text(
        text,
        source_file=file_path.name,
        partition=partition,
        label=label,
        start_index=start_index,
    )


def _records_to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(records, columns=DATASET_COLUMNS)
    frame["content_length_declared"] = frame["content_length_declared"].astype("Int64")
    frame["content_length_valid"] = frame["content_length_valid"].astype("boolean")
    for column in (
        "header_count",
        "malformed_header_count",
        "request_bytes",
        "label",
    ):
        frame[column] = frame[column].astype("int64")
    return frame


def load_csic_dataset(
    raw_dir: str | Path,
    *,
    expected_files: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Load all CSIC 2010 raw files into a single validated DataFrame.

    Raises
    ------
    DatasetFormatError
        If a required file is missing or no valid request could be parsed.
    """
    directory = Path(raw_dir)
    file_specs = EXPECTED_FILES if expected_files is None else expected_files
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    for file_name, spec in file_specs.items():
        path = directory / file_name
        if not path.is_file():
            missing.append(str(path))
            continue
        result = parse_csic_file(
            path,
            partition=str(spec["partition"]),
            label=int(spec["label"]),
            start_index=0,
        )
        records.extend(result.records)
    if missing:
        raise DatasetFormatError(
            "Required CSIC file(s) not found: "
            + ", ".join(missing)
            + ". Run 'python scripts/acquire_dataset.py' first."
        )
    if not records:
        raise DatasetFormatError(
            f"No valid CSIC request was parsed from {directory}. "
            "Check the raw files or run 'python scripts/acquire_dataset.py'."
        )
    return _records_to_frame(records)


# ---------------------------------------------------------------------------
# Dataset audit
# ---------------------------------------------------------------------------


def _file_checksums(raw_dir: Path) -> dict[str, dict[str, Any]]:
    checksums: dict[str, dict[str, Any]] = {}
    for file_name in EXPECTED_FILES:
        path = raw_dir / file_name
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        checksums[file_name] = {"size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    return checksums


def _method_distribution(frame: pd.DataFrame) -> dict[str, int]:
    if frame.empty:
        return {}
    counts = frame["method"].value_counts().sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def _fingerprint_overlap(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, int]:
    if left.empty or right.empty:
        return {"unique_fingerprints": 0, "left_records": 0, "right_records": 0}
    left_set = set(left["request_fingerprint"].astype(str))
    right_set = set(right["request_fingerprint"].astype(str))
    shared = left_set & right_set
    return {
        "unique_fingerprints": len(shared),
        "left_records": int(left["request_fingerprint"].astype(str).isin(shared).sum()),
        "right_records": int(right["request_fingerprint"].astype(str).isin(shared).sum()),
    }


def build_dataset_audit(
    frame: pd.DataFrame,
    *,
    parse_stats: dict[str, dict[str, Any]] | None = None,
    raw_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable, reproducible dataset audit document."""
    if frame.empty:
        raise DatasetFormatError("Cannot build a dataset audit from an empty DataFrame.")
    for column in ("partition", "label", "method", "request_fingerprint", "raw_fingerprint"):
        if column not in frame.columns:
            raise DatasetFormatError(f"Dataset frame is missing required column '{column}'.")

    total_records = int(len(frame))
    normal_count = int((frame["label"] == 0).sum())
    anomalous_count = int((frame["label"] == 1).sum())

    partition_stats: dict[str, dict[str, Any]] = {}
    for partition in sorted(frame["partition"].astype(str).unique()):
        part = frame[frame["partition"].astype(str) == partition]
        partition_stats[partition] = {
            "records": int(len(part)),
            "normal_records": int((part["label"] == 0).sum()),
            "anomalous_records": int((part["label"] == 1).sum()),
            "method_distribution": _method_distribution(part),
            "unique_fingerprints": int(part["request_fingerprint"].nunique()),
            "fingerprint_duplicate_records": int(len(part) - part["request_fingerprint"].nunique()),
            "unique_urls": int(part["url"].nunique()),
        }

    missing_values: dict[str, int] = {}
    for column in frame.columns:
        missing_values[column] = int(frame[column].isna().sum())
    empty_url_records = int((frame["url"].isna() | (frame["url"].astype(str) == "")).sum())
    empty_body_records = (
        int((frame["body"].isna() | (frame["body"].astype(str) == "")).sum())
        if "body" in frame.columns
        else 0
    )
    empty_ua_records = (
        int(
            (frame["user_agent"].isna() | (frame["user_agent"].astype(str).str.strip() == "")).sum()
        )
        if "user_agent" in frame.columns
        else 0
    )

    fingerprint_counts = frame["request_fingerprint"].astype(str).value_counts()

    by_partition = {name: frame[frame["partition"].astype(str) == name] for name in partition_stats}
    cross_partition_overlaps: dict[str, dict[str, int]] = {}
    part_names = sorted(by_partition)
    for i, left_name in enumerate(part_names):
        for right_name in part_names[i + 1 :]:
            key = f"{left_name}_vs_{right_name}"
            cross_partition_overlaps[key] = _fingerprint_overlap(
                by_partition[left_name], by_partition[right_name]
            )

    invalid_records = 0
    malformed_header_lines = (
        int(frame["malformed_header_count"].sum())
        if "malformed_header_count" in frame.columns
        else 0
    )
    content_length_mismatches = (
        int((frame["content_length_valid"] == False).sum())  # noqa: E712
        if "content_length_valid" in frame.columns
        else 0
    )
    header_presence: Counter[str] = Counter()
    per_file_stats: dict[str, dict[str, Any]] = {}
    if parse_stats:
        for file_name, file_stats in parse_stats.items():
            invalid_records += int(file_stats.get("invalid_records", 0))
            header_presence.update(file_stats.get("header_presence", {}))
            per_file_stats[file_name] = {
                "valid_records": int(file_stats.get("valid_records", 0)),
                "invalid_records": int(file_stats.get("invalid_records", 0)),
                "malformed_header_lines": int(file_stats.get("malformed_header_lines", 0)),
                "content_length_mismatches": int(file_stats.get("content_length_mismatches", 0)),
                "invalid_examples": list(file_stats.get("invalid_examples", [])),
            }

    audit: dict[str, Any] = {
        "dataset": "HTTP Dataset CSIC 2010",
        "total_records": total_records,
        "normal_records": normal_count,
        "anomalous_records": anomalous_count,
        "anomalous_ratio": round(anomalous_count / total_records, 6) if total_records else 0.0,
        "partition_statistics": partition_stats,
        "http_method_distribution": _method_distribution(frame),
        "http_version_distribution": (
            {str(k): int(v) for k, v in frame["http_version"].value_counts().sort_index().items()}
            if "http_version" in frame.columns
            else {}
        ),
        "missing_values_by_field": missing_values,
        "empty_value_counts": {
            "empty_url_records": empty_url_records,
            "empty_body_records": empty_body_records,
            "empty_user_agent_records": empty_ua_records,
        },
        "note_empty_body": (
            "GET requests legitimately have an empty body; POST/PUT records carry a "
            "form-urlencoded body in CSIC 2010. Empty bodies are not missing values."
        ),
        "duplicates": {
            "fingerprint_definition": "sha256(method + '\\n' + normalized_url + '\\n' + body)",
            "unique_request_fingerprints": int(frame["request_fingerprint"].nunique()),
            "fingerprint_duplicate_records": int(
                total_records - frame["request_fingerprint"].nunique()
            ),
            "unique_raw_fingerprints": int(frame["raw_fingerprint"].nunique()),
            "raw_duplicate_records": int(total_records - frame["raw_fingerprint"].nunique()),
            "most_common_fingerprint_count": int(fingerprint_counts.iloc[0]),
            "note": (
                "Raw duplicates include headers/cookies; fingerprint duplicates share the "
                "model-visible request (method, url, body). Duplicates are retained."
            ),
        },
        "invalid_records": invalid_records,
        "malformed_header_lines": malformed_header_lines,
        "content_length_mismatches": content_length_mismatches,
        "header_presence_counts": dict(sorted(header_presence.items())),
        "per_file_parse_statistics": per_file_stats,
        "cross_partition_fingerprint_overlaps": cross_partition_overlaps,
        "attack_categories": {
            "available": False,
            "note": (
                "The official CSIC 2010 files provide only binary normal/anomalous labels via "
                "file membership. No per-record SQLi/XSS/directory-scan labels exist, so "
                "attack-category metrics are never derived from CSIC ground truth."
            ),
        },
        "available_fields": {
            "from_source": [
                "method",
                "url (origin-form normalized from absolute-form target)",
                "http_version",
                "body",
                "headers (selected: User-Agent, Content-Type, Content-Length)",
            ],
            "unavailable_in_source": [
                "status_code",
                "timestamp",
                "client_ip",
                "request_rate",
                "failed_request_ratio",
                "response_size",
                "attack_category",
            ],
        },
        "encoding": {
            "decoded_as": "latin-1",
            "line_endings_normalized": "CRLF/CR -> LF",
        },
    }
    if raw_dir is not None:
        audit["raw_file_checksums"] = _file_checksums(Path(raw_dir))
    return audit


# ---------------------------------------------------------------------------
# Deterministic train / validation / held-out test split
# ---------------------------------------------------------------------------


def _stable_uniform(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


@dataclass
class DatasetSplits:
    """Deterministic partitions derived from the official CSIC 2010 release."""

    train: pd.DataFrame
    validation_normal: pd.DataFrame
    validation_anomalous: pd.DataFrame
    test_normal: pd.DataFrame
    test_anomalous: pd.DataFrame
    audit: dict[str, Any]

    def frames(self) -> dict[str, pd.DataFrame]:
        return {
            "train": self.train,
            "validation_normal": self.validation_normal,
            "validation_anomalous": self.validation_anomalous,
            "test_normal": self.test_normal,
            "test_anomalous": self.test_anomalous,
        }


def _split_summary(name: str, frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "records": int(len(frame)),
        "normal_records": int((frame["label"] == 0).sum()),
        "anomalous_records": int((frame["label"] == 1).sum()),
        "unique_fingerprints": int(frame["request_fingerprint"].nunique()),
        "method_distribution": _method_distribution(frame),
    }


def split_csic_dataset(
    frame: pd.DataFrame,
    *,
    seed: int = DEFAULT_SEED,
    val_normal_group_fraction: float = VAL_NORMAL_GROUP_FRACTION,
    val_anomaly_fraction: float = VAL_ANOMALY_FRACTION,
) -> DatasetSplits:
    """Create leakage-controlled train/validation/held-out test partitions.

    * ``normalTrafficTraining`` records are grouped by request fingerprint
      (``method, url, body``) and assigned to train or validation-normal using
      a deterministic SHA-256 hash bucket, so no fingerprint is shared between
      train and validation-normal.
    * ``anomalousTrafficTest`` records are split deterministically into
      validation-anomalous and held-out test-anomalous. The validation-anomalous
      subset is used for hyperparameter selection and threshold calibration.
    * ``normalTrafficTest`` is kept intact as held-out test-normal.
    * The held-out test partitions are never used by model selection.
    """
    if not 0.0 < val_normal_group_fraction < 1.0:
        raise ValueError("val_normal_group_fraction must be in (0, 1)")
    if not 0.0 < val_anomaly_fraction < 1.0:
        raise ValueError("val_anomaly_fraction must be in (0, 1)")
    required = {"partition", "label", "request_fingerprint", "record_id", "method"}
    missing = required - set(frame.columns)
    if missing:
        raise DatasetFormatError(f"Dataset frame is missing columns: {sorted(missing)}")

    normal_train_pool = frame[frame["partition"] == "normal_training"]
    normal_test_pool = frame[frame["partition"] == "normal_test"]
    anomalous_pool = frame[frame["partition"] == "anomalous_test"]
    if normal_train_pool.empty or normal_test_pool.empty or anomalous_pool.empty:
        raise DatasetFormatError(
            "Expected partitions 'normal_training', 'normal_test' and 'anomalous_test' "
            "with at least one record each."
        )

    normal_validation_mask = (
        normal_train_pool["request_fingerprint"]
        .astype(str)
        .map(lambda fp: _stable_uniform(f"normal:{fp}", seed) < val_normal_group_fraction)
    )
    validation_normal = normal_train_pool[normal_validation_mask].reset_index(drop=True)
    train = normal_train_pool[~normal_validation_mask].reset_index(drop=True)

    anomalous_validation_mask = pd.Series(
        [
            _stable_uniform(f"anomaly:{record_id}:{fingerprint}", seed) < val_anomaly_fraction
            for record_id, fingerprint in zip(
                anomalous_pool["record_id"].astype(str),
                anomalous_pool["request_fingerprint"].astype(str),
                strict=True,
            )
        ],
        index=anomalous_pool.index,
    )
    validation_anomalous = anomalous_pool[anomalous_validation_mask].reset_index(drop=True)
    test_anomalous = anomalous_pool[~anomalous_validation_mask].reset_index(drop=True)
    test_normal = normal_test_pool.reset_index(drop=True)

    for name, part in (
        ("train", train),
        ("validation_normal", validation_normal),
        ("validation_anomalous", validation_anomalous),
        ("test_normal", test_normal),
        ("test_anomalous", test_anomalous),
    ):
        if part.empty:
            raise DatasetFormatError(f"Split '{name}' is empty; check the input dataset.")

    frames = {
        "train": train,
        "validation_normal": validation_normal,
        "validation_anomalous": validation_anomalous,
        "validation": pd.concat([validation_normal, validation_anomalous], ignore_index=True),
        "test_normal": test_normal,
        "test_anomalous": test_anomalous,
        "test": pd.concat([test_normal, test_anomalous], ignore_index=True),
    }
    summary_keys = (
        "train",
        "validation_normal",
        "validation_anomalous",
        "validation",
        "test_normal",
        "test_anomalous",
        "test",
    )
    overlap_checks = {
        "train_vs_validation_normal": _fingerprint_overlap(train, validation_normal),
        "train_vs_test_normal": _fingerprint_overlap(train, test_normal),
        "validation_normal_vs_test_normal": _fingerprint_overlap(validation_normal, test_normal),
        "train_vs_validation_anomalous": _fingerprint_overlap(train, validation_anomalous),
        "train_vs_test_anomalous": _fingerprint_overlap(train, test_anomalous),
        "validation_anomalous_vs_test_anomalous": _fingerprint_overlap(
            validation_anomalous, test_anomalous
        ),
    }
    audit: dict[str, Any] = {
        "seed": int(seed),
        "strategy": {
            "normal_train_group_fraction_for_validation": float(val_normal_group_fraction),
            "anomalous_test_fraction_for_validation": float(val_anomaly_fraction),
            "train_validation_normal_split": (
                "Group split by request fingerprint via SHA-256 hash bucket; a fingerprint "
                "appears in exactly one of train or validation_normal."
            ),
            "anomalous_split": (
                "Deterministic SHA-256 hash bucket of record_id + fingerprint; the validation "
                "fraction calibrates thresholds and selects hyperparameters, the rest is held "
                "out for final evaluation."
            ),
            "test_normal": "Entire official normalTrafficTest.txt held out untouched.",
            "held_out_test_never_used_for_selection": True,
        },
        "counts": {key: int(len(frames[key])) for key in summary_keys},
        "splits": {key: _split_summary(key, frames[key]) for key in summary_keys},
        "duplicate_checks": overlap_checks,
        "duplicate_handling": {
            "removed_records": 0,
            "policy": (
                "No record is removed. Train/validation-normal are fingerprint-disjoint by "
                "construction. Overlaps between train and the official normal test set are "
                "reported here and retained in the held-out test to preserve the official "
                "partition; evaluate.py additionally reports a sensitivity analysis that "
                "excludes train-overlapping test-normal records. Anomalous records are never "
                "discarded."
            ),
        },
        "reproducibility": {
            "deterministic": True,
            "hash_function": "sha256",
            "seed": int(seed),
            "depends_on_row_order": False,
        },
    }
    return DatasetSplits(
        train=train,
        validation_normal=validation_normal,
        validation_anomalous=validation_anomalous,
        test_normal=test_normal,
        test_anomalous=test_anomalous,
        audit=audit,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CSIC 2010 veri setini yukle, denetle ve deterministik bolumlere ayir"
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("reports/metrics/dataset_audit.json"))
    parser.add_argument(
        "--split-output", type=Path, default=Path("reports/metrics/split_statistics.json")
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    try:
        frame = load_csic_dataset(args.raw_dir)
    except DatasetFormatError as exc:
        print(f"[HATA] {exc}")
        return 1

    parse_stats: dict[str, dict[str, Any]] = {}
    for file_name, spec in EXPECTED_FILES.items():
        path = args.raw_dir / file_name
        if path.is_file():
            parse_stats[file_name] = parse_csic_file(
                path, partition=str(spec["partition"]), label=int(spec["label"])
            ).stats
    audit = build_dataset_audit(frame, parse_stats=parse_stats, raw_dir=args.raw_dir)
    splits = split_csic_dataset(frame, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.split_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.split_output.write_text(
        json.dumps(splits.audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("CSIC 2010 veri seti denetimi tamamlandi.")
    print(f"  Toplam kayit           : {audit['total_records']:,}")
    print(
        f"  Normal / Anormal       : {audit['normal_records']:,} / {audit['anomalous_records']:,}"
    )
    print(f"  HTTP metotlari         : {audit['http_method_distribution']}")
    print(f"  Gecersiz kayit         : {audit['invalid_records']}")
    print(f"  Bozuk baslik satirlari : {audit['malformed_header_lines']}")
    print(f"  Denetim dosyasi        : {args.output}")
    print("Bolumleme ozeti:")
    for key, value in splits.audit["counts"].items():
        print(f"  {key:22s}: {value:,}")
    print(f"  Bolumleme dosyasi      : {args.split_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
