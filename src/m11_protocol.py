"""M11 experimental protocol: grouped development splits and leakage guards.

The original M10 partitions and artifacts are frozen.  M11 creates fresh
internal development partitions from the M10 development-visible data only:

* ``normalTrafficTraining`` (36,000 normal requests) is split by a canonical
  request-fingerprint group key into disjoint train / validation / evaluation
  normal sets (60 / 20 / 20 of the groups).
* The M10 ``validation_anomalous`` subset (10,095 anomalous requests from the
  40% development share of ``anomalousTrafficTest``) is split by the same
  canonical group key into disjoint validation / evaluation anomalous sets
  (50 / 50 within each HTTP method).

The canonical group key normalizes the request target to origin-form,
canonicalizes percent-encoding hex case, sorts query parameters and hashes
``method + canonical_url + body``.  This prevents exact and encoding/order
near-duplicate requests from crossing a split boundary.  The previously
observed official test partitions are never used here; they are reserved for a
descriptive post-freeze benchmark only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from src.dataset_loader import DEFAULT_SEED, split_csic_dataset
from src.url_normalization import normalize_request_target

__all__ = [
    "M11_PROTOCOL_VERSION",
    "build_m11_development_splits",
    "canonical_request_fingerprint",
    "near_duplicate_template_key",
    "split_overlap_audit",
]

M11_PROTOCOL_VERSION = "m11-dev-grouped-v1"
_HEX_ESCAPE_RE = re.compile(r"%[0-9a-fA-F]{2}")
TRAIN_GROUP_FRACTION = 0.60
VAL_NORMAL_GROUP_FRACTION = 0.20
ANOMALY_VAL_GROUP_FRACTION = 0.50


def _stable_uniform(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def _canonical_percent_case(text: str) -> str:
    return _HEX_ESCAPE_RE.sub(lambda match: match.group(0).upper(), text)


def canonical_request_fingerprint(method: Any, url: Any, body: Any = "") -> str:
    """Return the canonical request-fingerprint group key used by M11 splits.

    Absolute-form targets are reduced to origin-form, query parameters are
    sorted, percent-encoding hex letters are uppercased and missing bodies are
    treated as the empty string.  This groups exact duplicates and trivial
    encoding/order near-duplicates into one indivisible split group.
    """
    method_text = str(method).strip().upper()
    normalized, path, query = normalize_request_target("" if url is None else str(url).strip())
    del normalized
    if query:
        params = sorted(part for part in query.split("&") if part != "")
        canonical_url = f"{path}?{'&'.join(params)}" if params else path
    else:
        canonical_url = path
    canonical_url = _canonical_percent_case(canonical_url)
    body_text = "" if body is None else str(body)
    body_text = _canonical_percent_case(body_text)
    payload = f"{method_text}\n{canonical_url}\n{body_text}"
    return hashlib.sha256(payload.encode("latin-1", errors="replace")).hexdigest()


def near_duplicate_template_key(method: Any, url: Any, body: Any = "") -> str:
    """Coarse structural template key for residual near-duplicate diagnostics.

    CSIC normal traffic is generated from a small number of page templates with
    random values, so template overlap across random variants is expected.  It
    is reported as a diagnostic and is *not* used to collapse the benchmark.
    """
    _, path, query = normalize_request_target("" if url is None else str(url).strip())
    query_keys = sorted(
        {part.split("=", 1)[0].lower() for part in query.split("&") if part} if query else set()
    )
    body_text = "" if body is None else str(body)
    body_keys = sorted(
        {part.split("=", 1)[0].lower() for part in body_text.split("&") if part}
        if body_text
        else set()
    )
    return (
        f"{str(method).strip().upper()}|{_canonical_percent_case(path)}|"
        f"{','.join(query_keys)}|{','.join(body_keys)}"
    )


def _add_group_columns(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    enriched["m11_group_key"] = [
        canonical_request_fingerprint(method, url, body)
        for method, url, body in zip(
            enriched["method"].tolist(),
            enriched["url"].tolist(),
            enriched["body"].tolist() if "body" in enriched.columns else [None] * len(enriched),
            strict=True,
        )
    ]
    enriched["m11_template_key"] = [
        near_duplicate_template_key(method, url, body)
        for method, url, body in zip(
            enriched["method"].tolist(),
            enriched["url"].tolist(),
            enriched["body"].tolist() if "body" in enriched.columns else [None] * len(enriched),
            strict=True,
        )
    ]
    return enriched


def _method_distribution(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["method"].astype(str).value_counts().sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def _group_overlap(left: pd.DataFrame, right: pd.DataFrame, column: str) -> dict[str, int]:
    if left.empty or right.empty:
        return {"shared_groups": 0, "left_records": 0, "right_records": 0}
    shared = set(left[column].astype(str)) & set(right[column].astype(str))
    return {
        "shared_groups": int(len(shared)),
        "left_records": int(left[column].astype(str).isin(shared).sum()),
        "right_records": int(right[column].astype(str).isin(shared).sum()),
    }


def _split_summary(frame: pd.DataFrame) -> dict[str, Any]:
    has_body = (
        frame["body"].fillna("").astype(str).str.len() > 0
        if "body" in frame.columns
        else pd.Series(False, index=frame.index)
    )
    return {
        "records": int(len(frame)),
        "normal_records": int((frame["label"] == 0).sum()),
        "anomalous_records": int((frame["label"] == 1).sum()),
        "method_distribution": _method_distribution(frame),
        "unique_request_fingerprints": int(frame["request_fingerprint"].nunique()),
        "unique_canonical_groups": int(frame["m11_group_key"].nunique()),
        "unique_template_keys": int(frame["m11_template_key"].nunique()),
        "records_with_body": int(has_body.sum()),
    }


def split_overlap_audit(partitions: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """Audit exact, canonical-group and template overlaps across partitions."""
    names = list(partitions)
    canonical_pairs: dict[str, dict[str, int]] = {}
    exact_pairs: dict[str, dict[str, int]] = {}
    template_pairs: dict[str, dict[str, int]] = {}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            key = f"{left}__vs__{right}"
            canonical_pairs[key] = _group_overlap(
                partitions[left], partitions[right], "m11_group_key"
            )
            exact_pairs[key] = _group_overlap(
                partitions[left], partitions[right], "request_fingerprint"
            )
            template_pairs[key] = _group_overlap(
                partitions[left], partitions[right], "m11_template_key"
            )
    canonical_leaks = sum(value["shared_groups"] for value in canonical_pairs.values())
    exact_leaks = sum(value["shared_groups"] for value in exact_pairs.values())
    return {
        "canonical_group_overlaps": canonical_pairs,
        "exact_fingerprint_overlaps": exact_pairs,
        "template_overlap_diagnostic": template_pairs,
        "canonical_group_leakage_total": int(canonical_leaks),
        "exact_fingerprint_leakage_total": int(exact_leaks),
        "template_overlap_note": (
            "CSIC 2010 normal traffic is generated from 36 page templates with random values; "
            "template overlap across random variants is inherent to the dataset and is reported "
            "as a diagnostic. Exact duplicates and encoding/parameter-order near-duplicates "
            "are grouped and never cross a split boundary."
        ),
        "leakage_free_by_canonical_group": canonical_leaks == 0,
    }


def build_m11_development_splits(
    frame: pd.DataFrame,
    *,
    seed: int = DEFAULT_SEED,
    train_group_fraction: float = TRAIN_GROUP_FRACTION,
    val_normal_group_fraction: float = VAL_NORMAL_GROUP_FRACTION,
    anomaly_val_fraction: float = ANOMALY_VAL_GROUP_FRACTION,
) -> dict[str, Any]:
    """Create M11 internal grouped development partitions from M10 dev data.

    Returns a mapping with keys ``train_normal``, ``val_normal``,
    ``val_anomalous``, ``eval_normal``, ``eval_anomalous``, ``audit``.
    The held-out official test partitions are never touched.
    """
    if not 0.0 < train_group_fraction < 1.0:
        raise ValueError("train_group_fraction must be in (0, 1)")
    if not 0.0 < val_normal_group_fraction < 1.0:
        raise ValueError("val_normal_group_fraction must be in (0, 1)")
    if train_group_fraction + val_normal_group_fraction >= 1.0:
        raise ValueError("train and validation normal fractions must sum to less than 1")
    if not 0.0 < anomaly_val_fraction < 1.0:
        raise ValueError("anomaly_val_fraction must be in (0, 1)")
    required = {"partition", "label", "method", "request_fingerprint"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset frame is missing columns: {sorted(missing)}")

    enriched = _add_group_columns(frame)

    # M10 development-visible anomaly pool = the 40% validation share only.
    m10_splits = split_csic_dataset(frame, seed=seed)
    anomalous_pool = _add_group_columns(m10_splits.validation_anomalous.reset_index(drop=True))
    normal_pool = enriched[enriched["partition"] == "normal_training"].reset_index(drop=True)

    normal_groups = normal_pool["m11_group_key"].astype(str).unique().tolist()
    train_groups = {
        group
        for group in normal_groups
        if _stable_uniform(f"m11-normal:{group}", seed) < train_group_fraction
    }
    val_groups = {
        group
        for group in normal_groups
        if train_group_fraction
        <= _stable_uniform(f"m11-normal:{group}", seed)
        < train_group_fraction + val_normal_group_fraction
    }
    eval_groups = set(normal_groups) - train_groups - val_groups
    train_normal = normal_pool[normal_pool["m11_group_key"].isin(train_groups)].reset_index(
        drop=True
    )
    val_normal = normal_pool[normal_pool["m11_group_key"].isin(val_groups)].reset_index(drop=True)
    eval_normal = normal_pool[normal_pool["m11_group_key"].isin(eval_groups)].reset_index(drop=True)

    val_anomalous_masks = pd.Series(False, index=anomalous_pool.index)
    for method in sorted(anomalous_pool["method"].astype(str).unique()):
        method_mask = anomalous_pool["method"].astype(str) == method
        method_groups = (
            anomalous_pool.loc[method_mask, "m11_group_key"].astype(str).unique().tolist()
        )
        val_method_groups = {
            group
            for group in method_groups
            if _stable_uniform(f"m11-anomaly:{method}:{group}", seed) < anomaly_val_fraction
        }
        val_anomalous_masks |= method_mask & anomalous_pool["m11_group_key"].isin(val_method_groups)
    val_anomalous = anomalous_pool[val_anomalous_masks].reset_index(drop=True)
    eval_anomalous = anomalous_pool[~val_anomalous_masks].reset_index(drop=True)

    partitions = {
        "train_normal": train_normal,
        "val_normal": val_normal,
        "val_anomalous": val_anomalous,
        "eval_normal": eval_normal,
        "eval_anomalous": eval_anomalous,
    }
    for name, part in partitions.items():
        if part.empty:
            raise ValueError(f"M11 partition '{name}' is empty; check the input dataset.")
        if "normal" in name and not (part["label"] == 0).all():
            raise ValueError(f"M11 partition '{name}' must contain only normal records.")
        if "anomalous" in name and not (part["label"] == 1).all():
            raise ValueError(f"M11 partition '{name}' must contain only anomalous records.")

    overlap = split_overlap_audit(partitions)
    if not overlap["leakage_free_by_canonical_group"]:
        raise RuntimeError("M11 grouped split leakage detected across canonical request groups.")

    m10_validation_anomalous_ids = set(
        m10_splits.validation_anomalous["record_id"].astype(str).tolist()
    )
    m10_test_ids = (
        set(
            frame.loc[frame["partition"].isin(["normal_test", "anomalous_test"]), "record_id"]
            .astype(str)
            .tolist()
        )
        - m10_validation_anomalous_ids
    )
    used_ids = set().union(*(set(part["record_id"].astype(str)) for part in partitions.values()))
    official_test_overlap = int(len(used_ids & m10_test_ids))

    audit: dict[str, Any] = {
        "protocol_version": M11_PROTOCOL_VERSION,
        "seed": int(seed),
        "data_sources": {
            "normal_pool": "normalTrafficTraining.txt (official training partition)",
            "anomalous_pool": (
                "M10 validation_anomalous share (40% deterministic development share of "
                "anomalousTrafficTest.txt); observed M10 test anomalies are excluded"
            ),
            "anomalous_pool_records": int(len(anomalous_pool)),
            "anomalous_pool_unique_canonical_groups": int(
                anomalous_pool["m11_group_key"].nunique()
            ),
            "official_test_used_in_m11_splits": False,
            "official_test_record_id_overlap": official_test_overlap,
        },
        "strategy": {
            "group_key": (
                "sha256(method + '\\n' + canonical_origin_form_url + '\\n' + body); "
                "query parameters sorted, percent-encoding hex uppercase"
            ),
            "normal_split": (
                "Grouped hash bucket by canonical fingerprint into train/val/eval normal "
                f"({train_group_fraction:.2f}/{val_normal_group_fraction:.2f}/"
                f"{1.0 - train_group_fraction - val_normal_group_fraction:.2f})"
            ),
            "anomalous_split": (
                "Within each HTTP method, grouped hash bucket by canonical fingerprint into "
                f"validation/evaluation anomalous ({anomaly_val_fraction:.2f}/"
                f"{1.0 - anomaly_val_fraction:.2f})"
            ),
            "preprocessing_fit_on": "train_normal only",
            "feature_and_hyperparameter_selection": "train_normal fit; val_normal + val_anomalous",
            "threshold_calibration": "val_normal + val_anomalous only",
            "evaluation": (
                "eval_normal + eval_anomalous (internal independent evaluation); official test "
                "partitions are frozen and used only as a descriptive post-freeze benchmark"
            ),
        },
        "counts": {name: int(len(part)) for name, part in partitions.items()},
        "splits": {name: _split_summary(part) for name, part in partitions.items()},
        "overlap_audit": overlap,
        "inference_notes": [
            "M10 artifacts and official test metrics are left untouched.",
            "Real CSIC 2010 optimization experiments are kept separate from synthetic behavioral-v1.",
            "M11 thresholds are selected on validation data only and frozen before internal evaluation.",
        ],
    }
    return {**partitions, "audit": audit}


def write_m11_split_report(audit: Mapping[str, Any], path: str | Path) -> Path:
    """Persist the protocol audit as deterministic JSON."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output
