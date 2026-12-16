"""Tests for the shared core/behavioral feature extraction path."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.feature_extractor import (
    BEHAVIORAL_EXTRA_FEATURES,
    BEHAVIORAL_FEATURE_COLUMNS,
    BEHAVIORAL_PROFILE,
    CORE_FEATURE_COLUMNS,
    CORE_NUMERIC_FEATURES,
    CORE_PROFILE,
    FEATURE_SCHEMA_VERSION,
    SPECIAL_CHARACTERS,
    InvalidRequestError,
    extract_feature_frame,
    feature_columns_for_profile,
    numeric_features_for_profile,
    validate_request_record,
)

EXAMPLE_URL = "/tienda1/publico/anadir.jsp?id=3&nombre=Vino+Rioja&precio=100"


def test_schema_constants_are_ordered_and_match_contract() -> None:
    assert FEATURE_SCHEMA_VERSION == "1.0"
    assert CORE_FEATURE_COLUMNS == ("method", *CORE_NUMERIC_FEATURES)
    assert len(CORE_FEATURE_COLUMNS) == 15
    assert len(CORE_NUMERIC_FEATURES) == 14
    assert BEHAVIORAL_FEATURE_COLUMNS == (
        *CORE_FEATURE_COLUMNS,
        *BEHAVIORAL_EXTRA_FEATURES,
    )
    assert feature_columns_for_profile(CORE_PROFILE) == CORE_FEATURE_COLUMNS
    assert feature_columns_for_profile(BEHAVIORAL_PROFILE) == BEHAVIORAL_FEATURE_COLUMNS
    assert numeric_features_for_profile(BEHAVIORAL_PROFILE) == (
        *CORE_NUMERIC_FEATURES,
        *BEHAVIORAL_EXTRA_FEATURES,
    )
    with pytest.raises(ValueError, match="Desteklenmeyen"):
        feature_columns_for_profile("unknown-profile")


def test_core_feature_values_for_representative_url() -> None:
    frame = extract_feature_frame([{"method": "GET", "url": EXAMPLE_URL}])
    assert list(frame.columns) == list(CORE_FEATURE_COLUMNS)
    row = frame.iloc[0]
    assert row["method"] == "GET"
    assert row["url_length"] == 61
    assert row["path_length"] == 27
    assert row["query_length"] == 33
    assert row["path_segment_count"] == 3
    assert row["max_path_segment_length"] == 10
    assert row["query_param_count"] == 3
    assert row["max_param_value_length"] == 10
    assert row["encoded_char_count"] == 0
    assert row["encoded_char_ratio"] == 0.0
    assert row["special_char_count"] == 0
    assert row["special_char_ratio"] == 0.0
    assert row["digit_count"] == 5
    assert row["digit_ratio"] == pytest.approx(5 / 61)
    assert row["unique_char_count"] == len(set(EXAMPLE_URL))


def test_absolute_and_origin_url_forms_produce_identical_features() -> None:
    origin = {"method": "POST", "url": EXAMPLE_URL}
    absolute = {
        "method": "POST",
        "url": f"HTTP://localhost:8080{EXAMPLE_URL}",
    }
    origin_frame = extract_feature_frame([origin])
    absolute_frame = extract_feature_frame([absolute])
    pd.testing.assert_frame_equal(origin_frame, absolute_frame)


def test_decoded_and_encoded_character_features() -> None:
    url = "/buscar?q=%27%3B+DROP+TABLE+usuarios%3B--"
    frame = extract_feature_frame([{"method": "get", "url": url}])
    row = frame.iloc[0]
    assert row["method"] == "GET"
    assert row["encoded_char_count"] == 3
    assert row["encoded_char_ratio"] == pytest.approx(3 / len(url))
    # Decoded: /buscar?q=';+DROP+TABLE+usuarios;--  -> two ';' and one "'"
    assert row["special_char_count"] == 3
    decoded = "/buscar?q=';+DROP+TABLE+usuarios;--"
    assert row["special_char_ratio"] == pytest.approx(3 / len(decoded))
    assert row["digit_count"] == 0
    assert row["unique_char_count"] == len(set(decoded))
    assert row["max_param_value_length"] == len("';+DROP+TABLE+usuarios;--")
    assert "'" in SPECIAL_CHARACTERS and ";" in SPECIAL_CHARACTERS


def test_invalid_utf8_percent_escape_counts_as_single_replacement_char() -> None:
    frame = extract_feature_frame([{"method": "GET", "url": "/x?q=%F1"}])
    row = frame.iloc[0]
    decoded = "/x?q=\ufffd"
    assert row["encoded_char_count"] == 1
    assert row["unique_char_count"] == len(set(decoded))
    assert row["special_char_count"] == 0


def test_encoded_ampersand_does_not_split_query_parameters() -> None:
    frame = extract_feature_frame([{"method": "GET", "url": "/a?x=1%26y=2&z=3"}])
    row = frame.iloc[0]
    assert row["query_param_count"] == 2
    assert row["encoded_char_count"] == 1
    assert row["max_param_value_length"] == len("1&y=2")


def test_empty_query_and_root_path_features() -> None:
    frame = extract_feature_frame(
        [
            {"method": "GET", "url": "/"},
            {"method": "GET", "url": "http://localhost:8080"},
            {"method": "GET", "url": "/a/b/c?flag"},
        ]
    )
    root_origin = frame.iloc[0]
    root_absolute = frame.iloc[1]
    assert root_origin["path_length"] == 1
    assert root_origin["query_length"] == 0
    assert root_origin["path_segment_count"] == 0
    assert root_origin["max_path_segment_length"] == 0
    assert root_origin["query_param_count"] == 0
    assert root_origin["max_param_value_length"] == 0
    assert root_origin["url_length"] == 1
    pd.testing.assert_series_equal(root_origin, root_absolute, check_names=False)
    flag_row = frame.iloc[2]
    assert flag_row["path_segment_count"] == 3
    assert flag_row["query_param_count"] == 1
    assert flag_row["max_param_value_length"] == 0


def test_behavioral_profile_adds_optional_features_and_uses_nan_when_missing() -> None:
    requests = [
        {
            "method": "GET",
            "url": "/admin/login",
            "status_code": "404",
            "request_rate": 85.0,
            "failed_request_ratio": 0.94,
            "label": "anomaly",
            "category": "directory_scan",
            "scenario_id": "should-be-ignored",
        },
        {"method": "GET", "url": "/index.jsp"},
    ]
    frame = extract_feature_frame(requests, profile=BEHAVIORAL_PROFILE)
    assert list(frame.columns) == list(BEHAVIORAL_FEATURE_COLUMNS)
    first, second = frame.iloc[0], frame.iloc[1]
    assert first["status_code"] == 404.0
    assert first["request_rate"] == 85.0
    assert first["failed_request_ratio"] == 0.94
    assert math.isnan(second["status_code"])
    assert math.isnan(second["request_rate"])
    assert math.isnan(second["failed_request_ratio"])


def test_dataframe_training_path_matches_request_mapping_path() -> None:
    requests = [
        {"method": "GET", "url": "/tienda1/index.jsp"},
        {"method": "POST", "url": "/tienda1/login", "status_code": 200},
        {"method": "PUT", "url": "/tienda1/api/item?id=7", "request_rate": 12.0},
    ]
    core_frame = pd.DataFrame(requests)
    core_from_frame = extract_feature_frame(core_frame, profile=CORE_PROFILE)
    core_from_requests = extract_feature_frame(requests, profile=CORE_PROFILE)
    pd.testing.assert_frame_equal(core_from_frame, core_from_requests)

    behavioral_from_frame = extract_feature_frame(core_frame, profile=BEHAVIORAL_PROFILE)
    behavioral_from_requests = extract_feature_frame(requests, profile=BEHAVIORAL_PROFILE)
    pd.testing.assert_frame_equal(behavioral_from_frame, behavioral_from_requests)
    assert behavioral_from_frame.iloc[1]["status_code"] == 200.0
    assert behavioral_from_frame.iloc[2]["request_rate"] == 12.0
    assert math.isnan(behavioral_from_frame.iloc[0]["status_code"])


def test_dataframe_input_preserves_index_and_is_not_mutated() -> None:
    frame = pd.DataFrame(
        [
            {"method": "GET", "url": "/a"},
            {"method": "POST", "url": "/b?x=1"},
        ],
        index=[10, 20],
    )
    original = frame.copy(deep=True)
    features = extract_feature_frame(frame)
    assert list(features.index) == [10, 20]
    pd.testing.assert_frame_equal(frame, original)


def test_extract_feature_frame_rejects_bad_containers() -> None:
    with pytest.raises(InvalidRequestError, match="eksik sütunlar"):
        extract_feature_frame(pd.DataFrame([{"url": "/a"}]))
    with pytest.raises(TypeError):
        extract_feature_frame({"method": "GET", "url": "/a"})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        extract_feature_frame("/just/a/string")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("request_record", "message_part"),
    [
        ({"url": "/a"}, "method"),
        ({"method": "GET"}, "url"),
        ({"method": "", "url": "/a"}, "method"),
        ({"method": "G ET", "url": "/a"}, "HTTP metot"),
        ({"method": "GET", "url": "   "}, "url"),
        ({"method": "GET", "url": "/a\r\nInjected: 1"}, "kontrol karakteri"),
        ({"method": "GET", "url": "/a", "status_code": 99}, "status_code"),
        ({"method": "GET", "url": "/a", "status_code": True}, "status_code"),
        ({"method": "GET", "url": "/a", "client_ip": "999.1.1.1"}, "client_ip"),
        ({"method": "GET", "url": "/a", "timestamp": "2026-12-16T10:00:00"}, "saat dilimi"),
        ({"method": "GET", "url": "/a", "timestamp": "not-a-date"}, "ISO-8601"),
        ({"method": "GET", "url": "/a", "request_rate": -1.0}, "request_rate"),
        ({"method": "GET", "url": "/a", "failed_request_ratio": 1.2}, "failed_request_ratio"),
        ({"method": "GET", "url": "/a", "request_length": -5}, "request_length"),
        ({"method": "GET", "url": "/a", "body": 123}, "body"),
        ({"method": "GET", "url": "/a", "user_agent": ["x"]}, "user_agent"),
    ],
)
def test_validate_request_record_rejects_invalid_fields(
    request_record: dict[str, object], message_part: str
) -> None:
    with pytest.raises(InvalidRequestError, match=message_part):
        validate_request_record(request_record)


def test_validate_request_record_accepts_optional_fields() -> None:
    validated = validate_request_record(
        {
            "method": "post",
            "url": " /a ",
            "timestamp": "2026-12-16T10:15:30+03:00",
            "client_ip": "2001:db8::1",
            "status_code": "404",
            "request_length": "128",
            "body": "a=1",
            "user_agent": "test-agent",
            "request_rate": 3,
            "failed_request_ratio": 1,
            "unknown_field": object(),
        }
    )
    assert validated["method"] == "POST"
    assert validated["url"] == "/a"
    assert validated["status_code"] == 404
    assert validated["request_length"] == 128
    assert validated["request_rate"] == 3.0
    assert validated["failed_request_ratio"] == 1.0
    assert "unknown_field" not in validated

    epoch = validate_request_record(
        {"method": "GET", "url": "/a", "timestamp": 1799999999.5, "client_ip": "10.0.0.1"}
    )
    assert epoch["timestamp"] == 1799999999.5


def test_batch_validation_error_reports_record_index() -> None:
    batch = [
        {"method": "GET", "url": "/ok"},
        {"method": "GET", "url": "/ok2"},
        {"method": "GET", "url": ""},
    ]
    with pytest.raises(InvalidRequestError, match=r"Kayıt #2: 'url' alanı boş olamaz"):
        extract_feature_frame(batch)


def test_extract_feature_frame_handles_empty_request_iterable() -> None:
    frame = extract_feature_frame([])
    assert frame.empty
    assert list(frame.columns) == list(CORE_FEATURE_COLUMNS)
