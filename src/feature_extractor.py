"""Shared HTTP feature extraction for training and inference.

The module implements the profiles from ``docs/INTEGRATION_CONTRACT.md`` and
the M11 optimization study:

``core-http-v1``
    Primary profile. Derives 14 numeric features from the HTTP ``method`` and
    normalized request target only. These two fields are available both in the
    CSIC 2010 files and in standard Apache/Nginx access logs. Body, headers,
    status codes, timestamps, IP addresses and rates are never used.

``behavioral-v1``
    Supplementary profile. Adds ``status_code``, ``request_rate`` and
    ``failed_request_ratio`` to the core URL features. It is trained only on
    synthetic local simulation data (``src.behavioral_data``); its metrics are
    never mixed with real CSIC 2010 results.

``core-http-v2``
    M11 access-log-compatible profile. Extends ``core-http-v1`` with three
    structural URL features selected on validation data: query encoding ratio,
    query special-character ratio and URL letter ratio. Still derived from
    ``method`` and normalized ``url`` only; no body or non-access-log fields.

``extended-http-v1``
    M11 body-aware profile. Adds five structural URL features (query encoding
    ratio, query special-character ratio, query entropy, mean decoded query
    parameter value length, URL letter ratio) and four structural request-body
    features (body length, encoded-byte ratio, special-character ratio,
    non-alphanumeric non-whitespace ratio) to the ``core-http-v1`` base. An
    explicitly supplied ``body`` string is mandatory; a missing or null body is
    rejected instead of being silently imputed.

The same :func:`extract_feature_frame` path is used by the M10 trainers,
M11 experiment scripts and predictors to guarantee training-serving parity.
Absolute URLs from CSIC (``http://localhost:8080/tienda1/...``) are normalized
to origin-form (``/tienda1/...``) so they produce identical features to
access-log request targets.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any
from urllib.parse import unquote, unquote_plus

import pandas as pd

from src.url_normalization import normalize_request_target

__all__ = [
    "BEHAVIORAL_EXTRA_FEATURES",
    "BEHAVIORAL_FEATURE_COLUMNS",
    "BEHAVIORAL_PROFILE",
    "CORE_FEATURE_COLUMNS",
    "CORE_NUMERIC_FEATURES",
    "CORE_PROFILE",
    "CORE_V2_EXTRA_FEATURES",
    "CORE_V2_FEATURE_COLUMNS",
    "CORE_V2_NUMERIC_FEATURES",
    "CORE_V2_PROFILE",
    "EXTENDED_BODY_FEATURES",
    "EXTENDED_FEATURE_COLUMNS",
    "EXTENDED_NUMERIC_FEATURES",
    "EXTENDED_PROFILE",
    "EXTENDED_URL_FEATURES",
    "FEATURE_SCHEMAS",
    "FEATURE_SCHEMA_VERSION",
    "FEATURE_SCHEMA_VERSIONS",
    "METHOD_TOKEN_RE",
    "M11_FEATURE_SCHEMA_VERSION",
    "SPECIAL_CHARACTERS",
    "SUPPORTED_PROFILES",
    "URL_EXTRA_FEATURES",
    "InvalidRequestError",
    "extract_feature_frame",
    "feature_columns_for_profile",
    "feature_schema_version_for_profile",
    "numeric_features_for_profile",
    "validate_profile",
    "validate_request_record",
]

FEATURE_SCHEMA_VERSION = "1.0"
M11_FEATURE_SCHEMA_VERSION = "1.1"
CORE_PROFILE = "core-http-v1"
CORE_V2_PROFILE = "core-http-v2"
EXTENDED_PROFILE = "extended-http-v1"
BEHAVIORAL_PROFILE = "behavioral-v1"
SUPPORTED_PROFILES: tuple[str, ...] = (
    CORE_PROFILE,
    BEHAVIORAL_PROFILE,
    CORE_V2_PROFILE,
    EXTENDED_PROFILE,
)

CORE_NUMERIC_FEATURES: tuple[str, ...] = (
    "url_length",
    "path_length",
    "query_length",
    "path_segment_count",
    "max_path_segment_length",
    "query_param_count",
    "max_param_value_length",
    "encoded_char_count",
    "encoded_char_ratio",
    "special_char_count",
    "special_char_ratio",
    "digit_count",
    "digit_ratio",
    "unique_char_count",
)
BEHAVIORAL_EXTRA_FEATURES: tuple[str, ...] = (
    "status_code",
    "request_rate",
    "failed_request_ratio",
)
URL_EXTRA_FEATURES: tuple[str, ...] = (
    "query_encoded_ratio",
    "query_special_char_ratio",
    "query_entropy",
    "query_param_value_length_mean",
    "url_letter_ratio",
)
# Selected on validation data (M11 feature ablation): 3 of the 5 URL extras.
CORE_V2_EXTRA_FEATURES: tuple[str, ...] = (
    "query_encoded_ratio",
    "query_special_char_ratio",
    "url_letter_ratio",
)
EXTENDED_URL_FEATURES: tuple[str, ...] = URL_EXTRA_FEATURES
EXTENDED_BODY_FEATURES: tuple[str, ...] = (
    "body_encoded_ratio",
    "body_special_char_ratio",
    "body_non_alnum_ratio_ns",
    "body_length",
)
CORE_FEATURE_COLUMNS: tuple[str, ...] = ("method", *CORE_NUMERIC_FEATURES)
CORE_V2_NUMERIC_FEATURES: tuple[str, ...] = (
    *CORE_NUMERIC_FEATURES,
    *CORE_V2_EXTRA_FEATURES,
)
CORE_V2_FEATURE_COLUMNS: tuple[str, ...] = ("method", *CORE_V2_NUMERIC_FEATURES)
EXTENDED_NUMERIC_FEATURES: tuple[str, ...] = (
    *CORE_NUMERIC_FEATURES,
    *EXTENDED_URL_FEATURES,
    *EXTENDED_BODY_FEATURES,
)
EXTENDED_FEATURE_COLUMNS: tuple[str, ...] = ("method", *EXTENDED_NUMERIC_FEATURES)
BEHAVIORAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "method",
    *CORE_NUMERIC_FEATURES,
    *BEHAVIORAL_EXTRA_FEATURES,
)
FEATURE_SCHEMAS: dict[str, tuple[str, ...]] = {
    CORE_PROFILE: CORE_FEATURE_COLUMNS,
    BEHAVIORAL_PROFILE: BEHAVIORAL_FEATURE_COLUMNS,
    CORE_V2_PROFILE: CORE_V2_FEATURE_COLUMNS,
    EXTENDED_PROFILE: EXTENDED_FEATURE_COLUMNS,
}
FEATURE_SCHEMA_VERSIONS: dict[str, str] = {
    CORE_PROFILE: FEATURE_SCHEMA_VERSION,
    BEHAVIORAL_PROFILE: FEATURE_SCHEMA_VERSION,
    CORE_V2_PROFILE: M11_FEATURE_SCHEMA_VERSION,
    EXTENDED_PROFILE: M11_FEATURE_SCHEMA_VERSION,
}

# RFC 7230 token characters for HTTP method names.
METHOD_TOKEN_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
# Control characters are never valid inside an HTTP request target.
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
# A percent-encoded byte: '%' followed by two hexadecimal digits.
_ENCODED_BYTE_RE = re.compile(r"%[0-9A-Fa-f]{2}")

# General punctuation composition (not attack signatures or SQL/XSS keywords).
SPECIAL_CHARACTERS: frozenset[str] = frozenset("'\"<>();{}[]|\\^$`")
ASCII_DIGITS: frozenset[str] = frozenset("0123456789")


class InvalidRequestError(ValueError):
    """Raised when a request record violates ``request-schema-v1``."""


def validate_profile(profile: str) -> str:
    """Validate and return a supported feature profile name."""
    if profile not in FEATURE_SCHEMAS:
        supported = ", ".join(SUPPORTED_PROFILES)
        raise ValueError(f"Desteklenmeyen özellik profili: {profile!r}. Desteklenen: {supported}.")
    return profile


def feature_columns_for_profile(profile: str) -> tuple[str, ...]:
    """Return the ordered feature schema of ``profile``."""
    return FEATURE_SCHEMAS[validate_profile(profile)]


def numeric_features_for_profile(profile: str) -> tuple[str, ...]:
    """Return the ordered numeric feature names of ``profile``."""
    columns = feature_columns_for_profile(profile)
    return tuple(column for column in columns if column != "method")


def feature_schema_version_for_profile(profile: str) -> str:
    """Return the feature schema version associated with ``profile``."""
    validate_profile(profile)
    return FEATURE_SCHEMA_VERSIONS[profile]


def _fail(message: str, record_index: int | None) -> InvalidRequestError:
    prefix = f"Kayıt #{record_index}: " if record_index is not None else ""
    return InvalidRequestError(f"{prefix}{message}")


def _validate_method(value: Any, record_index: int | None) -> str:
    if not isinstance(value, str):
        raise _fail("'method' alanı zorunludur ve metin olmalıdır.", record_index)
    method = value.strip().upper()
    if not method:
        raise _fail("'method' alanı boş olamaz.", record_index)
    if METHOD_TOKEN_RE.fullmatch(method) is None:
        raise _fail("'method' alanı geçerli bir HTTP metot belirteci değildir.", record_index)
    return method


def _validate_url(value: Any, record_index: int | None) -> str:
    if not isinstance(value, str):
        raise _fail("'url' alanı zorunludur ve metin olmalıdır.", record_index)
    url = value.strip()
    if not url:
        raise _fail("'url' alanı boş olamaz.", record_index)
    if _CONTROL_CHAR_RE.search(url) is not None:
        raise _fail("'url' alanı kontrol karakteri içeremez.", record_index)
    return url


def _validate_optional_timestamp(value: Any, record_index: int | None) -> str | float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise _fail("'timestamp' alanı ISO-8601 metni veya Unix saniye olmalıdır.", record_index)
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise _fail("'timestamp' alanı sonlu bir sayı olmalıdır.", record_index)
        return float(value)
    if not isinstance(value, str):
        raise _fail("'timestamp' alanı ISO-8601 metni veya Unix saniye olmalıdır.", record_index)
    raw = value.strip()
    if not raw:
        raise _fail("'timestamp' alanı boş olamaz.", record_index)
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise _fail(
            "'timestamp' alanı geçerli bir ISO-8601 zaman damgası değildir.", record_index
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise _fail(
            "'timestamp' alanı saat dilimi bilgisi içermelidir (örn. +03:00 veya Z).",
            record_index,
        )
    return raw


def _validate_optional_client_ip(value: Any, record_index: int | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _fail("'client_ip' alanı geçerli bir IPv4/IPv6 adresi metni olmalıdır.", record_index)
    raw = value.strip()
    try:
        ipaddress.ip_address(raw)
    except ValueError as exc:
        raise _fail(
            "'client_ip' alanı geçerli bir IPv4/IPv6 adresi değildir.", record_index
        ) from exc
    return raw


def _validate_optional_status_code(value: Any, record_index: int | None) -> int | None:
    if value is None:
        return None
    parsed: int
    if isinstance(value, bool):
        raise _fail("'status_code' alanı 100-599 arasında bir tam sayı olmalıdır.", record_index)
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
    else:
        raise _fail("'status_code' alanı 100-599 arasında bir tam sayı olmalıdır.", record_index)
    if not 100 <= parsed <= 599:
        raise _fail("'status_code' alanı 100-599 aralığında olmalıdır.", record_index)
    return parsed


def _validate_optional_request_length(value: Any, record_index: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise _fail("'request_length' alanı negatif olmayan bir tam sayı olmalıdır.", record_index)
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
    else:
        raise _fail("'request_length' alanı negatif olmayan bir tam sayı olmalıdır.", record_index)
    if parsed < 0:
        raise _fail("'request_length' alanı negatif olamaz.", record_index)
    return parsed


def _validate_optional_non_negative_float(
    value: Any, field: str, record_index: int | None
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(f"'{field}' alanı negatif olmayan sonlu bir sayı olmalıdır.", record_index)
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise _fail(f"'{field}' alanı negatif olmayan sonlu bir sayı olmalıdır.", record_index)
    return parsed


def _validate_optional_ratio(value: Any, record_index: int | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(
            "'failed_request_ratio' alanı 0 ile 1 arasında sonlu bir sayı olmalıdır.", record_index
        )
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise _fail("'failed_request_ratio' alanı 0 ile 1 arasında olmalıdır.", record_index)
    return parsed


def _validate_optional_string(value: Any, field: str, record_index: int | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _fail(f"'{field}' alanı metin veya null olmalıdır.", record_index)
    return value


def validate_request_record(
    request: Mapping[str, Any],
    *,
    profile: str = CORE_PROFILE,
    record_index: int | None = None,
) -> dict[str, Any]:
    """Validate one ``request-schema-v1`` mapping and return canonical fields.

    Unknown extra keys (for example evaluation ``label`` or ``category`` fields)
    are ignored and never reach feature extraction. ``profile`` is validated for
    interface consistency even though optional fields are validated for both
    profiles. Raises :class:`InvalidRequestError` with a Turkish message (and
    the record index when supplied) on invalid input.
    """
    validate_profile(profile)
    if not isinstance(request, Mapping):
        raise _fail("İstek kaydı bir sözlük (mapping) olmalıdır.", record_index)

    method = _validate_method(request.get("method"), record_index)
    url = _validate_url(request.get("url"), record_index)
    body = _validate_optional_string(request.get("body"), "body", record_index)
    if profile == EXTENDED_PROFILE:
        if "body" not in request or body is None:
            raise _fail(
                "'body' alanı extended-http-v1 profili için açıkça sağlanmalıdır "
                "(boş dize olabilir; eksik veya null olamaz).",
                record_index,
            )
    user_agent = _validate_optional_string(request.get("user_agent"), "user_agent", record_index)

    return {
        "method": method,
        "url": url,
        "timestamp": _validate_optional_timestamp(request.get("timestamp"), record_index),
        "client_ip": _validate_optional_client_ip(request.get("client_ip"), record_index),
        "status_code": _validate_optional_status_code(request.get("status_code"), record_index),
        "request_length": _validate_optional_request_length(
            request.get("request_length"), record_index
        ),
        "body": body,
        "user_agent": user_agent,
        "request_rate": _validate_optional_non_negative_float(
            request.get("request_rate"), "request_rate", record_index
        ),
        "failed_request_ratio": _validate_optional_ratio(
            request.get("failed_request_ratio"), record_index
        ),
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return float(numerator) / float(denominator)


def _shannon_entropy(text: str) -> float:
    """Return Shannon entropy (bits/char) of ``text``; 0.0 for empty text."""
    length = len(text)
    if length == 0:
        return 0.0
    counts: dict[str, int] = {}
    for char in text:
        counts[char] = counts.get(char, 0) + 1
    return float(-sum((count / length) * math.log2(count / length) for count in counts.values()))


def _to_optional_float(value: Any) -> float:
    """Convert a behavioral extra value to float, NaN when missing/unusable."""
    if value is None:
        return math.nan
    try:
        if pd.isna(value):
            return math.nan
    except (TypeError, ValueError):
        pass
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return math.nan
    if not math.isfinite(parsed):
        return math.nan
    return parsed


def _compute_feature_values(
    method: Any,
    url: Any,
    *,
    body: Any = None,
    status_code: Any = None,
    request_rate: Any = None,
    failed_request_ratio: Any = None,
    profile: str = CORE_PROFILE,
) -> dict[str, Any]:
    """Compute one ordered feature mapping from raw request fields."""
    validate_profile(profile)
    method_text = str(method).strip().upper()
    url_text = "" if url is None else str(url).strip()
    normalized_url, path, query = normalize_request_target(url_text)

    url_length = len(normalized_url)
    path_length = len(path)
    query_length = len(query)

    path_segments = [segment for segment in path.split("/") if segment]
    path_segment_count = len(path_segments)
    max_path_segment_length = max((len(segment) for segment in path_segments), default=0)

    # Split raw query before decoding so that encoded '&' (%26) is not treated as a separator.
    raw_params = [part for part in query.split("&") if part] if query else []
    query_param_count = len(raw_params)
    max_param_value_length = 0
    query_value_length_total = 0
    for part in raw_params:
        value = part.split("=", 1)[1] if "=" in part else ""
        decoded_value = unquote(value, encoding="utf-8", errors="replace")
        decoded_length = len(decoded_value)
        query_value_length_total += decoded_length
        max_param_value_length = max(max_param_value_length, decoded_length)
    query_param_value_length_mean = (
        query_value_length_total / query_param_count if query_param_count else 0.0
    )

    encoded_char_count = len(_ENCODED_BYTE_RE.findall(normalized_url))
    decoded_url = unquote(normalized_url, encoding="utf-8", errors="replace")
    decoded_length = len(decoded_url)
    special_char_count = sum(1 for char in decoded_url if char in SPECIAL_CHARACTERS)
    digit_count = sum(1 for char in decoded_url if char in ASCII_DIGITS)
    unique_char_count = len(set(decoded_url))

    row: dict[str, Any] = {
        "method": method_text,
        "url_length": url_length,
        "path_length": path_length,
        "query_length": query_length,
        "path_segment_count": path_segment_count,
        "max_path_segment_length": max_path_segment_length,
        "query_param_count": query_param_count,
        "max_param_value_length": max_param_value_length,
        "encoded_char_count": encoded_char_count,
        "encoded_char_ratio": _safe_ratio(encoded_char_count, url_length),
        "special_char_count": special_char_count,
        "special_char_ratio": _safe_ratio(special_char_count, decoded_length),
        "digit_count": digit_count,
        "digit_ratio": _safe_ratio(digit_count, decoded_length),
        "unique_char_count": unique_char_count,
    }

    if profile in (CORE_V2_PROFILE, EXTENDED_PROFILE):
        decoded_query = unquote(query, encoding="utf-8", errors="replace")
        query_encoded_count = len(_ENCODED_BYTE_RE.findall(query))
        decoded_query_length = len(decoded_query)
        query_special_count = sum(1 for char in decoded_query if char in SPECIAL_CHARACTERS)
        row.update(
            {
                "query_encoded_ratio": _safe_ratio(query_encoded_count, query_length),
                "query_special_char_ratio": _safe_ratio(query_special_count, decoded_query_length),
                "query_entropy": _shannon_entropy(decoded_query),
                "query_param_value_length_mean": float(query_param_value_length_mean),
                "url_letter_ratio": _safe_ratio(
                    sum(1 for char in decoded_url if char.isalpha()), decoded_length
                ),
            }
        )

    if profile == EXTENDED_PROFILE:
        body_text = "" if body is None else str(body)
        decoded_body = unquote(body_text, encoding="utf-8", errors="replace")
        body_length = len(body_text)
        body_encoded_count = len(_ENCODED_BYTE_RE.findall(body_text))
        body_special_count = sum(1 for char in decoded_body if char in SPECIAL_CHARACTERS)
        form_decoded_body = unquote_plus(body_text, encoding="utf-8", errors="replace")
        non_alnum_non_ws_count = sum(
            1 for char in form_decoded_body if (not char.isalnum()) and (not char.isspace())
        )
        row.update(
            {
                "body_length": body_length,
                "body_encoded_ratio": _safe_ratio(body_encoded_count, body_length),
                "body_special_char_ratio": _safe_ratio(body_special_count, len(decoded_body)),
                "body_non_alnum_ratio_ns": _safe_ratio(
                    non_alnum_non_ws_count, len(form_decoded_body)
                ),
            }
        )

    if profile == BEHAVIORAL_PROFILE:
        row["status_code"] = _to_optional_float(status_code)
        row["request_rate"] = _to_optional_float(request_rate)
        row["failed_request_ratio"] = _to_optional_float(failed_request_ratio)
    return row


def _dataframe_optional_scalar(value: Any) -> Any:
    """Return None for pandas missing scalars, otherwise the scalar value."""
    if value is None:
        return None
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return value
    if isinstance(missing, bool) and missing:
        return None
    return value


def _column_values(frame: pd.DataFrame, column: str) -> list[Any]:
    if column not in frame.columns:
        return [None] * len(frame)
    return [_dataframe_optional_scalar(value) for value in frame[column].tolist()]


def extract_feature_frame(
    records: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    profile: str = CORE_PROFILE,
) -> pd.DataFrame:
    """Extract the ordered feature frame for ``profile`` via one shared path.

    Parameters
    ----------
    records:
        Either a :class:`pandas.DataFrame` (training/evaluation path; must
        contain ``method`` and ``url`` columns, optional behavioral columns are
        used when present) or an iterable of ``request-schema-v1`` mappings
        (inference path; every record is validated first).
    profile:
        Supported profile: ``core-http-v1``, ``behavioral-v1``,
        ``core-http-v2`` or ``extended-http-v1``.

    Returns
    -------
    pandas.DataFrame
        Columns in the exact order of :func:`feature_columns_for_profile`.
        DataFrame inputs preserve their index; mapping iterables get a
        RangeIndex. Records are never mutated.
    """
    validate_profile(profile)
    columns = list(feature_columns_for_profile(profile))

    if isinstance(records, pd.DataFrame):
        required_columns = ["method", "url"]
        if profile == EXTENDED_PROFILE:
            required_columns.append("body")
        missing = [column for column in required_columns if column not in records.columns]
        if missing:
            if profile == EXTENDED_PROFILE and missing == ["body"]:
                raise InvalidRequestError(
                    "extended-http-v1 profili için 'body' sütunu zorunludur; "
                    "gövdesi olmayan kayıtlar için bu profil kullanılamaz."
                )
            raise InvalidRequestError(
                f"Özellik çıkarımı için eksik sütunlar: {', '.join(missing)}."
            )
        methods = records["method"].tolist()
        urls = records["url"].tolist()
        if profile == EXTENDED_PROFILE:
            bodies = records["body"].tolist()
            for position, body_value in enumerate(bodies):
                if not isinstance(body_value, str):
                    raise InvalidRequestError(
                        "Kayıt #"
                        f"{records.index[position]}: extended-http-v1 profili için 'body' alanı "
                        "açıkça sağlanan bir metin olmalıdır (boş dize olabilir; eksik/null olamaz)."
                    )
        else:
            bodies = [None] * len(records)
        if profile == BEHAVIORAL_PROFILE:
            status_codes = _column_values(records, "status_code")
            request_rates = _column_values(records, "request_rate")
            failed_ratios = _column_values(records, "failed_request_ratio")
        else:
            status_codes = request_rates = failed_ratios = [None] * len(records)
        rows = [
            _compute_feature_values(
                method,
                url,
                body=body,
                status_code=status_code,
                request_rate=request_rate,
                failed_request_ratio=failed_ratio,
                profile=profile,
            )
            for method, url, body, status_code, request_rate, failed_ratio in zip(
                methods,
                urls,
                bodies,
                status_codes,
                request_rates,
                failed_ratios,
                strict=True,
            )
        ]
        return pd.DataFrame(rows, columns=columns, index=records.index)

    if isinstance(records, (str, bytes, bytearray, Mapping)) or not isinstance(records, Iterable):
        raise TypeError(
            "records bir pandas.DataFrame veya istek sözlüklerinden oluşan bir iterable olmalıdır."
        )

    rows = []
    for index, record in enumerate(records):
        validated = validate_request_record(record, profile=profile, record_index=index)
        rows.append(
            _compute_feature_values(
                validated["method"],
                validated["url"],
                body=validated["body"],
                status_code=validated["status_code"],
                request_rate=validated["request_rate"],
                failed_request_ratio=validated["failed_request_ratio"],
                profile=profile,
            )
        )
    return pd.DataFrame(rows, columns=columns)
