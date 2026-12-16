"""URL normalization shared by the dataset loader and the feature extractor.

CSIC 2010 request lines use the absolute-form request target
(``GET http://localhost:8080/tienda1/index.jsp?x=1 HTTP/1.1``) whereas standard
access logs use the origin-form (``GET /tienda1/index.jsp?x=1 HTTP/1.1``).
Both must produce identical features, so every component funnels request
targets through :func:`normalize_request_target`.
"""

from __future__ import annotations

from urllib.parse import urlsplit

__all__ = ["normalize_request_target"]


def normalize_request_target(target: str) -> tuple[str, str, str]:
    """Normalize an HTTP request target to origin-form ``path[?query]``.

    Parameters
    ----------
    target:
        Raw request target taken from the request line (or the ``url`` field of
        the integration contract). Both origin-form (``/path?query``) and
        absolute-form (``http://host:port/path?query``) are accepted.

    Returns
    -------
    tuple[str, str, str]
        ``(normalized_target, path, query)`` where ``normalized_target`` is
        ``path`` plus ``?query`` when a query string is present. Scheme, host
        and port are discarded. Fragments are not part of HTTP request targets
        and are dropped by :func:`urllib.parse.urlsplit`. An empty input yields
        ``("", "", "")``; an absolute URL without a path yields ``"/"``.
    """
    if not isinstance(target, str):
        raise TypeError("request target must be a string")
    stripped = target.strip()
    if not stripped:
        return "", "", ""

    if stripped.startswith("/"):
        parts = urlsplit(stripped)
        path = parts.path or "/"
        query = parts.query
    elif stripped.startswith("http://") or stripped.startswith("https://"):
        parts = urlsplit(stripped)
        path = parts.path or "/"
        query = parts.query
    else:
        # Asterisk-form (OPTIONS *) or an opaque/non-standard target: treat the
        # whole token as the path so that feature extraction stays total.
        return stripped, stripped, ""

    normalized = f"{path}?{query}" if query else path
    return normalized, path, query
