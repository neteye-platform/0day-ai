"""Sandbox origin checks shared by the HTTP and browser tools."""

from urllib.parse import urlparse

_DEFAULT_PORTS = {"http": 80, "https": 443}


def _origin_tuple(url) -> tuple[str, str, int] | None:
    """Return ``(scheme, host, port)`` for an http(s) URL, or None when the URL
    is not a plain, unambiguous http(s) origin.

    User-info is rejected outright: ``http://127.0.0.1:8080@evil/`` shares a
    string prefix with the sandbox URL but connects to ``evil``. Backslashes
    and control characters are rejected too, since parsers disagree on them
    and a mismatch between this check and the one Requests/Firefox apply is
    exactly the bypass this guards against."""
    if not isinstance(url, str) or any(c == "\\" or ord(c) < 33 for c in url):
        return None
    try:
        parsed = urlparse(url)
        scheme = (parsed.scheme or "").lower()
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        return None
    if scheme not in _DEFAULT_PORTS or not host:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    return scheme, host, port or _DEFAULT_PORTS[scheme]


def is_sandbox_origin(url, sandbox_url) -> bool:
    """True only when ``url`` has the same scheme, host and port as the sandbox."""
    target = _origin_tuple(url)
    return target is not None and target == _origin_tuple(sandbox_url)
