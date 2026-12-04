"""HTTP client used by the collector to fetch pages, plus soft-404 detection."""
from __future__ import annotations

import difflib
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx


@dataclass
class FetchResult:
    url: str
    status: int | None
    status_chain: list[int]
    ttfb_ms: float | None
    url_final: str | None
    headers: dict[str, str]
    html: str
    error: str | None = None


@dataclass
class HomeReference:
    """The home page's fetch result, used as the baseline for soft-404 detection."""

    url_final: str
    html: str


class Fetcher:
    def __init__(self, user_agent: str, timeout_seconds: float, delay_seconds: float = 0.0):
        self.delay_seconds = delay_seconds
        self._client = httpx.Client(
            headers={"User-Agent": user_agent},
            timeout=timeout_seconds,
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "Fetcher":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def get(self, url: str) -> FetchResult:
        result = self._get_with_retry(url)
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        return result

    def _get_with_retry(self, url: str, retries: int = 1) -> FetchResult:
        last_error: str | None = None
        for attempt in range(retries + 1):
            start = time.monotonic()
            try:
                response = self._client.get(url)
            except httpx.RequestError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            ttfb_ms = (time.monotonic() - start) * 1000
            status_chain = [r.status_code for r in response.history] + [response.status_code]
            return FetchResult(
                url=url,
                status=response.status_code,
                status_chain=status_chain,
                ttfb_ms=round(ttfb_ms, 1),
                url_final=str(response.url),
                headers=dict(response.headers),
                html=response.text,
            )
        return FetchResult(
            url=url,
            status=None,
            status_chain=[],
            ttfb_ms=None,
            url_final=None,
            headers={},
            html="",
            error=last_error,
        )


_EXTENSION_CONTENT_HINTS: dict[str, tuple[str, ...]] = {
    ".xml": ("xml",),
    ".txt": ("text/plain",),
    ".json": ("json",),
    ".css": ("text/css",),
    ".js": ("javascript", "ecmascript"),
    ".pdf": ("pdf",),
    ".png": ("image/png",),
    ".jpg": ("image/jpeg",),
    ".jpeg": ("image/jpeg",),
    ".svg": ("svg",),
    ".ico": ("image",),
}


def detect_soft_404(requested_url: str, result: FetchResult, home: HomeReference | None) -> bool:
    """A 200 response is a soft-404 when either:
    (a) its content-type doesn't match what the URL's extension implies, or
    (b) its body is near-identical to the home page's (an SPA catch-all serving
        the app shell instead of a real 404).
    """
    if result.status != 200 or not result.html:
        return False

    content_type = (_header(result.headers, "content-type") or "").lower()
    expected_hints = _expected_content_type_hints(requested_url)
    if expected_hints and not any(hint in content_type for hint in expected_hints):
        return True

    if home is not None:
        final_url = result.url_final or requested_url
        if final_url != home.url_final and _bodies_nearly_identical(result.html, home.html):
            return True

    return False


def _expected_content_type_hints(url: str) -> tuple[str, ...] | None:
    path = urlparse(url).path.lower()
    for ext, hints in _EXTENSION_CONTENT_HINTS.items():
        if path.endswith(ext):
            return hints
    return None


def _bodies_nearly_identical(a: str, b: str, threshold: float = 0.95) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    shorter_len, longer_len = sorted((len(a), len(b)))
    if longer_len == 0 or shorter_len / longer_len < threshold:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= threshold


def _header(headers: dict[str, str], name: str) -> str | None:
    name_lower = name.lower()
    for key, value in headers.items():
        if key.lower() == name_lower:
            return value
    return None
