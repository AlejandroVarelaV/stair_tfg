"""Second-pass rendering: loads each page in a real browser so its hydrated
HTML can be extracted with the exact same parser as the raw fetch (parse.py).
This module only drives the browser and hands back HTML — it does not do any
text extraction of its own beyond the word_count check needed to decide when
the render has settled, so the two passes stay comparable."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from .parse import parse_page

_STABILITY_WAIT_MS = 1500
_MAX_STABILITY_ATTEMPTS = 3


@dataclass
class RenderResult:
    html: str
    render_stable: bool
    render_attempts: int


class Renderer:
    def __init__(self, user_agent: str, timeout_seconds: float, delay_seconds: float = 0.0):
        self.delay_seconds = delay_seconds
        self._timeout_ms = timeout_seconds * 1000
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch()
        self._context = self._browser.new_context(user_agent=user_agent)

    def close(self) -> None:
        self._context.close()
        self._browser.close()
        self._playwright.stop()

    def __enter__(self) -> "Renderer":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def render_html(self, url: str) -> RenderResult | None:
        page = self._context.new_page()
        try:
            page.goto(url, timeout=self._timeout_ms, wait_until="networkidle")
            html = page.content()
            word_count = parse_page(html, url).word_count

            stable = False
            attempts = 0
            for attempts in range(1, _MAX_STABILITY_ATTEMPTS + 1):
                page.wait_for_timeout(_STABILITY_WAIT_MS)
                next_html = page.content()
                next_word_count = parse_page(next_html, url).word_count
                if next_word_count == word_count:
                    stable = True
                    html = next_html
                    break
                html, word_count = next_html, next_word_count

            return RenderResult(html=html, render_stable=stable, render_attempts=attempts)
        except PlaywrightError:
            return None
        finally:
            page.close()
            if self.delay_seconds:
                time.sleep(self.delay_seconds)
