"""Assembles the audit evidence bundle from a live crawl of the site."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any
from urllib.parse import urljoin

from collect.discover import discover
from collect.fetch import FetchResult, Fetcher, HomeReference, detect_soft_404
from collect.parse import extract_lang, parse_page
from collect.render import Renderer

EXTRA_PROBED_ROUTES = ["/robots.txt", "/sitemap.xml"]


def build_bundle(config: dict[str, Any]) -> dict[str, Any]:
    base_url = config["base_url"].rstrip("/")
    user_agent = config["user_agent"]
    max_pages = config["max_pages"]
    delay_seconds = config["delay_seconds"]
    timeout_seconds = config["timeout_seconds"]
    routes_to_probe = list(config.get("routes_to_probe", [])) + EXTRA_PROBED_ROUTES

    with Fetcher(
        user_agent=user_agent,
        timeout_seconds=timeout_seconds,
        delay_seconds=delay_seconds,
    ) as fetcher:
        home_url = base_url + "/"
        home_result = fetcher.get(home_url)
        home_reference = HomeReference(
            url_final=home_result.url_final or home_url, html=home_result.html
        )
        fetched: dict[str, FetchResult] = {home_url: home_result}

        discovery = discover(base_url, fetcher, max_pages=max_pages, seed_fetched=fetched)
        fetched.update(discovery.fetched)

        pages = _build_pages(discovery.urls, fetcher, fetched, home_reference)

        routes = []
        for index, route in enumerate(routes_to_probe, start=1):
            url = urljoin(base_url + "/", route.lstrip("/"))
            result = fetcher.get(url)
            routes.append(_route_evidence(f"R{index:02d}", route, url, result, home_reference))

        home_headers = _security_headers("H1", home_result)

    with Renderer(
        user_agent=user_agent, timeout_seconds=timeout_seconds, delay_seconds=delay_seconds
    ) as renderer:
        _add_rendered_content(pages, renderer)

    return {
        "base_url": base_url,
        "sitemap_found": discovery.sitemap_found,
        "pages": pages,
        "routes_probed": routes,
        "home_headers": home_headers,
    }


def _build_pages(
    urls: list[str],
    fetcher: Fetcher,
    fetched: dict[str, FetchResult],
    home_reference: HomeReference,
) -> list[dict[str, Any]]:
    pages = []
    seen_final_urls: set[str] = set()
    page_index = 0
    for url in urls:
        result = fetched.get(url)
        if result is None:
            result = fetcher.get(url)
            fetched[url] = result

        final_url = result.url_final or url
        if final_url in seen_final_urls:
            continue
        seen_final_urls.add(final_url)

        page_index += 1
        pages.append(_page_evidence(f"P{page_index:02d}", url, result, home_reference))
    return pages


def _page_evidence(
    evidence_id: str, url: str, result: FetchResult, home_reference: HomeReference
) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "evidence_id": evidence_id,
        "url": url,
        "status": result.status,
        "status_chain": result.status_chain,
        "ttfb_ms": result.ttfb_ms,
        "url_final": result.url_final,
        "soft_404": detect_soft_404(url, result, home_reference),
        "lang": extract_lang(result.html),
        "error": result.error,
    }
    if result.status and result.html:
        content = parse_page(result.html, result.url_final or url)
        evidence["content"] = asdict(content)
    return evidence


def _route_evidence(
    evidence_id: str,
    route: str,
    url: str,
    result: FetchResult,
    home_reference: HomeReference,
) -> dict[str, Any]:
    return {
        "evidence_id": evidence_id,
        "route": route,
        "url": url,
        "status": result.status,
        "status_chain": result.status_chain,
        "url_final": result.url_final,
        "soft_404": detect_soft_404(url, result, home_reference),
        "lang": extract_lang(result.html),
        "error": result.error,
    }


def _security_headers(evidence_id: str, result: FetchResult) -> dict[str, Any]:
    headers_lower = {key.lower(): value for key, value in result.headers.items()}
    return {
        "evidence_id": evidence_id,
        "status": result.status,
        "csp": headers_lower.get("content-security-policy"),
        "hsts": headers_lower.get("strict-transport-security"),
        "x_frame_options": headers_lower.get("x-frame-options"),
    }


def _add_rendered_content(pages: list[dict[str, Any]], renderer: Renderer) -> None:
    for page in pages:
        if page.get("content") is None:
            continue
        target_url = page.get("url_final") or page["url"]
        render_result = renderer.render_html(target_url)
        if render_result is None:
            continue
        content_rendered = parse_page(render_result.html, target_url)
        page["content_rendered"] = asdict(content_rendered)
        page["render_stable"] = render_result.render_stable
        page["render_attempts"] = render_result.render_attempts
