"""Discovers which pages to audit: sitemap.xml if present, else a BFS crawl."""
from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree

from bs4 import BeautifulSoup

from .fetch import FetchResult, Fetcher


@dataclass
class DiscoveryResult:
    urls: list[str]
    sitemap_found: bool
    fetched: dict[str, FetchResult] = field(default_factory=dict)


def discover(
    base_url: str,
    fetcher: Fetcher,
    max_pages: int,
    max_depth: int = 2,
    seed_fetched: dict[str, FetchResult] | None = None,
) -> DiscoveryResult:
    domain = urlparse(base_url).netloc
    sitemap_urls = _try_sitemap(base_url, fetcher, domain)
    if sitemap_urls is not None:
        return DiscoveryResult(
            urls=sitemap_urls[:max_pages], sitemap_found=True, fetched=dict(seed_fetched or {})
        )

    urls, fetched = _bfs_crawl(base_url, fetcher, max_pages, max_depth, domain, seed_fetched or {})
    return DiscoveryResult(urls=urls, sitemap_found=False, fetched=fetched)


def _try_sitemap(base_url: str, fetcher: Fetcher, domain: str) -> list[str] | None:
    sitemap_url = urljoin(base_url + "/", "sitemap.xml")
    result = fetcher.get(sitemap_url)
    if result.status != 200 or not result.html:
        return None
    try:
        root = ElementTree.fromstring(result.html.encode("utf-8"))
    except ElementTree.ParseError:
        return None
    # Some servers answer unknown paths with a 200 HTML fallback instead of a
    # real 404 (e.g. an SPA catch-all route). A genuine sitemap's root element
    # is <urlset> or <sitemapindex>, so reject anything else (like <html>).
    root_tag = root.tag.rsplit("}", 1)[-1]
    if root_tag not in {"urlset", "sitemapindex"}:
        return None
    namespace = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locs = [el.text.strip() for el in root.findall(".//sm:loc", namespace) if el.text]
    return [loc for loc in locs if urlparse(loc).netloc == domain]


def _bfs_crawl(
    base_url: str,
    fetcher: Fetcher,
    max_pages: int,
    max_depth: int,
    domain: str,
    seed_fetched: dict[str, FetchResult],
) -> tuple[list[str], dict[str, FetchResult]]:
    start = base_url.rstrip("/") + "/"
    visited: set[str] = set()
    queue: list[tuple[str, int]] = [(start, 0)]
    ordered: list[str] = []
    fetched: dict[str, FetchResult] = dict(seed_fetched)

    while queue and len(ordered) < max_pages:
        url, depth = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)

        result = fetched.get(url)
        if result is None:
            result = fetcher.get(url)
            fetched[url] = result
        if result.status is None or result.status >= 400:
            continue
        ordered.append(url)

        if depth >= max_depth:
            continue

        soup = BeautifulSoup(result.html, "lxml")
        for a in soup.find_all("a", href=True):
            link = urljoin(result.url_final or url, a["href"])
            link = link.split("#")[0]
            if urlparse(link).netloc != domain:
                continue
            if link not in visited:
                queue.append((link, depth + 1))

    return ordered[:max_pages], fetched
