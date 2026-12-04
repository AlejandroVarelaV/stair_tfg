"""Extracts on-page SEO/content signals from fetched HTML."""
from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.parse import urlparse

from bs4 import BeautifulSoup


@dataclass
class PageContent:
    title: str | None
    meta_description: str | None
    canonical: str | None
    og_title: str | None
    og_image: str | None
    h1: list[str]
    h2: list[str]
    word_count: int
    img_count: int
    img_missing_alt: int
    svg_count: int
    svg_decorative: int
    svg_missing_label: int
    controls_total: int
    controls_missing_name: int
    json_ld_types: list[str]
    internal_links: int
    external_links: int
    text_extract: str


def parse_page(html: str, page_url: str) -> PageContent:
    soup = BeautifulSoup(html, "lxml")

    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else None

    meta_description = _meta_content(soup, "description")
    canonical = _link_href(soup, "canonical")
    og_title = _meta_property(soup, "og:title")
    og_image = _meta_property(soup, "og:image")

    h1 = [el.get_text(strip=True) for el in soup.find_all("h1")]
    h2 = [el.get_text(strip=True) for el in soup.find_all("h2")]

    images = soup.find_all("img")
    img_count = len(images)
    img_missing_alt = sum(1 for img in images if img.get("alt") is None)

    svg_count, svg_decorative, svg_missing_label = _svg_stats(soup)
    controls_total, controls_missing_name = _control_stats(soup)

    json_ld_types = _json_ld_types(soup)
    internal_links, external_links = _count_links(soup, page_url)
    word_count, text_extract = _visible_text(soup)

    return PageContent(
        title=title,
        meta_description=meta_description,
        canonical=canonical,
        og_title=og_title,
        og_image=og_image,
        h1=h1,
        h2=h2,
        word_count=word_count,
        img_count=img_count,
        img_missing_alt=img_missing_alt,
        svg_count=svg_count,
        svg_decorative=svg_decorative,
        svg_missing_label=svg_missing_label,
        controls_total=controls_total,
        controls_missing_name=controls_missing_name,
        json_ld_types=json_ld_types,
        internal_links=internal_links,
        external_links=external_links,
        text_extract=text_extract,
    )


def extract_lang(html: str) -> str | None:
    """Reads the lang attribute off <html>, for any fetched body (page or route)."""
    if not html:
        return None
    soup = BeautifulSoup(html, "lxml")
    html_tag = soup.find("html")
    return html_tag.get("lang") if html_tag else None


def _meta_content(soup: BeautifulSoup, name: str) -> str | None:
    tag = soup.find("meta", attrs={"name": name})
    content = tag.get("content") if tag else None
    return content.strip() if content else None


def _meta_property(soup: BeautifulSoup, prop: str) -> str | None:
    tag = soup.find("meta", attrs={"property": prop})
    content = tag.get("content") if tag else None
    return content.strip() if content else None


def _link_href(soup: BeautifulSoup, rel: str) -> str | None:
    tag = soup.find("link", attrs={"rel": rel})
    return tag.get("href") if tag else None


def _json_ld_types(soup: BeautifulSoup) -> list[str]:
    types: list[str] = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            data = json.loads(script.string or "")
        except (ValueError, TypeError):
            continue
        for item in data if isinstance(data, list) else [data]:
            if not isinstance(item, dict) or "@type" not in item:
                continue
            item_type = item["@type"]
            if isinstance(item_type, list):
                types.extend(item_type)
            else:
                types.append(item_type)
    return types


def _svg_stats(soup: BeautifulSoup) -> tuple[int, int, int]:
    svgs = soup.find_all("svg")
    svg_count = len(svgs)
    svg_decorative = sum(1 for svg in svgs if _is_decorative(svg))
    svg_missing_label = sum(
        1 for svg in svgs if not _is_decorative(svg) and not _has_accessible_name(svg)
    )
    return svg_count, svg_decorative, svg_missing_label


def _is_decorative(svg) -> bool:
    return (svg.get("aria-hidden") or "").strip().lower() == "true"


def _has_accessible_name(svg) -> bool:
    if (svg.get("aria-label") or "").strip():
        return True
    if (svg.get("aria-labelledby") or "").strip():
        return True
    title = svg.find("title", recursive=False)
    return bool(title and title.get_text(strip=True))


def _control_stats(soup: BeautifulSoup) -> tuple[int, int]:
    interactive = soup.find_all(["button", "a"])
    interactive += [el for el in soup.find_all(attrs={"role": "button"}) if el not in interactive]
    fields = soup.find_all(["input", "select", "textarea"])

    missing = sum(1 for el in interactive if not _interactive_has_name(el))
    missing += sum(1 for el in fields if not _form_field_has_name(soup, el))

    return len(interactive) + len(fields), missing


def _interactive_has_name(el) -> bool:
    if el.get_text(strip=True):
        return True
    if (el.get("aria-label") or "").strip():
        return True
    if (el.get("aria-labelledby") or "").strip():
        return True
    return bool((el.get("title") or "").strip())


def _form_field_has_name(soup: BeautifulSoup, el) -> bool:
    # Placeholder is intentionally excluded — it disappears once the field has a
    # value, so it's not a valid accessible name.
    if (el.get("aria-label") or "").strip():
        return True
    if (el.get("aria-labelledby") or "").strip():
        return True
    field_id = el.get("id")
    if field_id and soup.find("label", attrs={"for": field_id}) is not None:
        return True
    return False


def _count_links(soup: BeautifulSoup, page_url: str) -> tuple[int, int]:
    domain = urlparse(page_url).netloc
    internal = 0
    external = 0
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith("#") or href.startswith("mailto:") or href.startswith("tel:"):
            continue
        parsed = urlparse(href)
        if not parsed.netloc or parsed.netloc == domain:
            internal += 1
        else:
            external += 1
    return internal, external


def _visible_text(soup: BeautifulSoup) -> tuple[int, str]:
    main = soup.find("main") or soup.find("body")
    if main is None:
        return 0, ""
    for tag in main.find_all(["script", "style", "noscript"]):
        tag.decompose()
    text = main.get_text(separator=" ", strip=True)
    word_count = len(text.split())
    return word_count, text[:1500]
