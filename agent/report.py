"""Renders findings.json + bundle.json into a human-readable report.md."""
from __future__ import annotations

import json
import pathlib
from typing import Any


def _describe_page(page: dict[str, Any]) -> str:
    content = page.get("content") or {}
    rendered = page.get("content_rendered") or {}
    tags = []
    if page.get("soft_404"):
        tags.append("SOFT-404")
    if page.get("render_stable") is False:
        tags.append("RENDER-INESTABLE")
    tag_str = f" [{', '.join(tags)}]" if tags else ""

    header = (
        f"{page['evidence_id']} → {page['url']} devuelve {page['status']} "
        f"(status_chain={page['status_chain']}) lang='{page.get('lang')}'{tag_str}"
    )

    if not content:
        return f"{header} sin contenido (status/error)"

    h1_count = len(rendered.get("h1") or [])
    detail = (
        f"título='{content.get('title')}' render_stable={page.get('render_stable')} "
        f"h1={h1_count} canonical={rendered.get('canonical')} "
        f"og_title={rendered.get('og_title')} og_image={rendered.get('og_image')} "
        f"json_ld_types={rendered.get('json_ld_types')} "
        f"word_count={content.get('word_count')}/{rendered.get('word_count')} "
        f"svg={rendered.get('svg_count')}/{rendered.get('svg_decorative')}/{rendered.get('svg_missing_label')} "
        f"controls={rendered.get('controls_total')}/{rendered.get('controls_missing_name')}"
    )

    return f"{header} {detail}"


def _describe_route(route: dict[str, Any]) -> str:
    tag_str = " [SOFT-404]" if route.get("soft_404") else ""
    return (
        f"{route['evidence_id']} → {route['route']} devuelve {route['status']} "
        f"(status_chain={route['status_chain']}) lang='{route.get('lang')}' "
        f"url_final={route.get('url_final')}{tag_str}"
    )


def _describe_headers(home_headers: dict[str, Any]) -> str:
    return (
        f"{home_headers['evidence_id']} → cabeceras de portada: "
        f"csp={home_headers.get('csp')!r} hsts={home_headers.get('hsts')!r} "
        f"x_frame_options={home_headers.get('x_frame_options')!r}"
    )


def _build_evidence_map(bundle: dict[str, Any]) -> dict[str, str]:
    evidence: dict[str, str] = {}

    for page in bundle.get("pages", []):
        evidence[page["evidence_id"]] = _describe_page(page)

    for route in bundle.get("routes_probed", []):
        evidence[route["evidence_id"]] = _describe_route(route)

    home_headers = bundle.get("home_headers")
    if home_headers:
        evidence[home_headers["evidence_id"]] = _describe_headers(home_headers)

    return evidence


def _resolve_evidence(evidence_ids: list[str], evidence_map: dict[str, str]) -> list[str]:
    lines = []
    for evidence_id in evidence_ids:
        if evidence_id in evidence_map:
            lines.append(evidence_map[evidence_id])
        else:
            lines.append(f"⚠️ EVIDENCIA INEXISTENTE: {evidence_id}")
    return lines


def _render_finding(finding: dict[str, Any], evidence_map: dict[str, str]) -> str:
    lines = _resolve_evidence(finding.get("evidence_ids", []), evidence_map)
    evidence_md = "\n".join(f"- {line}" for line in lines)

    return (
        f"## {finding['id']} — {finding['titulo']}\n\n"
        f"**Categoría:** {finding['categoria']}  \n"
        f"**Score:** {finding['score']} "
        f"(impacto={finding['impacto']}, esfuerzo={finding['esfuerzo']}, confianza={finding['confianza']})\n\n"
        f"**Problema:** {finding['problema']}\n\n"
        f"**Evidencias:**\n{evidence_md}\n\n"
        f"**Tarea:** {finding['tarea']}\n\n"
        f"**Criterio de aceptación:** {finding['criterio_aceptacion']}\n"
    )


def generate_report(run_dir: pathlib.Path) -> pathlib.Path:
    findings_path = run_dir / "findings.json"
    bundle_path = run_dir / "bundle.json"

    backlog = json.loads(findings_path.read_text())
    bundle = json.loads(bundle_path.read_text())

    evidence_map = _build_evidence_map(bundle)
    hallazgos = sorted(backlog.get("hallazgos", []), key=lambda h: h.get("score", 0), reverse=True)

    parts = []
    if backlog.get("validacion_fallida"):
        parts.append("VALIDACION FALLIDA\n")
    parts.append("# Informe de auditoría\n")
    parts.append(f"{backlog.get('resumen', '')}\n")
    for finding in hallazgos:
        parts.append(_render_finding(finding, evidence_map))

    sin_evidencia = backlog.get("sin_evidencia", [])
    if sin_evidencia:
        parts.append("## Sospechas sin evidencia\n")
        for item in sin_evidencia:
            parts.append(f"- **{item['sospecha']}** — cómo verificarlo: {item['como_verificarlo']}\n")

    report_path = run_dir / "report.md"
    report_path.write_text("\n".join(parts))

    print(f"Informe escrito en {report_path}")
    return report_path
