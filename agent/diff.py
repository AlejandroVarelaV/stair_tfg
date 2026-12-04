"""Compara los findings.json de dos ejecuciones y calcula que hallazgos son
NUEVOS, RESUELTOS o PERSISTENTES.

El estado de un hallazgo es una comparacion entre ficheros, no un juicio del
modelo: por eso vive aqui y no en el prompt del auditor. REGRESION tambien se
calcula unicamente en este modulo, comparando contra el historial de diffs
anteriores (runs/*/diff.json), nunca dentro de audit.py.

Un run con validacion_fallida no es referencia para nada: su findings.json puede
estar truncado (audit.py descarta los hallazgos malformados) o tener contenido
rechazado. No se le genera diff, no se elige como run anterior y los recorridos
hacia atras lo atraviesan como si no existiera, hasta el ultimo run valido.
"""
from __future__ import annotations

import difflib
import json
import pathlib
import re
import unicodedata
from typing import Any

AGENT_DIR = pathlib.Path(__file__).parent
RUNS_DIR = AGENT_DIR / "runs"
TITLE_MATCH_THRESHOLD = 0.6


def _normalize_title(titulo: str) -> str:
    normalized = unicodedata.normalize("NFKD", titulo.lower())
    normalized = "".join(c for c in normalized if not unicodedata.combining(c))
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _title_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _normalize_title(a), _normalize_title(b)).ratio()


def _find_match(finding: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Casa un hallazgo con el mejor candidato: primero por (categoria, id) exactos,
    si no por similitud del titulo normalizado por encima de TITLE_MATCH_THRESHOLD."""
    for candidate in candidates:
        if candidate["categoria"] == finding["categoria"] and candidate["id"] == finding["id"]:
            return candidate

    best, best_score = None, 0.0
    for candidate in candidates:
        score = _title_similarity(finding["titulo"], candidate["titulo"])
        if score > best_score:
            best, best_score = candidate, score
    return best if best_score >= TITLE_MATCH_THRESHOLD else None


def is_valid_run(run_dir: pathlib.Path) -> bool:
    """True si findings.json existe, se puede leer y no lleva validacion_fallida."""
    try:
        data = json.loads((run_dir / "findings.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and not data.get("validacion_fallida") and "respuesta_cruda_en" not in data


def previous_valid_run(run_actual: pathlib.Path) -> pathlib.Path | None:
    """Run valido mas reciente anterior a run_actual (por nombre, que es un timestamp)."""
    earlier = _earlier_runs_with_findings(run_actual.name)
    return earlier[0] if earlier else None


def _load_findings(run_dir: pathlib.Path) -> list[dict[str, Any]]:
    findings_path = run_dir / "findings.json"
    return json.loads(findings_path.read_text()).get("hallazgos", [])


def _pair_findings(
    actual: list[dict[str, Any]], anterior: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Devuelve (nuevos, resueltos, pares_persistentes)."""
    remaining_anterior = list(anterior)
    nuevos = []
    pairs = []

    for finding in actual:
        match = _find_match(finding, remaining_anterior)
        if match is None:
            nuevos.append(finding)
        else:
            pairs.append((finding, match))
            remaining_anterior.remove(match)

    return nuevos, remaining_anterior, pairs


def _earlier_runs_with_findings(before_name: str) -> list[pathlib.Path]:
    if not RUNS_DIR.is_dir():
        return []
    dirs = [
        d
        for d in RUNS_DIR.iterdir()
        if d.is_dir() and d.name < before_name and is_valid_run(d)
    ]
    return sorted(dirs, key=lambda d: d.name, reverse=True)


def _count_consecutive_runs(finding_anterior: dict[str, Any], run_anterior_name: str) -> int:
    """Cuenta ejecuciones consecutivas (actual + anterior + las que hagan falta hacia atras)
    en las que el hallazgo sigue abierto, recorriendo runs/ validos hacia atras."""
    streak = 2  # abierto en la ejecucion actual y en la anterior
    current = finding_anterior
    for run_dir in _earlier_runs_with_findings(run_anterior_name):
        match = _find_match(current, _load_findings(run_dir))
        if match is None:
            break
        streak += 1
        current = match
    return streak


def _diff_is_trustworthy(run_dir: pathlib.Path) -> bool:
    """Un diff.json sólo cuenta si los dos runs que compara son validos. Hoy no se
    generan diffs con un extremo invalido, pero un historial anterior a esta regla
    podria tenerlos."""
    if not is_valid_run(run_dir):
        return False
    try:
        run_anterior = json.loads((run_dir / "diff.json").read_text()).get("run_anterior")
    except (OSError, ValueError, AttributeError):
        return False
    return isinstance(run_anterior, str) and is_valid_run(RUNS_DIR / run_anterior)


def _earlier_diffs(before_name: str) -> list[pathlib.Path]:
    if not RUNS_DIR.is_dir():
        return []
    dirs = [
        d
        for d in RUNS_DIR.iterdir()
        if d.is_dir() and d.name < before_name and (d / "diff.json").exists() and _diff_is_trustworthy(d)
    ]
    return sorted(dirs, key=lambda d: d.name)


def _historical_resolved_pool(before_name: str) -> list[dict[str, Any]]:
    """Ultimo estado conocido, por (categoria, id), de los hallazgos que en algun
    diff anterior figuraron como RESUELTOS y no han vuelto a abrirse desde entonces."""
    state: dict[tuple[str, str], dict[str, Any]] = {}
    for run_dir in _earlier_diffs(before_name):
        data = json.loads((run_dir / "diff.json").read_text())
        for finding in data.get("resueltos", []):
            state[(finding["categoria"], finding["id"])] = finding
        for finding in data.get("nuevos", []):
            state.pop((finding["categoria"], finding["id"]), None)
        for pair in data.get("persistentes", []):
            actual_finding = pair["actual"]
            state.pop((actual_finding["categoria"], actual_finding["id"]), None)
    return list(state.values())


def _detect_regressions(nuevos: list[dict[str, Any]], run_actual_name: str) -> set[str]:
    """IDs de NUEVOS que ya habian sido dados por RESUELTOS en una comparacion anterior."""
    pool = _historical_resolved_pool(run_actual_name)
    return {finding["id"] for finding in nuevos if _find_match(finding, pool) is not None}


def _resolve_run_dir(arg: str) -> pathlib.Path:
    path = pathlib.Path(arg)
    if path.is_dir():
        return path
    candidate = RUNS_DIR / arg
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"No se encontro el directorio de ejecucion: {arg}")


def build_diff(run_actual: pathlib.Path, run_anterior: pathlib.Path) -> dict[str, Any]:
    actual = _load_findings(run_actual)
    anterior = _load_findings(run_anterior)

    nuevos, resueltos, pairs = _pair_findings(actual, anterior)
    regresiones = _detect_regressions(nuevos, run_actual.name)

    persistentes = [
        {
            "actual": finding_actual,
            "anterior": finding_anterior,
            "ejecuciones_consecutivas": _count_consecutive_runs(finding_anterior, run_anterior.name),
        }
        for finding_actual, finding_anterior in pairs
    ]

    return {
        "run_actual": run_actual.name,
        "run_anterior": run_anterior.name,
        "nuevos": [{**finding, "regresion": finding["id"] in regresiones} for finding in nuevos],
        "resueltos": resueltos,
        "persistentes": persistentes,
    }


def _render_line(finding: dict[str, Any], suffix: str = "") -> str:
    return f"- **{finding['id']}** ({finding['categoria']}) — {finding['titulo']}{suffix}"


def render_markdown(diff: dict[str, Any]) -> str:
    lines = [f"# Diff de hallazgos: {diff['run_anterior']} -> {diff['run_actual']}\n"]

    lines.append(f"## Nuevos ({len(diff['nuevos'])})\n")
    if diff["nuevos"]:
        for finding in diff["nuevos"]:
            suffix = " ⚠️ REGRESIÓN (se habia dado por resuelto)" if finding.get("regresion") else ""
            lines.append(_render_line(finding, suffix))
    else:
        lines.append("Ninguno.")
    lines.append("")

    lines.append(f"## Resueltos ({len(diff['resueltos'])})\n")
    if diff["resueltos"]:
        for finding in diff["resueltos"]:
            lines.append(_render_line(finding))
    else:
        lines.append("Ninguno.")
    lines.append("")

    lines.append(f"## Persistentes ({len(diff['persistentes'])})\n")
    if diff["persistentes"]:
        for pair in diff["persistentes"]:
            streak = pair["ejecuciones_consecutivas"]
            lines.append(_render_line(pair["actual"], f" — abierto en {streak} ejecuciones consecutivas"))
    else:
        lines.append("Ninguno.")
    lines.append("")

    return "\n".join(lines)


def run_diff(run_actual_arg: str, run_anterior_arg: str) -> None:
    run_actual = _resolve_run_dir(run_actual_arg)
    run_anterior = _resolve_run_dir(run_anterior_arg)
    for run_dir in (run_actual, run_anterior):
        if not is_valid_run(run_dir):
            raise ValueError(
                f"{run_dir.name} tiene validacion_fallida o un findings.json ilegible: "
                "no se compara ni se escribe diff"
            )

    diff = build_diff(run_actual, run_anterior)
    markdown = render_markdown(diff)

    (run_actual / "diff.md").write_text(markdown)
    (run_actual / "diff.json").write_text(json.dumps(diff, indent=2, ensure_ascii=False))

    print(markdown)
