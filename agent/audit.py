"""Runs the auditor LLM call over a collected evidence bundle."""
from __future__ import annotations

import json
import pathlib
import traceback
from typing import Any

import anthropic
from dotenv import load_dotenv

from diff import is_valid_run
from schema import AUDIT_TOOL

AGENT_DIR = pathlib.Path(__file__).parent
MODEL = "claude-sonnet-5"
MAX_TOKENS = 8000
MAX_ATTEMPTS = 3

load_dotenv(AGENT_DIR / ".env")


def _find_previous_findings(run_dir: pathlib.Path) -> dict[str, Any] | None:
    """findings.json del último run VÁLIDO anterior. Uno con validacion_fallida puede
    estar truncado: ni se enseña al modelo como <auditoria_anterior> ni sirve de base
    para la comprobación del tercio. Misma regla que diff.py (diff.is_valid_run)."""
    runs_dir = AGENT_DIR / "runs"
    if not runs_dir.is_dir():
        return None

    candidates = [
        d
        for d in runs_dir.iterdir()
        if d.is_dir() and d.name < run_dir.name and is_valid_run(d)
    ]
    if not candidates:
        return None

    latest = max(candidates, key=lambda d: d.name)
    return json.loads((latest / "findings.json").read_text())


def _build_user_blocks(
    bundle: dict[str, Any],
    previous_findings: dict[str, Any] | None,
    correction: str | None = None,
) -> list[dict[str, str]]:
    context_md = (AGENT_DIR / "context.md").read_text()
    blocks = [{"type": "text", "text": f"<contexto_producto>\n{context_md}\n</contexto_producto>"}]

    wontfix_path = AGENT_DIR / "wontfix.yaml"
    if wontfix_path.exists():
        wontfix_text = wontfix_path.read_text()
        blocks.append({"type": "text", "text": f"<wontfix>\n{wontfix_text}\n</wontfix>"})

    if previous_findings is not None:
        previous_json = json.dumps(previous_findings, ensure_ascii=False, indent=2)
        blocks.append(
            {"type": "text", "text": f"<auditoria_anterior>\n{previous_json}\n</auditoria_anterior>"}
        )

    evidence_json = json.dumps(bundle, ensure_ascii=False)
    blocks.append({"type": "text", "text": f"<evidencia>\n{evidence_json}\n</evidencia>"})

    if correction is not None:
        blocks.append({"type": "text", "text": f"<correccion>\n{correction}\n</correccion>"})

    return blocks


_JSON_TYPES: dict[str, type | tuple[type, ...]] = {
    "object": dict,
    "array": list,
    "string": str,
    "integer": int,
    "number": (int, float),
}
MAX_REASONS_IN_CORRECTION = 20


def _describe_type(value: Any) -> str:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return "cadena"
        if isinstance(parsed, (dict, list)):
            return "cadena con JSON dentro (debe enviarse como valor, no serializado)"
        return "cadena"
    return {dict: "objeto", list: "array", bool: "booleano", type(None): "null"}.get(
        type(value), type(value).__name__
    )


def _child_path(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _shape_errors(value: Any, schema: dict[str, Any], path: str) -> list[str]:
    """Compara la respuesta con el input_schema de emitir_backlog (tipo, required, enum).
    El modelo no siempre respeta el esquema declarado, así que cualquier desviación de
    forma es un motivo de rechazo más, nunca una excepción."""
    where = path or "la entrada de emitir_backlog"
    expected = schema.get("type")
    if expected is not None:
        # bool es subclase de int en Python, pero en JSON no es un número.
        if isinstance(value, bool) or not isinstance(value, _JSON_TYPES[expected]):
            return [f"{where} debe ser {expected} y llegó como {_describe_type(value)}"]

    if "enum" in schema and value not in schema["enum"]:
        return [f"{where} vale {value!r}, que no está entre {schema['enum']}"]

    errors: list[str] = []
    if expected == "object":
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"falta el campo obligatorio {_child_path(path, key)}")
        for key, subschema in schema.get("properties", {}).items():
            if key in value:
                errors.extend(_shape_errors(value[key], subschema, _child_path(path, key)))
    elif expected == "array" and "items" in schema:
        for index, item in enumerate(value):
            errors.extend(_shape_errors(item, schema["items"], f"{where}[{index}]"))
    return errors


def _check_response(backlog: Any, previous_findings: dict[str, Any] | None) -> tuple[list[str], bool]:
    """Devuelve (motivos de rechazo, forma válida). Forma primero, contenido después:
    _validate_backlog asume la forma del esquema. Si aun así algo lanza, se registra la
    traza completa y cuenta como validación fallida dentro del mismo presupuesto de intentos."""
    try:
        shape_errors = _shape_errors(backlog, AUDIT_TOOL["input_schema"], "")
        if shape_errors:
            return shape_errors, False
        return _validate_backlog(backlog, previous_findings), True
    except Exception as exc:
        print("Excepción validando la respuesta del auditor (se trata como validación fallida):")
        print(traceback.format_exc(), end="")
        return [f"la respuesta no tiene la forma que exige el esquema de emitir_backlog ({type(exc).__name__})"], False


def _salvage_backlog(backlog: Any, raw_name: str) -> dict[str, Any]:
    """Backlog con la forma que esperan report.py, diff.py y el mensaje de Telegram,
    construido con lo que sí cumple el esquema. La respuesta cruda queda en raw_name."""
    schema = AUDIT_TOOL["input_schema"]
    raw = backlog if isinstance(backlog, dict) else {}

    def well_formed(field: str) -> list[Any]:
        items = raw.get(field)
        if not isinstance(items, list):
            return []
        item_schema = schema["properties"][field]["items"]
        return [item for item in items if not _shape_errors(item, item_schema, field)]

    resumen = raw.get("resumen")
    return {
        "resumen": resumen if isinstance(resumen, str) else "",
        "hallazgos": well_formed("hallazgos"),
        "sin_evidencia": well_formed("sin_evidencia"),
        "respuesta_cruda_en": raw_name,
    }


def _validate_backlog(backlog: dict[str, Any], previous_findings: dict[str, Any] | None) -> list[str]:
    """Comprueba la respuesta del auditor contra los defectos observados en producción.
    Devuelve la lista de motivos de rechazo (vacía si la respuesta es válida)."""
    reasons: list[str] = []

    for hallazgo in backlog.get("hallazgos", []):
        hid = hallazgo.get("id", "?")
        tarea = (hallazgo.get("tarea") or "").strip()
        if tarea == "" or tarea.upper() == "N/A":
            reasons.append(f"{hid} tiene 'tarea' vacía o 'N/A'")

        criterio = (hallazgo.get("criterio_aceptacion") or "").strip()
        if criterio == "" or criterio.upper() == "N/A":
            reasons.append(f"{hid} tiene 'criterio_aceptacion' vacío o 'N/A'")

        problema = (hallazgo.get("problema") or "").strip().upper()
        if problema.startswith("OMITIDO") or problema.startswith("RETIRADO") or problema.startswith("RESUELTO"):
            reasons.append(f"{hid} tiene 'problema' que empieza por OMITIDO/RETIRADO/RESUELTO en vez de omitirse")

    if not (backlog.get("resumen") or "").strip():
        reasons.append("falta el campo 'resumen' o está vacío")

    if previous_findings is not None:
        previous_count = len(previous_findings.get("hallazgos", []))
        current_count = len(backlog.get("hallazgos", []))
        if previous_count > 0 and current_count < previous_count * (2 / 3):
            reasons.append(
                f"el número de hallazgos cayó de {previous_count} a {current_count}, más de un tercio"
            )

    return reasons


def _build_correction_message(reasons: list[str]) -> str:
    shown = reasons[:MAX_REASONS_IN_CORRECTION]
    if len(reasons) > len(shown):
        shown.append(f"y {len(reasons) - len(shown)} motivos más del mismo tipo")
    return "La respuesta anterior no es válida: " + "; ".join(shown) + "."


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _block_tag(block: dict[str, str]) -> str:
    return block["text"].split(">", 1)[0].lstrip("<")


def _print_dry_run(system_text: str, blocks: list[dict[str, str]]) -> None:
    print("=== DRY RUN: no se llama a la API ===")

    system_tokens = _estimate_tokens(system_text)
    print(f"system.md: {len(system_text)} caracteres (~{system_tokens} tokens estimados)")

    total_chars = len(system_text)
    total_tokens = system_tokens
    for block in blocks:
        size = len(block["text"])
        tokens = _estimate_tokens(block["text"])
        total_chars += size
        total_tokens += tokens
        print(f"<{_block_tag(block)}>: {size} caracteres (~{tokens} tokens estimados)")

    print(f"--- Total: {total_chars} caracteres (~{total_tokens} tokens estimados, aproximación chars/4) ---")


def _print_summary(backlog: dict[str, Any], findings_path: pathlib.Path) -> None:
    print(f"Backlog escrito en {findings_path}")

    hallazgos = backlog.get("hallazgos", [])
    by_category: dict[str, int] = {}
    for hallazgo in hallazgos:
        by_category[hallazgo["categoria"]] = by_category.get(hallazgo["categoria"], 0) + 1

    print("Hallazgos por categoria:")
    for categoria in sorted(by_category):
        print(f"  {categoria}: {by_category[categoria]}")

    top3 = sorted(hallazgos, key=lambda h: h.get("score", 0), reverse=True)[:3]
    print("Top 3 por score:")
    for hallazgo in top3:
        print(f"  [{hallazgo['score']}] {hallazgo['id']} — {hallazgo['titulo']}")

    sin_evidencia = backlog.get("sin_evidencia", [])
    if sin_evidencia:
        print(f"Sospechas sin evidencia: {len(sin_evidencia)}")


def run_audit(bundle_path: pathlib.Path, dry_run: bool = False) -> None:
    bundle = json.loads(bundle_path.read_text())
    run_dir = bundle_path.parent

    system_text = (AGENT_DIR / "prompts" / "system.md").read_text()
    previous_findings = _find_previous_findings(run_dir)

    if dry_run:
        blocks = _build_user_blocks(bundle, previous_findings)
        _print_dry_run(system_text, blocks)
        return

    client = anthropic.Anthropic()

    backlog: Any = {}
    reasons: list[str] = []
    shape_ok = True
    raw_name = ""
    correction: str | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        blocks = _build_user_blocks(bundle, previous_findings, correction)
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=[{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}],
            tools=[AUDIT_TOOL],
            tool_choice={"type": "tool", "name": "emitir_backlog"},
            messages=[{"role": "user", "content": blocks}],
        )

        tool_use = next(
            (block for block in response.content if getattr(block, "type", None) == "tool_use"), None
        )
        if tool_use is None:
            backlog = None
            reasons = ["la respuesta no contiene ninguna llamada a emitir_backlog"]
            shape_ok = False
        else:
            backlog = tool_use.input
            reasons, shape_ok = _check_response(backlog, previous_findings)

        if not reasons:
            if attempt > 1:
                print(f"Intento {attempt}/{MAX_ATTEMPTS}: validación superada.")
            break

        # La respuesta ya está facturada: se conserva tal cual llegó para poder diagnosticarla.
        raw_name = f"respuesta_intento_{attempt}.json"
        (run_dir / raw_name).write_text(json.dumps(backlog, indent=2, ensure_ascii=False, default=repr))
        print(f"Intento {attempt}/{MAX_ATTEMPTS}: validación fallida ({len(reasons)} motivos, respuesta en {raw_name}):")
        for reason in reasons:
            print(f"  - {reason}")
        correction = _build_correction_message(reasons)

    if reasons:
        if not shape_ok:
            backlog = _salvage_backlog(backlog, raw_name)
        backlog["validacion_fallida"] = True
        print(
            f"AVISO: la validación post-respuesta siguió fallando tras {MAX_ATTEMPTS} intentos "
            f"({'; '.join(reasons)}). Se escribe findings.json igualmente."
        )

    findings_path = run_dir / "findings.json"
    findings_path.write_text(json.dumps(backlog, indent=2, ensure_ascii=False))

    _print_summary(backlog, findings_path)
