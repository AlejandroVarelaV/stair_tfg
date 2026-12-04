"""
data_pipeline/tests/test_no_exception_leak.py
================================================
Guarda de regresión permanente contra la fuga de excepciones en `detail=`.

ORIGEN DE LA REGLA:

En api/routers/optimization.py, un `detail=str(exc)` sobre una excepción de
psycopg2 devolvía al cliente la consulta SQL entera, el nombre de la tabla,
sus columnas y los parámetros — 658 bytes de esquema servidos a cualquier
usuario registrado, medido en producción. Se cerró en el commit c8b3458
("fix(api): stop leaking SQL schema in optimization error responses").

El mismo patrón (`detail=str(exc)`, `detail=f"...{exc}..."`, `repr(exc)`,
`exc.args`) existía en el resto de routers y en los manejadores globales de
api/main.py — cerrado en la fase 2 de esa misma limpieza. Este test es lo
único que impide que el patrón vuelva dentro de seis meses: sin él, nada
avisa si alguien añade `detail=str(exc))` de nuevo en un endpoint nuevo o
modificado.

Por qué la regla es un grep léxico y no un análisis de tipos de excepción:
un `detail=` en un 5xx nunca debe reflejar la excepción (el cliente no
puede hacer nada con el detalle y un atacante sí); en un 4xx solo es
aceptable si el mensaje lo escribió nuestro propio código para el usuario
(no una librería como SQLAlchemy/psycopg2/pandas/joblib/optuna/sklearn) y
no contiene rutas ni texto de librería. Distinguir eso mecánicamente no es
viable — un grep no sabe "de dónde viene" una excepción — así que la regla
por defecto es la más simple y segura: ninguna línea con `detail=` debe
contener el texto de una excepción. Los pocos sitios donde SÍ se conserva
`str(exc)` (porque la excepción es de nuestro propio código, con un mensaje
escrito a mano para el usuario, sin rutas ni texto de librería) están
documentados explícitamente en _ALLOWED_LEAKS más abajo, con su
justificación — nunca de forma silenciosa.
"""

from __future__ import annotations

import pathlib
import re

_REPO_ROOT = pathlib.Path(__file__).parent.parent.parent

_SCANNED_FILES = [
    _REPO_ROOT / "api" / "main.py",
    *sorted((_REPO_ROOT / "api" / "routers").glob("*.py")),
]

# Patrón de fuga: cualquiera de estas cuatro formas de reflejar el texto de
# una excepción capturada como `exc`.
_LEAK_PATTERN = re.compile(r"str\(exc\)|\{exc\}|repr\(exc\)|exc\.args")

# ---------------------------------------------------------------------------
# Excepciones documentadas a la regla — ver "Por qué la regla..." arriba.
#
# Clave: (ruta_relativa_al_repo, contenido_de_la_línea_sin_indentación).
# Indexar solo por el texto de la línea no basta: la misma línea literal
# (p.ej. "raise HTTPException(status_code=422, detail=str(exc))") aparece en
# varios ficheros por razones distintas, y autorizarla por texto autorizaría
# también una futura línea idéntica en un fichero donde la excepción SÍ
# venga de una librería. La ruta fija la excepción justificada a su sitio
# exacto — cada entrada es la excepción de nuestro propio código (no de una
# librería), con un mensaje escrito a mano para el usuario, sin rutas de
# fichero ni texto de librería, en ESE fichero en particular.
# Si el texto de la línea o la ruta cambian, esta entrada deja de matchear y
# el test fallará — hay que actualizar la lista a mano, revisando de nuevo
# el origen de la excepción, no solo copiar la línea nueva.
# ---------------------------------------------------------------------------
_ALLOWED_LEAKS: dict[tuple[str, str], str] = {
    ("api/routers/predictions.py", 'raise HTTPException(status_code=422, detail=str(exc))'):
        "HorizonTooLargeError (data_pipeline/ml/ml_contract.py y training.py) "
        "en get_latest_prediction: mensaje propio, sin rutas ni texto de "
        "librería.",
    ("api/routers/data.py", 'raise HTTPException(status_code=422, detail=str(exc))'):
        "ValueError propio de compute_statistical_tests (data_pipeline/"
        "tasks/validation.py) en get_data_stats, por serie <30 obs: mensaje "
        "escrito a mano, sin rutas ni texto de librería.",
    ("api/routers/backtest.py", 'raise HTTPException(status_code=422, detail=str(exc))'):
        "ValueError propio de TransactionCostModel.__post_init__ "
        "(data_pipeline/backtest/transaction_costs.py) por "
        "commission_bps/slippage_bps inválidos: mensaje escrito a mano, "
        "sin rutas ni texto de librería.",
    ("api/routers/data.py", 'raise HTTPException(status_code=404, detail=str(exc))'):
        "LookupError propio de fetch_news_for_briefing (data_pipeline/tasks/"
        "briefing.py) en get_briefing: mensaje escrito a mano "
        "('No hay noticias para ticker=...'), sin rutas ni texto de "
        "librería.",
    ("api/routers/models.py", 'raise HTTPException(status_code=429, detail=str(exc)) from exc'):
        "QueueLimitError (api/jobs/queue.py) en retrain_model: mensaje "
        "propio sobre el límite de jobs activos del usuario, sin rutas ni "
        "texto de librería.",
}


def _iter_leak_lines():
    """Yields (path, relpath_str, lineno, stripped_line) para cada línea con detail= + fuga."""
    for path in _SCANNED_FILES:
        relpath_str = path.relative_to(_REPO_ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(source.splitlines(), start=1):
            if "detail=" not in line:
                continue
            if not _LEAK_PATTERN.search(line):
                continue
            yield path, relpath_str, lineno, line.strip()


def test_no_exception_text_in_detail_responses():
    """
    Ninguna línea de api/routers/*.py o api/main.py debe exponer str(exc),
    {exc}, repr(exc) o exc.args en un detail= de HTTPException/JSONResponse,
    salvo los sitios documentados y justificados en _ALLOWED_LEAKS.

    Ver commit c8b3458 y el docstring de este módulo para el incidente que
    motivó esta regla: una excepción de psycopg2 reenviada tal cual filtró
    la consulta SQL completa (tabla, columnas, parámetros) a cualquier
    usuario registrado.
    """
    assert _SCANNED_FILES, "No se encontraron ficheros que escanear — ¿rutas movidas?"
    for path in _SCANNED_FILES:
        assert path.exists(), f"Fichero esperado no encontrado: {path}"

    unexpected = []
    for _path, relpath_str, lineno, stripped in _iter_leak_lines():
        if (relpath_str, stripped) in _ALLOWED_LEAKS:
            continue
        unexpected.append(f"{relpath_str}:{lineno}: {stripped}")

    assert not unexpected, (
        "Se encontró texto de excepción en un detail= de respuesta HTTP, sin "
        "justificar en _ALLOWED_LEAKS. Esto es exactamente el patrón que "
        "filtró el esquema SQL completo en producción (commit c8b3458) — "
        "un 5xx nunca debe reflejar str(exc) (el cliente no puede actuar "
        "sobre el detalle y un atacante sí), y en un 4xx solo es aceptable "
        "si la excepción es de nuestro propio código con un mensaje escrito "
        "a mano para el usuario. Si es un caso legítimo nuevo, documéntalo "
        "en _ALLOWED_LEAKS con su justificación; si no, sustituye el "
        "detail= por un texto fijo y registra la excepción con "
        "logger.error(..., exc_info=True).\n\nSitios encontrados:\n"
        + "\n".join(unexpected)
    )


def test_allowed_leaks_are_still_present_in_source():
    """
    Cada entrada de _ALLOWED_LEAKS debe corresponder a una línea real del
    código escaneado. Si esto falla, la lista quedó obsoleta (la línea se
    modificó o se eliminó) y debe limpiarse — una entrada "fantasma" no
    protege nada y esconde que la excepción original quizá ya no existe.
    """
    found_keys = {
        (relpath_str, stripped)
        for _path, relpath_str, _lineno, stripped in _iter_leak_lines()
    }
    stale = [entry for entry in _ALLOWED_LEAKS if entry not in found_keys]
    assert not stale, (
        "Entradas de _ALLOWED_LEAKS que ya no aparecen en el código "
        f"escaneado (limpiar la lista): {stale}"
    )


def test_optimization_job_error_message_is_not_flagged():
    """
    api/routers/optimization.py construye
    `error_msg = f"{type(exc).__name__}: {exc}"` para guardarlo en BD como
    estado del job — no es una respuesta HTTP, así que no debe aparecer en
    la lista de fugas (no está en una línea con `detail=`). Este test
    documenta esa exclusión explícitamente, tal como pide la tarea que
    introdujo esta suite.
    """
    opt_path = _REPO_ROOT / "api" / "routers" / "optimization.py"
    source = opt_path.read_text(encoding="utf-8")

    job_error_lines = [
        line for line in source.splitlines()
        if "type(exc).__name__" in line and "exc" in line
    ]
    assert job_error_lines, "No se encontró error_msg = f\"{type(exc).__name__}: {exc}\" — ¿se movió o renombró?"
    for line in job_error_lines:
        assert "detail=" not in line, (
            f"Línea inesperada: contiene 'detail=' y debería haber sido "
            f"detectada por el escaneo principal: {line!r}"
        )

    flagged_files = {path for path, _relpath_str, _lineno, _stripped in _iter_leak_lines()}
    assert opt_path not in flagged_files, (
        "optimization.py no debería aparecer en el escaneo de fugas: no se "
        "tocó en esta fase (ya se corrigió en el commit c8b3458) y su único "
        "uso de f'{exc}' no está en una línea con detail=."
    )
