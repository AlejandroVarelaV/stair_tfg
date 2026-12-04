"""Respuestas de emitir_backlog con forma malformada: deben entrar por el camino de
reintento con <correccion>, compartiendo el presupuesto de MAX_ATTEMPTS, y nunca lanzar.

Sin red ni API: el cliente de Anthropic se sustituye por un doble con objetos reales
(no MagicMock: un MagicMock es iterable y vacío, y deja pasar tests por casualidad).

    .venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

AGENT_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR))

# Cinturón y tirantes: si algo escapara al doble, que no llegue a ningún sitio.
os.environ["ANTHROPIC_API_KEY"] = "sk-test-no-network"
os.environ["ANTHROPIC_BASE_URL"] = "http://127.0.0.1:9"

import audit  # noqa: E402
import report  # noqa: E402

VALID_BACKLOG = {
    "resumen": "La portada carece de CSP. Hay controles sin nombre accesible en /predecir.",
    "hallazgos": [
        {
            "id": "SEC-01",
            "categoria": "SEC",
            "titulo": "Ausencia de CSP en la portada",
            "problema": "La respuesta de la portada no envía Content-Security-Policy.",
            "evidence_ids": ["H01"],
            "impacto": 3,
            "esfuerzo": 2,
            "confianza": 0.9,
            "score": 1.35,
            "tarea": "Añadir cabecera CSP en next.config.",
            "criterio_aceptacion": "curl -I muestra Content-Security-Policy.",
        },
        {
            "id": "A11Y-01",
            "categoria": "A11Y",
            "titulo": "Controles sin nombre accesible en /predecir",
            "problema": "Hay botones sin aria-label en los tres locales.",
            "evidence_ids": ["P05"],
            "impacto": 3,
            "esfuerzo": 1,
            "confianza": 0.8,
            "score": 1.6,
            "tarea": "Añadir aria-label a los botones de icono.",
            "criterio_aceptacion": "controls_missing_name = 0 en /predecir.",
        },
    ],
    "sin_evidencia": [],
}


def _hallazgo_as_json_string() -> dict:
    """El fallo del 13 sep: un elemento de hallazgos llega como cadena (con JSON dentro)."""
    backlog = copy.deepcopy(VALID_BACKLOG)
    backlog["hallazgos"][1] = json.dumps(backlog["hallazgos"][1], ensure_ascii=False)
    return backlog


def _hallazgos_as_json_string() -> dict:
    """Variante: el array entero llega serializado. Iterarlo da caracteres sueltos."""
    backlog = copy.deepcopy(VALID_BACKLOG)
    backlog["hallazgos"] = json.dumps(backlog["hallazgos"], ensure_ascii=False)
    return backlog


class FakeMessages:
    def __init__(self, tool_inputs: list) -> None:
        self._pending = list(tool_inputs)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._pending:
            raise AssertionError(f"llamada facturada de más: nº {len(self.calls)}")
        tool_input = self._pending.pop(0)
        block = SimpleNamespace(type="tool_use", name="emitir_backlog", id="toolu_test", input=tool_input)
        return SimpleNamespace(content=[block], stop_reason="tool_use")


class FakeClient:
    def __init__(self, tool_inputs: list) -> None:
        self.messages = FakeMessages(tool_inputs)


def _user_texts(call: dict) -> list[str]:
    return [block["text"] for block in call["messages"][0]["content"]]


class AuditShapeTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        (self.root / "prompts").mkdir()
        (self.root / "prompts" / "system.md").write_text("Eres un auditor.")
        (self.root / "context.md").write_text("Producto de prueba.")
        self.run_dir = self.root / "runs" / "2026-09-13-1806"
        self.run_dir.mkdir(parents=True)
        self.bundle_path = self.run_dir / "bundle.json"
        self.bundle_path.write_text(json.dumps({"pages": [], "routes_probed": []}))

        # AGENT_DIR apunta al tmp: ni prompts reales ni runs/ reales (sin auditoría anterior).
        patcher = mock.patch.object(audit, "AGENT_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def _run(self, tool_inputs: list) -> tuple[FakeClient, str]:
        client = FakeClient(tool_inputs)
        out = io.StringIO()
        with mock.patch.object(audit.anthropic, "Anthropic", lambda *a, **k: client):
            with contextlib.redirect_stdout(out):
                audit.run_audit(self.bundle_path)
        return client, out.getvalue()

    def _findings(self) -> dict:
        return json.loads((self.run_dir / "findings.json").read_text())

    def test_hallazgo_como_cadena_se_reintenta_con_correccion_y_no_lanza(self) -> None:
        client, out = self._run([_hallazgo_as_json_string(), VALID_BACKLOG])

        calls = client.messages.calls
        self.assertEqual(len(calls), 2)
        self.assertFalse(any("<correccion>" in t for t in _user_texts(calls[0])))
        correccion = [t for t in _user_texts(calls[1]) if t.startswith("<correccion>")]
        self.assertEqual(len(correccion), 1)
        self.assertIn("hallazgos[1] debe ser object", correccion[0])
        self.assertIn("cadena con JSON dentro", correccion[0])

        findings = self._findings()
        self.assertNotIn("validacion_fallida", findings)
        self.assertEqual(findings, VALID_BACKLOG)
        self.assertIn("Intento 1/3: validación fallida", out)
        self.assertIn("Intento 2/3: validación superada", out)
        # La respuesta facturada y rechazada se conserva tal como llegó.
        raw = json.loads((self.run_dir / "respuesta_intento_1.json").read_text())
        self.assertIsInstance(raw["hallazgos"][1], str)

    def test_array_de_hallazgos_serializado_se_reintenta_y_no_lanza(self) -> None:
        client, _ = self._run([_hallazgos_as_json_string(), VALID_BACKLOG])

        self.assertEqual(len(client.messages.calls), 2)
        correccion = _user_texts(client.messages.calls[1])[-1]
        self.assertIn("hallazgos debe ser array y llegó como cadena con JSON dentro", correccion)
        self.assertEqual(self._findings(), VALID_BACKLOG)

    def test_tres_formas_malformadas_agotan_presupuesto_en_validacion_fallida(self) -> None:
        malformed = [_hallazgo_as_json_string(), _hallazgos_as_json_string(), _hallazgo_as_json_string()]
        client, out = self._run(malformed)

        # Presupuesto compartido: exactamente MAX_ATTEMPTS llamadas, ni una más.
        self.assertEqual(audit.MAX_ATTEMPTS, 3)
        self.assertEqual(len(client.messages.calls), 3)
        self.assertIn("Intento 3/3: validación fallida", out)
        self.assertIn("AVISO: la validación post-respuesta siguió fallando tras 3 intentos", out)

        findings = self._findings()
        self.assertIs(findings["validacion_fallida"], True)
        self.assertEqual(findings["respuesta_cruda_en"], "respuesta_intento_3.json")
        # Sólo sobrevive lo que cumple el esquema; nada de cadenas en hallazgos.
        self.assertEqual([h["id"] for h in findings["hallazgos"]], ["SEC-01"])
        for n in (1, 2, 3):
            self.assertTrue((self.run_dir / f"respuesta_intento_{n}.json").exists())

        # Lo que audit deja en disco lo consume report.py (siguiente paso de run_audit.sh) sin reventar.
        with contextlib.redirect_stdout(io.StringIO()):
            report.generate_report(self.run_dir)
        self.assertTrue((self.run_dir / "report.md").read_text().startswith("VALIDACION FALLIDA"))

    def test_excepcion_inesperada_en_validacion_va_al_reintento_con_traza_completa(self) -> None:
        real_validate = audit._validate_backlog
        calls = {"n": 0}

        def flaky_validate(backlog, previous):
            calls["n"] += 1
            if calls["n"] == 1:
                raise AttributeError("'str' object has no attribute 'get'")
            return real_validate(backlog, previous)

        with mock.patch.object(audit, "_validate_backlog", flaky_validate):
            client, out = self._run([VALID_BACKLOG, VALID_BACKLOG])

        self.assertEqual(len(client.messages.calls), 2)
        self.assertIn("Traceback (most recent call last):", out)
        self.assertIn("in flaky_validate", out)
        self.assertIn("AttributeError: 'str' object has no attribute 'get'", out)
        self.assertNotIn("validacion_fallida", self._findings())


if __name__ == "__main__":
    unittest.main()
