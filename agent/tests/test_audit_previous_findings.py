"""La auditoría anterior que recibe el modelo y la base de la comprobación del tercio
salen del último run VÁLIDO, nunca de uno con validacion_fallida (posiblemente truncado).

Sin red ni API: mismo doble de cliente que test_audit_shape (objetos reales, no MagicMock).

    .venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from test_audit_shape import FakeClient, _user_texts  # también fija la API a una dirección muerta

import audit

CATEGORIAS = ["SEO", "PERF", "A11Y", "LINK", "PROD", "LEGAL", "SEC"]


def _hallazgo(n: int) -> dict:
    categoria = CATEGORIAS[n % len(CATEGORIAS)]
    return {
        "id": f"{categoria}-{n:02d}",
        "categoria": categoria,
        "titulo": f"Hallazgo de prueba número {n}",
        "problema": f"Problema {n}.",
        "evidence_ids": ["P01"],
        "impacto": 3,
        "esfuerzo": 2,
        "confianza": 0.8,
        "score": 1.0 + n / 10,
        "tarea": f"Tarea {n}.",
        "criterio_aceptacion": f"Criterio {n}.",
    }


def _backlog(hallazgos: list[dict]) -> dict:
    return {"resumen": "Resumen de prueba.", "hallazgos": hallazgos, "sin_evidencia": []}


SIETE = [_hallazgo(n) for n in range(1, 8)]


class PreviousFindingsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)
        (self.root / "prompts").mkdir()
        (self.root / "prompts" / "system.md").write_text("Eres un auditor.")
        (self.root / "context.md").write_text("Producto de prueba.")
        runs = self.root / "runs"

        self.valid = runs / "2026-09-05-2004"
        self.valid.mkdir(parents=True)
        (self.valid / "findings.json").write_text(json.dumps(_backlog(SIETE), ensure_ascii=False))

        truncated = runs / "2026-09-13-1806"
        truncated.mkdir()
        (truncated / "findings.json").write_text(
            json.dumps(
                {**_backlog(SIETE[:1]), "respuesta_cruda_en": "respuesta_intento_3.json", "validacion_fallida": True},
                ensure_ascii=False,
            )
        )

        self.run_dir = runs / "2026-09-21-1707"
        self.run_dir.mkdir()
        self.bundle_path = self.run_dir / "bundle.json"
        self.bundle_path.write_text(json.dumps({"pages": [], "routes_probed": []}))

        patcher = mock.patch.object(audit, "AGENT_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_auditoria_anterior_y_base_del_tercio_vienen_del_run_valido(self) -> None:
        # 3 hallazgos: frente a 7 (válido) es caída de más de un tercio; frente a 1 (truncado) no.
        client = FakeClient([_backlog(SIETE[:3]), _backlog(SIETE)])
        with mock.patch.object(audit.anthropic, "Anthropic", lambda *a, **k: client):
            with contextlib.redirect_stdout(io.StringIO()):
                audit.run_audit(self.bundle_path)

        calls = client.messages.calls
        anterior_block = next(t for t in _user_texts(calls[0]) if t.startswith("<auditoria_anterior>"))
        anterior = json.loads(anterior_block.removeprefix("<auditoria_anterior>").removesuffix("</auditoria_anterior>"))
        self.assertNotIn("validacion_fallida", anterior)
        self.assertEqual([h["id"] for h in anterior["hallazgos"]], [h["id"] for h in SIETE])

        # La base del tercio es 7: la respuesta de 3 se rechaza y se reintenta.
        self.assertEqual(len(calls), 2)
        correccion = _user_texts(calls[1])[-1]
        self.assertIn("cayó de 7 a 3", correccion)

        findings = json.loads((self.run_dir / "findings.json").read_text())
        self.assertNotIn("validacion_fallida", findings)
        self.assertEqual(len(findings["hallazgos"]), 7)

    def test_sin_run_valido_anterior_no_hay_auditoria_anterior(self) -> None:
        (self.valid / "findings.json").write_text(
            json.dumps({**_backlog(SIETE), "validacion_fallida": True}, ensure_ascii=False)
        )
        self.assertIsNone(audit._find_previous_findings(self.run_dir))


if __name__ == "__main__":
    unittest.main()
