"""Un run con validacion_fallida no participa en el diff: ni como run anterior, ni en
el contador de ejecuciones consecutivas, ni en el historial de RESUELTOS que alimenta
la deteccion de REGRESION. Los recorridos hacia atras lo atraviesan hasta el ultimo
run valido.

Sin red ni API: runs/ es un directorio temporal con findings.json de fixture.

    .venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

AGENT_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR))

import diff  # noqa: E402


def _hallazgo(hid: str, categoria: str, titulo: str) -> dict:
    return {
        "id": hid,
        "categoria": categoria,
        "titulo": titulo,
        "problema": f"Problema de {hid}.",
        "evidence_ids": ["P01"],
        "impacto": 3,
        "esfuerzo": 2,
        "confianza": 0.8,
        "score": 1.2,
        "tarea": f"Arreglar {hid}.",
        "criterio_aceptacion": f"{hid} ya no aparece.",
    }


X = _hallazgo("SEC-01", "SEC", "Ausencia de CSP en la portada")
Y = _hallazgo("A11Y-01", "A11Y", "Controles sin nombre accesible en predecir")
Z = _hallazgo("LINK-01", "LINK", "Redirecciones 307 antes de resolver a 404")


class DiffInvalidRunsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.runs = pathlib.Path(self._tmp.name) / "runs"
        self.runs.mkdir()
        patcher = mock.patch.object(diff, "RUNS_DIR", self.runs)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _valid(self, name: str, hallazgos: list[dict]) -> pathlib.Path:
        return self._write(name, {"resumen": "ok", "hallazgos": hallazgos, "sin_evidencia": []})

    def _shape_failure(self, name: str, kept: list[dict]) -> pathlib.Path:
        """Como lo deja audit.py tras agotar intentos por forma: sólo lo bien formado."""
        return self._write(
            name,
            {
                "resumen": "",
                "hallazgos": kept,
                "sin_evidencia": [],
                "respuesta_cruda_en": "respuesta_intento_3.json",
                "validacion_fallida": True,
            },
        )

    def _write(self, name: str, findings: dict) -> pathlib.Path:
        run_dir = self.runs / name
        run_dir.mkdir()
        (run_dir / "findings.json").write_text(json.dumps(findings, ensure_ascii=False))
        return run_dir

    def _run_diff(self, actual: pathlib.Path, anterior: pathlib.Path) -> dict:
        with contextlib.redirect_stdout(io.StringIO()):
            diff.run_diff(str(actual), str(anterior))
        return json.loads((actual / "diff.json").read_text())

    @staticmethod
    def _ids(findings: list[dict]) -> set[str]:
        return {f["id"] for f in findings}

    def test_run_invalido_entre_medias_no_marca_descartados_como_resueltos(self) -> None:
        a = self._valid("2026-09-05-2004", [X, Y, Z])
        b = self._shape_failure("2026-09-13-1806", [X])  # Y y Z descartados por malformados

        # El run invalido no produce un diff que de Y y Z por resueltos.
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                diff.run_diff(str(b), str(a))
            except ValueError:
                pass
        if (b / "diff.json").exists():
            resueltos_b = self._ids(json.loads((b / "diff.json").read_text())["resueltos"])
            self.assertFalse(resueltos_b & {"A11Y-01", "LINK-01"}, f"falsos resueltos en {b.name}: {resueltos_b}")

        # El siguiente run valido se compara con el ultimo valido, no con el truncado.
        c = self._valid("2026-09-21-1707", [X, Y, Z])
        self.assertEqual(diff.previous_valid_run(c), a)
        data = self._run_diff(c, a)
        self.assertEqual(data["resueltos"], [])
        self.assertEqual(data["nuevos"], [])
        self.assertEqual(self._ids(p["actual"] for p in data["persistentes"]), {"SEC-01", "A11Y-01", "LINK-01"})

    def test_contador_consecutivo_no_se_reinicia_al_atravesar_runs_invalidos(self) -> None:
        self._valid("2026-08-22-1505", [X, Y])
        self._valid("2026-08-29-1904", [X, Y])
        self._shape_failure("2026-09-05-2004", [X])  # Y descartado
        self._shape_failure("2026-09-13-1806", [])  # dos invalidos seguidos: no basta saltar uno
        c = self._valid("2026-09-21-1707", [X, Y])
        d = self._valid("2026-09-29-1208", [X, Y])

        data = self._run_diff(d, c)
        streaks = {p["actual"]["id"]: p["ejecuciones_consecutivas"] for p in data["persistentes"]}
        # d, c, y hacia atras los dos validos de agosto: 4, igual para Y que para X.
        self.assertEqual(streaks, {"SEC-01": 4, "A11Y-01": 4})

    def test_hallazgo_que_reaparece_tras_run_invalido_no_es_regresion(self) -> None:
        a = self._valid("2026-09-05-2004", [X, Y])
        b = self._shape_failure("2026-09-13-1806", [X])
        # Historial envenenado tal como lo habria dejado el pipeline anterior a este arreglo:
        # diff del run invalido contra el valido, con Y dado por resuelto.
        (b / "diff.json").write_text(
            json.dumps(
                {
                    "run_actual": b.name,
                    "run_anterior": a.name,
                    "nuevos": [],
                    "resueltos": [Y],
                    "persistentes": [{"actual": X, "anterior": X, "ejecuciones_consecutivas": 2}],
                },
                ensure_ascii=False,
            )
        )
        c = self._valid("2026-09-21-1707", [X, Y])

        # Y aparece como NUEVO frente a un run que no lo tenia: no debe contar como REGRESION
        # por un "resuelto" que sólo existio en el diff del run invalido.
        self.assertEqual(diff._detect_regressions([Y], c.name), set())

        # Y en el flujo normal ni siquiera es nuevo: c se compara con a.
        self.assertEqual(diff.previous_valid_run(c), a)
        data = self._run_diff(c, a)
        self.assertEqual(data["nuevos"], [])
        self.assertIn("A11Y-01", self._ids(p["actual"] for p in data["persistentes"]))

    def test_diff_historico_contra_run_invalido_tampoco_cuenta(self) -> None:
        a = self._valid("2026-09-05-2004", [X, Y])
        b = self._shape_failure("2026-09-13-1806", [X])
        # Run valido cuyo diff historico se calculo contra el invalido: Y figura como
        # NUEVO con regresion, y X persistente con contador reiniciado. No es fiable.
        c = self._valid("2026-09-21-1707", [X, Y])
        (c / "diff.json").write_text(
            json.dumps({"run_actual": c.name, "run_anterior": b.name, "nuevos": [], "resueltos": [Z],
                        "persistentes": []}, ensure_ascii=False)
        )
        self.assertEqual(diff._detect_regressions([Z], "2026-09-29-1208"), set())
        self.assertTrue(diff.is_valid_run(a))

    def test_run_diff_rechaza_extremos_invalidos_sin_escribir(self) -> None:
        a = self._valid("2026-09-05-2004", [X, Y])
        b = self._shape_failure("2026-09-13-1806", [X])
        c = self._valid("2026-09-21-1707", [X, Y])
        with self.assertRaises(ValueError):
            diff.run_diff(str(b), str(a))
        with self.assertRaises(ValueError):
            diff.run_diff(str(c), str(b))
        self.assertFalse((b / "diff.json").exists())
        self.assertFalse((c / "diff.json").exists())

    def test_findings_ilegible_es_invalido(self) -> None:
        run_dir = self.runs / "2026-09-13-1806"
        run_dir.mkdir()
        (run_dir / "findings.json").write_text("{truncado")
        self.assertFalse(diff.is_valid_run(run_dir))
        self.assertFalse(diff.is_valid_run(self.runs / "no-existe"))


if __name__ == "__main__":
    unittest.main()
