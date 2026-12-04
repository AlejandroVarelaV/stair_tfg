"""
data_pipeline/tests/test_monthly_retrain_retention_hpo.py
==========================================================
Dos invariantes de scripts/monthly_retrain.py relacionadas con la pasada HPO
informativa (run_tag='hpo', .pkl bajo models/hpo/):

  a) retention_cleanup() sobre un directorio con .pkl cuyo nombre lleva
     run_tag='hpo' conserva las keep_n generaciones más recientes de cada
     slot y borra el resto, SIN emitir ningún warning de lectura ("No se
     pudo leer ... para retención"). retention_cleanup lee la metadata real
     de cada pkl (load_model), no parsea el nombre, así que el patrón
     ..._hpo_YYYYMMDD_HHMMSS.pkl no lo confunde.

  b) run_degeneration_flags(hpo_dir=<path>) añade ["--hpo-dir", <path>] al
     comando; sin hpo_dir no lo añade. El subprocess se mockea.

No requiere Postgres — solo disco y el registro de modelos.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

TICKER = "SPY"
GRANULARITY = "daily"
HORIZON = 1

# (timestamp para el nombre de fichero, trained_at ISO para la metadata),
# de más antigua a más reciente.
GENERATIONS = [
    ("20260101_120000", "2026-01-01T12:00:00+00:00"),
    ("20260201_120000", "2026-02-01T12:00:00+00:00"),
    ("20260301_120000", "2026-03-01T12:00:00+00:00"),
]


def _make_hpo_pkl(tmpdir: str, model_name: str, fname_ts: str, trained_at: str) -> str:
    """Crea un .pkl real (payload joblib con metadata) con el patrón de la
    pasada HPO y trained_at controlado."""
    from data_pipeline.ml.models.registry import get_model
    from data_pipeline.ml.serialization import ModelMetadata, save_model, _build_filename

    model_obj = get_model(model_name)
    model_obj._is_fitted = True
    meta = ModelMetadata(
        model_name=model_name, ticker=TICKER, granularity=GRANULARITY,
        horizon=HORIZON, task_type="regression",
        feature_cols=["f1"], oos_metrics={},
        directional_acc=0.55, oos_sharpe=0.10,
        trained_at=trained_at, n_train_samples=100, model_params={},
        run_tag="hpo",
    )
    written = save_model(model_obj, meta, model_dir=tmpdir)
    # save_model pone el timestamp de "ahora" en el nombre; lo renombramos al
    # de la generación que queremos simular (retention ordena por
    # meta.trained_at, no por el nombre, pero necesitamos nombres distintos).
    target = os.path.join(
        tmpdir,
        _build_filename(TICKER, GRANULARITY, HORIZON, model_name,
                        timestamp=fname_ts, run_tag="hpo"),
    )
    os.rename(written, target)
    return target


class TestRetentionCleanupHpoNames:
    def test_keeps_keep_n_generations_per_slot_no_read_warnings(self, caplog):
        from scripts.monthly_retrain import retention_cleanup

        models = ["ridge", "xgboost"]

        with tempfile.TemporaryDirectory() as tmpdir:
            for model_name in models:
                for fname_ts, trained_at in GENERATIONS:
                    _make_hpo_pkl(tmpdir, model_name, fname_ts, trained_at)

            with caplog.at_level(logging.WARNING, logger="monthly_retrain"):
                acted = retention_cleanup(tmpdir, keep_n=2, dry_run=False)

            remaining = sorted(
                f for f in os.listdir(tmpdir) if f.endswith(".pkl")
            )
            deleted = sorted(os.path.basename(p) for p in acted)

        assert remaining == sorted([
            f"{TICKER}_daily_1d_ridge_hpo_20260201_120000.pkl",
            f"{TICKER}_daily_1d_ridge_hpo_20260301_120000.pkl",
            f"{TICKER}_daily_1d_xgboost_hpo_20260201_120000.pkl",
            f"{TICKER}_daily_1d_xgboost_hpo_20260301_120000.pkl",
        ])
        assert deleted == sorted([
            f"{TICKER}_daily_1d_ridge_hpo_20260101_120000.pkl",
            f"{TICKER}_daily_1d_xgboost_hpo_20260101_120000.pkl",
        ])

        read_warnings = [
            r.getMessage() for r in caplog.records
            if "No se pudo leer" in r.getMessage()
        ]
        assert read_warnings == [], f"warnings de lectura inesperados: {read_warnings}"

    def test_keep_n_larger_than_generations_deletes_nothing(self, caplog):
        from scripts.monthly_retrain import retention_cleanup

        with tempfile.TemporaryDirectory() as tmpdir:
            for fname_ts, trained_at in GENERATIONS:
                _make_hpo_pkl(tmpdir, "ridge", fname_ts, trained_at)

            with caplog.at_level(logging.WARNING, logger="monthly_retrain"):
                acted = retention_cleanup(tmpdir, keep_n=5, dry_run=False)

            remaining = [f for f in os.listdir(tmpdir) if f.endswith(".pkl")]

        assert acted == []
        assert len(remaining) == 3
        assert not [
            r for r in caplog.records if "No se pudo leer" in r.getMessage()
        ]


class TestRunDegenerationFlagsHpoDir:
    def _capture_cmd(self, monkeypatch):
        import scripts.monthly_retrain as m

        captured = {}

        class _FakeProc:
            returncode = 0

        def _fake_run(cmd, *args, **kwargs):
            captured["cmd"] = cmd
            return _FakeProc()

        monkeypatch.setattr(m.subprocess, "run", _fake_run)
        return m, captured

    def test_includes_hpo_dir_flag_when_given(self, monkeypatch):
        m, captured = self._capture_cmd(monkeypatch)

        m.run_degeneration_flags(dry_run=False, hpo_dir="models/hpo")

        cmd = captured["cmd"]
        assert "--hpo-dir" in cmd
        assert cmd[cmd.index("--hpo-dir") + 1] == "models/hpo"

    def test_omits_hpo_dir_flag_when_absent(self, monkeypatch):
        m, captured = self._capture_cmd(monkeypatch)

        m.run_degeneration_flags(dry_run=False)

        assert "--hpo-dir" not in captured["cmd"]

    def test_hpo_dir_and_dry_run_both_present(self, monkeypatch):
        m, captured = self._capture_cmd(monkeypatch)

        m.run_degeneration_flags(dry_run=True, hpo_dir="models/hpo")

        cmd = captured["cmd"]
        assert "--hpo-dir" in cmd and "--dry-run" in cmd

    def test_nonzero_exit_raises_phase_failure(self, monkeypatch):
        import scripts.monthly_retrain as m

        class _FailProc:
            returncode = 2

        monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: _FailProc())

        with pytest.raises(m.PhaseFailure):
            m.run_degeneration_flags(hpo_dir="models/hpo")
