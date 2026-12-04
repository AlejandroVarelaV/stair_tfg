"""
data_pipeline/tests/test_degeneration_flags_report.py
=========================================================
Entregable D — compute_degeneration_flags.py ya no asertsa conteos
hardcodeados (EXPECTED_DEGENERATE=8, EXPECTED_LOW_SIGNAL=5): tras cada
reentreno mensual esos números cambian legítimamente y el script no debe
bloquear el UPDATE por ello. En su lugar, reporta los conteos actuales y
su variación respecto al run anterior (persistida en un STATE_FILE JSON).

No se toca la definición de los flags (is_degenerate = n_unique==1,
low_signal = std<umbral) — _compute_flags() se prueba tal cual, intacta.
"""

from __future__ import annotations

import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestNoHardcodedAssertion:
    """El script ya no puede fallar (exit 1) solo por un conteo distinto al histórico."""

    def test_no_expected_degenerate_constant(self):
        import scripts.compute_degeneration_flags as mod

        assert not hasattr(mod, "EXPECTED_DEGENERATE"), (
            "EXPECTED_DEGENERATE sigue existiendo — la aserción hardcodeada no se quitó."
        )
        assert not hasattr(mod, "EXPECTED_LOW_SIGNAL"), (
            "EXPECTED_LOW_SIGNAL sigue existiendo — la aserción hardcodeada no se quitó."
        )

    def test_main_source_has_no_mismatch_exit(self):
        import inspect

        import scripts.compute_degeneration_flags as mod

        src = inspect.getsource(mod.main)
        assert "CONTEOS NO COINCIDEN" not in src, (
            "El bloque que abortaba con sys.exit(1) por conteos distintos sigue en main()."
        )

    def test_compute_flags_definition_unchanged(self):
        """is_degenerate = n_unique==1 (salvo baseline_mean); low_signal = std<umbral."""
        import numpy as np

        from scripts.compute_degeneration_flags import _compute_flags, LOW_SIGNAL_STD_THRESHOLD

        constant_preds = np.array([0.5, 0.5, 0.5, 0.5])
        is_deg, low_sig, _ = _compute_flags(constant_preds, is_calibrated_meta=False, model_name="xgboost")
        assert is_deg is True and low_sig is False

        # baseline_mean: constante mas NO degenerate (excepción explícita)
        is_deg_bm, low_sig_bm, _ = _compute_flags(constant_preds, is_calibrated_meta=False, model_name="baseline_mean")
        assert is_deg_bm is False and low_sig_bm is False

        near_constant = np.array([0.1, 0.1 + LOW_SIGNAL_STD_THRESHOLD / 10, 0.1, 0.1])
        is_deg_ls, low_sig_ls, _ = _compute_flags(near_constant, is_calibrated_meta=False, model_name="ridge")
        assert is_deg_ls is False and low_sig_ls is True


class TestStateFileDelta:
    """_load_previous_state / _save_state / _format_delta: el mecanismo de reporte."""

    def test_load_previous_state_missing_file_returns_none(self):
        from scripts.compute_degeneration_flags import _load_previous_state

        with tempfile.TemporaryDirectory() as tmpdir:
            missing = os.path.join(tmpdir, "no_existe.json")
            assert _load_previous_state(missing) is None

    def test_load_previous_state_corrupt_file_returns_none(self):
        from scripts.compute_degeneration_flags import _load_previous_state

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "corrupt.json")
            with open(path, "w") as f:
                f.write("{not valid json")
            assert _load_previous_state(path) is None

    def test_save_then_load_roundtrip(self):
        from scripts.compute_degeneration_flags import _load_previous_state, _save_state

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "nested", "state.json")
            _save_state(path, n_degenerate=9, n_low_signal=6, n_calibrated=16, total=80)

            loaded = _load_previous_state(path)
            assert loaded is not None
            assert loaded["is_degenerate"] == 9
            assert loaded["low_signal"] == 6
            assert loaded["is_calibrated"] == 16
            assert loaded["total_slots"] == 80
            assert "computed_at" in loaded

    def test_format_delta_no_previous(self):
        from scripts.compute_degeneration_flags import _format_delta

        msg = _format_delta(8, None)
        assert msg.startswith("8")
        assert "sin run anterior" in msg

    def test_format_delta_increase(self):
        from scripts.compute_degeneration_flags import _format_delta

        msg = _format_delta(9, 8)
        assert "anterior: 8" in msg
        assert "+1" in msg

    def test_format_delta_decrease(self):
        from scripts.compute_degeneration_flags import _format_delta

        msg = _format_delta(5, 8)
        assert "anterior: 8" in msg
        assert "-3" in msg

    def test_format_delta_unchanged(self):
        from scripts.compute_degeneration_flags import _format_delta

        msg = _format_delta(8, 8)
        assert "anterior: 8" in msg
        assert "+0" not in msg  # sin signo cuando no hay variación
        assert "Δ0" in msg


class TestVsBaselineLabel:
    """
    Entregable E — hecho medido vs. baseline_mean del mismo slot (propuesta
    migración 040, no aplicada). Ancla: oos_sharpe del baseline_mean
    DESPLEGADO del mismo (ticker, granularity, horizon). baseline_mean
    queda excluido (None en su propia fila). No es un veredicto: solo el
    delta y su signo, sin umbral inventado.
    """

    def _row(self, model_name, ticker="SPY", granularity="daily", horizon=1, oos_sharpe=None):
        return {
            "id": hash((model_name, ticker, granularity, horizon)) % 10_000,
            "ticker": ticker, "model_name": model_name,
            "granularity": granularity, "horizon": horizon,
            "oos_sharpe": oos_sharpe,
        }

    def test_model_beating_baseline(self):
        from scripts.compute_degeneration_flags import _compute_vs_baseline

        results = [
            self._row("baseline_mean", oos_sharpe=0.5),
            self._row("xgboost", oos_sharpe=0.8),
        ]
        _compute_vs_baseline(results)

        xgb = results[1]
        assert xgb["vs_baseline_sharpe_delta"] == pytest.approx(0.3)
        assert xgb["beats_baseline"] is True

    def test_model_below_baseline(self):
        from scripts.compute_degeneration_flags import _compute_vs_baseline

        results = [
            self._row("baseline_mean", oos_sharpe=0.5),
            self._row("ridge", oos_sharpe=0.2),
        ]
        _compute_vs_baseline(results)

        ridge = results[1]
        assert ridge["vs_baseline_sharpe_delta"] == pytest.approx(-0.3)
        assert ridge["beats_baseline"] is False

    def test_baseline_mean_row_excluded(self):
        from scripts.compute_degeneration_flags import _compute_vs_baseline

        results = [self._row("baseline_mean", oos_sharpe=0.5)]
        _compute_vs_baseline(results)

        assert results[0]["vs_baseline_sharpe_delta"] is None
        assert results[0]["beats_baseline"] is None

    def test_missing_model_oos_sharpe_yields_none(self):
        from scripts.compute_degeneration_flags import _compute_vs_baseline

        results = [
            self._row("baseline_mean", oos_sharpe=0.5),
            self._row("lstm", oos_sharpe=None),
        ]
        _compute_vs_baseline(results)

        assert results[1]["vs_baseline_sharpe_delta"] is None
        assert results[1]["beats_baseline"] is None

    def test_missing_baseline_falls_back_to_zero_anchor(self):
        """Si no hay baseline_mean para el slot, el ancla de respaldo es oos_sharpe=0."""
        from scripts.compute_degeneration_flags import _compute_vs_baseline

        results = [self._row("xgboost", oos_sharpe=0.3)]
        _compute_vs_baseline(results)

        assert results[0]["vs_baseline_sharpe_delta"] == pytest.approx(0.3)
        assert results[0]["beats_baseline"] is True

    def test_different_slots_use_their_own_baseline(self):
        """El ancla es POR SLOT — no se mezcla el baseline de daily/h=1 con el de weekly/h=1."""
        from scripts.compute_degeneration_flags import _compute_vs_baseline

        results = [
            self._row("baseline_mean", granularity="daily", horizon=1, oos_sharpe=0.5),
            self._row("baseline_mean", granularity="weekly", horizon=1, oos_sharpe=-0.2),
            self._row("ridge", granularity="daily", horizon=1, oos_sharpe=0.6),
            self._row("ridge", granularity="weekly", horizon=1, oos_sharpe=0.6),
        ]
        _compute_vs_baseline(results)

        daily_ridge = next(r for r in results if r["model_name"] == "ridge" and r["granularity"] == "daily")
        weekly_ridge = next(r for r in results if r["model_name"] == "ridge" and r["granularity"] == "weekly")

        assert daily_ridge["vs_baseline_sharpe_delta"] == pytest.approx(0.1)
        assert weekly_ridge["vs_baseline_sharpe_delta"] == pytest.approx(0.8)

    def test_columns_exist_check_runs_against_real_db(self):
        """_vs_baseline_columns_exist no revienta contra un Postgres real (migración 040 no aplicada -> False)."""
        import os

        from sqlalchemy import create_engine, text as sql_text

        db_url = os.environ.get("DATABASE_URL", "postgresql:///market_data")
        try:
            engine = create_engine(db_url, pool_pre_ping=True)
            with engine.connect() as probe:
                probe.execute(sql_text("SELECT 1"))
        except Exception as exc:
            pytest.skip(f"No se puede conectar a la BD de test: {exc}")

        from scripts.compute_degeneration_flags import _vs_baseline_columns_exist

        result = _vs_baseline_columns_exist(engine)
        assert isinstance(result, bool)
        engine.dispose()

