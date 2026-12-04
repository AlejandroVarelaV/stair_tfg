"""
scripts/diagnostics/measure_optuna_trial_rss.py

Medicion NO destructiva del pico de RSS de un trial de Optuna para
random_forest y xgboost, usando study en memoria (sin RDBStorage/Postgres)
y sin persistir ningun resultado en model_runs.

Ejecutar cada modelo en un proceso *separado* via /usr/bin/time -v para
obtener "Maximum resident set size" limpio (sin arrastrar el RSS del otro
modelo dentro del mismo proceso).

Uso:
    /usr/bin/time -v python scripts/diagnostics/measure_optuna_trial_rss.py random_forest
    /usr/bin/time -v python scripts/diagnostics/measure_optuna_trial_rss.py xgboost
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from data_pipeline.ml.optuna_objectives import get_objective
from data_pipeline.ml.ml_contract import load_feature_matrix
from data_pipeline.ml.metrics_sharpe import _ANNUALIZATION_BY_GRANULARITY

DB_URL = os.getenv("DATABASE_URL", "postgresql:///market_data")
GRANULARITY = "daily"
HORIZON = 5
N_TRIALS = 3


def main(model_name: str) -> None:
    print(f"[measure] Cargando matriz de features (SPY, {GRANULARITY}, h={HORIZON})...", flush=True)
    X, y, _dates = load_feature_matrix(
        db_url=DB_URL, ticker="SPY", granularity=GRANULARITY, horizon=HORIZON,
    )
    print(f"[measure] X.shape={X.shape}, y.shape={y.shape}", flush=True)

    objective_fn = get_objective(model_name)

    # Study EN MEMORIA (storage=None -> InMemoryStorage). No toca Postgres/optuna_studies.
    study = optuna.create_study(direction="maximize")

    trial_times = []
    t_prev = time.monotonic()

    def _cb(study, trial):
        nonlocal t_prev
        now = time.monotonic()
        trial_times.append(now - t_prev)
        t_prev = now

    t0 = time.monotonic()
    study.optimize(
        lambda trial: objective_fn(trial, X, y, HORIZON, _ANNUALIZATION_BY_GRANULARITY[GRANULARITY]),
        n_trials=N_TRIALS,
        callbacks=[_cb],
        show_progress_bar=False,
    )
    total = time.monotonic() - t0

    print(f"[measure] model={model_name} n_trials={N_TRIALS} total_sec={total:.1f}", flush=True)
    print(f"[measure] tiempos por trial (sec): {[round(t,1) for t in trial_times]}", flush=True)
    print(f"[measure] best_value={study.best_value if study.best_trial else None}", flush=True)
    print("[measure] Descartando study y modelos (no se persiste nada).", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("random_forest", "xgboost"):
        print("Uso: python measure_optuna_trial_rss.py <random_forest|xgboost>")
        sys.exit(1)
    main(sys.argv[1])
