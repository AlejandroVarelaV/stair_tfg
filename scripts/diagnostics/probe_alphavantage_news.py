# DIAGNOSTIC ONLY — do not run in production
"""
scripts/diagnostics/probe_alphavantage_news.py
==============================================
Script desechable de diagnóstico del pipeline de noticias AlphaVantage.

Objetivo: verificar empíricamente las capacidades del plan actual de
AlphaVantage (clave ALPHAVANTAGE_API_KEY) frente a tres escenarios:

  Test 1 — Llamada mínima sin restricciones temporales (¿funciona la key?)
  Test 2 — Llamada con time_from/time_to en rango histórico (¿soporta el plan?)
  Test 3 — Volumen máximo con sort=LATEST, sin filtro temporal

Los resultados se imprimen en stdout y se escriben en
scripts/diagnostics/probe_results.json para referencia en el informe.

Uso:
    python scripts/diagnostics/probe_alphavantage_news.py

Requisitos:
    - Variable de entorno ALPHAVANTAGE_API_KEY (o .env en raíz del repo).
    - pip install requests python-dotenv
"""

import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import requests

# ── Cargar .env si existe ──────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass  # python-dotenv opcional

AV_URL   = "https://www.alphavantage.co/query"
API_KEY  = os.environ.get("ALPHAVANTAGE_API_KEY", "")
RESULTS  = {}

if not API_KEY:
    print("ERROR: ALPHAVANTAGE_API_KEY no está definida.", file=sys.stderr)
    sys.exit(1)

print(f"API Key detectada: {API_KEY[:4]}...{API_KEY[-4:]}")
print("=" * 60)


def call_av(params: dict, label: str) -> dict:
    """Realiza una llamada a AV, imprime resumen y devuelve la respuesta."""
    print(f"\n[{label}] Enviando: {json.dumps({k: v for k, v in params.items() if k != 'apikey'}, indent=2)}")
    try:
        r = requests.get(AV_URL, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
    except requests.RequestException as exc:
        print(f"  ERROR HTTP: {exc}")
        return {"error": str(exc)}

    keys = list(data.keys())
    feed = data.get("feed", [])
    info = data.get("Information", "")
    note = data.get("Note", "")
    err  = data.get("Error Message", "")

    print(f"  Status HTTP : {r.status_code}")
    print(f"  Claves JSON : {keys}")
    print(f"  len(feed)   : {len(feed)}")

    if info:
        print(f"  Information : {info[:200]}")
    if note:
        print(f"  Note        : {note[:200]}")
    if err:
        print(f"  Error Msg   : {err[:200]}")

    if feed:
        sample = feed[0]
        tickers_in_sample = [ts.get("ticker") for ts in sample.get("ticker_sentiment", [])]
        print(f"  Primer art. : '{sample.get('title', '')[:80]}'")
        print(f"  Tickers     : {tickers_in_sample}")
        print(f"  Tiempo pub. : {sample.get('time_published', '')}")

    summary = {
        "http_status":  r.status_code,
        "keys":         keys,
        "feed_count":   len(feed),
        "Information":  info,
        "Note":         note,
        "Error":        err,
        "sample_article": feed[0] if feed else None,
    }
    return summary


# ── Test 1: llamada mínima sin restricciones temporales ────────────────────
print("\n" + "=" * 60)
print("TEST 1 — Llamada mínima: ¿funciona la API key?")
print("=" * 60)

params_t1 = {
    "function": "NEWS_SENTIMENT",
    "tickers":  "SPY",
    "apikey":   API_KEY,
    "limit":    50,
}
RESULTS["test1_minimal"] = call_av(params_t1, "Test1")
time.sleep(13)  # respeto rate limit free tier (5 req/min → 12 s entre llamadas)

# ── Test 2: con time_from/time_to histórico (¿soporta el plan?) ───────────
print("\n" + "=" * 60)
print("TEST 2 — Con time_from/time_to (¿permite el plan histórico?)")
print("=" * 60)

params_t2 = {
    "function":  "NEWS_SENTIMENT",
    "tickers":   "SPY",
    "apikey":    API_KEY,
    "time_from": "20240101T0000",
    "time_to":   "20240107T0000",
    "limit":     1000,
    "sort":      "LATEST",
}
RESULTS["test2_historical"] = call_av(params_t2, "Test2")
time.sleep(13)

# ── Test 3: volumen máximo últimos 30 días, sort=LATEST ───────────────────
print("\n" + "=" * 60)
print("TEST 3 — Volumen máximo últimos 30 días (sort=LATEST, sin time_from)")
print("=" * 60)

params_t3 = {
    "function": "NEWS_SENTIMENT",
    "tickers":  "SPY",
    "apikey":   API_KEY,
    "limit":    1000,
    "sort":     "LATEST",
}
RESULTS["test3_volume"] = call_av(params_t3, "Test3")

# ── Guardar resultados ─────────────────────────────────────────────────────
out_path = Path(__file__).parent / "probe_results.json"
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(RESULTS, fh, indent=2, default=str)

print(f"\n\nResultados guardados en: {out_path}")
print("\nRESUMEN FINAL:")
for k, v in RESULTS.items():
    feed_n = v.get("feed_count", "N/A")
    info   = "SI" if v.get("Information") else "no"
    note   = "SI" if v.get("Note") else "no"
    err    = "SI" if v.get("Error") else "no"
    print(f"  {k}: feed={feed_n}, Information={info}, Note={note}, Error={err}")
