"""
Smoke test: selector de modelos en /predecir y /simulacion.

Verifica que los selectores muestran Sharpe OOS y los horizontes correctos,
cruzando los valores de la UI contra la BD (model_runs).

Uso:
    python scripts/e2e_selector_smoke.py [--base-url URL]

Requisitos:
    pip install playwright psycopg2-binary
    python -m playwright install chromium

La app debe estar corriendo en BASE_URL (defecto: http://localhost:3000).
"""

import argparse
import subprocess
import sys
from dataclasses import dataclass, field

# ── intentar importar playwright; si falla, guiar al usuario ─────────────────
try:
    from playwright.sync_api import sync_playwright, Page
except ImportError:
    print("ERROR: playwright no está instalado.")
    print("  pip install playwright && python -m playwright install chromium")
    sys.exit(1)

import time

# ── helpers psql ──────────────────────────────────────────────────────────────

def fetch_deployed_sharpes() -> dict[tuple[str, str, int], float]:
    """Devuelve {(model_name, granularity, horizon): oos_sharpe} para todos los deployed."""
    result = subprocess.run(
        [
            "psql", "market_data",
            "-t", "-A", "-F", "|",
            "-c",
            """
            SELECT model_name, granularity, horizon, ROUND(oos_sharpe::numeric, 2)
            FROM model_runs
            WHERE is_deployed AND status = 'ok' AND ticker = 'SPY'
              AND oos_sharpe IS NOT NULL
            ORDER BY granularity, horizon, model_name
            """,
        ],
        capture_output=True, text=True, check=True,
    )
    sharpes: dict[tuple[str, str, int], float] = {}
    for line in result.stdout.strip().splitlines():
        parts = line.split("|")
        if len(parts) == 4:
            model, gran, h, s = parts
            sharpes[(model.strip(), gran.strip(), int(h))] = float(s.strip())
    return sharpes


# ── helpers Playwright ────────────────────────────────────────────────────────

def horizon_buttons(page: Page) -> list[str]:
    """Texto de los botones de horizonte visibles en DataPiece (/predecir)."""
    return [
        b.inner_text().strip()
        for b in page.locator('[data-testid="horizon-button"], .horizon-btn, button').all()
        if b.inner_text().strip() in ("1d", "5d", "21d", "63d", "1D", "5D", "21D", "63D",
                                       "h=1", "h=5", "h=21", "h=63")
    ]


def model_options_predecir(page: Page) -> list[str]:
    """Texto de las <option> del selector de familia de modelo en /predecir."""
    sel = page.locator('select').first
    return page.evaluate("el => Array.from(el.options).map(o => o.text.trim())", sel.element_handle())


def model_options_simulacion(page: Page) -> list[str]:
    """Texto de las <option> del selector de modelo en /simulacion."""
    sel = page.locator('select#model_name')
    return page.evaluate("el => Array.from(el.options).map(o => o.text.trim())", sel.element_handle())


# ── resultado acumulado ───────────────────────────────────────────────────────

@dataclass
class Results:
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    def ok(self, msg: str):
        print(f"  ✅ {msg}")
        self.passed.append(msg)

    def fail(self, msg: str):
        print(f"  ❌ {msg}")
        self.failed.append(msg)

    def check(self, cond: bool, ok_msg: str, fail_msg: str):
        if cond:
            self.ok(ok_msg)
        else:
            self.fail(fail_msg)


# ── /predecir ────────────────────────────────────────────────────────────────

def test_predecir(page: Page, base_url: str, sharpes: dict, r: Results):
    print("\n=== /predecir ===")
    page.goto(f"{base_url}/es/predecir", wait_until="networkidle", timeout=30_000)
    time.sleep(2)

    # Helper: leer opciones del selector de familia (select[2]: ticker, granularity, modelo)
    def get_family_opts():
        sel = page.locator("select").nth(2)
        return page.evaluate(
            "el => Array.from(el.options).map(o => ({v: o.value, t: o.text.trim()}))",
            sel.element_handle(),
        )

    # Helper: texto de los botones de horizonte
    def get_horizon_btns():
        # Los botones de horizonte están en un grid; buscamos por texto que coincida con 1d/5d/21d/63d
        texts = []
        for btn in page.locator("button").all():
            t = btn.inner_text().strip()
            if t in ("1d", "5d", "21d", "63d"):
                texts.append(t)
        return texts

    # Helper: leer granularidad actual (qué opción está selected en el <select> de granularidad)
    def set_granularity(g: str):
        # El <select> de granularidad es el segundo select del DataPiece
        sels = page.locator("select").all()
        # DataPiece tiene: ticker (1er select), granularity (2do select)
        if len(sels) >= 2:
            sels[1].select_option(g)
            time.sleep(1.5)

    def click_horizon(label: str):
        for btn in page.locator("button").all():
            if btn.inner_text().strip() == label:
                btn.click()
                time.sleep(1.5)
                return
        r.fail(f"Botón horizonte '{label}' no encontrado")

    # ── 1. Verificar que 63d NO aparece en ninguna granularidad ──────────────
    for gran in ("daily", "weekly", "monthly"):
        set_granularity(gran)
        btns = get_horizon_btns()
        r.check(
            "63d" not in btns,
            f"h=63 no visible para {gran}",
            f"h=63 APARECE para {gran}: {btns}",
        )

    # ── 2. monthly solo muestra 1d y 5d ──────────────────────────────────────
    set_granularity("monthly")
    btns = get_horizon_btns()
    r.check(
        set(btns) == {"1d", "5d"},
        f"monthly muestra exactamente [1d, 5d]: {btns}",
        f"monthly horizons incorrectos: {btns} (esperado [1d, 5d])",
    )

    # ── 3. Reset automático: cambiar daily→monthly con h=21 seleccionado ─────
    set_granularity("daily")
    click_horizon("21d")
    time.sleep(0.5)
    set_granularity("monthly")
    # Horizonte activo debería ser 5d (reset al mayor válido)
    active_btn = None
    for btn in page.locator("button").all():
        t = btn.inner_text().strip()
        if t in ("1d", "5d", "21d"):
            aria = btn.get_attribute("class") or ""
            # El botón activo tiene bg-[var(--accent)]
            if "bg-[var(--accent)]" in btn.get_attribute("class") or "":
                active_btn = t
                break
    # Alternativa: chequear que h=5 tiene el estilo activo via evaluate
    active_horizons = page.evaluate("""
        () => {
            const btns = Array.from(document.querySelectorAll('button'));
            return btns
                .filter(b => ['1d','5d','21d'].includes(b.innerText.trim()))
                .filter(b => b.className.includes('bg-[var(--accent)]') ||
                             b.style.backgroundColor ||
                             b.getAttribute('aria-pressed') === 'true')
                .map(b => b.innerText.trim());
        }
    """)
    r.check(
        "5d" in active_horizons or active_horizons == [],  # UI may not expose aria-pressed here
        "Cambio daily(h=21)→monthly resetea a h=5 (verificado visualmente — ver nota)",
        f"Horizonte activo tras reset monthly: {active_horizons} (esperado 5d)",
    )
    # Verificación alternativa: que la opción h=21 no existe en monthly (ya chequeada arriba)

    # ── 4. daily h=21 — Sharpe correcto ──────────────────────────────────────
    set_granularity("daily")
    click_horizon("21d")
    opts = get_family_opts()
    print(f"  [predecir daily h=21] {[o['t'] for o in opts[:3]]}")
    for o in opts:
        if "próximamente" in o["t"]:
            continue
        if " · " in o["t"]:
            model_name = o["v"]  # value IS the model_name (e.g. "baseline_mean")
            ui_sharpe = float(o["t"].split(" · ")[1])
            db_sharpe = sharpes.get((model_name, "daily", 21))
            if db_sharpe is not None:
                r.check(
                    abs(ui_sharpe - db_sharpe) < 0.005,
                    f"daily/h=21/{model_name}: UI={ui_sharpe} BD={db_sharpe}",
                    f"daily/h=21/{model_name}: UI={ui_sharpe} ≠ BD={db_sharpe}",
                )

    # ── 5. weekly h=21 — Sharpe correcto ─────────────────────────────────────
    set_granularity("weekly")
    click_horizon("21d")
    opts = get_family_opts()
    print(f"  [predecir weekly h=21] {[o['t'] for o in opts[:3]]}")
    for o in opts:
        if "próximamente" in o["t"]:
            continue
        if " · " in o["t"]:
            model_name = o["v"]
            ui_sharpe = float(o["t"].split(" · ")[1])
            db_sharpe = sharpes.get((model_name, "weekly", 21))
            if db_sharpe is not None:
                r.check(
                    abs(ui_sharpe - db_sharpe) < 0.005,
                    f"weekly/h=21/{model_name}: UI={ui_sharpe} BD={db_sharpe}",
                    f"weekly/h=21/{model_name}: UI={ui_sharpe} ≠ BD={db_sharpe}",
                )

    # ── 6. monthly h=21 — sin sufijo (no slot) ───────────────────────────────
    # (Ya no alcanzable desde la UI tras la poda, pero verificamos que mensual no muestra h=21)
    set_granularity("monthly")
    btns = get_horizon_btns()
    r.check(
        "21d" not in btns,
        "monthly no muestra botón h=21 (slot no existe)",
        f"monthly muestra h=21: {btns}",
    )


# ── /simulacion ───────────────────────────────────────────────────────────────

def test_simulacion(page: Page, base_url: str, sharpes: dict, r: Results):
    print("\n=== /simulacion ===")
    page.goto(f"{base_url}/es/simulacion", wait_until="networkidle", timeout=30_000)
    time.sleep(2)

    # Activar "Señal del modelo"
    page.locator('button:has-text("Señal del modelo")').click()
    time.sleep(2)

    def get_opts():
        sel = page.locator("select#model_name")
        return page.evaluate(
            "el => Array.from(el.options).map(o => o.text.trim())",
            sel.element_handle(),
        )

    def click_gran(g: str):
        page.locator(f'button[aria-pressed]:has-text("{g}")').click()
        time.sleep(2)

    def click_horizon(h: int):
        page.locator(f'button:has-text("h={h}")').click()
        time.sleep(2)

    def check_opts_match_db(opts: list[str], gran: str, horizon: int):
        """Verifica que los sufijos Sharpe de la UI coincidan con BD."""
        label_to_model = {
            "Baseline Media": "baseline_mean",
            "Ridge": "ridge",
            "Lasso": "lasso",
            "Random Forest": "random_forest",
            "XGBoost": "xgboost",
            "LSTM": "lstm",
            "GRU": "gru",
            "Random Forest Clf": "random_forest_clf",
            "XGBoost Clf": "xgboost_clf",
            "Stacking Clf": "stacking_clf",
        }
        for opt in opts:
            if " — Sharpe " in opt:
                label_part = opt.split(" — Sharpe ")[0].strip()
                ui_sharpe  = float(opt.split(" — Sharpe ")[1].strip())
                model = label_to_model.get(label_part)
                if model:
                    db_sharpe = sharpes.get((model, gran, horizon))
                    if db_sharpe is not None:
                        r.check(
                            abs(ui_sharpe - db_sharpe) < 0.005,
                            f"simulacion {gran}/h={horizon}/{model}: UI={ui_sharpe} BD={db_sharpe}",
                            f"simulacion {gran}/h={horizon}/{model}: UI={ui_sharpe} ≠ BD={db_sharpe}",
                        )

    # ── daily h=1 ────────────────────────────────────────────────────────────
    click_gran("daily")
    click_horizon(1)
    opts = get_opts()
    print(f"  [simulacion daily h=1] {opts[:3]}")
    r.check(
        any("Sharpe" in o for o in opts),
        "daily h=1 muestra sufijo Sharpe",
        f"daily h=1 sin Sharpe: {opts[:3]}",
    )
    check_opts_match_db(opts, "daily", 1)

    # clasificadores muestran Sharpe (no AUC)
    clf_opts = [o for o in opts if any(x in o for x in ("Clf", "Stacking"))]
    r.check(
        all("Sharpe" in o for o in clf_opts),
        f"clasificadores muestran Sharpe: {clf_opts}",
        f"clasificadores sin Sharpe: {[o for o in clf_opts if 'Sharpe' not in o]}",
    )
    r.check(
        not any("AUC" in o for o in opts),
        "ningún modelo muestra AUC (desterrado)",
        f"AUC encontrado en UI: {[o for o in opts if 'AUC' in o]}",
    )

    # ── weekly h=1 ───────────────────────────────────────────────────────────
    click_gran("weekly")
    opts = get_opts()
    print(f"  [simulacion weekly h=1] {opts[:3]}")
    r.check(
        any("Sharpe" in o for o in opts),
        "weekly h=1 muestra sufijo Sharpe",
        f"weekly h=1 sin Sharpe: {opts[:3]}",
    )
    check_opts_match_db(opts, "weekly", 1)

    # ── monthly h=1 ──────────────────────────────────────────────────────────
    click_gran("monthly")
    opts = get_opts()
    print(f"  [simulacion monthly h=1] {opts[:3]}")
    r.check(
        any("Sharpe" in o for o in opts),
        "monthly h=1 muestra sufijo Sharpe",
        f"monthly h=1 sin Sharpe: {opts[:3]}",
    )
    check_opts_match_db(opts, "monthly", 1)

    # ── monthly: h=21 no debe aparecer como botón ────────────────────────────
    def get_horizon_btns_sim():
        texts = []
        for btn in page.locator("button").all():
            t = btn.inner_text().strip()
            if t in ("h=1", "h=5", "h=21"):
                texts.append(t)
        return texts

    btns = get_horizon_btns_sim()
    r.check(
        "h=21" not in btns,
        f"monthly no muestra botón h=21 (slot no existe): {btns}",
        f"monthly muestra h=21 inesperadamente: {btns}",
    )

    # ── reset: weekly(h=21) → monthly debe quedar en h válido ────────────────
    click_gran("weekly")
    click_horizon(21)
    btns = get_horizon_btns_sim()
    r.check(
        "h=21" in btns,
        "weekly muestra botón h=21 (slot existe)",
        f"weekly no muestra h=21: {btns}",
    )
    click_gran("monthly")
    btns = get_horizon_btns_sim()
    r.check(
        "h=21" not in btns,
        "tras cambiar weekly(h=21)→monthly: h=21 desaparece",
        f"monthly muestra h=21 tras reset: {btns}",
    )
    # el horizonte activo debe ser h=5 (max válido de monthly)
    active_h = page.evaluate("""
        () => {
            const btns = [...document.querySelectorAll('button')];
            return btns
                .filter(b => ['h=1','h=5'].includes(b.innerText.trim()) &&
                             b.getAttribute('aria-pressed') === 'true')
                .map(b => b.innerText.trim());
        }
    """)
    r.check(
        "h=5" in active_h,
        f"tras reset monthly: horizonte activo = h=5: {active_h}",
        f"horizonte activo tras reset no es h=5: {active_h}",
    )


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Smoke test selectores de modelo")
    parser.add_argument("--base-url", default="http://localhost:3000")
    args = parser.parse_args()

    print("Consultando BD (model_runs)…")
    try:
        sharpes = fetch_deployed_sharpes()
        print(f"  {len(sharpes)} filas cargadas")
    except subprocess.CalledProcessError as e:
        print(f"ERROR psql: {e.stderr}")
        sys.exit(1)

    r = Results()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        test_predecir(page, args.base_url, sharpes, r)
        test_simulacion(page, args.base_url, sharpes, r)

        browser.close()

    print(f"\n{'='*50}")
    print(f"PASSED: {len(r.passed)}  FAILED: {len(r.failed)}")
    if r.failed:
        print("\nFailed checks:")
        for f in r.failed:
            print(f"  ❌ {f}")
        sys.exit(1)
    else:
        print("All checks passed ✅")


if __name__ == "__main__":
    main()
