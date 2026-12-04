# STAIR web audit agent

A Python agent that uses the Anthropic API to audit [stair-tfg.me](https://stair-tfg.me) for SEO, accessibility, security headers, internal routes and legal pages, and returns a prioritised backlog. It only diagnoses: it changes nothing on the site, and fixes are reviewed and made separately. It is designed to run on a weekly schedule via cron with a 7-day guard and a 2-attempts-per-day limit; **it is currently paused**.

## Design principle: Python measures, the LLM judges

The facts about the site are collected by deterministic Python code: status codes, redirect chains, tags, accessibility counters and headers, before and after JavaScript rendering. The model receives that evidence bundle, with no web access, and only interprets and prioritises it.

Each finding must cite evidence IDs (`P04`, `R01`, `H1`). When the report is generated, Python resolves every ID against the bundle and prints the measured values next to the finding. An ID that does not exist is marked `EVIDENCIA INEXISTENTE`.

Where the principle stops:

- The ID check happens at report time. An unknown ID is flagged in the report; it does not trigger a retry.
- It checks that the evidence exists, not that it supports the claim.
- `score` (`impact × confidence / effort`) is calculated by the model as the prompt instructs. Python sorts by it but does not recompute it.

## Pipeline

```mermaid
flowchart LR
    cron([cron trigger<br/>currently paused]) --> lock{flock<br/>free?}
    lock -- no --> quiet([exit silently])
    lock -- yes --> freq{last completed run<br/>7+ days ago?}
    freq -- no --> skip([exit])
    freq -- yes --> cap{fewer than 2 audit<br/>attempts today, UTC?}
    cap -- no --> skip
    cap -- yes --> collect[collect<br/>discover via sitemap, fetch,<br/>parse, render with Playwright]
    collect --> bundle[/bundle.json/]
    bundle --> pages{at least<br/>5 pages?}
    pages -- no --> abort([abort before the API call<br/>and send an alert])
    pages -- yes --> audit[audit<br/>Claude, forced tool<br/>emitir_backlog]
    audit --> valid{response<br/>valid?}
    valid -- "no, attempts left:<br/>retry with correccion block" --> audit
    valid -- yes --> findings[/findings.json/]
    valid -- "no, 3rd failure:<br/>validacion_fallida" --> findings
    findings --> report[/report.md<br/>evidence IDs resolved/]
    report --> usable{this run<br/>valid?}
    usable -- yes --> diff[/diff.md against last valid run<br/>NEW, RESOLVED, PERSISTENT/]
    usable -- no --> notify[Telegram summary and<br/>healthchecks.io ping]
    diff --> notify
```

Notes on the diagram:

- `--force` skips the 7-day guard and the daily limit. The attempt is still recorded.
- The attempt is recorded **before** the API is called, so a crash cannot bypass the daily limit. One attempt is one `audit` invocation, which can send up to 3 API requests.
- There is no diff on the first run, or when no earlier valid run exists.
- healthchecks.io also receives `/start` when a cycle begins and `/fail` when a step fails or too few pages are collected. Pings are skipped if no URL is configured.
- If `collect`, `audit`, `report` or `diff` exits with an error, the script sends an alert and exits with code 1 without marking the run as completed.
- Discovery uses `sitemap.xml` (up to 40 pages) and falls back to a same-domain crawl. A fixed list of routes is also probed (see [`config.yaml`](config.yaml)).

## Validation loop

The model is forced to call the `emitir_backlog` tool, but the tool's input schema is not strictly enforced, so every response is checked after it arrives. The strings the code matches are in Spanish, like the prompt: `OMITIDO`, `RETIRADO` and `RESUELTO` mean omitted, retired and resolved.

```mermaid
flowchart TD
    req[API request<br/>system prompt, product context,<br/>previous valid audit, evidence] --> toolu{tool call<br/>present?}
    toolu -- no --> reject
    toolu -- yes --> shape{shape matches schema?<br/>types, required fields, enums}
    shape -- "no, or the check raises" --> reject
    shape -- yes --> content{content checks pass?}
    content -- no --> reject[reject: save the raw response<br/>as respuesta_intento_N.json]
    content -- yes --> ok[/findings.json/]
    reject --> left{fewer than 3<br/>attempts so far?}
    left -- yes --> fix[add a correccion block<br/>listing the reasons]
    fix --> req
    left -- no --> failed[/findings.json with<br/>validacion_fallida = true/]
    failed --> banner[report.md starts with<br/>VALIDACION FALLIDA<br/>no diff, never used as reference]
```

**Content checks.** A response is rejected if:

- any finding has an empty or `N/A` task (`tarea`) or acceptance criterion (`criterio_aceptacion`);
- any finding's problem text starts with `OMITIDO`, `RETIRADO` or `RESUELTO` instead of the finding being left out;
- the summary (`resumen`) is missing or empty;
- the number of findings fell by more than a third compared with the previous valid run.

If the third attempt also has the wrong shape, only the well-formed findings are kept in `findings.json`. A `validacion_fallida` run still completes the cycle: it counts for the 7-day guard, and the Telegram message carries a validation warning.

## Safeguards

"Automated test" refers to [`tests/`](tests/): 12 tests that use a fake API client or fixture files and need no network. All 12 passed on 2026-11-26. "Real runs" refers to the author's saved runs and logs, which are not published.

| Safeguard | What it prevents | Automated test | In real runs |
|---|---|---|---|
| Retry on invalid response | Publishing a backlog with empty tasks or no summary | `test_audit_shape.py` (malformed shapes and exceptions) | Triggered 4 times; all 4 passed on the 2nd attempt |
| `validacion_fallida` after 3 failures | A bad response passing as a normal one | `test_audit_shape.py` | The 3-failure branch has never triggered in production |
| Invalid runs excluded as reference | A truncated backlog showing false "resolved" findings | `test_diff_invalid_runs.py`, `test_audit_previous_findings.py` | Not exercised in production |
| Evidence ID resolution | Invented evidence going unnoticed | None | No saved report contains `EVIDENCIA INEXISTENTE` |
| Soft-404 detector (generic: wrong content type for the extension, or a body nearly identical to the home page) | A `200` fallback page counting as an existing route | None | Flagged pages in saved runs, including `/robots.txt` and `/sitemap.xml` before they existed |
| Render stability retries | Measuring a page before it finishes loading | None | Some saved runs needed 2 or 3 attempts; none ended unstable |
| Diff computed in code | Asking the model what is new or resolved | `test_diff_invalid_runs.py` covers the handling of invalid runs | Used in real runs; see the false regression under Limits |
| 5-page minimum | Paying to audit a site that is down or blocking the collector | None | Triggered in real runs |
| Daily attempt limit | Repeated billed requests when something keeps failing | None | Not exercised in production |
| Undelivered notifications are logged and make the script exit 1 | Silent monitoring failures | None | Undelivered notices appear in the logs; the final exit 1 after an otherwise completed cycle has not been observed |

## Results so far

The agent's own later runs verified these fixes after they were deployed:

| Fix | What the evidence showed | Verified in run of |
|---|---|---|
| Sitemap and robots.txt | Both probes were soft-404s on 2026-07-30 and real files from 2026-07-31; the sitemap finding was then marked resolved | 2026-08-01 |
| Legal pages | The three routes went from `404` to `200` | 2026-08-01 |
| Canonical, Open Graph and home `h1` | Canonical and `og:title` present on all rendered pages; `h1` on all three home pages | 2026-08-02 |
| `og:image` on all pages | Missing on 24 pages, then on none of the rendered pages | 2026-08-15 |

**Cost:** about 5–20 cents per audit (author's estimate from API billing; token usage is not yet logged). The model is set in [`audit.py`](audit.py).

## Sample output

Full files from the run of 2026-09-29: [report.md](examples/sample-run/report.md) · [findings.json](examples/sample-run/findings.json) · [diff.md](examples/sample-run/diff.md). The evidence bundle is not included; the report shows the measured values for each cited ID. This run predates the latest changes to response-shape checking, invalid-run handling and the daily limit.

The prompt is in Spanish, so the output is too. Top 3 findings by score, with the problem text quoted verbatim:

> ### LINK-01 — 307 innecesarios en rutas sin locale que no existen antes de resolver a 404
> **Score:** 1.6 (impacto=2, esfuerzo=1, confianza=0.8)
>
> **Problema:** Las rutas raíz /precios, /docs, /contacto pasan por un 307 de i18n antes de devolver 404 final, confirmando que esas secciones no existen. Es un salto de red extra sin beneficio en rutas que no están planificadas.

*Unplanned routes such as `/precios` take an extra i18n redirect before returning 404.*

> ### A11Y-01 — Controles sin nombre accesible en /predecir, en los tres locales
> **Score:** 1.35 (impacto=3, esfuerzo=2, confianza=0.9)
>
> **Problema:** La página /predecir mantiene controls_missing_name: 3 sobre 41-42 controles, en crudo y renderizado, en es (P04), gl (P15) y en (P26). Impide operar el formulario de predicción a usuarios de lector de pantalla en cualquier idioma. Persiste igual que en la auditoría anterior.

*Three controls on the prediction page have no accessible name, in all three languages.*

> ### SEC-01 — Ausencia de CSP y X-Frame-Options en la portada
> **Score:** 1.35 (impacto=3, esfuerzo=2, confianza=0.9)
>
> **Problema:** Las cabeceras de la home siguen sin Content-Security-Policy ni X-Frame-Options (ambos null), aunque sí existe HSTS. Relevante por el login/JWT del producto.

*The home page sends HSTS but no Content-Security-Policy or X-Frame-Options.*

## Limits and lessons

- **Output is not deterministic**, even on identical evidence.
- **False regression from ID reuse.** On 2026-09-05 the diff flagged `OBS-01` (Core Web Vitals not measured) as a regression. The `OBS-01` resolved earlier was a different problem (missing rendered content on one page). [`diff.py`](diff.py) matches on category and ID first, then on title similarity, and the model had reused the ID. The comparison is deterministic, but its inputs come from the model.
- **No external-link checking.** External links are counted, never requested. Internal coverage is limited to the discovered pages and the probed routes.
- **Only 3 security headers, from the home page only:** `Content-Security-Policy`, `Strict-Transport-Security` and `X-Frame-Options`.
- **Blind spot:** the collector reads HTML, not `Link` HTTP headers.
- **A counter needs its denominator.** "0 controls without a name" out of 0 controls means "not checked", not "all fine". The prompt says so explicitly.
- **`required` in a tool's input schema is not strictly enforced.** Validate after the response.

## How to run

Run these from this `agent/` directory. `run_audit.sh` relies on Linux tools (`flock`, GNU `stat`).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/playwright install chromium
cp .env.example .env          # set ANTHROPIC_API_KEY
```

Run the steps one at a time. `collect` prints the path of the new run directory.

```bash
.venv/bin/python cli.py collect                      # no API call
.venv/bin/python cli.py audit runs/<run> --dry-run   # estimate input size, no API call
.venv/bin/python cli.py audit runs/<run>             # billed API call
.venv/bin/python cli.py report runs/<run>
.venv/bin/python cli.py diff runs/<newer> runs/<older>
```

Tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

### Full cycle with `run_audit.sh`

The two sets of credentials live in two different files:

| Variable | Read from | Required |
|---|---|---|
| `ANTHROPIC_API_KEY` | `agent/.env` (or the environment) | Yes, for `audit` |
| `TELEGRAM_BOT_TOKEN` | repository-root `.env` (or the environment) | Yes |
| `TELEGRAM_CHAT_ID` | repository-root `.env` (or the environment) | Yes |
| `AUDIT_HEALTHCHECK_URL` | repository-root `.env` (or the environment) | No |

The script does not read these last three from `agent/.env`. The repository-root `.env` file **must exist**, even if you export the variables; otherwise the script exits. [`../env.example`](../env.example) lists the three names.

```bash
./run_audit.sh            # respects the 7-day guard and the daily limit
./run_audit.sh --force    # skips both
```

For cron, trigger the script hourly and let the guards decide when to run:

```cron
0 * * * * /path/to/repo/agent/run_audit.sh >/dev/null 2>&1
```

The script writes its own log to `logs/audit.log`. A cron entry that fires only once a week, like the example in the script's header comment, is not recommended: the guard counts whole days since the previous run **finished**, so a trigger exactly one week later counts 6 days and is skipped.

To audit a different site, change `base_url`, `user_agent` and `routes_to_probe` in `config.yaml`, and rewrite `context.md`.

## Layout

| Path | Purpose |
|---|---|
| `cli.py` | Command line entry point: `collect`, `audit`, `report`, `diff` |
| `run_audit.sh` | Full cycle with guards, notifications and healthchecks |
| `collect/discover.py` | Finds pages from the sitemap, or by crawling |
| `collect/fetch.py` | HTTP client and soft-404 detector |
| `collect/parse.py` | Extracts SEO, content and accessibility signals from HTML |
| `collect/render.py` | Renders pages with Playwright and checks stability |
| `bundle.py` | Assembles the evidence bundle |
| `audit.py` | Calls the model, validates the response and retries |
| `schema.py` | Input schema of the `emitir_backlog` tool |
| `report.py` | Builds `report.md` and resolves evidence IDs |
| `diff.py` | Compares two runs and detects regressions |
| `config.yaml` | Target site, limits and probed routes |
| `context.md` | Product context sent to the model |
| `prompts/system.md` | System prompt: evidence rules and scoring rubric |
| `requirements.txt` | Python dependencies (versions not pinned) |
| `.env.example` | Environment variable names |
| `tests/` | The 12 offline tests |
| `examples/sample-run/` | Sample output from one run |
