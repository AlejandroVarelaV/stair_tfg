# Informe de auditoría

Se mantienen sin cambios los seis hallazgos ya reportados en la auditoría anterior: controles sin nombre accesible en /predecir (A11Y-01), 45 SVG sin etiqueta en /datos/SPY renderizado en los tres locales (A11Y-02), ausencia de CSP/X-Frame-Options en portada (SEC-01), saltos 307 en rutas no planificadas /precios, /docs y /contacto (LINK-01), json_ld_types genérico sin tipos específicos de contenido (SEO-04) y contenido sustantivo de /datos/SPY dependiente de hidratación (PERF-01). Se revisaron canonical, og_title, og_image, json_ld_types y h1 en content_rendered de todas las páginas: ningún campo aparece nulo o vacío salvo la ya reportada limitación de json_ld_types a tipos genéricos; las páginas de blog (P34-P39) exponen BlogPosting como tipo adicional, confirmando que el patrón es viable y solo falta extenderlo a datos/modelos/predecir/simulación. Persisten como puntos sin evidencia el contenido efectivo de robots.txt/sitemap.xml, la funcionalidad end-to-end de login/registro, el estado en producción de la cola de trabajos Prefect y los Core Web Vitals (OBS-01), sin cambios respecto a la auditoría anterior.

## LINK-01 — 307 innecesarios en rutas sin locale que no existen antes de resolver a 404

**Categoría:** LINK  
**Score:** 1.6 (impacto=2, esfuerzo=1, confianza=0.8)

**Problema:** Las rutas raíz /precios, /docs, /contacto pasan por un 307 de i18n antes de devolver 404 final, confirmando que esas secciones no existen. Es un salto de red extra sin beneficio en rutas que no están planificadas.

**Evidencias:**
- R01 → /precios devuelve 404 (status_chain=[307, 404]) lang='None' url_final=https://www.stair-tfg.me/gl/precios
- R02 → /docs devuelve 404 (status_chain=[307, 404]) lang='None' url_final=https://www.stair-tfg.me/gl/docs
- R04 → /contacto devuelve 404 (status_chain=[307, 404]) lang='None' url_final=https://www.stair-tfg.me/gl/contacto

**Tarea:** Definir si /precios y /contacto son necesarias como secciones del producto; si no están planificadas, documentar la decisión y no requiere acción técnica.

**Criterio de aceptación:** Se define explícitamente en el roadmap si /precios y /contacto son necesarias; si lo son, curl -I a /es/precios y /es/contacto devuelve 200.

## A11Y-01 — Controles sin nombre accesible en /predecir, en los tres locales

**Categoría:** A11Y  
**Score:** 1.35 (impacto=3, esfuerzo=2, confianza=0.9)

**Problema:** La página /predecir mantiene controls_missing_name: 3 sobre 41-42 controles, en crudo y renderizado, en es (P04), gl (P15) y en (P26). Impide operar el formulario de predicción a usuarios de lector de pantalla en cualquier idioma. Persiste igual que en la auditoría anterior.

**Evidencias:**
- P04 → https://www.stair-tfg.me/es/predecir devuelve 200 (status_chain=[200]) lang='es' título='Predecir — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/es/predecir og_title=Predecir og_image=https://www.stair-tfg.me/es/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=88/106 svg=17/17/0 controls=42/3
- P15 → https://www.stair-tfg.me/gl/predecir devuelve 200 (status_chain=[200]) lang='gl' título='Predicir — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/gl/predecir og_title=Predicir og_image=https://www.stair-tfg.me/gl/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=86/104 svg=17/17/0 controls=42/3
- P26 → https://www.stair-tfg.me/en/predecir devuelve 200 (status_chain=[200]) lang='en' título='Predict — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/en/predecir og_title=Predict og_image=https://www.stair-tfg.me/en/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=85/103 svg=17/17/0 controls=42/3

**Tarea:** Identificar los 3 controles sin nombre accesible en /predecir (probablemente selects/botones de familia de modelo) y añadirles aria-label o label asociado en los tres locales.

**Criterio de aceptación:** Auditoría axe-core sobre /es/predecir, /en/predecir y /gl/predecir reporta 0 controles con 'missing accessible name'.

## SEC-01 — Ausencia de CSP y X-Frame-Options en la portada

**Categoría:** SEC  
**Score:** 1.35 (impacto=3, esfuerzo=2, confianza=0.9)

**Problema:** Las cabeceras de la home siguen sin Content-Security-Policy ni X-Frame-Options (ambos null), aunque sí existe HSTS. Relevante por el login/JWT del producto.

**Evidencias:**
- H1 → cabeceras de portada: csp=None hsts='max-age=63072000' x_frame_options=None

**Tarea:** Configurar cabeceras de seguridad en Caddy o en next.config.js: Content-Security-Policy razonable y X-Frame-Options: DENY o SAMEORIGIN.

**Criterio de aceptación:** curl -I https://www.stair-tfg.me devuelve cabeceras Content-Security-Policy y X-Frame-Options no vacías.

## PERF-01 — Contenido sustantivo de /datos/SPY solo existe tras hidratación

**Categoría:** PERF  
**Score:** 1.07 (impacto=4, esfuerzo=3, confianza=0.8)

**Problema:** En /datos/SPY, word_count pasa de 133-146 en content crudo a 805-843 en content_rendered en los tres locales (P06, P17, P28): toda la tabla de features, tests estadísticos, outliers y sentimiento (el contenido central de la página según su propósito) depende de JS para existir en el DOM inicial. Un crawler que no ejecute JS indexará una página casi vacía para la sección más rica en contenido del sitio.

**Evidencias:**
- P06 → https://www.stair-tfg.me/es/datos/SPY devuelve 200 (status_chain=[200]) lang='es' título='SPY — S&P 500 — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/es/datos/SPY og_title=SPY — S&P 500 og_image=https://www.stair-tfg.me/es/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=146/843 svg=63/18/45 controls=46/0
- P17 → https://www.stair-tfg.me/gl/datos/SPY devuelve 200 (status_chain=[200]) lang='gl' título='SPY — S&P 500 — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/gl/datos/SPY og_title=SPY — S&P 500 og_image=https://www.stair-tfg.me/gl/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=141/836 svg=63/18/45 controls=46/0
- P28 → https://www.stair-tfg.me/en/datos/SPY devuelve 200 (status_chain=[200]) lang='en' título='SPY — S&P 500 — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/en/datos/SPY og_title=SPY — S&P 500 og_image=https://www.stair-tfg.me/en/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=133/805 svg=63/18/45 controls=46/0

**Tarea:** Renderizar en servidor (SSR/SSG) al menos las tablas de features, tests estadísticos y outliers de /datos/SPY, o usar streaming SSR para que el HTML inicial incluya el contenido sustantivo.

**Criterio de aceptación:** curl sin ejecutar JS a /es/datos/SPY, /en/datos/SPY y /gl/datos/SPY devuelve un word_count comparable al de content_rendered (diferencia menor al 20%).

## A11Y-02 — 45 SVG sin etiqueta en la vista renderizada de /datos/SPY, en los tres locales

**Categoría:** A11Y  
**Score:** 0.85 (impacto=3, esfuerzo=3, confianza=0.85)

**Problema:** content_rendered de P06 (es), P17 (gl) y P28 (en) muestran svg_missing_label: 45 sobre 63 svg, dejando sin nombre accesible a gráficos con información sustantiva (features, outliers) para usuarios de lector de pantalla. Persiste igual que en la auditoría anterior.

**Evidencias:**
- P06 → https://www.stair-tfg.me/es/datos/SPY devuelve 200 (status_chain=[200]) lang='es' título='SPY — S&P 500 — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/es/datos/SPY og_title=SPY — S&P 500 og_image=https://www.stair-tfg.me/es/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=146/843 svg=63/18/45 controls=46/0
- P17 → https://www.stair-tfg.me/gl/datos/SPY devuelve 200 (status_chain=[200]) lang='gl' título='SPY — S&P 500 — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/gl/datos/SPY og_title=SPY — S&P 500 og_image=https://www.stair-tfg.me/gl/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=141/836 svg=63/18/45 controls=46/0
- P28 → https://www.stair-tfg.me/en/datos/SPY devuelve 200 (status_chain=[200]) lang='en' título='SPY — S&P 500 — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/en/datos/SPY og_title=SPY — S&P 500 og_image=https://www.stair-tfg.me/en/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=133/805 svg=63/18/45 controls=46/0

**Tarea:** Añadir aria-label o <title> descriptivo a los SVG informativos generados dinámicamente en /datos/SPY (gráficos de features/outliers), o marcarlos aria-hidden si son puramente decorativos.

**Criterio de aceptación:** Auditoría axe-core sobre /es/datos/SPY, /en/datos/SPY y /gl/datos/SPY (tras render completo) reporta 0 svg con rol gráfico y sin nombre accesible.

## OBS-01 — Sin medición de Core Web Vitals

**Categoría:** OBS  
**Score:** 0.75 (impacto=2, esfuerzo=2, confianza=0.75)

**Problema:** No se dispone de mediciones de LCP, CLS ni INP en ninguna página; solo se registra TTFB. Sin estos datos no se puede priorizar el trabajo de rendimiento con evidencia real.

**Evidencias:**
- P01 → https://www.stair-tfg.me/es devuelve 200 (status_chain=[200]) lang='es' título='StAIr — Plataforma de análisis financiero S&P 500' render_stable=True h1=1 canonical=https://www.stair-tfg.me/es og_title=StAIr — Plataforma de análisis financiero S&P 500 og_image=https://www.stair-tfg.me/es/opengraph-image json_ld_types=['Organization', 'WebSite', 'WebApplication'] word_count=571/845 svg=17/16/1 controls=45/0
- P06 → https://www.stair-tfg.me/es/datos/SPY devuelve 200 (status_chain=[200]) lang='es' título='SPY — S&P 500 — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/es/datos/SPY og_title=SPY — S&P 500 og_image=https://www.stair-tfg.me/es/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=146/843 svg=63/18/45 controls=46/0

**Tarea:** Instrumentar medición de Core Web Vitals (Lighthouse CI o campo real con web-vitals.js) al menos en home, /predecir y /datos/SPY.

**Criterio de aceptación:** Existe un reporte reproducible (Lighthouse CI o dashboard) con LCP, CLS e INP para las tres rutas mencionadas en los tres locales.

## SEO-04 — json_ld_types limitado a Organization/WebSite en las páginas interiores

**Categoría:** SEO  
**Score:** 0.5 (impacto=2, esfuerzo=3, confianza=0.75)

**Problema:** Todas las páginas interiores de datos/modelos/predecir/simulación/legales (P02-P09, P13-P20, P24-P31) exponen únicamente Organization y WebSite en json_ld_types, sin datos estructurados específicos de su contenido (p.ej. Dataset en /datos/SPY o SoftwareApplication en /modelos, /predecir). Persiste igual que en la auditoría anterior, confirmado también en content_rendered de las mismas páginas.

**Evidencias:**
- P02 → https://www.stair-tfg.me/es/datos devuelve 200 (status_chain=[200]) lang='es' título='Datos de mercado — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/es/datos og_title=Datos de mercado og_image=https://www.stair-tfg.me/es/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=15/17 svg=10/10/0 controls=24/0
- P03 → https://www.stair-tfg.me/es/modelos devuelve 200 (status_chain=[200]) lang='es' título='Modelos de Machine Learning — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/es/modelos og_title=Modelos de Machine Learning og_image=https://www.stair-tfg.me/es/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=69/295 svg=19/18/0 controls=36/0
- P04 → https://www.stair-tfg.me/es/predecir devuelve 200 (status_chain=[200]) lang='es' título='Predecir — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/es/predecir og_title=Predecir og_image=https://www.stair-tfg.me/es/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=88/106 svg=17/17/0 controls=42/3
- P05 → https://www.stair-tfg.me/es/simulacion devuelve 200 (status_chain=[200]) lang='es' título='Simulación de estrategias — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/es/simulacion og_title=Simulación de estrategias og_image=https://www.stair-tfg.me/es/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=73/73 svg=11/11/0 controls=35/0
- P06 → https://www.stair-tfg.me/es/datos/SPY devuelve 200 (status_chain=[200]) lang='es' título='SPY — S&P 500 — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/es/datos/SPY og_title=SPY — S&P 500 og_image=https://www.stair-tfg.me/es/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=146/843 svg=63/18/45 controls=46/0
- P13 → https://www.stair-tfg.me/gl/datos devuelve 200 (status_chain=[200]) lang='gl' título='Datos de mercado — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/gl/datos og_title=Datos de mercado og_image=https://www.stair-tfg.me/gl/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=16/18 svg=10/10/0 controls=24/0
- P14 → https://www.stair-tfg.me/gl/modelos devuelve 200 (status_chain=[200]) lang='gl' título='Modelos de Machine Learning — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/gl/modelos og_title=Modelos de Machine Learning og_image=https://www.stair-tfg.me/gl/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=70/296 svg=19/18/0 controls=36/0
- P15 → https://www.stair-tfg.me/gl/predecir devuelve 200 (status_chain=[200]) lang='gl' título='Predicir — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/gl/predecir og_title=Predicir og_image=https://www.stair-tfg.me/gl/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=86/104 svg=17/17/0 controls=42/3
- P16 → https://www.stair-tfg.me/gl/simulacion devuelve 200 (status_chain=[200]) lang='gl' título='Simulación de estratexias — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/gl/simulacion og_title=Simulación de estratexias og_image=https://www.stair-tfg.me/gl/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=74/74 svg=11/11/0 controls=35/0
- P17 → https://www.stair-tfg.me/gl/datos/SPY devuelve 200 (status_chain=[200]) lang='gl' título='SPY — S&P 500 — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/gl/datos/SPY og_title=SPY — S&P 500 og_image=https://www.stair-tfg.me/gl/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=141/836 svg=63/18/45 controls=46/0
- P24 → https://www.stair-tfg.me/en/datos devuelve 200 (status_chain=[200]) lang='en' título='Market data — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/en/datos og_title=Market data og_image=https://www.stair-tfg.me/en/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=15/17 svg=10/10/0 controls=24/0
- P25 → https://www.stair-tfg.me/en/modelos devuelve 200 (status_chain=[200]) lang='en' título='Machine Learning models — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/en/modelos og_title=Machine Learning models og_image=https://www.stair-tfg.me/en/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=68/294 svg=19/18/0 controls=36/0
- P26 → https://www.stair-tfg.me/en/predecir devuelve 200 (status_chain=[200]) lang='en' título='Predict — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/en/predecir og_title=Predict og_image=https://www.stair-tfg.me/en/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=85/103 svg=17/17/0 controls=42/3
- P27 → https://www.stair-tfg.me/en/simulacion devuelve 200 (status_chain=[200]) lang='en' título='Strategy simulation — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/en/simulacion og_title=Strategy simulation og_image=https://www.stair-tfg.me/en/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=69/69 svg=11/11/0 controls=35/0
- P28 → https://www.stair-tfg.me/en/datos/SPY devuelve 200 (status_chain=[200]) lang='en' título='SPY — S&P 500 — StAIr' render_stable=True h1=1 canonical=https://www.stair-tfg.me/en/datos/SPY og_title=SPY — S&P 500 og_image=https://www.stair-tfg.me/en/opengraph-image json_ld_types=['Organization', 'WebSite'] word_count=133/805 svg=63/18/45 controls=46/0

**Tarea:** Añadir JSON-LD adicional específico por tipo de página (ej. Dataset en /datos/SPY, SoftwareApplication o WebPage con about en /modelos y /predecir) manteniendo Organization/WebSite en el layout global.

**Criterio de aceptación:** El HTML crudo de /datos/SPY, /modelos y /predecir (cada locale) contiene un script ld+json adicional con un @type distinto a Organization/WebSite, parseable sin errores.

## Sospechas sin evidencia

- **El contenido efectivo de robots.txt y sitemap.xml (rutas incluidas/excluidas, locales cubiertos) no se ha inspeccionado, solo se confirmó que ambos devuelven 200.** — cómo verificarlo: curl https://www.stair-tfg.me/robots.txt y /sitemap.xml y revisar manualmente las directivas y URLs listadas.

- **No hay evidencia sobre si el login/registro (rutas /login, /registro, devuelven 200) funciona realmente end-to-end (creación de cuenta, JWT válido).** — cómo verificarlo: Probar manualmente el flujo de registro y login en /es/registro y /es/login, verificando emisión y validez del JWT.

- **No hay evidencia sobre si la cola de trabajos (Prefect) está activa en producción, ya que el contexto indica que solo funciona en local.** — cómo verificarlo: Revisar logs/endpoints de estado del backend en producción para confirmar si hay workers de Prefect activos.

- **No se ha comprobado si existen rutas legales o de producto adicionales no planificadas explícitamente en <contexto_producto> (ej. /precios, /contacto) que pudieran ser necesarias según el modelo de negocio real.** — cómo verificarlo: Confirmar con el propietario del producto si existe un plan de monetización o contacto que requiera estas rutas.

- **render_stable es true en todas las páginas medidas, pero no se ha comprobado si el retraso en la hidratación de /datos/SPY afecta a métricas de interactividad percibida (INP) más allá del TTFB registrado.** — cómo verificarlo: Medir INP y tiempo hasta interactividad completa con Lighthouse o Web Vitals de campo en /datos/SPY en los tres locales.
