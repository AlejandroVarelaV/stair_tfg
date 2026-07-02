# Instrucciones para automatizar el pipeline diario con cron

## ¿Por qué cron y no Prefect deployment?

El proyecto usa Prefect como runtime de tasks (retries, logging, observabilidad),
pero no tiene ningún Prefect deployment ni worker configurado. El cron del
sistema operativo actúa como scheduler externo que lanza el script a la hora
correcta; Prefect gestiona la ejecución interna.

## Configuración recomendada

Ejecutar el pipeline **lunes a viernes a las 22:30 CET** (después del cierre del
NYSE a las 22:00 CET en verano / 23:00 en invierno). Ajustar según la zona
horaria de la máquina.

### Paso 1 — Editar el crontab del usuario

```bash
crontab -e
```

### Paso 2 — Añadir la siguiente línea

Sustituye `/ruta/absoluta/al/repo` por la ruta real de tu instalación:

```
30 22 * * 1-5 /ruta/absoluta/al/repo/scripts/run_daily_pipeline.sh
```

En WSL la ruta suele ser `/home/stair/TFG/version_final`:

```
30 22 * * 1-5 /home/stair/TFG/version_final/scripts/run_daily_pipeline.sh
```

### Paso 3 — Verificar que el cron está activo

```bash
crontab -l
# Debe mostrar la línea añadida
```

### Paso 4 — Verificar que el log se escribe

Al día siguiente del primer run automático, comprobar:

```bash
ls -lh ~/TFG/version_final/logs/daily_pipeline_*.log
tail -50 ~/TFG/version_final/logs/daily_pipeline_$(date +%Y%m%d).log
```

## Notas importantes

- **Prefect server debe estar activo** para que las tasks se registren en la UI.
  Si no está corriendo, el pipeline sigue funcionando pero sin observabilidad web.
- Los logs se acumulan en `logs/daily_pipeline_YYYYMMDD.log` (uno por día).
- El script carga automáticamente `.env` y activa el venv.
- Si el pipeline ya está al día (no hay datos nuevos), termina rápido con `status=skipped`.

## Verificación de que las dos fuentes funcionan

Tras la primera ejecución automática, verifica:

```bash
psql market_data -c "
    SELECT source, COUNT(*), MAX(fetched_at)
    FROM news_sentiment_raw
    GROUP BY source
    ORDER BY source;
"
```

Esperado tras el primer run exitoso:

```
   source    | count |          max
-------------+-------+------------------------
 alphavantage|   N   | 2026-XX-XX XX:XX:XX+02
 finnhub     |   M   | 2026-XX-XX XX:XX:XX+02
```

Si solo aparece una fuente, revisar los logs del pipeline para el WARNING de la fuente ausente.
