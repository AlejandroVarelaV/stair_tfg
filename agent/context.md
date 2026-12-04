# STAIR — contexto de producto

## Qué es
Plataforma web de análisis, predicción direccional y simulación sobre el S&P 500 (ETF SPY).
Nació como TFG del grado en Ciencia e Ingeniería de Datos (Universidade da Coruña) y se ha desarrollado después como plataforma real. Código abierto.

## Estado técnico
- Frontend: Next.js 14 (App Router, i18n es/en/gl) en Vercel.
- Backend: FastAPI + PostgreSQL + Prefect en Docker, tras Caddy y Cloudflare.
- Hay un sistema de usuarios (registro/login, JWT) en producción; la cola de trabajos está activa en producción.

## Quién debería usarla
Público principal: reclutadores y revisores técnicos que evalúan el trabajo del autor. Secundario: estudiantes e inversores particulares interesados en ML aplicado al S&P 500.

## Objetivos por orden de importancia
1. Que un reclutador entienda en 30 segundos qué hace y que funciona de verdad.
2. Captar tráfico orgánico de búsquedas sobre predicción del S&P 500.
3. Convertir visitantes en usuarios registrados.
(Sin monetización por ahora.)

## Restricciones
- Desarrollador único, tiempo limitado.
- Infraestructura de bajo coste (backend en un VPS de Hetzner, frontend en Vercel); el coste de servidor y de API es una restricción real.
- Contenido financiero: no se ofrece asesoramiento de inversión.

## Fuera de alcance
No proponer: más idiomas (ya hay es/gl/en), app móvil, analítica con cookies o rastreo de terceros, ni cambios que aumenten el coste de servidor o de API.
