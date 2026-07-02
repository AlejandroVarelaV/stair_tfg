# Loughran-McDonald Master Dictionary

## Fuente

- **Autores**: Tim Loughran & Bill McDonald  
- **Institución**: University of Notre Dame — SRAF (Stephen M. Ross School of Business)  
- **URL**: https://sraf.nd.edu/loughranmcdonald-master-dictionary/  
- **Archivo**: `lm_master.csv` → `LoughranMcDonald_MasterDictionary_1993-2025.csv`  
- **Fecha de descarga**: 2026-05-30  
- **Versión**: 1993–2025 (construida sobre 10-Ks de la SEC de 1993 a 2024)

## Referencia académica

Loughran, T., & McDonald, B. (2011). When Is a Liability Not a Liability?
Textual Analysis, Dictionaries, and 10-Ks. *The Journal of Finance*, 66(1),
35–65. https://doi.org/10.1111/j.1540-6261.2010.01625.x

## Licencia

El léxico es de uso libre para investigación académica. Para uso comercial
contactar con loughranmcdonald@gmail.com.

Texto literal de la página oficial:
> "The materials on this page are free for use in academic research."

## Estadísticas del archivo descargado

| Categoría | Palabras |
|---|---|
| Total palabras | 86,553 |
| Positivas (`Positive > 0`) | 347 |
| Negativas (`Negative > 0`) | 2,345 |

La asimetría positivo/negativo es una característica conocida y publicada del
léxico: los textos financieros (10-Ks, noticias corporativas) contienen
proporcionalmente muchas más palabras de tono negativo que positivo.

## Columnas relevantes para este proyecto

| Columna | Uso |
|---|---|
| `Word` | Palabra en mayúsculas (se normaliza a minúsculas al cargar) |
| `Positive` | > 0 si la palabra está en la lista positiva LM |
| `Negative` | > 0 si la palabra está en la lista negativa LM |

Las columnas `Uncertainty`, `Litigious`, `Strong_Modal`, `Weak_Modal`,
`Constraining` y `Complexity` no se utilizan en la versión actual del
proyecto pero están disponibles para extensiones futuras.

## Instrucciones para actualizar el léxico

Si Notre Dame publica una nueva versión anual del CSV:

1. Descargar el nuevo CSV desde https://sraf.nd.edu/loughranmcdonald-master-dictionary/
2. Reemplazar `lm_master.csv` con el nuevo fichero (mantener el nombre).
3. Actualizar la fecha y versión en este README.
4. Ejecutar `pytest data_pipeline/tests/test_lm_sentiment.py -v` para
   verificar que los conteos siguen siendo razonables (los tests usan
   umbrales holgados).
5. Re-ejecutar `python scripts/backfill_lm_sentiment.py` para recalcular
   las features históricas con el léxico actualizado.
