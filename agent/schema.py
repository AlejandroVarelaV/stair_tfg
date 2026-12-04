AUDIT_TOOL = {
    "name": "emitir_backlog",
    "description": "Emite el backlog priorizado de la auditoría.",
    "input_schema": {
        "type": "object",
        "required": ["resumen", "hallazgos", "sin_evidencia"],
        "properties": {
            "resumen": {"type": "string", "description": "3-5 frases, sin adjetivos vacíos."},
            "hallazgos": {
                "type": "array", "maxItems": 15,
                "items": {
                    "type": "object",
                    "required": ["id", "categoria", "titulo", "problema", "evidence_ids",
                                 "impacto", "esfuerzo", "confianza", "score",
                                 "tarea", "criterio_aceptacion"],
                    "properties": {
                        "id": {"type": "string", "description": "Ej. SEO-01"},
                        "categoria": {"enum": ["SEO","PERF","A11Y","LINK","PROD","LEGAL","SEC","OBS"]},
                        "titulo": {"type": "string"},
                        "problema": {"type": "string"},
                        "evidence_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                        "impacto": {"type": "integer", "minimum": 1, "maximum": 5},
                        "esfuerzo": {"type": "integer", "minimum": 1, "maximum": 5},
                        "confianza": {"type": "number", "minimum": 0, "maximum": 1},
                        "score": {"type": "number"},
                        "tarea": {"type": "string"},
                        "criterio_aceptacion": {"type": "string"},
                    },
                },
            },
            "sin_evidencia": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["sospecha", "como_verificarlo"],
                    "properties": {"sospecha": {"type": "string"},
                                   "como_verificarlo": {"type": "string"}},
                },
            },
        },
    },
}
