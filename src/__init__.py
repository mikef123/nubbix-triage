"""Servicio de triage de soporte de Nubbix.

Módulos:
    config      configuración por entorno y tabla de precios
    contract    el contrato {answer, confidence, category, actions}
    providers   abstracción multi-proveedor (OpenAI, Gemini)
    prompts     carga de los prompts versionados en YAML
    guardrails  controles de entrada y de salida
    cache       caché por hash MD5
    metrics     log append-only en JSONL
    triage      orquestación del flujo completo
    main        CLI
"""

__version__ = "1.0.0"
