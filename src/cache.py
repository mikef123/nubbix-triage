"""Caché de respuestas por hash MD5 (extra credit).

Nubbix recibe ~400 tickets por día y el 60% son consultas repetitivas. Si
dos clientes escriben lo mismo, pagarle dos veces al proveedor por la misma
respuesta no tiene sentido.

La clave es el MD5 de (proveedor, modelo, versión de prompt, consulta
normalizada). Los cuatro componentes importan: la misma consulta con otro
prompt es otro experimento, y devolver la respuesta de v1 cuando se pidió v2
arruinaría cualquier comparación de evals.

MD5 acá se usa como hash de contenido para armar una clave de caché, no
como control de seguridad.

Qué NO entra a la caché: las consultas bloqueadas por un guardrail. Si una
consulta maliciosa quedara cacheada, un cambio futuro en las reglas no se
reflejaría y el log de métricas mostraría un bloqueo sin la llamada que lo
justifica.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from . import config


def query_hash(query: str) -> str:
    """Hash de la consulta sola, para correlacionar en las métricas."""
    return hashlib.md5(_normalize(query).encode("utf-8")).hexdigest()


def cache_key(provider: str, model: str, prompt_version: str, query: str) -> str:
    payload = "||".join([provider, model, prompt_version, _normalize(query)])
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def _normalize(query: str) -> str:
    """Normalización sólo para la clave: espacios y mayúsculas no cambian
    el sentido de un ticket, así que "Hola Me Cobraron  2 veces" y
    "hola me cobraron 2 veces" comparten entrada."""
    return re.sub(r"\s+", " ", (query or "").strip().lower())


def _cache_dir() -> Path:
    return Path(os.getenv("NUBBIX_CACHE_DIR", config.CACHE_DIR))


def get(key: str) -> dict[str, Any] | None:
    path = _cache_dir() / f"{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def put(key: str, payload: dict[str, Any]) -> None:
    directory = _cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    record = {**payload, "cached_at": time.time()}
    tmp = directory / f"{key}.json.tmp"
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    tmp.replace(directory / f"{key}.json")


def clear() -> int:
    directory = _cache_dir()
    if not directory.exists():
        return 0
    removed = 0
    for path in directory.glob("*.json"):
        path.unlink()
        removed += 1
    return removed
