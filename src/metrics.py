"""Registro de métricas y de decisiones de moderación, en JSONL append-only.

Una línea por request en ``data/metrics.jsonl``. Sin base de datos: para el
volumen de este módulo, JSONL alcanza y se lee con ``jq``.

El criterio para incluir un campo fue que responda una pregunta concreta de
costo, latencia, consumo o auditoría. Si no responde ninguna, sobra.

    timestamp, request_id ........ ¿cuándo pasó y cómo lo rastreo?
    provider, model, prompt ...... ¿qué configuración produjo este número?
    latency_s .................... ¿cuánto esperó el cliente?
    tokens ....................... ¿cuánto consumí?
    cost_usd + pricing ........... ¿cuánto costó, y con qué tarifas?
    llm_calls / parse_retries .... ¿pagué una vez o tres por este resultado?
    cache_hit .................... ¿este número es de red o de caché?
    guardrail_in / guardrail_out . ¿qué decidió cada capa, y por qué?
    policy_version ............... ¿contra qué política se decidió?
    thresholds_version ........... ¿contra qué umbrales se decidió?
    retention_tag ................ ¿cuánto hay que conservar este evento?
    category, confidence ......... ¿qué decidió el sistema?
    query_hash ................... ¿cuántas veces llegó esta consulta?

Privacidad del log
------------------
No se guarda contenido en bruto: ni la consulta ni la respuesta. Lo que se
guarda es el hash del texto ya redactado y, cuando hay usuario identificado,
su id hasheado con salt. Con eso se puede correlacionar (cuántas veces llegó
la misma consulta, qué usuario repite un patrón) sin almacenar el dato. El
salt sale de ``LOG_SALT``: sin salt, el hash de un email se revierte con un
diccionario en minutos.

Auditoría del costo
-------------------
Cada línea guarda las tarifas que se usaron, no sólo el total, así una línea
vieja se puede recalcular aunque la tabla de precios haya cambiado. Y
``cost_usd`` es ``null`` cuando el modelo no está en la tabla: preferimos un
hueco explícito antes que un número inventado.

Las dos versiones de política son lo que permite interpretar una decisión de
moderación. Si se bajan los umbrales y no queda registrado, las métricas de
antes y de después dejan de ser comparables, y parece que el sistema cambió
de comportamiento solo.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config, privacy

_LOCK = threading.Lock()


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def cost_breakdown(model: str, prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
    """Costo estimado más las tarifas y la fuente usadas para calcularlo."""
    pricing = config.pricing_for(model)
    if pricing is None:
        return {
            "cost_usd": None,
            "cost_note": (
                f"el modelo {model!r} no está en la tabla de precios: "
                "agregalo en src/config.py PRICING para que el costo se calcule"
            ),
        }
    return {
        "cost_usd": round(pricing.cost_usd(prompt_tokens, completion_tokens), 8),
        "pricing": {
            "input_usd_per_1m": pricing.input_per_1m,
            "output_usd_per_1m": pricing.output_per_1m,
            "source": pricing.source,
            "verified_on": pricing.verified_on,
        },
    }


def build_record(
    *,
    request_id: str,
    provider: str,
    model: str,
    prompt_version: str,
    latency_s: float,
    prompt_tokens: int,
    completion_tokens: int,
    llm_calls: int,
    parse_retries: int,
    cache_hit: bool,
    guardrail_in: dict,
    guardrail_out: dict,
    category: str | None,
    confidence: float | None,
    query_hash: str,
    retention_tag: str,
    prompt_tokens_estimados: int | None = None,
    user_id: str | None = None,
    notas_del_proveedor: list[str] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "request_id": request_id,
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "latency_s": round(latency_s, 4),
        "tokens": {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "total": prompt_tokens + completion_tokens,
        },
        "llm_calls": llm_calls,
        "parse_retries": parse_retries,
        "cache_hit": cache_hit,
        "guardrail_in": guardrail_in,
        "guardrail_out": guardrail_out,
        "policy_version": config.POLICY_VERSION,
        "thresholds_version": config.thresholds_version(),
        "retention_tag": retention_tag,
        "category": category,
        "confidence": confidence,
        "query_hash": query_hash,
    }

    # Tokens contados localmente contra los que informó la API. Si se separan
    # mucho, algo cambió del lado del proveedor y las series históricas dejan
    # de ser comparables.
    if prompt_tokens_estimados is not None:
        record["tokens"]["prompt_estimado_local"] = prompt_tokens_estimados
        if prompt_tokens:
            desvio = abs(prompt_tokens_estimados - prompt_tokens) / prompt_tokens
            record["tokens"]["desvio_estimacion"] = round(desvio, 3)

    # Una degradación del proveedor (por ejemplo, que haya rechazado el
    # esquema y se haya resuelto pidiendo sólo JSON) tiene que quedar en el
    # log: si no, el número sale igual y nadie sabe que la garantía de
    # forma no estuvo.
    if notas_del_proveedor:
        record["notas_del_proveedor"] = notas_del_proveedor
    if user_id:
        record["user_id_h"] = privacy.anonimizar(user_id)
    record.update(cost_breakdown(model, prompt_tokens, completion_tokens))
    if error:
        record["error"] = error
    return record


def log(record: dict[str, Any], path: Path | None = None) -> None:
    """Agrega una línea al log. Nunca reescribe ni trunca el archivo."""
    target = path or Path(os.getenv("NUBBIX_METRICS_PATH", config.METRICS_PATH))
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with _LOCK:
        with target.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def read_all(path: Path | None = None) -> list[dict[str, Any]]:
    """Lee el log completo, salteando líneas corruptas."""
    target = path or Path(os.getenv("NUBBIX_METRICS_PATH", config.METRICS_PATH))
    if not target.exists():
        return []
    records = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records
