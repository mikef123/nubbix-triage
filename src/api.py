"""API HTTP del servicio de triage (extra credit).

El CLI es el entregable de la consigna; esto expone lo mismo por HTTP para
que el sistema de tickets de Nubbix pueda consumirlo sin invocar un proceso.
La lógica es exactamente la misma: ``TriageService`` no sabe si lo llamó el
CLI o un endpoint.

    uvicorn src.api:app --reload
    curl -s localhost:8000/triage -H 'Content-Type: application/json' \\
         -d '{"texto": "me cobraron dos veces la suscripción"}' | jq

Mapeo de errores a códigos HTTP
-------------------------------
La separación de excepciones del servicio se traduce directo, y es la razón
por la que vale la pena tener dos excepciones en lugar de una:

    ConsultaInvalidaError   -> 400  el problema está en lo que mandaste;
                                   reintentar igual no va a cambiar nada
    ContratoInvalidoError   -> 502  el servicio funcionó, la dependencia
                                   (el LLM) no cumplió; reintentar puede
                                   servir
    ProviderError           -> 503  no se pudo hablar con el proveedor
    consulta bloqueada      -> 200  un bloqueo es una clasificación válida,
                                   no un error: devuelve el contrato con la
                                   escalada a un humano

Devolver 200 en el bloqueo es deliberado: quien consume la API recibe
siempre la misma forma y no necesita un camino aparte para los tickets que
el sistema decide no procesar.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import config
from .contract import TriageResult
from .errors import ConsultaInvalidaError, ContratoInvalidoError
from .providers import ProviderError
from .triage import TriageService

app = FastAPI(
    title="Nubbix — Triage de soporte",
    version="1.0.0",
    description="Clasifica consultas de soporte y devuelve un contrato validado.",
)


class ConsultaIn(BaseModel):
    texto: str = Field(min_length=1, max_length=8000, description="Consulta del cliente")
    provider: str | None = Field(default=None, description="openai | gemini")
    prompt: str | None = Field(default=None, description="versión de prompt")
    user_id: str | None = Field(
        default=None, description="se guarda hasheado con salt, nunca en claro"
    )


class RespuestaOut(BaseModel):
    """El contrato más la trazabilidad mínima para correlacionar con el log."""

    answer: str
    confidence: float
    category: str
    actions: list[str]
    request_id: str
    guardrail_action: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "policy_version": config.POLICY_VERSION,
        "thresholds_version": config.thresholds_version(),
    }


@app.post("/triage", response_model=RespuestaOut)
def triage(consulta: ConsultaIn) -> RespuestaOut:
    try:
        service = TriageService.from_config(
            provider_name=consulta.provider, prompt_version=consulta.prompt
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(503, detail=str(exc)) from exc

    try:
        outcome = service.run(consulta.texto, user_id=consulta.user_id)
    except ConsultaInvalidaError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    except ContratoInvalidoError as exc:
        raise HTTPException(502, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(503, detail=str(exc)) from exc

    resultado: TriageResult = outcome.result
    return RespuestaOut(
        answer=resultado.answer,
        confidence=resultado.confidence,
        category=resultado.category,
        actions=[a.value for a in resultado.actions],
        request_id=outcome.record["request_id"],
        guardrail_action=outcome.record.get("guardrail_in", {}).get("action", "permitir"),
    )
