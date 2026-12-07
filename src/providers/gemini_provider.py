"""Proveedor Google Gemini."""

from __future__ import annotations

import json
import time

from ..contract import TriageResult
from .base import (
    FatalProviderError,
    LLMProvider,
    LLMResponse,
    TransientProviderError,
)

# Códigos HTTP que conviene reintentar.
_TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}


def _retry_after_de(exc) -> float | None:
    """Busca un retryDelay en el detalle del error de Gemini.

    Gemini no manda la cabecera Retry-After: cuando sugiere una espera, viene
    en el cuerpo del error como RetryInfo con un string tipo "7s".
    """
    detalles = getattr(exc, "details", None)
    if not isinstance(detalles, dict):
        return None
    for bloque in (detalles.get("error") or {}).get("details") or []:
        delay = bloque.get("retryDelay") if isinstance(bloque, dict) else None
        if isinstance(delay, str) and delay.endswith("s"):
            try:
                return float(delay[:-1])
            except ValueError:
                return None
    return None


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model: str, api_key: str) -> None:
        super().__init__(model)
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise FatalProviderError(
                "falta la dependencia 'google-genai' (pip install -r requirements.txt)"
            ) from exc
        self._client = genai.Client(api_key=api_key)

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
        output_mode: str = "tool_schema",
    ) -> LLMResponse:
        from google.genai import errors, types

        opciones = {
            "system_instruction": system,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if output_mode == "tool_schema":
            # El equivalente en Gemini de forzar una herramienta con esquema
            # es response_schema. Se le pasa el modelo Pydantic y el SDK lo
            # traduce a su propio tipo de esquema.
            opciones["response_mime_type"] = "application/json"
            opciones["response_schema"] = TriageResult
        elif output_mode == "json_object":
            opciones["response_mime_type"] = "application/json"
        else:
            opciones["response_mime_type"] = "text/plain"

        config = types.GenerateContentConfig(**opciones)

        started = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=user, config=config
            )
        except errors.ClientError as exc:
            status = getattr(exc, "code", None) or 400
            if status in _TRANSIENT_STATUS:
                raise TransientProviderError(
                    f"gemini {status}: {exc}", retry_after=_retry_after_de(exc)
                ) from exc
            raise FatalProviderError(f"gemini {status}: {exc}") from exc
        except errors.ServerError as exc:
            raise TransientProviderError(
                f"gemini servidor: {exc}", retry_after=_retry_after_de(exc)
            ) from exc
        except errors.APIError as exc:
            raise FatalProviderError(f"gemini: {exc}") from exc
        latency = time.perf_counter() - started

        text = self._extraer_texto(response)
        structured = self._extraer_estructurado(response, text, output_mode)

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
        completion_tokens = getattr(usage, "candidates_token_count", 0) or 0
        # Los modelos con "thinking" facturan los tokens de razonamiento como
        # salida. Si no se suman, el costo registrado queda por debajo del
        # real y las métricas dejan de ser auditables.
        completion_tokens += getattr(usage, "thoughts_token_count", 0) or 0

        return LLMResponse(
            text=text,
            structured=structured,
            provider=self.name,
            model=getattr(response, "model_version", None) or self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_s=latency,
        )

    @staticmethod
    def _extraer_estructurado(response, text: str, output_mode: str) -> dict | None:
        """Objeto ya parseado, cuando se pidió esquema.

        A diferencia de OpenAI con tool calling, que entrega los argumentos
        como string, acá el SDK ya devuelve el objeto en ``parsed``. Se cae
        al json.loads del texto sólo si no vino.
        """
        if output_mode != "tool_schema":
            return None
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, TriageResult):
            return parsed.model_dump(mode="json")
        if isinstance(parsed, dict):
            return parsed
        try:
            cargado = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None
        return cargado if isinstance(cargado, dict) else None

    @staticmethod
    def _extraer_texto(response) -> str:
        """Texto de la respuesta, tolerando los casos en que viene vacía.

        Gemini puede devolver una respuesta sin texto cuando sus filtros de
        seguridad bloquean el prompt. Eso no es un error de red: es una señal
        que hay que propagar con su motivo.
        """
        feedback = getattr(response, "prompt_feedback", None)
        block_reason = getattr(feedback, "block_reason", None)
        if block_reason:
            raise FatalProviderError(
                f"gemini bloqueó el prompt por sus filtros: {block_reason}"
            )
        text = getattr(response, "text", None)
        if text:
            return text
        for candidate in getattr(response, "candidates", None) or []:
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", None) or []:
                if getattr(part, "text", None):
                    return part.text
        return ""

    def contar_tokens(self, texto: str) -> int | None:
        """Cuenta tokens con el tokenizer de Gemini.

        A diferencia de tiktoken, esto es una llamada de red (gratuita, pero
        con latencia), así que no se usa en el camino de cada request: está
        para auditar y para estimar fuera de línea.
        """
        if not texto:
            return 0
        try:
            resultado = self._client.models.count_tokens(model=self.model, contents=texto)
        except Exception:
            return None
        return getattr(resultado, "total_tokens", None)
