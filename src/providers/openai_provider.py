"""Proveedor OpenAI."""

from __future__ import annotations

import json
import time

from ..contract import TOOL_DESCRIPTION, TOOL_NAME, tool_schema
from .base import (
    FatalProviderError,
    LLMProvider,
    LLMResponse,
    TransientProviderError,
)


def _retry_after_de(exc) -> float | None:
    """Lee la cabecera Retry-After de la respuesta, si vino."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    try:
        return float(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


class OpenAIProvider(LLMProvider):
    name = "openai"
    conteo_local = True

    def __init__(self, model: str, api_key: str) -> None:
        super().__init__(model)
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise FatalProviderError(
                "falta la dependencia 'openai' (pip install -r requirements.txt)"
            ) from exc
        # max_retries=0: los reintentos los maneja with_backoff, para que
        # queden contados en las métricas en lugar de ocurrir invisibles
        # dentro del SDK.
        self._client = OpenAI(api_key=api_key, timeout=30.0, max_retries=0)

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
        output_mode: str = "tool_schema",
    ) -> LLMResponse:
        import openai

        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if output_mode == "tool_schema":
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": TOOL_NAME,
                        "description": TOOL_DESCRIPTION,
                        "parameters": tool_schema(),
                    },
                }
            ]
            # Forzar la herramienta: sin esto el modelo puede contestar en
            # prosa y el esquema no sirve de nada.
            kwargs["tool_choice"] = {
                "type": "function",
                "function": {"name": TOOL_NAME},
            }
        elif output_mode == "json_object":
            kwargs["response_format"] = {"type": "json_object"}

        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(**kwargs)
        except (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        ) as exc:
            raise TransientProviderError(
                f"openai transitorio: {exc}", retry_after=_retry_after_de(exc)
            ) from exc
        except openai.APIStatusError as exc:
            if exc.status_code >= 500:
                raise TransientProviderError(
                    f"openai {exc.status_code}: {exc}", retry_after=_retry_after_de(exc)
                ) from exc
            raise FatalProviderError(f"openai {exc.status_code}: {exc}") from exc
        except openai.OpenAIError as exc:
            raise FatalProviderError(f"openai: {exc}") from exc
        latency = time.perf_counter() - started

        message = response.choices[0].message
        text = message.content or ""
        structured = None

        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            # OpenAI entrega los argumentos como string, no como objeto. Si
            # la respuesta se cortó por max_tokens, este json.loads falla y
            # el error sube como violación de contrato, que es lo correcto:
            # dispara el reintento con el motivo concreto.
            raw_args = tool_calls[0].function.arguments or ""
            text = raw_args
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError:
                structured = None
            else:
                structured = parsed if isinstance(parsed, dict) else None

        usage = response.usage
        return LLMResponse(
            text=text,
            structured=structured,
            provider=self.name,
            model=response.model or self.model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=latency,
        )

    def contar_tokens(self, texto: str) -> int | None:
        from ..tokens import contar_tokens_openai

        return contar_tokens_openai(texto, self.model)

    def moderate(self, texto: str) -> dict:
        """Capa de moderación con el endpoint de OpenAI.

        Devuelve los scores por categoría, no sólo el booleano ``flagged``:
        el middleware compara esos scores contra los umbrales de
        ``config/thresholds.json`` para decidir entre permitir, marcar y
        bloquear. Con el booleano solo, la decisión sería binaria y no se
        podría configurar por categoría.
        """
        import openai

        try:
            resp = self._client.moderations.create(
                model="omni-moderation-latest", input=texto
            )
        except openai.OpenAIError as exc:
            # La moderación es una capa de defensa, no el único control: si
            # el endpoint falla, no se tira la consulta abajo. Queda
            # registrado que la capa no estuvo disponible.
            return {"disponible": False, "error": str(exc), "flagged": False, "scores": {}}

        r = resp.results[0]
        return {
            "disponible": True,
            "flagged": bool(r.flagged),
            "categories": r.categories.model_dump(),
            "scores": r.category_scores.model_dump(),
        }
