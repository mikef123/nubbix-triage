"""Registro de proveedores.

Agregar un proveedor nuevo: escribir la clase que hereda de ``LLMProvider``
y sumar una entrada en ``_BUILDERS``. El resto del sistema no cambia.
"""

from __future__ import annotations

from .. import config
from .base import (
    FatalProviderError,
    LLMProvider,
    LLMResponse,
    ProviderError,
    TransientProviderError,
    with_backoff,
)

__all__ = [
    "FatalProviderError",
    "LLMProvider",
    "LLMResponse",
    "ProviderError",
    "TransientProviderError",
    "with_backoff",
    "build_provider",
    "available_providers",
]


def _build_openai(model: str) -> LLMProvider:
    from .openai_provider import OpenAIProvider

    key = config.api_key("openai")
    if not key:
        raise FatalProviderError(
            "falta OPENAI_API_KEY. Copiá .env.example a .env y completalo."
        )
    return OpenAIProvider(model or config.model_for("openai"), key)


def _build_gemini(model: str) -> LLMProvider:
    from .gemini_provider import GeminiProvider

    key = config.api_key("gemini")
    if not key:
        raise FatalProviderError(
            "falta GEMINI_API_KEY. Copiá .env.example a .env y completalo."
        )
    return GeminiProvider(model or config.model_for("gemini"), key)


def _build_stub(model: str) -> LLMProvider:
    from .stub_provider import StubProvider

    if not config.Settings.from_env().allow_stub:
        raise FatalProviderError(
            "el proveedor 'stub' es sólo para pruebas offline del pipeline. "
            "Para habilitarlo: export NUBBIX_ALLOW_STUB=1"
        )
    return StubProvider(model or "stub-offline")


_BUILDERS = {
    "openai": _build_openai,
    "gemini": _build_gemini,
    "stub": _build_stub,
}


def available_providers() -> list[str]:
    return sorted(_BUILDERS)


def build_provider(name: str, model: str | None = None) -> LLMProvider:
    name = (name or "").strip().lower()
    builder = _BUILDERS.get(name)
    if builder is None:
        raise FatalProviderError(
            f"proveedor desconocido: {name!r}. "
            f"Disponibles: {', '.join(available_providers())}"
        )
    return builder(model or "")
