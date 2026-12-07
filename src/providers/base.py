"""Abstracción de proveedor de LLM.

La lógica de negocio (triage) no sabe qué proveedor está usando: sólo pide
``complete(system, user, ...)`` y recibe un ``LLMResponse``. Agregar un
tercer proveedor es escribir una clase nueva y registrarla; no se toca nada
del resto del sistema.

Modos de salida
---------------
``output_mode`` dice qué garantía se le pide al proveedor:

- ``"tool_schema"``: se le pasa el JSON Schema del contrato como esquema de
  una herramienta y se lo fuerza a usarla. Es la garantía más fuerte: el
  esquema lo valida el proveedor antes de responder. En OpenAI son
  ``tools`` + ``tool_choice``; en Gemini es ``response_schema``. El mismo
  concepto, mecanismos distintos.
- ``"json_object"``: el proveedor garantiza JSON sintácticamente válido,
  pero no su forma. Es el modo de respaldo.
- ``"text"``: sin garantía. Necesario para chain-of-thought, donde el modelo
  escribe su razonamiento antes del JSON.

Una diferencia entre proveedores que importa: con tool calling, OpenAI
entrega los argumentos como **string** y hay que parsearlos a mano (puede
fallar si el JSON llega truncado), mientras que Gemini con
``response_schema`` ya devuelve el objeto. Esa diferencia la absorbe cada
clase y no sube a la lógica de negocio: ``LLMResponse.structured`` siempre
llega como diccionario o como None.

Errores
-------
Los errores de cada SDK se traducen a dos categorías propias, porque la
decisión que importa es sólo una: ¿vale la pena reintentar?

- ``TransientProviderError``: sí (429, 5xx, timeout, corte de red).
- ``FatalProviderError``: no (credenciales inválidas, modelo inexistente,
  request mal formado).
"""

from __future__ import annotations

import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

OUTPUT_MODES = ("text", "json_object", "tool_schema")


class ProviderError(RuntimeError):
    """Error al llamar al proveedor."""


class TransientProviderError(ProviderError):
    """Error pasajero: reintentar tiene sentido.

    ``retry_after`` guarda los segundos que pidió esperar el proveedor en la
    cabecera Retry-After, cuando la mandó.
    """

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class FatalProviderError(ProviderError):
    """Error permanente: reintentar sólo gasta tiempo y dinero."""


@dataclass(frozen=True)
class LLMResponse:
    """Resultado de una llamada al modelo, con todo lo que hay que medir."""

    text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    # Diccionario ya parseado cuando el proveedor garantizó el esquema.
    structured: dict | None = None
    # Anotación cuando la llamada no pudo correr en el modo pedido y se
    # resolvió de otra forma. Va al log de métricas: una degradación
    # silenciosa es peor que el problema que evita.
    nota: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMProvider(ABC):
    """Interfaz que deben cumplir todos los proveedores."""

    name: str = "base"
    # True si contar_tokens() se resuelve sin salir a la red.
    conteo_local: bool = False

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
        output_mode: str = "tool_schema",
    ) -> LLMResponse:
        """Una llamada al modelo."""

    def contar_tokens(self, texto: str) -> int | None:
        """Tokens de un texto según el tokenizer del proveedor.

        Devuelve None si el proveedor no expone una forma local o barata de
        contarlos. Cada proveedor tokeniza distinto, así que este número
        sólo es comparable consigo mismo.
        """
        return None

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}(model={self.model!r})"


def with_backoff(
    call,
    *,
    max_retries: int,
    max_delay: float = 30.0,
    sleep=time.sleep,
):
    """Ejecuta ``call`` reintentando sólo los errores transitorios.

    Dos reglas, en este orden:

    1. Si el proveedor mandó ``Retry-After``, se respeta. El proveedor sabe
       mejor que nosotros cuándo se le libera la cuota, y reintentar antes
       sólo suma un 429 más.
    2. Si no lo mandó, backoff exponencial con jitter. Sin el jitter, varios
       procesos que arrancan juntos reintentan en el mismo instante y
       vuelven a chocar contra el mismo rate limit.
    """
    last_error: Exception | None = None
    for intento in range(max_retries + 1):
        try:
            return call()
        except TransientProviderError as exc:
            last_error = exc
            if intento == max_retries:
                break
            if exc.retry_after is not None:
                espera = min(float(exc.retry_after), max_delay)
            else:
                espera = min((2**intento) + random.uniform(0, 1), max_delay)
            sleep(espera)
    raise TransientProviderError(
        f"el proveedor falló tras {max_retries + 1} intentos: {last_error}"
    ) from last_error
