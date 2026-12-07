"""Excepciones del servicio.

La separación no es cosmética: dice quién tiene que hacer algo al respecto.

- ``ConsultaInvalidaError``: el problema está en lo que entró. No se
  reintenta, porque reintentar lo mismo da lo mismo. Es un error del que
  llama. En HTTP es un 400.
- ``ContratoInvalidoError``: el problema está en que el modelo no cumplió el
  contrato y ya se agotaron los reintentos. El servicio funcionó, la
  dependencia falló. En HTTP es un 502.

Los errores de proveedor viven en ``providers/base.py``, porque ahí la
pregunta que se responde es otra: si conviene reintentar la llamada.
"""

from __future__ import annotations


class TriageError(Exception):
    """Base de los errores del servicio."""


class ConsultaInvalidaError(TriageError):
    """La consulta no se puede procesar. No se reintenta: es del caller."""


class ContratoInvalidoError(TriageError):
    """Se agotaron los reintentos sin obtener un contrato válido."""

    def __init__(self, mensaje: str, intentos: int = 0) -> None:
        super().__init__(mensaje)
        self.intentos = intentos


class ConsultaBloqueadaError(TriageError):
    """Un guardrail bloqueó la consulta.

    Existe para los consumidores que quieran distinguir el bloqueo, pero el
    CLI y la API no la usan: devuelven el contrato con la respuesta segura,
    para que quien consume el servicio no necesite un camino especial.
    """
