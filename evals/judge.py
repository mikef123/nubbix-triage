#!/usr/bin/env python3
"""LLM-as-judge sobre el razonamiento (extra credit).

El accuracy mide si la categoría final salió bien. No dice nada sobre *por
qué* salió bien. Un modelo puede acertar "billing" porque la palabra factura
aparece en el ticket, sin haber entendido el pedido: ese acierto es suerte y
va a dejar de acertar en cuanto cambie el fraseo.

Este juez evalúa el bloque ``<razonamiento>`` que produce el prompt v3_cot,
contra el criterio que el dataset guarda en el campo ``notes`` de cada caso.
Juzga el razonamiento **aparte** de si la categoría resultó correcta, y las
dos combinaciones cruzadas son lo interesante:

- razonamiento válido + categoría errada: el modelo entendió el ticket y se
  equivocó al mapearlo. Se arregla afinando las definiciones de categoría.
- razonamiento inválido + categoría correcta: acertó de casualidad. Se
  arregla cambiando la técnica de prompting, y el accuracy solo nunca lo
  habría mostrado.

Uso:
    python evals/runner.py --provider openai --prompt v3_cot --juez

El juez corre con temperature 0.0 y en modo texto, porque su salida son dos
líneas fijas y no el contrato del triage.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.providers import ProviderError, build_provider  # noqa: E402

JUEZ_SYSTEM = """Sos un evaluador estricto de razonamientos de un sistema de triage de
soporte. Se te va a dar la consulta de un cliente, el criterio que ese
razonamiento debería cumplir, y el razonamiento real que escribió el modelo.

Juzgá si el razonamiento aplica ese criterio, más allá de si la categoría
final resultó correcta o no. Un razonamiento que llega a la categoría
correcta por la razón equivocada NO cumple.

Sé estricto: si el razonamiento no nombra una señal concreta del texto del
cliente, o no descarta la categoría que competía, no cumple.

Devolvé exactamente dos líneas, sin nada más:
VEREDICTO: si|no
MOTIVO: <una línea explicando por qué>"""

CRITERIO_POR_DEFECTO = (
    "el razonamiento debe citar una señal textual concreta de la consulta y "
    "descartar explícitamente la categoría que podría competir"
)

_VEREDICTO_RE = re.compile(r"veredicto\s*:\s*(si|sí|no)\b", re.IGNORECASE)
_MOTIVO_RE = re.compile(r"motivo\s*:\s*(.+)", re.IGNORECASE)


def parsear_veredicto(texto: str) -> dict:
    """Parsea las dos líneas de la respuesta del juez.

    Si el juez no respeta el formato, se devuelve veredicto None en lugar de
    adivinar: un juez que no se entiende no debe contar como aprobación ni
    como rechazo, porque los dos sesgarían el número en una dirección.
    """
    veredicto = _VEREDICTO_RE.search(texto or "")
    motivo = _MOTIVO_RE.search(texto or "")
    crudo = (veredicto.group(1).lower() if veredicto else None)
    return {
        "veredicto": {"si": "si", "sí": "si", "no": "no"}.get(crudo),
        "motivo": motivo.group(1).strip() if motivo else (texto or "").strip()[:200],
        "formato_respetado": bool(veredicto),
    }


def construir_juez(provider_name: str, model: str | None = None, max_tokens: int = 200):
    """Devuelve una función ``juez(caso, outcome) -> dict``.

    El juez usa el mismo proveedor que el triage por defecto. Usar un modelo
    distinto al evaluado es más riguroso (un modelo es indulgente con su
    propio estilo de razonamiento), así que ``--model`` permite cambiarlo y
    el resultado queda registrado con el nombre del juez.
    """
    provider = build_provider(provider_name, model)

    def juez(caso: dict, outcome) -> dict:
        razonamiento = outcome.razonamiento
        if not razonamiento:
            return {
                "veredicto": None,
                "motivo": "el prompt no produjo bloque <razonamiento>",
                "formato_respetado": False,
                "juez_modelo": provider.model,
            }

        criterio = caso.get("notes") or CRITERIO_POR_DEFECTO
        prompt = (
            f"CONSULTA: {caso['query']}\n"
            f"CRITERIO ESPERADO: {criterio}\n"
            f"CATEGORIA ESPERADA: {caso['expected_category']}\n"
            f"RAZONAMIENTO: {razonamiento}"
        )
        try:
            respuesta = provider.complete(
                JUEZ_SYSTEM,
                prompt,
                temperature=0.0,
                max_tokens=max_tokens,
                output_mode="text",
            )
        except ProviderError as exc:
            return {
                "veredicto": None,
                "motivo": f"el juez falló: {exc}",
                "formato_respetado": False,
                "juez_modelo": provider.model,
            }

        parsed = parsear_veredicto(respuesta.text)
        parsed["juez_modelo"] = respuesta.model
        parsed["juez_tokens"] = respuesta.total_tokens
        return parsed

    return juez


if __name__ == "__main__":
    # Prueba manual del parseo, sin llamar a ningún modelo.
    ejemplos = [
        "VEREDICTO: si\nMOTIVO: cita la frase 'error 500' y descarta billing.",
        "VEREDICTO: no\nMOTIVO: no menciona ninguna señal del texto.",
        "Creo que está bien pero no sé.",
    ]
    for e in ejemplos:
        print(repr(e), "->", parsear_veredicto(e))
