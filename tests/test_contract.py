"""Tests del contrato de salida y del parsing tolerante."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.contract import (  # noqa: E402
    ACCIONES_VALIDAS,
    Accion,
    ContractError,
    TriageResult,
    blocked_result,
    extraer_razonamiento,
    parse_triage,
    tool_schema,
)

VALIDO = {
    "answer": "Revisamos el doble cobro y le confirmamos.",
    "confidence": 0.93,
    "category": "billing",
    "actions": ["verificar_duplicado_de_cobro", "iniciar_reintegro"],
}


def test_contrato_valido():
    r = parse_triage("", VALIDO)
    assert r.category == "billing"
    assert r.actions == [Accion.VERIFICAR_DUPLICADO_DE_COBRO, Accion.INICIAR_REINTEGRO]


@pytest.mark.parametrize(
    "campo,valor",
    [
        ("confidence", 95),            # porcentaje en lugar de 0..1
        ("confidence", -0.1),
        ("category", "facturacion"),   # categoría en español
        ("category", "BILLING"),       # mayúsculas
        ("actions", []),               # lista vacía
        ("actions", ["revisar"]),      # acción fuera del vocabulario
        ("answer", ""),                # answer vacío
    ],
)
def test_rechaza_desvios(campo, valor):
    datos = {**VALIDO, campo: valor}
    with pytest.raises(ContractError):
        parse_triage("", datos)


def test_rechaza_claves_extra():
    """extra='forbid': el modelo no puede agregar campos al contrato."""
    with pytest.raises(ContractError):
        parse_triage("", {**VALIDO, "razonamiento": "porque sí"})


def test_deduplica_acciones():
    r = parse_triage("", {**VALIDO, "actions": ["iniciar_reintegro", "iniciar_reintegro"]})
    assert r.actions == [Accion.INICIAR_REINTEGRO]


def test_mensaje_de_error_nombra_el_campo():
    """El mensaje se le reenvía al modelo en el reintento: tiene que decir
    qué campo falló, no sólo que algo falló."""
    with pytest.raises(ContractError) as exc:
        parse_triage("", {**VALIDO, "confidence": 95})
    assert "confidence" in str(exc.value)


# --- Parsing tolerante (necesario para output_mode: text) ----------------

def test_parsea_json_en_bloque_de_codigo():
    crudo = '```json\n{"answer": "ok", "confidence": 0.9, "category": "other", "actions": ["sin_accion"]}\n```'
    assert parse_triage(crudo).category == "other"


def test_parsea_json_despues_del_razonamiento():
    """Con chain-of-thought el JSON válido es el último bloque."""
    crudo = (
        "<razonamiento>\nsenal: error 500\ncategoria: technical\n</razonamiento>\n\n"
        '{"answer": "Lo revisamos.", "confidence": 0.9, "category": "technical", '
        '"actions": ["revisar_logs_del_servicio"]}'
    )
    assert parse_triage(crudo).category == "technical"


def test_rechaza_json_truncado():
    """Simula lo que pasa cuando max_tokens corta la respuesta."""
    with pytest.raises(ContractError):
        parse_triage('{"answer": "Claro, con gus')


def test_rechaza_respuesta_vacia():
    with pytest.raises(ContractError):
        parse_triage("")


def test_extrae_razonamiento():
    crudo = "<razonamiento>\nsenal: error 500\n</razonamiento>\n{}"
    assert "error 500" in extraer_razonamiento(crudo)
    assert extraer_razonamiento('{"a": 1}') is None


# --- Respuesta de bloqueo -------------------------------------------------

def test_blocked_result_cumple_el_contrato():
    """Un bloqueo también respeta el contrato: quien consume el servicio no
    necesita un camino especial para manejarlo."""
    r = blocked_result()
    assert isinstance(r, TriageResult)
    assert r.confidence == 0.0
    assert r.category == "other"
    assert r.actions == [Accion.ESCALAR_A_AGENTE_HUMANO]


def test_blocked_result_no_filtra_el_motivo():
    """El motivo del bloqueo va al log, no al contrato: no es una acción que
    el agente pueda ejecutar."""
    r = blocked_result()
    assert all(a.value in ACCIONES_VALIDAS for a in r.actions)


# --- Schema para el proveedor --------------------------------------------

def test_schema_tiene_las_cuatro_claves():
    schema = tool_schema()
    assert set(schema["required"]) == {"answer", "confidence", "category", "actions"}
    assert schema["additionalProperties"] is False


def test_schema_enumera_las_categorias():
    """El esquema que recibe el proveedor sale del mismo modelo Pydantic:
    una sola definición, no una en el prompt y otra en el código."""
    import json

    texto = json.dumps(tool_schema())
    for categoria in ("billing", "technical", "account", "other"):
        assert categoria in texto


# --- Regresión: Gemini rechazó el esquema que generaba Pydantic con un
# 400 INVALID_ARGUMENT por additionalProperties. Los dialectos de esquemas
# de los dos proveedores no coinciden.

def test_gemini_schema_sin_claves_que_gemini_rechaza():
    import json

    from src.contract import gemini_schema

    texto = json.dumps(gemini_schema())
    assert "additionalProperties" not in texto
    assert "$defs" not in texto
    assert "$ref" not in texto


def test_gemini_schema_conserva_los_enums():
    """Es la restricción que importa: sin ella el modelo inventa categorías."""
    from src.contract import gemini_schema

    schema = gemini_schema()
    assert schema["properties"]["category"]["enum"] == list(
        ["billing", "technical", "account", "other"]
    )
    assert "iniciar_reintegro" in schema["properties"]["actions"]["items"]["enum"]
    assert set(schema["required"]) == {"answer", "confidence", "category", "actions"}


def test_los_dos_esquemas_declaran_los_mismos_campos():
    """Dos dialectos, un solo contrato."""
    from src.contract import gemini_schema, tool_schema

    assert set(tool_schema()["properties"]) == set(gemini_schema()["properties"])
