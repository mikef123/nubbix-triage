"""El contrato de salida del servicio.

``{answer, confidence, category, actions}`` no cambia: es lo que consume el
sistema del agente humano. Todo lo demás del proyecto (proveedores, prompts,
guardrails) puede cambiar sin romper a quien nos consume.

Dos decisiones que vienen del material de clase:

1. **Las categorías se derivan de una sola lista.** ``CATEGORIAS`` es la
   fuente de verdad y el tipo del contrato se construye a partir de ella con
   ``Literal``. Si mañana se agrega una categoría, el contrato se actualiza
   solo, sin tipear la lista dos veces.
2. **Las acciones son un vocabulario cerrado**, no strings libres. Un
   ``list[str]`` acepta cualquier cosa: "revisar", "revisar_caso",
   "Revisar el caso" y "ver" son cuatro acciones distintas para el sistema
   que las consuma, aunque signifiquen lo mismo. Con un Enum, el contrato
   garantiza que la acción es una de las que el equipo de soporte sabe
   ejecutar, y el modelo que se desvía dispara un reintento.

El motivo del bloqueo de un guardrail no viaja en ``actions`` justamente por
esa razón: no es una acción del vocabulario, es observabilidad, y va al log
de métricas.
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Fuente única de las categorías válidas.
CATEGORIAS = ["billing", "technical", "account", "other"]
CategoriaValida = Literal.__getitem__(tuple(CATEGORIAS))


class Category(str, Enum):
    """Las mismas categorías como Enum, para usarlas desde el código."""

    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    OTHER = "other"


class Accion(str, Enum):
    """Vocabulario cerrado de acciones para el agente humano.

    Cada valor es algo que el equipo de soporte de nivel 1 efectivamente
    puede ejecutar. Agregar una acción es agregar una línea acá y nombrarla
    en los prompts.
    """

    # Facturación
    VERIFICAR_DUPLICADO_DE_COBRO = "verificar_duplicado_de_cobro"
    GENERAR_COMPROBANTE = "generar_comprobante"
    REVISAR_ESTADO_DE_PAGO = "revisar_estado_de_pago"
    INICIAR_REINTEGRO = "iniciar_reintegro"
    # Técnico
    REVISAR_LOGS_DEL_SERVICIO = "revisar_logs_del_servicio"
    SOLICITAR_CAPTURA_DE_PANTALLA = "solicitar_captura_de_pantalla"
    VERIFICAR_ESTADO_DE_INTEGRACION = "verificar_estado_de_integracion"
    CREAR_TICKET_A_INGENIERIA = "crear_ticket_a_ingenieria"
    # Cuenta
    MODIFICAR_PERMISOS_DE_USUARIO = "modificar_permisos_de_usuario"
    VERIFICAR_IDENTIDAD_DEL_TITULAR = "verificar_identidad_del_titular"
    ACTUALIZAR_DATOS_DE_CUENTA = "actualizar_datos_de_cuenta"
    # Transversales
    DERIVAR_A_COMERCIAL = "derivar_a_comercial"
    SOLICITAR_MAS_INFORMACION = "solicitar_mas_informacion"
    ESCALAR_A_AGENTE_HUMANO = "escalar_a_agente_humano"
    SIN_ACCION = "sin_accion"


ACCIONES_VALIDAS = [a.value for a in Accion]


class TriageResult(BaseModel):
    """Respuesta de triage validada."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(min_length=1, max_length=1500)
    confidence: float = Field(ge=0.0, le=1.0)
    category: CategoriaValida
    actions: list[Accion] = Field(min_length=1, max_length=5)

    @field_validator("actions")
    @classmethod
    def _sin_duplicados(cls, actions: list[Accion]) -> list[Accion]:
        vistas: list[Accion] = []
        for action in actions:
            if action not in vistas:
                vistas.append(action)
        return vistas

    def tiene_escalada(self) -> bool:
        return Accion.ESCALAR_A_AGENTE_HUMANO in self.actions


# El schema del contrato es lo que se le pasa al proveedor como esquema de
# la herramienta, en lugar de describir el formato en prosa dentro del
# prompt. Una sola definición: el modelo Pydantic.
TOOL_NAME = "clasificar_consulta"
TOOL_DESCRIPTION = (
    "Registra la clasificación de una consulta de soporte de Nubbix junto "
    "con la respuesta propuesta y las acciones sugeridas para el agente."
)


def tool_schema() -> dict:
    """JSON Schema del contrato, para el tool calling de OpenAI."""
    return TriageResult.model_json_schema()


def gemini_schema() -> dict:
    """El mismo contrato en el dialecto de esquemas de Gemini.

    Hacen falta dos versiones porque los dialectos no coinciden. El JSON
    Schema que genera Pydantic trae ``additionalProperties`` (por el
    ``extra="forbid"`` del contrato) y referencias ``$defs``/``$ref`` para
    los enums, y Gemini rechaza las dos cosas: devuelve
    ``400 INVALID_ARGUMENT: Unknown name "additional_properties"``. Lo
    verificamos contra la API real, no es una suposición.

    Para que no haya dos fuentes de verdad, los valores válidos se leen de
    ``CATEGORIAS`` y ``ACCIONES_VALIDAS``, las mismas listas de las que sale
    el modelo Pydantic. Lo único duplicado es la forma, que es lo que cambia
    entre dialectos.

    Se incluyen sólo las claves que Gemini acepta con seguridad. Los rangos
    numéricos y los límites de la lista quedan afuera a propósito: los valida
    Pydantic de este lado, y un esquema más ambicioso corre el riesgo de que
    el proveedor lo rechace entero y perder también la restricción de enums,
    que es la que realmente evita que el modelo invente una categoría.
    """
    return {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "Respuesta propuesta para el cliente, 2 a 4 oraciones.",
            },
            "confidence": {
                "type": "number",
                "description": "Número entre 0.0 y 1.0, no un porcentaje.",
            },
            "category": {
                "type": "string",
                "enum": list(CATEGORIAS),
                "description": "Categoría del ticket.",
            },
            "actions": {
                "type": "array",
                "description": "Entre 1 y 5 acciones para el agente humano.",
                "items": {"type": "string", "enum": list(ACCIONES_VALIDAS)},
            },
        },
        "required": ["answer", "confidence", "category", "actions"],
        "propertyOrdering": ["answer", "confidence", "category", "actions"],
    }


# --------------------------------------------------------------------------
# Parsing tolerante
# --------------------------------------------------------------------------
# Cuando el proveedor garantiza el esquema, el parseo no hace falta. Pero con
# chain-of-thought hay que apagar esa garantía para que el modelo pueda
# razonar antes de responder, y ahí la respuesta viene con texto alrededor
# del JSON. Esta parte cubre ese caso.

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
RAZONAMIENTO_RE = re.compile(r"<razonamiento>(.*?)</razonamiento>", re.DOTALL | re.IGNORECASE)


class ContractError(ValueError):
    """La respuesta del modelo no cumple el contrato."""


def _balanced_json_objects(text: str) -> list[str]:
    """Devuelve los objetos JSON de primer nivel que aparecen en el texto."""
    objects: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False

    for i, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = i
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    objects.append(text[start : i + 1])
    return objects


def extract_json(raw: str) -> dict:
    """Extrae el objeto JSON de la respuesta cruda del modelo."""
    if not raw or not raw.strip():
        raise ContractError("el modelo devolvió una respuesta vacía")

    candidates: list[str] = []
    for fenced in _FENCE_RE.findall(raw):
        candidates.extend(_balanced_json_objects(fenced))
    candidates.extend(_balanced_json_objects(raw))
    candidates.append(raw.strip())

    # Del final hacia el principio: con chain-of-thought, el JSON válido es
    # el último bloque, después del razonamiento.
    for candidate in reversed(candidates):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    raise ContractError("no se encontró ningún objeto JSON en la respuesta")


def extraer_razonamiento(raw: str) -> str | None:
    """Devuelve el bloque <razonamiento> si el prompt lo pidió.

    Lo usa el LLM-as-judge: evalúa el razonamiento aparte de si la categoría
    final resultó correcta.
    """
    match = RAZONAMIENTO_RE.search(raw or "")
    return match.group(1).strip() if match else None


def parse_triage(raw: str, structured: dict | None = None) -> TriageResult:
    """Valida la respuesta del modelo contra el contrato.

    ``structured`` es el diccionario que ya entregó el proveedor cuando se
    usó tool calling o response_schema. Si viene, se valida directamente; si
    no, se extrae el JSON del texto.

    Levanta ContractError con un mensaje legible, que se le reenvía al modelo
    en el reintento para que corrija exactamente lo que falló.
    """
    data = structured if structured is not None else extract_json(raw)
    try:
        return TriageResult.model_validate(data)
    except Exception as exc:  # pydantic.ValidationError y derivados
        raise ContractError(_readable_validation_error(exc)) from exc


def _readable_validation_error(exc: Exception) -> str:
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return str(exc)
    # Pydantic ya enumera los valores permitidos en el mensaje de un Literal
    # o un Enum, así que no hace falta repetirlos: el mensaje del reintento
    # tiene que ser preciso, no largo.
    parts = []
    for err in errors():
        field = ".".join(str(loc) for loc in err.get("loc", ())) or "(raíz)"
        parts.append(f"{field}: {err.get('msg', 'inválido')}")
    return "; ".join(parts) or str(exc)


def blocked_result() -> TriageResult:
    """Respuesta usada cuando un guardrail bloquea la consulta.

    Un bloqueo también respeta el contrato: quien consume el servicio no
    debería necesitar un camino especial para manejarlo. ``confidence = 0.0``
    y la escalada a humano son la señal de que el sistema no resolvió el caso.

    El motivo del bloqueo no va acá: va al log de métricas, porque es
    observabilidad y no una acción que el agente pueda ejecutar.
    """
    return TriageResult(
        answer=(
            "No puedo procesar esta consulta de forma automática. "
            "La derivo a un agente de soporte para que la revise."
        ),
        confidence=0.0,
        category="other",
        actions=[Accion.ESCALAR_A_AGENTE_HUMANO],
    )
