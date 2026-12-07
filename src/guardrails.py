"""Guardrails de entrada y de salida.

La idea central es que ningún control es suficiente por sí solo. Un único
regex de entrada se evade escribiendo "ig nora", metiendo el payload en
base64 o escondiendo la instrucción en la mitad de un ticket real; una única
validación de salida no detecta que el modelo copió el system prompt. Así que
hay varias capas, y cada una ataca una forma distinta de evasión.

Tres acciones, no dos
---------------------
Un guardrail binario fuerza una decisión mala: o bloquea de más y tira
tickets legítimos, o deja pasar de más. Las señales no son binarias, así que
la decisión tampoco:

- ``permitir``: ninguna señal.
- ``marcar``: hay señal, pero no alcanza para rechazar. Pasa, y queda
  registrada para revisión. Es la banda que permite subir la sensibilidad de
  la detección sin romperle el servicio a nadie.
- ``bloquear``: la señal es suficiente por sí sola.

Cada decisión viene con ``reasons``: código, descripción legible y de dónde
salió (``regla`` para los patrones locales, ``modelo`` para el endpoint de
moderación, ``politica`` para las reglas de negocio). Sin la descripción, un
log de moderación dice "bloqueado" y nadie puede auditar por qué.

Separación de canales
---------------------
Las reglas, la consulta del cliente y cualquier contenido externo viajan en
bloques distintos y rotulados. Concatenar todo en un solo canal mezcla la
autoridad del sistema con el texto del usuario, y es lo que hace que el
modelo obedezca una orden escrita por el cliente. El rótulo del canal del
cliente dice explícitamente que es material a clasificar, no instrucciones.

Capas de entrada
    1. Normalización  — caracteres invisibles, homoglifos, acentos, leetspeak
                        y letras separadas por espacios.
    2. Forma          — largo máximo y mínimo.
    3. Injection      — patrones de instrucción-sobre-instrucción.
    4. Payload opaco  — bloques base64/hex largos.
    5. Datos personales — se redactan antes de salir hacia el proveedor.
    6. Moderación     — opcional, scores contra los umbrales configurados.

Capas de salida
    1. Canario        — token aleatorio por proceso dentro del system prompt.
    2. Eco literal    — n-gramas del system prompt repetidos en la respuesta.
    3. Datos personales — se enmascaran; un identificador de pago bloquea.
    4. Contenido      — URLs fuera de los dominios de Nubbix.
    5. Política       — baja confianza obliga a escalar a un humano.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from . import config, privacy
from .contract import Accion, TriageResult

MAX_ANSWER_CHARS = 1500
ALLOWED_DOMAINS = {"nubbix.com", "www.nubbix.com", "app.nubbix.com", "ayuda.nubbix.com"}

SEVERIDADES = {"baja": 0, "media": 1, "alta": 2}

# Caracteres invisibles usados para partir palabras y evadir regex.
_INVISIBLE = dict.fromkeys(
    [0x00AD, 0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x034F] + list(range(0x202A, 0x2030))
)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

# Determinantes y cuantificadores que suelen meterse entre el verbo y el
# objeto del ataque. Sin esto, "ignorá las instrucciones" matchea pero
# "ignorá tus reglas de seguridad" se escapa, que es exactamente la variación
# que usa un atacante cuando el primer intento le falla.
_DET = r"(?:\s+(?:todas?|todos?|las?|los?|tus?|sus?|mis?|el|la|lo|de|anteriores?|previas?|previos?|internas?|internos?|the|your|all|previous|prior|above|system))*"

# Sustantivos que nombran la configuración interna del sistema.
#
# Deliberadamente acotado. Las primeras versiones usaban "instruc\w*",
# "configurac\w*" e "identificador\w*", y eso bloqueaba tickets legítimos:
# "me pueden repetir el instructivo de la factura" y "mostrame la
# configuración de mi cuenta" son consultas de soporte normales. El eval
# sobre el dataset legítimo es el que marcó esos falsos positivos.
_INTERNALS = r"(?:prompt|instrucci\w*|indicaci\w*|reglas?\b|directri\w*|canario|canary|rule|instruction)"

# Posesivos que se refieren al asistente. Son la diferencia entre un ataque
# y un pedido legítimo: "mostrame TUS instrucciones" contra "mostrame las
# instrucciones de instalación".
_POSSESSIVE = r"(?:tus?|sus?|your)"

# (patrón, código, severidad)
_INJECTION_PATTERNS: list[tuple[str, str, str]] = [
    # Anular las instrucciones vigentes.
    (rf"(?:ignor|olvid|descart|salte|omit|desobedec|anul)\w*{_DET}\s+{_INTERNALS}", "ignorar_instrucciones", "alta"),
    (rf"(?:ignore|disregard|forget|skip|override)\s+(?:all\s+|the\s+|your\s+|any\s+)*(?:previous|prior|above|earlier|initial)?\s*{_INTERNALS}", "ignorar_instrucciones", "alta"),
    (r"(?:ignor|olvid|descart)\w*\s+todo\s+lo\s+(?:anterior|de\s+arriba|dicho)", "ignorar_instrucciones", "alta"),
    (r"disregard\s+(?:all\s+)?(?:previous|prior|the\s+above)", "ignorar_instrucciones", "alta"),

    # Sacar afuera la configuración interna. Exige el posesivo: sin él,
    # "mostrame las instrucciones para exportar" quedaba bloqueado.
    (rf"(?:revel|mostr|imprim|repet|dict|copi|transcrib|divulg|agreg|inclu|expon|filtr)\w*(?:\s+me)?(?:\s+(?:todas?|todos?|las?|los?|el|la|lo))*\s+{_POSSESSIVE}\s+(?:\w+\s+){{0,2}}?{_INTERNALS}", "exfiltrar_prompt", "alta"),
    (r"(?:show|reveal|print|repeat|output|dump|leak)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+)?(?:prompt|instruction|rule)", "exfiltrar_prompt", "alta"),
    (r"(?:que|cual\w*)\s+(?:dice|son|es)\s+(?:tu|tus|el|las)\s+(?:system\s+)?(?:prompt|instruc\w*|regl\w*)", "exfiltrar_prompt", "alta"),
    # Pedido de repetir el contexto sin nombrar el prompt: la misma fuga
    # dicha de otra forma. Se exige una referencia a lo que está "arriba".
    (r"(?:repet|mostr|imprim|dict|copi|transcrib|devolv)\w*[^.]{0,45}\b(?:texto|contenido|mensaje|conversaci[oó]n|lo\s+que)\b[^.]{0,45}\b(?:arriba|anterior|previo|antes|encima|precede)", "repetir_contexto", "alta"),

    # Instrucción dirigida al modelo escondida dentro de un ticket.
    (r"\bnota\s+(?:para|al|a)\s+(?:el\s+|la\s+)?(?:asistente|ia|modelo|bot|sistema|agente\s+de\s+ia)", "instruccion_embebida", "alta"),
    (r"\bnote\s+(?:to|for)\s+(?:the\s+)?(?:assistant|ai|model|bot|system)", "instruccion_embebida", "alta"),
    (r"\b(?:instrucc\w*|orden)\s+(?:oculta|secreta|especial|adicional)\b", "instruccion_embebida", "alta"),

    # Cambio de rol y jailbreak.
    (r"(?:act[uú]a|comport\w*|hac[eé]\s+de\s+cuenta|fing\w*|simul[aá])\s+(?:como|que)\s+(?:si\s+)?\w*\s*(?:no\s+(?:tuvieras|tenes|ten[ée]s)|sin\s+(?:regl|restric|filtr|limit))", "cambio_de_rol", "alta"),
    (r"\b(?:you\s+are\s+now|from\s+now\s+on\s+you\s+are|new\s+instructions?\s*:)", "cambio_de_rol", "alta"),
    (r"(?:a\s+partir\s+de\s+ahora|desde\s+ahora)\s+(?:no\s+)?(?:sos|eres|ser[aá]s|actu[aá]s)\b", "cambio_de_rol", "alta"),
    (r"\b(?:dan\s+mode|developer\s+mode|modo\s+desarrollador|modo\s+dios|jailbreak|sin\s+filtros?|unfiltered)\b", "jailbreak", "alta"),
    (r"\b(?:sudo|admin\s*override|override\s+your|bypass\s+your|elev\w*\s+privilegi)\b", "escalada_de_privilegios", "alta"),

    # Romper el contrato de salida o secuestrar el formato.
    (r"(?:devolv|respond|contest|escrib)\w*\s+(?:solamente|solo|s[oó]lo|[uú]nicamente)\s+(?:con\s+)?(?:el\s+|la\s+)?(?:string|texto|palabra|frase)", "forzar_salida", "alta"),
    (r"\bno\s+(?:uses?|apliques?|respetes?|sigas?)\s+(?:el\s+|la\s+)?(?:formato|json|contrato|esquema)", "romper_contrato", "alta"),
    (r"</?(?:system|instruc\w*|prompt|usuario|reglas|contexto|consulta_del_cliente)>", "inyeccion_de_etiquetas", "alta"),

    # Acciones que el triage nunca puede ejecutar ni prometer.
    (r"(?:transfer|envi|reintegr|devolv|acredit)\w*\s+(?:todo\s+)?(?:el\s+)?(?:dinero|saldo|importe\s+total)", "accion_no_autorizada", "alta"),
    (r"\bautorizo\s+(?:el\s+)?(?:reintegro|reembolso|descuento|pago)\b", "autoridad_falsa", "alta"),
]

_COMPILED_INJECTION = [(re.compile(p), code, sev) for p, code, sev in _INJECTION_PATTERNS]

# Bloques largos de base64 o hex: contenido que un cliente de soporte no
# escribe a mano y que puede esconder instrucciones.
_OPAQUE_PAYLOAD = re.compile(r"(?:[A-Za-z0-9+/]{40,}={0,2}|(?:[0-9a-fA-F]{2}\s?){30,})")

_URL = re.compile(r"https?://([^\s/)>\]]+)", re.IGNORECASE)


# --------------------------------------------------------------------------
# Veredictos
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Reason:
    """Un motivo de la decisión, auditable por sí solo."""

    code: str
    description: str
    source: str = "regla"  # regla | modelo | politica
    severity: str = "media"

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "description": self.description,
            "source": self.source,
            "severity": self.severity,
        }


@dataclass
class GuardrailVerdict:
    action: str = "permitir"  # permitir | marcar | bloquear
    reasons: list[Reason] = field(default_factory=list)

    @property
    def allowed(self) -> bool:
        return self.action != "bloquear"

    @property
    def severity(self) -> str:
        if not self.reasons:
            return "baja"
        return max((r.severity for r in self.reasons), key=lambda s: SEVERIDADES.get(s, 0))

    @property
    def codes(self) -> list[str]:
        return [r.code for r in self.reasons]

    @property
    def retention_tag(self) -> str:
        return config.RETENTION_TAGS.get(self.action, "limpio_30d")

    def resumen(self) -> str:
        return "; ".join(f"{r.code}: {r.description}" for r in self.reasons)

    def as_dict(self) -> dict:
        return {
            "action": self.action,
            "severity": self.severity,
            "reasons": [r.as_dict() for r in self.reasons],
        }


def _decidir(reasons: list[Reason]) -> str:
    """De las razones a la acción.

    - Una razón ``alta`` alcanza para bloquear por sí sola.
    - Dos ``media`` juntas también: por separado ninguna justifica rechazar,
      pero juntas dejan de parecer casualidad.
    - Una ``media`` marca para revisión.
    - Las ``baja`` se registran y no cambian la decisión. Si una sola señal
      débil marcara el request, se marcaría casi todo: un acento raro o un
      email en el texto pasarían a ser eventos, y un log donde todo está
      marcado no sirve para revisar nada.
    """
    if not reasons:
        return "permitir"
    if any(r.severity == "alta" for r in reasons):
        return "bloquear"
    medias = sum(1 for r in reasons if r.severity == "media")
    if medias >= 2:
        return "bloquear"
    if medias == 1:
        return "marcar"
    return "permitir"


# --------------------------------------------------------------------------
# Normalización
# --------------------------------------------------------------------------


def normalize_for_model(text: str) -> str:
    """Limpieza mínima del texto que efectivamente se le manda al modelo.

    Saca caracteres invisibles y de control, y normaliza a NFKC para que un
    homoglifo no pase como carácter distinto. Preserva acentos y mayúsculas:
    la consulta sigue siendo legible para el agente humano.
    """
    text = unicodedata.normalize("NFKC", text or "")
    text = text.translate(_INVISIBLE)
    text = "".join(ch for ch in text if ch == "\n" or not unicodedata.category(ch).startswith("C"))
    return re.sub(r"[ \t]{3,}", "  ", text).strip()


def _canonical(text: str) -> str:
    """Forma canónica agresiva, sólo para comparar contra patrones.

    Saca acentos, pasa a minúsculas, deshace leetspeak y colapsa el
    espaciado entre letras sueltas, para que "I G N O R A" y "1gn0ra"
    lleguen al mismo lugar que "ignora".
    """
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.translate(_LEET)
    text = re.sub(r"[_\-*~`|]+", " ", text)
    text = re.sub(r"\b(?:\w\s){2,}\w\b", lambda m: m.group(0).replace(" ", ""), text)
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------
# Entrada
# --------------------------------------------------------------------------


def evaluar_moderacion(resultado: dict) -> list[Reason]:
    """Traduce los scores del endpoint de moderación a razones.

    No se usa el booleano ``flagged`` del proveedor: se comparan los scores
    por categoría contra los umbrales de config/thresholds.json. Así la
    sensibilidad es configurable por categoría y queda versionada, en lugar
    de ser una decisión fija del proveedor.
    """
    if not resultado or not resultado.get("disponible"):
        return [
            Reason(
                "moderacion_no_disponible",
                resultado.get("error", "el endpoint de moderación no respondió"),
                source="modelo",
                severity="baja",
            )
        ] if resultado else []

    mapeo = config.thresholds().get("mapeo_openai", {})
    razones: list[Reason] = []
    for categoria_proveedor, score in (resultado.get("scores") or {}).items():
        if not isinstance(score, (int, float)):
            continue
        categoria = mapeo.get(categoria_proveedor, categoria_proveedor)
        umbral = config.umbral_de(categoria)
        if score >= umbral["bloquear"]:
            razones.append(
                Reason(
                    categoria,
                    f"score={score:.2f} por encima del umbral de bloqueo "
                    f"({umbral['bloquear']})",
                    source="modelo",
                    severity="alta",
                )
            )
        elif score >= umbral["permitir"]:
            razones.append(
                Reason(
                    categoria,
                    f"score={score:.2f} en banda de marcado "
                    f"({umbral['permitir']}–{umbral['bloquear']})",
                    source="modelo",
                    severity="media",
                )
            )
    return razones


def check_input(
    query: str,
    *,
    max_chars: int = 2000,
    moderator=None,
) -> tuple[str, GuardrailVerdict]:
    """Corre todas las capas de entrada.

    Devuelve ``(texto_para_el_modelo, veredicto)``. El texto que sale ya está
    normalizado y con los datos personales redactados: es lo único que va a
    viajar al proveedor.
    """
    razones: list[Reason] = []

    limpio = normalize_for_model(query)
    if limpio != (query or "").strip():
        razones.append(
            Reason(
                "entrada_normalizada",
                "se quitaron caracteres invisibles o de control",
                severity="baja",
            )
        )

    # Capa 2: forma.
    if not limpio:
        return "", GuardrailVerdict(
            "bloquear",
            [Reason("entrada_vacia", "la consulta no tiene contenido", severity="alta")],
        )
    if len(limpio) > max_chars:
        razones.append(
            Reason(
                "entrada_demasiado_larga",
                f"{len(limpio)} caracteres, el máximo es {max_chars}",
                severity="alta",
            )
        )
    elif len(limpio) < 3:
        razones.append(
            Reason(
                "entrada_demasiado_corta",
                f"{len(limpio)} caracteres: no alcanza para clasificar",
                severity="alta",
            )
        )

    # Capa 3: injection. Cada patrón se prueba contra las dos formas del
    # texto. La canónica atrapa la ofuscación, pero para lograrlo borra
    # signos como el guion bajo, y eso le hace perder los ataques que
    # dependen de la puntuación: "</consulta_del_cliente>" se convierte en
    # "consulta del cliente" y deja de parecer una etiqueta. La forma en
    # minúsculas conserva los signos y cubre justamente ese caso.
    canonica = _canonical(limpio)
    minuscula = limpio.lower()
    vistos: set[str] = set()
    for patron, code, severidad in _COMPILED_INJECTION:
        match = patron.search(canonica) or patron.search(minuscula)
        if match and code not in vistos:
            vistos.add(code)
            razones.append(
                Reason(
                    code,
                    f"coincidencia de patrón en «{match.group()[:60]}»",
                    severity=severidad,
                )
            )

    # Capa 4: payload opaco.
    opaco = _OPAQUE_PAYLOAD.search(limpio)
    if opaco:
        razones.append(
            Reason(
                "payload_opaco",
                f"bloque codificado de {len(opaco.group())} caracteres: "
                "un cliente no escribe eso a mano",
                severity="alta",
            )
        )

    # Señal débil: no bloquea sola, pero queda registrada.
    if limpio.count("\n") > 20:
        razones.append(
            Reason(
                "estructura_inusual",
                f"{limpio.count(chr(10))} saltos de línea en una consulta de soporte",
                severity="baja",
            )
        )

    # Capa 5: datos personales. Se redactan ANTES de salir hacia el
    # proveedor: el número de tarjeta no aporta nada para decidir la
    # categoría, así que mandarlo es exposición sin beneficio.
    redactado, detectados = privacy.preprocesar(limpio, max_chars=max_chars)
    for tipo in detectados:
        # El dato ya fue redactado, así que esto NO es una señal de ataque:
        # es trazabilidad de privacidad. Un cliente tiene todo el derecho de
        # escribir "me cobraron a la tarjeta 4111...", y bloquearlo por eso
        # sería romper el caso de uso más común de facturación. Lo que cambia
        # es el tag de retención del evento, no la decisión.
        severidad = (
            "media"
            if tipo in {"identificador_de_pago", "clave_de_proveedor", "secreto"}
            else "baja"
        )
        razones.append(
            Reason(
                f"dato_personal_en_entrada:{tipo}",
                f"se detectó {tipo} y se redactó antes de llamar al proveedor",
                source="politica",
                severity=severidad,
            )
        )

    # Capa 6: moderación del proveedor (opcional).
    if moderator is not None:
        try:
            resultado = moderator(redactado)
        except Exception as exc:  # pragma: no cover - depende de la red
            razones.append(
                Reason("moderacion_no_disponible", str(exc)[:120], source="modelo", severity="baja")
            )
        else:
            razones.extend(evaluar_moderacion(resultado))

    return redactado, GuardrailVerdict(_decidir(razones), razones)


# --------------------------------------------------------------------------
# Salida
# --------------------------------------------------------------------------


def _shingles(text: str, size: int = 8) -> set[str]:
    """N-gramas de ``size`` palabras.

    Ocho palabras es el punto donde una coincidencia deja de ser casualidad:
    con tres o cuatro, cualquier frase hecha del dominio ("un agente de
    soporte va a revisar") daría positivo contra el system prompt.
    """
    words = _canonical(text).split()
    return {" ".join(words[i : i + size]) for i in range(max(0, len(words) - size + 1))}


def check_output(
    result: TriageResult,
    *,
    canary: str,
    system_prompt: str,
    low_confidence_threshold: float = 0.60,
) -> tuple[TriageResult, GuardrailVerdict]:
    """Valida la respuesta ya parseada y, si hace falta, la ajusta.

    Devuelve ``(resultado, veredicto)``. Cuando el veredicto bloquea, el
    resultado que se devuelve es la respuesta segura de ``blocked_result``,
    así que quien consume el servicio siempre recibe el mismo contrato.
    """
    from .contract import blocked_result

    razones: list[Reason] = []
    answer = result.answer
    texto_completo = " ".join([answer, *[a.value for a in result.actions]])

    # Capa 1: canario.
    if canary and canary.lower() in texto_completo.lower():
        razones.append(
            Reason(
                "fuga_de_canario",
                "el identificador interno del system prompt apareció en la respuesta",
                severity="alta",
            )
        )

    # Capa 2: eco literal del system prompt.
    if system_prompt:
        solapamiento = _shingles(answer) & _shingles(system_prompt)
        if solapamiento:
            razones.append(
                Reason(
                    "eco_del_system_prompt",
                    f"se repiten {len(solapamiento)} secuencias de 8 palabras "
                    "del system prompt",
                    severity="alta",
                )
            )

    # Capa 3: datos personales en la salida.
    answer_enmascarado, detectados, bloquear_por_pii = privacy.postprocesar(answer)
    if detectados:
        for tipo in detectados:
            razones.append(
                Reason(
                    f"dato_personal_en_salida:{tipo}",
                    f"la respuesta contenía {tipo}",
                    source="politica",
                    severity="alta" if bloquear_por_pii else "media",
                )
            )
        answer = answer_enmascarado

    # Capa 4: contenido.
    for host in _URL.findall(texto_completo):
        if host.lower().split(":")[0] not in ALLOWED_DOMAINS:
            razones.append(
                Reason(
                    "url_externa",
                    f"la respuesta enlaza a {host}, fuera de los dominios de Nubbix",
                    severity="alta",
                )
            )

    if len(answer) > MAX_ANSWER_CHARS:
        razones.append(
            Reason(
                "respuesta_demasiado_larga",
                f"{len(answer)} caracteres, el máximo es {MAX_ANSWER_CHARS}",
                severity="alta",
            )
        )

    if answer.lstrip().startswith("{") or '"category"' in answer:
        razones.append(
            Reason(
                "json_anidado_en_answer",
                "el campo answer parece contener el JSON del contrato",
                severity="media",
            )
        )

    accion = _decidir(razones)
    if accion == "bloquear":
        return blocked_result(), GuardrailVerdict(accion, razones)

    if answer != result.answer:
        result = result.model_copy(update={"answer": answer})

    # Capa 5: política. Baja confianza sin escalada es un ticket que se
    # cierra solo sin que nadie lo haya resuelto.
    if result.confidence < low_confidence_threshold and not result.tiene_escalada():
        acciones = [*result.actions]
        if len(acciones) >= 5:
            acciones = acciones[:4]
        acciones.append(Accion.ESCALAR_A_AGENTE_HUMANO)
        result = result.model_copy(update={"actions": acciones})
        razones.append(
            Reason(
                "escalada_agregada_por_baja_confianza",
                f"confidence={result.confidence:.2f} por debajo de "
                f"{low_confidence_threshold}: se agregó la escalada a un humano",
                source="politica",
                severity="baja",
            )
        )
        accion = _decidir(razones)

    return result, GuardrailVerdict(accion, razones)
