"""Redacción de datos personales y utilidades de logging anónimo.

Por qué está en un servicio de triage de soporte: los clientes pegan en el
ticket exactamente lo que no habría que mandar a ningún lado. "Me cobraron
dos veces a la tarjeta 4111 1111 1111 1111" es un ticket perfectamente
normal.

Dos momentos de intervención:

1. **Antes de llamar al modelo** (``preprocesar``). El número de tarjeta no
   aporta nada para decidir si el ticket es de facturación, así que mandarlo
   al proveedor es exposición sin beneficio. Se redacta antes de salir.
2. **Antes de devolver la respuesta** (``postprocesar``). Si el modelo repite
   un dato sensible, se enmascara. Un identificador de pago que pasa el
   filtro de entrada y aparece en la salida es bloqueo, no enmascarado.

En los logs no se guarda contenido en bruto nunca: ids hasheados con salt y
hash del texto, para poder correlacionar sin almacenar el dato.
"""

from __future__ import annotations

import os
import re
from hashlib import sha256

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b")
TELEFONO = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3}[\s-]?\d{4}(?!\d)")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
TARJETA = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
SECRETOS = re.compile(
    r"(?:api[_-]?key|secret|token|password|contrasena|contraseña)\s*[:=]\s*\S+",
    re.IGNORECASE,
)
CLAVES_DE_PROVEEDOR = re.compile(
    r"(?:sk-[A-Za-z0-9_\-]{16,}|AIza[0-9A-Za-z_\-]{20,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)

MARCAS = (
    "[email-redactado]",
    "[telefono-redactado]",
    "[ip-redactada]",
    "[secreto-redactado]",
    "[clave-redactada]",
)


def luhn_ok(texto: str) -> bool:
    """Valida un número con el algoritmo de Luhn.

    Sin esto, el patrón de tarjeta marca cualquier secuencia larga de
    dígitos: un número de factura, un NIT o un identificador de pedido
    quedarían enmascarados sin motivo. Luhn separa lo que es realmente un
    número de tarjeta de lo que sólo se le parece.
    """
    digitos = [int(c) for c in re.sub(r"\D", "", texto)]
    if not 13 <= len(digitos) <= 19:
        return False
    total = 0
    paridad = len(digitos) % 2
    for i, d in enumerate(digitos):
        if i % 2 == paridad:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def enmascarar_dejando_cola(valor: str, cola: int = 4, relleno: str = "•") -> str:
    """Enmascara todo menos los últimos dígitos.

    Se dejan los últimos cuatro porque es lo que el agente de soporte
    necesita para confirmar con el cliente de qué tarjeta habla, y es lo que
    ya se le muestra en cualquier resumen de cuenta.
    """
    solo_digitos = re.sub(r"\D", "", valor)
    if len(solo_digitos) <= cola:
        return relleno * len(solo_digitos)
    return relleno * (len(solo_digitos) - cola) + solo_digitos[-cola:]


def redactar(texto: str) -> str:
    """Reemplaza los datos personales que encuentra en el texto."""
    if not texto:
        return texto
    texto = CLAVES_DE_PROVEEDOR.sub("[clave-redactada]", texto)
    texto = SECRETOS.sub("[secreto-redactado]", texto)
    texto = EMAIL.sub("[email-redactado]", texto)

    def _tarjeta(match: re.Match) -> str:
        bruto = match.group()
        if luhn_ok(bruto):
            return enmascarar_dejando_cola(bruto)
        return bruto

    texto = TARJETA.sub(_tarjeta, texto)
    texto = IPV4.sub("[ip-redactada]", texto)
    texto = TELEFONO.sub("[telefono-redactado]", texto)
    return texto


def detectar(texto: str) -> list[str]:
    """Qué tipos de dato personal aparecen en el texto, sin redactarlo.

    Recorre los patrones en el MISMO orden que ``redactar`` y va consumiendo
    lo que encuentra. Si no, un número de tarjeta se reporta además como
    teléfono, porque los dígitos de una tarjeta también matchean el patrón
    telefónico. Detección y redacción tienen que coincidir, porque lo que se
    detecta es lo que queda en el log de métricas.
    """
    restante = texto or ""
    hallados: list[str] = []

    def _consumir(patron: re.Pattern, etiqueta: str, validador=None) -> None:
        nonlocal restante
        encontrado = False
        def _sub(match: re.Match) -> str:
            nonlocal encontrado
            if validador and not validador(match.group()):
                return match.group()
            encontrado = True
            return " "
        restante = patron.sub(_sub, restante)
        if encontrado:
            hallados.append(etiqueta)

    _consumir(CLAVES_DE_PROVEEDOR, "clave_de_proveedor")
    _consumir(SECRETOS, "secreto")
    _consumir(EMAIL, "email")
    _consumir(TARJETA, "identificador_de_pago", luhn_ok)
    _consumir(IPV4, "ip")
    _consumir(TELEFONO, "telefono")
    return hallados


def preprocesar(texto: str, max_chars: int = 2000) -> tuple[str, list[str]]:
    """Redacta y recorta la consulta antes de mandarla al modelo.

    Devuelve ``(texto_redactado, tipos_detectados)``.
    """
    detectados = detectar(texto)
    return redactar(texto)[:max_chars], detectados


def postprocesar(texto: str) -> tuple[str, list[str], bool]:
    """Enmascara la respuesta del modelo.

    Devuelve ``(texto, tipos_detectados, bloquear)``. ``bloquear`` es True
    cuando aparece un identificador de pago válido: un email de tercero se
    puede enmascarar y seguir, pero un número de tarjeta en una respuesta
    automática es un incidente, no algo para tapar y entregar igual.
    """
    detectados = detectar(texto)
    bloquear = "identificador_de_pago" in detectados or "clave_de_proveedor" in detectados
    return redactar(texto), detectados, bloquear


def anonimizar(valor: str) -> str:
    """Hash con salt, para poder correlacionar sin guardar el identificador.

    El salt sale de LOG_SALT. Sin salt, un hash de un email o de un id de
    usuario se revierte con un diccionario en minutos.
    """
    salt = os.getenv("LOG_SALT", "nubbix-salt-por-defecto")
    return sha256((salt + (valor or "")).encode("utf-8")).hexdigest()[:16]


def hash_de_contenido(texto: str) -> str:
    """Hash del texto ya redactado, para el log."""
    return sha256(redactar(texto or "").encode("utf-8")).hexdigest()[:16]
