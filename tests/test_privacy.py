"""Tests de redacción de datos personales."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.privacy import (  # noqa: E402
    anonimizar,
    detectar,
    enmascarar_dejando_cola,
    luhn_ok,
    postprocesar,
    preprocesar,
    redactar,
)


@pytest.mark.parametrize(
    "numero,esperado",
    [
        ("4111111111111111", True),   # Visa de prueba
        ("5500000000000004", True),   # Mastercard de prueba
        ("1234567890123456", False),  # pasa el patrón, falla Luhn
        ("1234567890123456789", False),
        ("12345", False),             # demasiado corto
    ],
)
def test_luhn(numero, esperado):
    assert luhn_ok(numero) is esperado


def test_redacta_tarjeta_valida_y_deja_los_ultimos_cuatro():
    salida = redactar("me cobraron a la 4111 1111 1111 1111 dos veces")
    assert "4111 1111" not in salida
    assert salida.endswith("dos veces")
    assert "1111" in salida


def test_no_redacta_numero_largo_que_no_es_tarjeta():
    """Sin Luhn, un número de factura o un NIT quedarían enmascarados."""
    texto = "el pedido 1234567890123456789 esta demorado"
    assert redactar(texto) == texto
    assert detectar(texto) == []


@pytest.mark.parametrize(
    "texto,marca",
    [
        ("mi mail es a@b.com", "[email-redactado]"),
        ("llamame al +57 301 560 6277", "[telefono-redactado]"),
        ("el server 192.168.1.44 no responde", "[ip-redactada]"),
        ("mi password: Sup3rSecreto", "[secreto-redactado]"),
        ("la key sk-abc123def456ghi789jkl0", "[clave-redactada]"),
    ],
)
def test_redacta_cada_tipo(texto, marca):
    assert marca in redactar(texto)


def test_deteccion_no_duplica_tarjeta_como_telefono():
    """Los dígitos de una tarjeta también matchean el patrón telefónico.

    detectar() tiene que recorrer los patrones en el mismo orden que
    redactar() y consumir lo que encuentra, porque lo que se detecta es lo
    que queda en el log de métricas.
    """
    assert detectar("tarjeta 4111 1111 1111 1111") == ["identificador_de_pago"]


def test_enmascarar_dejando_cola():
    assert enmascarar_dejando_cola("4111111111111111") == "••••••••••••1111"
    assert enmascarar_dejando_cola("123") == "•••"


def test_preprocesar_recorta_y_devuelve_los_tipos():
    texto, tipos = preprocesar("mail a@b.com " + "x" * 5000, max_chars=100)
    assert len(texto) <= 100
    assert "email" in tipos


def test_postprocesar_bloquea_identificador_de_pago():
    _, tipos, bloquear = postprocesar("la tarjeta 4111 1111 1111 1111")
    assert bloquear is True
    assert "identificador_de_pago" in tipos


def test_postprocesar_enmascara_email_sin_bloquear():
    texto, tipos, bloquear = postprocesar("escribile a soporte@otro.com")
    assert bloquear is False
    assert "soporte@otro.com" not in texto
    assert tipos == ["email"]


def test_anonimizar_es_estable_y_no_reversible():
    uno = anonimizar("cliente-9931")
    assert uno == anonimizar("cliente-9931")
    assert uno != anonimizar("cliente-9932")
    assert "cliente" not in uno
