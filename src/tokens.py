"""Conteo de tokens.

Cada proveedor tokeniza con su propio tokenizer: el mismo texto no cuesta la
misma cantidad de tokens en OpenAI que en Gemini. Así que este módulo no
intenta dar un número universal; da el número del proveedor que se le pida,
y devuelve None cuando no hay forma local de calcularlo.

Para qué sirve, concretamente:

1. **Estimar el costo antes de llamar.** Permite rechazar una consulta
   demasiado larga sin pagarla.
2. **Auditar lo que informa el proveedor.** El log guarda los tokens
   estimados localmente junto a los que reportó la API. Si se separan mucho,
   algo cambió del lado del proveedor y las métricas históricas dejan de ser
   comparables.
3. **Entender el costo del idioma.** El español consume más tokens que el
   inglés para el mismo contenido, y Nubbix opera en español: eso es un
   sobrecosto estructural, no un detalle.
"""

from __future__ import annotations

import functools

# Encoding por familia de modelos de OpenAI. o200k_base cubre gpt-4o,
# gpt-4o-mini y gpt-4.1; cl100k_base es el de la generación anterior.
_ENCODING_POR_PREFIJO = {
    "gpt-4o": "o200k_base",
    "gpt-4.1": "o200k_base",
    "gpt-4-": "cl100k_base",
    "gpt-3.5": "cl100k_base",
}
_ENCODING_POR_DEFECTO = "o200k_base"


def _encoding_para(modelo: str) -> str:
    for prefijo, encoding in _ENCODING_POR_PREFIJO.items():
        if modelo.startswith(prefijo):
            return encoding
    return _ENCODING_POR_DEFECTO


@functools.lru_cache(maxsize=8)
def _encoder(nombre: str):
    import tiktoken

    return tiktoken.get_encoding(nombre)


def contar_tokens_openai(texto: str, modelo: str = "gpt-4o-mini") -> int | None:
    """Tokens de un texto según el tokenizer de OpenAI.

    tiktoken es específico de OpenAI: este número no aplica a Gemini ni a
    ningún otro proveedor.
    """
    if not texto:
        return 0
    try:
        return len(_encoder(_encoding_para(modelo)).encode(texto))
    except Exception:
        # tiktoken no instalado o encoding desconocido. El conteo es una
        # ayuda, no un requisito del flujo: se sigue sin él.
        return None


def comparar_idiomas(texto_es: str, texto_en: str, modelo: str = "gpt-4o-mini") -> dict:
    """Compara el costo en tokens del mismo contenido en español y en inglés.

    Lo usa el README para justificar por qué el sobrecosto del idioma es un
    dato de diseño en un producto que atiende a LATAM.
    """
    es = contar_tokens_openai(texto_es, modelo)
    en = contar_tokens_openai(texto_en, modelo)
    if es is None or en is None or not en:
        return {"disponible": False}
    return {
        "disponible": True,
        "tokens_es": es,
        "tokens_en": en,
        "sobrecosto_es": round((es / en - 1) * 100, 1),
    }
