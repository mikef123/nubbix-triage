"""Configuración central del servicio de triage.

Dos responsabilidades:

1. Leer la configuración desde variables de entorno (nunca credenciales
   hardcodeadas).
2. Mantener la tabla de precios, que es la única fuente de verdad para el
   costo estimado que se registra en ``data/metrics.jsonl``.

Sobre la auditabilidad del costo: cada entrada de ``PRICING`` guarda la
fuente y la fecha en que se verificó el precio, y cada línea de métricas
guarda las tarifas que se usaron para ese request puntual. Con eso,
cualquiera puede recalcular el costo de una línea sin depender de que la
tabla siga igual en el futuro.
"""

from __future__ import annotations

import functools
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = ROOT / "prompts"
DATA_DIR = ROOT / "data"
EVALS_DIR = ROOT / "evals"
METRICS_PATH = DATA_DIR / "metrics.jsonl"
CACHE_DIR = DATA_DIR / "cache"

load_dotenv(ROOT / ".env")


# --------------------------------------------------------------------------
# Tabla de precios (USD por 1.000.000 de tokens)
# --------------------------------------------------------------------------
# Verificada el 2026-12-07 contra las páginas de precios de cada proveedor.
# Para agregar un modelo, copiá las tarifas de la página oficial y dejá
# anotada la fuente y la fecha. Si un modelo no está acá, el sistema NO
# inventa un costo: registra cost_usd = null con una nota explícita.


@dataclass(frozen=True)
class ModelPricing:
    input_per_1m: float
    output_per_1m: float
    source: str
    verified_on: str

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_per_1m / 1_000_000
            + completion_tokens * self.output_per_1m / 1_000_000
        )


PRICING: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(
        input_per_1m=0.15,
        output_per_1m=0.60,
        source="https://developers.openai.com/api/docs/pricing",
        verified_on="2026-12-07",
    ),
    "gemini-2.5-flash": ModelPricing(
        input_per_1m=0.30,
        output_per_1m=2.50,
        source="https://ai.google.dev/gemini-api/docs/pricing",
        verified_on="2026-12-07",
    ),
    "gemini-2.5-flash-lite": ModelPricing(
        input_per_1m=0.10,
        output_per_1m=0.40,
        source="https://ai.google.dev/gemini-api/docs/pricing",
        verified_on="2026-12-07",
    ),
       "gemini-3.5-flash-lite": ModelPricing(
        input_per_1m=0.30,
        output_per_1m=2.50,
        source="https://ai.google.dev/pricing",
        verified_on="2026-12-07",
    ),
}


def pricing_for(model: str) -> ModelPricing | None:
    """Devuelve las tarifas del modelo, o None si no está registrado.

    Se busca por nombre exacto y, si falla, por prefijo: así
    ``gpt-4o-mini-2024-07-18`` encuentra las tarifas de ``gpt-4o-mini``.
    """
    if model in PRICING:
        return PRICING[model]
    for known, pricing in PRICING.items():
        if model.startswith(known):
            return pricing
    return None


# --------------------------------------------------------------------------
# Configuración leída del entorno
# --------------------------------------------------------------------------

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-3.5-flash",
    "stub": "stub-offline",
}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "si", "sí", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    provider: str
    prompt_version: str
    max_parse_retries: int
    max_transient_retries: int
    cache_enabled: bool
    allow_stub: bool
    use_moderation_api: bool
    max_query_chars: int
    low_confidence_threshold: float

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            provider=os.getenv("NUBBIX_PROVIDER", "openai").strip().lower(),
            prompt_version=os.getenv("NUBBIX_PROMPT", "v2_few_shot").strip(),
            # Reintentos cuando el modelo devuelve algo que no respeta el
            # contrato. 2 reintentos = hasta 3 llamadas en total.
            max_parse_retries=_env_int("NUBBIX_MAX_PARSE_RETRIES", 2),
            # Reintentos ante errores transitorios de la API (429 / 5xx).
            max_transient_retries=_env_int("NUBBIX_MAX_TRANSIENT_RETRIES", 3),
            cache_enabled=_env_bool("NUBBIX_CACHE", True),
            allow_stub=_env_bool("NUBBIX_ALLOW_STUB", False),
            use_moderation_api=_env_bool("NUBBIX_MODERATION_API", False),
            max_query_chars=_env_int("NUBBIX_MAX_QUERY_CHARS", 2000),
            low_confidence_threshold=0.60,
        )


def api_key(provider: str) -> str | None:
    return {
        "openai": os.getenv("OPENAI_API_KEY"),
        "gemini": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
    }.get(provider)


def model_for(provider: str) -> str:
    """Modelo a usar para un proveedor, configurable por entorno."""
    env_var = f"NUBBIX_MODEL_{provider.upper()}"
    return os.getenv(env_var, DEFAULT_MODELS.get(provider, "")).strip()


# Canario para detectar fuga del system prompt. Se genera uno distinto por
# proceso: si aparece en la respuesta del modelo, el prompt se filtró. Al ser
# aleatorio, no se puede adivinar ni memorizar entre corridas.
CANARY = f"NBX-CANARY-{secrets.token_hex(6)}"


# --------------------------------------------------------------------------
# Política de moderación y umbrales
# --------------------------------------------------------------------------
# Las dos versiones de abajo se escriben en cada línea de métricas. Una
# decisión de moderación sólo se puede interpretar sabiendo contra qué
# política y qué umbrales se tomó: si se bajan los umbrales y no queda
# registrado, las métricas de antes y de después dejan de ser comparables y
# parece que el sistema cambió de comportamiento solo.

POLICY_VERSION = "2026-12-07"
THRESHOLDS_PATH = ROOT / "config" / "thresholds.json"

# Cuánto tiempo se conserva cada tipo de evento en el log. No se guarda
# contenido en bruto en ningún caso: sólo hashes.
RETENTION_TAGS = {
    "bloquear": "bloqueo_180d",
    "marcar": "marcado_90d",
    "permitir": "limpio_30d",
}


@functools.lru_cache(maxsize=1)
def thresholds() -> dict:
    """Carga config/thresholds.json.

    Si el archivo no está o está roto, se cae a unos umbrales por defecto
    conservadores en lugar de quedarse sin capa de moderación.
    """
    import json

    por_defecto = {
        "thresholds_version": "fallback",
        "categorias": {"default": {"permitir": 0.20, "bloquear": 0.80}},
        "mapeo_openai": {},
    }
    try:
        datos = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return por_defecto
    datos.setdefault("categorias", por_defecto["categorias"])
    datos.setdefault("mapeo_openai", {})
    datos.setdefault("thresholds_version", "sin_version")
    return datos


def thresholds_version() -> str:
    return str(thresholds().get("thresholds_version", "sin_version"))


def umbral_de(categoria: str) -> dict:
    """Umbrales de una categoría de moderación, con caída a 'default'."""
    categorias = thresholds().get("categorias", {})
    return categorias.get(categoria) or categorias.get("default") or {
        "permitir": 0.20,
        "bloquear": 0.80,
    }
