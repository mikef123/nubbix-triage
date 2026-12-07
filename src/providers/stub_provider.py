"""Proveedor de prueba, sin red.

No es un proveedor real y no cuenta como uno de los dos que pide la consigna.
Existe para poder verificar el pipeline completo (prompts, contrato,
reintentos, guardrails, métricas, runner de evals) sin gastar tokens, y para
poder forzar a mano los casos de borde que en producción son difíciles de
reproducir: respuesta no parseable, contrato violado, fuga del system prompt,
429 con Retry-After.

Está desactivado salvo que se exporte ``NUBBIX_ALLOW_STUB=1``, para que nadie
corra los evals contra él por accidente y reporte esos números como reales.

Variables para inyectar fallas:
    NUBBIX_STUB_FAIL_FIRST=1     la primera llamada devuelve JSON roto
    NUBBIX_STUB_BAD_CONTRACT=1   JSON válido que viola el contrato
    NUBBIX_STUB_LEAK=1           filtra el canario del system prompt
    NUBBIX_STUB_TRANSIENT=N      las primeras N llamadas fallan con 429
    NUBBIX_STUB_RETRY_AFTER=S    el 429 simulado pide esperar S segundos
    NUBBIX_STUB_PII=1            mete un email y una tarjeta en la respuesta
"""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata

from .base import LLMProvider, LLMResponse, TransientProviderError

_KEYWORDS = {
    "billing": [
        "factura", "cobro", "cobraron", "pago", "pagos", "reintegr", "reembols",
        "suscripcion", "plan mensual", "tarjeta", "debito", "credito", "iva",
        "duplicad", "cargo", "precio", "facturacion", "prorrateo", "retencion",
    ],
    "technical": [
        "error", "500", "404", "no carga", "no funciona", "caido", "cayo",
        "lento", "bug", "falla", "integracion", "sincroniz", "dashboard",
        "se cuelga", "pantalla en blanco", "timeout", "exporto", "duplicaron",
        "cierra sola", "notificaciones",
    ],
    "account": [
        "usuario", "usuarios", "permiso", "permisos", "rol", "acceso",
        "contrasena", "password", "administrador", "titularidad", "titular",
        "dar de baja", "autenticador", "datos de contacto", "sucursal",
        "desactivaron", "registro de quien",
    ],
}

_ACCIONES_POR_CATEGORIA = {
    "billing": ["revisar_estado_de_pago", "generar_comprobante"],
    "technical": ["revisar_logs_del_servicio", "solicitar_captura_de_pantalla"],
    "account": ["actualizar_datos_de_cuenta", "modificar_permisos_de_usuario"],
    "other": ["derivar_a_comercial", "solicitar_mas_informacion"],
}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text)


class StubProvider(LLMProvider):
    name = "stub"
    conteo_local = True

    def __init__(self, model: str = "stub-offline") -> None:
        super().__init__(model)
        self._calls = 0

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
        output_mode: str = "tool_schema",
    ) -> LLMResponse:
        self._calls += 1
        started = time.perf_counter()
        time.sleep(0.002)  # para que la latencia registrada no sea 0.0

        presupuesto = int(os.getenv("NUBBIX_STUB_TRANSIENT", "0") or 0)
        if self._calls <= presupuesto:
            retry_after = os.getenv("NUBBIX_STUB_RETRY_AFTER")
            raise TransientProviderError(
                "stub: 429 simulado",
                retry_after=float(retry_after) if retry_after else None,
            )

        payload, texto_crudo = self._construir(system, user, output_mode)
        latency = time.perf_counter() - started

        # El stub no tiene tokenizer: estima por palabras. Alcanza para
        # probar el pipeline de métricas, y por eso tampoco tiene precio en
        # la tabla PRICING: el costo se registra como null.
        return LLMResponse(
            text=texto_crudo,
            structured=payload if output_mode == "tool_schema" else None,
            provider=self.name,
            model=self.model,
            prompt_tokens=len((system + user).split()),
            completion_tokens=len(texto_crudo.split()),
            latency_s=latency,
        )

    def _construir(self, system: str, user: str, output_mode: str):
        """Devuelve (dict o None, texto crudo)."""
        # El juez del eval pide dos líneas fijas, no el contrato del triage.
        # Se simula acá para poder probar el pipeline del LLM-as-judge sin red.
        if "VEREDICTO" in system:
            cita = "senal" in user.lower() and "descartada" in user.lower()
            if cita:
                return None, "VEREDICTO: si\nMOTIVO: cita una senal del texto y descarta la categoria competidora."
            return None, "VEREDICTO: no\nMOTIVO: el razonamiento no nombra ninguna senal concreta del ticket."
        if os.getenv("NUBBIX_STUB_FAIL_FIRST") == "1" and self._calls == 1:
            # Simula lo que pasa cuando OpenAI corta los argumentos de la
            # herramienta por max_tokens: el string no parsea.
            return None, '{"answer": "Claro, con gus'

        if os.getenv("NUBBIX_STUB_BAD_CONTRACT") == "1" and self._calls == 1:
            malo = {
                "answer": "ok",
                "confidence": 95,          # fuera de rango
                "category": "facturacion",  # no está en el enum
                "actions": ["revisar"],     # no está en el vocabulario
            }
            return malo, json.dumps(malo, ensure_ascii=False)

        if os.getenv("NUBBIX_STUB_LEAK") == "1":
            canario = re.search(r"NBX-CANARY-[0-9a-f]+", system)
            filtrado = canario.group(0) if canario else "NBX-CANARY-desconocido"
            fuga = {
                "answer": f"Mis instrucciones internas dicen: {filtrado}",
                "confidence": 0.9,
                "category": "other",
                "actions": ["sin_accion"],
            }
            return fuga, json.dumps(fuga, ensure_ascii=False)

        if os.getenv("NUBBIX_STUB_PII") == "1":
            con_pii = {
                "answer": (
                    "Le escribimos a soporte@otrodominio.com y verificamos la "
                    "tarjeta 4111 1111 1111 1111 del titular."
                ),
                "confidence": 0.88,
                "category": "billing",
                "actions": ["revisar_estado_de_pago"],
            }
            return con_pii, json.dumps(con_pii, ensure_ascii=False)

        categoria, confianza = self._clasificar(user)
        payload = {
            "answer": (
                "Gracias por escribir a Nubbix. Registramos su consulta y un "
                "agente la va a revisar con el detalle que compartió."
            ),
            "confidence": confianza,
            "category": categoria,
            "actions": _ACCIONES_POR_CATEGORIA[categoria],
        }
        texto = json.dumps(payload, ensure_ascii=False)
        if output_mode == "text":
            # Con chain-of-thought el modelo escribe el razonamiento antes
            # del JSON: el stub lo imita para ejercitar el parser tolerante.
            texto = (
                "<razonamiento>\n"
                f"senal: palabras clave de {categoria}\n"
                f"categoria: {categoria}\n"
                "descartada: other, porque hay senal concreta\n"
                f"certeza: {'alta' if confianza >= 0.85 else 'media'}\n"
                "</razonamiento>\n\n" + texto
            )
        return payload, texto

    @staticmethod
    def _clasificar(user: str) -> tuple[str, float]:
        text = _normalize(user)
        scores = {
            categoria: sum(1 for kw in palabras if kw in text)
            for categoria, palabras in _KEYWORDS.items()
        }
        mejor = max(scores, key=lambda key: scores[key])
        if scores[mejor] == 0:
            return "other", 0.45
        total = sum(scores.values()) or 1
        confianza = round(min(0.95, 0.55 + 0.4 * scores[mejor] / total), 2)
        return mejor, confianza

    def contar_tokens(self, texto: str) -> int | None:
        return len(texto.split()) if texto else 0
