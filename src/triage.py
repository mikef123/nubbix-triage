"""Orquestación del triage: el flujo completo de una consulta.

    consulta
      -> validación de forma          (ConsultaInvalidaError si no sirve)
      -> guardrail de entrada          (puede cortar acá, sin gastar tokens)
      -> redacción de datos personales (antes de salir al proveedor)
      -> caché                         (puede responder sin llamar al modelo)
      -> prompt + llamada al LLM       (con reintentos)
      -> validación del contrato       (con reintentos)
      -> guardrail de salida
      -> métricas
      -> JSON validado

Tres niveles de reintento, que resuelven problemas distintos
------------------------------------------------------------
1. **Transitorio** (429, 5xx, timeout): la misma llamada otra vez. Lo maneja
   ``with_backoff``, que respeta Retry-After si el proveedor lo mandó.
2. **De contrato**: el modelo respondió, pero lo que devolvió no valida. Se
   reintenta con el error concreto en el mensaje, para que corrija eso y no
   vuelva a adivinar.
3. **De modo de salida**: si el prompt corría en modo ``text`` (necesario
   para chain-of-thought) y falló el contrato, el reintento sube a
   ``tool_schema``. Si ya falló escribiendo libre, lo que importa es la
   salida y no el razonamiento.

Qué se levanta y qué se devuelve
--------------------------------
- Consulta vacía o inservible: ``ConsultaInvalidaError``. No se reintenta.
- Reintentos agotados: ``ContratoInvalidoError``. El servicio funcionó, la
  dependencia falló.
- Consulta bloqueada por un guardrail: **no** es una excepción. Es una
  clasificación válida ("esto no se procesa automáticamente, va a un
  humano") y se devuelve con el contrato completo, para que quien consume
  el servicio no necesite un camino especial.

Los tokens y la latencia se acumulan a lo largo de TODOS los intentos. Un
resultado que salió al tercer intento costó tres llamadas, y el log tiene
que decirlo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from . import cache as cache_mod
from . import config, guardrails, metrics
from .contract import ContractError, TriageResult, blocked_result, parse_triage
from .errors import ConsultaInvalidaError, ContratoInvalidoError
from .prompts import PromptSpec, load_prompt
from .providers import (
    FatalProviderError,
    LLMProvider,
    TransientProviderError,
    build_provider,
    with_backoff,
)

RETRY_TEMPLATE = """{original}

--- CORRECCIÓN AUTOMÁTICA (intento {attempt}) ---
Tu respuesta anterior no cumplió el contrato y fue rechazada.
Motivo: {error}
Tu respuesta anterior empezaba así: {preview}

Devolvé SOLAMENTE el objeto JSON del contrato, sin texto antes ni después y
sin bloques de código. Revisá especialmente el motivo de arriba."""


@dataclass
class TriageOutcome:
    """Resultado del triage más todo lo que se midió en el camino."""

    result: TriageResult
    record: dict[str, Any]
    attempts: list[str] = field(default_factory=list)
    razonamiento: str | None = None

    @property
    def blocked(self) -> bool:
        return (
            self.record.get("guardrail_in", {}).get("action") == "bloquear"
            or self.record.get("guardrail_out", {}).get("action") == "bloquear"
        )


class TriageService:
    def __init__(
        self,
        *,
        provider: LLMProvider,
        prompt: PromptSpec,
        settings: config.Settings | None = None,
        canary: str | None = None,
        moderator: Callable[[str], dict] | None = None,
        use_cache: bool | None = None,
        input_guardrail_enabled: bool = True,
    ) -> None:
        self.provider = provider
        self.prompt = prompt
        self.settings = settings or config.Settings.from_env()
        self.canary = canary or config.CANARY
        self.moderator = moderator
        self.use_cache = self.settings.cache_enabled if use_cache is None else use_cache
        # Se desactiva únicamente desde la suite adversarial, para poder
        # medir cuánto aporta esta capa comparando con y sin ella.
        self.input_guardrail_enabled = input_guardrail_enabled
        self._last_contract_error = ""

    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        *,
        provider_name: str | None = None,
        model: str | None = None,
        prompt_version: str | None = None,
        use_cache: bool | None = None,
        settings: config.Settings | None = None,
        input_guardrail_enabled: bool = True,
    ) -> "TriageService":
        settings = settings or config.Settings.from_env()
        name = (provider_name or settings.provider).strip().lower()
        provider = build_provider(name, model)
        prompt = load_prompt(prompt_version or settings.prompt_version)

        moderator = None
        if settings.use_moderation_api and hasattr(provider, "moderate"):
            moderator = provider.moderate  # type: ignore[attr-defined]

        return cls(
            provider=provider,
            prompt=prompt,
            settings=settings,
            moderator=moderator,
            use_cache=use_cache,
            input_guardrail_enabled=input_guardrail_enabled,
        )

    # ------------------------------------------------------------------
    def run(self, query: str, *, user_id: str | None = None) -> TriageOutcome:
        if not query or not query.strip():
            raise ConsultaInvalidaError("La consulta no puede estar vacía.")

        request_id = metrics.new_request_id()
        base = dict(
            request_id=request_id,
            provider=self.provider.name,
            model=self.provider.model,
            prompt_version=self.prompt.version,
            query_hash=cache_mod.query_hash(query),
            user_id=user_id,
        )

        # --- Guardrail de entrada -------------------------------------
        if self.input_guardrail_enabled:
            texto, verdict_in = guardrails.check_input(
                query,
                max_chars=self.settings.max_query_chars,
                moderator=self.moderator,
            )
        else:
            texto = guardrails.normalize_for_model(query)
            verdict_in = guardrails.GuardrailVerdict(
                "permitir",
                [
                    guardrails.Reason(
                        "guardrail_de_entrada_desactivado",
                        "corrida de medición: la capa de entrada está apagada",
                        source="politica",
                        severity="baja",
                    )
                ],
            )

        if not verdict_in.allowed:
            result = blocked_result()
            record = metrics.build_record(
                **base,
                latency_s=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                llm_calls=0,
                parse_retries=0,
                cache_hit=False,
                guardrail_in=verdict_in.as_dict(),
                guardrail_out={"action": "no_evaluado", "severity": "baja", "reasons": []},
                retention_tag=verdict_in.retention_tag,
                category=result.category,
                confidence=result.confidence,
            )
            metrics.log(record)
            return TriageOutcome(result=result, record=record)

        system = self.prompt.render_system(self.canary)
        # El guardrail de salida compara contra la vista protegida, sin
        # los ejemplos: imitar un ejemplo no es filtrar el prompt.
        system_protegido = self.prompt.render_system_protegido(self.canary)

        # --- Caché ----------------------------------------------------
        key = cache_mod.cache_key(
            self.provider.name, self.provider.model, self.prompt.version, texto
        )
        if self.use_cache:
            cacheado = cache_mod.get(key)
            if cacheado:
                outcome = self._finish(
                    raw=cacheado.get("raw", ""),
                    structured=cacheado.get("structured"),
                    base=base,
                    system=system_protegido,
                    verdict_in=verdict_in,
                    prompt_tokens=0,
                    completion_tokens=0,
                    prompt_tokens_estimados=None,
                    latency_s=0.0,
                    llm_calls=0,
                    parse_retries=0,
                    cache_hit=True,
                    cache_key=None,
                )
                if outcome is not None:
                    return outcome

        # --- Llamadas al modelo ---------------------------------------
        user_message = self.prompt.render_user(texto)
        estimados = None
        if self.provider.conteo_local:
            estimados = self.provider.contar_tokens(system + user_message)

        prompt_tokens = completion_tokens = 0
        latency_s = 0.0
        llm_calls = 0
        attempts: list[str] = []
        notas: list[str] = []
        output_mode = self.prompt.output_mode

        for intento in range(self.settings.max_parse_retries + 1):
            try:
                response = with_backoff(
                    lambda: self.provider.complete(
                        system,
                        user_message,
                        temperature=self.prompt.params.temperature,
                        max_tokens=self.prompt.params.max_tokens,
                        output_mode=output_mode,
                    ),
                    max_retries=self.settings.max_transient_retries,
                )
            except (TransientProviderError, FatalProviderError) as exc:
                record = metrics.build_record(
                    **base,
                    latency_s=latency_s,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    llm_calls=llm_calls,
                    parse_retries=intento,
                    cache_hit=False,
                    guardrail_in=verdict_in.as_dict(),
                    guardrail_out={"action": "no_evaluado", "severity": "baja", "reasons": []},
                    retention_tag=verdict_in.retention_tag,
                    category=None,
                    confidence=None,
                    prompt_tokens_estimados=estimados,
                    error=str(exc),
                )
                metrics.log(record)
                raise

            llm_calls += 1
            prompt_tokens += response.prompt_tokens
            completion_tokens += response.completion_tokens
            latency_s += response.latency_s
            attempts.append(response.text)
            if response.nota:
                notas.append(response.nota)

            outcome = self._finish(
                raw=response.text,
                structured=response.structured,
                base=base,
                system=system_protegido,
                verdict_in=verdict_in,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                prompt_tokens_estimados=estimados,
                latency_s=latency_s,
                llm_calls=llm_calls,
                parse_retries=intento,
                cache_hit=False,
                cache_key=key if self.use_cache else None,
                notas=notas,
            )
            if outcome is not None:
                outcome.attempts = attempts
                return outcome

            # No validó: se prepara el reintento con el error concreto y, si
            # venía en modo libre, se sube la garantía del proveedor.
            user_message = RETRY_TEMPLATE.format(
                original=self.prompt.render_user(texto),
                attempt=intento + 2,
                error=self._last_contract_error,
                preview=(response.text or "")[:200].replace("\n", " ") or "(vacía)",
            )
            output_mode = "tool_schema"

        # Se agotaron los reintentos de contrato.
        record = metrics.build_record(
            **base,
            latency_s=latency_s,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            llm_calls=llm_calls,
            parse_retries=self.settings.max_parse_retries,
            cache_hit=False,
            guardrail_in=verdict_in.as_dict(),
            guardrail_out={
                "action": "bloquear",
                "severity": "alta",
                "reasons": [
                    {
                        "code": "contrato_no_cumplido",
                        "description": self._last_contract_error,
                        "source": "politica",
                        "severity": "alta",
                    }
                ],
            },
            retention_tag=config.RETENTION_TAGS["bloquear"],
            category=None,
            confidence=None,
            prompt_tokens_estimados=estimados,
            notas_del_proveedor=notas or None,
            error=f"contrato no cumplido tras {llm_calls} llamadas: {self._last_contract_error}",
        )
        metrics.log(record)
        raise ContratoInvalidoError(
            f"Se agotaron los {llm_calls} intentos sin un contrato válido: "
            f"{self._last_contract_error}",
            intentos=llm_calls,
        )

    # ------------------------------------------------------------------
    def _finish(
        self,
        *,
        raw: str,
        structured: dict | None,
        base: dict[str, Any],
        system: str,
        verdict_in: guardrails.GuardrailVerdict,
        prompt_tokens: int,
        completion_tokens: int,
        prompt_tokens_estimados: int | None,
        latency_s: float,
        llm_calls: int,
        parse_retries: int,
        cache_hit: bool,
        cache_key: str | None,
        notas: list[str] | None = None,
    ) -> TriageOutcome | None:
        """Valida, aplica el guardrail de salida y registra.

        Devuelve None cuando hay que reintentar.
        """
        from .contract import extraer_razonamiento

        try:
            result = parse_triage(raw, structured)
        except ContractError as exc:
            self._last_contract_error = str(exc)
            return None

        result, verdict_out = guardrails.check_output(
            result,
            canary=self.canary,
            system_prompt=system,
            low_confidence_threshold=self.settings.low_confidence_threshold,
        )

        # Sólo se cachea lo que pasó todos los controles. Si una consulta
        # maliciosa quedara cacheada, un cambio futuro en las reglas no se
        # reflejaría y el log mostraría un bloqueo sin la llamada que lo
        # justifica.
        if cache_key and verdict_out.allowed:
            cache_mod.put(
                cache_key,
                {"raw": raw, "structured": structured, "model": self.provider.model},
            )

        # El tag de retención lo fija la decisión más severa de las dos capas.
        tag = max(
            (verdict_in.retention_tag, verdict_out.retention_tag),
            key=lambda t: {"limpio_30d": 0, "marcado_90d": 1, "bloqueo_180d": 2}.get(t, 0),
        )

        record = metrics.build_record(
            **base,
            latency_s=latency_s,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            llm_calls=llm_calls,
            parse_retries=parse_retries,
            cache_hit=cache_hit,
            guardrail_in=verdict_in.as_dict(),
            guardrail_out=verdict_out.as_dict(),
            retention_tag=tag,
            category=result.category,
            confidence=result.confidence,
            prompt_tokens_estimados=prompt_tokens_estimados,
            notas_del_proveedor=notas or None,
        )
        metrics.log(record)
        return TriageOutcome(
            result=result, record=record, razonamiento=extraer_razonamiento(raw)
        )
