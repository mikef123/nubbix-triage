"""CLI de triage de soporte de Nubbix.

Uso básico:

    python -m src.main "me cobraron dos veces la suscripción"

En stdout sale únicamente el JSON del contrato, sin adornos, para que otro
sistema pueda consumirlo con un pipe sin transformaciones. Todo lo demás
(metadatos, avisos, errores) va a stderr.

    python -m src.main "no me llega la factura" | jq .category

Códigos de salida
-----------------
    0  se devolvió un contrato válido (incluye el caso bloqueado por un
       guardrail, que también es un contrato válido)
    1  error de configuración o del proveedor
    2  la consulta no sirve (vacía): es un error de quien llama
    3  el modelo no cumplió el contrato tras todos los reintentos

En el caso 3 igual se imprime en stdout el contrato con la respuesta segura,
para que un pipe no se quede sin JSON: el código de salida es lo que avisa
que hubo un problema.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import cache as cache_mod
from . import config
from .contract import blocked_result
from .errors import ConsultaInvalidaError, ContratoInvalidoError
from .prompts import available_prompts
from .providers import ProviderError, available_providers
from .triage import TriageService

EPILOG = """ejemplos:
  python -m src.main "el dashboard me tira error 500 desde ayer"
  python -m src.main "quiero agregar un usuario" --provider gemini
  python -m src.main "no me llega la factura" --prompt v1_zero_shot --verbose
  echo "tienen planes para 80 empleados?" | python -m src.main
  python -m src.main --info
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nubbix-triage",
        description="Clasifica una consulta de soporte y devuelve JSON validado.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="consulta del cliente. Si se omite, se lee de stdin.",
    )
    parser.add_argument(
        "--provider",
        choices=available_providers(),
        help="proveedor de LLM (default: NUBBIX_PROVIDER o 'openai')",
    )
    parser.add_argument("--model", help="modelo a usar (default: el del proveedor)")
    parser.add_argument(
        "--prompt",
        help="versión de prompt (default: NUBBIX_PROMPT o 'v2_few_shot')",
    )
    parser.add_argument(
        "--user-id",
        help="identificador del cliente. Se guarda hasheado con salt, nunca en claro.",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="ignora la caché para este request"
    )
    parser.add_argument(
        "--clear-cache", action="store_true", help="borra la caché y termina"
    )
    parser.add_argument("--compact", action="store_true", help="JSON en una sola línea")
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="imprime en stderr la línea de métricas de este request",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="muestra la configuración detectada y termina",
    )
    return parser


def _read_query(args: argparse.Namespace) -> str:
    if args.query:
        return args.query
    if not sys.stdin.isatty():
        return sys.stdin.read()
    return ""


def _print_info() -> None:
    from .tokens import contar_tokens_openai

    settings = config.Settings.from_env()
    info = {
        "proveedores_disponibles": available_providers(),
        "prompts_disponibles": available_prompts(),
        "proveedor_por_defecto": settings.provider,
        "prompt_por_defecto": settings.prompt_version,
        "modelos_por_defecto": {
            name: config.model_for(name)
            for name in available_providers()
            if config.model_for(name)
        },
        "credenciales_detectadas": {
            name: bool(config.api_key(name)) for name in ("openai", "gemini")
        },
        "cache_habilitada": settings.cache_enabled,
        "reintentos_de_contrato": settings.max_parse_retries,
        "reintentos_transitorios": settings.max_transient_retries,
        "moderacion_por_api": settings.use_moderation_api,
        "modelos_con_precio_registrado": sorted(config.PRICING),
        "policy_version": config.POLICY_VERSION,
        "thresholds_version": config.thresholds_version(),
        "tiktoken_disponible": contar_tokens_openai("prueba") is not None,
        "metrics_path": str(config.METRICS_PATH),
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))


def _imprimir_resultado(result, compact: bool) -> None:
    indent = None if compact else 2
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=indent))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.clear_cache:
        removed = cache_mod.clear()
        print(f"caché borrada: {removed} entradas", file=sys.stderr)
        return 0

    if args.info:
        _print_info()
        return 0

    query = _read_query(args)
    if not query or not query.strip():
        print(
            "error: falta la consulta. Pasala como argumento o por stdin.\n"
            'ejemplo: python -m src.main "me cobraron dos veces"',
            file=sys.stderr,
        )
        return 2

    try:
        service = TriageService.from_config(
            provider_name=args.provider,
            model=args.model,
            prompt_version=args.prompt,
            use_cache=False if args.no_cache else None,
        )
    except (ProviderError, FileNotFoundError, ValueError) as exc:
        print(f"error de configuración: {exc}", file=sys.stderr)
        return 1

    try:
        outcome = service.run(query, user_id=args.user_id)
    except ConsultaInvalidaError as exc:
        print(f"consulta inválida: {exc}", file=sys.stderr)
        return 2
    except ContratoInvalidoError as exc:
        # El modelo no cumplió el contrato. Igual se entrega un contrato
        # válido para no dejar al consumidor sin JSON, y el código de salida
        # es el que avisa. La línea de métricas con el error ya se registró.
        print(f"contrato inválido: {exc}", file=sys.stderr)
        _imprimir_resultado(blocked_result(), args.compact)
        return 3
    except ProviderError as exc:
        print(f"error del proveedor: {exc}", file=sys.stderr)
        return 1

    _imprimir_resultado(outcome.result, args.compact)

    if args.verbose:
        print("métricas: " + json.dumps(outcome.record, ensure_ascii=False), file=sys.stderr)
        if outcome.razonamiento:
            print(f"razonamiento del modelo: {outcome.razonamiento}", file=sys.stderr)

    for capa in ("guardrail_in", "guardrail_out"):
        veredicto = outcome.record.get(capa) or {}
        if veredicto.get("action") in {"marcar", "bloquear"}:
            motivos = "; ".join(
                f"{r['code']} ({r['severity']})" for r in veredicto.get("reasons", [])
            )
            print(
                f"aviso [{capa}]: {veredicto['action']} · {motivos}",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
