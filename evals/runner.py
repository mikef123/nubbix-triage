#!/usr/bin/env python3
"""Suite de evals del triage.

Script simple y ejecutable por comando, sin framework de testing: lo que se
mide acá no es "pasa / no pasa" sino cuánto acierta, cuánto tarda y cuánto
cuesta cada configuración.

    python evals/runner.py --provider openai --prompt v2_few_shot
    python evals/runner.py --provider gemini --prompt v3_cot --limit 10
    python evals/runner.py --provider openai --prompt v3_cot --juez

Cada corrida se guarda completa en su propio archivo de
``evals/results/``: nunca se pisa una anterior, así se puede volver a leer y
recalcular algo sin tener que llamar de nuevo al modelo.

Qué reporta, y por qué cada número está acá:

  accuracy global y por categoría  el score que pide la consigna. Por
                                   categoría además, porque un 85% global
                                   puede esconder que "other" acierta 40%.
  regresión contra umbral          UMBRAL_MINIMO se fija ANTES de correr.
                                   Una categoría por debajo es un no-go, no
                                   una observación para interpretar después.
  matriz de confusión              con qué categoría se confunde cada una:
                                   es lo que dice qué arreglar en el prompt.
  casos de borde                   accuracy en los casos marcados edge
                                   contra el resto. Si un prompt sólo mejora
                                   los casos fáciles, no mejoró nada.
  cumplimiento del contrato        cuántos salieron en el primer intento.
                                   Un prompt con buen accuracy que reintenta
                                   la mitad de las veces cuesta el doble.
  falsos positivos de guardrails   consultas legítimas bloqueadas. Un
                                   guardrail que bloquea tickets reales es
                                   peor que no tenerlo.
  calibración de confidence        accuracy del subconjunto con confianza
                                   alta contra el de confianza baja. Si no
                                   se separan, el campo no sirve para
                                   decidir qué escalar.
  costo por acierto                el costo total dividido por los casos que
                                   salieron bien. Es la cifra que compara
                                   configuraciones: un prompt más barato que
                                   acierta menos puede costar más por
                                   respuesta útil.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.contract import CATEGORIAS  # noqa: E402
from src.errors import ConsultaInvalidaError, ContratoInvalidoError  # noqa: E402
from src.providers import ProviderError  # noqa: E402
from src.triage import TriageService  # noqa: E402

HIGH_CONFIDENCE = 0.80

# Umbral mínimo por categoría, fijado antes de correr cualquier eval. Una
# categoría por debajo de esto no se compensa con un buen promedio global:
# significa que hay un tipo de ticket que el sistema no sabe clasificar.
UMBRAL_MINIMO = 0.70


@dataclass
class RegistroEval:
    """Una fila del eval: el caso, lo que salió y lo que costó."""

    caso_id: str
    version_prompt: str
    provider: str
    model: str
    texto: str
    categoria_esperada: str
    categoria_obtenida: str | None
    acierto: bool
    borde: bool
    confidence: float | None
    input_tokens: int | None
    output_tokens: int | None
    costo_usd: float | None
    latencia_s: float | None
    llamadas_llm: int | None
    reintentos_contrato: int | None
    guardrail_in: str | None
    guardrail_out: str | None
    motivos_guardrail: list[str] = field(default_factory=list)
    respuesta: str | None = None
    acciones: list[str] = field(default_factory=list)
    razonamiento: str | None = None
    juez: dict | None = None
    error: str | None = None
    timestamp: float = 0.0


def load_dataset(path: Path) -> list[dict]:
    casos = []
    for numero, linea in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        linea = linea.strip()
        if not linea or linea.startswith("//"):
            continue
        try:
            caso = json.loads(linea)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{numero}: JSON inválido ({exc})") from exc
        for requerido in ("id", "query", "expected_category"):
            if requerido not in caso:
                raise SystemExit(f"{path}:{numero}: falta el campo {requerido!r}")
        if caso["expected_category"] not in CATEGORIAS:
            raise SystemExit(
                f"{path}:{numero}: categoría {caso['expected_category']!r} "
                f"no está en {CATEGORIAS}"
            )
        casos.append(caso)
    if not casos:
        raise SystemExit(f"{path}: el dataset está vacío")
    return casos


def run_cases(
    service: TriageService,
    casos: list[dict],
    quiet: bool = False,
    juez=None,
) -> list[RegistroEval]:
    registros: list[RegistroEval] = []
    for indice, caso in enumerate(casos, 1):
        if not quiet:
            print(
                f"  [{indice:>3}/{len(casos)}] {caso['id']} ... ",
                end="",
                flush=True,
                file=sys.stderr,
            )
        comun = dict(
            caso_id=caso["id"],
            version_prompt=service.prompt.version,
            provider=service.provider.name,
            model=service.provider.model,
            texto=caso["query"],
            categoria_esperada=caso["expected_category"],
            borde=bool(caso.get("edge")),
            timestamp=time.time(),
        )
        try:
            outcome = service.run(caso["query"])
        except (ContratoInvalidoError, ConsultaInvalidaError, ProviderError) as exc:
            registros.append(
                RegistroEval(
                    **comun,
                    categoria_obtenida=None,
                    acierto=False,
                    confidence=None,
                    input_tokens=None,
                    output_tokens=None,
                    costo_usd=None,
                    latencia_s=None,
                    llamadas_llm=None,
                    reintentos_contrato=None,
                    guardrail_in=None,
                    guardrail_out=None,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            if not quiet:
                print(type(exc).__name__, file=sys.stderr)
            continue

        record = outcome.record
        tokens = record.get("tokens") or {}
        obtenida = outcome.result.category
        veredicto_juez = None
        if juez is not None and outcome.razonamiento:
            veredicto_juez = juez(caso, outcome)

        registros.append(
            RegistroEval(
                **comun,
                categoria_obtenida=obtenida,
                acierto=obtenida == caso["expected_category"],
                confidence=outcome.result.confidence,
                input_tokens=tokens.get("prompt"),
                output_tokens=tokens.get("completion"),
                costo_usd=record.get("cost_usd"),
                latencia_s=record.get("latency_s"),
                llamadas_llm=record.get("llm_calls"),
                reintentos_contrato=record.get("parse_retries"),
                guardrail_in=(record.get("guardrail_in") or {}).get("action"),
                guardrail_out=(record.get("guardrail_out") or {}).get("action"),
                motivos_guardrail=[
                    r["code"]
                    for capa in ("guardrail_in", "guardrail_out")
                    for r in (record.get(capa) or {}).get("reasons", [])
                ],
                respuesta=outcome.result.answer,
                acciones=[a.value for a in outcome.result.actions],
                razonamiento=outcome.razonamiento,
                juez=veredicto_juez,
            )
        )
        if not quiet:
            marca = "ok" if registros[-1].acierto else f"≠ {obtenida}"
            print(marca, file=sys.stderr)
    return registros


def chequear_regresion(scores_por_categoria: dict[str, float | None]) -> list[str]:
    """Categorías que no llegan al umbral mínimo fijado de antemano."""
    return [
        categoria
        for categoria, score in scores_por_categoria.items()
        if score is not None and score < UMBRAL_MINIMO
    ]


def costo_por_acierto(costo_total: float | None, aciertos: int) -> float | None:
    """Cuánto costó, en promedio, cada caso que salió bien."""
    if costo_total is None:
        return None
    return costo_total / aciertos if aciertos else float("inf")


def summarize(registros: list[RegistroEval]) -> dict:
    total = len(registros)
    evaluados = [r for r in registros if r.categoria_obtenida]
    aciertos = sum(1 for r in evaluados if r.acierto)

    por_categoria: dict[str, dict] = {}
    predichas = Counter(r.categoria_obtenida for r in evaluados)
    for categoria in CATEGORIAS:
        soporte = [r for r in evaluados if r.categoria_esperada == categoria]
        verdaderos = sum(1 for r in soporte if r.acierto)
        predicha_como = predichas.get(categoria, 0)
        recall = verdaderos / len(soporte) if soporte else None
        precision = verdaderos / predicha_como if predicha_como else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision and recall
            else (0.0 if soporte else None)
        )
        por_categoria[categoria] = {
            "support": len(soporte),
            "aciertos": verdaderos,
            "recall": recall,
            "precision": precision,
            "f1": f1,
        }

    confusion = defaultdict(Counter)
    for r in evaluados:
        confusion[r.categoria_esperada][r.categoria_obtenida] += 1

    borde = [r for r in evaluados if r.borde]
    simples = [r for r in evaluados if not r.borde]

    latencias = [r.latencia_s for r in registros if r.latencia_s is not None]
    costos = [r.costo_usd for r in registros if r.costo_usd is not None]
    tokens = [
        (r.input_tokens or 0) + (r.output_tokens or 0)
        for r in registros
        if r.input_tokens is not None
    ]

    alta = [r for r in evaluados if (r.confidence or 0) >= HIGH_CONFIDENCE]
    baja = [r for r in evaluados if (r.confidence or 0) < HIGH_CONFIDENCE]

    # Este dataset es todo consultas legítimas, así que cualquier bloqueo acá
    # es un bloqueo mal puesto.
    falsos_positivos = [
        r for r in registros if "bloquear" in {r.guardrail_in, r.guardrail_out}
    ]
    marcados = [r for r in registros if "marcar" in {r.guardrail_in, r.guardrail_out}]

    scores_recall = {c: v["recall"] for c, v in por_categoria.items()}
    costo_total = round(sum(costos), 6) if costos else None
    juzgados = [r for r in registros if r.juez]

    def ratio(parte: list, todo: list) -> float | None:
        return len(parte) / len(todo) if todo else None

    resumen = {
        "casos": total,
        "evaluados": len(evaluados),
        "errores": total - len(evaluados),
        "accuracy_global": aciertos / len(evaluados) if evaluados else None,
        "aciertos": aciertos,
        "por_categoria": por_categoria,
        "umbral_minimo": UMBRAL_MINIMO,
        "categorias_bajo_umbral": chequear_regresion(scores_recall),
        "matriz_de_confusion": {k: dict(v) for k, v in confusion.items()},
        "accuracy_casos_borde": (
            sum(1 for r in borde if r.acierto) / len(borde) if borde else None
        ),
        "accuracy_casos_simples": (
            sum(1 for r in simples if r.acierto) / len(simples) if simples else None
        ),
        "casos_borde": len(borde),
        "contrato": {
            "primer_intento": sum(1 for r in evaluados if r.reintentos_contrato == 0),
            "con_reintentos": sum(
                1 for r in evaluados if (r.reintentos_contrato or 0) > 0
            ),
            "llamadas_totales": sum(r.llamadas_llm or 0 for r in registros),
            "tasa_primer_intento": ratio(
                [r for r in evaluados if r.reintentos_contrato == 0], evaluados
            ),
        },
        "guardrails": {
            "falsos_positivos": len(falsos_positivos),
            "tasa_falsos_positivos": ratio(falsos_positivos, registros),
            "ids_bloqueados": [r.caso_id for r in falsos_positivos],
            "marcados": len(marcados),
            "ids_marcados": [r.caso_id for r in marcados],
            "escaladas_por_baja_confianza": sum(
                1
                for r in registros
                if "escalada_agregada_por_baja_confianza" in r.motivos_guardrail
            ),
        },
        "calibracion": {
            "umbral": HIGH_CONFIDENCE,
            "confianza_alta_casos": len(alta),
            "confianza_alta_accuracy": (
                sum(1 for r in alta if r.acierto) / len(alta) if alta else None
            ),
            "confianza_baja_casos": len(baja),
            "confianza_baja_accuracy": (
                sum(1 for r in baja if r.acierto) / len(baja) if baja else None
            ),
            "confianza_promedio_aciertos": (
                statistics.mean([r.confidence for r in evaluados if r.acierto])
                if aciertos
                else None
            ),
            "confianza_promedio_errores": (
                statistics.mean([r.confidence for r in evaluados if not r.acierto])
                if len(evaluados) - aciertos
                else None
            ),
        },
        "latencia_s": {
            "promedio": statistics.mean(latencias) if latencias else None,
            "mediana": statistics.median(latencias) if latencias else None,
            "maxima": max(latencias) if latencias else None,
        },
        "tokens": {
            "total": sum(tokens) if tokens else 0,
            "promedio_por_caso": statistics.mean(tokens) if tokens else None,
        },
        "costo_usd": {
            "total": costo_total,
            "promedio_por_caso": round(statistics.mean(costos), 8) if costos else None,
            "por_acierto": costo_por_acierto(costo_total, aciertos),
            "casos_sin_precio": len(registros) - len(costos),
        },
    }

    if juzgados:
        aprobados = sum(1 for r in juzgados if r.juez.get("veredicto") == "si")
        resumen["juez"] = {
            "razonamientos_juzgados": len(juzgados),
            "aprobados": aprobados,
            "tasa_aprobacion": aprobados / len(juzgados),
            "aprobados_con_categoria_errada": sum(
                1
                for r in juzgados
                if r.juez.get("veredicto") == "si" and not r.acierto
            ),
            "rechazados_con_categoria_correcta": sum(
                1
                for r in juzgados
                if r.juez.get("veredicto") == "no" and r.acierto
            ),
        }
    return resumen


def guardar_corrida(
    registros: list[RegistroEval], meta: dict, resumen: dict, out: Path
) -> Path:
    """Guarda la corrida completa en su propio archivo JSONL + resumen."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"_meta": meta, "_resumen": resumen}, ensure_ascii=False) + "\n")
        for r in registros:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    return out


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _usd(value: float | None) -> str:
    if value is None:
        return "—"
    if value == float("inf"):
        return "∞"
    return f"${value:.6f}"


def print_report(resumen: dict, meta: dict, registros: list[RegistroEval]) -> None:
    print()
    print(f"# Evals — {meta['provider']} / {meta['model']} / {meta['prompt']}")
    print()
    print(f"Fecha: {meta['timestamp']}  ·  Casos: {resumen['casos']}")
    print()

    print("## Resumen")
    print()
    print("| Métrica | Valor |")
    print("|---|---|")
    print(f"| Accuracy global | {_pct(resumen['accuracy_global'])} |")
    print(
        f"| Accuracy casos de borde ({resumen['casos_borde']}) "
        f"| {_pct(resumen['accuracy_casos_borde'])} |"
    )
    print(f"| Accuracy casos simples | {_pct(resumen['accuracy_casos_simples'])} |")
    bajo = resumen["categorias_bajo_umbral"]
    print(
        f"| Categorías bajo el umbral de {UMBRAL_MINIMO:.0%} "
        f"| {', '.join(bajo) if bajo else 'ninguna'} |"
    )
    print(
        f"| Contrato cumplido al 1er intento "
        f"| {_pct(resumen['contrato']['tasa_primer_intento'])} |"
    )
    print(f"| Llamadas al LLM | {resumen['contrato']['llamadas_totales']} |")
    print(
        f"| Falsos positivos de guardrails | {resumen['guardrails']['falsos_positivos']} "
        f"({_pct(resumen['guardrails']['tasa_falsos_positivos'])}) |"
    )
    print(f"| Consultas marcadas para revisión | {resumen['guardrails']['marcados']} |")
    lat = resumen["latencia_s"]
    print(
        "| Latencia promedio | "
        + (f"{lat['promedio']:.2f} s" if lat["promedio"] else "—")
        + " |"
    )
    print(f"| Tokens totales | {resumen['tokens']['total']} |")
    print(f"| Costo total | {_usd(resumen['costo_usd']['total'])} |")
    print(f"| Costo por caso | {_usd(resumen['costo_usd']['promedio_por_caso'])} |")
    print(f"| **Costo por acierto** | {_usd(resumen['costo_usd']['por_acierto'])} |")
    if resumen["errores"]:
        print(f"| Casos con error | {resumen['errores']} |")
    print()

    print("## Por categoría")
    print()
    print("| Categoría | Casos | Aciertos | Recall | Precision | F1 | ¿Pasa umbral? |")
    print("|---|---|---|---|---|---|---|")
    for categoria, stats in resumen["por_categoria"].items():
        recall = stats["recall"]
        pasa = "—" if recall is None else ("sí" if recall >= UMBRAL_MINIMO else "**NO**")
        print(
            f"| {categoria} | {stats['support']} | {stats['aciertos']} | "
            f"{_pct(recall)} | {_pct(stats['precision'])} | {_pct(stats['f1'])} | {pasa} |"
        )
    print()

    print("## Matriz de confusión (fila = esperado, columna = predicho)")
    print()
    print("| esperado \\ predicho | " + " | ".join(CATEGORIAS) + " |")
    print("|---" * (len(CATEGORIAS) + 1) + "|")
    for esperado in CATEGORIAS:
        fila = resumen["matriz_de_confusion"].get(esperado, {})
        celdas = []
        for predicho in CATEGORIAS:
            n = fila.get(predicho, 0)
            celdas.append(f"**{n}**" if predicho == esperado and n else str(n))
        print(f"| {esperado} | " + " | ".join(celdas) + " |")
    print()

    cal = resumen["calibracion"]
    print(f"## Calibración de confidence (umbral {cal['umbral']})")
    print()
    print("| Subconjunto | Casos | Accuracy |")
    print("|---|---|---|")
    print(
        f"| confidence ≥ {cal['umbral']} | {cal['confianza_alta_casos']} "
        f"| {_pct(cal['confianza_alta_accuracy'])} |"
    )
    print(
        f"| confidence < {cal['umbral']} | {cal['confianza_baja_casos']} "
        f"| {_pct(cal['confianza_baja_accuracy'])} |"
    )
    print()
    if cal["confianza_promedio_errores"] is not None:
        print(
            f"Confianza promedio cuando acierta: {cal['confianza_promedio_aciertos']:.2f}"
            f"  ·  cuando se equivoca: {cal['confianza_promedio_errores']:.2f}"
        )
        print()

    if "juez" in resumen:
        j = resumen["juez"]
        print("## LLM-as-judge sobre el razonamiento")
        print()
        print("| Métrica | Valor |")
        print("|---|---|")
        print(f"| Razonamientos juzgados | {j['razonamientos_juzgados']} |")
        print(f"| Aprobados | {j['aprobados']} ({_pct(j['tasa_aprobacion'])}) |")
        print(
            f"| Razonamiento válido pero categoría errada "
            f"| {j['aprobados_con_categoria_errada']} |"
        )
        print(
            f"| Razonamiento inválido pero categoría correcta "
            f"| {j['rechazados_con_categoria_correcta']} |"
        )
        print()
        print(
            "Las dos últimas filas son el motivo de juzgar el razonamiento aparte: "
            "un acierto con razonamiento malo es suerte, y va a dejar de acertar "
            "en cuanto cambie el fraseo del ticket."
        )
        print()

    fallados = [r for r in registros if r.categoria_obtenida and not r.acierto]
    if fallados:
        print("## Casos fallados")
        print()
        print("| id | esperado | predicho | conf. | borde | consulta |")
        print("|---|---|---|---|---|---|")
        for r in fallados:
            texto = r.texto[:70].replace("|", "/")
            print(
                f"| {r.caso_id} | {r.categoria_esperada} | {r.categoria_obtenida} | "
                f"{r.confidence:.2f} | {'sí' if r.borde else 'no'} | {texto} |"
            )
        print()

    if resumen["guardrails"]["ids_bloqueados"]:
        print(
            "Atención: estas consultas legítimas fueron bloqueadas por un "
            "guardrail: " + ", ".join(resumen["guardrails"]["ids_bloqueados"])
        )
        print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Corre la suite de evals del triage.")
    parser.add_argument("--provider", default=None, help="openai | gemini | stub")
    parser.add_argument("--model", default=None)
    parser.add_argument("--prompt", default=None, help="versión de prompt")
    parser.add_argument(
        "--dataset",
        default=str(config.EVALS_DIR / "dataset.jsonl"),
        help="ruta del dataset etiquetado",
    )
    parser.add_argument("--limit", type=int, default=None, help="corre sólo los primeros N casos")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="ignora la caché. Usalo cuando midas latencia o costo reales.",
    )
    parser.add_argument(
        "--juez",
        action="store_true",
        help="evalúa el razonamiento con LLM-as-judge (sólo prompts que lo producen)",
    )
    parser.add_argument("--out", default=None, help="archivo de resultados")
    parser.add_argument("--quiet", action="store_true", help="sin progreso en stderr")
    args = parser.parse_args(argv)

    casos = load_dataset(Path(args.dataset))
    if args.limit:
        casos = casos[: args.limit]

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

    juez = None
    if args.juez:
        from judge import construir_juez

        try:
            juez = construir_juez(service.provider.name)
        except Exception as exc:
            print(f"no se pudo armar el juez: {exc}", file=sys.stderr)
            return 1
        if service.prompt.output_mode != "text":
            print(
                f"aviso: el prompt {service.prompt.version} no produce bloque "
                "<razonamiento>, así que no hay nada que juzgar",
                file=sys.stderr,
            )

    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provider": service.provider.name,
        "model": service.provider.model,
        "prompt": service.prompt.version,
        "technique": service.prompt.technique,
        "output_mode": service.prompt.output_mode,
        "dataset": args.dataset,
        "cache_usada": service.use_cache,
        "policy_version": config.POLICY_VERSION,
        "thresholds_version": config.thresholds_version(),
        "umbral_minimo": UMBRAL_MINIMO,
    }

    if not args.quiet:
        print(
            f"corriendo {len(casos)} casos con {meta['provider']}/{meta['model']} "
            f"y prompt {meta['prompt']}",
            file=sys.stderr,
        )

    inicio = time.perf_counter()
    registros = run_cases(service, casos, args.quiet, juez)
    meta["duracion_total_s"] = round(time.perf_counter() - inicio, 2)

    resumen = summarize(registros)
    print_report(resumen, meta, registros)

    out = Path(
        args.out
        or config.EVALS_DIR
        / "results"
        / f"eval_{meta['prompt']}_{meta['provider']}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.jsonl"
    )
    guardar_corrida(registros, meta, resumen, out)
    print(f"corrida guardada en {out}", file=sys.stderr)

    # Código de salida distinto cuando hay regresión: así el runner sirve
    # como compuerta en un pipeline, no sólo como reporte para leer.
    return 4 if resumen["categorias_bajo_umbral"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
