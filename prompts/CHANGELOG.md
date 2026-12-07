# Historial de prompts

Cada versión vive en su propio archivo YAML y no se edita en el lugar: una
versión nueva es un archivo nuevo. Así una corrida de evals vieja sigue
siendo reproducible, porque el prompt con el que se corrió todavía existe
tal cual estaba.

El campo `rationale` de cada YAML explica la hipótesis de esa versión. Acá
queda el qué cambió, por qué, y qué dieron los números.

---

## v1_zero_shot (2026-12-07)

**Qué es:** línea de base. Rol, definiciones de las cuatro categorías y tres
criterios de desempate. Ningún ejemplo resuelto.

**Por qué:** antes de pagar tokens por ejemplos en cada request hay que
saber cuánto se gana con ellos. Sin esta línea de base, cualquier número de
v2 parece bueno porque no hay con qué compararlo.

**Resultado:** pendiente de medir.

---

## v2_few_shot (2026-12-07)

**Qué cambió respecto de v1:** se agregaron 8 ejemplos resueltos.

**Por qué:** v1 explica bien qué significa cada categoría, pero no fija el
tono ni el largo de `answer`, y deja ambiguos los límites donde una
categoría nombra a otra. Dos de los 8 ejemplos atacan específicamente esos
bordes: precio de un plan ya contratado (billing) contra precio de un plan
que se está evaluando (other), y falla de login por error del sistema
(technical) contra falla por credenciales (account). Un tercer ejemplo tiene
`confidence` 0.35 a propósito, para que el modelo no reporte 0.95 en todo.

**Costo del cambio:** aproximadamente el doble de tokens de entrada por
request. El eval tiene que decir si se justifica.

**Nota sobre contaminación:** ninguno de los 8 ejemplos está en
`evals/dataset.jsonl`. Si estuvieran, el eval mediría el prompt contra su
propio contenido.

**Resultado:** pendiente de medir.

---

## v3_cot (2026-12-07)

**Qué cambió respecto de v2:** pide un bloque `<razonamiento>` de cuatro
líneas antes del JSON — señal textual, categoría elegida, categoría
descartada y por qué, nivel de certeza — y se quitaron los ejemplos.

**Por qué:** en v1 y v2 el modelo no tiene que justificar nada, y ahí es
donde `confidence` queda alta incluso cuando se equivoca. La hipótesis es
que obligarlo a nombrar la señal y a descartar explícitamente la categoría
competidora mejora los casos de borde y calibra mejor la confianza.

**Costo del cambio:** dos cosas, las dos medibles.
1. Tokens de salida: el razonamiento se paga, y en Gemini los tokens de
   razonamiento se facturan como salida, que es la tarifa más cara.
2. Obliga a `output_mode: text`, porque la respuesta ya no es un JSON puro.
   Eso saca la garantía del esquema del proveedor y deja el cumplimiento del
   contrato en manos del parser y del reintento.

**Beneficio adicional:** el bloque `<razonamiento>` es lo que evalúa
`evals/judge.py`, que juzga el razonamiento aparte de si la categoría final
resultó correcta. Eso distingue un acierto entendido de un acierto de
casualidad, algo que el accuracy solo no muestra.

**Resultado:** pendiente de medir.

---

## Cómo se decide cuál queda vigente

Orden fijado antes de correr cualquier eval:

1. Accuracy en los 10 casos marcados `edge` del dataset.
2. Accuracy global, si hay empate técnico (menos de 5 puntos).
3. Separación de `confidence`: la accuracy del subconjunto con confianza
   alta tiene que superar claramente a la del subconjunto con confianza
   baja.
4. Costo por acierto y tasa de cumplimiento del contrato al primer intento,
   como desempate.

Ninguna versión con una categoría por debajo del 70% de recall queda
vigente, por buen promedio global que tenga: significa que hay un tipo de
ticket que el sistema no sabe clasificar.

Comando:

```bash
python evals/compare.py --provider openai --prompts v1_zero_shot,v2_few_shot,v3_cot
```
