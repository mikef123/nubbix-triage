# Tests unitarios

Estos tests cubren los componentes que tienen una respuesta correcta
verificable: los guardrails, la redacción de datos personales, la validación
del contrato y el mapeo de errores de la API.

**No son los evals.** Los evals miden qué tan bien clasifica el modelo, y eso
no es un assert: es un score que se compara entre versiones de prompt. Esa
parte vive en `evals/runner.py` como script, no como suite de testing.

La diferencia práctica: estos tests corren sin red y sin gastar un token, y
tienen que pasar siempre. Los evals cuestan dinero y dan un número, no un
booleano.

```bash
pip install pytest
pytest tests/ -v
```
