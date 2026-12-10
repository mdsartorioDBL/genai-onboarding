# Clasificador de reseñas

Experimentos de clasificación de sentimiento de reseñas usando distintos modelos,
prompts y límites de tokens de salida.

## Resultados

Cada escenario se ejecutó sobre las mismas 300 reseñas. Los aciertos se cuentan
comparando la predicción con la etiqueta real; una salida marcada como
`(INVALID)` cuenta como incorrecta. Los errores de llamada no ocurrieron en
estos resultados.

| Modelo | Prompt | Max tokens | Tokens de entrada | Tokens de salida | Costo total (USD) | Aciertos / 300 | Outputs inválidos | Accuracy con inválidos | Accuracy sin inválidos | Proyección mensual (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-6-luna | standard | 30 | 16.159 | 6.928 | $0.002540 | 218 | 75 | 72,67% | 96,89% | $0.846650 |
| gpt-6-sol | standard | 30 | 16.628 | 3.300 | $0.033128 | 233 | 54 | 77,67% | 94,72% | $11.042667 |
| gpt-6-luna | detailed | 30 | 20.930 | 7.162 | $0.002837 | 202 | 94 | 67,33% | 98,06% | $0.945667 |
| gpt-6-luna | standard | 60 | 16.977 | 8.157 | $0.002888 | 257 | 13 | 85,67% | 89,55% | $0.962700 |

La accuracy **con inválidos** considera cada output inválido como una predicción
incorrecta. La accuracy **sin inválidos** calcula la métrica solo sobre las
respuestas que coinciden con una categoría permitida.

La proyección estima el costo de 100.000 textos usando el costo promedio
observado por reseña en cada escenario:

```text
costo total / 300 × 100.000
```

Los precios están configurados en
[`semana-01/clasificador/precios.json`](semana-01/clasificador/precios.json)
y expresados en USD por millón de tokens. Al ejecutar
[`semana-01/clasificador/main.py`](semana-01/clasificador/main.py), los
resultados detallados se guardan en `semana-01/clasificador/resultados/`.