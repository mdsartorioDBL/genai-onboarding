import pandas as pd
from pathlib import Path

from clasificador import classify_review, CATEGORIES
from costos import calculate_cost
from metricas import evaluate


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "clasificador" / "Dataset.xlsx"
OUTPUT_DIR = BASE_DIR / "clasificador" / "resultados"

OUTPUT_DIR.mkdir(exist_ok=True)


# Configuraciones de los experimentos
EXPERIMENTS = [
    {
        "model": "gpt-6-luna",
        "prompt": "standard",
        "max_tokens": 30
    },
    {
        "model": "gpt-6-sol",
        "prompt": "standard",
        "max_tokens": 30
    },
    {
        "model": "gpt-6-luna",
        "prompt": "detailed",
        "max_tokens": 30
    },
    {
        "model": "gpt-6-luna",
        "prompt": "standard",
        "max_tokens": 60
    }
]


def run_experiment(df, config):

    results = []

    model = config["model"]

    print(
        f"\nEjecutando: {model} | "
        f"Prompt: {config['prompt']} | "
        f"Max tokens: {config['max_tokens']}"
    )

    for index, row in df.iterrows():

        review = str(row["Texto"])
        real_sentiment = str(row["Sentimiento"]).strip().lower()

        try:
            classification = classify_review(
                review=review,
                model=model,
                max_output_tokens=config["max_tokens"],
                prompt_version=config["prompt"]
            )

            costs = calculate_cost(
                model,
                classification["input_tokens"],
                classification["output_tokens"]
            )

            results.append({
                "texto": review,
                "real": real_sentiment,
                "predicted": classification["prediction"],
                "model": model,
                "prompt": config["prompt"],
                "max_tokens": config["max_tokens"],
                "input_tokens": classification["input_tokens"],
                "output_tokens": classification["output_tokens"],
                "input_cost": costs["input_cost"],
                "output_cost": costs["output_cost"],
                "total_cost": costs["total_cost"]
            })

        except Exception as error:
            print(f"Error en reseña {index}: {error}")

            results.append({
                "texto": review,
                "real": real_sentiment,
                "predicted": "ERROR",
                "model": model,
                "prompt": config["prompt"],
                "max_tokens": config["max_tokens"],
                "input_tokens": 0,
                "output_tokens": 0,
                "input_cost": 0,
                "output_cost": 0,
                "total_cost": 0
            })

    return pd.DataFrame(results)


def main():

    # Leer Excel
    df = pd.read_excel(INPUT_FILE)

    # Validar columnas
    required_columns = ["Texto", "Sentimiento"]

    if not all(col in df.columns for col in required_columns):
        raise ValueError("El Excel debe tener Texto y Sentimiento")

    df = df.dropna(subset=required_columns).copy()

    df["Texto"] = df["Texto"].astype(str)
    df["Sentimiento"] = df["Sentimiento"].astype(str).str.strip().str.lower()

    invalid_labels = set(df["Sentimiento"]) - set(CATEGORIES)

    if invalid_labels:
        raise ValueError(
            f"Categorías desconocidas en Excel: {invalid_labels}"
        )

    all_results = []
    summary = []

    # Ejecutar experimentos
    for config in EXPERIMENTS:

        result = run_experiment(df, config)

        all_results.append(result)

        # Evaluar solamente llamadas exitosas
        valid = result[
            result["predicted"].isin(CATEGORIES)
        ]

        metrics = evaluate(
            valid["real"],
            valid["predicted"]
        )

        total_cost = result["total_cost"].sum()

        input_tokens = result["input_tokens"].sum()
        output_tokens = result["output_tokens"].sum()

        summary.append({
            "model": config["model"],
            "prompt": config["prompt"],
            "max_tokens": config["max_tokens"],
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_cost": total_cost,
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "monthly_projection": (
                total_cost / len(df) * 100000
            ),
            "successful_calls": len(valid),
            "total_reviews": len(df)
        })

    # Guardar resultados individuales
    final_results = pd.concat(
        all_results,
        ignore_index=True
    )

    final_results.to_excel(
        OUTPUT_DIR / "clasificaciones.xlsx",
        index=False
    )

    # Guardar resumen comparativo
    summary_df = pd.DataFrame(summary)

    summary_df.to_excel(
        OUTPUT_DIR / "comparacion.xlsx",
        index=False
    )

    print("\n===== COMPARACIÓN DE EXPERIMENTOS =====")

    print(
        summary_df.to_string(index=False)
    )

    print("\nResultados guardados en la carpeta resultados/")


if __name__ == "__main__":
    main()