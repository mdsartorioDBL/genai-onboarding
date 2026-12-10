import pandas as pd
from pathlib import Path

from clasificador import classify_review, CATEGORIES
from costos import calculate_cost
from metricas import evaluate


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "clasificador" / "Dataset.xlsx"
OUTPUT_DIR = BASE_DIR / "clasificador" /"resultados"
RESULTS_PROGRESS_FILE = OUTPUT_DIR / "clasificaciones_progreso.csv"
SUMMARY_PROGRESS_FILE = OUTPUT_DIR / "comparacion_progreso.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

RESULT_COLUMNS = [
    "texto",
    "real",
    "predicted",
    "model",
    "prompt",
    "max_tokens",
    "input_tokens",
    "output_tokens",
    "input_cost",
    "output_cost",
    "total_cost"
]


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


def run_experiment(df, config, progress_file):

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

        pd.DataFrame([results[-1]]).to_csv(
            progress_file,
            mode="a",
            header=False,
            index=False
        )

    return pd.DataFrame(results)


def save_classifications(results_by_experiment, experiments, output_file):

    if len(results_by_experiment) != len(experiments):
        raise ValueError("Debe haber un resultado por cada experimento")

    with pd.ExcelWriter(output_file) as writer:
        for number, (config, result) in enumerate(
            zip(experiments, results_by_experiment),
            start=1
        ):
            sheet_name = (
                f"{number}_{config['model']}_{config['prompt']}_"
                f"{config['max_tokens']}"
            )
            sheet_name = "".join(
                "_" if char in "[]:*?/\\" else char
                for char in sheet_name
            )[:31]

            result.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False
            )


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

    pd.DataFrame(columns=RESULT_COLUMNS).to_csv(
        RESULTS_PROGRESS_FILE,
        index=False
    )
    SUMMARY_PROGRESS_FILE.write_text("", encoding="utf-8")

    # Ejecutar experimentos
    for config in EXPERIMENTS:

        result = run_experiment(df, config, RESULTS_PROGRESS_FILE)

        all_results.append(result)

        # Los errores de llamada no son outputs del modelo y quedan fuera.
        attempted = result[result["predicted"] != "ERROR"]
        valid = result[
            result["predicted"].isin(CATEGORIES)
        ]

        metrics_including_invalid = evaluate(
            attempted["real"],
            attempted["predicted"],
            labels=CATEGORIES
        )
        metrics_excluding_invalid = evaluate(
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
            "accuracy_including_invalid": metrics_including_invalid["accuracy"],
            "f1_macro_including_invalid": metrics_including_invalid["f1_macro"],
            "accuracy_excluding_invalid": metrics_excluding_invalid["accuracy"],
            "f1_macro_excluding_invalid": metrics_excluding_invalid["f1_macro"],
            "monthly_projection": (
                total_cost / len(df) * 100000
            ),
            "successful_calls": len(valid),
            "invalid_outputs": result["predicted"].str.endswith(
                "(INVALID)"
            ).sum(),
            "failed_calls": (result["predicted"] == "ERROR").sum(),
            "evaluated_calls": len(attempted),
            "total_reviews": len(df)
        })

        pd.DataFrame(summary).to_csv(
            SUMMARY_PROGRESS_FILE,
            index=False
        )

    # Guardar cada escenario en una hoja distinta
    save_classifications(
        all_results,
        EXPERIMENTS,
        OUTPUT_DIR / "clasificaciones.xlsx",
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