import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

with open(BASE_DIR / "clasificador" / "precios.json", encoding="utf-8") as file:
    PRICES = json.load(file)


def calculate_cost(model, input_tokens, output_tokens):

    model_prices = PRICES[model]

    input_cost = (
        input_tokens * model_prices["input"] / 1_000_000
    )

    output_cost = (
        output_tokens * model_prices["output"] / 1_000_000
    )

    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost
    }