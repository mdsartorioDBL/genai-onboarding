import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

CATEGORIES = ["positivo", "negativo", "neutral"]


def classify_review(
    review,
    model,
    max_output_tokens=30,
    prompt_version="standard"
):
    prompts = {
        "standard": (
            "Clasifica la reseña según su sentimiento. "
            "Elegí una única categoría entre las permitidas. "
            "Devolvé únicamente el nombre de la categoría."
        ),
        "detailed": (
            "Analiza cuidadosamente la reseña. "
            "Tené en cuenta el sentimiento general expresado "
            "por el autor y no solamente palabras aisladas. "
            "Elegí la categoría que mejor represente la opinión. "
            "Devolvé únicamente el nombre de la categoría."
        )
    }

    if prompt_version not in prompts:
        raise ValueError("Prompt no válido")

    instructions = (
        f"{prompts[prompt_version]}\n"
        f"Categorías permitidas: {', '.join(CATEGORIES)}"
    )

    response = client.responses.create(
        model=model,
        instructions=instructions,
        input=review,
        max_output_tokens=max_output_tokens
    )

    prediction = response.output_text.strip()
    normalized_prediction = prediction.lower()

    if normalized_prediction not in CATEGORIES:
        prediction = f"{prediction} (INVALID)" if prediction else "(INVALID)"
    else:
        prediction = normalized_prediction

    return {
        "prediction": prediction,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens
    }