from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


def evaluate(real, predicted, labels=None):

    if len(real) == 0:
        return {
            "accuracy": float("nan"),
            "f1_macro": float("nan"),
            "report": "No hay predicciones para evaluar."
        }

    return {
        "accuracy": accuracy_score(real, predicted),

        "f1_macro": f1_score(
            real,
            predicted,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "report": classification_report(
            real,
            predicted,
            labels=labels,
            zero_division=0
        )
    }