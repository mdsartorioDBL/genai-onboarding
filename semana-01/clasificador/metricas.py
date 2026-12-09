from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


def evaluate(real, predicted):

    return {
        "accuracy": accuracy_score(real, predicted),

        "f1_macro": f1_score(
            real,
            predicted,
            average="macro",
            zero_division=0
        ),

        "report": classification_report(
            real,
            predicted,
            zero_division=0
        )
    }