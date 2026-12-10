"""Experimento sintético del corpus de prueba del TFG."""

import random

SEED = 2718
PREDICTIONS = (1, 0, 1, 1, 0)
LABELS = (1, 0, 0, 1, 0)


def evaluate() -> float:
    examples = list(zip(PREDICTIONS, LABELS))
    random.Random(SEED).shuffle(examples)
    return sum(prediction == label for prediction, label in examples) / len(examples)


if __name__ == "__main__":
    print(f"Exactitud sintética: {evaluate():.0%}")
