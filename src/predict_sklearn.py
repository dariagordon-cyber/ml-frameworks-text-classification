from pathlib import Path

import joblib


MODEL_PATH = Path("results/sklearn_baseline_model.joblib")

CLASS_NAMES = [
    "comp.graphics",
    "rec.sport.baseball",
    "sci.med",
    "talk.politics.misc",
]


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run src/sklearn_baseline.py first."
        )

    return joblib.load(MODEL_PATH)


def predict_examples(model):
    examples = [
        "The team won the baseball game after a strong performance by the pitcher.",
        "The patient reported symptoms including fever, headache, and chest pain.",
        "This software can render 3D images and computer graphics efficiently.",
        "The government announced a new policy after the political debate.",
    ]

    predictions = model.predict(examples)

    for text, prediction in zip(examples, predictions):
        label = CLASS_NAMES[prediction]

        print("=" * 80)
        print(f"Text: {text}")
        print(f"Predicted class: {label}")


def main():
    model = load_model()
    predict_examples(model)


if __name__ == "__main__":
    main()