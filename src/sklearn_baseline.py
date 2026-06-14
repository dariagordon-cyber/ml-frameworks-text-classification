from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from sklearn.pipeline import Pipeline


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


def load_data():
    categories = [
        "rec.sport.baseball",
        "sci.med",
        "comp.graphics",
        "talk.politics.misc",
    ]

    train_data = fetch_20newsgroups(
        subset="train",
        categories=categories,
        remove=("headers", "footers", "quotes"),
    )

    test_data = fetch_20newsgroups(
        subset="test",
        categories=categories,
        remove=("headers", "footers", "quotes"),
    )

    return train_data, test_data


def train_model(train_data):
    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    max_features=10000,
                    ngram_range=(1, 2),
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(train_data.data, train_data.target)
    return model


def evaluate_model(model, test_data):
    predictions = model.predict(test_data.data)

    accuracy = accuracy_score(test_data.target, predictions)
    macro_f1 = f1_score(test_data.target, predictions, average="macro")
    weighted_f1 = f1_score(test_data.target, predictions, average="weighted")

    print("Scikit-learn baseline results")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    report = classification_report(
        test_data.target,
        predictions,
        target_names=test_data.target_names,
        output_dict=True,
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(RESULTS_DIR / "sklearn_classification_report.csv")

    metrics = pd.DataFrame(
        [
            {
                "model": "TF-IDF + Logistic Regression",
                "framework": "Scikit-learn",
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
            }
        ]
    )

    metrics.to_csv(RESULTS_DIR / "metrics_comparison.csv", index=False)

    cm = confusion_matrix(test_data.target, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=test_data.target_names,
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    display.plot(ax=ax, xticks_rotation=45)
    plt.title("Scikit-learn Baseline Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "sklearn_confusion_matrix.png")
    plt.close()

    return metrics


def save_model(model):
    joblib.dump(model, RESULTS_DIR / "sklearn_baseline_model.joblib")


def main():
    train_data, test_data = load_data()
    model = train_model(train_data)
    evaluate_model(model, test_data)
    save_model(model)


if __name__ == "__main__":
    main()