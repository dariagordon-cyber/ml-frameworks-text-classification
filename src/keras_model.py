from pathlib import Path
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(42)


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


def build_model(num_classes):
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=20000,
        output_mode="int",
        output_sequence_length=500,
        standardize="lower_and_strip_punctuation",
    )

    model = tf.keras.Sequential(
        [
            vectorizer,
            tf.keras.layers.Embedding(
                input_dim=20000,
                output_dim=128,
            ),
            tf.keras.layers.Conv1D(
                filters=128,
                kernel_size=5,
                activation="relu",
            ),
            tf.keras.layers.GlobalMaxPooling1D(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model, vectorizer


def train_model(model, vectorizer, train_data):
    train_texts = tf.constant(train_data.data, dtype=tf.string)
    train_labels = tf.constant(train_data.target, dtype=tf.int32)

    vectorizer.adapt(train_texts)

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    )

    history = model.fit(
        train_texts,
        train_labels,
        epochs=10,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=1,
    )

    return model, history


def evaluate_model(model, test_data):
    test_texts = tf.constant(test_data.data, dtype=tf.string)
    test_labels = test_data.target

    probabilities = model.predict(test_texts)
    predictions = probabilities.argmax(axis=1)

    accuracy = accuracy_score(test_labels, predictions)
    macro_f1 = f1_score(test_labels, predictions, average="macro")
    weighted_f1 = f1_score(test_labels, predictions, average="weighted")

    print("TensorFlow/Keras model results")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    report = classification_report(
        test_labels,
        predictions,
        target_names=test_data.target_names,
        output_dict=True,
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(RESULTS_DIR / "keras_classification_report.csv")

    new_metrics = pd.DataFrame(
        [
            {
                "model": "Embedding + CNN Neural Classifier",
                "framework": "TensorFlow/Keras",
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
            }
        ]
    )

    metrics_path = RESULTS_DIR / "metrics_comparison.csv"

    if metrics_path.exists():
        existing_metrics = pd.read_csv(metrics_path)
        existing_metrics = existing_metrics[
            existing_metrics["framework"] != "TensorFlow/Keras"
        ]
        metrics = pd.concat([existing_metrics, new_metrics], ignore_index=True)
    else:
        metrics = new_metrics

    metrics.to_csv(metrics_path, index=False)

    cm = confusion_matrix(test_labels, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=test_data.target_names,
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    display.plot(ax=ax, xticks_rotation=45)
    plt.title("TensorFlow/Keras Model Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "keras_confusion_matrix.png")
    plt.close()

    return accuracy, macro_f1, weighted_f1


def save_model(model):
    model.save(RESULTS_DIR / "keras_model.keras")


def main():
    train_data, test_data = load_data()

    model, vectorizer = build_model(num_classes=len(train_data.target_names))

    model, history = train_model(
        model=model,
        vectorizer=vectorizer,
        train_data=train_data,
    )

    evaluate_model(model, test_data)
    save_model(model)


if __name__ == "__main__":
    main()