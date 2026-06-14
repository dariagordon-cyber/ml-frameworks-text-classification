from pathlib import Path
import re
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from torch import nn
from torch.utils.data import Dataset, DataLoader


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")


def tokenize(text):
    text = text.lower()
    return re.findall(r"\b\w+\b", text)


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


def build_vocab(texts, max_vocab_size=20000, min_freq=2):
    counter = Counter()

    for text in texts:
        counter.update(tokenize(text))

    vocab = {
        "<pad>": 0,
        "<unk>": 1,
    }

    for word, freq in counter.most_common(max_vocab_size):
        if freq >= min_freq:
            vocab[word] = len(vocab)

    return vocab


def text_to_ids(text, vocab):
    tokens = tokenize(text)
    ids = [vocab.get(token, vocab["<unk>"]) for token in tokens]

    if len(ids) == 0:
        ids = [vocab["<unk>"]]

    return ids


class TextClassificationDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        text_ids = text_to_ids(self.texts[index], self.vocab)
        label = self.labels[index]

        return torch.tensor(text_ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


def collate_batch(batch):
    label_list = []
    text_list = []
    offsets = [0]

    for text, label in batch:
        label_list.append(label)
        text_list.append(text)
        offsets.append(text.size(0))

    labels = torch.tensor(label_list, dtype=torch.long)
    offsets = torch.tensor(offsets[:-1]).cumsum(dim=0)
    texts = torch.cat(text_list)

    return texts, offsets, labels


class TextClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_classes):
        super().__init__()

        self.embedding = nn.EmbeddingBag(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            sparse=False,
        )

        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, text, offsets):
        embedded = self.embedding(text, offsets)
        output = self.classifier(embedded)
        return output


def train_model(model, train_loader, num_epochs=5, learning_rate=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    model.to(DEVICE)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for texts, offsets, labels in train_loader:
            texts = texts.to(DEVICE)
            offsets = offsets.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(texts, offsets)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {average_loss:.4f}")

    return model


def evaluate_model(model, test_loader, target_names):
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for texts, offsets, labels in test_loader:
            texts = texts.to(DEVICE)
            offsets = offsets.to(DEVICE)

            outputs = model(texts, offsets)
            predictions = torch.argmax(outputs, dim=1).cpu().numpy()

            all_predictions.extend(predictions)
            all_labels.extend(labels.numpy())

    accuracy = accuracy_score(all_labels, all_predictions)
    macro_f1 = f1_score(all_labels, all_predictions, average="macro")
    weighted_f1 = f1_score(all_labels, all_predictions, average="weighted")

    print("PyTorch model results")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=target_names,
        output_dict=True,
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(RESULTS_DIR / "pytorch_classification_report.csv")

    new_metrics = pd.DataFrame(
        [
            {
                "model": "EmbeddingBag Neural Classifier",
                "framework": "PyTorch",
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
            existing_metrics["framework"] != "PyTorch"
        ]
        metrics = pd.concat([existing_metrics, new_metrics], ignore_index=True)
    else:
        metrics = new_metrics

    metrics.to_csv(metrics_path, index=False)

    cm = confusion_matrix(all_labels, all_predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=target_names,
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    display.plot(ax=ax, xticks_rotation=45)
    plt.title("PyTorch Model Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pytorch_confusion_matrix.png")
    plt.close()

    return accuracy, macro_f1, weighted_f1


def save_model(model, vocab):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab": vocab,
        },
        RESULTS_DIR / "pytorch_model.pt",
    )


def main():
    train_data, test_data = load_data()

    vocab = build_vocab(train_data.data)

    train_dataset = TextClassificationDataset(
        train_data.data,
        train_data.target,
        vocab,
    )

    test_dataset = TextClassificationDataset(
        test_data.data,
        test_data.target,
        vocab,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=collate_batch,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=collate_batch,
    )

    model = TextClassifier(
        vocab_size=len(vocab),
        embedding_dim=100,
        num_classes=len(train_data.target_names),
    )

    model = train_model(model, train_loader)
    evaluate_model(model, test_loader, train_data.target_names)
    save_model(model, vocab)


if __name__ == "__main__":
    main()