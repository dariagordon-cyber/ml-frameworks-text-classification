# ML Frameworks Text Classification

This project compares three machine learning frameworks on the same NLP text-classification task:

1. Scikit-learn
2. PyTorch
3. TensorFlow/Keras

The goal of the project is to build practical hands-on experience with classical machine learning, manual neural network training, and high-level deep learning workflows for text classification.

## Dataset

The project uses the 20 Newsgroups dataset from Scikit-learn.

Four categories are used:

* `comp.graphics`
* `rec.sport.baseball`
* `sci.med`
* `talk.politics.misc`

The task is multi-class text classification: each document must be assigned to one of the four categories.

## Models

### 1. Scikit-learn Baseline

The Scikit-learn baseline uses:

* TF-IDF vectorization
* Logistic Regression classifier
* Accuracy, Macro F1, and Weighted F1 evaluation
* Classification report
* Confusion matrix
* Saved model with `joblib`

### 2. PyTorch Neural Classifier

The PyTorch model uses:

* Custom text preprocessing
* Vocabulary creation
* Custom `Dataset` class
* `DataLoader`
* `EmbeddingBag` layer
* Linear classification layer
* Manual training loop
* `CrossEntropyLoss`
* Adam optimizer
* Evaluation with Scikit-learn metrics

### 3. TensorFlow/Keras Neural Classifier

The TensorFlow/Keras model uses:

* `TextVectorization` layer
* `Embedding` layer
* `Conv1D` layer
* `GlobalMaxPooling1D`
* Dense layers
* Dropout
* `model.compile()`
* `model.fit()`
* `model.predict()`
* Classification report and confusion matrix

## Results

| Model                             | Framework        | Accuracy | Macro F1 | Weighted F1 |
| --------------------------------- | ---------------- | -------: | -------: | ----------: |
| TF-IDF + Logistic Regression      | Scikit-learn     |   0.8767 |   0.8747 |      0.8766 |
| EmbeddingBag Neural Classifier    | PyTorch          |   0.6515 |   0.6135 |      0.6278 |
| Embedding + CNN Neural Classifier | TensorFlow/Keras |   0.8445 |   0.8415 |      0.8439 |

## Discussion

The Scikit-learn TF-IDF + Logistic Regression baseline achieved the best performance. This is expected for a classical text-classification task where sparse TF-IDF features are highly effective.

The TensorFlow/Keras CNN model also performed well and achieved results close to the Scikit-learn baseline. This model demonstrates a high-level deep learning workflow for text classification.

The PyTorch model achieved lower performance, but it is useful because it demonstrates the manual training workflow: building a dataset, creating dataloaders, defining a neural model, writing a training loop, computing loss, updating weights, and evaluating predictions.

## Project Structure

```text
ml-frameworks-text-classification/
├── src/
│   ├── sklearn_baseline.py
│   ├── pytorch_model.py
│   ├── keras_model.py
│   └── predict_sklearn.py
├── results/
│   ├── metrics_comparison.csv
│   ├── sklearn_classification_report.csv
│   ├── pytorch_classification_report.csv
│   ├── keras_classification_report.csv
│   ├── sklearn_baseline_model.joblib
│   ├── pytorch_model.pt
│   └── keras_model.keras
├── figures/
│   ├── sklearn_confusion_matrix.png
│   ├── pytorch_confusion_matrix.png
│   └── keras_confusion_matrix.png
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Scikit-learn baseline:

```bash
python src/sklearn_baseline.py
```

Run the PyTorch model:

```bash
python src/pytorch_model.py
```

Run the TensorFlow/Keras model:

```bash
python src/keras_model.py
```

Run prediction examples with the Scikit-learn model:

```bash
python src/predict_sklearn.py
```

## Outputs

The project produces:

* Metrics comparison table
* Classification reports
* Confusion matrices
* Saved trained models
* Prediction examples for new text inputs

## Limitations

This project uses a small subset of the 20 Newsgroups dataset with four categories. The models are intended for framework comparison and portfolio demonstration, not for production deployment.

The PyTorch model is intentionally simple and does not use pretrained embeddings or transformer-based architectures. Its main purpose is to demonstrate the manual neural network training process.

The TensorFlow/Keras model performs well, but it is still a relatively small neural network and was not extensively tuned.

## Technologies and Skills

- Python
- Scikit-learn
- PyTorch
- TensorFlow/Keras
- TF-IDF feature extraction
- Logistic Regression
- Neural text classification
- PyTorch Dataset and DataLoader
- Manual training loop
- TensorFlow/Keras TextVectorization
- CNN-based text classification
- Classification metrics
- Confusion matrix analysis
- Model comparison
- Git and GitHub