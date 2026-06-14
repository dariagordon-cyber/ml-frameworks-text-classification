cat > README.md << 'EOF'
# ML Frameworks Text Classification

This project compares three approaches to NLP text classification using the same dataset:

1. Scikit-learn baseline
2. PyTorch neural model
3. TensorFlow/Keras neural model

The goal is to build practical hands-on experience with different machine learning frameworks and compare their workflows, results, and limitations.

## Dataset

The project uses the 20 Newsgroups dataset from Scikit-learn.

For the first baseline, four categories are used:

- comp.graphics
- rec.sport.baseball
- sci.med
- talk.politics.misc

## Current Progress

### Scikit-learn Baseline

Implemented:

- TF-IDF vectorization
- Logistic Regression classifier
- Accuracy, Macro F1, and Weighted F1 evaluation
- Classification report
- Confusion matrix
- Saved trained model

### Results

| Model | Framework | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| TF-IDF + Logistic Regression | Scikit-learn | 0.8767 | 0.8747 | 0.8766 |

## Project Structure

```text
ml-frameworks-text-classification/
├── src/
│   └── sklearn_baseline.py
├── results/
│   ├── metrics_comparison.csv
│   ├── sklearn_classification_report.csv
│   └── sklearn_baseline_model.joblib
├── figures/
│   └── sklearn_confusion_matrix.png
├── requirements.txt
├── README.md
└── .gitignore