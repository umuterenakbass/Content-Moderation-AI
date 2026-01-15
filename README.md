# Social Media Trust & Safety - Content Moderation System

An automated content moderation system for detecting toxic, abusive, or harmful content in social media comments using machine learning.

## 📋 Overview

This project implements a multi-label text classification system to identify various types of toxic content including:
- **Toxic**: General toxicity
- **Severe Toxic**: Extremely toxic content
- **Obscene**: Obscene language
- **Threat**: Threatening content
- **Insult**: Insulting comments
- **Identity Hate**: Hate speech based on identity

## 🗂️ Dataset

Using the **Toxic Comment Classification Challenge** dataset from Kaggle with:
- Training data: Comments with multi-label annotations
- Test data: Comments for prediction
- 6 binary classification labels per comment

## 🏗️ Project Structure

```
AI Content Moderation/
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── test_labels.csv
│   └── sample_submission.csv
├── src/
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── inference.py
├── models/
│   └── (trained models saved here)
├── notebooks/
│   └── exploratory_analysis.ipynb
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### Installation

```bash
pip install -r requirements.txt
```

### Usage

1. **Data Exploration**
   ```bash
   python src/data_preprocessing.py --explore
   ```

2. **Train Model**
   ```bash
   python src/model_training.py
   ```

3. **Evaluate Model**
   ```bash
   python src/model_evaluation.py
   ```

4. **Make Predictions**
   ```bash
   python src/inference.py --text "Your comment here"
   ```

## 📊 Models

The system supports multiple approaches:
- **Logistic Regression** with TF-IDF features
- **LSTM/GRU** Neural Networks
- **BERT-based** Transformers (for advanced use)

## 🎯 Evaluation Metrics

- ROC-AUC Score (primary metric)
- Precision, Recall, F1-Score
- Confusion Matrix for each label

## 📈 Results

Results will be saved in the `models/` directory with performance metrics.

## 🤝 Contributing

This is a project for social media trust and safety initiatives.

## 📄 License

Educational and research purposes.
