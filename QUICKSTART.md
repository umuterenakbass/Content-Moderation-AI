# Quick Start Guide - Social Media Trust & Safety Content Moderation

## 🚀 Getting Started

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Download NLTK Data (One-time setup)

```python
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

## 📊 Explore the Data

### Option 1: Use the Jupyter Notebook (Recommended for beginners)

```powershell
jupyter notebook notebooks/exploratory_analysis.ipynb
```

The notebook includes:
- Data loading and exploration
- Visualization of toxic content distribution
- Text preprocessing
- Model training
- Evaluation metrics
- Submission file generation

### Option 2: Use Command-Line Tools

#### Explore Data
```powershell
python src/data_preprocessing.py --explore --visualize
```

## 🎯 Train a Model

### Train Logistic Regression (Fast, Good Performance)
```powershell
python src/model_training.py --model logistic --sample 50000
```

### Train LSTM Neural Network (Slower, Better Performance)
```powershell
python src/model_training.py --model lstm --epochs 10 --sample 50000
```

### Train CNN-LSTM Hybrid (Best Performance)
```powershell
python src/model_training.py --model cnn_lstm --epochs 15 --sample 50000
```

**Note**: Remove `--sample` parameter to train on full dataset

## 📈 Evaluate the Model

```powershell
python src/model_evaluation.py --model logistic --sample 50000
```

This will generate:
- ROC-AUC scores for each toxic category
- ROC curves visualization
- Confusion matrices
- Sample predictions analysis

## 🔍 Make Predictions

### Test a Single Comment
```powershell
python src/inference.py --model logistic --text "Your comment here"
```

### Detailed Analysis
```powershell
python src/inference.py --model logistic --text "Your comment here" --analyze
```

### Interactive Mode
```powershell
python src/inference.py --model logistic --interactive
```

### Batch Processing (CSV File)
```powershell
python src/inference.py --model logistic --file data/test.csv --output predictions.csv
```

## 📝 Example Workflow

### Complete Training and Evaluation Pipeline

```powershell
# 1. Explore the data
python src/data_preprocessing.py --explore --visualize --sample 10000

# 2. Train model
python src/model_training.py --model logistic --sample 50000

# 3. Evaluate model
python src/model_evaluation.py --model logistic --sample 50000

# 4. Test predictions
python src/inference.py --model logistic --text "This is a test comment" --analyze
```

## 🎨 Example Predictions

```python
# In Python shell or script
from src.inference import ToxicityDetector

# Initialize detector
detector = ToxicityDetector(model_type='logistic', model_prefix='logistic_classifier')

# Analyze content
result = detector.predict_single("I hate your stupid ideas!")
print(result)

# Output:
# {
#   'is_toxic': True,
#   'max_toxicity_score': 0.87,
#   'labels': {
#     'toxic': {'score': 0.87, 'detected': True},
#     'insult': {'score': 0.72, 'detected': True},
#     ...
#   }
# }
```

## 🔧 Troubleshooting

### Large Dataset Issues

If you encounter memory issues with the full dataset:

```powershell
# Use sample parameter
python src/model_training.py --model logistic --sample 100000
```

### TensorFlow Warnings

TensorFlow import warnings are normal and can be ignored. The models will still work correctly.

### Slow Training

For faster training:
1. Use `--sample` parameter to train on subset
2. Use `logistic` model instead of neural networks
3. Consider using GPU for neural networks

## 📊 Model Comparison

| Model | Speed | Performance | Use Case |
|-------|-------|-------------|----------|
| Logistic Regression | ⚡⚡⚡ Fast | 🎯 Good | Production, quick results |
| LSTM | ⚡⚡ Medium | 🎯🎯 Better | Balanced approach |
| CNN-LSTM | ⚡ Slow | 🎯🎯🎯 Best | Maximum accuracy |

## 📁 Output Files

After running the tools, you'll find:

- `models/*.pkl` - Trained models and vectorizers
- `models/*.h5` - Neural network models
- `models/*_roc_curves.png` - Performance visualizations
- `models/*_confusion_matrices.png` - Classification matrices
- `data/my_submission.csv` - Kaggle submission file

## 🆘 Need Help?

Check the README.md for detailed documentation or examine the source code in the `src/` directory.

## 🎓 Next Steps

1. ✅ Run the Jupyter notebook to understand the full workflow
2. ✅ Train models and compare performance
3. ✅ Test with your own text samples
4. ✅ Experiment with different hyperparameters
5. ✅ Deploy the best model for real-time moderation
