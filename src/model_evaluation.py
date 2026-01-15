"""
Model Evaluation Module for Toxic Comment Classification
Provides comprehensive evaluation metrics and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib

from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix, roc_curve, auc
)

from src.data_preprocessing import ToxicCommentPreprocessor
from src.model_training import ToxicCommentClassifier


class ModelEvaluator:
    """Evaluator for toxic comment classification models"""
    
    def __init__(self, model_type='logistic'):
        self.model_type = model_type
        self.label_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
        self.classifier = None
        
    def load_model(self, model_prefix):
        """Load trained model"""
        self.classifier = ToxicCommentClassifier(model_type=self.model_type)
        self.classifier.load_model(filename_prefix=model_prefix)
        print(f"Loaded {self.model_type} model")
    
    def evaluate_model(self, X_test, y_test, threshold=0.5):
        """Comprehensive model evaluation"""
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Make predictions
        print("\nGenerating predictions...")
        if self.model_type == 'logistic':
            X_test_vec = self.classifier.vectorizer.transform(X_test)
            y_pred_proba = self.classifier.model.predict(X_test_vec)
        else:
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            X_test_seq = self.classifier.tokenizer.texts_to_sequences(X_test)
            X_test_pad = pad_sequences(X_test_seq, maxlen=self.classifier.max_length,
                                      padding='post', truncating='post')
            y_pred_proba = self.classifier.model.predict(X_test_pad)
        
        # Apply threshold
        y_pred = (y_pred_proba > threshold).astype(int)
        
        # Calculate metrics for each label
        results = {}
        print("\nPer-Label Metrics:")
        print("-" * 80)
        print(f"{'Label':<20} {'ROC-AUC':>10} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
        print("-" * 80)
        
        for i, label in enumerate(self.label_columns):
            if self.model_type == 'logistic':
                y_true = y_test[label]
                y_pred_label = y_pred[:, i]
                y_pred_proba_label = y_pred_proba[:, i]
            else:
                y_true = y_test.iloc[:, i]
                y_pred_label = y_pred[:, i]
                y_pred_proba_label = y_pred_proba[:, i]
            
            roc_auc = roc_auc_score(y_true, y_pred_proba_label)
            accuracy = accuracy_score(y_true, y_pred_label)
            precision = precision_score(y_true, y_pred_label, zero_division=0)
            recall = recall_score(y_true, y_pred_label, zero_division=0)
            f1 = f1_score(y_true, y_pred_label, zero_division=0)
            
            results[label] = {
                'roc_auc': roc_auc,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
            
            print(f"{label:<20} {roc_auc:>10.4f} {accuracy:>10.4f} {precision:>10.4f} {recall:>10.4f} {f1:>10.4f}")
        
        # Overall metrics
        print("-" * 80)
        mean_roc_auc = np.mean([results[label]['roc_auc'] for label in self.label_columns])
        mean_f1 = np.mean([results[label]['f1'] for label in self.label_columns])
        print(f"{'AVERAGE':<20} {mean_roc_auc:>10.4f} {'':>10} {'':>10} {'':>10} {mean_f1:>10.4f}")
        print("-" * 80)
        
        return results, y_pred, y_pred_proba
    
    def plot_roc_curves(self, X_test, y_test, save_path='models/roc_curves.png'):
        """Plot ROC curves for all labels"""
        print("\nGenerating ROC curves...")
        
        # Make predictions
        if self.model_type == 'logistic':
            X_test_vec = self.classifier.vectorizer.transform(X_test)
            y_pred_proba = self.classifier.model.predict(X_test_vec)
        else:
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            X_test_seq = self.classifier.tokenizer.texts_to_sequences(X_test)
            X_test_pad = pad_sequences(X_test_seq, maxlen=self.classifier.max_length,
                                      padding='post', truncating='post')
            y_pred_proba = self.classifier.model.predict(X_test_pad)
        
        # Create plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        for i, label in enumerate(self.label_columns):
            if self.model_type == 'logistic':
                y_true = y_test[label]
                y_pred_proba_label = y_pred_proba[:, i]
            else:
                y_true = y_test.iloc[:, i]
                y_pred_proba_label = y_pred_proba[:, i]
            
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba_label)
            roc_auc = auc(fpr, tpr)
            
            axes[i].plot(fpr, tpr, color='darkorange', lw=2,
                        label=f'ROC curve (AUC = {roc_auc:.4f})')
            axes[i].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            axes[i].set_xlim([0.0, 1.0])
            axes[i].set_ylim([0.0, 1.05])
            axes[i].set_xlabel('False Positive Rate')
            axes[i].set_ylabel('True Positive Rate')
            axes[i].set_title(f'{label.replace("_", " ").title()} - ROC Curve')
            axes[i].legend(loc="lower right")
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curves saved to: {save_path}")
        plt.show()
    
    def plot_confusion_matrices(self, X_test, y_test, threshold=0.5,
                               save_path='models/confusion_matrices.png'):
        """Plot confusion matrices for all labels"""
        print("\nGenerating confusion matrices...")
        
        # Make predictions
        if self.model_type == 'logistic':
            X_test_vec = self.classifier.vectorizer.transform(X_test)
            y_pred_proba = self.classifier.model.predict(X_test_vec)
        else:
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            X_test_seq = self.classifier.tokenizer.texts_to_sequences(X_test)
            X_test_pad = pad_sequences(X_test_seq, maxlen=self.classifier.max_length,
                                      padding='post', truncating='post')
            y_pred_proba = self.classifier.model.predict(X_test_pad)
        
        y_pred = (y_pred_proba > threshold).astype(int)
        
        # Create plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        for i, label in enumerate(self.label_columns):
            if self.model_type == 'logistic':
                y_true = y_test[label]
                y_pred_label = y_pred[:, i]
            else:
                y_true = y_test.iloc[:, i]
                y_pred_label = y_pred[:, i]
            
            cm = confusion_matrix(y_true, y_pred_label)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                       xticklabels=['Clean', 'Toxic'],
                       yticklabels=['Clean', 'Toxic'])
            axes[i].set_title(f'{label.replace("_", " ").title()}')
            axes[i].set_ylabel('True Label')
            axes[i].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrices saved to: {save_path}")
        plt.show()
    
    def analyze_predictions(self, X_test, y_test, y_pred_proba, num_samples=5):
        """Analyze sample predictions"""
        print("\n" + "="*60)
        print("SAMPLE PREDICTIONS ANALYSIS")
        print("="*60)
        
        # High confidence correct predictions
        print("\n1. High Confidence Correct Predictions (Clean):")
        print("-" * 60)
        clean_mask = (y_test[self.label_columns].sum(axis=1) == 0)
        clean_correct = (y_pred_proba.max(axis=1) < 0.3) & clean_mask
        
        if clean_correct.sum() > 0:
            sample_idx = np.where(clean_correct)[0][:num_samples]
            for idx in sample_idx:
                print(f"\nText: {X_test.iloc[idx][:150]}...")
                print(f"Max Toxicity Score: {y_pred_proba[idx].max():.4f}")
        
        # High confidence correct predictions (toxic)
        print("\n2. High Confidence Correct Predictions (Toxic):")
        print("-" * 60)
        toxic_mask = (y_test[self.label_columns].sum(axis=1) > 0)
        toxic_correct = (y_pred_proba.max(axis=1) > 0.7) & toxic_mask
        
        if toxic_correct.sum() > 0:
            sample_idx = np.where(toxic_correct)[0][:num_samples]
            for idx in sample_idx:
                print(f"\nText: {X_test.iloc[idx][:150]}...")
                print(f"True labels: {y_test.iloc[idx].to_dict()}")
                print(f"Predicted scores: {dict(zip(self.label_columns, y_pred_proba[idx]))}")
        
        # Misclassifications
        print("\n3. Potential Misclassifications:")
        print("-" * 60)
        misclass = (y_pred_proba.max(axis=1) > 0.5) & clean_mask
        
        if misclass.sum() > 0:
            sample_idx = np.where(misclass)[0][:num_samples]
            for idx in sample_idx:
                print(f"\nText: {X_test.iloc[idx][:150]}...")
                print(f"True: Clean, Predicted scores: {dict(zip(self.label_columns, y_pred_proba[idx]))}")


def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate toxic comment classifier')
    parser.add_argument('--model', type=str, default='logistic',
                       choices=['logistic', 'lstm', 'cnn_lstm'],
                       help='Model type to evaluate')
    parser.add_argument('--sample', type=int, default=None,
                       help='Sample size for quick testing')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold')
    
    args = parser.parse_args()
    
    print("="*60)
    print("TOXIC COMMENT CLASSIFICATION - MODEL EVALUATION")
    print("="*60)
    
    # Load data
    print("\n1. Loading data...")
    preprocessor = ToxicCommentPreprocessor(data_dir='data')
    train_df, _ = preprocessor.load_data(sample_size=args.sample)
    
    # Split data
    print("\n2. Splitting data...")
    X_train, X_test, y_train, y_test = preprocessor.get_train_test_split(test_size=0.2)
    
    # Clean text
    print("\n3. Cleaning text...")
    X_test_clean = X_test.apply(preprocessor.clean_text)
    
    # Load model
    print(f"\n4. Loading {args.model} model...")
    evaluator = ModelEvaluator(model_type=args.model)
    evaluator.load_model(model_prefix=f'{args.model}_classifier')
    
    # Evaluate
    print("\n5. Evaluating model...")
    results, y_pred, y_pred_proba = evaluator.evaluate_model(
        X_test_clean, y_test, threshold=args.threshold
    )
    
    # Generate visualizations
    print("\n6. Generating visualizations...")
    evaluator.plot_roc_curves(X_test_clean, y_test,
                             save_path=f'models/{args.model}_roc_curves.png')
    evaluator.plot_confusion_matrices(X_test_clean, y_test, threshold=args.threshold,
                                     save_path=f'models/{args.model}_confusion_matrices.png')
    
    # Analyze predictions
    evaluator.analyze_predictions(X_test, y_test, y_pred_proba)
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
