"""
Model Training Module for Toxic Comment Classification
Implements multiple models including Logistic Regression, LSTM, and BERT
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

# TensorFlow imports (optional - only needed for neural networks)
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import (
        Embedding, LSTM, Dense, Dropout, Bidirectional, 
        GlobalMaxPooling1D, Input, Conv1D, GlobalAveragePooling1D
    )
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("Note: TensorFlow not available. Only Logistic Regression model will work.")

from src.data_preprocessing import ToxicCommentPreprocessor


class ToxicCommentClassifier:
    """Main classifier for toxic comments"""
    
    def __init__(self, model_type='logistic', max_features=10000, max_length=200):
        self.model_type = model_type
        self.max_features = max_features
        self.max_length = max_length
        self.label_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
        
        self.vectorizer = None
        self.tokenizer = None
        self.model = None
        
    def build_logistic_model(self):
        """Build Logistic Regression model with TF-IDF"""
        print("Building Logistic Regression model...")
        
        # TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.8,
            strip_accents='unicode',
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=True
        )
        
        # Multi-label Logistic Regression
        self.model = MultiOutputClassifier(
            LogisticRegression(
                C=4.0,
                solver='sag',
                max_iter=1000,
                random_state=42,
                n_jobs=-1
            )
        )
        
        return self.model
    
    def build_lstm_model(self, embedding_dim=128):
        """Build LSTM neural network model"""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM models. Install with: pip install tensorflow")
        
        print("Building LSTM model...")
        
        # Create tokenizer
        self.tokenizer = Tokenizer(num_words=self.max_features, oov_token='<OOV>')
        
        # Build model
        model = Sequential([
            Embedding(self.max_features, embedding_dim, input_length=self.max_length),
            Bidirectional(LSTM(64, return_sequences=True)),
            Dropout(0.5),
            Bidirectional(LSTM(32)),
            Dropout(0.5),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(len(self.label_columns), activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        self.model = model
        return model
    
    def build_cnn_lstm_model(self, embedding_dim=128):
        """Build CNN-LSTM hybrid model"""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for CNN-LSTM models. Install with: pip install tensorflow")
        
        print("Building CNN-LSTM hybrid model...")
        
        # Create tokenizer
        self.tokenizer = Tokenizer(num_words=self.max_features, oov_token='<OOV>')
        
        # Build model
        model = Sequential([
            Embedding(self.max_features, embedding_dim, input_length=self.max_length),
            Conv1D(128, 5, activation='relu'),
            GlobalMaxPooling1D(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(len(self.label_columns), activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        self.model = model
        return model
    
    def train_logistic(self, X_train, y_train, X_val, y_val):
        """Train logistic regression model"""
        print("\nTraining Logistic Regression model...")
        
        # Build model if not exists
        if self.model is None:
            self.build_logistic_model()
        
        # Vectorize texts
        print("Vectorizing texts...")
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_val_vec = self.vectorizer.transform(X_val)
        
        # Train model
        print("Fitting model...")
        self.model.fit(X_train_vec, y_train)
        
        # Evaluate
        print("\nEvaluating on validation set...")
        y_pred = self.model.predict(X_val_vec)
        
        # Calculate ROC-AUC for each label
        roc_auc_scores = {}
        for i, col in enumerate(self.label_columns):
            score = roc_auc_score(y_val[col], y_pred[:, i])
            roc_auc_scores[col] = score
            print(f"{col:20s}: {score:.4f}")
        
        mean_auc = np.mean(list(roc_auc_scores.values()))
        print(f"\nMean ROC-AUC: {mean_auc:.4f}")
        
        return mean_auc, roc_auc_scores
    
    def train_neural_network(self, X_train, y_train, X_val, y_val, epochs=10, batch_size=128):
        """Train neural network model (LSTM or CNN-LSTM)"""
        print(f"\nTraining {self.model_type.upper()} model...")
        
        # Build model if not exists
        if self.model is None:
            if self.model_type == 'lstm':
                self.build_lstm_model()
            elif self.model_type == 'cnn_lstm':
                self.build_cnn_lstm_model()
        
        # Tokenize and pad sequences
        print("Tokenizing texts...")
        self.tokenizer.fit_on_texts(X_train)
        
        X_train_seq = self.tokenizer.texts_to_sequences(X_train)
        X_val_seq = self.tokenizer.texts_to_sequences(X_val)
        
        X_train_pad = pad_sequences(X_train_seq, maxlen=self.max_length, padding='post', truncating='post')
        X_val_pad = pad_sequences(X_val_seq, maxlen=self.max_length, padding='post', truncating='post')
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1),
            ModelCheckpoint(
                f'models/{self.model_type}_best_model.h5',
                monitor='val_auc',
                mode='max',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train model
        print("Training model...")
        history = self.model.fit(
            X_train_pad, y_train,
            validation_data=(X_val_pad, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        print("\nEvaluating on validation set...")
        y_pred = self.model.predict(X_val_pad)
        
        # Calculate ROC-AUC for each label
        roc_auc_scores = {}
        for i, col in enumerate(self.label_columns):
            score = roc_auc_score(y_val[col], y_pred[:, i])
            roc_auc_scores[col] = score
            print(f"{col:20s}: {score:.4f}")
        
        mean_auc = np.mean(list(roc_auc_scores.values()))
        print(f"\nMean ROC-AUC: {mean_auc:.4f}")
        
        return mean_auc, roc_auc_scores, history
    
    def save_model(self, filename_prefix='toxic_classifier'):
        """Save trained model and preprocessing objects"""
        save_dir = Path('models')
        save_dir.mkdir(exist_ok=True)
        
        if self.model_type == 'logistic':
            # Save vectorizer and model
            joblib.dump(self.vectorizer, save_dir / f'{filename_prefix}_vectorizer.pkl')
            joblib.dump(self.model, save_dir / f'{filename_prefix}_model.pkl')
            print(f"\nModel saved to models/{filename_prefix}_*.pkl")
        else:
            # Save tokenizer and model
            joblib.dump(self.tokenizer, save_dir / f'{filename_prefix}_tokenizer.pkl')
            self.model.save(save_dir / f'{filename_prefix}_model.h5')
            print(f"\nModel saved to models/{filename_prefix}_*.h5")
    
    def load_model(self, filename_prefix='toxic_classifier'):
        """Load trained model and preprocessing objects"""
        save_dir = Path('models')
        
        if self.model_type == 'logistic':
            self.vectorizer = joblib.load(save_dir / f'{filename_prefix}_vectorizer.pkl')
            self.model = joblib.load(save_dir / f'{filename_prefix}_model.pkl')
        else:
            self.tokenizer = joblib.load(save_dir / f'{filename_prefix}_tokenizer.pkl')
            self.model = keras.models.load_model(save_dir / f'{filename_prefix}_model.h5')
        
        print(f"Model loaded from models/{filename_prefix}_*")


def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train toxic comment classifier')
    parser.add_argument('--model', type=str, default='logistic',
                       choices=['logistic', 'lstm', 'cnn_lstm'],
                       help='Model type to train')
    parser.add_argument('--sample', type=int, default=None,
                       help='Sample size for quick testing')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of epochs for neural networks')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size for neural networks')
    
    args = parser.parse_args()
    
    print("="*60)
    print("TOXIC COMMENT CLASSIFICATION - MODEL TRAINING")
    print("="*60)
    
    # Load and preprocess data
    print("\n1. Loading data...")
    preprocessor = ToxicCommentPreprocessor(data_dir='data')
    train_df, _ = preprocessor.load_data(sample_size=args.sample)
    
    # Split data
    print("\n2. Splitting data...")
    X_train, X_val, y_train, y_val = preprocessor.get_train_test_split(test_size=0.2)
    
    # Clean text
    print("\n3. Cleaning text...")
    X_train_clean = X_train.apply(preprocessor.clean_text)
    X_val_clean = X_val.apply(preprocessor.clean_text)
    
    # Initialize classifier
    print(f"\n4. Initializing {args.model} classifier...")
    classifier = ToxicCommentClassifier(model_type=args.model, max_features=20000, max_length=200)
    
    # Train model
    print("\n5. Training model...")
    if args.model == 'logistic':
        mean_auc, roc_auc_scores = classifier.train_logistic(
            X_train_clean, y_train, X_val_clean, y_val
        )
    else:
        mean_auc, roc_auc_scores, history = classifier.train_neural_network(
            X_train_clean, y_train, X_val_clean, y_val,
            epochs=args.epochs,
            batch_size=args.batch_size
        )
    
    # Save model
    print("\n6. Saving model...")
    classifier.save_model(filename_prefix=f'{args.model}_classifier')
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Final Mean ROC-AUC: {mean_auc:.4f}")


if __name__ == "__main__":
    main()
