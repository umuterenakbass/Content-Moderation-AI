"""
Inference Module for Toxic Comment Classification
Real-time prediction and analysis of text content
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# TensorFlow imports (optional)
try:
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

from src.data_preprocessing import ToxicCommentPreprocessor
from src.model_training import ToxicCommentClassifier


class ToxicityDetector:
    """Real-time toxicity detector for social media content"""
    
    def __init__(self, model_type='logistic', model_prefix=None):
        self.model_type = model_type
        self.label_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
        self.preprocessor = ToxicCommentPreprocessor()
        self.classifier = None
        
        if model_prefix:
            self.load_model(model_prefix)
    
    def load_model(self, model_prefix='logistic_classifier'):
        """Load trained model"""
        self.classifier = ToxicCommentClassifier(model_type=self.model_type)
        self.classifier.load_model(filename_prefix=model_prefix)
        print(f"✓ Loaded {self.model_type} model")
    
    def predict_single(self, text, threshold=0.5, verbose=True):
        """Predict toxicity for a single text"""
        if self.classifier is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Clean text
        cleaned_text = self.preprocessor.clean_text(text)
        
        # Make prediction
        if self.model_type == 'logistic':
            text_vec = self.classifier.vectorizer.transform([cleaned_text])
            pred_proba = self.classifier.model.predict(text_vec)[0]
        else:
            if not TENSORFLOW_AVAILABLE:
                raise ImportError("TensorFlow is required for neural network models")
            text_seq = self.classifier.tokenizer.texts_to_sequences([cleaned_text])
            text_pad = pad_sequences(text_seq, maxlen=self.classifier.max_length,
                                    padding='post', truncating='post')
            pred_proba = self.classifier.model.predict(text_pad, verbose=0)[0]
        
        # Create results dictionary
        results = {}
        for i, label in enumerate(self.label_columns):
            results[label] = {
                'score': float(pred_proba[i]),
                'detected': bool(pred_proba[i] > threshold)
            }
        
        # Overall toxicity
        max_score = float(pred_proba.max())
        is_toxic = bool(max_score > threshold)
        
        if verbose:
            self._print_results(text, results, max_score, is_toxic)
        
        return {
            'text': text,
            'cleaned_text': cleaned_text,
            'is_toxic': is_toxic,
            'max_toxicity_score': max_score,
            'labels': results
        }
    
    def predict_batch(self, texts, threshold=0.5):
        """Predict toxicity for multiple texts"""
        if self.classifier is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        print(f"\nProcessing {len(texts)} texts...")
        
        # Clean texts
        cleaned_texts = [self.preprocessor.clean_text(text) for text in texts]
        
        # Make predictions
        if self.model_type == 'logistic':
            texts_vec = self.classifier.vectorizer.transform(cleaned_texts)
            pred_proba = self.classifier.model.predict(texts_vec)
        else:
            if not TENSORFLOW_AVAILABLE:
                raise ImportError("TensorFlow is required for neural network models")
            texts_seq = self.classifier.tokenizer.texts_to_sequences(cleaned_texts)
            texts_pad = pad_sequences(texts_seq, maxlen=self.classifier.max_length,
                                     padding='post', truncating='post')
            pred_proba = self.classifier.model.predict(texts_pad, verbose=0)
        
        # Create results dataframe
        results_df = pd.DataFrame(pred_proba, columns=self.label_columns)
        results_df['text'] = texts
        results_df['cleaned_text'] = cleaned_texts
        results_df['max_toxicity_score'] = pred_proba.max(axis=1)
        results_df['is_toxic'] = results_df['max_toxicity_score'] > threshold
        
        # Reorder columns
        cols = ['text', 'cleaned_text', 'is_toxic', 'max_toxicity_score'] + self.label_columns
        results_df = results_df[cols]
        
        # Summary
        toxic_count = results_df['is_toxic'].sum()
        print(f"\nResults: {toxic_count}/{len(texts)} toxic comments detected ({toxic_count/len(texts)*100:.1f}%)")
        
        return results_df
    
    def predict_csv(self, input_file, output_file=None, text_column='comment_text', threshold=0.5):
        """Predict toxicity for texts in a CSV file"""
        print(f"\nLoading data from {input_file}...")
        df = pd.read_csv(input_file)
        
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in CSV")
        
        print(f"Found {len(df)} comments")
        
        # Make predictions
        texts = df[text_column].fillna("").tolist()
        results_df = self.predict_batch(texts, threshold=threshold)
        
        # Merge with original data
        result_columns = ['is_toxic', 'max_toxicity_score'] + self.label_columns
        for col in result_columns:
            df[col] = results_df[col]
        
        # Save results
        if output_file:
            df.to_csv(output_file, index=False)
            print(f"\nResults saved to {output_file}")
        
        return df
    
    def analyze_content(self, text):
        """Detailed analysis of content toxicity"""
        prediction = self.predict_single(text, verbose=False)
        
        print("\n" + "="*70)
        print("CONTENT MODERATION ANALYSIS")
        print("="*70)
        
        print(f"\nOriginal Text:\n{text}\n")
        print(f"Cleaned Text:\n{prediction['cleaned_text']}\n")
        
        # Overall verdict
        if prediction['is_toxic']:
            print("⚠️  CONTENT FLAGGED AS TOXIC")
            print(f"Maximum Toxicity Score: {prediction['max_toxicity_score']:.4f}")
        else:
            print("✓ CONTENT APPEARS CLEAN")
            print(f"Maximum Toxicity Score: {prediction['max_toxicity_score']:.4f}")
        
        # Detailed breakdown
        print("\nDetailed Breakdown:")
        print("-" * 70)
        print(f"{'Category':<20} {'Score':>10} {'Status':>15} {'Confidence':>15}")
        print("-" * 70)
        
        for label, data in prediction['labels'].items():
            score = data['score']
            detected = data['detected']
            status = "⚠️ DETECTED" if detected else "✓ Clean"
            confidence = self._get_confidence_level(score)
            
            print(f"{label.replace('_', ' ').title():<20} {score:>10.4f} {status:>15} {confidence:>15}")
        
        print("-" * 70)
        
        # Recommendations
        print("\nRecommendations:")
        if prediction['is_toxic']:
            flagged_labels = [label for label, data in prediction['labels'].items() if data['detected']]
            print(f"• This content violates policies: {', '.join(flagged_labels)}")
            print("• Recommended action: REMOVE or REVIEW")
            
            if prediction['max_toxicity_score'] > 0.9:
                print("• Severity: HIGH - Immediate action required")
            elif prediction['max_toxicity_score'] > 0.7:
                print("• Severity: MEDIUM - Review recommended")
            else:
                print("• Severity: LOW - Monitor")
        else:
            print("• Content is acceptable for publication")
            print("• No moderation action required")
        
        print("="*70)
        
        return prediction
    
    def _print_results(self, text, results, max_score, is_toxic):
        """Print formatted prediction results"""
        print("\n" + "-"*60)
        print(f"Text: {text[:100]}...")
        print("-"*60)
        
        if is_toxic:
            print("⚠️  TOXIC CONTENT DETECTED")
        else:
            print("✓ Clean content")
        
        print(f"\nToxicity Scores:")
        for label, data in results.items():
            status = "⚠️" if data['detected'] else "✓"
            print(f"  {status} {label.replace('_', ' ').title():<15}: {data['score']:.4f}")
        
        print(f"\nMax Score: {max_score:.4f}")
        print("-"*60)
    
    def _get_confidence_level(self, score):
        """Get confidence level based on score"""
        if score > 0.9:
            return "Very High"
        elif score > 0.7:
            return "High"
        elif score > 0.5:
            return "Medium"
        elif score > 0.3:
            return "Low"
        else:
            return "Very Low"


def interactive_mode(detector):
    """Interactive mode for testing the detector"""
    print("\n" + "="*70)
    print("INTERACTIVE TOXICITY DETECTION MODE")
    print("="*70)
    print("\nEnter text to analyze (or 'quit' to exit)")
    print("Commands:")
    print("  - Type text to analyze it")
    print("  - Type 'analyze' for detailed analysis of last input")
    print("  - Type 'quit' to exit")
    print("-"*70)
    
    last_text = None
    
    while True:
        text = input("\n> ").strip()
        
        if text.lower() == 'quit':
            print("\nGoodbye!")
            break
        
        if text.lower() == 'analyze' and last_text:
            detector.analyze_content(last_text)
            continue
        
        if not text:
            continue
        
        last_text = text
        detector.predict_single(text, threshold=0.5, verbose=True)


def main():
    """Main inference function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Detect toxic content in text')
    parser.add_argument('--model', type=str, default='logistic',
                       choices=['logistic', 'lstm', 'cnn_lstm'],
                       help='Model type to use')
    parser.add_argument('--text', type=str, default=None,
                       help='Text to analyze')
    parser.add_argument('--file', type=str, default=None,
                       help='CSV file with texts to analyze')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file for batch predictions')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold')
    parser.add_argument('--interactive', action='store_true',
                       help='Run in interactive mode')
    parser.add_argument('--analyze', action='store_true',
                       help='Show detailed analysis')
    
    args = parser.parse_args()
    
    print("="*70)
    print("TOXIC CONTENT DETECTOR - Social Media Trust & Safety")
    print("="*70)
    
    # Initialize detector
    print(f"\nInitializing {args.model} model...")
    detector = ToxicityDetector(
        model_type=args.model,
        model_prefix=f'{args.model}_classifier'
    )
    
    # Different modes
    if args.interactive:
        interactive_mode(detector)
    
    elif args.text:
        if args.analyze:
            detector.analyze_content(args.text)
        else:
            detector.predict_single(args.text, threshold=args.threshold)
    
    elif args.file:
        detector.predict_csv(
            args.file,
            output_file=args.output,
            threshold=args.threshold
        )
    
    else:
        print("\nNo input provided. Use --help for options")
        print("\nExamples:")
        print("  python src/inference.py --text 'Your comment here'")
        print("  python src/inference.py --text 'Your comment here' --analyze")
        print("  python src/inference.py --file data/test.csv --output predictions.csv")
        print("  python src/inference.py --interactive")


if __name__ == "__main__":
    main()
